"""CUDA-accelerated DNABERT-2 genomic foundation model engine (embeddings, MLM zero-shot, ISM, manifold)."""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForMaskedLM, AutoTokenizer

from bioplatform.evaluation import (
    summarise_probe_split,
    variant_window_bounds,
    window_bp_normalise,
)
from bioplatform.genomics import AA_THREE, CODON_TO_AA, compute_cpg_oe

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def _safe_float(val: Any, default: float = 0.0, digits: int = 4) -> float:
    """Convert numeric value to finite rounded Python float (never NaN/Inf in JSON)."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if math.isnan(f) or math.isinf(f):
        return default
    return round(f, digits)


def _safe_corr(
    fn: Callable[[np.ndarray, np.ndarray], Any],
    x: np.ndarray,
    y: np.ndarray,
) -> Tuple[float, float]:
    """Compute Pearson/Spearman correlation safely without NaN on constant or tiny vectors."""
    if len(x) < 3 or len(y) < 3:
        return 0.0, 1.0
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0, 1.0
    try:
        r, p = fn(x, y)
        return _safe_float(r, 0.0, 4), _safe_float(p, 1.0, 6)
    except Exception:
        return 0.0, 1.0


class DNABERT2Engine:
    """Wrapper around zhihan1996/DNABERT-2-117M supporting CUDA embeddings and MLM zero-shot scoring."""

    def __init__(
        self,
        model_name: str = "zhihan1996/DNABERT-2-117M",
        use_fp16: bool = True,
        batch_size: int = 24,
    ) -> None:
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_fp16 = bool(use_fp16 and self.device == "cuda")
        self.batch_size = batch_size
        self.gpu_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
        self.vram_gb = (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
            if self.device == "cuda"
            else 0.0
        )

        self.tokenizer, self.mlm_model = self._load_model(model_name)
        self.mlm_model.to(self.device)
        self.mlm_model.eval()
        self.special_ids = {
            tid
            for tid in (
                self.tokenizer.cls_token_id,
                self.tokenizer.sep_token_id,
                self.tokenizer.pad_token_id,
            )
            if tid is not None
        }
        self.mask_token_id = self.tokenizer.mask_token_id

    @staticmethod
    def _load_model(model_name: str) -> Tuple[Any, Any]:
        """Prefer local HuggingFace cache so the study runs cleanly offline."""
        try:
            tok = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True, local_files_only=True
            )
            model = AutoModelForMaskedLM.from_pretrained(
                model_name, trust_remote_code=True, local_files_only=True
            )
            return tok, model
        except Exception:
            tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            model = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True)
            return tok, model

    def encode_sequences(
        self,
        sequences: List[str],
        max_length: int = 512,
        batch_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """Encode DNA strings into special-token-masked mean & max pooled 768-d embeddings."""
        if not sequences:
            empty = np.zeros((0, 768), dtype=np.float32)
            return empty, empty.copy(), []

        bs = batch_size or self.batch_size
        mean_embs: List[np.ndarray] = []
        max_embs: List[np.ndarray] = []
        token_counts: List[int] = []

        for start in range(0, len(sequences), bs):
            batch_seqs = sequences[start : start + bs]
            enc = self.tokenizer(
                batch_seqs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=self.use_fp16):
                    hidden = self.mlm_model.bert(
                        input_ids=input_ids, attention_mask=attention_mask
                    )[0]
                hidden = hidden.float()

            # Build mask excluding [CLS], [SEP], [PAD]
            valid_mask = attention_mask.bool()
            for sid in self.special_ids:
                valid_mask = valid_mask & (input_ids != sid)

            for i in range(hidden.shape[0]):
                mask_i = valid_mask[i]
                n_tok = int(mask_i.sum().item())
                token_counts.append(n_tok)
                if n_tok > 0:
                    tok_h = hidden[i, mask_i, :]
                else:
                    tok_h = hidden[i, attention_mask[i].bool(), :]
                mean_embs.append(tok_h.mean(dim=0).cpu().numpy())
                max_embs.append(tok_h.max(dim=0).values.cpu().numpy())

        return (
            np.vstack(mean_embs).astype(np.float32),
            np.vstack(max_embs).astype(np.float32),
            token_counts,
        )

    def count_exact_bpe_tokens(self, sequence: str) -> int:
        """Count true non-overlapping BPE tokens across the full sequence without chunk double-counting."""
        seq = sequence.upper().replace("U", "T")
        if not seq:
            return 0
        ids = self.tokenizer(seq, add_special_tokens=False)["input_ids"]
        return int(len(ids))

    def encode_long_sequence_chunked(
        self,
        sequence: str,
        chunk_bp: int = 512,
        stride_bp: int = 256,
        return_max: bool = False,
    ) -> Union[Tuple[np.ndarray, int], Tuple[np.ndarray, np.ndarray, int]]:
        """Encode an arbitrarily long transcript with token-weighted mean & elementwise max chunk pooling."""
        seq = sequence.upper().replace("U", "T")
        exact_tokens = self.count_exact_bpe_tokens(seq)

        if len(seq) <= chunk_bp:
            mean_e, max_e, _ = self.encode_sequences([seq])
            if return_max:
                return mean_e[0], max_e[0], exact_tokens
            return mean_e[0], exact_tokens

        chunks: List[str] = []
        pos = 0
        while pos < len(seq):
            end = min(len(seq), pos + chunk_bp)
            chunks.append(seq[pos:end])
            if end == len(seq):
                break
            pos += stride_bp

        mean_embs, max_embs, tok_cnts = self.encode_sequences(chunks)
        weights = np.array(tok_cnts, dtype=np.float32)
        weights = weights / max(float(weights.sum()), 1.0)
        mean_pooled = (mean_embs * weights[:, None]).sum(axis=0).astype(np.float32)
        max_pooled = max_embs.max(axis=0).astype(np.float32)
        if return_max:
            return mean_pooled, max_pooled, exact_tokens
        return mean_pooled, exact_tokens

    def _compute_local_pll(
        self,
        window_seq: str,
        core_start: int,
        core_end: int,
        center_pos: int,
    ) -> Dict[str, Any]:
        """Compute windowed Masked Pseudo-Log-Likelihood over BPE tokens overlapping [core_start, core_end]."""
        enc = self.tokenizer(
            window_seq,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=True,
            max_length=512,
        )
        input_ids = enc["input_ids"][0]  # [T]
        offsets = enc["offset_mapping"][0].tolist()  # list of [s, e]

        core_token_indices: List[int] = []
        center_token_indices: List[int] = []
        spanned_start: Optional[int] = None
        spanned_end: Optional[int] = None

        for tidx, (s, e) in enumerate(offsets):
            if s == 0 and e == 0:
                continue
            if int(input_ids[tidx].item()) in self.special_ids:
                continue
            if e > core_start and s < core_end:
                core_token_indices.append(tidx)
                spanned_start = s if spanned_start is None else min(spanned_start, s)
                spanned_end = e if spanned_end is None else max(spanned_end, e)
            if s <= center_pos < e:
                center_token_indices.append(tidx)

        if not core_token_indices:
            return {
                "pll_sum": 0.0,
                "pll_per_bp": 0.0,
                "center_ll": 0.0,
                "n_core_tokens": 0,
                "spanned_bp": 0,
                "center_tokens": [],
                "center_span": (0, 0),
            }

        # Single batched GPU pass: one row per masked token in core
        n_mask = len(core_token_indices)
        batch_ids = input_ids.unsqueeze(0).repeat(n_mask, 1).to(self.device)
        batch_attn = torch.ones_like(batch_ids)
        target_ids = torch.tensor(
            [int(input_ids[idx].item()) for idx in core_token_indices],
            dtype=torch.long,
            device=self.device,
        )
        for row_idx, tok_idx in enumerate(core_token_indices):
            batch_ids[row_idx, tok_idx] = self.mask_token_id

        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=self.use_fp16):
                logits = self.mlm_model(input_ids=batch_ids, attention_mask=batch_attn).logits
            logits = logits.float()

        log_probs: List[float] = []
        center_ll = 0.0
        for row_idx, tok_idx in enumerate(core_token_indices):
            lp = F.log_softmax(logits[row_idx, tok_idx, :], dim=-1)[target_ids[row_idx]].item()
            log_probs.append(float(lp))
            if tok_idx in center_token_indices:
                center_ll += float(lp)

        spanned_bp = max(1, (spanned_end or 0) - (spanned_start or 0))
        pll_sum = float(sum(log_probs))
        center_tok_strs = [
            self.tokenizer.decode([int(input_ids[i].item())]).strip() for i in center_token_indices
        ]
        if center_token_indices:
            c_start = min(offsets[i][0] for i in center_token_indices)
            c_end = max(offsets[i][1] for i in center_token_indices)
            center_span = (int(c_start), int(c_end))
        else:
            center_span = (0, 0)

        return {
            "pll_sum": pll_sum,
            "pll_per_bp": pll_sum / spanned_bp,
            "center_ll": center_ll,
            "n_core_tokens": n_mask,
            "spanned_bp": spanned_bp,
            "center_tokens": center_tok_strs,
            "center_span": center_span,
        }

    def _compute_window_pll(self, window_seq: str) -> Dict[str, float]:
        """Mask every non-special token in the window and sum their log-likelihoods.

        Unlike the core-restricted PLL, this covers the whole window, so the
        reference and mutant sums describe spans of identical nucleotide
        length and stay comparable under a changed BPE segmentation.
        """
        enc = self.tokenizer(
            window_seq, return_tensors="pt", truncation=True, max_length=512
        )
        input_ids = enc["input_ids"][0]
        token_indices = [
            tidx
            for tidx in range(int(input_ids.shape[0]))
            if int(input_ids[tidx].item()) not in self.special_ids
        ]
        if not token_indices:
            return {"pll_sum": 0.0, "n_tokens": 0, "n_bp": len(window_seq)}

        pll_sum = 0.0
        for start in range(0, len(token_indices), self.batch_size):
            chunk = token_indices[start : start + self.batch_size]
            batch_ids = input_ids.unsqueeze(0).repeat(len(chunk), 1).to(self.device)
            batch_attn = torch.ones_like(batch_ids)
            for row_idx, tok_idx in enumerate(chunk):
                batch_ids[row_idx, tok_idx] = self.mask_token_id

            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=self.use_fp16):
                    logits = self.mlm_model(
                        input_ids=batch_ids, attention_mask=batch_attn
                    ).logits
                logits = logits.float()

            for row_idx, tok_idx in enumerate(chunk):
                target = int(input_ids[tok_idx].item())
                lp = F.log_softmax(logits[row_idx, tok_idx, :], dim=-1)[target].item()
                pll_sum += float(lp)

        return {
            "pll_sum": pll_sum,
            "n_tokens": len(token_indices),
            "n_bp": len(window_seq),
        }

    def _compute_bp_perturbation_profile(
        self, window_ref: str, window_mut: str, center_pos: int, radius: int = 50
    ) -> Dict[str, List[float]]:
        """Project token hidden-state L2 shifts onto nucleotide coordinates around the variant."""
        enc_ref = self.tokenizer(
            window_ref, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=512
        )
        enc_mut = self.tokenizer(
            window_mut, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=512
        )

        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=self.use_fp16):
                h_ref = self.mlm_model.bert(
                    input_ids=enc_ref["input_ids"].to(self.device),
                    attention_mask=enc_ref["attention_mask"].to(self.device),
                )[0][0].float().cpu().numpy()
                h_mut = self.mlm_model.bert(
                    input_ids=enc_mut["input_ids"].to(self.device),
                    attention_mask=enc_mut["attention_mask"].to(self.device),
                )[0][0].float().cpu().numpy()

        L = len(window_ref)
        bp_ref = np.zeros((L, h_ref.shape[-1]), dtype=np.float32)
        bp_mut = np.zeros((L, h_mut.shape[-1]), dtype=np.float32)

        for tidx, (s, e) in enumerate(enc_ref["offset_mapping"][0].tolist()):
            if e > s and s < L:
                bp_ref[s : min(e, L)] = h_ref[tidx]
        for tidx, (s, e) in enumerate(enc_mut["offset_mapping"][0].tolist()):
            if e > s and s < L:
                bp_mut[s : min(e, L)] = h_mut[tidx]

        # Cosine distance & L2 shift per base pair
        l2_bp = np.linalg.norm(bp_mut - bp_ref, axis=1)
        rel_offsets: List[int] = []
        rel_shifts: List[float] = []
        lo = max(0, center_pos - radius)
        hi = min(L, center_pos + radius + 1)
        for pos in range(lo, hi):
            rel_offsets.append(int(pos - center_pos))
            rel_shifts.append(round(float(l2_bp[pos]), 4))

        return {"rel_bp": rel_offsets, "l2_shift": rel_shifts}

    def score_variant_zero_shot(
        self,
        full_ref_seq: str,
        tx_pos_0based: int,
        alt_base: str,
        context_radius: int = 128,
        pll_core_radius: int = 12,
        include_profile: bool = True,
    ) -> Dict[str, Any]:
        """Score a single-base substitution with DNABERT-2 MLM ΔPLL and mean/max embedding shift."""
        seq = full_ref_seq.upper().replace("U", "T")
        if tx_pos_0based < 0 or tx_pos_0based >= len(seq):
            raise ValueError(f"tx_pos_0based={tx_pos_0based} dizi uzunluğu ({len(seq)}) dışında.")

        lo, hi, local_center = variant_window_bounds(
            tx_pos_0based, len(seq), context_radius
        )

        win_ref = seq[lo:hi]
        win_mut = win_ref[:local_center] + alt_base.upper() + win_ref[local_center + 1 :]

        core_s = max(0, local_center - pll_core_radius)
        core_e = min(len(win_ref), local_center + pll_core_radius + 1)

        pll_ref = self._compute_local_pll(win_ref, core_s, core_e, local_center)
        pll_mut = self._compute_local_pll(win_mut, core_s, core_e, local_center)

        delta_pll = pll_mut["pll_sum"] - pll_ref["pll_sum"]
        delta_pll_per_bp = pll_mut["pll_per_bp"] - pll_ref["pll_per_bp"]
        delta_center_ll = pll_mut["center_ll"] - pll_ref["center_ll"]

        # Headline metric: whole-window masked PLL as a per-nucleotide density.
        # The core-restricted delta above sums a different number of BPE tokens
        # for reference and mutant, so it is kept only as a diagnostic.
        win_pll_ref = self._compute_window_pll(win_ref)
        win_pll_mut = self._compute_window_pll(win_mut)
        delta_pll_per_bp_window = window_bp_normalise(
            win_pll_mut["pll_sum"], int(win_pll_mut["n_bp"])
        ) - window_bp_normalise(win_pll_ref["pll_sum"], int(win_pll_ref["n_bp"]))
        delta_pll_per_token = win_pll_mut["pll_sum"] / max(
            int(win_pll_mut["n_tokens"]), 1
        ) - win_pll_ref["pll_sum"] / max(int(win_pll_ref["n_tokens"]), 1)

        # Local window mean & max embedding shift
        mean_embs, max_embs, tok_cnts = self.encode_sequences([win_ref, win_mut], batch_size=2)
        e_ref, e_mut = mean_embs[0], mean_embs[1]
        cos_sim = float(np.dot(e_ref, e_mut) / max(np.linalg.norm(e_ref) * np.linalg.norm(e_mut), 1e-8))
        cos_dist = float(1.0 - cos_sim)
        l2_dist = float(np.linalg.norm(e_mut - e_ref))

        m_ref, m_mut = max_embs[0], max_embs[1]
        max_cos_sim = float(np.dot(m_ref, m_mut) / max(np.linalg.norm(m_ref) * np.linalg.norm(m_mut), 1e-8))
        max_cos_dist = float(1.0 - max_cos_sim)
        max_l2_dist = float(np.linalg.norm(m_mut - m_ref))

        ref_center_bpe = "+".join(pll_ref["center_tokens"])
        mut_center_bpe = "+".join(pll_mut["center_tokens"])
        bpe_boundary_shift = bool(
            tok_cnts[0] != tok_cnts[1]
            or pll_ref["n_core_tokens"] != pll_mut["n_core_tokens"]
            or len(ref_center_bpe) != len(mut_center_bpe)
            or pll_ref["center_span"] != pll_mut["center_span"]
        )

        out: Dict[str, Any] = {
            "window_bp": len(win_ref),
            "ref_tokens": tok_cnts[0],
            "mut_tokens": tok_cnts[1],
            "n_core_tokens_ref": pll_ref["n_core_tokens"],
            "n_core_tokens_mut": pll_mut["n_core_tokens"],
            "spanned_bp_ref": pll_ref["spanned_bp"],
            "spanned_bp_mut": pll_mut["spanned_bp"],
            "ref_center_bpe": ref_center_bpe,
            "mut_center_bpe": mut_center_bpe,
            "bpe_boundary_shift": bpe_boundary_shift,
            "pll_ref": _safe_float(pll_ref["pll_sum"], 0.0, 4),
            "pll_mut": _safe_float(pll_mut["pll_sum"], 0.0, 4),
            "scoring_method": "full_window_masked_pll_per_bp",
            "delta_pll_per_bp_window": _safe_float(delta_pll_per_bp_window, 0.0, 6),
            "delta_pll_per_token": _safe_float(delta_pll_per_token, 0.0, 5),
            "window_pll_ref": _safe_float(win_pll_ref["pll_sum"], 0.0, 4),
            "window_pll_mut": _safe_float(win_pll_mut["pll_sum"], 0.0, 4),
            "n_window_tokens_ref": int(win_pll_ref["n_tokens"]),
            "n_window_tokens_mut": int(win_pll_mut["n_tokens"]),
            "delta_pll_core_raw": _safe_float(delta_pll, 0.0, 4),
            "delta_pll": _safe_float(delta_pll, 0.0, 4),
            "delta_pll_per_bp": _safe_float(delta_pll_per_bp, 0.0, 5),
            "delta_center_ll": _safe_float(delta_center_ll, 0.0, 4),
            "local_cosine_sim": _safe_float(cos_sim, 1.0, 6),
            "local_cosine_dist": _safe_float(cos_dist, 0.0, 6),
            "local_l2_shift": _safe_float(l2_dist, 0.0, 4),
            "local_max_cosine_dist": _safe_float(max_cos_dist, 0.0, 6),
            "local_max_l2_shift": _safe_float(max_l2_dist, 0.0, 4),
        }
        if include_profile:
            out["perturbation_profile"] = self._compute_bp_perturbation_profile(
                win_ref, win_mut, local_center, radius=48
            )
        return out

    def run_in_silico_mutagenesis(
        self,
        gene_data: Dict[str, Any],
        ism_cfg: Dict[str, Any],
        pll_core_radius: int = 12,
    ) -> Dict[str, Any]:
        """Run nucleotide-resolution In-Silico Saturation Mutagenesis across a hotspot locus."""
        cds_start_tx = gene_data["regions"]["cds"]["start"]
        full_seq = gene_data["sequence"]
        cds_seq = gene_data["cds_sequence"]
        cds_len = len(cds_seq)

        s1 = max(1, min(int(ism_cfg["cds_start_1based"]), cds_len))
        e1 = max(s1, min(int(ism_cfg["cds_end_1based"]), cds_len))
        core_s1 = max(s1, min(int(ism_cfg.get("mlm_core_start_1based", s1)), e1))
        core_e1 = max(core_s1, min(int(ism_cfg.get("mlm_core_end_1based", min(e1, s1 + 20))), e1))
        radius = int(ism_cfg.get("context_radius", 128))
        core_rad = int(ism_cfg.get("pll_core_radius", pll_core_radius))

        bases = ["A", "C", "G", "T"]
        positions = list(range(s1, e1 + 1))
        ref_bases = [cds_seq[p - 1] for p in positions]

        # Build reference + all 3*L mutant windows for fast batched mean & max embedding shift
        ref_windows: List[str] = []
        mut_windows: List[str] = []
        mut_meta: List[Tuple[int, int, int, str, str, str, str, str]] = []

        for pos_idx, cds_p in enumerate(positions):
            tx_idx0 = cds_start_tx + (cds_p - 1)
            lo = max(0, tx_idx0 - radius)
            hi = min(len(full_seq), tx_idx0 + radius + 1)
            local_c = tx_idx0 - lo
            w_ref = full_seq[lo:hi]
            ref_windows.append(w_ref)

            ref_b = cds_seq[cds_p - 1]
            cod_idx = (cds_p - 1) // 3
            pos_in_cod = (cds_p - 1) % 3
            ref_cod = cds_seq[cod_idx * 3 : cod_idx * 3 + 3]
            ref_aa = CODON_TO_AA.get(ref_cod, "?")

            for b_idx, alt_b in enumerate(bases):
                if alt_b == ref_b:
                    continue
                w_mut = w_ref[:local_c] + alt_b + w_ref[local_c + 1 :]
                mut_cod = ref_cod[:pos_in_cod] + alt_b + ref_cod[pos_in_cod + 1 :]
                mut_aa = CODON_TO_AA.get(mut_cod, "?")
                if ref_aa == mut_aa:
                    conseq = "Synonymous"
                elif mut_aa == "*":
                    conseq = "Nonsense"
                else:
                    conseq = "Missense"
                mut_windows.append(w_mut)
                mut_meta.append((pos_idx, b_idx, cds_p, ref_b, alt_b, conseq, ref_aa, mut_aa))

        ref_embs, ref_max_embs, _ = self.encode_sequences(ref_windows, batch_size=self.batch_size)
        mut_embs, mut_max_embs, _ = self.encode_sequences(mut_windows, batch_size=self.batch_size)

        l2_matrix = np.zeros((4, len(positions)), dtype=np.float32)
        max_l2_matrix = np.zeros((4, len(positions)), dtype=np.float32)
        cos_matrix = np.zeros((4, len(positions)), dtype=np.float32)
        conseq_matrix: List[List[str]] = [["Ref" for _ in positions] for _ in range(4)]

        syn_l2: List[float] = []
        nonsyn_l2: List[float] = []
        syn_max_l2: List[float] = []
        nonsyn_max_l2: List[float] = []
        records: List[Dict[str, Any]] = []

        for idx, (pos_idx, b_idx, cds_p, ref_b, alt_b, conseq, ref_aa, mut_aa) in enumerate(mut_meta):
            er = ref_embs[pos_idx]
            em = mut_embs[idx]
            l2 = float(np.linalg.norm(em - er))
            max_l2 = float(np.linalg.norm(mut_max_embs[idx] - ref_max_embs[pos_idx]))
            cos_d = float(1.0 - np.dot(er, em) / max(np.linalg.norm(er) * np.linalg.norm(em), 1e-8))
            l2_matrix[b_idx, pos_idx] = l2
            max_l2_matrix[b_idx, pos_idx] = max_l2
            cos_matrix[b_idx, pos_idx] = cos_d
            conseq_matrix[b_idx][pos_idx] = conseq

            if conseq == "Synonymous":
                syn_l2.append(l2)
                syn_max_l2.append(max_l2)
            else:
                nonsyn_l2.append(l2)
                nonsyn_max_l2.append(max_l2)

            records.append({
                "cds_pos": cds_p,
                "codon_num": (cds_p - 1) // 3 + 1,
                "ref": ref_b,
                "alt": alt_b,
                "ref_aa": AA_THREE.get(ref_aa, ref_aa),
                "mut_aa": AA_THREE.get(mut_aa, mut_aa),
                "consequence": conseq,
                "l2_shift": _safe_float(l2, 0.0, 4),
                "max_l2_shift": _safe_float(max_l2, 0.0, 4),
                "cos_dist": _safe_float(cos_d, 0.0, 6),
                "delta_pll": None,
                "delta_pll_per_bp": None,
                "delta_pll_per_bp_window": None,
                "delta_pll_core_raw": None,
                "delta_center_ll": None,
                "bpe_boundary_shift": None,
            })

        # Focused MLM ΔPLL matrix on the clinical core using exact config pll_core_radius
        core_positions = list(range(core_s1, core_e1 + 1))
        mlm_matrix = np.zeros((4, len(core_positions)), dtype=np.float32)
        mlm_raw_matrix = np.zeros((4, len(core_positions)), dtype=np.float32)
        rec_lookup = {(r["cds_pos"], r["alt"]): r for r in records}

        for c_idx, cds_p in enumerate(core_positions):
            tx_idx0 = cds_start_tx + (cds_p - 1)
            ref_b = cds_seq[cds_p - 1]
            for b_idx, alt_b in enumerate(bases):
                if alt_b == ref_b:
                    continue
                res = self.score_variant_zero_shot(
                    full_seq,
                    tx_idx0,
                    alt_b,
                    context_radius=radius,
                    pll_core_radius=core_rad,
                    include_profile=False,
                )
                mlm_matrix[b_idx, c_idx] = res["delta_pll_per_bp_window"]
                mlm_raw_matrix[b_idx, c_idx] = res["delta_pll_core_raw"]
                if (cds_p, alt_b) in rec_lookup:
                    rec = rec_lookup[(cds_p, alt_b)]
                    rec["delta_pll"] = res["delta_pll"]
                    rec["delta_pll_per_bp"] = res["delta_pll_per_bp"]
                    rec["delta_pll_per_bp_window"] = res["delta_pll_per_bp_window"]
                    rec["delta_pll_core_raw"] = res["delta_pll_core_raw"]
                    rec["delta_center_ll"] = res["delta_center_ll"]
                    rec["bpe_boundary_shift"] = res["bpe_boundary_shift"]

        # Statistical tests: Non-synonymous vs Synonymous L2 & max-L2 shift
        mw_stat, mw_p = (0.0, 1.0)
        if len(syn_l2) >= 3 and len(nonsyn_l2) >= 3:
            stat_res = mannwhitneyu(nonsyn_l2, syn_l2, alternative="two-sided")
            mw_stat, mw_p = float(stat_res.statistic), float(stat_res.pvalue)

        mw_max_stat, mw_max_p = (0.0, 1.0)
        if len(syn_max_l2) >= 3 and len(nonsyn_max_l2) >= 3:
            stat_max_res = mannwhitneyu(nonsyn_max_l2, syn_max_l2, alternative="two-sided")
            mw_max_stat, mw_max_p = float(stat_max_res.statistic), float(stat_max_res.pvalue)

        # Positional mean sensitivity
        pos_mean_l2 = [_safe_float(l2_matrix[:, j].sum() / 3.0, 0.0, 4) for j in range(len(positions))]
        codons_info = []
        for p in positions:
            cod_i = (p - 1) // 3
            cod = cds_seq[cod_i * 3 : cod_i * 3 + 3]
            aa = CODON_TO_AA.get(cod, "?")
            codons_info.append({"cds_pos": p, "codon_num": cod_i + 1, "aa": aa, "aa3": AA_THREE.get(aa, aa)})

        return {
            "gene": gene_data["symbol"],
            "name": ism_cfg["name"],
            "auto_fallback": bool(ism_cfg.get("auto_fallback", False)),
            "pll_core_radius": core_rad,
            "bases": bases,
            "positions": positions,
            "ref_bases": ref_bases,
            "codons_info": codons_info,
            "l2_matrix": [[_safe_float(v, 0.0, 4) for v in row] for row in l2_matrix],
            "max_l2_matrix": [[_safe_float(v, 0.0, 4) for v in row] for row in max_l2_matrix],
            "cos_matrix": [[_safe_float(v, 0.0, 6) for v in row] for row in cos_matrix],
            "consequence_matrix": conseq_matrix,
            "pos_mean_l2": pos_mean_l2,
            "mlm_core_positions": core_positions,
            "mlm_core_ref_bases": [cds_seq[p - 1] for p in core_positions],
            "scoring_method": "full_window_masked_pll_per_bp",
            "mlm_delta_pll_matrix": [[_safe_float(v, 0.0, 6) for v in row] for row in mlm_matrix],
            "mlm_delta_pll_core_raw_matrix": [
                [_safe_float(v, 0.0, 4) for v in row] for row in mlm_raw_matrix
            ],
            "stats": {
                "n_variants": len(records),
                "synonymous_mean_l2": _safe_float(np.mean(syn_l2), 0.0, 4) if syn_l2 else 0.0,
                "nonsynonymous_mean_l2": _safe_float(np.mean(nonsyn_l2), 0.0, 4) if nonsyn_l2 else 0.0,
                "mann_whitney_u": _safe_float(mw_stat, 0.0, 2),
                "mann_whitney_p": _safe_float(mw_p, 1.0, 5),
                "synonymous_mean_max_l2": _safe_float(np.mean(syn_max_l2), 0.0, 4) if syn_max_l2 else 0.0,
                "nonsynonymous_mean_max_l2": _safe_float(np.mean(nonsyn_max_l2), 0.0, 4) if nonsyn_max_l2 else 0.0,
                "max_l2_mann_whitney_u": _safe_float(mw_max_stat, 0.0, 2),
                "max_l2_mann_whitney_p": _safe_float(mw_max_p, 1.0, 5),
            },
            "records": records,
        }

    def analyze_gene_manifold(
        self,
        genes: List[Dict[str, Any]],
        window_size: int = 192,
        window_stride: int = 96,
    ) -> Dict[str, Any]:
        """Extract gene/CDS mean & max embeddings, sliding-window manifold (PCA), clustering, and linear probes."""
        symbols = [g["symbol"] for g in genes]
        full_embs: List[np.ndarray] = []
        full_max_embs: List[np.ndarray] = []
        cds_embs: List[np.ndarray] = []
        cds_max_embs: List[np.ndarray] = []
        gene_token_stats: Dict[str, Dict[str, Any]] = {}

        for g in genes:
            fe, fme, f_toks = self.encode_long_sequence_chunked(g["sequence"], return_max=True)
            ce, cme, c_toks = self.encode_long_sequence_chunked(g["cds_sequence"], return_max=True)
            full_embs.append(fe)
            full_max_embs.append(fme)
            cds_embs.append(ce)
            cds_max_embs.append(cme)
            gene_token_stats[g["symbol"]] = {
                "full_tokens": int(f_toks),
                "cds_tokens": int(c_toks),
                "full_bp_per_token": _safe_float(len(g["sequence"]) / max(f_toks, 1), 0.0, 2),
                "cds_bp_per_token": _safe_float(len(g["cds_sequence"]) / max(c_toks, 1), 0.0, 2),
            }

        full_mat = np.vstack(full_embs)
        full_max_mat = np.vstack(full_max_embs)
        cds_mat = np.vstack(cds_embs)
        cds_max_mat = np.vstack(cds_max_embs)

        def _cosine_matrix(mat: np.ndarray) -> np.ndarray:
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            normed = mat / np.maximum(norms, 1e-8)
            return np.clip(normed @ normed.T, -1.0, 1.0)

        sim_full = _cosine_matrix(full_mat)
        sim_full_max = _cosine_matrix(full_max_mat)
        sim_cds = _cosine_matrix(cds_mat)
        sim_cds_max = _cosine_matrix(cds_max_mat)

        # Hierarchical clustering order on CDS cosine distances
        dist_cds = np.maximum(0.0, 1.0 - sim_cds)
        np.fill_diagonal(dist_cds, 0.0)
        condensed = squareform(dist_cds, checks=False)
        Z = linkage(condensed, method="average") if len(symbols) >= 2 else np.zeros((0, 4))
        cluster_order = [int(i) for i in leaves_list(Z)] if len(symbols) >= 2 else list(range(len(symbols)))

        # Sliding windows labeled by exact GenBank region (5' UTR / CDS / 3' UTR)
        win_seqs: List[str] = []
        win_meta: List[Dict[str, Any]] = []

        for g in genes:
            seq = g["sequence"]
            cds_s = g["regions"]["cds"]["start"]
            cds_e = g["regions"]["cds"]["end"]
            n = len(seq)
            if n == 0:
                continue
            min_win = min(40, n)
            starts = list(range(0, max(1, n - window_size + 1), window_stride))
            if n > window_size and (n - window_size) not in starts:
                starts.append(n - window_size)

            for s in starts:
                e = min(n, s + window_size)
                sub = seq[s:e]
                if len(sub) < min_win:
                    continue
                ov_cds = max(0, min(e, cds_e) - max(s, cds_s))
                ov_utr5 = max(0, min(e, cds_s) - s)
                ov_utr3 = max(0, e - max(s, cds_e))
                if ov_cds >= max(ov_utr5, ov_utr3):
                    region = "CDS"
                elif ov_utr5 >= ov_utr3:
                    region = "5' UTR"
                else:
                    region = "3' UTR"

                gc_local = (sub.count("G") + sub.count("C")) / max(len(sub), 1) * 100.0
                cpg_local = compute_cpg_oe(sub)
                win_seqs.append(sub)
                win_meta.append({
                    "gene": g["symbol"],
                    "family": g["family"],
                    "color": g["color"],
                    "start_bp": int(s),
                    "end_bp": int(e),
                    "region": region,
                    "is_cds": 1 if region == "CDS" else 0,
                    "gc_pct": round(gc_local, 2),
                    "cpg_oe": round(cpg_local, 3),
                })

        if not win_seqs:
            return {
                "symbols": symbols,
                "token_stats": gene_token_stats,
                "cosine_similarity_full": [[_safe_float(v, 0.0, 4) for v in row] for row in sim_full],
                "cosine_similarity_full_max": [[_safe_float(v, 0.0, 4) for v in row] for row in sim_full_max],
                "cosine_similarity_cds": [[_safe_float(v, 0.0, 4) for v in row] for row in sim_cds],
                "cosine_similarity_cds_max": [[_safe_float(v, 0.0, 4) for v in row] for row in sim_cds_max],
                "cluster_order": cluster_order,
                "cluster_symbols": [symbols[i] for i in cluster_order],
                "pca_explained_variance_pct": [0.0, 0.0, 0.0],
                "pca_biophysics_corr": {
                    "pc1_gc_pearson_r": 0.0, "pc1_gc_p": 1.0,
                    "pc2_gc_pearson_r": 0.0, "pc2_gc_p": 1.0,
                    "pc3_gc_pearson_r": 0.0, "pc3_gc_p": 1.0,
                    "pc1_cpg_spearman_r": 0.0,
                    "pc2_cpg_spearman_r": 0.0,
                    "pc3_cpg_spearman_r": 0.0,
                },
                "windows": [],
                "linear_probe_cds_vs_utr": {"status": "insufficient_windows"},
                "linear_probe_gene_family": {"status": "insufficient_windows"},
                "pooling_comparison": {},
            }

        win_embs, win_max_embs, win_tok_cnts = self.encode_sequences(win_seqs, batch_size=self.batch_size)

        # PCA projection (always pad explained variance to 3 entries)
        n_comp = min(3, win_embs.shape[0], win_embs.shape[1])
        if n_comp >= 1 and win_embs.shape[0] >= 2:
            pca = PCA(n_components=n_comp, random_state=42)
            coords = pca.fit_transform(win_embs)
            exp_var = [_safe_float(v * 100.0, 0.0, 2) for v in pca.explained_variance_ratio_]
        else:
            coords = np.zeros((win_embs.shape[0], max(n_comp, 1)), dtype=np.float32)
            exp_var = []
        while len(exp_var) < 3:
            exp_var.append(0.0)

        gc_arr = np.array([m["gc_pct"] for m in win_meta], dtype=np.float64)
        cpg_arr = np.array([m["cpg_oe"] for m in win_meta], dtype=np.float64)
        pc1_gc_r, pc1_gc_p = _safe_corr(pearsonr, coords[:, 0], gc_arr)
        pc2_gc_r, pc2_gc_p = _safe_corr(pearsonr, coords[:, 1], gc_arr) if coords.shape[1] >= 2 else (0.0, 1.0)
        pc3_gc_r, pc3_gc_p = _safe_corr(pearsonr, coords[:, 2], gc_arr) if coords.shape[1] >= 3 else (0.0, 1.0)
        pc1_cpg_r, _ = _safe_corr(spearmanr, coords[:, 0], cpg_arr)
        pc2_cpg_r, _ = _safe_corr(spearmanr, coords[:, 1], cpg_arr) if coords.shape[1] >= 2 else (0.0, 1.0)
        pc3_cpg_r, _ = _safe_corr(spearmanr, coords[:, 2], cpg_arr) if coords.shape[1] >= 3 else (0.0, 1.0)

        windows_out: List[Dict[str, Any]] = []
        for idx, meta in enumerate(win_meta):
            entry = dict(meta)
            n_tok = int(win_tok_cnts[idx])
            win_len = max(1, meta["end_bp"] - meta["start_bp"])
            entry["n_tokens"] = n_tok
            entry["bp_per_token"] = _safe_float(win_len / max(n_tok, 1), 0.0, 2)
            entry["pc1"] = _safe_float(coords[idx, 0], 0.0, 4)
            entry["pc2"] = _safe_float(coords[idx, 1], 0.0, 4) if coords.shape[1] >= 2 else 0.0
            entry["pc3"] = _safe_float(coords[idx, 2], 0.0, 4) if coords.shape[1] >= 3 else 0.0
            windows_out.append(entry)

        def _new_clf() -> Any:
            return make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0, random_state=42),
            )

        def _run_folds(
            X: np.ndarray, y: np.ndarray, folds: List[Tuple[List[int], List[int]]]
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            preds = np.zeros_like(y)
            probs = np.zeros(len(y), dtype=np.float64)
            covered = np.zeros(len(y), dtype=bool)
            for tr_idx, te_idx in folds:
                clf = _new_clf()
                clf.fit(X[tr_idx], y[tr_idx])
                preds[te_idx] = clf.predict(X[te_idx])
                probs[te_idx] = clf.predict_proba(X[te_idx])[:, 1]
                covered[te_idx] = True
            return preds, probs, covered

        def _binary_metrics(y: np.ndarray, preds: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
            return {
                "accuracy": _safe_float(accuracy_score(y, preds), 0.0, 4),
                "macro_f1": _safe_float(f1_score(y, preds, average="macro", zero_division=0), 0.0, 4),
                "mcc": _safe_float(matthews_corrcoef(y, preds), 0.0, 4),
                "roc_auc": _safe_float(roc_auc_score(y, probs), 0.0, 4),
            }

        def _eval_binary_probe_random(X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
            """Optimistic random-fold CV. Overlapping windows leak across folds;
            kept only so the method-validation figure can show the inflation."""
            if len(set(y.tolist())) < 2:
                return {"status": "insufficient_classes"}
            min_cls = min(int((y == 0).sum()), int((y == 1).sum()))
            if min_cls < 3:
                return {"status": "insufficient_classes"}
            n_splits = min(5, min_cls)
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            folds = [(list(tr), list(te)) for tr, te in skf.split(X, y)]
            preds, probs, _ = _run_folds(X, y, folds)
            out = {"status": "ok", "cv_folds": n_splits, "split_strategy": "random_stratified_kfold"}
            out.update(_binary_metrics(y, preds, probs))
            return out

        def _eval_binary_probe(
            X: np.ndarray, y: np.ndarray, groups: List[str], n_splits: int = 5
        ) -> Dict[str, Any]:
            """Gene-held-out CV: no transcript contributes windows to both sides."""
            split = summarise_probe_split(groups, y.tolist(), n_splits=n_splits, seed=42)
            base = {
                "split_strategy": split["split_strategy"],
                "n_groups": split["n_groups"],
                "skipped_folds": split["skipped_folds"],
            }
            if split["status"] != "ok":
                return dict(base, status=split["status"])
            preds, probs, covered = _run_folds(X, y, split["folds"])
            y_c, p_c, pr_c = y[covered], preds[covered], probs[covered]
            if len(set(y_c.tolist())) < 2:
                return dict(base, status="insufficient_classes")
            out = dict(
                base,
                status="ok",
                n_samples=int(covered.sum()),
                n_cds=int((y_c == 1).sum()),
                n_utr=int((y_c == 0).sum()),
                cv_folds=len(split["folds"]),
            )
            out.update(_binary_metrics(y_c, p_c, pr_c))
            return out

        # Frozen Embedding Linear Probe: CDS vs UTR (gene-held-out CV + Mean vs Max vs Concat)
        win_groups = [m["gene"] for m in win_meta]
        y_cds = np.array([m["is_cds"] for m in win_meta], dtype=int)
        probe_cds = _eval_binary_probe(win_embs, y_cds, win_groups)
        probe_cds["leaky_random_cv"] = _eval_binary_probe_random(win_embs, y_cds)
        pooling_comparison: Dict[str, Any] = {}
        if probe_cds.get("status") == "ok":
            probe_max = _eval_binary_probe(win_max_embs, y_cds, win_groups)
            probe_concat = _eval_binary_probe(
                np.hstack([win_embs, win_max_embs]), y_cds, win_groups
            )
            metric_keys = ("accuracy", "macro_f1", "mcc", "roc_auc")
            pooling_comparison = {
                "split_strategy": probe_cds["split_strategy"],
                "mean": {k: probe_cds[k] for k in metric_keys},
                "max": {k: probe_max.get(k, 0.0) for k in metric_keys},
                "mean_max_concat": {k: probe_concat.get(k, 0.0) for k in metric_keys},
            }

        # Frozen Embedding Linear Probe: Gene Family Classification (with multi-class macro-OvR ROC-AUC)
        fam_labels = [m["family"] for m in win_meta]
        unique_fams = sorted(set(fam_labels))
        probe_family: Dict[str, Any] = {"status": "insufficient_classes"}
        if len(unique_fams) >= 2:
            y_fam = np.array([unique_fams.index(f) for f in fam_labels], dtype=int)

            def _fam_metrics(
                folds: List[Tuple[List[int], List[int]]]
            ) -> Optional[Dict[str, Any]]:
                preds_f = np.zeros_like(y_fam)
                probs_f = np.zeros((len(y_fam), len(unique_fams)), dtype=np.float64)
                covered = np.zeros(len(y_fam), dtype=bool)
                for tr_idx, te_idx in folds:
                    if len(set(y_fam[tr_idx].tolist())) < len(unique_fams):
                        continue
                    clf = _new_clf()
                    clf.fit(win_embs[tr_idx], y_fam[tr_idx])
                    preds_f[te_idx] = clf.predict(win_embs[te_idx])
                    probs_f[te_idx] = clf.predict_proba(win_embs[te_idx])
                    covered[te_idx] = True
                if not covered.any() or len(set(y_fam[covered].tolist())) < 2:
                    return None
                yc, pc, prc = y_fam[covered], preds_f[covered], probs_f[covered]
                try:
                    present = sorted(set(yc.tolist()))
                    if len(present) == 2:
                        fam_auc = float(roc_auc_score(yc, prc[:, present[1]]))
                        auc_strategy = "binary"
                    else:
                        fam_auc = float(
                            roc_auc_score(yc, prc[:, present], multi_class="ovr", average="macro")
                        )
                        auc_strategy = "ovr_macro"
                except Exception:
                    fam_auc = 0.0
                    auc_strategy = "unavailable"
                return {
                    "n_samples": int(covered.sum()),
                    "accuracy": _safe_float(accuracy_score(yc, pc), 0.0, 4),
                    "macro_f1": _safe_float(f1_score(yc, pc, average="macro", zero_division=0), 0.0, 4),
                    "mcc": _safe_float(matthews_corrcoef(yc, pc), 0.0, 4),
                    "roc_auc": _safe_float(fam_auc, 0.0, 4),
                    "roc_auc_strategy": auc_strategy,
                }

            fam_split = summarise_probe_split(win_groups, y_fam.tolist(), n_splits=5, seed=42)
            fam_base = {
                "classes": unique_fams,
                "split_strategy": fam_split["split_strategy"],
                "n_groups": fam_split["n_groups"],
                "skipped_folds": fam_split["skipped_folds"],
            }
            if fam_split["status"] == "ok":
                grouped = _fam_metrics(fam_split["folds"])
                if grouped is not None:
                    probe_family = dict(
                        fam_base, status="ok", cv_folds=len(fam_split["folds"]), **grouped
                    )
                else:
                    probe_family = dict(fam_base, status="insufficient_classes")
            else:
                probe_family = dict(fam_base, status=fam_split["status"])

            min_cls = min(int((y_fam == i).sum()) for i in range(len(unique_fams)))
            if min_cls >= 3:
                n_rand = min(5, min_cls)
                skf = StratifiedKFold(n_splits=n_rand, shuffle=True, random_state=42)
                leaky = _fam_metrics([(list(tr), list(te)) for tr, te in skf.split(win_embs, y_fam)])
                if leaky is not None:
                    probe_family["leaky_random_cv"] = dict(
                        leaky, cv_folds=n_rand, split_strategy="random_stratified_kfold"
                    )

        return {
            "symbols": symbols,
            "token_stats": gene_token_stats,
            "cosine_similarity_full": [[_safe_float(v, 0.0, 4) for v in row] for row in sim_full],
            "cosine_similarity_full_max": [[_safe_float(v, 0.0, 4) for v in row] for row in sim_full_max],
            "cosine_similarity_cds": [[_safe_float(v, 0.0, 4) for v in row] for row in sim_cds],
            "cosine_similarity_cds_max": [[_safe_float(v, 0.0, 4) for v in row] for row in sim_cds_max],
            "cluster_order": cluster_order,
            "cluster_symbols": [symbols[i] for i in cluster_order],
            "pca_explained_variance_pct": exp_var,
            "pca_biophysics_corr": {
                "pc1_gc_pearson_r": pc1_gc_r,
                "pc1_gc_p": pc1_gc_p,
                "pc2_gc_pearson_r": pc2_gc_r,
                "pc2_gc_p": pc2_gc_p,
                "pc3_gc_pearson_r": pc3_gc_r,
                "pc3_gc_p": pc3_gc_p,
                "pc1_cpg_spearman_r": pc1_cpg_r,
                "pc2_cpg_spearman_r": pc2_cpg_r,
                "pc3_cpg_spearman_r": pc3_cpg_r,
            },
            "windows": windows_out,
            "linear_probe_cds_vs_utr": probe_cds,
            "linear_probe_gene_family": probe_family,
            "pooling_comparison": pooling_comparison,
        }

    def score_sequence_pair_semantics(self, seq1: str, seq2: str) -> Dict[str, Any]:
        """Compute DNABERT-2 mean & max embedding similarity between two compared sequences."""
        e1, m1, t1 = self.encode_long_sequence_chunked(seq1, return_max=True)
        e2, m2, t2 = self.encode_long_sequence_chunked(seq2, return_max=True)
        cos_sim = float(np.dot(e1, e2) / max(np.linalg.norm(e1) * np.linalg.norm(e2), 1e-8))
        l2_dist = float(np.linalg.norm(e2 - e1))
        max_cos_sim = float(np.dot(m1, m2) / max(np.linalg.norm(m1) * np.linalg.norm(m2), 1e-8))
        max_l2_dist = float(np.linalg.norm(m2 - m1))
        return {
            "tokens_seq1": int(t1),
            "tokens_seq2": int(t2),
            "cosine_similarity": _safe_float(cos_sim, 0.0, 6),
            "cosine_distance": _safe_float(1.0 - cos_sim, 0.0, 6),
            "l2_distance": _safe_float(l2_dist, 0.0, 4),
            "max_pool_cosine_similarity": _safe_float(max_cos_sim, 0.0, 6),
            "max_pool_l2_distance": _safe_float(max_l2_dist, 0.0, 4),
        }

    def score_alignment_snps_mlm(
        self,
        seq1: str,
        alignment: Dict[str, Any],
        max_snps: int = 20,
        context_radius: int = 128,
        pll_core_radius: int = 12,
    ) -> Dict[str, Any]:
        """Score SNPs discovered in a pairwise alignment with DNABERT-2 zero-shot MLM ΔPLL."""
        ref_seq = seq1.upper().replace("U", "T").strip()
        snp_variants = [
            v for v in alignment.get("variants", [])
            if v.get("kind") == "SNP"
            and v.get("b1") in "ATGC"
            and v.get("b2") in "ATGC"
            and v.get("pos_seq1_0based") is not None
        ]
        total_snps = len(snp_variants)
        to_score = snp_variants[: max(0, int(max_snps))]
        scored_rows: List[Dict[str, Any]] = []

        for v in to_score:
            pos1 = int(v["pos_seq1_0based"])
            if pos1 < 0 or pos1 >= len(ref_seq) or ref_seq[pos1] != v["b1"]:
                continue
            sc = self.score_variant_zero_shot(
                ref_seq,
                tx_pos_0based=pos1,
                alt_base=v["b2"],
                context_radius=context_radius,
                pll_core_radius=pll_core_radius,
                include_profile=False,
            )
            compact_score = {
                "scoring_method": sc["scoring_method"],
                "delta_pll_per_bp_window": sc["delta_pll_per_bp_window"],
                "delta_pll_per_token": sc["delta_pll_per_token"],
                "delta_pll_core_raw": sc["delta_pll_core_raw"],
                "delta_pll": sc["delta_pll"],
                "delta_pll_per_bp": sc["delta_pll_per_bp"],
                "delta_center_ll": sc["delta_center_ll"],
                "local_l2_shift": sc["local_l2_shift"],
                "local_max_l2_shift": sc["local_max_l2_shift"],
                "local_cosine_dist": sc["local_cosine_dist"],
                "ref_center_bpe": sc["ref_center_bpe"],
                "mut_center_bpe": sc["mut_center_bpe"],
                "bpe_boundary_shift": sc["bpe_boundary_shift"],
            }
            v["mlm_score"] = compact_score
            scored_rows.append({
                "pos": v["pos"],
                "pos_seq1_1based": v.get("pos_seq1_1based", pos1 + 1),
                "b1": v["b1"],
                "b2": v["b2"],
                "sub_type": v["sub_type"],
                "effect": v["effect"],
                **compact_score,
            })

        if not scored_rows:
            return {
                "scored_count": 0,
                "total_snps": total_snps,
                "truncated": False,
                "mean_delta_pll": None,
                "min_delta_pll": None,
                "mean_delta_pll_per_bp": None,
                "mean_delta_pll_per_bp_window": None,
                "min_delta_pll_per_bp_window": None,
                "mean_local_l2": None,
                "mean_local_max_l2": None,
                "bpe_shift_count": 0,
                "top_impact_snp": None,
                "snps": [],
            }

        # Ranked by the tokenisation-robust headline metric, not the raw core delta.
        top_impact = min(scored_rows, key=lambda r: r["delta_pll_per_bp_window"])
        return {
            "scored_count": len(scored_rows),
            "total_snps": total_snps,
            "truncated": total_snps > len(scored_rows),
            "scoring_method": "full_window_masked_pll_per_bp",
            "mean_delta_pll": _safe_float(np.mean([r["delta_pll"] for r in scored_rows]), 0.0, 4),
            "min_delta_pll": _safe_float(min(r["delta_pll"] for r in scored_rows), 0.0, 4),
            "mean_delta_pll_per_bp": _safe_float(np.mean([r["delta_pll_per_bp"] for r in scored_rows]), 0.0, 5),
            "mean_delta_pll_per_bp_window": _safe_float(
                np.mean([r["delta_pll_per_bp_window"] for r in scored_rows]), 0.0, 6
            ),
            "min_delta_pll_per_bp_window": _safe_float(
                min(r["delta_pll_per_bp_window"] for r in scored_rows), 0.0, 6
            ),
            "mean_local_l2": _safe_float(np.mean([r["local_l2_shift"] for r in scored_rows]), 0.0, 4),
            "mean_local_max_l2": _safe_float(np.mean([r["local_max_l2_shift"] for r in scored_rows]), 0.0, 4),
            "bpe_shift_count": sum(1 for r in scored_rows if r["bpe_boundary_shift"]),
            "top_impact_snp": top_impact,
            "snps": scored_rows,
        }
