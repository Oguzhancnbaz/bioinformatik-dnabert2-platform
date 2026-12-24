"""Classical BioPython genomics, biophysics, codon usage, and feature architecture engine."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio.SeqUtils import MeltingTemp, molecular_weight

AA_THREE: Dict[str, str] = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
    "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
    "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
    "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
    "*": "Stop",
}

STANDARD_CODONS: List[str] = [
    a + b + c for a in "ATGC" for b in "ATGC" for c in "ATGC"
]
CODON_TO_AA: Dict[str, str] = {c: str(Seq(c).translate()) for c in STANDARD_CODONS}
AA_TO_CODONS: Dict[str, List[str]] = defaultdict(list)
for _cod, _aa in CODON_TO_AA.items():
    AA_TO_CODONS[_aa].append(_cod)


TM_OLIGO_WINDOW_BP = 40

TM_METHOD_NOTES = {
    "nearest_neighbor_whole_sequence": (
        "BioPython Tm_NN, dizinin tamamı üzerinde. En-yakın-komşu modeli kısa "
        "oligonükleotitler için parametrelendirilmiştir; bu nedenle kilobaz "
        "ölçeğindeki bir transkript için bu sayı fiziksel bir erime sıcaklığı "
        "değil, dizi bileşimi indeksidir. "
        f"Oligo Tm'si için {TM_OLIGO_WINDOW_BP} bp pencereli tm_nn_40bp alanını kullanın."
    ),
    "wallace_rule": (
        "Wallace kuralı 2(A+T)+4(G+C); yalnızca 14 bp altındaki oligolar için geçerlidir."
    ),
    "gc_fraction_fallback": (
        "GC-oranı formülü 64.9 + 0.41*GC% - 650/N (Tm_NN kullanılamadığı için)."
    ),
    "undefined_no_unambiguous_bases": "Hiç A/T/G/C bazı yok; Tm tanımsızdır.",
}


def _clean_atgc(sequence: str) -> str:
    """Drop ambiguity codes (N, R, Y, ...) rather than scoring them as bases."""
    return "".join(ch for ch in sequence.upper() if ch in "ATGC")


def compute_tm_annotated(sequence: str) -> Dict[str, Any]:
    """Melting temperature plus the name of the formula that produced it.

    Tm_NN applied to a whole transcript is reported because downstream outputs
    have always carried it, but it is labelled, and a median nearest-neighbour Tm
    over non-overlapping 40 bp windows is reported beside it as the quantity a
    reader can interpret physically.
    """
    clean = _clean_atgc(sequence)
    n = len(clean)
    out: Dict[str, Any] = {
        "tm_nn_40bp": None,
        "tm_nn_40bp_window_bp": TM_OLIGO_WINDOW_BP,
        "tm_nn_40bp_n_windows": 0,
    }

    if n == 0:
        out.update(tm_c=0.0, tm_method="undefined_no_unambiguous_bases")
        out["tm_method_note"] = TM_METHOD_NOTES[out["tm_method"]]
        return out

    if n < 14:
        at = clean.count("A") + clean.count("T")
        gc = clean.count("G") + clean.count("C")
        out.update(tm_c=round(float(2 * at + 4 * gc), 2), tm_method="wallace_rule")
        out["tm_method_note"] = TM_METHOD_NOTES[out["tm_method"]]
        return out

    try:
        out.update(
            tm_c=round(float(MeltingTemp.Tm_NN(Seq(clean))), 2),
            tm_method="nearest_neighbor_whole_sequence",
        )
    except Exception:
        gc_pct = (clean.count("G") + clean.count("C")) / n * 100.0
        out.update(
            tm_c=round(64.9 + 0.41 * gc_pct - (650.0 / n), 2),
            tm_method="gc_fraction_fallback",
        )
    out["tm_method_note"] = TM_METHOD_NOTES[out["tm_method"]]

    window_tms: List[float] = []
    for start in range(0, n - TM_OLIGO_WINDOW_BP + 1, TM_OLIGO_WINDOW_BP):
        try:
            window_tms.append(float(MeltingTemp.Tm_NN(Seq(clean[start : start + TM_OLIGO_WINDOW_BP]))))
        except Exception:
            continue
    if window_tms:
        window_tms.sort()
        mid = len(window_tms) // 2
        median = (
            window_tms[mid]
            if len(window_tms) % 2
            else (window_tms[mid - 1] + window_tms[mid]) / 2.0
        )
        out["tm_nn_40bp"] = round(median, 2)
        out["tm_nn_40bp_n_windows"] = len(window_tms)

    return out


def compute_tm_celsius(sequence: str) -> float:
    """Melting temperature value only; see compute_tm_annotated for the method label."""
    return compute_tm_annotated(sequence)["tm_c"]


def compute_mw_kda(sequence: str) -> float:
    """Compute double-stranded DNA molecular weight in kDa."""
    total_len = len(sequence)
    if total_len == 0:
        return 0.0
    clean = "".join(ch for ch in sequence.upper() if ch in "ATGC")
    if len(clean) == total_len:
        try:
            return float(molecular_weight(Seq(clean), seq_type="DNA", double_stranded=True)) / 1000.0
        except Exception:
            pass
    return (total_len * 617.96 + 36.04) / 1000.0


def compute_shannon_entropy(sequence: str, k: int = 1) -> float:
    """Compute k-mer Shannon entropy (bits) for sequence complexity."""
    seq = "".join(ch for ch in sequence.upper() if ch in "ATGC")
    n = len(seq) - k + 1
    if n <= 0:
        return 0.0
    counts = Counter(seq[i : i + k] for i in range(n))
    entropy = 0.0
    for cnt in counts.values():
        p = cnt / n
        entropy -= p * math.log2(p)
    return float(entropy)


def compute_cpg_oe(sequence: str) -> float:
    """Compute CpG Observed/Expected ratio: (CpG * L) / (C * G)."""
    seq = "".join(ch for ch in sequence.upper() if ch in "ATGC")
    n = len(seq)
    if n < 2:
        return 0.0
    c_cnt = seq.count("C")
    g_cnt = seq.count("G")
    if c_cnt == 0 or g_cnt == 0:
        return 0.0
    cg_cnt = sum(1 for i in range(n - 1) if seq[i : i + 2] == "CG")
    return float((cg_cnt * n) / (c_cnt * g_cnt))


def compute_base_biophysics(sequence: str) -> Dict[str, Any]:
    """Compute comprehensive nucleotide composition and biophysical statistics."""
    upper = sequence.upper().replace("U", "T")
    counts = Counter(upper)
    length = len(upper)
    a = counts.get("A", 0)
    t = counts.get("T", 0)
    g = counts.get("G", 0)
    c = counts.get("C", 0)
    valid = a + t + g + c
    denom = valid if valid > 0 else max(length, 1)

    gc = g + c
    at = a + t
    gc_pct = (gc / denom * 100.0) if length else 0.0
    at_pct = (at / denom * 100.0) if length else 0.0
    purines = a + g
    pyrimidines = t + c
    pur_pyr = (purines / pyrimidines) if pyrimidines > 0 else 0.0
    gc_skew = ((g - c) / gc) if gc > 0 else 0.0
    at_skew = ((a - t) / at) if at > 0 else 0.0
    h_bonds = 2 * at + 3 * gc

    return {
        "length": length,
        "counts": {"A": a, "T": t, "G": g, "C": c, "other": length - valid},
        "base_pct": {
            "A": round(a / denom * 100.0, 2),
            "T": round(t / denom * 100.0, 2),
            "G": round(g / denom * 100.0, 2),
            "C": round(c / denom * 100.0, 2),
        },
        "gc_pct": round(gc_pct, 2),
        "at_pct": round(at_pct, 2),
        "purines": purines,
        "pyrimidines": pyrimidines,
        "pur_pyr_ratio": round(pur_pyr, 3),
        "gc_skew": round(gc_skew, 4),
        "at_skew": round(at_skew, 4),
        "h_bonds": h_bonds,
        "h_bonds_per_bp": round(h_bonds / denom, 3) if length else 0.0,
        **compute_tm_annotated(upper),
        "mw_kda": round(compute_mw_kda(upper), 2),
        "cpg_oe": round(compute_cpg_oe(upper), 3),
        "entropy_1mer": round(compute_shannon_entropy(upper, 1), 3),
        "entropy_3mer": round(compute_shannon_entropy(upper, 3), 3),
    }


def compute_sliding_profiles(sequence: str, bins: int = 80) -> Dict[str, Any]:
    """Compute sliding-window GC%, CpG O/E, and local Shannon entropy across sequence."""
    seq = sequence.upper().replace("U", "T")
    n = len(seq)
    if n == 0:
        return {
            "window_bp": 0,
            "x_pct": [0.0, 100.0],
            "x_bp": [0.0, 0.0],
            "gc_pct": [0.0, 0.0],
            "cpg_oe": [0.0, 0.0],
            "entropy_1mer": [0.0, 0.0],
        }

    window = min(n, max(30, min(120, n // 10)))
    starts = np.linspace(0, max(0, n - window), bins, dtype=int)
    x_pct = np.linspace(0.0, 100.0, bins)
    x_bp = [float(s + window / 2.0) for s in starts]

    gc_vals: List[float] = []
    cpg_vals: List[float] = []
    ent_vals: List[float] = []
    for s in starts:
        sub = seq[int(s) : int(s) + window]
        valid = sum(sub.count(b) for b in "ATGC")
        gc = (sub.count("G") + sub.count("C")) / valid * 100.0 if valid else 0.0
        gc_vals.append(round(gc, 2))
        cpg_vals.append(round(compute_cpg_oe(sub), 3))
        ent_vals.append(round(compute_shannon_entropy(sub, 1), 3))

    return {
        "window_bp": int(window),
        "x_pct": [round(float(v), 2) for v in x_pct],
        "x_bp": [round(v, 1) for v in x_bp],
        "gc_pct": gc_vals,
        "cpg_oe": cpg_vals,
        "entropy_1mer": ent_vals,
    }


def compute_codon_usage_and_rscu(cds_sequence: str) -> Dict[str, Any]:
    """Compute codon counts, GC3%, amino acid frequencies, and RSCU values."""
    seq = cds_sequence.upper().replace("U", "T")
    codons = [seq[i : i + 3] for i in range(0, len(seq) - 2, 3) if len(seq[i : i + 3]) == 3]
    valid_codons = [c for c in codons if all(b in "ATGC" for b in c)]

    codon_counts = Counter(valid_codons)
    aa_counts: Dict[str, int] = Counter()
    for cod, cnt in codon_counts.items():
        aa = CODON_TO_AA[cod]
        if aa != "*":
            aa_counts[aa] += cnt

    # Relative Synonymous Codon Usage (RSCU)
    rscu: Dict[str, float] = {}
    for aa, syn_codons in AA_TO_CODONS.items():
        if aa == "*":
            continue
        total_aa = sum(codon_counts.get(c, 0) for c in syn_codons)
        k = len(syn_codons)
        for c in syn_codons:
            if total_aa > 0:
                rscu[c] = round((codon_counts.get(c, 0) * k) / total_aa, 3)
            else:
                rscu[c] = 0.0

    # GC at 1st, 2nd, 3rd codon positions
    coding_no_stop = [c for c in valid_codons if CODON_TO_AA[c] != "*"]
    n_cod = max(len(coding_no_stop), 1)
    gc1 = sum(1 for c in coding_no_stop if c[0] in "GC") / n_cod * 100.0
    gc2 = sum(1 for c in coding_no_stop if c[1] in "GC") / n_cod * 100.0
    gc3 = sum(1 for c in coding_no_stop if c[2] in "GC") / n_cod * 100.0

    total_aa_count = max(sum(aa_counts.values()), 1)
    aa_pct = {aa: round(cnt / total_aa_count * 100.0, 2) for aa, cnt in sorted(aa_counts.items())}

    return {
        "total_codons": len(coding_no_stop),
        "gc1_pct": round(gc1, 2),
        "gc2_pct": round(gc2, 2),
        "gc3_pct": round(gc3, 2),
        "aa_counts": dict(aa_counts),
        "aa_pct": aa_pct,
        "rscu": rscu,
    }


def infer_longest_orf(sequence: str, min_codons: int = 20) -> Optional[Tuple[int, int]]:
    """Infer longest in-frame ATG-to-stop ORF (0-based [start, end)) for unannotated FASTA fallback records."""
    seq = sequence.upper().replace("U", "T")
    n = len(seq)
    stop_codons = {"TAA", "TAG", "TGA"}
    best_span: Optional[Tuple[int, int]] = None
    best_len = 0

    for frame in range(3):
        orf_start: Optional[int] = None
        for pos in range(frame, n - 2, 3):
            cod = seq[pos : pos + 3]
            if orf_start is None:
                if cod == "ATG":
                    orf_start = pos
            else:
                if cod in stop_codons:
                    span_len = (pos + 3) - orf_start
                    if span_len >= min_codons * 3 and span_len > best_len:
                        best_len = span_len
                        best_span = (orf_start, pos + 3)
                    orf_start = None
    return best_span


def _safe_translate_to_stop(dna_seq: str) -> str:
    """Translate DNA without BioPython partial-codon warnings."""
    usable = dna_seq[: (len(dna_seq) // 3) * 3]
    if len(usable) < 3:
        return ""
    return str(Seq(usable).translate(to_stop=True))


def extract_gene_architecture(record: SeqRecord, meta: Dict[str, str]) -> Dict[str, Any]:
    """Parse GenBank annotations (5' UTR, CDS, 3' UTR, exons, protein) + biophysics, with ORF fallback."""
    seq_str = str(record.seq).upper().replace("U", "T")
    seq_len = len(seq_str)

    cds_feat = next((f for f in record.features if f.type == "CDS"), None)
    exon_feats = [f for f in record.features if f.type == "exon"]
    source_feat = next((f for f in record.features if f.type == "source"), None)

    chromosome = meta.get("chromosome", "")
    if (not chromosome or chromosome == "-") and source_feat is not None:
        chromosome = (
            source_feat.qualifiers.get("map", [""])[0]
            or source_feat.qualifiers.get("chromosome", [""])[0]
            or chromosome
        )

    exons: List[Dict[str, int]] = []
    for idx, ex in enumerate(exon_feats, start=1):
        exons.append({
            "index": idx,
            "start": int(ex.location.start),
            "end": int(ex.location.end),
            "length": int(ex.location.end) - int(ex.location.start),
        })

    if cds_feat is not None:
        cds_start = int(cds_feat.location.start)
        cds_end = int(cds_feat.location.end)
        cds_seq = str(cds_feat.extract(record.seq)).upper().replace("U", "T")
        protein_seq = cds_feat.qualifiers.get("translation", [_safe_translate_to_stop(cds_seq)])[0]
        protein_id = cds_feat.qualifiers.get("protein_id", [""])[0]
        product = cds_feat.qualifiers.get("product", [meta.get("role", "")])[0]
        annotation_source = str(record.annotations.get("source_mode", "genbank"))
    else:
        orf = infer_longest_orf(seq_str, min_codons=20)
        if orf is not None:
            cds_start, cds_end = orf
            cds_seq = seq_str[cds_start:cds_end]
            protein_seq = _safe_translate_to_stop(cds_seq)
            annotation_source = "fasta_orf_inferred"
        else:
            cds_start, cds_end = 0, seq_len
            cds_seq = seq_str
            protein_seq = _safe_translate_to_stop(cds_seq)
            annotation_source = "fasta_raw"
        protein_id = ""
        product = meta.get("role", "") or record.description

    utr5_seq = seq_str[:cds_start]
    utr3_seq = seq_str[cds_end:]

    full_stats = compute_base_biophysics(seq_str)
    cds_stats = compute_base_biophysics(cds_seq)
    utr5_stats = compute_base_biophysics(utr5_seq) if utr5_seq else {"length": 0, "gc_pct": 0.0, "cpg_oe": 0.0}
    utr3_stats = compute_base_biophysics(utr3_seq) if utr3_seq else {"length": 0, "gc_pct": 0.0, "cpg_oe": 0.0}
    codon_stats = compute_codon_usage_and_rscu(cds_seq)
    profiles = compute_sliding_profiles(seq_str, bins=80)

    return {
        "symbol": meta["symbol"],
        "accession": meta["accession"],
        "family": meta.get("family", "Diğer"),
        "chromosome": chromosome,
        "role": meta.get("role", "") or product,
        "color": meta.get("color", "#38BDF8"),
        "description": record.description,
        "annotation_source": annotation_source,
        "protein_id": protein_id,
        "product": product,
        "sequence": seq_str,
        "cds_sequence": cds_seq,
        "protein_sequence": protein_seq,
        "protein_length": len(protein_seq),
        "regions": {
            "utr5": {"start": 0, "end": cds_start, "length": len(utr5_seq), "gc_pct": utr5_stats.get("gc_pct", 0.0), "cpg_oe": utr5_stats.get("cpg_oe", 0.0)},
            "cds": {"start": cds_start, "end": cds_end, "length": len(cds_seq), "gc_pct": cds_stats["gc_pct"], "cpg_oe": cds_stats["cpg_oe"]},
            "utr3": {"start": cds_end, "end": seq_len, "length": len(utr3_seq), "gc_pct": utr3_stats.get("gc_pct", 0.0), "cpg_oe": utr3_stats.get("cpg_oe", 0.0)},
        },
        "exons": exons,
        "exon_count": len(exons),
        "biophysics": full_stats,
        "cds_biophysics": cds_stats,
        "codon_usage": codon_stats,
        "profiles": profiles,
    }


def apply_cds_point_mutation(
    gene_data: Dict[str, Any],
    cds_pos_1based: int,
    ref_base: str,
    alt_base: str,
) -> Dict[str, Any]:
    """Apply a verified 1-based CDS point mutation onto the full transcript and compute exact codon/AA effect."""
    cds_start = gene_data["regions"]["cds"]["start"]
    cds_seq = gene_data["cds_sequence"]
    full_seq = gene_data["sequence"]

    cds_idx0 = cds_pos_1based - 1
    if cds_idx0 < 0 or cds_idx0 >= len(cds_seq):
        raise ValueError(
            f"{gene_data['symbol']} CDS pos {cds_pos_1based} sınır dışında (CDS uzunluğu={len(cds_seq)})"
        )
    actual_ref = cds_seq[cds_idx0]
    if actual_ref != ref_base.upper():
        raise ValueError(
            f"{gene_data['symbol']} CDS pos {cds_pos_1based}: beklenen ref={ref_base}, gerçek={actual_ref}"
        )

    tx_idx0 = cds_start + cds_idx0
    if tx_idx0 < 0 or tx_idx0 >= len(full_seq):
        raise ValueError(
            f"{gene_data['symbol']} transkript pozisyonu {tx_idx0} sınır dışında (uzunluk={len(full_seq)})"
        )
    mut_full_seq = full_seq[:tx_idx0] + alt_base.upper() + full_seq[tx_idx0 + 1 :]
    mut_cds_seq = cds_seq[:cds_idx0] + alt_base.upper() + cds_seq[cds_idx0 + 1 :]

    codon_idx0 = cds_idx0 // 3
    pos_in_codon = cds_idx0 % 3
    ref_codon = cds_seq[codon_idx0 * 3 : codon_idx0 * 3 + 3]
    mut_codon = mut_cds_seq[codon_idx0 * 3 : codon_idx0 * 3 + 3]
    ref_aa = CODON_TO_AA.get(ref_codon, "?")
    mut_aa = CODON_TO_AA.get(mut_codon, "?")

    if ref_aa == mut_aa:
        consequence = "Synonymous (Sessiz)"
    elif mut_aa == "*":
        consequence = "Nonsense (Erken Stop)"
    elif ref_aa == "*":
        consequence = "Stop-Loss"
    else:
        consequence = "Missense"

    sub_class = "Transisyon (Ti)" if (ref_base.upper(), alt_base.upper()) in {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")} else "Transversiyon (Tv)"

    return {
        "tx_pos_0based": tx_idx0,
        "tx_pos_1based": tx_idx0 + 1,
        "cds_pos_1based": cds_pos_1based,
        "codon_index_1based": codon_idx0 + 1,
        "codon_position": pos_in_codon + 1,
        "ref_base": actual_ref,
        "alt_base": alt_base.upper(),
        "ref_codon": ref_codon,
        "mut_codon": mut_codon,
        "ref_aa": ref_aa,
        "mut_aa": mut_aa,
        "ref_aa3": AA_THREE.get(ref_aa, ref_aa),
        "mut_aa3": AA_THREE.get(mut_aa, mut_aa),
        "consequence": consequence,
        "sub_class": sub_class,
        "mut_full_sequence": mut_full_seq,
    }
