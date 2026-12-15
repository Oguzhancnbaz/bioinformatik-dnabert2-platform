"""Pairwise DNA alignment and variant calling engine (elevated from dna_karsilastir.py)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from Bio.Align import PairwiseAligner
from Bio.Seq import Seq

from bioplatform.genomics import AA_THREE, compute_base_biophysics

TRANSITIONS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}


def _translate_codon(codon: str) -> Optional[str]:
    if len(codon) != 3 or any(b not in "ATGC" for b in codon):
        return None
    aa = str(Seq(codon).translate())
    return AA_THREE.get(aa, aa)


def _extract_aligned_strings(alignment: Any) -> Tuple[str, str]:
    """Safely extract gapped alignment strings across BioPython 1.83 and 1.88."""
    # BioPython 1.83+ alignment[0] and alignment[1] return aligned strings
    a_str = str(alignment[0])
    b_str = str(alignment[1])
    if len(a_str) == len(b_str) and len(a_str) > 0:
        return a_str.upper(), b_str.upper()

    # Fallback via coordinates
    target = str(alignment.target).upper()
    query = str(alignment.query).upper()
    t_coords, q_coords = alignment.aligned
    out_a: List[str] = []
    out_b: List[str] = []
    t_prev = 0
    q_prev = 0
    for (ts, te), (qs, qe) in zip(t_coords, q_coords):
        if ts > t_prev:
            out_a.append(target[t_prev:ts])
            out_b.append("-" * (ts - t_prev))
        if qs > q_prev:
            out_a.append("-" * (qs - q_prev))
            out_b.append(query[q_prev:qs])
        out_a.append(target[ts:te])
        out_b.append(query[qs:qe])
        t_prev, q_prev = te, qe
    if t_prev < len(target):
        out_a.append(target[t_prev:])
        out_b.append("-" * (len(target) - t_prev))
    if q_prev < len(query):
        out_a.append("-" * (len(query) - q_prev))
        out_b.append(query[q_prev:])
    return "".join(out_a), "".join(out_b)


def _count_frameshift_indels(aligned_a: str, aligned_b: str) -> int:
    """Count contiguous InDel events whose length is not a multiple of 3."""
    fs_events = 0
    for strand in (aligned_a, aligned_b):
        run = 0
        for ch in strand:
            if ch == "-":
                run += 1
            else:
                if run > 0 and (run % 3) != 0:
                    fs_events += 1
                run = 0
        if run > 0 and (run % 3) != 0:
            fs_events += 1
    return fs_events


def compare_two_sequences(
    id1: str,
    seq1: str,
    id2: str,
    seq2: str,
    mode: str = "global",
    coding_frame: bool = True,
) -> Dict[str, Any]:
    """Run pairwise alignment, SNP/InDel calling, Ti/Tv, Jukes-Cantor distance, and codon impact."""
    s1 = seq1.upper().replace("U", "T").strip()
    s2 = seq2.upper().replace("U", "T").strip()

    if not s1 or not s2:
        if not s1 and not s2:
            aligned_a, aligned_b, raw_score = "", "", 0.0
        elif not s1:
            aligned_a, aligned_b = "-" * len(s2), s2
            raw_score = -2.5 - 0.5 * max(0, len(s2) - 1)
        else:
            aligned_a, aligned_b = s1, "-" * len(s1)
            raw_score = -2.5 - 0.5 * max(0, len(s1) - 1)
    else:
        aligner = PairwiseAligner()
        aligner.mode = mode
        aligner.match_score = 2.0
        aligner.mismatch_score = -1.0
        aligner.open_gap_score = -2.5
        aligner.extend_gap_score = -0.5

        best = next(iter(aligner.align(s1, s2)))
        aligned_a, aligned_b = _extract_aligned_strings(best)
        raw_score = float(best.score)

    aln_len = len(aligned_a)

    matches = 0
    mismatches: List[Tuple[int, str, str]] = []
    gaps: List[Tuple[int, str, str]] = []
    match_flags: List[int] = []

    idx1_map: Dict[int, int] = {}
    idx2_map: Dict[int, int] = {}
    i1 = 0
    i2 = 0

    for pos, (b1, b2) in enumerate(zip(aligned_a, aligned_b), start=1):
        if b1 != "-":
            idx1_map[pos] = i1
            i1 += 1
        if b2 != "-":
            idx2_map[pos] = i2
            i2 += 1
        if b1 == b2:
            matches += 1
            match_flags.append(1)
        elif b1 == "-" or b2 == "-":
            gaps.append((pos, b1, b2))
            match_flags.append(0)
        else:
            mismatches.append((pos, b1, b2))
            match_flags.append(0)

    # Longest conserved block
    max_run = 0
    cur_run = 0
    for f in match_flags:
        if f == 1:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0

    ungapped_1 = aligned_a.replace("-", "")
    ungapped_2 = aligned_b.replace("-", "")
    ti_count = 0
    tv_count = 0
    synonymous = 0
    missense = 0
    nonsense = 0
    frameshift = _count_frameshift_indels(aligned_a, aligned_b) if coding_frame else 0
    ins_count = 0
    del_count = 0
    variant_details: List[Dict[str, Any]] = []

    for pos, b1, b2 in mismatches:
        if b1 in "ATGC" and b2 in "ATGC":
            if (b1, b2) in TRANSITIONS:
                ti_count += 1
                sub_type = "Transisyon (Ti)"
                short_sub = "Ti"
            else:
                tv_count += 1
                sub_type = "Transversiyon (Tv)"
                short_sub = "Tv"
        else:
            sub_type = "Belirsiz"
            short_sub = "N"

        p1 = idx1_map.get(pos)
        p2 = idx2_map.get(pos)
        effect = "Kodlama Dışı"
        if coding_frame:
            if p1 is not None and p2 is not None and len(ungapped_1) >= 3 and len(ungapped_2) >= 3:
                if (p1 % 3) != (p2 % 3):
                    effect = "Çerçeve Kayması Sonrası"
                else:
                    c1 = (p1 // 3) * 3
                    c2 = (p2 // 3) * 3
                    if c1 + 3 <= len(ungapped_1) and c2 + 3 <= len(ungapped_2):
                        cod1 = ungapped_1[c1 : c1 + 3]
                        cod2 = ungapped_2[c2 : c2 + 3]
                        aa1 = _translate_codon(cod1)
                        aa2 = _translate_codon(cod2)
                        if aa1 and aa2:
                            if aa1 == aa2:
                                synonymous += 1
                                effect = f"{cod1}->{cod2} ({aa1}, Sessiz)"
                            elif aa2 == "Stop":
                                nonsense += 1
                                effect = f"{cod1}->{cod2} ({aa1}->Stop)"
                            else:
                                missense += 1
                                effect = f"{cod1}->{cod2} ({aa1}->{aa2})"

        variant_details.append({
            "pos": pos,
            "pos_seq1_0based": p1,
            "pos_seq2_0based": p2,
            "pos_seq1_1based": (p1 + 1) if p1 is not None else None,
            "pos_seq2_1based": (p2 + 1) if p2 is not None else None,
            "b1": b1,
            "b2": b2,
            "kind": "SNP",
            "sub_type": sub_type,
            "short_sub": short_sub,
            "effect": effect,
        })

    for pos, b1, b2 in gaps:
        p1 = idx1_map.get(pos)
        p2 = idx2_map.get(pos)
        if b1 == "-":
            ins_count += 1
            sub_type = "Ekleme (Ins)"
            short_sub = "Ins"
            effect = "Dizi 2'de +1 baz"
        else:
            del_count += 1
            sub_type = "Silinme (Del)"
            short_sub = "Del"
            effect = "Dizi 2'de -1 baz"
        variant_details.append({
            "pos": pos,
            "pos_seq1_0based": p1,
            "pos_seq2_0based": p2,
            "pos_seq1_1based": (p1 + 1) if p1 is not None else None,
            "pos_seq2_1based": (p2 + 1) if p2 is not None else None,
            "b1": b1,
            "b2": b2,
            "kind": "InDel",
            "sub_type": sub_type,
            "short_sub": short_sub,
            "effect": effect,
        })

    variant_details.sort(key=lambda d: d["pos"])

    identity_pct = (matches / aln_len * 100.0) if aln_len else 0.0
    p_dist = (len(mismatches) / max(matches + len(mismatches), 1))
    jc_dist = (-0.75 * math.log(1.0 - (4.0 / 3.0) * p_dist)) if p_dist < 0.75 else float("nan")
    ti_tv_ratio: Optional[float] = round(ti_count / tv_count, 3) if tv_count > 0 else None

    # Sliding similarity
    win = max(5, min(35, aln_len // 12)) if aln_len > 0 else 5
    sim_x: List[float] = []
    sim_y: List[float] = []
    if aln_len <= win:
        sim_x = [1.0, float(max(aln_len, 1))]
        sim_y = [round(identity_pct, 2), round(identity_pct, 2)]
    else:
        for start in range(0, aln_len - win + 1, max(1, (aln_len - win) // 80)):
            seg = match_flags[start : start + win]
            sim_x.append(round(start + win / 2.0, 1))
            sim_y.append(round(sum(seg) / len(seg) * 100.0, 2))

    return {
        "id1": id1,
        "id2": id2,
        "mode": mode,
        "score": round(raw_score, 2),
        "alignment_length": aln_len,
        "matches": matches,
        "snp_count": len(mismatches),
        "indel_count": len(gaps),
        "identity_pct": round(identity_pct, 2),
        "p_distance": round(p_dist, 4),
        "jukes_cantor_distance": round(jc_dist, 4) if not math.isnan(jc_dist) else None,
        "ti_count": ti_count,
        "tv_count": tv_count,
        "ti_tv_ratio": ti_tv_ratio,
        "ins_count": ins_count,
        "del_count": del_count,
        "synonymous": synonymous,
        "missense": missense,
        "nonsense": nonsense,
        "frameshift": frameshift,
        "max_conserved_run": max_run,
        "stats1": compute_base_biophysics(s1),
        "stats2": compute_base_biophysics(s2),
        "aligned_a": aligned_a,
        "aligned_b": aligned_b,
        "variants": variant_details[:200],
        "total_variants": len(variant_details),
        "sliding_similarity": {"window": win, "x": sim_x, "y": sim_y},
    }
