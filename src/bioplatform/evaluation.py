"""Pure numpy evaluation primitives: grouped splits, ROC-AUC, Mann-Whitney U.

This module deliberately depends on nothing but ``numpy`` and the standard
library. The compute stage runs under Conda ``dna`` (Python 3.8, with
scikit-learn and scipy) while the render stage runs under Python 3.14
(without them), so shared evaluation logic must import neither.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return 1-based ranks with ties replaced by their average rank."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(values.shape[0], dtype=float)
    i = 0
    n = values.shape[0]
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _require_finite(values: "np.ndarray", what: str) -> None:
    """Rank statistics put NaN wherever the sort happens to land, so a silent
    result would be a number nobody could defend. Refuse instead."""
    if values.size and not bool(np.isfinite(values).all()):
        raise ValueError(f"{what} contains NaN or infinite values; cannot rank them")


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """Rank-based ROC-AUC. Returns None when only one class is present."""
    y = np.asarray(list(y_true), dtype=int)
    s = np.asarray(list(scores), dtype=float)
    if y.size == 0 or s.size != y.size:
        return None
    _require_finite(s, "scores")
    positive = y == 1
    n_pos = int(positive.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(s)
    rank_sum_pos = float(ranks[positive].sum())
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def mann_whitney_u(
    a: Sequence[float], b: Sequence[float]
) -> Tuple[Optional[float], Optional[float]]:
    """Two-sided Mann-Whitney U with tie correction and continuity correction.

    Returns ``(U_of_a, p_value)``; ``(None, None)`` when either group has
    fewer than three observations.
    """
    x = np.asarray(list(a), dtype=float)
    y = np.asarray(list(b), dtype=float)
    _require_finite(x, "group a")
    _require_finite(y, "group b")
    n1 = int(x.size)
    n2 = int(y.size)
    if n1 < 3 or n2 < 3:
        return (None, None)

    combined = np.concatenate([x, y])
    ranks = _average_ranks(combined)
    rank_sum_a = float(ranks[:n1].sum())
    u_a = rank_sum_a - n1 * (n1 + 1) / 2.0

    n = n1 + n2
    _, counts = np.unique(combined, return_counts=True)
    tie_term = float(np.sum(counts.astype(float) ** 3 - counts.astype(float)))
    mu = n1 * n2 / 2.0
    sigma_sq = (n1 * n2 / 12.0) * ((n + 1) - tie_term / float(n * (n - 1)))
    if sigma_sq <= 0.0:
        return (float(u_a), 1.0)

    z = (abs(u_a - mu) - 0.5) / math.sqrt(sigma_sq)
    if z < 0.0:
        z = 0.0
    p = math.erfc(z / math.sqrt(2.0))
    return (float(u_a), float(min(1.0, max(0.0, p))))


def window_bp_normalise(pll_sum: float, n_bp: int) -> float:
    """Convert a window pseudo-log-likelihood sum into a per-nucleotide density.

    Reference and mutant windows of a substitution have identical length, so
    dividing by the window's bp makes the two sums comparable even when BPE
    splits them into a different number of tokens.
    """
    if n_bp <= 0:
        return 0.0
    return float(pll_sum) / float(n_bp)


def variant_window_bounds(pos0: int, seq_len: int, radius: int) -> Tuple[int, int, int]:
    """Return ``(lo, hi, center_in_window)`` for a variant's context window.

    Clipped at the sequence edges; the returned window is used verbatim for
    both the reference and the mutant, so their lengths always match.
    """
    lo = max(0, pos0 - radius)
    hi = min(seq_len, pos0 + radius + 1)
    return lo, hi, pos0 - lo


def _index_by_group(groups: Sequence[str]) -> Dict[str, List[int]]:
    mapping: Dict[str, List[int]] = {}
    for i, g in enumerate(groups):
        mapping.setdefault(g, []).append(i)
    return mapping


def grouped_split_indices(
    groups: Sequence[str],
    labels: Sequence[int],
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build cross-validation folds in which no group spans train and test.

    Overlapping sliding windows drawn from the same transcript are near
    duplicates, so splitting them at random leaks the test set into training.
    Grouping by gene removes that leak without discarding any window.
    """
    g = list(groups)
    y = list(labels)
    unique_groups = sorted(set(g))
    n_groups = len(unique_groups)
    result: Dict[str, Any] = {
        "status": "insufficient_groups",
        "folds": [],
        "strategy": "none",
        "skipped_folds": 0,
        "n_groups": n_groups,
    }
    if n_groups < 3 or len(g) != len(y):
        return result

    idx_by_group = _index_by_group(g)

    if n_groups <= n_splits:
        strategy = "leave_one_group_out"
        buckets: List[List[str]] = [[u] for u in unique_groups]
    else:
        strategy = "stratified_group_kfold"
        buckets = [[] for _ in range(n_splits)]
        sizes = [0] * n_splits
        largest_first = sorted(unique_groups, key=lambda u: (-len(idx_by_group[u]), u))
        for u in largest_first:
            k = int(np.argmin(sizes))
            buckets[k].append(u)
            sizes[k] += len(idx_by_group[u])

    folds: List[Tuple[List[int], List[int]]] = []
    skipped = 0
    for bucket in buckets:
        held = set(bucket)
        test_idx = sorted(i for u in bucket for i in idx_by_group[u])
        train_idx = sorted(i for i in range(len(g)) if g[i] not in held)
        if not test_idx or not train_idx:
            skipped += 1
            continue
        if len({y[i] for i in test_idx}) < 2 or len({y[i] for i in train_idx}) < 2:
            skipped += 1
            continue
        folds.append((train_idx, test_idx))

    if not folds:
        result["skipped_folds"] = skipped
        result["strategy"] = strategy
        result["status"] = "insufficient_groups"
        return result

    return {
        "status": "ok",
        "folds": folds,
        "strategy": strategy,
        "skipped_folds": skipped,
        "n_groups": n_groups,
    }


# Metric name -> whether a pathogenic variant is expected to score HIGHER.
# Representation-shift metrics grow with disruption; likelihood metrics fall.
DISCRIMINATION_METRICS: Tuple[Tuple[str, bool], ...] = (
    ("l2_shift", True),
    ("max_l2_shift", True),
    ("cos_dist", True),
    ("delta_pll_per_bp_window", False),
    ("delta_pll_per_token", False),
    # delta_pll_core_raw is the self-describing name for the record field
    # delta_pll: score_variant_zero_shot fills both from one number, so ranking
    # them separately only printed the same row twice.
    ("delta_pll_core_raw", False),
)

_PATHOGENIC_CONSEQUENCES = ("Missense", "Nonsense")
_SILENT_CONSEQUENCES = ("Synonymous",)


def _score_metric(
    positives: List[float], negatives: List[float], higher_is_pathogenic: bool
) -> Dict[str, Any]:
    signed_pos = positives if higher_is_pathogenic else [-v for v in positives]
    signed_neg = negatives if higher_is_pathogenic else [-v for v in negatives]
    y = [1] * len(signed_pos) + [0] * len(signed_neg)
    auc = roc_auc(y, signed_pos + signed_neg)
    u, p = mann_whitney_u(signed_pos, signed_neg)
    return {
        "roc_auc": auc,
        "mann_whitney_u": u,
        "mann_whitney_p": p,
        "n_positive": len(positives),
        "n_negative": len(negatives),
        "mean_positive": float(np.mean(positives)) if positives else None,
        "mean_negative": float(np.mean(negatives)) if negatives else None,
        "direction": "higher_is_pathogenic" if higher_is_pathogenic else "lower_is_pathogenic",
    }


def _is_finite_value(value: Any) -> bool:
    if value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _discriminate(
    labelled: List[Tuple[int, Dict[str, Any]]], min_per_class: int = 3
) -> Dict[str, Any]:
    """Score every available metric on a list of ``(label, values)`` pairs."""
    n_pos = sum(1 for lab, _ in labelled if lab == 1)
    n_neg = sum(1 for lab, _ in labelled if lab == 0)
    if n_pos < min_per_class or n_neg < min_per_class:
        return {"status": "insufficient_classes", "metrics": {}, "metrics_ranked": []}

    metrics: Dict[str, Any] = {}
    for name, higher_is_pathogenic in DISCRIMINATION_METRICS:
        # A non-finite value is as absent as a missing one: dropping it costs
        # sample size, while ranking it would invent an AUC.
        positives = [
            float(vals[name])
            for lab, vals in labelled
            if lab == 1 and _is_finite_value(vals.get(name))
        ]
        negatives = [
            float(vals[name])
            for lab, vals in labelled
            if lab == 0 and _is_finite_value(vals.get(name))
        ]
        if len(positives) < min_per_class or len(negatives) < min_per_class:
            continue
        metrics[name] = _score_metric(positives, negatives, higher_is_pathogenic)

    if not metrics:
        return {"status": "no_usable_metrics", "metrics": {}, "metrics_ranked": []}

    ranked = sorted(
        metrics,
        key=lambda k: (-(metrics[k]["roc_auc"] if metrics[k]["roc_auc"] is not None else 0.0), k),
    )
    return {
        "status": "ok",
        "n_positive": n_pos,
        "n_negative": n_neg,
        "metrics": metrics,
        "metrics_ranked": ranked,
    }


def build_variant_discrimination(
    ism_records: Sequence[Dict[str, Any]],
    clinical_variants: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Measure how well each score separates pathogenic variants from silent ones.

    The in-silico mutagenesis scan supplies the sample size (every position
    labelled Synonymous / Missense / Nonsense); the clinical panel is scored
    separately because it is small and hand-curated.
    """
    labelled: List[Tuple[int, Dict[str, Any]]] = []
    for rec in ism_records:
        consequence = rec.get("consequence")
        if consequence in _PATHOGENIC_CONSEQUENCES:
            labelled.append((1, rec))
        elif consequence in _SILENT_CONSEQUENCES:
            labelled.append((0, rec))

    result = _discriminate(labelled)
    result["source"] = "in_silico_mutagenesis"
    result["n_records"] = len(labelled)
    result["positive_classes"] = list(_PATHOGENIC_CONSEQUENCES)
    result["negative_classes"] = list(_SILENT_CONSEQUENCES)

    clinical_labelled: List[Tuple[int, Dict[str, Any]]] = []
    for var in clinical_variants:
        category = str(var.get("category", ""))
        scores = var.get("scores", {})
        if category.startswith("Patojenik"):
            clinical_labelled.append((1, scores))
        elif "Kontrol" in category:
            clinical_labelled.append((0, scores))
    result["clinical"] = _discriminate(clinical_labelled)
    result["clinical"]["n_records"] = len(clinical_labelled)

    return result


def build_cds_utr_windows(
    genes: Sequence[Dict[str, Any]],
    window_bp: int = 128,
    stride_bp: int = 40,
) -> Tuple[List[str], List[int], List[str]]:
    """Slice transcripts into CDS (1) vs UTR (0) windows, tagged by gene symbol.

    The gene tag is what lets the caller keep whole transcripts on one side of
    a split: neighbouring windows overlap by ``window_bp - stride_bp`` and are
    near duplicates, so a random split would leak them across train and test.
    """
    seqs: List[str] = []
    labels: List[int] = []
    groups: List[str] = []

    for gene in genes:
        full = gene["sequence"]
        symbol = gene["symbol"]
        cds_start = gene["regions"]["cds"]["start"]
        cds_end = gene["regions"]["cds"]["end"]

        cds_sub = full[cds_start:cds_end]
        for s in range(0, max(1, len(cds_sub) - window_bp + 1), stride_bp):
            chunk = cds_sub[s : s + window_bp]
            if len(chunk) >= 64:
                seqs.append(chunk)
                labels.append(1)
                groups.append(symbol)

        for utr_sub in (full[:cds_start], full[cds_end:]):
            if len(utr_sub) < 48:
                continue
            if len(utr_sub) <= window_bp:
                seqs.append(utr_sub)
                labels.append(0)
                groups.append(symbol)
            else:
                for s in range(0, len(utr_sub) - window_bp + 1, stride_bp):
                    chunk = utr_sub[s : s + window_bp]
                    if len(chunk) >= 48:
                        seqs.append(chunk)
                        labels.append(0)
                        groups.append(symbol)

    return seqs, labels, groups


def summarise_probe_split(
    groups: Sequence[str],
    labels: Sequence[int],
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Describe the fold structure a probe will use, naming the strategy."""
    split = grouped_split_indices(groups, labels, n_splits=n_splits, seed=seed)
    return {
        "status": split["status"],
        "split_strategy": split["strategy"],
        "n_groups": split["n_groups"],
        "skipped_folds": int(split["skipped_folds"]),
        "folds": split["folds"],
    }


def disjoint_group_partition(
    groups: Sequence[str],
    labels: Sequence[int],
    seed: int = 42,
) -> Optional[Dict[str, List[int]]]:
    """Partition indices into gene-disjoint train/val/test splits.

    Every split must contain both classes; returns None when no such
    partition exists (for example a panel with fewer than three genes).
    """
    g = list(groups)
    y = list(labels)
    unique_groups = sorted(set(g))
    if len(unique_groups) < 3 or len(g) != len(y):
        return None

    idx_by_group = _index_by_group(g)

    candidates: List[Tuple[str, str, List[str]]] = []
    for test_group in unique_groups:
        for val_group in unique_groups:
            if val_group == test_group:
                continue
            train_groups = [u for u in unique_groups if u not in (test_group, val_group)]
            if train_groups:
                candidates.append((test_group, val_group, train_groups))
    if not candidates:
        return None

    rng = np.random.default_rng(seed)
    for k in rng.permutation(len(candidates)):
        test_group, val_group, train_groups = candidates[int(k)]
        partition = {
            "train": sorted(i for u in train_groups for i in idx_by_group[u]),
            "val": sorted(idx_by_group[val_group]),
            "test": sorted(idx_by_group[test_group]),
        }
        if all(len({y[i] for i in partition[s]}) == 2 for s in ("train", "val", "test")):
            return partition
    return None
