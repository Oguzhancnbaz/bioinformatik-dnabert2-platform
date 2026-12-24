"""Publication-grade 300-DPI Matplotlib visualizations for the unified genomics study."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

# Cohesive Dark Bioinformatics Palette (inspired by axon-3d + scientific precision)
BG = "#090D16"
CARD = "#111827"
BORDER = "#1F2D46"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
CYAN = "#00E5FF"
VOLT = "#D2FF00"
CORAL = "#F43F5E"
AMBER = "#F59E0B"
EMERALD = "#34D399"
VIOLET = "#A78BFA"

BASE_COLORS = {"G": "#00E5FF", "C": "#0EA5E9", "A": "#FB7185", "T": "#FBBF24"}
CAT_COLORS = {
    "Patojenik Missense": CORAL,
    "Patojenik Nonsense": AMBER,
    "Eşanlamlı Kontrol": EMERALD,
}


def _style_ax(ax: plt.Axes, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(CARD)
    for sp in ax.spines.values():
        sp.set_color(BORDER)
        sp.set_linewidth(1.1)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11.5, fontweight="bold", pad=10, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9.2)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9.2)
    ax.tick_params(colors=MUTED, labelsize=8.6)
    ax.grid(color=BORDER, linestyle=":", linewidth=0.7, alpha=0.65)


def _setup_rc() -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = BG
    plt.rcParams["savefig.facecolor"] = BG


def _draw_empty_panel(ax: plt.Axes, title: str, message: str) -> None:
    _style_ax(ax, title)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(
        0.5, 0.5, message, transform=ax.transAxes,
        color=MUTED, fontsize=10.5, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=BG, edgecolor=BORDER, lw=1.0),
    )


def plot_gene_architecture_and_biophysics(bundle: Dict[str, Any], out_path: Path) -> None:
    """Figure 1: Multi-gene 5'UTR/CDS/3'UTR/Exon tracks, GC/GC3%, sliding GC waves, and biophysics."""
    _setup_rc()
    genes = bundle.get("genes", [])
    n = len(genes)

    fig = plt.figure(figsize=(16, 10.5), facecolor=BG)
    if n == 0:
        ax = fig.add_subplot(111)
        _draw_empty_panel(ax, "Çoklu Gen Yapısal Mimarisi ve Biyofiziksel Profili", "Gen paneli verisi bulunamadı.")
        fig.savefig(out_path, dpi=300, facecolor=BG)
        plt.close(fig)
        return

    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.15, 1.0],
                          hspace=0.34, wspace=0.22, left=0.06, right=0.96, top=0.86, bottom=0.07)

    fig.suptitle(
        "Çoklu Gen Yapısal Mimarisi ve Biyofiziksel Profili (NCBI RefSeq GenBank)",
        color=TEXT, fontsize=16, fontweight="bold", y=0.962,
    )
    fig.text(
        0.5, 0.926,
        "5' UTR / CDS / 3' UTR ekzon mimarisi, baz bileşimi, kayan pencere GC yoğunluğu ve termodinamik kararlılık",
        color=MUTED, fontsize=10, ha="center",
    )

    # Panel A: Transcript Architecture Tracks (Normalized + Exact Lengths)
    ax_arch = fig.add_subplot(gs[0, 0])
    _style_ax(ax_arch, "A. Transkript Mimarisi (5' UTR • CDS • 3' UTR & Ekzon Sınırları)",
              xlabel="Transkript Uzunluğu (bp)")
    ax_arch.grid(axis="y", visible=False)
    max_len = max((g["biophysics"]["length"] for g in genes), default=1)

    for idx, g in enumerate(genes):
        y = n - 1 - idx
        reg = g["regions"]
        u5 = reg["utr5"]
        cds = reg["cds"]
        u3 = reg["utr3"]

        # 5' UTR
        if u5["length"] > 0:
            ax_arch.barh(y, u5["length"], left=0, height=0.28, color="#475569", edgecolor=BG, linewidth=0.8)
        # CDS (thick vivid bar)
        ax_arch.barh(y, cds["length"], left=cds["start"], height=0.52, color=g["color"], edgecolor=BG, linewidth=0.9)
        # 3' UTR
        if u3["length"] > 0:
            ax_arch.barh(y, u3["length"], left=u3["start"], height=0.28, color="#334155", edgecolor=BG, linewidth=0.8)

        # Exon junction ticks
        for ex in g.get("exons", [])[:-1]:
            ax_arch.plot([ex["end"], ex["end"]], [y - 0.30, y + 0.30], color=VOLT, linewidth=1.0, alpha=0.85)

        total = g["biophysics"]["length"]
        ax_arch.text(
            total + max_len * 0.015, y,
            f"{total:,} bp | CDS {cds['length']} bp ({g['protein_length']} aa) | {g['exon_count']} ekzon",
            color=TEXT, fontsize=8.0, va="center", ha="left",
        )

    ax_arch.set_yticks(list(range(n)))
    ax_arch.set_yticklabels([f"{g['symbol']}\n({g['chromosome']})" for g in reversed(genes)],
                            color=TEXT, fontsize=9.0, fontweight="bold")
    ax_arch.set_xlim(0, max_len * 1.48)
    leg_arch = [
        patches.Patch(color="#475569", label="5' / 3' UTR"),
        patches.Patch(color=CYAN, label="CDS (Kodlayan Bölge)"),
        plt.Line2D([0], [0], color=VOLT, lw=1.4, label="Ekzon Sınırı"),
    ]
    ax_arch.legend(handles=leg_arch, loc="lower right", frameon=True, facecolor=BG,
                   edgecolor=BORDER, labelcolor=TEXT, fontsize=8.2)

    # Panel B: GC%, CDS GC%, GC3% grouped bar comparison
    ax_gc = fig.add_subplot(gs[0, 1])
    _style_ax(ax_gc, "B. Toplam GC%, CDS GC% ve Kodon 3. Pozisyon (GC3%) Karşılaştırması",
              ylabel="GC Oranı (%)")
    x = np.arange(n)
    w = min(0.26, 0.72 / 3.0)
    gc_all = [g["biophysics"]["gc_pct"] for g in genes]
    gc_cds = [g["cds_biophysics"]["gc_pct"] for g in genes]
    gc3 = [g["codon_usage"]["gc3_pct"] for g in genes]

    b1 = ax_gc.bar(x - w, gc_all, w, color="#38BDF8", label="Tüm Transkript GC%")
    b2 = ax_gc.bar(x, gc_cds, w, color=VIOLET, label="CDS GC%")
    b3 = ax_gc.bar(x + w, gc3, w, color=VOLT, label="GC3% (Kodon 3. Baz)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_gc.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.0f}",
                       color=TEXT, fontsize=7.0, ha="center", va="bottom", fontweight="bold")

    ax_gc.axhline(50, color=MUTED, linestyle="--", linewidth=0.9, alpha=0.6)
    ax_gc.set_xticks(x)
    ax_gc.set_xticklabels([g["symbol"] for g in genes], color=TEXT, fontsize=9.2, fontweight="bold")
    ax_gc.set_ylim(0, min(115.0, max(gc_all + gc_cds + gc3 + [70.0]) + 15.0))
    ax_gc.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.2)

    # Panel C: Sliding-window GC% waves
    ax_wave = fig.add_subplot(gs[1, 0])
    _style_ax(ax_wave, "C. Dizi Boyunca Kayan Pencere GC Yoğunluğu Profili",
              xlabel="Normalize Edilmiş Transkript Pozisyonu (%)", ylabel="Yerel GC Oranı (%)")
    all_wave_gc: List[float] = []
    for g in genes:
        prof = g["profiles"]
        if prof.get("x_pct") and prof.get("gc_pct"):
            all_wave_gc.extend(prof["gc_pct"])
            ax_wave.plot(prof["x_pct"], prof["gc_pct"], color=g["color"], linewidth=2.0,
                         label=f"{g['symbol']} (%{g['biophysics']['gc_pct']:.1f})", alpha=0.92)
    ax_wave.axhline(50, color=MUTED, linestyle=":", linewidth=0.9, alpha=0.5)
    ax_wave.set_xlim(0, 100)
    if all_wave_gc:
        ax_wave.set_ylim(max(0.0, min(25.0, min(all_wave_gc) - 5.0)), min(100.0, max(88.0, max(all_wave_gc) + 10.0)))
        ax_wave.legend(loc="upper right", ncol=min(2, max(1, n)), frameon=True, facecolor=BG,
                       edgecolor=BORDER, labelcolor=TEXT, fontsize=8.0)
    else:
        ax_wave.set_ylim(25, 88)

    # Panel D: Biophysics Scatter (Tm vs CpG O/E, size = length, color = gene)
    ax_bio = fig.add_subplot(gs[1, 1])
    _style_ax(ax_bio, "D. Dizi Bilesim Indeksi (Tm-NN) vs CpG Gözlenen/Beklenen Oranı",
              xlabel="CpG O/E Oranı  (CpG Adası Eşiği ≈ 0.60)", ylabel="Tm-NN indeksi (°C) — transkript geneli, oligo degeri degil")
    ax_bio.axvline(0.60, color=VOLT, linestyle="--", linewidth=1.0, alpha=0.65)
    ax_bio.text(
        0.61, 0.04, "CpG-Zengin Eşik (0.60)",
        transform=ax_bio.get_xaxis_transform(), color=VOLT, fontsize=7.8, alpha=0.9,
    )

    label_offsets = {
        "HBD": (8, -28),
        "HBB": (12, 10),
        "TP53": (14, -14),
        "CDKN1A": (14, 6),
        "INS": (12, 4),
        "HBA1": (-10, -34),
    }
    fallback_offsets = [(12, 10), (12, -24), (-40, 14), (14, -8), (-36, -24), (10, 18)]
    for idx, g in enumerate(genes):
        b = g["biophysics"]
        sz = 120 + (b["length"] / max_len) * 420
        ax_bio.scatter(b["cpg_oe"], b["tm_c"], s=sz, color=g["color"], edgecolors=TEXT, linewidth=1.3, alpha=0.9, zorder=4)
        ox, oy = label_offsets.get(g["symbol"], fallback_offsets[idx % len(fallback_offsets)])
        ax_bio.annotate(
            f"{g['symbol']}\n({b['tm_c']:.1f}°C | {b['mw_kda']:.0f} kDa)",
            xy=(b["cpg_oe"], b["tm_c"]),
            xytext=(ox, oy),
            textcoords="offset points",
            color=TEXT, fontsize=8.0, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=g["color"], lw=0.8, alpha=0.75),
            bbox=dict(boxstyle="round,pad=0.24", facecolor=BG, edgecolor=g["color"], alpha=0.88, lw=0.9),
            zorder=5,
        )

    tms = [g["biophysics"]["tm_c"] for g in genes]
    cpgs = [g["biophysics"]["cpg_oe"] for g in genes]
    ax_bio.set_xlim(max(0.0, min(cpgs) - 0.08), max(max(cpgs) + 0.22, 0.72))
    ax_bio.set_ylim(min(tms) - 2.8, max(tms) + 2.8)

    fig.savefig(out_path, dpi=300, facecolor=BG)
    plt.close(fig)


def plot_dnabert2_manifold(bundle: Dict[str, Any], out_path: Path) -> None:
    """Figure 2: DNABERT-2 768-D PCA Manifold, Clustered Similarity Heatmap, GC Gradient, Probe vs LoRA."""
    _setup_rc()
    manifold = bundle.get("manifold", {})
    lora = bundle.get("lora_benchmark", {})
    windows = manifold.get("windows", [])
    exp_var = manifold.get("pca_explained_variance_pct", [0.0, 0.0])
    corr = manifold.get("pca_biophysics_corr", {})

    fig = plt.figure(figsize=(16, 10.5), facecolor=BG)
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.24, left=0.06, right=0.96, top=0.86, bottom=0.07)

    fig.suptitle(
        "DNABERT-2 (117M) Derin Temsil Uzayı: Manifold, Evrimsel Kümeleme ve Sınıflandırma",
        color=TEXT, fontsize=16, fontweight="bold", y=0.962,
    )
    fig.text(
        0.5, 0.926,
        f"192-bp kayan pencere 768-B embedding'leri ({len(windows)} pencere) • GPU: {bundle['metadata']['gpu_name']}",
        color=MUTED, fontsize=10, ha="center",
    )

    # Panel A: PCA colored by Gene, shape by Region
    ax_pca = fig.add_subplot(gs[0, 0])
    pc1_v = exp_var[0] if len(exp_var) > 0 else 0.0
    pc2_v = exp_var[1] if len(exp_var) > 1 else 0.0
    if windows:
        _style_ax(ax_pca, "A. DNABERT-2 PCA Uzayı (Gen & Bölge: ● CDS, ▲ 5' UTR, ■ 3' UTR)",
                  xlabel=f"PC1 (%{pc1_v:.1f} varyans | GC r={corr.get('pc1_gc_pearson_r', 0.0):+.2f})",
                  ylabel=f"PC2 (%{pc2_v:.1f} varyans | GC r={corr.get('pc2_gc_pearson_r', 0.0):+.2f})")

        markers = {"CDS": "o", "5' UTR": "^", "3' UTR": "s"}
        gene_colors: Dict[str, str] = {}
        for w in windows:
            if w["gene"] not in gene_colors:
                gene_colors[w["gene"]] = w["color"]
            ax_pca.scatter(
                w["pc1"], w["pc2"],
                c=w["color"],
                marker=markers.get(w["region"], "o"),
                s=62 if w["region"] == "CDS" else 52,
                edgecolors=BG if w["region"] == "CDS" else TEXT,
                linewidths=0.9,
                alpha=0.92,
                zorder=4,
            )
        gene_handles = [
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=col, markeredgecolor=BG,
                       markersize=7.2, label=sym)
            for sym, col in gene_colors.items()
        ]
        ax_pca.legend(handles=gene_handles, loc="best", ncol=min(2, max(1, len(gene_handles))),
                      frameon=True, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.0)
    else:
        _draw_empty_panel(ax_pca, "A. DNABERT-2 PCA Uzayı", "Pencere embedding verisi yok.")

    # Panel B: Hierarchically Ordered CDS Cosine Similarity Heatmap
    ax_hm = fig.add_subplot(gs[0, 1])
    symbols = manifold.get("symbols", [])
    order = manifold.get("cluster_order", list(range(len(symbols))))
    if symbols and manifold.get("cosine_similarity_cds"):
        _style_ax(ax_hm, "B. Hiyerarşik Kümelemeli CDS Kosinüs Benzerliği (DNABERT-2)")
        ax_hm.grid(False)

        syms = [symbols[i] for i in order]
        raw_mat = np.array(manifold["cosine_similarity_cds"], dtype=float)
        mat = raw_mat[np.ix_(order, order)]

        vmin = max(0.5, float(np.min(mat)) - 0.02) if mat.size > 1 else 0.5
        im = ax_hm.imshow(mat, cmap="magma", vmin=vmin, vmax=1.0, aspect="auto")
        ax_hm.set_xticks(range(len(syms)))
        ax_hm.set_yticks(range(len(syms)))
        ax_hm.set_xticklabels(syms, color=TEXT, fontsize=9.2, fontweight="bold", rotation=30, ha="right")
        ax_hm.set_yticklabels(syms, color=TEXT, fontsize=9.2, fontweight="bold")
        for i in range(len(syms)):
            for j in range(len(syms)):
                val = mat[i, j]
                txt_c = BG if val > (vmin + 1.0) / 2.0 + 0.04 else TEXT
                ax_hm.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_c, fontsize=8.5, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(colors=MUTED, labelsize=8.0)
        cbar.set_label("Kosinüs Benzerliği", color=MUTED, fontsize=8.5)
    else:
        _draw_empty_panel(ax_hm, "B. Hiyerarşik Kümelemeli CDS Kosinüs Benzerliği", "Benzerlik matrisi verisi yok.")

    # Panel C: Same PCA colored by Local GC%
    ax_gc = fig.add_subplot(gs[1, 0])
    if windows:
        _style_ax(ax_gc, "C. PCA Uzayında Yerel GC% Gradyanı ve Bölge Ayrımı",
                  xlabel=f"PC1 (%{pc1_v:.1f})", ylabel=f"PC2 (%{pc2_v:.1f})")
        pc1s = [w["pc1"] for w in windows]
        pc2s = [w["pc2"] for w in windows]
        gcs = [w["gc_pct"] for w in windows]
        sc = ax_gc.scatter(pc1s, pc2s, c=gcs, cmap="cool", s=58, edgecolors=BG, linewidths=0.7, alpha=0.92, zorder=4)
        cbar2 = fig.colorbar(sc, ax=ax_gc, fraction=0.046, pad=0.03)
        cbar2.ax.tick_params(colors=MUTED, labelsize=8.0)
        cbar2.set_label("Pencere GC (%)", color=MUTED, fontsize=8.5)

        # Highlight CDS vs UTR centroids with clean offset callouts
        for reg_name, col, offset in [("CDS", VOLT, (10, 10)), ("3' UTR", CORAL, (12, -16))]:
            pts = [(w["pc1"], w["pc2"]) for w in windows if w["region"] == reg_name]
            if pts:
                cx = float(np.mean([p[0] for p in pts]))
                cy = float(np.mean([p[1] for p in pts]))
                ax_gc.scatter([cx], [cy], s=190, marker="*", c=col, edgecolors=BG, linewidths=1.0, zorder=6)
                ax_gc.annotate(
                    f"{reg_name} Merkezi", xy=(cx, cy), xytext=offset, textcoords="offset points",
                    color=col, fontsize=8.3, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.8),
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=col, alpha=0.92, lw=0.9),
                    zorder=7,
                )
    else:
        _draw_empty_panel(ax_gc, "C. PCA Uzayında Yerel GC% Gradyanı", "Pencere embedding verisi yok.")

    # Panel D: Frozen Linear Probe vs PEFT LoRA Classifier Metrics
    ax_clf = fig.add_subplot(gs[1, 1])
    probe = manifold.get("linear_probe_cds_vs_utr", {})
    fam_probe = manifold.get("linear_probe_gene_family", {})

    metrics_labels = ["Accuracy", "Macro-F1", "MCC", "ROC-AUC"]
    x = np.arange(len(metrics_labels))
    bars_data: List[Tuple[str, List[Optional[float]], str]] = []
    if probe.get("status") == "ok":
        n_groups = probe.get("n_groups")
        split_label = (
            f"Dondurulmuş Prob ({probe.get('cv_folds', '?')}-Kat, {n_groups} gen dışarıda-bırakmalı)"
            if n_groups
            else "Dondurulmuş Prob (gen-gruplu CV)"
        )
        bars_data.append((
            split_label,
            [probe["accuracy"], probe["macro_f1"], max(0.0, probe["mcc"]), probe["roc_auc"]],
            CYAN,
        ))
    if lora.get("status") == "ok" and lora.get("test_metrics"):
        tm = lora["test_metrics"]
        bars_data.append((
            f"PEFT LoRA Test (r={lora['lora_r']}, %{lora['trainable_pct']}, gen-ayrık bölme)",
            [tm["accuracy"], tm["macro_f1"], max(0.0, tm["mcc"]), tm["roc_auc"]],
            VOLT,
        ))
    if fam_probe.get("status") == "ok":
        # Plot multi-class macro-OvR ROC-AUC when present; otherwise mark explicitly as N/A
        fam_auc = fam_probe.get("roc_auc")
        bars_data.append((
            "Gen Ailesi Probu (Çoklu-Sınıf CV)",
            [
                fam_probe["accuracy"],
                fam_probe["macro_f1"],
                max(0.0, fam_probe["mcc"]),
                float(fam_auc) if isinstance(fam_auc, (int, float)) else None,
            ],
            VIOLET,
        ))

    if bars_data:
        _style_ax(ax_clf, "D. CDS vs UTR Sınıflandırma: Dondurulmuş Prob vs PEFT LoRA",
                  ylabel="Skor (0.0 – 1.0)")
        width = 0.25 if len(bars_data) >= 3 else 0.32
        offsets = np.linspace(-width * (len(bars_data) - 1) / 2, width * (len(bars_data) - 1) / 2, len(bars_data))
        legend_handles = []
        for off, (lbl, vals, col) in zip(offsets, bars_data):
            legend_handles.append(patches.Patch(facecolor=col, edgecolor=BG, label=lbl))
            for idx_m, v in enumerate(vals):
                bx = x[idx_m] + off
                if v is not None:
                    ax_clf.bar(bx, v, width, color=col, edgecolor=BG, linewidth=0.8)
                    ax_clf.text(bx, v + 0.02, f"{v:.2f}",
                                color=TEXT, fontsize=7.6, ha="center", va="bottom", fontweight="bold")
                else:
                    # Clean hatched N/A indicator for multi-class metric
                    ax_clf.bar(bx, 0.14, width, facecolor="none", edgecolor=col,
                               linewidth=1.1, linestyle="--", hatch="///", alpha=0.55)
                    ax_clf.text(bx, 0.17, "N/A\n(Çoklu)", color=MUTED, fontsize=6.7,
                                ha="center", va="bottom", fontweight="bold")
        ax_clf.set_xticks(x)
        ax_clf.set_xticklabels(metrics_labels, color=TEXT, fontsize=9.2, fontweight="bold")
        ax_clf.set_ylim(0, 1.32)
        ax_clf.legend(handles=legend_handles, loc="upper center", ncol=2, frameon=True,
                      facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=7.7)
    else:
        _draw_empty_panel(
            ax_clf,
            "D. CDS vs UTR Sınıflandırma: Dondurulmuş Prob vs PEFT LoRA",
            "Bu panelde sınıflandırma probu veya LoRA değerlendirmesi çalıştırılmadı.",
        )

    fig.savefig(out_path, dpi=300, facecolor=BG)
    plt.close(fig)


def plot_clinical_variants_and_ism(bundle: Dict[str, Any], out_path: Path) -> None:
    """Figure 3: Clinical Variant Zero-Shot MLM ΔPLL + Spatial Shift + 45-bp ISM Heatmap."""
    _setup_rc()
    variants = bundle.get("clinical_variants", [])
    ism = bundle.get("ism")

    fig = plt.figure(figsize=(17.0, 12.6), facecolor=BG)
    gs_top = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.24,
                              left=0.175, right=0.96, top=0.875, bottom=0.585)
    gs_bot = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.85], hspace=0.46,
                              left=0.06, right=0.96, top=0.505, bottom=0.055)

    fig.suptitle(
        "Klinik Varyant Sıfır-Atış Skorlaması (DNABERT-2 MLM) & In-Silico Mutagenez (ISM)",
        color=TEXT, fontsize=16, fontweight="bold", y=0.964,
    )
    sub_parts = []
    if variants:
        var_genes = ", ".join(sorted(set(v["gene"] for v in variants)))
        sub_parts.append(f"{len(variants)} klinik varyant ({var_genes}) — Patojenik vs eşanlamlı kontroller")
    else:
        sub_parts.append("Özel gen paneli: tanımlı klinik varyant bulunamadı")
    if ism:
        sub_parts.append(f"ISM: {ism['name']}")
    fig.text(0.5, 0.930, " • ".join(sub_parts), color=MUTED, fontsize=10, ha="center")

    # Panel A: Clinical Variant ΔPLL Horizontal Bars
    ax_var = fig.add_subplot(gs_top[0, 0])
    if variants:
        _style_ax(ax_var, "A. Klinik Varyantlar: Sıfır-Atış MLM ΔPLL",
                  xlabel="DNABERT-2 MLM ΔPLL  (PLL_mut − PLL_ref)")
        v_sorted = sorted(variants, key=lambda v: v["scores"]["delta_pll"])
        y_pos = np.arange(len(v_sorted))
        vals = [v["scores"]["delta_pll"] for v in v_sorted]
        cols = [CAT_COLORS.get(v["category"], CYAN) for v in v_sorted]
        labels = [f"{v['label']} [{v['ref_codon']}→{v['mut_codon']}]" for v in v_sorted]

        bars = ax_var.barh(y_pos, vals, color=cols, height=0.62, edgecolor=BG, linewidth=0.8)
        ax_var.axvline(0, color=TEXT, linewidth=1.0, alpha=0.8)
        span = max(abs(min(vals)), abs(max(vals)), 1.0)
        pad_x = span * 0.04
        for bar, val in zip(bars, vals):
            pad = -pad_x if val < 0 else pad_x
            ha = "right" if val < 0 else "left"
            ax_var.text(val + pad, bar.get_y() + bar.get_height() / 2, f"{val:+.2f}",
                        color=TEXT, fontsize=7.8, fontweight="bold", va="center", ha=ha)
        ax_var.set_yticks(y_pos)
        ax_var.set_yticklabels(labels, color=TEXT, fontsize=8.0)
        ax_var.set_xlim(-span * 1.36, span * 1.36)
        present_cats = [k for k in CAT_COLORS if any(v["category"] == k for v in v_sorted)]
        leg_v = [patches.Patch(color=CAT_COLORS[k], label=k) for k in present_cats]
        if leg_v:
            ax_var.legend(handles=leg_v, loc="lower right", frameon=True, facecolor=BG,
                          edgecolor=BORDER, labelcolor=TEXT, fontsize=7.6)
    else:
        _draw_empty_panel(
            ax_var,
            "A. Klinik Varyantlar: Sıfır-Atış MLM ΔPLL",
            "Bu gen panelinde eşleşen klinik varyant bulunamadı (ör. HBB/TP53 dahil değil).",
        )

    # Panel B: Spatial Hidden-State Perturbation Curves
    ax_prof = fig.add_subplot(gs_top[0, 1])
    v_by_id = {v["id"]: v for v in variants}
    preferred_highlights = [
        ("HBB_HbS_E7V", "HBB HbS (E7V, Patojenik)", CORAL, "-", 2.3),
        ("HBB_E7_Silent", "HBB Kontrol (E7=, Sessiz)", EMERALD, "--", 1.9),
        ("TP53_R175H", "TP53 R175H (Patojenik)", VOLT, "-", 2.1),
        ("TP53_R175_Silent", "TP53 Kontrol (R175=, Sessiz)", CYAN, "--", 1.8),
    ]
    plotted_profiles = [
        (v_by_id[vid], lbl, col, ls, lw)
        for vid, lbl, col, ls, lw in preferred_highlights
        if vid in v_by_id and "perturbation_profile" in v_by_id[vid].get("scores", {})
    ]
    if not plotted_profiles and variants:
        fallback_styles = [(CORAL, "-", 2.2), (EMERALD, "--", 1.9), (VOLT, "-", 2.1), (CYAN, "--", 1.8)]
        for idx_v, v in enumerate(v for v in variants if "perturbation_profile" in v.get("scores", {})):
            if idx_v >= 4:
                break
            col, ls, lw = fallback_styles[idx_v % len(fallback_styles)]
            plotted_profiles.append((v, f"{v['gene']} {v['label']}", col, ls, lw))

    if plotted_profiles:
        _style_ax(ax_prof, "B. Mutasyon Çevresinde Uzamsal DNABERT-2 Temsil Sapması (±48 bp)",
                  xlabel="Mutasyon Merkezine Göre Göreceli Pozisyon (bp)", ylabel="Token Gizli Durum L2 Sapması")
        for v, lbl, col, ls, lw in plotted_profiles:
            pp = v["scores"]["perturbation_profile"]
            ax_prof.plot(pp["rel_bp"], pp["l2_shift"], color=col, linestyle=ls, linewidth=lw, label=lbl, alpha=0.92)
        ax_prof.axvline(0, color=TEXT, linestyle=":", linewidth=1.1, alpha=0.7)
        ax_prof.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.0)
    else:
        _draw_empty_panel(
            ax_prof,
            "B. Mutasyon Çevresinde Uzamsal DNABERT-2 Temsil Sapması (±48 bp)",
            "Uzamsal temsil sapma profili mevcut değil.",
        )

    # Panel C & D: Full ISM Embedding L2 Sensitivity Heatmap + Focused MLM ΔPLL Matrix
    if ism and ism.get("positions"):
        is_hbb_ism = ism.get("gene") == "HBB"
        ax_ism = fig.add_subplot(gs_bot[0, 0])
        _style_ax(ax_ism, "")
        ax_ism.set_title(
            f"C. In-Silico Doygunluk Mutagenezi (ISM): {ism['name']} — L2 Temsil Sapması (4 × {len(ism['positions'])} bp)",
            color=TEXT, fontsize=11.5, fontweight="bold", pad=24, loc="left",
        )
        ax_ism.grid(False)
        l2_mat = np.array(ism["l2_matrix"], dtype=float)
        im_ism = ax_ism.imshow(l2_mat, cmap="inferno", aspect="auto", interpolation="nearest")

        bases = ism["bases"]
        for col_i, rb in enumerate(ism["ref_bases"]):
            if rb in bases:
                r_i = bases.index(rb)
                ax_ism.scatter([col_i], [r_i], s=26, c=CYAN, edgecolors=BG, linewidths=0.7, zorder=4)

        # Codon dividers + AA labels
        codons_info = ism.get("codons_info", [])
        for col_i in range(0, len(ism["positions"]), 3):
            if col_i > 0:
                ax_ism.axvline(col_i - 0.5, color=TEXT, linewidth=0.6, alpha=0.35)
            if col_i < len(codons_info):
                aa_lbl = codons_info[col_i]["aa3"]
                cod_num = codons_info[col_i]["codon_num"]
                is_hot_cod = is_hbb_ism and cod_num == 7
                ax_ism.text(col_i + 1.0, -0.75, f"{aa_lbl}{cod_num}", color=VOLT if is_hot_cod else MUTED,
                            fontsize=7.6, fontweight="bold" if is_hot_cod else "normal", ha="center", va="bottom")

        # Highlight Codon 7 (HbS/HbC) box when HBB ISM
        if is_hbb_ism and 19 in ism["positions"] and 21 in ism["positions"]:
            x0 = ism["positions"].index(19) - 0.5
            rect = patches.Rectangle((x0, -0.5), 3.0, 4.0, linewidth=2.2, edgecolor=VOLT, facecolor="none", zorder=6)
            ax_ism.add_patch(rect)

        ax_ism.set_yticks(range(len(bases)))
        ax_ism.set_yticklabels(bases, color=TEXT, fontsize=9.5, fontweight="bold")
        ax_ism.set_xticks(range(len(ism["positions"])))
        ax_ism.set_xticklabels([f"{rb}\n{p}" for rb, p in zip(ism["ref_bases"], ism["positions"])],
                               color=TEXT, fontsize=6.8)
        cbar3 = fig.colorbar(im_ism, ax=ax_ism, fraction=0.018, pad=0.015)
        cbar3.ax.tick_params(colors=MUTED, labelsize=7.8)
        cbar3.set_label("L2 Sapma", color=MUTED, fontsize=8.2)

        # Panel D: Focused MLM ΔPLL Saturation Matrix + Stats
        ax_mlm = fig.add_subplot(gs_bot[1, 0])
        st = ism.get("stats", {})
        mw_p = st.get("mann_whitney_p")
        p_txt = f"p={mw_p:.4f}" if isinstance(mw_p, (int, float)) else "p=N/A"
        if ism.get("mlm_core_positions"):
            _style_ax(
                ax_mlm,
                f"D. Çekirdek Pencere (CDS {ism['mlm_core_positions'][0]}–{ism['mlm_core_positions'][-1]}): "
                f"DNABERT-2 MLM ΔPLL/bp Haritası (tam pencere, nükleotit başına) | "
                f"NonSyn Ort L2={st.get('nonsynonymous_mean_l2', 0.0):.4f} vs "
                f"Syn={st.get('synonymous_mean_l2', 0.0):.4f} ({p_txt})"
            )
            ax_mlm.grid(False)
            mlm_mat = np.array(ism["mlm_delta_pll_matrix"], dtype=float)
            # Per-bp deltas are ~1e-3, so a fixed floor of 0.5 would flatten the map
            # and "%+.1f" would print every cell as +0.0. Scale both to the data.
            data_max = max(abs(float(np.min(mlm_mat))), abs(float(np.max(mlm_mat))))
            vmax = data_max if data_max > 0 else 1.0
            cell_fmt = "{:+.1f}" if data_max >= 1.0 else ("{:+.3f}" if data_max >= 0.01 else "{:+.1e}")
            im_mlm = ax_mlm.imshow(mlm_mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")

            for c_i, (p, rb) in enumerate(zip(ism["mlm_core_positions"], ism["mlm_core_ref_bases"])):
                for r_i, alt_b in enumerate(bases):
                    if alt_b == rb:
                        ax_mlm.text(c_i, r_i, "REF", ha="center", va="center", color=BG, fontsize=6.8, fontweight="bold",
                                    bbox=dict(boxstyle="round,pad=0.12", facecolor=CYAN, edgecolor="none"))
                    else:
                        val = mlm_mat[r_i, c_i]
                        txt_c = TEXT if abs(val) > vmax * 0.45 else "#0F172A"
                        ax_mlm.text(c_i, r_i, cell_fmt.format(val), ha="center", va="center", color=txt_c, fontsize=6.1, fontweight="bold")

            # Highlight exact HbS (CDS 20, T) and HbC (CDS 19, A) cells for HBB
            if is_hbb_ism:
                for target_p, target_b in [(20, "T"), (19, "A")]:
                    if target_p in ism["mlm_core_positions"] and target_b in bases:
                        cx = ism["mlm_core_positions"].index(target_p)
                        ry = bases.index(target_b)
                        ax_mlm.add_patch(patches.Rectangle((cx - 0.48, ry - 0.48), 0.96, 0.96,
                                                           lw=2.0, edgecolor=VOLT, facecolor="none", zorder=5))

            ax_mlm.set_yticks(range(len(bases)))
            ax_mlm.set_yticklabels(bases, color=TEXT, fontsize=9.5, fontweight="bold")
            ax_mlm.set_xticks(range(len(ism["mlm_core_positions"])))
            ax_mlm.set_xticklabels([f"{rb} ({p})" for rb, p in zip(ism["mlm_core_ref_bases"], ism["mlm_core_positions"])],
                                   color=TEXT, fontsize=8.0, fontweight="bold")
            cbar4 = fig.colorbar(im_mlm, ax=ax_mlm, fraction=0.018, pad=0.015)
            cbar4.ax.tick_params(colors=MUTED, labelsize=7.8)
            cbar4.set_label("ΔPLL", color=MUTED, fontsize=8.2)
        else:
            _draw_empty_panel(ax_mlm, "D. Çekirdek Pencere MLM ΔPLL Haritası", "MLM çekirdek matrisi hesaplanmadı.")
    else:
        ax_ism_empty = fig.add_subplot(gs_bot[:, 0])
        _draw_empty_panel(
            ax_ism_empty,
            "C–D. In-Silico Doygunluk Mutagenezi (ISM)",
            "ISM taraması bu çalıştırmada atlandı veya hedef gen (ör. HBB) mevcut gen panelinde yer almıyor.",
        )

    fig.savefig(out_path, dpi=300, facecolor=BG)
    plt.close(fig)


def _lerp_rgb(c1: str, c2: str, t: float) -> Tuple[float, float, float]:
    r1 = mcolors.to_rgb(c1)
    r2 = mcolors.to_rgb(c2)
    t = max(0.0, min(1.0, t))
    return (r1[0] + (r2[0] - r1[0]) * t, r1[1] + (r2[1] - r1[1]) * t, r1[2] + (r2[2] - r1[2]) * t)


def _draw_3d_helix_panel(ax: plt.Axes, aln: Dict[str, Any], title: str) -> None:
    """Depth-shaded 3D double helix highlighting conserved pairs vs SNPs/InDels."""
    ax.set_facecolor(CARD)
    for sp in ax.spines.values():
        sp.set_color(BORDER)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, color=TEXT, fontsize=11.0, fontweight="bold", pad=8, loc="left")

    a_seq = aln.get("aligned_a", "")
    b_seq = aln.get("aligned_b", "")
    n_tot = min(len(a_seq), len(b_seq))
    if n_tot == 0:
        _draw_empty_panel(ax, title, "Hizalama dizisi boş.")
        return

    max_rungs = 42

    # Prioritize showing variant positions + evenly sampled backbone
    var_idxs = [v["pos"] - 1 for v in aln.get("variants", []) if 0 <= v["pos"] - 1 < n_tot]
    if n_tot <= max_rungs:
        idxs = list(range(n_tot))
    else:
        base_set = set(np.linspace(0, n_tot - 1, max_rungs, dtype=int).tolist())
        base_set.update(var_idxs[:12])
        idxs = sorted(base_set)[:max_rungs]

    n_rungs = len(idxs)
    xs = np.linspace(0.5, 9.5, 420)
    turns = 2.6
    amp = 1.05
    phase = (xs - 0.5) / 9.0 * turns * 2 * math.pi
    y1 = np.sin(phase) * amp
    z1 = np.cos(phase)
    y2 = np.sin(phase + math.pi) * amp
    z2 = np.cos(phase + math.pi)

    # Smooth depth-shaded ribbons
    for ys, zs, dark_c, bright_c in [
        (y1, z1, "#0B4F6C", CYAN),
        (y2, z2, "#4C1D95", VIOLET),
    ]:
        pts = np.array([xs, ys]).T.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        z_mid = 0.5 * (zs[:-1] + zs[1:])
        cols = [_lerp_rgb(dark_c, bright_c, (zm + 1) / 2) for zm in z_mid]
        lws = 2.4 + 2.6 * ((z_mid + 1) / 2)
        lc = LineCollection(segs, colors=cols, linewidths=lws, zorder=3, capstyle="round")
        ax.add_collection(lc)

    # Base-pair rungs
    rung_xs = np.linspace(0.75, 9.25, n_rungs) if n_rungs > 1 else np.array([5.0])
    labeled_xs: List[float] = []
    for rx, seq_i in zip(rung_xs, idxs):
        ph = (rx - 0.5) / 9.0 * turns * 2 * math.pi
        ry1 = math.sin(ph) * amp
        ry2 = math.sin(ph + math.pi) * amp
        b1 = a_seq[seq_i]
        b2 = b_seq[seq_i]
        is_var = b1 != b2
        is_gap = (b1 == "-" or b2 == "-")
        if is_gap:
            col = CORAL
            lw = 3.2
        elif is_var:
            col = VOLT
            lw = 3.4
        else:
            col = "#334155"
            lw = 1.5

        ax.plot([rx, rx], [ry1, ry2], color=col, linewidth=lw, alpha=0.95 if is_var else 0.6, zorder=4 if is_var else 2)
        ax.scatter([rx, rx], [ry1, ry2], s=36 if is_var else 14, color=col, edgecolors=BG, linewidths=0.5, zorder=5 if is_var else 3)
        if is_var and len(labeled_xs) < 8 and all(abs(rx - px) >= 0.72 for px in labeled_xs):
            labeled_xs.append(float(rx))
            lbl_y = max(ry1, ry2) + 0.34 if len(labeled_xs) % 2 == 1 else min(ry1, ry2) - 0.36
            ax.text(rx, lbl_y, f"#{seq_i+1}\n{b1}→{b2}", color=col, fontsize=7.3, fontweight="bold",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.16", facecolor=BG, edgecolor=col, lw=0.8, alpha=0.92),
                    zorder=7)

    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(-1.85, 1.85)
    sem = aln.get("dnabert2_semantics", {})
    cos_txt = f"{sem['cosine_similarity']:.4f}" if "cosine_similarity" in sem else "N/A"
    ax.text(
        0.02, 0.05,
        f"{aln['id1']} vs {aln['id2']}  |  Özdeşlik: %{aln['identity_pct']:.2f}  |  SNP: {aln['snp_count']}  |  InDel: {aln['indel_count']}  |  DNABERT-2 Cos: {cos_txt}",
        transform=ax.transAxes, color=TEXT, fontsize=8.4, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=BORDER, alpha=0.9),
    )


def plot_alignment_and_3d_helix(bundle: Dict[str, Any], out_path: Path) -> None:
    """Figure 4: 3D Double Helix Mutation Map + Classical Identity vs DNABERT-2 Semantics."""
    _setup_rc()
    alns = bundle.get("alignments", {})

    fig = plt.figure(figsize=(16, 10.2), facecolor=BG)
    if not alns:
        ax = fig.add_subplot(111)
        _draw_empty_panel(
            ax,
            "Çiftli Hizalama, 3B DNA Sarmal Varyant Haritası ve Evrimsel vs Derin Anlam Karşılaştırması",
            "Bu çalıştırmada çiftli hizalama verisi üretilmedi.",
        )
        fig.savefig(out_path, dpi=300, facecolor=BG)
        plt.close(fig)
        return

    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.2, 1.0],
                          hspace=0.34, wspace=0.22, left=0.06, right=0.96, top=0.86, bottom=0.07)

    fig.suptitle(
        "Çiftli Hizalama, 3B DNA Sarmal Varyant Haritası ve Evrimsel vs Derin Anlam Karşılaştırması",
        color=TEXT, fontsize=15.5, fontweight="bold", y=0.962,
    )
    fig.text(
        0.5, 0.926,
        "BioPython PairwiseAligner (SNP, InDel, Ti/Tv, Jukes-Cantor, Kodon Etkisi) + DNABERT-2 Semantik Benzerlik",
        color=MUTED, fontsize=10, ha="center",
    )

    keys = list(alns.keys())
    # Panel A (Top Left): 3D Double Helix for Clinical HbS or first available
    primary_key = "clinical_HBB_WT_vs_HbS" if "clinical_HBB_WT_vs_HbS" in alns else keys[0]
    ax_h1 = fig.add_subplot(gs[0, 0])
    title_1 = (
        "A. 3B Çift Sarmal Varyant Haritası (HBB Sağlıklı vs Orak Hücre HbS)"
        if primary_key == "clinical_HBB_WT_vs_HbS"
        else f"A. 3B Çift Sarmal Varyant Haritası ({alns[primary_key]['id1']} vs {alns[primary_key]['id2']})"
    )
    _draw_3d_helix_panel(ax_h1, alns[primary_key], title_1)

    # Panel C (Bottom Left): 3D Double Helix for Two-Humans Comparison or Paralog or secondary
    remaining = [k for k in keys if k != primary_key]
    if "two_humans_comparison" in remaining:
        second_key: Optional[str] = "two_humans_comparison"
    elif "paralog_HBB_vs_HBD" in remaining:
        second_key = "paralog_HBB_vs_HBD"
    elif remaining:
        second_key = remaining[0]
    else:
        second_key = None

    ax_h2 = fig.add_subplot(gs[1, 0])
    if second_key is not None:
        if second_key == "two_humans_comparison":
            src_name = Path(alns[second_key]["source_file"]).name if alns[second_key].get("source_file") else f"{alns[second_key]['id1']} vs {alns[second_key]['id2']}"
            title_2 = f"C. İki Birey Gen Karşılaştırması 3B Sarmalı ({src_name})"
        else:
            title_2 = f"C. 3B Sarmal Karşılaştırması ({alns[second_key]['id1']} vs {alns[second_key]['id2']})"
        _draw_3d_helix_panel(ax_h2, alns[second_key], title_2)
    else:
        _draw_empty_panel(ax_h2, "C. İkinci Çiftli Hizalama 3B Sarmalı", "Yalnızca tek çiftli hizalama mevcut.")

    # Panel B (Top Right): Classical Alignment Identity % vs DNABERT-2 Semantic Similarity %
    ax_cmp = fig.add_subplot(gs[0, 1])
    _style_ax(ax_cmp, "B. Klasik Hizalama Özdeşliği (%) vs DNABERT-2 Semantik Benzerliği (%)",
              ylabel="Benzerlik / Özdeşlik (%)")
    pretty_names = {
        "paralog_HBB_vs_HBD": "HBB vs HBD\n(Yakın Paralog)",
        "superfamily_HBB_vs_HBA1": "HBB vs HBA1\n(Uzak Paralog)",
        "clinical_HBB_WT_vs_HbS": "HBB WT vs HbS\n(Orak Hücre)",
        "two_humans_comparison": "İki Birey\n(FASTA)",
    }
    x = np.arange(len(keys))
    w = min(0.34, 0.72 / 2.0)
    id_vals = [alns[k]["identity_pct"] for k in keys]
    db_vals = [alns[k].get("dnabert2_semantics", {}).get("cosine_similarity", 0.0) * 100.0 for k in keys]

    b1 = ax_cmp.bar(x - w / 2, id_vals, w, color=CYAN, label="Klasik Dizi Özdeşliği (%)")
    b2 = ax_cmp.bar(x + w / 2, db_vals, w, color=VOLT, label="DNABERT-2 Kosinüs Benzerliği (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_cmp.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%",
                        color=TEXT, fontsize=8.0, ha="center", va="bottom", fontweight="bold")
    ax_cmp.set_xticks(x)
    ax_cmp.set_xticklabels([pretty_names.get(k, f"{alns[k]['id1']}\nvs {alns[k]['id2']}") for k in keys],
                           color=TEXT, fontsize=8.5, fontweight="bold")
    ax_cmp.set_ylim(0, 124)
    ax_cmp.legend(loc="upper center", ncol=2, frameon=True, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.0)

    # Panel D (Bottom Right): Sliding Similarity across Globin Paralogs or available alignments
    ax_slide = fig.add_subplot(gs[1, 1])
    globin_specs = [
        ("paralog_HBB_vs_HBD", "HBB vs HBD (Beta/Delta Paralog)", EMERALD),
        ("superfamily_HBB_vs_HBA1", "HBB vs HBA1 (Beta/Alfa Süper-Aile)", CORAL),
    ]
    available_globins = [(k, lbl, col) for k, lbl, col in globin_specs if k in alns and alns[k].get("sliding_similarity", {}).get("x")]
    if available_globins:
        slide_specs = available_globins
        slide_title = "D. Globin Paralogları Boyunca Kayan Pencere Korunum Profili"
    else:
        palette_fb = [EMERALD, CORAL, CYAN]
        slide_specs = [
            (k, f"{alns[k]['id1']} vs {alns[k]['id2']}", palette_fb[i % len(palette_fb)])
            for i, k in enumerate(keys[:3])
            if alns[k].get("sliding_similarity", {}).get("x")
        ]
        slide_title = "D. Hizalama Boyunca Kayan Pencere Korunum Profili"

    if slide_specs:
        _style_ax(ax_slide, slide_title, xlabel="Hizalama Pozisyonu (bp)", ylabel="Yerel Özdeşlik (%)")
        for key, lbl, col in slide_specs:
            sl = alns[key]["sliding_similarity"]
            ax_slide.plot(sl["x"], sl["y"], color=col, linewidth=2.1, label=f"{lbl} (Ort: %{alns[key]['identity_pct']:.1f})")
            ax_slide.fill_between(sl["x"], sl["y"], alpha=0.14, color=col)
        ax_slide.set_ylim(0, 108)
        ax_slide.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.0)
    else:
        _draw_empty_panel(ax_slide, "D. Kayan Pencere Korunum Profili", "Kayan pencere benzerlik verisi yok.")

    fig.savefig(out_path, dpi=300, facecolor=BG)
    plt.close(fig)


def plot_codon_rscu_and_lora(bundle: Dict[str, Any], out_path: Path) -> None:
    """Figure 5: RSCU Codon Bias Heatmap + PEFT LoRA Training Curves + Amino Acid Composition."""
    _setup_rc()
    genes = bundle.get("genes", [])
    lora = bundle.get("lora_benchmark", {})

    fig = plt.figure(figsize=(16, 10.2), facecolor=BG)
    if not genes:
        ax = fig.add_subplot(111)
        _draw_empty_panel(ax, "Kodon Kullanım Eğilimi (RSCU) ve PEFT LoRA", "Gen paneli verisi bulunamadı.")
        fig.savefig(out_path, dpi=300, facecolor=BG)
        plt.close(fig)
        return

    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0],
                          hspace=0.36, wspace=0.24, left=0.06, right=0.96, top=0.86, bottom=0.08)

    fig.suptitle(
        "Kodon Kullanım Eğilimi (RSCU), Amino Asit Profili ve PEFT LoRA İnce Ayar Dinamikleri",
        color=TEXT, fontsize=15.5, fontweight="bold", y=0.962,
    )
    fig.text(
        0.5, 0.926,
        f"Göreceli Eşanlamlı Kodon Kullanımı (RSCU) • {bundle['metadata']['gpu_name']} üzerinde DNABERT-2 LoRA adaptasyonu",
        color=MUTED, fontsize=10, ha="center",
    )

    # Panel A (Left full height): Top variable RSCU codons heatmap across genes
    ax_rscu = fig.add_subplot(gs[:, 0])
    all_codons = sorted(set(c for g in genes for c in g.get("codon_usage", {}).get("rscu", {}).keys()))
    cand_codons = [c for c in all_codons if c not in ("ATG", "TGG")]
    if cand_codons:
        _style_ax(ax_rscu, "A. En Değişken 28 Kodonun RSCU Isı Haritası (GC3 Tercihi)")
        ax_rscu.grid(False)
        var_codons = sorted(
            cand_codons,
            key=lambda c: (
                float(np.std([g["codon_usage"]["rscu"].get(c, 0.0) for g in genes])),
                float(np.mean([g["codon_usage"]["rscu"].get(c, 0.0) for g in genes])),
            ),
            reverse=True,
        )[:28]

        mat = np.array([[g["codon_usage"]["rscu"].get(c, 0.0) for g in genes] for c in var_codons], dtype=float)
        im = ax_rscu.imshow(mat, cmap="viridis", aspect="auto", vmin=0.0, vmax=max(2.5, float(np.max(mat))))
        ax_rscu.set_xticks(range(len(genes)))
        ax_rscu.set_xticklabels([g["symbol"] for g in genes], color=TEXT, fontsize=9.2, fontweight="bold")
        ax_rscu.set_yticks(range(len(var_codons)))
        ax_rscu.set_yticklabels([f"{c} ({'GC3' if c[2] in 'GC' else 'AT3'})" for c in var_codons],
                                color=TEXT, fontsize=7.6)
        for i in range(len(var_codons)):
            for j in range(len(genes)):
                val = mat[i, j]
                txt_c = BG if val > 1.8 else TEXT
                ax_rscu.text(j, i, f"{val:.1f}", ha="center", va="center", color=txt_c, fontsize=7.0)
        cbar = fig.colorbar(im, ax=ax_rscu, fraction=0.035, pad=0.025)
        cbar.ax.tick_params(colors=MUTED, labelsize=8.0)
        cbar.set_label("RSCU (1.0 = Tarafsız)", color=MUTED, fontsize=8.5)
    else:
        _draw_empty_panel(ax_rscu, "A. RSCU Isı Haritası", "Kodon kullanım (RSCU) verisi bulunamadı.")

    # Panel B (Top Right): PEFT LoRA Training History
    ax_lora = fig.add_subplot(gs[0, 1])
    if lora.get("status") == "ok" and lora.get("history"):
        _style_ax(
            ax_lora,
            f"B. DNABERT-2 PEFT LoRA Eğitimi (r={lora['lora_r']}, Eğitilebilir: %{lora['trainable_pct']})",
            xlabel="Epoch", ylabel="Loss / Skor",
        )
        hist = lora["history"]
        eps = [h["epoch"] for h in hist]
        ax_lora.plot(eps, [h["train_loss"] for h in hist], color=CORAL, marker="o", lw=2.0, label="Eğitim Kaybı (Loss)")
        ax_lora.plot(eps, [h["val_loss"] for h in hist], color=AMBER, marker="s", lw=2.0, linestyle="--", label="Doğrulama Kaybı")
        ax_lora.plot(eps, [h["val_macro_f1"] for h in hist], color=CYAN, marker="^", lw=2.2, label="Doğrulama Macro-F1")
        ax_lora.plot(eps, [h["val_roc_auc"] for h in hist], color=VOLT, marker="D", lw=2.2, label="Doğrulama ROC-AUC")
        tm = lora["test_metrics"]
        ax_lora.text(
            0.03, 0.04,
            f"Test Sonucu ({lora['elapsed_sec']}s GPU): Acc={tm['accuracy']:.3f} | F1={tm['macro_f1']:.3f} | MCC={tm['mcc']:.3f} | AUC={tm['roc_auc']:.3f}",
            transform=ax_lora.transAxes, color=TEXT, fontsize=7.9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=VOLT, lw=0.9, alpha=0.92),
            zorder=6,
        )
        max_curve = max(
            [1.0] + [max(h["train_loss"], h["val_loss"], h["val_macro_f1"], h["val_roc_auc"]) for h in hist]
        )
        ax_lora.set_ylim(-0.22, max(1.28, max_curve * 1.24))
        ax_lora.axhline(0.0, color=BORDER, linewidth=0.9, linestyle="-", alpha=0.8)
        ax_lora.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
        ax_lora.legend(loc="upper center", ncol=2, frameon=True, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=7.6)
    else:
        _draw_empty_panel(
            ax_lora,
            "B. PEFT LoRA İnce Ayar Durumu",
            f"PEFT LoRA ince ayarı çalıştırılmadı (Durum: {lora.get('status', 'atlandı')}).",
        )

    # Panel C (Bottom Right): Top Amino Acid Composition across Genes
    ax_aa = fig.add_subplot(gs[1, 1])
    all_aas = sorted(set(aa for g in genes for aa in g.get("codon_usage", {}).get("aa_pct", {}).keys()))
    if all_aas:
        _style_ax(ax_aa, "C. Protein Amino Asit Bileşimi (En Yaygın 10 Kalıntı, %)",
                  xlabel="Amino Asit", ylabel="Oran (%)")
        top_aas = sorted(
            all_aas,
            key=lambda a: float(np.mean([g["codon_usage"]["aa_pct"].get(a, 0.0) for g in genes])),
            reverse=True,
        )[:10]
        x = np.arange(len(top_aas))
        bw = min(0.45, 0.8 / max(len(genes), 1))
        for idx, g in enumerate(genes):
            vals = [g["codon_usage"]["aa_pct"].get(a, 0.0) for a in top_aas]
            off = (idx - (len(genes) - 1) / 2.0) * bw
            ax_aa.bar(x + off, vals, bw, color=g["color"], label=g["symbol"], alpha=0.9)
        ax_aa.set_xticks(x)
        ax_aa.set_xticklabels(top_aas, color=TEXT, fontsize=9.2, fontweight="bold")
        ax_aa.legend(loc="upper right", ncol=min(3, max(1, len(genes))), frameon=True, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=7.8)
    else:
        _draw_empty_panel(ax_aa, "C. Protein Amino Asit Bileşimi", "Amino asit bileşim verisi bulunamadı.")

    fig.savefig(out_path, dpi=300, facecolor=BG)
    plt.close(fig)


def discrimination_bar_label(metric: Dict[str, Any]) -> str:
    """Bar label for Figure 06 Panel B: ROC-AUC, p-value and the metric's own n.

    Each score is measured only on the variants where it is defined: the ΔPLL
    family is computed over the MLM core window, so it covers fewer variants
    than the L2 family. Carrying n per bar keeps two bars from being read as
    if they rested on the same variants.
    """
    auc = float(metric["roc_auc"])
    pv = metric.get("mann_whitney_p")
    p_txt = "p=n/a" if pv is None else (f"p={pv:.1e}" if pv < 1e-3 else f"p={pv:.3f}")
    n_pos = metric.get("n_positive")
    n_neg = metric.get("n_negative")
    if n_pos is None or n_neg is None:
        return f"{auc:.3f}  ({p_txt})"
    return f"{auc:.3f}  ({p_txt}, n={int(n_pos) + int(n_neg)})"


def plot_method_validation(bundle: Dict[str, Any], out_path: Path) -> None:
    """Figure 06 — what the methodology fix cost, and what the scores are really worth.

    Panel A puts the optimistic random-fold probe next to the gene-held-out one, so
    the inflation that overlapping windows buy is visible rather than argued.
    Panel B ranks every variant score by how well it separates pathogenic from
    silent mutations. Panel C states the limits the panel size imposes.
    """
    _setup_rc()
    fig = plt.figure(figsize=(18, 7.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.25, 0.9], wspace=0.28,
                          left=0.055, right=0.985, top=0.80, bottom=0.11)
    fig.suptitle(
        "FIGÜR 6 — Metot Doğrulama: Sızıntı Düzeltmesi ve Varyant Skoru Ayrım Gücü",
        color=TEXT, fontsize=16.5, fontweight="bold", x=0.055, ha="left", y=0.955,
    )
    fig.text(
        0.055, 0.885,
        "Çakışan pencereler rastgele bölündüğünde aynı transkriptin komşu parçaları hem eğitimde hem testte yer alır; "
        "soldaki fark bunun şişirdiği kadarıdır.",
        color=MUTED, fontsize=10.2, ha="left",
    )

    manifold = bundle.get("manifold") or {}
    probe = manifold.get("linear_probe_cds_vs_utr") or {}
    leaky = probe.get("leaky_random_cv") or {}

    # ---- Panel A: leaky random CV vs gene-held-out CV --------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    metric_keys = ("accuracy", "macro_f1", "mcc", "roc_auc")
    metric_labels = ["Accuracy", "Macro-F1", "MCC", "ROC-AUC"]
    if probe.get("status") == "ok" and leaky.get("status") == "ok":
        _style_ax(ax_a, "A. Rastgele Kat vs Gen Dışarıda-Bırakmalı CV",
                  ylabel="Metrik değeri (MCC için negatifler 0'a kırpıldı)")
        x = np.arange(len(metric_labels))
        w = 0.38
        leaky_vals = [max(0.0, float(leaky[k])) for k in metric_keys]
        honest_vals = [max(0.0, float(probe[k])) for k in metric_keys]
        ax_a.bar(x - w / 2, leaky_vals, w, color=CORAL, edgecolor=BORDER,
                 label=f"Rastgele {leaky.get('cv_formatted', leaky.get('cv_folds', 5))}-kat (sızıntılı)", zorder=3)
        ax_a.bar(x + w / 2, honest_vals, w, color=CYAN, edgecolor=BORDER,
                 label=f"{probe.get('n_groups', '?')} gen, gen dışarıda-bırakmalı", zorder=3)
        for xi, (lv, hv) in enumerate(zip(leaky_vals, honest_vals)):
            ax_a.text(xi - w / 2, lv + 0.02, f"{lv:.3f}", ha="center", color=CORAL, fontsize=8.4, fontweight="bold")
            ax_a.text(xi + w / 2, hv + 0.02, f"{hv:.3f}", ha="center", color=CYAN, fontsize=8.4, fontweight="bold")
            drop = lv - hv
            if abs(drop) > 0.005:
                ax_a.annotate(
                    f"{-drop:+.3f}", xy=(xi, max(lv, hv) + 0.085), ha="center",
                    color=AMBER, fontsize=8.6, fontweight="bold",
                )
        ax_a.set_xticks(x)
        ax_a.set_xticklabels(metric_labels, color=MUTED)
        ax_a.set_ylim(0, 1.18)
        leg = ax_a.legend(loc="lower left", fontsize=8.4, facecolor=CARD, edgecolor=BORDER, framealpha=0.95)
        for txt in leg.get_texts():
            txt.set_color(TEXT)
    else:
        _draw_empty_panel(ax_a, "A. Rastgele Kat vs Gen Dışarıda-Bırakmalı CV",
                          "Prob karşılaştırması bu koşuda üretilmedi.")

    # ---- Panel B: which variant score actually separates pathogenic from silent ------
    ax_b = fig.add_subplot(gs[0, 1])
    disc = bundle.get("variant_discrimination") or {}
    ranked = disc.get("metrics_ranked") or []
    if disc.get("status") == "ok" and ranked:
        _style_ax(
            ax_b,
            "B. Varyant Skorlarının Ayrım Gücü",
            xlabel="ROC-AUC  —  ISM patojenik vs eşanlamlı; n = metriğin tanımlı olduğu "
                   "varyant sayısı  (0.5 = şanstan ayırt edilemez)",
        )
        names = list(reversed(ranked))
        aucs = [float(disc["metrics"][n]["roc_auc"]) for n in names]
        colors = [EMERALD if a >= 0.6 else (AMBER if a >= 0.5 else CORAL) for a in aucs]
        y = np.arange(len(names))
        ax_b.barh(y, aucs, color=colors, edgecolor=BORDER, height=0.62, zorder=3)
        ax_b.axvline(0.5, color=MUTED, linestyle="--", linewidth=1.3, zorder=4)
        for yi, name in enumerate(names):
            ax_b.text(aucs[yi] + 0.012, yi, discrimination_bar_label(disc["metrics"][name]),
                      va="center", color=TEXT, fontsize=8.6, fontweight="bold")
        ax_b.set_yticks(y)
        ax_b.set_yticklabels(names, color=TEXT, fontsize=9.0)
        ax_b.set_xlim(0.0, max(0.95, max(aucs) + 0.32))
        ax_b.set_ylim(-0.6, len(names) - 0.4)
    else:
        _draw_empty_panel(ax_b, "B. Varyant Skorlarının Ayrım Gücü",
                          "Ayrım analizi için her iki sınıftan yeterli varyant yok.")

    # ---- Panel C: the limits this panel imposes, stated rather than buried -----------
    ax_c = fig.add_subplot(gs[0, 2])
    _style_ax(ax_c, "C. Bu Koşunun Bilinen Sınırları")
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    ax_c.grid(False)

    lora = bundle.get("lora_benchmark") or {}
    notes: List[str] = []
    if probe.get("n_groups"):
        notes.append(f"Panel {probe['n_groups']} genden oluşur; gen dışarıda-bırakmalı CV'nin\ngücü bu sayı ile sınırlıdır.")
    if probe.get("skipped_folds"):
        notes.append(f"{probe['skipped_folds']} kat tek sınıf içerdiği için atlandı.")
    if lora.get("test_genes"):
        notes.append(
            "LoRA bölmesi gen-ayrıktır:\n"
            f"test = {', '.join(lora['test_genes'])}\n"
            f"doğrulama = {', '.join(lora.get('val_genes', []))}"
        )
    clin = (disc.get("clinical") or {})
    if clin.get("status") and clin["status"] != "ok":
        notes.append(
            f"Klinik panel ayrım istatistiği hesaplanamadı\n({clin['status']}): sessiz kontrol sayısı < 3."
        )
    if disc.get("status") == "ok" and ranked:
        best = disc["metrics"][ranked[0]]
        notes.append(
            f"En iyi skor ({ranked[0]}) AUC={float(best['roc_auc']):.3f};\n"
            "klinik karar için yeterli değildir, sıfır-atış\nbir temel çizgidir."
        )
    if not notes:
        notes = ["Bu koşu için kayıtlı sınırlama bulunamadı."]

    ax_c.text(
        0.035, 0.955, "\n\n".join(f"• {n}" for n in notes),
        transform=ax_c.transAxes, color=TEXT, fontsize=9.1, va="top", ha="left", linespacing=1.45,
    )

    fig.savefig(out_path, dpi=300, facecolor=BG)
    plt.close(fig)


def generate_all_figures(bundle: Dict[str, Any], figures_dir: Path) -> List[Path]:
    """Generate all 6 high-DPI publication figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        figures_dir / "01_gen_mimarisi_ve_biyofizik.png",
        figures_dir / "02_dnabert2_embedding_manifoldu.png",
        figures_dir / "03_klinik_varyant_ve_ism_haritasi.png",
        figures_dir / "04_ikili_hizalama_ve_3d_sarmal.png",
        figures_dir / "05_kodon_rscu_ve_lora_egitim.png",
        figures_dir / "06_metot_dogrulama.png",
    ]
    plot_gene_architecture_and_biophysics(bundle, outputs[0])
    plot_dnabert2_manifold(bundle, outputs[1])
    plot_clinical_variants_and_ism(bundle, outputs[2])
    plot_alignment_and_3d_helix(bundle, outputs[3])
    plot_codon_rscu_and_lora(bundle, outputs[4])
    plot_method_validation(bundle, outputs[5])
    return outputs
