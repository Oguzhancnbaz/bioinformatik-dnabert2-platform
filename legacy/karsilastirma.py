import csv
import html
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import requests


# Sonuç klasörünü oluştur (scriptin bulunduğu klasöre göre)
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Karşılaştıracağımız iki biyolojik kayıt
accessions = {
    "TP53": "NM_000546.6",
    "HBB": "NM_000518.5",
}

URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

# Renk paleti (Dark Bioinformatics UI)
BG_DARK = "#0B1021"
CARD_BG = "#121A33"
CARD_BORDER = "#24325E"
TEXT_MAIN = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
COLOR_GC = "#00E5FF"
COLOR_AT = "#FF7A59"
COLOR_TP53 = "#38BDF8"
COLOR_HBB = "#A78BFA"
BASE_COLORS = {
    "G": "#00E5FF",
    "C": "#0EA5E9",
    "A": "#FF7A59",
    "T": "#FBBF24",
}

COMPLEMENT = {"A": "T", "T": "A", "U": "A", "G": "C", "C": "G"}


def compute_gc_profile(sequence: str, bins: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Dizi boyunca kayan pencere ile normalize edilmiş GC% profili hesaplar."""
    n = len(sequence)
    if n == 0:
        return np.array([0, 100]), np.array([0, 0])

    window = max(20, n // 25)
    positions = np.linspace(0, max(0, n - window), bins, dtype=int)
    x_pct = np.linspace(0, 100, bins)
    gc_prof = []
    for start in positions:
        sub = sequence[start : start + window]
        valid = sum(sub.count(b) for b in ("A", "T", "G", "C", "U"))
        gc = (sub.count("G") + sub.count("C")) / valid * 100 if valid else 0.0
        gc_prof.append(gc)
    return x_pct, np.array(gc_prof)


def draw_dna_helix(
    ax: plt.Axes,
    x_center: float,
    record: dict,
    accent_color: str,
    n_rungs: int = 26,
) -> None:
    """Belirtilen eksen üzerinde 3B derinlikli DNA çift sarmalı çizer."""
    gc_pct = record["GC_yuzdesi"]
    seq = record["sequence"]
    gc_rungs = round(n_rungs * (gc_pct / 100.0))

    y_vals = np.linspace(0.8, 9.2, 400)
    freq = 2.15 * np.pi / 4.2
    amp = 0.72

    strand1_x = x_center + amp * np.sin(freq * (y_vals - 0.8))
    strand2_x = x_center + amp * np.sin(freq * (y_vals - 0.8) + np.pi)

    # Basamakları (hidrojen bağları + baz çiftleri) çiz
    rung_ys = np.linspace(1.05, 8.95, n_rungs)
    step = max(1, len(seq) // n_rungs)

    for idx, ry in enumerate(rung_ys):
        phase = freq * (ry - 0.8)
        x1 = x_center + amp * np.sin(phase)
        x2 = x_center + amp * np.sin(phase + np.pi)
        depth = abs(np.sin(phase))

        is_gc = idx < gc_rungs
        rung_color = COLOR_GC if is_gc else COLOR_AT
        alpha = 0.35 + 0.60 * depth
        lw = 2.2 if is_gc else 1.7

        # Hidrojen bağı çizgisi
        ax.plot(
            [x1, x2],
            [ry, ry],
            color=rung_color,
            linewidth=lw,
            alpha=alpha,
            solid_capstyle="round",
            zorder=2,
        )

        # Bağ uçlarında küçük nükleotid düğümleri
        ax.scatter(
            [x1, x2],
            [ry, ry],
            color=rung_color,
            s=18 + 18 * depth,
            alpha=min(1.0, alpha + 0.15),
            edgecolors=BG_DARK,
            linewidths=0.5,
            zorder=4,
        )

        # Geniş görünür basamaklarda renk grubuyla uyumlu baz çifti göster
        if depth > 0.72 and idx % 2 == 0 and (idx * step) < len(seq):
            base = seq[idx * step]
            if is_gc:
                base = base if base in ("G", "C") else ("G" if idx % 4 == 0 else "C")
                pair_label = f"{base}≡{COMPLEMENT[base]}"
            else:
                base = base if base in ("A", "T", "U") else ("A" if idx % 4 == 0 else "T")
                pair_label = f"{base}={COMPLEMENT[base]}"
            ax.text(
                x_center,
                ry,
                pair_label,
                color=TEXT_MAIN,
                fontsize=6.5,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=0.14",
                    facecolor=BG_DARK,
                    edgecolor=rung_color,
                    linewidth=0.6,
                    alpha=0.88,
                ),
                zorder=5,
            )

    # Fosfat-şeker omurgaları (glow katmanları + ana çizgi)
    for glow_w, glow_a in [(9.0, 0.08), (5.5, 0.16), (2.6, 0.95)]:
        ax.plot(strand1_x, y_vals, color=accent_color, linewidth=glow_w, alpha=glow_a, zorder=3)
        ax.plot(strand2_x, y_vals, color="#E2E8F0", linewidth=glow_w * 0.85, alpha=glow_a * 0.9, zorder=3)

    # Üst rozet: Gen adı ve %GC
    ax.text(
        x_center,
        10.25,
        record["Gen"],
        color=TEXT_MAIN,
        fontsize=14,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax.text(
        x_center,
        9.68,
        f"GC: %{gc_pct:.2f}",
        color=BG_DARK,
        fontsize=10.5,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=COLOR_GC, edgecolor="none"),
    )

    # Alt bilgi: Erişim kodu ve uzunluk
    ax.text(
        x_center,
        0.22,
        f"{record['Erisim_kodu']}\n{record['Dizi_uzunlugu']:,} bp",
        color=TEXT_MUTED,
        fontsize=8.5,
        ha="center",
        va="center",
        linespacing=1.35,
    )


def create_matplotlib_figure(records: list[dict], out_path: Path) -> None:
    """DNA çift sarmalı, baz dağılımı, özet kartı ve GC profili içeren grafiği oluşturur."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(14, 9), facecolor=BG_DARK)
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.55, 0.85],
        width_ratios=[1.15, 1.0],
        hspace=0.28,
        wspace=0.20,
        left=0.05,
        right=0.96,
        top=0.88,
        bottom=0.08,
    )

    fig.suptitle(
        "TP53 ve HBB Genleri: DNA Çift Sarmalı & GC Yapısal Karşılaştırması",
        color=TEXT_MAIN,
        fontsize=16,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.918,
        "NCBI RefSeq dizilerinden hesaplanan GC oranı, baz bileşimi ve dizi boyunca GC yoğunluk profili",
        color=TEXT_MUTED,
        fontsize=10,
        ha="center",
    )

    # 1. Panel: DNA Çift Sarmalı Karşılaştırması
    ax_dna = fig.add_subplot(gs[0, 0], facecolor=CARD_BG)
    for spine in ax_dna.spines.values():
        spine.set_color(CARD_BORDER)
        spine.set_linewidth(1.2)
    ax_dna.set_xticks([])
    ax_dna.set_yticks([])
    ax_dna.set_xlim(0.2, 5.8)
    ax_dna.set_ylim(-1.15, 10.85)

    helix_centers = [1.65, 4.35]
    accents = [COLOR_TP53, COLOR_HBB]
    for idx, rec in enumerate(records[:2]):
        draw_dna_helix(ax_dna, helix_centers[idx], rec, accents[idx])

    # Sarmal lejantı
    legend_handles = [
        patches.Patch(color=COLOR_GC, label="G ≡ C (3 H-bağı)"),
        patches.Patch(color=COLOR_AT, label="A = T/U (2 H-bağı)"),
    ]
    ax_dna.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        frameon=True,
        facecolor=BG_DARK,
        edgecolor=CARD_BORDER,
        labelcolor=TEXT_MAIN,
        fontsize=8.5,
    )

    # 2. Panel (Sağ Üst): Nükleotid Dağılımı + Biyolojik Özet
    gs_right = gs[0, 1].subgridspec(2, 1, height_ratios=[1.1, 0.95], hspace=0.25)

    ax_bases = fig.add_subplot(gs_right[0], facecolor=CARD_BG)
    for spine in ax_bases.spines.values():
        spine.set_color(CARD_BORDER)
    ax_bases.set_title("Nükleotid Bileşimi (%)", color=TEXT_MAIN, fontsize=11, fontweight="bold", pad=10)

    y_pos = np.arange(len(records))
    left_acc = np.zeros(len(records))
    for base in ("G", "C", "A", "T"):
        vals = np.array([r["base_pct"][base] for r in records])
        bars = ax_bases.barh(
            y_pos,
            vals,
            left=left_acc,
            height=0.46,
            color=BASE_COLORS[base],
            edgecolor=BG_DARK,
            linewidth=1.2,
            label=base if base != "T" else "T/U",
        )
        for bar, val in zip(bars, vals):
            if val >= 8:
                ax_bases.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{base}\n%{val:.1f}",
                    color=BG_DARK if base in ("G", "T") else TEXT_MAIN,
                    fontsize=7.5,
                    fontweight="bold",
                    ha="center",
                    va="center",
                )
        left_acc += vals

    ax_bases.set_yticks(y_pos)
    ax_bases.set_yticklabels([r["Gen"] for r in records], color=TEXT_MAIN, fontsize=10.5, fontweight="bold")
    ax_bases.set_xlim(0, 100)
    ax_bases.tick_params(axis="x", colors=TEXT_MUTED, labelsize=8.5)
    ax_bases.invert_yaxis()

    # Sağ Alt: Biyolojik Karşılaştırma Özeti Kartı
    ax_info = fig.add_subplot(gs_right[1], facecolor=CARD_BG)
    for spine in ax_info.spines.values():
        spine.set_color(CARD_BORDER)
    ax_info.set_xticks([])
    ax_info.set_yticks([])

    if len(records) >= 2:
        r1, r2 = records[0], records[1]
        gc_diff = abs(r1["GC_yuzdesi"] - r2["GC_yuzdesi"])
        richer = r1["Gen"] if r1["GC_yuzdesi"] >= r2["GC_yuzdesi"] else r2["Gen"]
        len_ratio = max(r1["Dizi_uzunlugu"], r2["Dizi_uzunlugu"]) / max(
            1, min(r1["Dizi_uzunlugu"], r2["Dizi_uzunlugu"])
        )
        longer = r1["Gen"] if r1["Dizi_uzunlugu"] >= r2["Dizi_uzunlugu"] else r2["Gen"]

        summary_text = (
            f"BİYOLOJİK KARŞILAŞTIRMA ÖZETİ\n"
            f"• GC Farkı (ΔGC): %{gc_diff:.2f}  ({richer} daha GC-zengin)\n"
            f"• Uzunluk Oranı: {longer} yaklaşık {len_ratio:.2f}× daha uzun\n"
            f"• Yapısal Not: G≡C çiftleri 3 hidrojen bağı içerdiği için\n"
            f"  yüksek GC oranı daha yüksek termal kararlılık sağlar."
        )
    else:
        summary_text = "Karşılaştırma için en az iki gen kaydı gereklidir."

    ax_info.text(
        0.05,
        0.5,
        summary_text,
        color=TEXT_MAIN,
        fontsize=9.2,
        va="center",
        ha="left",
        linespacing=1.65,
    )

    # 3. Panel (Alt Tam Genişlik): Gen Boyunca GC Yoğunluğu Dalga Profili
    ax_prof = fig.add_subplot(gs[1, :], facecolor=CARD_BG)
    for spine in ax_prof.spines.values():
        spine.set_color(CARD_BORDER)

    for idx, rec in enumerate(records[:2]):
        color = accents[idx]
        x_pct, gc_prof = compute_gc_profile(rec["sequence"])
        ax_prof.plot(x_pct, gc_prof, color=color, linewidth=2.2, label=f"{rec['Gen']} (Ort: %{rec['GC_yuzdesi']:.2f})")
        ax_prof.fill_between(x_pct, gc_prof, alpha=0.14, color=color)
        ax_prof.axhline(rec["GC_yuzdesi"], color=color, linestyle="--", linewidth=1.0, alpha=0.55)

    ax_prof.set_title(
        "Dizi Boyunca GC Yoğunluğu Dalga Profili (Kayan Pencere)",
        color=TEXT_MAIN,
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax_prof.set_xlabel("Normalize Edilmiş Gen Pozisyonu (%)", color=TEXT_MUTED, fontsize=9.5)
    ax_prof.set_ylabel("GC Oranı (%)", color=TEXT_MUTED, fontsize=9.5)
    ax_prof.set_xlim(0, 100)
    ax_prof.grid(color=CARD_BORDER, linestyle=":", linewidth=0.7, alpha=0.7)
    ax_prof.tick_params(colors=TEXT_MUTED, labelsize=8.5)
    ax_prof.legend(
        loc="upper right",
        frameon=True,
        facecolor=BG_DARK,
        edgecolor=CARD_BORDER,
        labelcolor=TEXT_MAIN,
        fontsize=9,
    )

    fig.savefig(out_path, dpi=300, facecolor=BG_DARK)
    plt.close(fig)


def create_interactive_html(records: list[dict], out_path: Path) -> None:
    """Fareyle üzerine gelince baz çifti detaylarını gösteren interaktif SVG/HTML üretir."""
    svg_blocks = []
    for rec, accent in zip(records[:2], [COLOR_TP53, COLOR_HBB]):
        n_rungs = 24
        gc_rungs = round(n_rungs * (rec["GC_yuzdesi"] / 100.0))
        seq = rec["sequence"]
        step = max(1, len(seq) // n_rungs)

        rung_svgs = []
        pts1, pts2 = [], []
        for i in range(180):
            t = i / 179.0
            y = 40 + t * 340
            phase = t * 2.2 * np.pi
            x1 = 130 + 55 * np.sin(phase)
            x2 = 130 + 55 * np.sin(phase + np.pi)
            pts1.append(f"{x1:.1f},{y:.1f}")
            pts2.append(f"{x2:.1f},{y:.1f}")

        for idx in range(n_rungs):
            t = (idx + 0.5) / n_rungs
            y = 40 + t * 340
            phase = t * 2.2 * np.pi
            x1 = 130 + 55 * np.sin(phase)
            x2 = 130 + 55 * np.sin(phase + np.pi)
            is_gc = idx < gc_rungs
            color = COLOR_GC if is_gc else COLOR_AT
            pos = min(len(seq) - 1, idx * step)
            base = seq[pos] if seq else "N"
            comp = COMPLEMENT.get(base, "N")
            bond_txt = "G≡C (3 H-bağı)" if is_gc else "A=T (2 H-bağı)"
            tooltip = html.escape(f"{rec['Gen']} | Pozisyon ~{pos + 1:,} | Örnek: {base}-{comp} | {bond_txt}")
            rung_svgs.append(
                f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" '
                f'stroke="{color}" stroke-width="4" stroke-linecap="round" class="rung">'
                f"<title>{tooltip}</title></line>"
                f'<circle cx="{x1:.1f}" cy="{y:.1f}" r="4" fill="{color}"><title>{tooltip}</title></circle>'
                f'<circle cx="{x2:.1f}" cy="{y:.1f}" r="4" fill="{color}"><title>{tooltip}</title></circle>'
            )

        bp = rec["base_pct"]
        svg_blocks.append(
            f"""
            <div class="card">
              <div class="gene-header">
                <span class="gene-name" style="color:{accent}">{html.escape(rec['Gen'])}</span>
                <span class="gc-badge">GC: %{rec['GC_yuzdesi']:.2f}</span>
              </div>
              <div class="meta">{html.escape(rec['Erisim_kodu'])} • {rec['Dizi_uzunlugu']:,} bp</div>
              <svg viewBox="0 0 260 410" class="helix-svg">
                {''.join(rung_svgs)}
                <polyline fill="none" stroke="{accent}" stroke-width="3.5" points="{' '.join(pts1)}" />
                <polyline fill="none" stroke="#E2E8F0" stroke-width="3" points="{' '.join(pts2)}" />
              </svg>
              <div class="bar-wrap">
                <div class="seg" style="width:{bp['G']:.2f}%;background:{BASE_COLORS['G']}" title="G: %{bp['G']:.2f}">G {bp['G']:.1f}%</div>
                <div class="seg" style="width:{bp['C']:.2f}%;background:{BASE_COLORS['C']}" title="C: %{bp['C']:.2f}">C {bp['C']:.1f}%</div>
                <div class="seg" style="width:{bp['A']:.2f}%;background:{BASE_COLORS['A']}" title="A: %{bp['A']:.2f}">A {bp['A']:.1f}%</div>
                <div class="seg" style="width:{bp['T']:.2f}%;background:{BASE_COLORS['T']};color:#0B1021" title="T/U: %{bp['T']:.2f}">T {bp['T']:.1f}%</div>
              </div>
            </div>
            """
        )

    html_content = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<title>TP53 ve HBB DNA Sarmal Karşılaştırması</title>
<style>
  body {{ margin: 0; padding: 28px; background: {BG_DARK}; color: {TEXT_MAIN}; font-family: 'Segoe UI', sans-serif; }}
  h1 {{ text-align: center; margin-bottom: 6px; font-size: 24px; }}
  .sub {{ text-align: center; color: {TEXT_MUTED}; margin-bottom: 24px; font-size: 14px; }}
  .grid {{ display: flex; gap: 24px; justify-content: center; flex-wrap: wrap; }}
  .card {{ background: {CARD_BG}; border: 1px solid {CARD_BORDER}; border-radius: 14px; padding: 18px 22px; width: 320px; box-shadow: 0 10px 30px rgba(0,0,0,0.35); }}
  .gene-header {{ display: flex; justify-content: space-between; align-items: center; }}
  .gene-name {{ font-size: 22px; font-weight: 700; }}
  .gc-badge {{ background: {COLOR_GC}; color: {BG_DARK}; font-weight: 700; padding: 4px 10px; border-radius: 999px; font-size: 13px; }}
  .meta {{ color: {TEXT_MUTED}; font-size: 13px; margin: 6px 0 10px; }}
  .helix-svg {{ width: 100%; height: 340px; display: block; }}
  .rung {{ cursor: pointer; transition: opacity 0.15s; }}
  .rung:hover {{ opacity: 0.7; stroke-width: 6; }}
  .bar-wrap {{ display: flex; height: 24px; border-radius: 6px; overflow: hidden; margin-top: 10px; font-size: 11px; font-weight: 700; }}
  .seg {{ display: flex; align-items: center; justify-content: center; color: #F8FAFC; white-space: nowrap; }}
</style>
</head>
<body>
  <h1>TP53 ve HBB: İnteraktif DNA Çift Sarmalı Karşılaştırması</h1>
  <div class="sub">Baz çifti basamaklarının üzerine gelerek pozisyon ve hidrojen bağı detaylarını inceleyebilirsiniz.</div>
  <div class="grid">{''.join(svg_blocks)}</div>
</body>
</html>
"""
    out_path.write_text(html_content, encoding="utf-8")


def main() -> None:
    results = []
    full_records = []

    for gene_name, accession in accessions.items():
        print(f"{gene_name} verisi indiriliyor...")

        params = {
            "db": "nuccore",
            "id": accession,
            "rettype": "fasta",
            "retmode": "text",
        }

        try:
            response = requests.get(URL, params=params, timeout=30)
            response.raise_for_status()

            lines = response.text.strip().splitlines()
            if not lines or not lines[0].startswith(">"):
                print(f"{gene_name}: Geçerli FASTA verisi bulunamadı.")
                continue

            sequence = "".join(lines[1:]).upper()

            a = sequence.count("A")
            t = sequence.count("T")
            g = sequence.count("G")
            c = sequence.count("C")
            u = sequence.count("U")

            valid_count = a + t + g + c + u
            gc_percent = (g + c) / valid_count * 100 if valid_count else 0.0

            results.append({
                "Gen": gene_name,
                "Erisim_kodu": accession,
                "Dizi_uzunlugu": len(sequence),
                "GC_yuzdesi": round(gc_percent, 2),
            })

            full_records.append({
                "Gen": gene_name,
                "Erisim_kodu": accession,
                "Dizi_uzunlugu": len(sequence),
                "GC_yuzdesi": round(gc_percent, 2),
                "sequence": sequence,
                "base_pct": {
                    "G": g / valid_count * 100 if valid_count else 0.0,
                    "C": c / valid_count * 100 if valid_count else 0.0,
                    "A": a / valid_count * 100 if valid_count else 0.0,
                    "T": (t + u) / valid_count * 100 if valid_count else 0.0,
                },
            })

            print(f"{gene_name} dizi uzunluğu: {len(sequence)}")
            print(f"{gene_name} GC yüzdesi: %{gc_percent:.2f}\n")

        except requests.RequestException as error:
            print(f"{gene_name} indirilirken hata oluştu: {error}")

    if results:
        csv_path = RESULTS_DIR / "gen_karsilastirmasi.csv"
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

        png_path = RESULTS_DIR / "gen_karsilastirmasi.png"
        html_path = RESULTS_DIR / "gen_karsilastirmasi.html"

        create_matplotlib_figure(full_records, png_path)
        create_interactive_html(full_records, html_path)

        print("Karşılaştırma tamamlandı!")
        print(f"Sonuçlar {RESULTS_DIR} klasörüne kaydedildi.")
    else:
        print("Hiçbir kayıt analiz edilemedi.")


if __name__ == "__main__":
    main()
