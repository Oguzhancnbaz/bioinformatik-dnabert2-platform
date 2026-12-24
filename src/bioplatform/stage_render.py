"""Stage 3 Render Entrypoint: 300-DPI Figures + Interactive 3D Dashboard + yorum.md + LaTeX/PDF."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from bioplatform.config import BUNDLE_PATH, FIGURES_DIR, PROJECT_ROOT, RESULTS_DIR
from bioplatform.report_generator import generate_latex_and_pdf_report, generate_markdown_report
from bioplatform.visualizations import generate_all_figures
from bioplatform.web_dashboard import generate_interactive_dashboard


def run_render_stage(bundle_path: Optional[Path] = None, compile_pdf: bool = True) -> None:
    """Render all visual, interactive, and academic report artifacts from analysis_bundle.json."""
    bpath = bundle_path or BUNDLE_PATH
    if not bpath.exists():
        raise FileNotFoundError(f"Analiz paketi bulunamadı: {bpath}. Önce stage_compute çalıştırın.")

    with open(bpath, "r", encoding="utf-8") as fh:
        bundle = json.load(fh)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[Render 1/4] 5 adet 300-DPI bilimsel grafik üretiliyor...")
    fig_paths = generate_all_figures(bundle, FIGURES_DIR)
    for fp in fig_paths:
        if fp.exists():
            print(f"  + {fp.name}")

    print("[Render 2/4] İnteraktif 3B Web Çalışma Ortamı (genomik_dashboard.html) oluşturuluyor...")
    dash_path = generate_interactive_dashboard(bundle, RESULTS_DIR / "genomik_dashboard.html")
    print(f"  + {dash_path}")

    print("[Render 3/4] Bilimsel yorum raporu (yorum.md) güncelleniyor...")
    md_path = generate_markdown_report(bundle, PROJECT_ROOT / "yorum.md")
    print(f"  + {md_path}")

    print("[Render 4/4] Akademik LaTeX / PDF raporu oluşturuluyor...")
    tex_res = generate_latex_and_pdf_report(
        bundle,
        FIGURES_DIR,
        RESULTS_DIR / "bilimsel_rapor.tex",
        compile_pdf=compile_pdf,
    )
    print(f"  + LaTeX: {tex_res['tex_path']}")
    if tex_res["pdf_compiled"]:
        print(f"  + PDF (MiKTeX): {tex_res['pdf_path']}")
    else:
        print(f"  ! PDF derlenmedi ({tex_res.get('note', 'atlandı')})")

    # Optional Rich summary table when available in render environment
    genes = bundle.get("genes", [])
    if genes:
        try:
            from rich.console import Console
            from rich.table import Table

            console = Console()
            table = Table(title="Gen Paneli Özet Tablosu", header_style="bold cyan")
            table.add_column("Gen", style="bold")
            table.add_column("RefSeq")
            table.add_column("bp", justify="right")
            table.add_column("CDS (aa)", justify="right")
            table.add_column("GC%", justify="right")
            table.add_column("GC3%", justify="right")
            table.add_column("Tm-NN idx (°C)", justify="right")
            table.add_column("CpG O/E", justify="right")
            for g in genes:
                b = g["biophysics"]
                table.add_row(
                    g["symbol"],
                    g["accession"],
                    f"{b['length']:,}",
                    f"{g['regions']['cds']['length']} ({g['protein_length']})",
                    f"{b['gc_pct']:.2f}%",
                    f"{g['codon_usage']['gc3_pct']:.1f}%",
                    f"{b['tm_c']:.2f}",
                    f"{b['cpg_oe']:.3f}",
                )
            console.print()
            console.print(table)
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Bioinformatics Render Stage (Figures + 3D HTML + Reports)")
    parser.add_argument("--bundle", type=Path, default=None, help="analysis_bundle.json yolu")
    parser.add_argument("--no-pdf", action="store_true", help="MiKTeX PDF derlemesini atla")
    args = parser.parse_args()
    run_render_stage(bundle_path=args.bundle, compile_pdf=not args.no_pdf)


if __name__ == "__main__":
    main()
