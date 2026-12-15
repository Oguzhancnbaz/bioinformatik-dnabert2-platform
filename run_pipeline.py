"""Unified single-command orchestrator bridging Conda `dna` (CUDA DNABERT-2) and Python 3.14 (Visuals/Reports)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bioplatform.config import LORA_ADAPTER_DIR, find_conda_dna_python, find_render_python


def _run_subprocess(python_exe: Path, module: str, extra_args: List[str], stage_label: str) -> None:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_DIR)
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [str(python_exe), "-m", module] + extra_args
    print(f"\n{'=' * 72}")
    print(f"  {stage_label}")
    print(f"  Python: {python_exe}")
    print(f"{'=' * 72}")

    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    if proc.returncode != 0:
        raise SystemExit(f"[HATA] {stage_label} başarısız oldu (çıkış kodu: {proc.returncode}).")


def _open_dashboard_file(dash_path: Path) -> None:
    if not dash_path.exists():
        print(f"  [UYARI] Dashboard dosyası bulunamadı: {dash_path}")
        return
    try:
        if hasattr(os, "startfile"):
            os.startfile(str(dash_path))  # type: ignore[attr-defined]
        else:
            webbrowser.open(dash_path.resolve().as_uri())
    except Exception as exc:
        print(f"  [UYARI] Dashboard tarayıcıda açılamadı: {exc}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Birleşik Bioinformatik + DNABERT-2 (CUDA) + 3B Görselleştirme Çalışma Hattı"
    )
    parser.add_argument("--config", type=Path, default=None, help="Özel study_config.json yolu")
    parser.add_argument("--refresh-cache", action="store_true", help="NCBI GenBank önbelleğini zorla yenile")
    parser.add_argument("--no-lora", action="store_true", help="PEFT LoRA ince ayarını atla")
    parser.add_argument("--no-pdf", action="store_true", help="MiKTeX PDF derlemesini atla")
    parser.add_argument("--render-only", action="store_true", help="Yalnızca görsel/HTML/rapor aşamasını çalıştır")
    parser.add_argument("--bundle", type=Path, default=None, help="Render aşaması için özel analysis_bundle.json yolu")
    parser.add_argument("--fasta1", type=Path, default=None, help="İki birey karşılaştırma 1. FASTA (veya 2 dizili)")
    parser.add_argument("--fasta2", type=Path, default=None, help="İki birey karşılaştırma 2. FASTA (opsiyonel)")
    parser.add_argument("--genes", nargs="+", default=None, help="Özel NCBI genleri (örn. TP53=NM_000546.6 HBB=NM_000518.5)")
    parser.add_argument("--open-dashboard", action="store_true", help="Tamamlandığında 3B HTML dashboard'u tarayıcıda aç")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    dna_py = find_conda_dna_python()
    render_py = find_render_python()

    if not args.render_only:
        if dna_py is None:
            raise SystemExit(
                "[HATA] Conda `dna` Python ortamı bulunamadı. "
                "BIOPLATFORM_DNA_PYTHON ortam değişkeniyle yolunu belirtebilirsiniz."
            )
        compute_args: List[str] = []
        if args.config:
            compute_args += ["--config", str(args.config)]
        if args.refresh_cache:
            compute_args.append("--refresh-cache")
        if args.no_lora:
            compute_args.append("--no-lora")
        if args.fasta1:
            compute_args += ["--fasta1", str(args.fasta1)]
        if args.fasta2:
            compute_args += ["--fasta2", str(args.fasta2)]
        if args.genes:
            compute_args += ["--genes"] + args.genes

        _run_subprocess(
            dna_py,
            "bioplatform.stage_compute",
            compute_args,
            "AŞAMA 1 & 2: BioPython + Hizalama + DNABERT-2 CUDA + PEFT LoRA",
        )

    if render_py is None:
        raise SystemExit("[HATA] Görselleştirme Python ortamı (.venv / Python 3.14) bulunamadı.")

    render_args: List[str] = []
    if args.bundle:
        render_args += ["--bundle", str(args.bundle)]
    if args.no_pdf:
        render_args.append("--no-pdf")

    _run_subprocess(
        render_py,
        "bioplatform.stage_render",
        render_args,
        "AŞAMA 3: 300-DPI Grafikler + 3B İnteraktif HTML + yorum.md + LaTeX/PDF",
    )

    dash_path = PROJECT_ROOT / "results" / "genomik_dashboard.html"
    pdf_path = PROJECT_ROOT / "results" / "bilimsel_rapor.pdf"

    print("\n" + "=" * 72)
    print("  TÜM ÇALIŞMA HATTI BAŞARIYLA TAMAMLANDI!")
    print(f"  • 3B İnteraktif Dashboard : {dash_path}")
    print(f"  • Bilimsel Yorum Raporu   : {PROJECT_ROOT / 'yorum.md'}")
    print(f"  • 300-DPI Grafikler       : {PROJECT_ROOT / 'results' / 'figures'}")
    print(f"  • CSV Tabloları           : {PROJECT_ROOT / 'results' / 'tables'}")
    if not args.no_lora and LORA_ADAPTER_DIR.exists():
        print(f"  • PEFT LoRA Adaptörleri   : {LORA_ADAPTER_DIR}")
    if not args.no_pdf:
        print(f"  • PDF Raporu              : {pdf_path}")
    else:
        print("  • PDF Raporu              : (atlandı: --no-pdf)")
    print("=" * 72)

    if args.open_dashboard:
        _open_dashboard_file(dash_path)


if __name__ == "__main__":
    main()
