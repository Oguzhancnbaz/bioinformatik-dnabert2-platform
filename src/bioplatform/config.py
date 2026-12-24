"""Configuration, directory management, and multi-environment path discovery."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG_PATH = CONFIGS_DIR / "study_config.json"
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
LORA_ADAPTER_DIR = RESULTS_DIR / "lora_adapter"
BUNDLE_PATH = RESULTS_DIR / "analysis_bundle.json"
LEGACY_DIR = PROJECT_ROOT / "legacy"
LEGACY_RESULTS_DIR = LEGACY_DIR / "results"

EXTERNAL_DNABERT2_REPO = Path.home() / "DNABERT_2"
EXTERNAL_COMPARE_DIR = PROJECT_ROOT.parent / "farklı kişi gen krşılaştırma"


def ensure_directories() -> None:
    """Create standard project directories if they do not exist."""
    for directory in (DATA_DIR, CACHE_DIR, RESULTS_DIR, TABLES_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def repo_relative(path: "Optional[Path | str]") -> str:
    """Render a path without the operator's username.

    Generated artefacts are committed and shared, so an absolute path in one
    publishes whoever ran the pipeline. Paths inside the project become
    repo-relative, paths elsewhere under the home directory become ``~/...``,
    and anything further afield is reduced to its file name.
    """
    if path is None or path == "":
        return ""
    resolved = Path(path).expanduser()
    try:
        resolved = resolved.resolve()
    except OSError:
        pass
    for base, prefix in ((PROJECT_ROOT, ""), (Path.home(), "~/")):
        try:
            return prefix + resolved.relative_to(base).as_posix()
        except ValueError:
            continue
    return resolved.name


def load_study_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load study configuration JSON."""
    path = config_path or DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def find_conda_dna_python() -> Optional[Path]:
    """Locate the Conda `dna` Python interpreter with PyTorch/CUDA/DNABERT-2."""
    env_override = os.environ.get("BIOPLATFORM_DNA_PYTHON")
    if env_override:
        cand = Path(env_override)
        if cand.exists():
            return cand

    candidates = [
        Path.home() / "miniconda3" / "envs" / "dna" / "python.exe",
        Path.home() / "anaconda3" / "envs" / "dna" / "python.exe",
        Path.home() / ".conda" / "envs" / "dna" / "python.exe",
        Path("C:/ProgramData/miniconda3/envs/dna/python.exe"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def find_render_python() -> Optional[Path]:
    """Locate the Python interpreter with Matplotlib/Seaborn/Rich for rendering."""
    env_override = os.environ.get("BIOPLATFORM_RENDER_PYTHON")
    if env_override:
        cand = Path(env_override)
        if cand.exists():
            return cand

    # Prefer Global Python (has matplotlib + seaborn + rich + pandas) or project .venv
    candidates = [
        Path.home() / "AppData" / "Local" / "Programs" / "Python" / "Python314" / "python.exe",
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    which_py = shutil.which("python")
    return Path(which_py) if which_py else None


def find_pdflatex() -> Optional[Path]:
    """Locate MiKTeX/TeX Live pdflatex executable if available."""
    found = shutil.which("pdflatex")
    if found:
        return Path(found)
    cand = Path.home() / "AppData" / "Local" / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64" / "pdflatex.exe"
    return cand if cand.exists() else None
