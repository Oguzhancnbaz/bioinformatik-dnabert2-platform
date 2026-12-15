"""NCBI RefSeq GenBank/FASTA fetcher with disk caching and local FASTA loading."""

from __future__ import annotations

import time
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

from bioplatform.config import CACHE_DIR, DATA_DIR, ensure_directories

NCBI_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def _find_local_fasta_record(
    accession: str,
    cache_dir: Path,
    search_dirs: Optional[List[Path]] = None,
) -> Optional[SeqRecord]:
    """Search local cache and data directories for an offline FASTA fallback matching accession."""
    safe_acc = accession.replace("/", "_").replace(":", "_")
    acc_upper = accession.upper()
    stem_upper = acc_upper.split(".")[0]

    # 1. Exact cached FASTA file
    direct_fasta = cache_dir / f"{safe_acc}.fasta"
    if direct_fasta.exists():
        try:
            with open(direct_fasta, "r", encoding="utf-8") as fh:
                rec = next(SeqIO.parse(fh, "fasta"), None)
            if rec is not None and len(rec.seq) > 0:
                rec.annotations["source_mode"] = "offline_fasta_fallback"
                rec.annotations["source_path"] = str(direct_fasta)
                return rec
        except Exception:
            pass

    # 2. Scan cache_dir and DATA_DIR FASTA files for matching record ID/header
    dirs_to_scan = search_dirs if search_dirs is not None else [cache_dir, DATA_DIR]
    seen_paths = set()
    for directory in dirs_to_scan:
        if not directory.exists():
            continue
        for pattern in ("*.fasta", "*.fa", "*.fna"):
            for fpath in sorted(directory.glob(pattern)):
                resolved = str(fpath.resolve())
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                try:
                    with open(fpath, "r", encoding="utf-8") as fh:
                        for rec in SeqIO.parse(fh, "fasta"):
                            if len(rec.seq) == 0:
                                continue
                            haystack = f"{rec.id} {rec.name} {rec.description}".upper()
                            if acc_upper in haystack or (len(stem_upper) >= 5 and stem_upper in haystack):
                                rec.annotations["source_mode"] = "offline_fasta_fallback"
                                rec.annotations["source_path"] = str(fpath)
                                return rec
                except Exception:
                    continue
    return None


def fetch_genbank_record(
    accession: str,
    cache_dir: Optional[Path] = None,
    force_refresh: bool = False,
    timeout: int = 30,
) -> SeqRecord:
    """Fetch a RefSeq GenBank record from NCBI with disk cache and offline FASTA fallback."""
    ensure_directories()
    cdir = cache_dir or CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)

    safe_acc = accession.replace("/", "_").replace(":", "_")
    gb_path = cdir / f"{safe_acc}.gb"
    fasta_path = cdir / f"{safe_acc}.fasta"

    if gb_path.exists() and not force_refresh:
        try:
            rec = SeqIO.read(str(gb_path), "genbank")
            rec.annotations["source_mode"] = "genbank_cache"
            return rec
        except Exception:
            pass

    params = {
        "db": "nuccore",
        "id": accession,
        "rettype": "gb",
        "retmode": "text",
    }
    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = requests.get(NCBI_EFETCH_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            text = resp.text
            if "LOCUS" not in text[:200]:
                raise ValueError(f"NCBI returned non-GenBank payload for {accession}")
            gb_path.write_text(text, encoding="utf-8")
            rec = SeqIO.read(StringIO(text), "genbank")
            rec.annotations["source_mode"] = "ncbi_genbank"
            # Also cache FASTA convenience copy
            SeqIO.write(rec, str(fasta_path), "fasta")
            return rec
        except Exception as exc:
            last_error = exc
            time.sleep(0.8 * (attempt + 1))

    # Offline fallbacks when NCBI E-utilities is unreachable
    if gb_path.exists():
        try:
            rec = SeqIO.read(str(gb_path), "genbank")
            rec.annotations["source_mode"] = "genbank_cache_fallback"
            print(f"  [UYARI] NCBI erişilemedi ({accession}); önbellekteki GenBank kullanılıyor: {gb_path.name}")
            return rec
        except Exception:
            pass

    fasta_fallback = _find_local_fasta_record(accession, cdir)
    if fasta_fallback is not None:
        print(
            f"  [UYARI] NCBI erişilemedi ({accession}); çevrimdışı FASTA yedeği kullanılıyor: "
            f"{fasta_fallback.annotations.get('source_path', '')}"
        )
        return fasta_fallback

    raise RuntimeError(
        f"Failed to fetch GenBank record {accession} (and no local cache/FASTA fallback found): {last_error}"
    )


def load_fasta_pair(path1: Path, path2: Optional[Path] = None) -> Tuple[SeqRecord, SeqRecord]:
    """Load two sequences from either two FASTA files or one multi-FASTA file."""
    p1 = Path(path1)
    if not p1.exists():
        raise FileNotFoundError(f"FASTA dosyası bulunamadı: {p1}")

    if path2 is not None:
        p2 = Path(path2)
        if not p2.exists():
            raise FileNotFoundError(f"İkinci FASTA dosyası bulunamadı: {p2}")
        with open(p1, "r", encoding="utf-8") as fh1:
            rec1 = next(SeqIO.parse(fh1, "fasta"), None)
        with open(p2, "r", encoding="utf-8") as fh2:
            rec2 = next(SeqIO.parse(fh2, "fasta"), None)
        if rec1 is None or rec2 is None or len(rec1.seq) == 0 or len(rec2.seq) == 0:
            raise ValueError("En az bir FASTA dosyası boş veya geçersiz.")
        return rec1, rec2

    with open(p1, "r", encoding="utf-8") as fh:
        records = [r for r in SeqIO.parse(fh, "fasta") if len(r.seq) > 0]
    if len(records) < 2:
        raise ValueError("Tek FASTA dosyası verildiğinde en az 2 geçerli dizi içermelidir.")
    return records[0], records[1]


def fetch_gene_panel(
    gene_specs: List[Dict[str, str]],
    cache_dir: Optional[Path] = None,
    force_refresh: bool = False,
) -> Dict[str, SeqRecord]:
    """Fetch and cache all GenBank records defined in study_config.json."""
    records: Dict[str, SeqRecord] = {}
    for idx, spec in enumerate(gene_specs):
        symbol = spec["symbol"]
        acc = spec["accession"]
        rec = fetch_genbank_record(acc, cache_dir=cache_dir, force_refresh=force_refresh)
        records[symbol] = rec
        # Polite pacing for NCBI E-utilities when hitting the network
        if force_refresh and idx < len(gene_specs) - 1:
            time.sleep(0.35)
    return records
