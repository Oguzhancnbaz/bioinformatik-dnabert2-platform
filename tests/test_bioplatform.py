"""Comprehensive unit & integration tests for the unified BioPython + DNABERT-2 platform."""

from __future__ import annotations

import csv
import importlib.util
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Optional
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from bioplatform.alignment import compare_two_sequences
from bioplatform.config import BUNDLE_PATH, DATA_DIR, RESULTS_DIR, TABLES_DIR
from bioplatform.evaluation import (
    disjoint_group_partition,
    grouped_split_indices,
    mann_whitney_u,
    roc_auc,
)
from bioplatform.genomics import (
    apply_cds_point_mutation,
    compute_base_biophysics,
    compute_codon_usage_and_rscu,
    compute_cpg_oe,
    compute_shannon_entropy,
    compute_sliding_profiles,
    extract_gene_architecture,
    infer_longest_orf,
)
from bioplatform.ncbi_fetcher import fetch_genbank_record, load_fasta_pair
from bioplatform.report_generator import (
    _tex_escape,
    generate_latex_and_pdf_report,
    generate_markdown_report,
)
from bioplatform.web_dashboard import generate_interactive_dashboard

HAS_MATPLOTLIB = bool(importlib.util.find_spec("matplotlib"))
HAS_PILLOW = bool(importlib.util.find_spec("PIL"))
HAS_PEFT = bool(importlib.util.find_spec("torch")) and bool(importlib.util.find_spec("peft"))


def _fake_gene(symbol: str, cds: tuple) -> Dict[str, Any]:
    """Minimal gene dict with the fields the LoRA dataset builder reads."""
    cds_start, cds_end = cds
    total = cds_end + 200
    seq = ("ATGCGT" * ((total // 6) + 1))[:total]
    return {
        "symbol": symbol,
        "sequence": seq,
        "regions": {"cds": {"start": cds_start, "end": cds_end}},
    }


def _find_node_exe() -> Optional[Path]:
    found = shutil.which("node")
    if found:
        return Path(found)
    cand = Path.home() / "AppData" / "Local" / "Programs" / "nodejs" / "node.exe"
    return cand if cand.exists() else None


def _check_html_js_syntax(html_path: Path) -> None:
    """Assert embedded <script> in dashboard HTML has zero JS syntax errors via Node.js."""
    text = html_path.read_text(encoding="utf-8")
    if "__BIOPLATFORM_DATA_JSON__" in text:
        raise AssertionError("Unreplaced __BIOPLATFORM_DATA_JSON__ placeholder in HTML")
    m = re.search(r"<script>(.*)</script>", text, re.S)
    if not m:
        raise AssertionError("No <script> block found in HTML dashboard")
    script = m.group(1)

    # Verify strict JSON data payload inside script
    dm = re.search(r"const DATA = (\{.*?\});\s*\n", script, re.S)
    if not dm:
        raise AssertionError("Could not locate embedded `const DATA = ...;` JSON object")
    raw_json = dm.group(1).replace("<\\/", "</")
    json.loads(raw_json)

    node_exe = _find_node_exe()
    if node_exe is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        js_file = Path(tmp) / "dashboard_check.js"
        js_file.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            [str(node_exe), "--check", str(js_file)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if proc.returncode != 0:
            raise AssertionError(f"Node JS syntax check failed:\n{proc.stderr}\n{proc.stdout}")


def _build_edge_case_bundle(with_optional_rich_fields: bool = False) -> Dict[str, Any]:
    """Construct a synthetic custom-gene bundle (no HBB/TP53/INS) for edge-case stress testing."""
    seq = "AAACCCGGG" + "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG" * 4 + "TTTTAAAACCCC"
    rec = SeqRecord(Seq(seq), id="CUSTOM1", description="Synthetic BRCA1-like test transcript")
    g1 = extract_gene_architecture(
        rec,
        {
            "symbol": "CUSTOM1",
            "accession": "NM_999001.1",
            "family": "Test Ailesi",
            "chromosome": "17q21",
            "role": "Özel test geni — α/β ± 1°C • A→G",
            "color": "#38BDF8",
        },
    )
    genes = [g1]
    windows = [
        {
            "gene": "CUSTOM1",
            "family": "Test Ailesi",
            "color": "#38BDF8",
            "start_bp": 0,
            "end_bp": 120,
            "region": "CDS",
            "is_cds": 1,
            "gc_pct": 55.0,
            "cpg_oe": 0.42,
            "pc1": 0.1,
            "pc2": -0.2,
            "pc3": 0.05,
        }
    ]
    bundle: Dict[str, Any] = {
        "metadata": {
            "generated_at": "2026-12-15T12:00:00",
            "study_title": "Özel Gen Paneli — Test Çalışması (ΔPLL • ±1°C)",
            "study_subtitle": "A→T & CpG ≥ 0.60 Test",
            "python_compute": "3.8.20",
            "torch_version": "1.13.1+cu117",
            "cuda_available": False,
            "gpu_name": "CPU",
            "model_name": "zhihan1996/DNABERT-2-117M",
        },
        "genes": genes,
        "manifold": {
            "symbols": ["CUSTOM1"],
            "token_stats": {"CUSTOM1": {"full_tokens": 40, "cds_tokens": 30, "cds_bp_per_token": 5.2}},
            "cosine_similarity_full": [[1.0]],
            "cosine_similarity_cds": [[1.0]],
            "cluster_order": [0],
            "cluster_symbols": ["CUSTOM1"],
            "pca_explained_variance_pct": [100.0, 0.0, 0.0],
            "pca_biophysics_corr": {
                "pc1_gc_pearson_r": float("nan"),  # verify NaN sanitization!
                "pc1_gc_p": 1.0,
                "pc2_gc_pearson_r": 0.0,
                "pc2_gc_p": 1.0,
                "pc1_cpg_spearman_r": 0.0,
            },
            "windows": windows,
            "linear_probe_cds_vs_utr": {"status": "insufficient_classes"},
            "linear_probe_gene_family": {"status": "insufficient_classes"},
        },
        "clinical_variants": [],
        "ism": None,
        "alignments": {},
        "lora_benchmark": {"status": "skipped_by_flag"},
    }

    if with_optional_rich_fields:
        aln = compare_two_sequences(
            "Kisi_A",
            "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG",
            "Kisi_B",
            "ATGGCCATTGTAATGGGTCGCTGAAAGGGTGCCCGATAG",
        )
        aln["dnabert2_semantics"] = {
            "tokens_seq1": 8,
            "tokens_seq2": 8,
            "cosine_similarity": 0.9812,
            "cosine_distance": 0.0188,
            "l2_distance": 0.142,
            "max_pool_cosine_similarity": 0.965,
            "max_pool_l2_distance": 0.251,
        }
        aln["dnabert2_snp_mlm"] = {
            "scored_count": 1,
            "total_snps": 1,
            "truncated": False,
            "mean_delta_pll": -0.45,
            "min_delta_pll": -0.45,
            "mean_delta_pll_per_bp": -0.018,
            "mean_local_l2": 0.19,
            "mean_local_max_l2": 0.31,
            "bpe_shift_count": 0,
            "top_impact_snp": {"pos": 18, "b1": "C", "b2": "T", "delta_pll": -0.45},
            "snps": [{"pos": 18, "pos_seq1_1based": 18, "b1": "C", "b2": "T", "delta_pll": -0.45}],
        }
        aln["variants"][0]["mlm_score"] = {"delta_pll": -0.45, "local_l2_shift": 0.19}
        bundle["alignments"]["two_humans_comparison"] = aln
        bundle["manifold"]["linear_probe_cds_vs_utr"] = {
            "status": "ok",
            "n_samples": 20,
            "n_cds": 10,
            "n_utr": 10,
            "cv_folds": 5,
            "accuracy": 0.9,
            "macro_f1": 0.9,
            "mcc": 0.8,
            "roc_auc": 0.95,
        }
        bundle["manifold"]["linear_probe_gene_family"] = {
            "status": "ok",
            "classes": ["Test Ailesi", "Diğer"],
            "cv_folds": 3,
            "accuracy": 0.85,
            "macro_f1": 0.84,
            "mcc": 0.7,
            "roc_auc": 0.91,
            "roc_auc_strategy": "ovr_macro",
        }
        bundle["manifold"]["pooling_comparison"] = {
            "mean": {"roc_auc": 0.95},
            "max": {"roc_auc": 0.91},
            "mean_max_concat": {"roc_auc": 0.96},
        }
        bundle["ism"] = {
            "gene": "CUSTOM1",
            "name": "CUSTOM1 N-Terminal (Kodon 1-3)",
            "auto_fallback": True,
            "pll_core_radius": 12,
            "bases": ["A", "C", "G", "T"],
            "positions": [1, 2, 3, 4, 5, 6],
            "ref_bases": ["A", "T", "G", "G", "C", "C"],
            "codons_info": [
                {"cds_pos": 1, "codon_num": 1, "aa": "M", "aa3": "Met"},
                {"cds_pos": 2, "codon_num": 1, "aa": "M", "aa3": "Met"},
                {"cds_pos": 3, "codon_num": 1, "aa": "M", "aa3": "Met"},
                {"cds_pos": 4, "codon_num": 2, "aa": "A", "aa3": "Ala"},
                {"cds_pos": 5, "codon_num": 2, "aa": "A", "aa3": "Ala"},
                {"cds_pos": 6, "codon_num": 2, "aa": "A", "aa3": "Ala"},
            ],
            "l2_matrix": [[0.0, 0.2, 0.1, 0.1, 0.2, 0.1]] * 4,
            "max_l2_matrix": [[0.0, 0.4, 0.2, 0.2, 0.3, 0.2]] * 4,
            "pos_mean_l2": [0.1, 0.2, 0.1, 0.1, 0.2, 0.1],
            "mlm_core_positions": [1, 2, 3],
            "mlm_core_ref_bases": ["A", "T", "G"],
            "mlm_delta_pll_matrix": [[0.0, -0.5, 0.2]] * 4,
            "stats": {
                "n_variants": 18,
                "synonymous_mean_l2": 0.12,
                "nonsynonymous_mean_l2": 0.21,
                "mann_whitney_u": 24.0,
                "mann_whitney_p": 0.0412,
                "synonymous_mean_max_l2": 0.25,
                "nonsynonymous_mean_max_l2": 0.41,
                "max_l2_mann_whitney_u": 25.0,
                "max_l2_mann_whitney_p": 0.038,
            },
            "records": [],
        }

    return bundle


class TestGenomicsAndAlignment(unittest.TestCase):
    def test_biophysics_metrics_and_sliding_entropy(self) -> None:
        seq = "GCGCGCGCGCATATATATAT"
        stats = compute_base_biophysics(seq)
        self.assertEqual(stats["length"], 20)
        self.assertAlmostEqual(stats["gc_pct"], 50.0, places=2)
        self.assertEqual(stats["h_bonds"], 2 * 10 + 3 * 10)
        self.assertGreater(stats["tm_c"], 30.0)
        self.assertGreater(stats["mw_kda"], 0.0)
        self.assertAlmostEqual(compute_shannon_entropy("ACGT" * 10, 1), 2.0, places=3)
        self.assertGreater(compute_cpg_oe("CGCGCGCGCG"), 1.5)

        prof = compute_sliding_profiles("ACGT" * 50, bins=20)
        self.assertIn("entropy_1mer", prof)
        self.assertEqual(len(prof["entropy_1mer"]), 20)
        self.assertAlmostEqual(prof["entropy_1mer"][0], 2.0, places=2)
        empty_prof = compute_sliding_profiles("")
        self.assertEqual(empty_prof["window_bp"], 0)
        self.assertEqual(len(empty_prof["entropy_1mer"]), 2)

    def test_codon_usage_and_rscu(self) -> None:
        cds = "ATGGAGGAGTAA"
        cu = compute_codon_usage_and_rscu(cds)
        self.assertEqual(cu["total_codons"], 3)
        self.assertAlmostEqual(cu["rscu"]["GAG"], 2.0, places=3)
        self.assertAlmostEqual(cu["rscu"]["GAA"], 0.0, places=3)
        self.assertAlmostEqual(cu["gc3_pct"], 100.0, places=1)

    def test_infer_longest_orf_and_raw_fasta_architecture(self) -> None:
        dna_path = DATA_DIR / "dna_verisi.fasta"
        if dna_path.exists():
            from Bio import SeqIO

            with open(dna_path, "r", encoding="utf-8") as fh:
                rec = next(SeqIO.parse(fh, "fasta"))
            arch = extract_gene_architecture(rec, {"symbol": "TP53", "accession": "NM_000546.6"})
            self.assertEqual(arch["annotation_source"], "fasta_orf_inferred")
            self.assertEqual(arch["protein_length"], 393)
        else:
            orf = infer_longest_orf("CCC" + "ATG" + "GCT" * 25 + "TAA" + "TTT", min_codons=20)
            self.assertEqual(orf, (3, 3 + 27 * 3))

    def test_clinical_point_mutation_hbs_silent_and_bounds(self) -> None:
        utr5 = "ACGTACGTAC"
        cds = "ATGGTGCATCTGACTCCTGAGGAGAAG"
        gene_mock = {
            "symbol": "HBB",
            "sequence": utr5 + cds,
            "cds_sequence": cds,
            "regions": {"cds": {"start": 10, "end": 10 + len(cds)}},
        }
        hbs = apply_cds_point_mutation(gene_mock, 20, "A", "T")
        self.assertEqual(hbs["tx_pos_0based"], 29)
        self.assertEqual(hbs["ref_codon"], "GAG")
        self.assertEqual(hbs["mut_codon"], "GTG")
        self.assertEqual(hbs["ref_aa"], "E")
        self.assertEqual(hbs["mut_aa"], "V")
        self.assertEqual(hbs["consequence"], "Missense")
        self.assertEqual(hbs["sub_class"], "Transversiyon (Tv)")

        silent = apply_cds_point_mutation(gene_mock, 21, "G", "A")
        self.assertEqual(silent["consequence"], "Synonymous (Sessiz)")
        self.assertEqual(silent["sub_class"], "Transisyon (Ti)")

        with self.assertRaises(ValueError):
            apply_cds_point_mutation(gene_mock, 0, "A", "T")
        with self.assertRaises(ValueError):
            apply_cds_point_mutation(gene_mock, len(cds) + 5, "A", "T")
        with self.assertRaises(ValueError):
            apply_cds_point_mutation(gene_mock, 20, "G", "T")  # wrong ref base

    def test_pairwise_alignment_snp_titv_frameshift_and_empty(self) -> None:
        seq1 = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG"
        seq2 = "ATGGCCATTGTAATGGGTCGCTGAAAGGGTGCCCGATAG"
        res = compare_two_sequences("Kisi1", seq1, "Kisi2", seq2)
        self.assertEqual(res["snp_count"], 1)
        self.assertEqual(res["indel_count"], 0)
        self.assertEqual(res["ti_count"], 1)
        self.assertEqual(res["tv_count"], 0)
        self.assertIsNone(res["ti_tv_ratio"])  # 1 Ti / 0 Tv must be None, not 1.0!
        self.assertGreater(res["identity_pct"], 95.0)
        self.assertEqual(res["synonymous"], 1)
        self.assertEqual(res["variants"][0]["pos_seq1_1based"], 18)

        # Transversion + transition -> finite ratio
        res_tv = compare_two_sequences("S1", "ATGGCCATTGTAATGGGC", "S2", "ATGGTCATTGTTATGGGC")
        self.assertEqual(res_tv["ti_count"], 1)
        self.assertEqual(res_tv["tv_count"], 1)
        self.assertAlmostEqual(res_tv["ti_tv_ratio"], 1.0, places=3)

        # Single 1-bp deletion -> exactly 1 frameshift event (not counting every downstream SNP)
        fs_res = compare_two_sequences(
            "Ref",
            "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG",
            "Del1",
            "ATGGCATTGTAATGGGTCGCTGAAAGGGTGCCCGATAG",
        )
        self.assertEqual(fs_res["frameshift"], 1)

        # 3-bp in-frame deletion -> 0 frameshifts
        inframe = compare_two_sequences(
            "Ref",
            "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG",
            "Del3",
            "ATGATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG",
        )
        self.assertEqual(inframe["frameshift"], 0)

        # Empty sequences must not crash
        empty_both = compare_two_sequences("E1", "", "E2", "")
        self.assertEqual(empty_both["alignment_length"], 0)
        empty_one = compare_two_sequences("E1", "", "S2", "ATGCAT")
        self.assertEqual(empty_one["indel_count"], 6)


class TestOfflineAndFastaResilience(unittest.TestCase):
    def test_fasta_pair_loading_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pair.fasta"
            p.write_text(">S1\nATGCATGC\n>S2\nATGGATGC\n", encoding="utf-8")
            r1, r2 = load_fasta_pair(p)
            self.assertEqual(r1.id, "S1")
            self.assertEqual(str(r2.seq), "ATGGATGC")

            p1 = Path(tmp) / "one.fasta"
            p2 = Path(tmp) / "two.fasta"
            p1.write_text(">A\nATGC\n", encoding="utf-8")
            p2.write_text(">B\nATGG\n", encoding="utf-8")
            ra, rb = load_fasta_pair(p1, p2)
            self.assertEqual((ra.id, rb.id), ("A", "B"))

            with self.assertRaises(ValueError):
                load_fasta_pair(p1)  # only 1 sequence
            with self.assertRaises(FileNotFoundError):
                load_fasta_pair(Path(tmp) / "missing.fasta")

    def test_fetch_genbank_offline_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp)
            # 1) Offline fallback to cached FASTA when NCBI is unreachable
            (cdir / "NM_TEST01.1.fasta").write_text(
                ">NM_TEST01.1 test gene\nATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG\n",
                encoding="utf-8",
            )
            with mock.patch("bioplatform.ncbi_fetcher.requests.get", side_effect=OSError("offline")), mock.patch(
                "bioplatform.ncbi_fetcher.time.sleep"
            ):
                rec = fetch_genbank_record("NM_TEST01.1", cache_dir=cdir)
                self.assertEqual(rec.annotations.get("source_mode"), "offline_fasta_fallback")
                self.assertGreater(len(rec.seq), 30)

                # 2) Missing completely -> RuntimeError
                with self.assertRaises(RuntimeError):
                    fetch_genbank_record("NM_DOES_NOT_EXIST_999.1", cache_dir=cdir)


class TestCliParity(unittest.TestCase):
    def test_run_pipeline_and_run_ps1_flag_parity(self) -> None:
        import run_pipeline

        parser = run_pipeline.build_arg_parser()
        cli_opts = set()
        for act in parser._actions:
            for opt in act.option_strings:
                if opt.startswith("--"):
                    cli_opts.add(opt)

        expected_cli = {
            "--config",
            "--refresh-cache",
            "--no-lora",
            "--no-pdf",
            "--render-only",
            "--bundle",
            "--fasta1",
            "--fasta2",
            "--genes",
            "--open-dashboard",
        }
        self.assertTrue(expected_cli.issubset(cli_opts), f"Missing CLI flags: {expected_cli - cli_opts}")

        ps1_text = (PROJECT_ROOT / "run.ps1").read_text(encoding="utf-8")
        for flag in expected_cli:
            self.assertIn(flag, ps1_text, f"run.ps1 does not forward {flag}")
        for ps_param in (
            "$Config",
            "$Genes",
            "$NoLora",
            "$NoPdf",
            "$RenderOnly",
            "$RefreshCache",
            "$OpenDashboard",
            "$Fasta1",
            "$Fasta2",
            "$Bundle",
        ):
            self.assertIn(ps_param, ps1_text, f"run.ps1 missing param {ps_param}")
        self.assertIn("$LASTEXITCODE", ps1_text)


class TestWebDashboardAndReports(unittest.TestCase):
    def test_tex_escape_unicode_safety(self) -> None:
        raw = "A_1 & 50% $x$ -> α→β — test – ±1°C ΔPLL ρ ≥ 0.60 • G≡C"
        escaped = _tex_escape(raw)
        for forbidden in ("→", "—", "–", "±", "°", "Δ", "ρ", "≥", "•", "≡"):
            self.assertNotIn(forbidden, escaped)
        self.assertIn(r"\_", escaped)
        self.assertIn(r"\%", escaped)
        self.assertIn(r"$\rightarrow$", escaped)

    def test_dashboard_and_reports_on_minimal_edge_case_bundle(self) -> None:
        bundle = _build_edge_case_bundle(with_optional_rich_fields=False)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            html_path = generate_interactive_dashboard(bundle, tdir / "dash.html")
            _check_html_js_syntax(html_path)

            md_path = generate_markdown_report(bundle, tdir / "yorum.md")
            md_txt = md_path.read_text(encoding="utf-8")
            self.assertIn("CUSTOM1", md_txt)
            # Must NOT hallucinate hardcoded INS/HbE prose when absent
            self.assertNotIn("HbE (GTGA", md_txt)
            self.assertNotIn("-2.425", md_txt)

            tex_res = generate_latex_and_pdf_report(bundle, tdir, tdir / "rapor.tex", compile_pdf=False)
            tex_txt = Path(tex_res["tex_path"]).read_text(encoding="utf-8")
            self.assertNotIn(r"\usepackage{float}", tex_txt)
            self.assertNotIn(r"\usepackage{booktabs}", tex_txt)
            self.assertIn("CUSTOM1", tex_txt)
            self.assertNotIn("→", tex_txt)

    def test_dashboard_and_reports_on_rich_schema_bundle(self) -> None:
        bundle = _build_edge_case_bundle(with_optional_rich_fields=True)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            html_path = generate_interactive_dashboard(bundle, tdir / "dash_rich.html")
            _check_html_js_syntax(html_path)

            md_txt = generate_markdown_report(bundle, tdir / "yorum.md").read_text(encoding="utf-8")
            self.assertIn("∞ (Tv=0)", md_txt)
            self.assertIn("Mann-Whitney", md_txt)
            self.assertIn("SNP Bazlı DNABERT-2 MLM", md_txt)

            tex_res = generate_latex_and_pdf_report(bundle, tdir, tdir / "rapor.tex", compile_pdf=False)
            tex_txt = Path(tex_res["tex_path"]).read_text(encoding="utf-8")
            self.assertIn(r"$\infty$ (Tv=0)", tex_txt)
            self.assertIn("Mann-Whitney", tex_txt)
            self.assertIn("ROC-AUC (OvR)", tex_txt)
            self.assertIn("PairwiseAligner", tex_txt)


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed in current Python environment")
class TestVisualizationsEdgeCases(unittest.TestCase):
    def test_generate_all_figures_on_minimal_and_rich_edge_bundles(self) -> None:
        from bioplatform.visualizations import generate_all_figures

        for rich in (False, True):
            bundle = _build_edge_case_bundle(with_optional_rich_fields=rich)
            with tempfile.TemporaryDirectory() as tmp:
                fig_paths = generate_all_figures(bundle, Path(tmp))
                self.assertEqual(len(fig_paths), 6)
                for fp in fig_paths:
                    self.assertTrue(fp.exists(), f"Missing figure: {fp.name}")
                    self.assertGreater(fp.stat().st_size, 10000)


class TestGeneratedBundleAndCsvSchema(unittest.TestCase):
    @unittest.skipUnless(BUNDLE_PATH.exists(), "results/analysis_bundle.json not generated yet")
    def test_bundle_csv_dashboard_and_tex_integrity(self) -> None:
        raw_text = BUNDLE_PATH.read_text(encoding="utf-8")
        self.assertNotIn(": NaN", raw_text)
        self.assertNotIn(": Infinity", raw_text)
        bundle = json.loads(raw_text)

        for key in ("metadata", "genes", "manifold", "clinical_variants", "ism", "alignments", "lora_benchmark"):
            self.assertIn(key, bundle)
        self.assertGreaterEqual(len(bundle["genes"]), 1)

        # Gene architecture & sliding entropy
        for g in bundle["genes"]:
            self.assertIn("entropy_1mer", g["profiles"])
            self.assertIn("exons", g)
            self.assertIn("annotation_source", g)

        # Manifold & multi-class family ROC-AUC
        manifold = bundle["manifold"]
        self.assertEqual(len(manifold["pca_explained_variance_pct"]), 3)
        self.assertIn("token_stats", manifold)
        fam = manifold.get("linear_probe_gene_family", {})
        if fam.get("status") == "ok":
            self.assertIn("roc_auc", fam)
            self.assertGreater(fam["roc_auc"], 0.0)

        # Clinical variants vs ISM ΔPLL exact consistency (same pll_core_radius!)
        ism = bundle.get("ism")
        if ism and bundle["clinical_variants"]:
            rec_map = {(r["cds_pos"], r["alt"]): r for r in ism.get("records", [])}
            for v in bundle["clinical_variants"]:
                self.assertIn("bpe_boundary_shift", v["scores"])
                self.assertIn("delta_center_ll", v["scores"])
                if v["gene"] == ism["gene"]:
                    key = (v["cds_pos_1based"], v["alt_base"])
                    if key in rec_map and rec_map[key].get("delta_pll") is not None:
                        self.assertAlmostEqual(
                            v["scores"]["delta_pll"],
                            rec_map[key]["delta_pll"],
                            places=3,
                            msg=f"ISM vs Clinical Variant ΔPLL mismatch for {v['id']}",
                        )

        # Alignment Ti/Tv nullability when tv_count == 0
        for aln in bundle["alignments"].values():
            if aln["tv_count"] == 0:
                self.assertIsNone(aln["ti_tv_ratio"])

        # All 8 CSV tables exist and parse cleanly
        expected_csvs = {
            "gen_ozet_tablosu.csv": {"Gen", "Erisim_Kodu", "Kaynak", "BPE_Token_Full", "BPE_Token_CDS", "GC_Yuzde", "Tm_NN_Indeks_C", "Tm_Metot", "Tm_NN_40bp_C", "CpG_OE"},
            "klinik_varyant_skorlari.csv": {"ID", "Gen", "DNABERT2_Delta_PLL", "DNABERT2_Delta_Center_LL", "DNABERT2_Local_Max_L2", "BPE_Sinir_Kaymasi"},
            "ism_mutagenez_tablosu.csv": {"cds_pos", "ref", "alt", "l2_shift", "max_l2_shift", "delta_pll", "delta_pll_per_bp_window", "delta_pll_core_raw", "bpe_boundary_shift"},
            "varyant_ayrim_metrikleri.csv": {"Kaynak", "Metrik", "Yon", "ROC_AUC", "Mann_Whitney_U", "Mann_Whitney_p", "n_Patojenik", "n_Sessiz"},
            "dnabert2_benzerlik_matrisi.csv": {"Gen"},
            "ikili_hizalama_ozeti.csv": {"Karsilastirma", "Ozdeslik_Yuzde", "SNP", "InDel", "Nonsense", "Frameshift", "DNABERT2_MaxPool_CosSim"},
            "iki_birey_snp_mlm_skorlari.csv": {"pos", "b1", "b2", "delta_pll", "local_l2_shift", "bpe_boundary_shift"},
            "lora_egitim_gecmisi.csv": {"epoch", "train_loss", "val_loss", "val_macro_f1", "val_roc_auc"},
        }
        for fname, req_cols in expected_csvs.items():
            fpath = TABLES_DIR / fname
            self.assertTrue(fpath.exists(), f"Missing CSV table: {fname}")
            with open(fpath, "r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertIsNotNone(reader.fieldnames)
                missing = req_cols - set(reader.fieldnames or [])
                self.assertFalse(missing, f"{fname} missing columns: {missing}")

        # Dashboard HTML JS syntax check
        dash_path = RESULTS_DIR / "genomik_dashboard.html"
        if dash_path.exists():
            _check_html_js_syntax(dash_path)

        # LaTeX built-in package compliance
        tex_path = RESULTS_DIR / "bilimsel_rapor.tex"
        if tex_path.exists():
            tex_txt = tex_path.read_text(encoding="utf-8")
            self.assertNotIn(r"\usepackage{float}", tex_txt)
            self.assertNotIn(r"\usepackage{booktabs}", tex_txt)


class TestEvaluationPrimitives(unittest.TestCase):
    """Pure numpy-only split and discrimination primitives (no scipy/sklearn)."""

    def test_the_same_quantity_is_not_ranked_twice(self) -> None:
        """score_variant_zero_shot fills delta_pll and delta_pll_core_raw from one
        number, so scoring both produced two identical rows in every report."""
        from bioplatform.evaluation import DISCRIMINATION_METRICS, _discriminate

        names = [name for name, _ in DISCRIMINATION_METRICS]
        self.assertIn("delta_pll_core_raw", names)
        self.assertNotIn("delta_pll", names)

        labelled = [
            (1, {"delta_pll": 0.9 + i, "delta_pll_core_raw": 0.9 + i}) for i in range(3)
        ] + [(0, {"delta_pll": 0.1 + i, "delta_pll_core_raw": 0.1 + i}) for i in range(3)]
        res = _discriminate(labelled, min_per_class=3)
        self.assertEqual(list(res["metrics"]), ["delta_pll_core_raw"])

    def test_roc_auc_refuses_non_finite_scores_instead_of_ranking_them(self) -> None:
        """A NaN sorts arbitrarily, so a silent AUC would be a made-up number."""
        with self.assertRaises(ValueError):
            roc_auc([1, 1, 0, 0], [0.9, float("nan"), 0.2, 0.1])
        with self.assertRaises(ValueError):
            roc_auc([1, 1, 0, 0], [0.9, float("inf"), 0.2, 0.1])

    def test_mann_whitney_refuses_non_finite_scores(self) -> None:
        with self.assertRaises(ValueError):
            mann_whitney_u([0.9, float("nan"), 0.8], [0.2, 0.1, 0.3])

    def test_discrimination_drops_a_non_finite_value_like_a_missing_one(self) -> None:
        """The pipeline must degrade to a smaller n, not crash and not invent an AUC."""
        from bioplatform.evaluation import _discriminate

        labelled = [(1, {"l2_shift": 0.9 + i}) for i in range(4)]
        labelled += [(0, {"l2_shift": 0.1 + i}) for i in range(3)]
        labelled[0][1]["l2_shift"] = float("nan")

        res = _discriminate(labelled, min_per_class=3)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["metrics"]["l2_shift"]["n_positive"], 3)
        self.assertEqual(res["metrics"]["l2_shift"]["n_negative"], 3)

    def test_grouped_split_never_shares_a_group(self) -> None:
        groups = ["TP53"] * 8 + ["HBB"] * 6 + ["INS"] * 6 + ["HBD"] * 6
        labels = ([1] * 4 + [0] * 4) * 1 + ([1] * 3 + [0] * 3) * 3
        res = grouped_split_indices(groups, labels, n_splits=4, seed=42)
        self.assertEqual(res["status"], "ok")
        self.assertGreaterEqual(len(res["folds"]), 1)
        for tr, te in res["folds"]:
            tr_g = {groups[i] for i in tr}
            te_g = {groups[i] for i in te}
            self.assertEqual(tr_g & te_g, set())
            self.assertTrue(te_g)

    def test_grouped_split_reports_insufficient_groups(self) -> None:
        res = grouped_split_indices(["TP53"] * 5 + ["HBB"] * 5, [1, 1, 1, 0, 0] * 2, n_splits=5)
        self.assertEqual(res["status"], "insufficient_groups")
        self.assertEqual(res["folds"], [])

    def test_roc_auc_matches_known_values_and_handles_single_class(self) -> None:
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]), 1.0, places=6)
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.4, 0.3, 0.2, 0.1]), 0.0, places=6)
        self.assertAlmostEqual(roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5, places=6)
        self.assertIsNone(roc_auc([1, 1, 1], [0.1, 0.2, 0.3]))

    def test_mann_whitney_separated_and_too_small(self) -> None:
        u, p = mann_whitney_u([5.0, 6.0, 7.0, 8.0], [1.0, 2.0, 3.0, 4.0])
        self.assertIsNotNone(u)
        self.assertIsNotNone(p)
        self.assertLess(p, 0.05)
        self.assertEqual(mann_whitney_u([1.0], [2.0]), (None, None))

    def test_disjoint_partition_keeps_genes_apart(self) -> None:
        groups = sum(([g] * 6 for g in ["A", "B", "C", "D", "E", "F"]), [])
        labels = [1, 1, 1, 0, 0, 0] * 6
        part = disjoint_group_partition(groups, labels, seed=42)
        self.assertIsNotNone(part)
        sets = [{groups[i] for i in part[k]} for k in ("train", "val", "test")]
        self.assertEqual(sets[0] & sets[1], set())
        self.assertEqual(sets[0] & sets[2], set())
        self.assertEqual(sets[1] & sets[2], set())
        for k in ("train", "val", "test"):
            self.assertEqual({labels[i] for i in part[k]}, {0, 1})


class TestVariantScoringContract(unittest.TestCase):
    """Window arithmetic that keeps ref/mut PLL comparable across tokenisations."""

    def test_window_pll_normalisation_is_length_matched(self) -> None:
        from bioplatform.evaluation import window_bp_normalise

        self.assertAlmostEqual(window_bp_normalise(-120.0, 240), -0.5, places=9)
        self.assertEqual(window_bp_normalise(-120.0, 0), 0.0)

    def test_edge_position_windows_stay_equal_length(self) -> None:
        from bioplatform.evaluation import variant_window_bounds

        seq_len = 50
        for pos in (0, 1, 25, 48, 49):
            lo, hi, center = variant_window_bounds(pos, seq_len, radius=128)
            self.assertEqual((lo, hi), (0, 50))
            self.assertEqual(center, pos)
            self.assertTrue(0 <= center < hi - lo)

    def test_interior_window_is_clipped_symmetrically(self) -> None:
        from bioplatform.evaluation import variant_window_bounds

        lo, hi, center = variant_window_bounds(500, 2000, radius=128)
        self.assertEqual((lo, hi), (372, 629))
        self.assertEqual(center, 128)
        lo2, hi2, center2 = variant_window_bounds(0, 2000, radius=128)
        self.assertEqual((lo2, hi2), (0, 129))
        self.assertEqual(center2, 0)


class TestGroupedProbeContract(unittest.TestCase):
    """Probe cross-validation must declare how it split and never share a gene."""

    def test_probe_result_schema_declares_split_strategy(self) -> None:
        from bioplatform.evaluation import summarise_probe_split

        res = summarise_probe_split(
            groups=["TP53"] * 6 + ["HBB"] * 6 + ["HBD"] * 6 + ["INS"] * 6,
            labels=[1, 1, 1, 0, 0, 0] * 4,
            n_splits=4,
            seed=42,
        )
        self.assertEqual(res["status"], "ok")
        self.assertIn(res["split_strategy"], ("leave_one_group_out", "stratified_group_kfold"))
        self.assertEqual(res["n_groups"], 4)
        self.assertIsInstance(res["skipped_folds"], int)

    def test_probe_degrades_on_two_gene_panel(self) -> None:
        from bioplatform.evaluation import summarise_probe_split

        res = summarise_probe_split(["TP53"] * 6 + ["HBB"] * 6, [1, 1, 1, 0, 0, 0] * 2, n_splits=5, seed=42)
        self.assertEqual(res["status"], "insufficient_groups")


class TestLoraSplitHygiene(unittest.TestCase):
    """LoRA windows must carry their gene so train/test can be kept disjoint."""

    def test_dataset_returns_gene_groups_aligned_with_sequences(self) -> None:
        from bioplatform.evaluation import build_cds_utr_windows

        genes = [_fake_gene("TP53", cds=(60, 400)), _fake_gene("HBB", cds=(50, 330))]
        seqs, labels, groups = build_cds_utr_windows(genes)
        self.assertEqual(len(seqs), len(labels))
        self.assertEqual(len(seqs), len(groups))
        self.assertEqual(set(groups), {"TP53", "HBB"})
        self.assertEqual(set(labels), {0, 1})

    def test_six_gene_panel_splits_without_sharing_a_gene(self) -> None:
        from bioplatform.evaluation import build_cds_utr_windows, disjoint_group_partition

        genes = [_fake_gene(s, cds=(60, 400)) for s in ("A", "B", "C", "D", "E", "F")]
        _, labels, groups = build_cds_utr_windows(genes)
        part = disjoint_group_partition(groups, labels, seed=42)
        self.assertIsNotNone(part)
        gene_sets = {k: {groups[i] for i in part[k]} for k in ("train", "val", "test")}
        self.assertEqual(gene_sets["train"] & gene_sets["test"], set())
        self.assertEqual(gene_sets["train"] & gene_sets["val"], set())
        self.assertEqual(gene_sets["val"] & gene_sets["test"], set())


class TestVariantDiscrimination(unittest.TestCase):
    """Does any score actually separate pathogenic variants from silent ones?"""

    @staticmethod
    def _records() -> list:
        # l2_shift separates perfectly; the likelihood metric does not.
        pos_pll = [-0.8, 0.5, -0.3, 0.9, -0.1, 0.4]
        neg_pll = [0.1, -0.6, 0.7, -0.2, 0.3, -0.5]
        recs = [
            {"consequence": "Missense", "l2_shift": 0.9, "delta_pll_per_bp_window": v}
            for v in pos_pll
        ]
        recs += [
            {"consequence": "Synonymous", "l2_shift": 0.2, "delta_pll_per_bp_window": v}
            for v in neg_pll
        ]
        return recs

    def test_ranks_metrics_and_reports_counts(self) -> None:
        from bioplatform.evaluation import build_variant_discrimination

        res = build_variant_discrimination(self._records(), [])
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["metrics"]["l2_shift"]["n_positive"], 6)
        self.assertEqual(res["metrics"]["l2_shift"]["n_negative"], 6)
        self.assertAlmostEqual(res["metrics"]["l2_shift"]["roc_auc"], 1.0, places=6)
        self.assertEqual(res["metrics_ranked"][0], "l2_shift")
        self.assertLess(res["metrics"]["delta_pll_per_bp_window"]["roc_auc"], 0.9)

    def test_single_class_returns_status_not_nan(self) -> None:
        from bioplatform.evaluation import build_variant_discrimination

        recs = [
            {"consequence": "Synonymous", "l2_shift": 0.2, "delta_pll_per_bp_window": 0.1}
            for _ in range(6)
        ]
        res = build_variant_discrimination(recs, [])
        self.assertEqual(res["status"], "insufficient_classes")
        self.assertEqual(res["metrics"], {})

    def test_clinical_variants_are_scored_separately(self) -> None:
        from bioplatform.evaluation import build_variant_discrimination

        clinical = [
            {"category": "Patojenik Missense", "scores": {"l2_shift": 0.8 + i * 0.01}}
            for i in range(4)
        ] + [
            {"category": "Eşanlamlı Kontrol", "scores": {"l2_shift": 0.1 + i * 0.01}}
            for i in range(3)
        ]
        res = build_variant_discrimination(self._records(), clinical)
        self.assertEqual(res["clinical"]["status"], "ok")
        self.assertEqual(res["clinical"]["metrics"]["l2_shift"]["n_positive"], 4)
        self.assertAlmostEqual(res["clinical"]["metrics"]["l2_shift"]["roc_auc"], 1.0, places=6)


class TestMeltingTemperatureLabelling(unittest.TestCase):
    """Tm must say which formula produced it, and nearest-neighbour Tm only
    means something for an oligo, not for a whole transcript."""

    def test_long_sequence_labels_method_and_adds_oligo_tm(self) -> None:
        from bioplatform.genomics import compute_tm_annotated

        res = compute_tm_annotated("ATGCGTAC" * 300)
        self.assertEqual(res["tm_method"], "nearest_neighbor_whole_sequence")
        self.assertEqual(res["tm_nn_40bp_window_bp"], 40)
        self.assertEqual(res["tm_nn_40bp_n_windows"], 60)
        self.assertIsNotNone(res["tm_nn_40bp"])

    def test_short_sequence_uses_wallace_rule(self) -> None:
        from bioplatform.genomics import compute_tm_annotated

        res = compute_tm_annotated("ATGCGTACGT")
        self.assertEqual(res["tm_method"], "wallace_rule")
        self.assertEqual(res["tm_c"], 30.0)  # 2*(A+T=5) + 4*(G+C=5)
        self.assertIsNone(res["tm_nn_40bp"])

    def test_method_notes_are_turkish_like_every_other_generated_string(self) -> None:
        """The notes reach yorum.md, the PDF and the CSV, all of which are Turkish."""
        from bioplatform.genomics import TM_METHOD_NOTES

        for key, note in TM_METHOD_NOTES.items():
            with self.subTest(method=key):
                self.assertNotRegex(
                    note,
                    r"(?i)\b(the|over|whole|sequence|value|not|under|present|unavailable)\b",
                )
        self.assertIn("oligonükleotit", TM_METHOD_NOTES["nearest_neighbor_whole_sequence"])
        self.assertIn("Wallace", TM_METHOD_NOTES["wallace_rule"])
        self.assertIn("tanımsız", TM_METHOD_NOTES["undefined_no_unambiguous_bases"])

    def test_ambiguous_bases_are_dropped_not_counted(self) -> None:
        from bioplatform.genomics import compute_tm_annotated

        clean = compute_tm_annotated("ATGC" * 20)
        with_n = compute_tm_annotated("ATGC" * 10 + "NNNN" + "ATGC" * 10)
        self.assertEqual(clean["tm_c"], with_n["tm_c"])
        self.assertEqual(clean["tm_method"], with_n["tm_method"])

    def test_all_ambiguous_sequence_is_undefined_not_zero_celsius(self) -> None:
        from bioplatform.genomics import compute_tm_annotated

        res = compute_tm_annotated("N" * 50)
        self.assertEqual(res["tm_method"], "undefined_no_unambiguous_bases")
        self.assertIsNone(res["tm_nn_40bp"])
        self.assertEqual(res["tm_c"], 0.0)


# Any absolute home-directory path, on Windows or POSIX, carries a username.
ABSOLUTE_USER_PATH = re.compile(
    r"(?:[A-Za-z]:[\\/]{1,2}Users[\\/]{1,2}[^\\/\s\"']+)|(?:/(?:home|Users)/[^/\s\"']+)"
)


class TestPathPrivacy(unittest.TestCase):
    """No generated output may carry the operator's username."""

    def test_project_paths_become_repo_relative(self) -> None:
        from bioplatform.config import PROJECT_ROOT, repo_relative

        self.assertEqual(
            repo_relative(PROJECT_ROOT / "configs" / "study_config.json"),
            "configs/study_config.json",
        )

    def test_home_paths_become_tilde_paths(self) -> None:
        from bioplatform.config import repo_relative

        self.assertEqual(repo_relative(Path.home() / "DNABERT_2"), "~/DNABERT_2")

    def test_unrelated_paths_keep_only_the_basename(self) -> None:
        from bioplatform.config import repo_relative

        self.assertEqual(repo_relative(Path("D:/elsewhere/deep/thing.txt")), "thing.txt")
        self.assertEqual(repo_relative(None), "")

    def test_no_generated_output_contains_an_absolute_user_path(self) -> None:
        targets = [BUNDLE_PATH, RESULTS_DIR / "genomik_dashboard.html"]
        targets += sorted(TABLES_DIR.glob("*.csv"))
        targets += sorted((RESULTS_DIR / "lora_adapter").glob("*/metrics.json"))
        checked = 0
        for path in targets:
            if not path.exists():
                continue
            checked += 1
            hits = ABSOLUTE_USER_PATH.findall(path.read_text(encoding="utf-8", errors="replace"))
            self.assertEqual(
                hits[:3], [], f"{path.name} leaks an absolute user path: {hits[:3]}"
            )
        self.assertGreater(checked, 0, "no generated outputs were available to scan")

    def test_source_tree_has_no_hardcoded_user_path(self) -> None:
        for path in sorted((PROJECT_ROOT / "src").rglob("*.py")):
            hits = ABSOLUTE_USER_PATH.findall(path.read_text(encoding="utf-8"))
            self.assertEqual(hits[:3], [], f"{path.name} hardcodes a user path: {hits[:3]}")


class TestProjectManifests(unittest.TestCase):
    """A reader must be able to install the two environments and know the licence."""

    def test_render_requirements_pin_every_import(self) -> None:
        req = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
        for pkg in ("numpy", "matplotlib", "biopython", "requests", "pandas", "rich", "pillow"):
            self.assertRegex(req, rf"(?mi)^{pkg}==\S+")
        self.assertNotRegex(req, r"(?mi)^(torch|peft|transformers)")

    def test_gpu_requirements_pin_the_compute_stack(self) -> None:
        req = (PROJECT_ROOT / "requirements-gpu.txt").read_text(encoding="utf-8")
        for pkg in ("torch", "transformers", "peft", "accelerate", "scikit-learn", "scipy", "einops"):
            self.assertRegex(req, rf"(?mi)^{pkg}==\S+")

    def test_conda_environment_file_names_the_dna_env_and_python_38(self) -> None:
        env = (PROJECT_ROOT / "environment-dna.yml").read_text(encoding="utf-8")
        self.assertRegex(env, r"(?m)^name:\s*dna\s*$")
        self.assertIn("python=3.8", env)

    def test_licence_is_present_and_names_the_author(self) -> None:
        lic = (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", lic)
        self.assertIn("2026", lic)
        self.assertIn("Oğuzhan Canbaz", lic)

    def test_readme_documents_both_environments(self) -> None:
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        for token in ("requirements.txt", "requirements-gpu.txt", "environment-dna.yml", "LICENSE"):
            self.assertIn(token, readme)


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib only present in the render environment")
class TestMethodValidationFigure(unittest.TestCase):
    """Figure 06 is where the leaky numbers and the honest ones sit side by side."""

    @staticmethod
    def _bundle() -> Dict[str, Any]:
        bundle = _build_edge_case_bundle(with_optional_rich_fields=True)
        bundle["variant_discrimination"] = {
            "status": "ok",
            "source": "in_silico_mutagenesis",
            "n_records": 135,
            "positive_classes": ["Missense", "Nonsense"],
            "negative_classes": ["Synonymous"],
            "metrics_ranked": ["cos_dist", "l2_shift", "delta_pll_per_bp_window", "delta_pll_core_raw"],
            "metrics": {
                "cos_dist": {"roc_auc": 0.6402, "mann_whitney_p": 0.013, "n_positive": 99,
                             "n_negative": 36, "mean_positive": 0.31, "mean_negative": 0.22,
                             "direction": "higher_is_pathogenic", "mann_whitney_u": 2100.0},
                "l2_shift": {"roc_auc": 0.6375, "mann_whitney_p": 0.0149, "n_positive": 99,
                             "n_negative": 36, "mean_positive": 0.9, "mean_negative": 0.7,
                             "direction": "higher_is_pathogenic", "mann_whitney_u": 2080.0},
                "delta_pll_per_bp_window": {"roc_auc": 0.5510, "mann_whitney_p": 0.33, "n_positive": 99,
                                            "n_negative": 36, "mean_positive": -0.004, "mean_negative": -0.001,
                                            "direction": "lower_is_pathogenic", "mann_whitney_u": 1900.0},
                "delta_pll_core_raw": {"roc_auc": 0.4202, "mann_whitney_p": 0.347, "n_positive": 99,
                                       "n_negative": 36, "mean_positive": 0.4, "mean_negative": -0.2,
                                       "direction": "lower_is_pathogenic", "mann_whitney_u": 1500.0},
            },
            "clinical": {"status": "insufficient_classes", "metrics": {}, "metrics_ranked": [], "n_records": 10},
        }
        bundle["manifold"]["linear_probe_cds_vs_utr"] = {
            "status": "ok", "split_strategy": "stratified_group_kfold", "n_groups": 6,
            "skipped_folds": 0, "cv_folds": 5, "n_samples": 70, "n_cds": 36, "n_utr": 34,
            "accuracy": 0.74, "macro_f1": 0.73, "mcc": 0.48, "roc_auc": 0.81,
            "leaky_random_cv": {"status": "ok", "cv_folds": 5, "split_strategy": "random_stratified_kfold",
                                "accuracy": 0.96, "macro_f1": 0.96, "mcc": 0.91, "roc_auc": 0.992},
        }
        return bundle

    def test_discrimination_bar_label_reports_each_metrics_own_sample_size(self) -> None:
        """ΔPLL metrics are scored on the MLM core only, so they rest on fewer
        variants than the L2 metrics; one shared 'n=135' caption would hide that."""
        from bioplatform.visualizations import discrimination_bar_label

        wide = {"roc_auc": 0.6401515, "mann_whitney_p": 0.0130326,
                "n_positive": 99, "n_negative": 36}
        narrow = {"roc_auc": 0.5811170, "mann_whitney_p": 0.3394178,
                  "n_positive": 47, "n_negative": 16}
        self.assertEqual(discrimination_bar_label(wide), "0.640  (p=0.013, n=135)")
        self.assertEqual(discrimination_bar_label(narrow), "0.581  (p=0.339, n=63)")

        tiny_p = {"roc_auc": 0.9, "mann_whitney_p": 2.5e-5, "n_positive": 4, "n_negative": 4}
        self.assertEqual(discrimination_bar_label(tiny_p), "0.900  (p=2.5e-05, n=8)")

        unknown = {"roc_auc": 0.5, "mann_whitney_p": None,
                   "n_positive": None, "n_negative": None}
        self.assertEqual(discrimination_bar_label(unknown), "0.500  (p=n/a)")

    def test_method_validation_figure_is_written(self) -> None:
        from bioplatform.visualizations import plot_method_validation

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "06_metot_dogrulama.png"
            plot_method_validation(self._bundle(), out)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 10000)

    def test_figure_survives_a_bundle_with_no_discrimination_block(self) -> None:
        from bioplatform.visualizations import plot_method_validation

        bundle = _build_edge_case_bundle(with_optional_rich_fields=False)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "06_metot_dogrulama.png"
            plot_method_validation(bundle, out)
            self.assertTrue(out.exists())


class TestDashboardMethodValidationTab(unittest.TestCase):
    """The dashboard must carry the method-validation story, not just the headline."""

    def test_tab_renders_with_leaky_comparison_and_discrimination(self) -> None:
        bundle = TestMethodValidationFigure._bundle()
        with tempfile.TemporaryDirectory() as tmp:
            html_path = generate_interactive_dashboard(bundle, Path(tmp) / "dash.html")
            _check_html_js_syntax(html_path)
            html = html_path.read_text(encoding="utf-8")

            self.assertIn('data-tab="tab-method"', html)
            self.assertIn('id="tab-method"', html)
            self.assertIn("Metot Doğrulama", html)
            # the leaky number and the honest one must both be visible
            self.assertIn("0.992", html)
            self.assertIn("0.81", html)
            # and the best discriminating score must be named
            self.assertIn("cos_dist", html)
            self.assertIn("stratified_group_kfold", html)

    def test_discrimination_table_shows_each_metrics_own_n(self) -> None:
        """Same rule as the figure and the report: the ΔPLL family covers fewer
        variants, so the tab must not caption every row with one shared n."""
        bundle = TestMethodValidationFigure._bundle()
        with tempfile.TemporaryDirectory() as tmp:
            html_path = generate_interactive_dashboard(bundle, Path(tmp) / "dash.html")
            _check_html_js_syntax(html_path)
            html = html_path.read_text(encoding="utf-8")

            header = html[html.index('id="methodDiscTable"'):html.index('id="methodDiscBody"')]
            self.assertIn("<th>n</th>", header)
            row_builder = html[html.index("const discBody"):html.index("const limits")]
            self.assertIn("m.n_positive", row_builder)
            self.assertIn("m.n_negative", row_builder)
            # the footnote must not pin one sample size onto every metric
            self.assertNotIn("n=${disc.n_records}", row_builder)

    def test_tab_degrades_when_the_bundle_has_neither_block(self) -> None:
        bundle = _build_edge_case_bundle(with_optional_rich_fields=False)
        bundle.pop("variant_discrimination", None)
        bundle["manifold"].pop("linear_probe_cds_vs_utr", None)
        with tempfile.TemporaryDirectory() as tmp:
            html_path = generate_interactive_dashboard(bundle, Path(tmp) / "dash.html")
            _check_html_js_syntax(html_path)
            self.assertIn('id="tab-method"', html_path.read_text(encoding="utf-8"))


class TestPdfFigureDownsampling(unittest.TestCase):
    """300-DPI PNGs are ~780 DPI once placed in the PDF; embedding them whole
    pushed the report past the size GitHub will preview inline."""

    @staticmethod
    def _wide_png(path: Path, width: int = 5400, height: int = 2280) -> Path:
        from PIL import Image  # noqa: PLC0415 - optional, render environment only

        rng = random.Random(7)
        img = Image.new("RGBA", (width, height))
        # noise defeats PNG filtering, so the source is genuinely large
        img.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256), 255)
                     for _ in range(width * height)])
        img.save(path)
        return path

    @unittest.skipUnless(HAS_PILLOW, "Pillow only present in the render environment")
    def test_copy_is_bounded_in_width_and_smaller_on_disk(self) -> None:
        from PIL import Image

        from bioplatform.report_generator import prepare_pdf_figure

        with tempfile.TemporaryDirectory() as tmp:
            src = self._wide_png(Path(tmp) / "06_metot_dogrulama.png")
            dst = Path(tmp) / "out" / "06_metot_dogrulama.png"
            result = prepare_pdf_figure(src, dst, max_width_px=2000)

            self.assertEqual(result, dst)
            self.assertTrue(dst.exists())
            with Image.open(dst) as out:
                self.assertEqual(out.width, 2000)
                self.assertEqual(out.height, round(2280 * 2000 / 5400))
            self.assertLess(dst.stat().st_size, src.stat().st_size)

    @unittest.skipUnless(HAS_PILLOW, "Pillow only present in the render environment")
    def test_narrow_figure_is_left_alone(self) -> None:
        from bioplatform.report_generator import prepare_pdf_figure

        with tempfile.TemporaryDirectory() as tmp:
            src = self._wide_png(Path(tmp) / "small.png", width=900, height=400)
            dst = Path(tmp) / "out" / "small.png"
            self.assertEqual(prepare_pdf_figure(src, dst, max_width_px=2000), src)
            self.assertFalse(dst.exists())

    def test_falls_back_to_the_original_without_pillow(self) -> None:
        """The compute environment has no Pillow; the report must still build."""
        from bioplatform import report_generator

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "fig.png"
            src.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
            dst = Path(tmp) / "out" / "fig.png"
            with mock.patch.dict(sys.modules, {"PIL": None, "PIL.Image": None}):
                self.assertEqual(
                    report_generator.prepare_pdf_figure(src, dst, max_width_px=10), src
                )

    def test_missing_source_is_returned_unchanged(self) -> None:
        from bioplatform.report_generator import prepare_pdf_figure

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.png"
            self.assertEqual(prepare_pdf_figure(missing, Path(tmp) / "o.png"), missing)


class TestReportMethodSections(unittest.TestCase):
    """The reports must state the split, the discrimination result and the limits."""

    def test_markdown_report_carries_the_method_validation_section(self) -> None:
        bundle = TestMethodValidationFigure._bundle()
        bundle["lora_benchmark"] = dict(
            bundle.get("lora_benchmark") or {}, test_genes=["TP53"], val_genes=["INS"],
            split_strategy="group_shuffle_by_gene",
        )
        with tempfile.TemporaryDirectory() as tmp:
            md = generate_markdown_report(bundle, Path(tmp) / "yorum.md").read_text(encoding="utf-8")
            self.assertIn("Metot Doğrulama", md)
            self.assertIn("0.992", md)          # the leaky number, named as such
            self.assertIn("cos_dist", md)        # the best discriminating score
            self.assertIn("stratified_group_kfold", md)
            self.assertIn("Sınırlar", md)

    def test_discrimination_table_reports_each_metrics_own_n(self) -> None:
        """The ΔPLL family covers only the MLM core, so its rows rest on fewer
        variants than the L2 rows; one shared n in the prose would hide that."""
        bundle = TestMethodValidationFigure._bundle()
        for name in ("delta_pll_per_bp_window", "delta_pll_core_raw"):
            bundle["variant_discrimination"]["metrics"][name].update(
                {"n_positive": 47, "n_negative": 16})
        with tempfile.TemporaryDirectory() as tmp:
            md = generate_markdown_report(bundle, Path(tmp) / "yorum.md").read_text(encoding="utf-8")
            rows = {line.split("|")[1].strip(): line
                    for line in md.splitlines() if line.startswith("| `")}
            self.assertIn("135", rows["`cos_dist`"])
            self.assertIn("63", rows["`delta_pll_per_bp_window`"])

    def test_latex_report_carries_the_same_section(self) -> None:
        bundle = TestMethodValidationFigure._bundle()
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            res = generate_latex_and_pdf_report(bundle, tdir, tdir / "rapor.tex", compile_pdf=False)
            tex = Path(res["tex_path"]).read_text(encoding="utf-8")
            self.assertIn("Metot", tex)
            self.assertIn("0.992", tex)
            self.assertIn("cos\\_dist", tex)
            self.assertNotIn("→", tex)
            # pdflatex with inputenc/T1 cannot typeset a raw Greek delta
            self.assertNotIn("Δ", tex)


if __name__ == "__main__":
    unittest.main()
