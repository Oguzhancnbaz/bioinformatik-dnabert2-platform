"""Stage 1+2 Compute Entrypoint: NCBI/BioPython + Alignment + DNABERT-2 CUDA + PEFT LoRA."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from bioplatform.alignment import compare_two_sequences
from bioplatform.config import (
    BUNDLE_PATH,
    DATA_DIR,
    DEFAULT_CONFIG_PATH,
    EXTERNAL_COMPARE_DIR,
    TABLES_DIR,
    repo_relative,
    ensure_directories,
    load_study_config,
)
from bioplatform.dnabert_engine import DNABERT2Engine
from bioplatform.evaluation import build_variant_discrimination
from bioplatform.genomics import apply_cds_point_mutation, extract_gene_architecture
from bioplatform.lora_benchmark import run_lora_cds_vs_utr_benchmark
from bioplatform.ncbi_fetcher import fetch_gene_panel, load_fasta_pair


def _write_csv(
    path: Path,
    rows: List[Dict[str, Any]],
    fieldnames: Optional[List[str]] = None,
) -> None:
    """Write CSV table, always overwriting stale files (header-only when rows is empty)."""
    cols = fieldnames if fieldnames is not None else (list(rows[0].keys()) if rows else [])
    if not cols:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        if rows:
            writer.writerows(rows)


def _cap_alignment_pair(s1: str, s2: str, max_dp_cells: int = 4_000_000, max_bp: int = 1500) -> Tuple[str, str, bool]:
    """Guard global PairwiseAligner DP table size on very long custom CDS pairs."""
    if len(s1) * len(s2) > max_dp_cells:
        return s1[:max_bp], s2[:max_bp], True
    return s1, s2, False


def run_compute_stage(
    config_path: Optional[Path] = None,
    force_refresh: bool = False,
    skip_lora: bool = False,
    fasta1: Optional[Path] = None,
    fasta2: Optional[Path] = None,
    custom_genes: Optional[List[str]] = None,
) -> Path:
    """Execute full biological + deep learning analysis and persist JSON bundle + CSV tables."""
    ensure_directories()
    resolved_cfg_path = config_path or DEFAULT_CONFIG_PATH
    cfg = load_study_config(resolved_cfg_path)

    if custom_genes:
        palette = ["#38BDF8", "#A78BFA", "#34D399", "#FBBF24", "#F472B6", "#818CF8"]
        known_by_sym = {g["symbol"].upper(): g for g in cfg.get("genes", [])}
        known_by_acc = {g["accession"].upper(): g for g in cfg.get("genes", [])}
        parsed_genes = []
        for idx, item in enumerate(custom_genes):
            if "=" in item:
                sym, acc = item.split("=", 1)
            else:
                sym, acc = item, item
            sym_clean = sym.strip()
            acc_clean = acc.strip()
            known = known_by_sym.get(sym_clean.upper()) or known_by_acc.get(acc_clean.upper())
            if known is not None:
                spec = dict(known)
                spec["symbol"] = sym_clean
                spec["accession"] = acc_clean
            else:
                spec = {
                    "symbol": sym_clean,
                    "accession": acc_clean,
                    "family": "Özel Panel",
                    "chromosome": "-",
                    "role": "Kullanıcı tarafından tanımlanan NCBI RefSeq kaydı",
                    "color": palette[idx % len(palette)],
                }
            parsed_genes.append(spec)
        cfg["genes"] = parsed_genes

    print("[1/6] NCBI RefSeq GenBank kayıtları alınıyor / önbellekten yükleniyor...")
    records = fetch_gene_panel(cfg["genes"], force_refresh=force_refresh)

    print("[2/6] BioPython biyofizik, 5'UTR/CDS/3'UTR, ekzon ve RSCU analizi yapılıyor...")
    genes: List[Dict[str, Any]] = []
    gene_map: Dict[str, Dict[str, Any]] = {}
    for spec in cfg["genes"]:
        g_data = extract_gene_architecture(records[spec["symbol"]], spec)
        genes.append(g_data)
        gene_map[g_data["symbol"]] = g_data
        bio = g_data["biophysics"]
        print(
            f"  - {g_data['symbol']:6s} ({g_data['accession']}): "
            f"{bio['length']:4d} bp | CDS={g_data['regions']['cds']['length']:4d} bp ({g_data['protein_length']:3d} aa) | "
            f"GC=%{bio['gc_pct']:5.2f} | TmNNidx={bio['tm_c']:5.2f}C | CpG O/E={bio['cpg_oe']:.3f} [{g_data['annotation_source']}]"
        )

    print("[3/6] DNABERT-2-117M CUDA motoru yükleniyor ve çoklu gen embedding manifoldu çıkarılıyor...")
    db_cfg = cfg["dnabert2"]
    ctx_radius = int(db_cfg.get("variant_context_radius", 128))
    pll_core_radius = int(db_cfg.get("pll_core_radius", 12))
    snp_mlm_limit = int(db_cfg.get("alignment_snp_mlm_limit", 20))

    engine = DNABERT2Engine(
        model_name=db_cfg["model_name"],
        use_fp16=db_cfg.get("use_fp16", True),
        batch_size=int(db_cfg.get("batch_size", 24)),
    )
    print(f"  - Cihaz: {engine.device.upper()} ({engine.gpu_name}, {engine.vram_gb} GB VRAM)")

    manifold = engine.analyze_gene_manifold(
        genes,
        window_size=int(db_cfg.get("window_size", 192)),
        window_stride=int(db_cfg.get("window_stride", 96)),
    )
    probe = manifold["linear_probe_cds_vs_utr"]
    if probe.get("status") == "ok":
        print(
            f"  - Dondurulmuş DNABERT-2 Lineer Prob (CDS vs UTR {probe['cv_folds']}-Kat CV): "
            f"Acc={probe['accuracy']:.3f} | F1={probe['macro_f1']:.3f} | MCC={probe['mcc']:.3f} | AUC={probe['roc_auc']:.3f}"
        )
    fam_probe = manifold["linear_probe_gene_family"]
    if fam_probe.get("status") == "ok":
        print(
            f"  - Gen Ailesi Probu ({fam_probe['cv_folds']}-Kat CV): "
            f"Acc={fam_probe['accuracy']:.3f} | F1={fam_probe['macro_f1']:.3f} | "
            f"MCC={fam_probe['mcc']:.3f} | OvR-AUC={fam_probe['roc_auc']:.3f}"
        )

    print("[4/6] Klinik varyant paneli (Patojenik vs Sessiz Kontrol) DNABERT-2 MLM sıfır-atış skorlaması...")
    clinical_results: List[Dict[str, Any]] = []
    for vspec in cfg.get("clinical_variants", []):
        gsym = vspec["gene"]
        if gsym not in gene_map:
            continue
        gdata = gene_map[gsym]
        try:
            mut_info = apply_cds_point_mutation(
                gdata,
                cds_pos_1based=int(vspec["cds_pos_1based"]),
                ref_base=vspec["ref"],
                alt_base=vspec["alt"],
            )
        except ValueError as exc:
            print(f"  [UYARI] Varyant atlandı ({vspec['id']}): {exc}")
            continue

        score = engine.score_variant_zero_shot(
            gdata["sequence"],
            tx_pos_0based=mut_info["tx_pos_0based"],
            alt_base=vspec["alt"],
            context_radius=ctx_radius,
            pll_core_radius=pll_core_radius,
            include_profile=True,
        )
        combined = {
            "id": vspec["id"],
            "gene": gsym,
            "label": vspec["label"],
            "hgvs_c": vspec["hgvs_c"],
            "category": vspec["category"],
            "clinical_note": vspec["clinical_note"],
            "tx_pos_1based": mut_info["tx_pos_1based"],
            "cds_pos_1based": mut_info["cds_pos_1based"],
            "codon_index": mut_info["codon_index_1based"],
            "ref_base": mut_info["ref_base"],
            "alt_base": mut_info["alt_base"],
            "ref_codon": mut_info["ref_codon"],
            "mut_codon": mut_info["mut_codon"],
            "ref_aa": mut_info["ref_aa3"],
            "mut_aa": mut_info["mut_aa3"],
            "consequence": mut_info["consequence"],
            "sub_class": mut_info["sub_class"],
            "scores": score,
        }
        clinical_results.append(combined)
        bpe_flag = " [BPE-SHIFT]" if score["bpe_boundary_shift"] else ""
        print(
            f"  - {vspec['label']:32s} | {mut_info['ref_codon']}->{mut_info['mut_codon']} "
            f"({mut_info['ref_aa3']}->{mut_info['mut_aa3']}) | "
            f"ΔPLL={score['delta_pll']:+7.3f} | L2={score['local_l2_shift']:.4f}{bpe_flag}"
        )
    if not clinical_results:
        print("  - Seçili gen panelinde tanımlı klinik varyant bulunamadı (özel gen modu).")

    print("[5/6] In-Silico Doygunluk Mutagenezi (ISM) ve çiftli hizalamalar hesaplanıyor...")
    ism_result: Optional[Dict[str, Any]] = None
    ism_cfg = cfg.get("ism_locus")
    if ism_cfg and ism_cfg["gene"] in gene_map and len(gene_map[ism_cfg["gene"]]["cds_sequence"]) >= 15:
        ism_result = engine.run_in_silico_mutagenesis(
            gene_map[ism_cfg["gene"]],
            ism_cfg,
            pll_core_radius=pll_core_radius,
        )
    else:
        # Automatic N-terminal ISM fallback when custom --genes omits configured ISM gene (e.g., HBB)
        fallback_gene = next((g for g in genes if len(g["cds_sequence"]) >= 45), None)
        if fallback_gene is None:
            fallback_gene = max(genes, key=lambda g: len(g["cds_sequence"]), default=None)
        if fallback_gene is not None and len(fallback_gene["cds_sequence"]) >= 15:
            cds_len = len(fallback_gene["cds_sequence"])
            end_bp = min(45, cds_len)
            core_s = min(10, end_bp)
            core_e = min(30, end_bp)
            auto_ism_cfg = {
                "gene": fallback_gene["symbol"],
                "name": f"{fallback_gene['symbol']} N-Terminal (Kodon 1-{end_bp // 3}, Otomatik ISM Lokusu)",
                "cds_start_1based": 1,
                "cds_end_1based": end_bp,
                "mlm_core_start_1based": core_s,
                "mlm_core_end_1based": core_e,
                "context_radius": ctx_radius,
                "auto_fallback": True,
            }
            ism_result = engine.run_in_silico_mutagenesis(
                fallback_gene,
                auto_ism_cfg,
                pll_core_radius=pll_core_radius,
            )

    if ism_result is not None:
        st = ism_result["stats"]
        print(
            f"  - ISM ({ism_result['name']}): {st['n_variants']} tek-baz mutasyonu | "
            f"NonSyn L2={st['nonsynonymous_mean_l2']:.4f} vs Syn L2={st['synonymous_mean_l2']:.4f} "
            f"(Mann-Whitney p={st['mann_whitney_p']:.4f}, pll_core_radius={ism_result['pll_core_radius']})"
        )

    # Which score actually separates pathogenic variants from silent ones?
    variant_discrimination = build_variant_discrimination(
        ism_result["records"] if ism_result else [],
        clinical_results,
    )
    if variant_discrimination["status"] == "ok":
        best = variant_discrimination["metrics_ranked"][0]
        bm = variant_discrimination["metrics"][best]
        print(
            f"  - Varyant ayrimi (n={variant_discrimination['n_records']}): en iyi metrik "
            f"{best} ROC-AUC={bm['roc_auc']:.4f} (Mann-Whitney p={bm['mann_whitney_p']:.4g})"
        )
    else:
        print(f"  - Varyant ayrimi: {variant_discrimination['status']}")

    # Built-in evolutionary & clinical pairwise alignments + custom-panel fallback + two-person FASTA
    alignments: Dict[str, Any] = {}
    if "HBB" in gene_map and "HBD" in gene_map:
        aln_paralog = compare_two_sequences(
            "HBB_CDS", gene_map["HBB"]["cds_sequence"],
            "HBD_CDS", gene_map["HBD"]["cds_sequence"],
            mode="global", coding_frame=True,
        )
        aln_paralog["dnabert2_semantics"] = engine.score_sequence_pair_semantics(
            gene_map["HBB"]["cds_sequence"], gene_map["HBD"]["cds_sequence"]
        )
        aln_paralog["dnabert2_snp_mlm"] = engine.score_alignment_snps_mlm(
            gene_map["HBB"]["cds_sequence"],
            aln_paralog,
            max_snps=snp_mlm_limit,
            context_radius=ctx_radius,
            pll_core_radius=pll_core_radius,
        )
        alignments["paralog_HBB_vs_HBD"] = aln_paralog

    if "HBB" in gene_map and "HBA1" in gene_map:
        aln_distant = compare_two_sequences(
            "HBB_CDS", gene_map["HBB"]["cds_sequence"],
            "HBA1_CDS", gene_map["HBA1"]["cds_sequence"],
            mode="global", coding_frame=True,
        )
        aln_distant["dnabert2_semantics"] = engine.score_sequence_pair_semantics(
            gene_map["HBB"]["cds_sequence"], gene_map["HBA1"]["cds_sequence"]
        )
        alignments["superfamily_HBB_vs_HBA1"] = aln_distant

    if "HBB" in gene_map:
        try:
            hbs_mut = apply_cds_point_mutation(gene_map["HBB"], 20, "A", "T")
            cds_s = gene_map["HBB"]["regions"]["cds"]["start"]
            cds_e = gene_map["HBB"]["regions"]["cds"]["end"]
            hbs_cds = hbs_mut["mut_full_sequence"][cds_s:cds_e]
            wt_slice = gene_map["HBB"]["cds_sequence"][:90]
            mut_slice = hbs_cds[:90]
            aln_hbs = compare_two_sequences(
                "HBB_Saglikli_WT", wt_slice,
                "HBB_OrakHucre_HbS", mut_slice,
                mode="global", coding_frame=True,
            )
            aln_hbs["dnabert2_semantics"] = engine.score_sequence_pair_semantics(wt_slice, mut_slice)
            aln_hbs["dnabert2_snp_mlm"] = engine.score_alignment_snps_mlm(
                wt_slice,
                aln_hbs,
                max_snps=snp_mlm_limit,
                context_radius=ctx_radius,
                pll_core_radius=pll_core_radius,
            )
            alignments["clinical_HBB_WT_vs_HbS"] = aln_hbs
        except ValueError as exc:
            print(f"  [UYARI] HBB WT vs HbS hizalaması atlandı: {exc}")

    # Fallback pairwise alignment for custom --genes panels that lack HBB/HBD/HBA1
    if not alignments and len(genes) >= 2:
        sim_cds = manifold["cosine_similarity_cds"]
        best_pair = (0, 1)
        best_sim = -2.0
        for i in range(len(genes)):
            for j in range(i + 1, len(genes)):
                if sim_cds[i][j] > best_sim:
                    best_sim = sim_cds[i][j]
                    best_pair = (i, j)
        g1, g2 = genes[best_pair[0]], genes[best_pair[1]]
        s1_aln, s2_aln, was_capped = _cap_alignment_pair(g1["cds_sequence"], g2["cds_sequence"])
        aln_custom = compare_two_sequences(
            f"{g1['symbol']}_CDS", s1_aln,
            f"{g2['symbol']}_CDS", s2_aln,
            mode="global", coding_frame=True,
        )
        aln_custom["dnabert2_semantics"] = engine.score_sequence_pair_semantics(
            g1["cds_sequence"], g2["cds_sequence"]
        )
        aln_custom["dnabert2_snp_mlm"] = engine.score_alignment_snps_mlm(
            s1_aln,
            aln_custom,
            max_snps=snp_mlm_limit,
            context_radius=ctx_radius,
            pll_core_radius=pll_core_radius,
        )
        if was_capped:
            aln_custom["capped_for_dp_bp"] = len(s1_aln)
        pair_key = f"auto_pair_{g1['symbol']}_vs_{g2['symbol']}"
        alignments[pair_key] = aln_custom
        print(
            f"  - Özel Gen Çifti Hizalaması ({g1['symbol']} vs {g2['symbol']}): "
            f"Özdeşlik=%{aln_custom['identity_pct']:.2f} | SNP={aln_custom['snp_count']}"
        )

    # Two-person custom FASTA comparison (explicit CLI path or auto-discovered sample_two_humans.fasta)
    sample_fasta: Optional[Path] = None
    if fasta1 is not None:
        if not Path(fasta1).exists():
            raise FileNotFoundError(f"Belirtilen --fasta1 dosyası bulunamadı: {fasta1}")
        if fasta2 is not None and not Path(fasta2).exists():
            raise FileNotFoundError(f"Belirtilen --fasta2 dosyası bulunamadı: {fasta2}")
        sample_fasta = Path(fasta1)
    else:
        local_sample = DATA_DIR / "sample_two_humans.fasta"
        ext_sample = EXTERNAL_COMPARE_DIR / "sample_two_humans.fasta"
        if local_sample.exists():
            sample_fasta = local_sample
        elif ext_sample.exists():
            sample_fasta = ext_sample

    if sample_fasta is not None:
        rec1, rec2 = load_fasta_pair(sample_fasta, fasta2)
        seq1_str = str(rec1.seq)
        seq2_str = str(rec2.seq)
        aln_humans = compare_two_sequences(
            rec1.id, seq1_str, rec2.id, seq2_str, mode="global", coding_frame=True
        )
        aln_humans["dnabert2_semantics"] = engine.score_sequence_pair_semantics(seq1_str, seq2_str)
        aln_humans["dnabert2_snp_mlm"] = engine.score_alignment_snps_mlm(
            seq1_str,
            aln_humans,
            max_snps=snp_mlm_limit,
            context_radius=ctx_radius,
            pll_core_radius=pll_core_radius,
        )
        aln_humans["source_file"] = repo_relative(sample_fasta)
        alignments["two_humans_comparison"] = aln_humans
        snp_mlm = aln_humans["dnabert2_snp_mlm"]
        mlm_note = (
            f" | SNP MLM ({snp_mlm['scored_count']} SNP) Ort ΔPLL={snp_mlm['mean_delta_pll']:+.3f}"
            if snp_mlm["scored_count"] > 0
            else ""
        )
        print(
            f"  - İki Birey Karşılaştırması ({rec1.id} vs {rec2.id}): "
            f"Özdeşlik=%{aln_humans['identity_pct']:.2f} | SNP={aln_humans['snp_count']} | "
            f"DNABERT-2 Cos={aln_humans['dnabert2_semantics']['cosine_similarity']:.6f}{mlm_note}"
        )

    # Free MLM model VRAM before LoRA fine-tuning
    del engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lora_result: Dict[str, Any] = {"status": "skipped_by_flag"}
    if not skip_lora and cfg.get("lora", {}).get("enabled", True):
        print("[6/6] PEFT LoRA ile DNABERT-2 İnce Ayar (CDS vs UTR + DNABERT_2 sample_data, CUDA) çalıştırılıyor...")
        lora_result = run_lora_cds_vs_utr_benchmark(
            genes, model_name=db_cfg["model_name"], lora_cfg=cfg["lora"]
        )
        if lora_result.get("status") == "ok":
            tm = lora_result["test_metrics"]
            print(
                f"  - LoRA CDS/UTR Tamamlandı ({lora_result['elapsed_sec']}s, eğitilebilir=%{lora_result['trainable_pct']}, "
                f"Peak VRAM={lora_result['peak_vram_mb']} MB): "
                f"Test Acc={tm['accuracy']:.3f} | F1={tm['macro_f1']:.3f} | MCC={tm['mcc']:.3f} | AUC={tm['roc_auc']:.3f}"
            )
            if lora_result.get("adapter_dir"):
                print(
                    f"  - Kaydedilen LoRA Adaptörü: {lora_result['adapter_dir']} "
                    f"({lora_result['adapter_size_kb']} KB)"
                )
        ext_bm = lora_result.get("external_repo", {}).get("benchmark", {})
        if ext_bm.get("status") == "ok":
            etm = ext_bm["test_metrics"]
            utm = ext_bm.get("unseen_test_metrics") or {}
            unseen_txt = (
                f" | Görülmemiş Test (n={utm.get('n_samples', 0)}): Acc={utm['accuracy']:.3f} F1={utm['macro_f1']:.3f}"
                if utm
                else ""
            )
            print(
                f"  - Harici DNABERT_2/sample_data LoRA ({ext_bm['elapsed_sec']}s, Peak VRAM={ext_bm['peak_vram_mb']} MB): "
                f"Test Acc={etm['accuracy']:.3f} | F1={etm['macro_f1']:.3f} | AUC={etm['roc_auc']:.3f}{unseen_txt}"
            )
    else:
        print("[6/6] PEFT LoRA adımı atlandı.")

    bundle: Dict[str, Any] = {
        "metadata": {
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "study_title": cfg["study_title"],
            "study_subtitle": cfg["study_subtitle"],
            "config_path": repo_relative(resolved_cfg_path),
            "custom_genes_mode": bool(custom_genes),
            "python_compute": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "model_name": db_cfg["model_name"],
        },
        "genes": genes,
        "manifold": manifold,
        "clinical_variants": clinical_results,
        "ism": ism_result,
        "variant_discrimination": variant_discrimination,
        "alignments": alignments,
        "lora_benchmark": lora_result,
    }

    with open(BUNDLE_PATH, "w", encoding="utf-8") as fh:
        json.dump(bundle, fh, ensure_ascii=False, indent=2, allow_nan=False)

    # Export clean CSV tables (always overwriting stale outputs)
    gene_rows = []
    tok_stats = manifold.get("token_stats", {})
    for g in genes:
        b = g["biophysics"]
        cb = g["cds_biophysics"]
        cu = g["codon_usage"]
        ts = tok_stats.get(g["symbol"], {})
        gene_rows.append({
            "Gen": g["symbol"],
            "Erisim_Kodu": g["accession"],
            "Aile": g["family"],
            "Kromozom": g["chromosome"],
            "Kaynak": g.get("annotation_source", "genbank"),
            "Transkript_bp": b["length"],
            "UTR5_bp": g["regions"]["utr5"]["length"],
            "CDS_bp": g["regions"]["cds"]["length"],
            "UTR3_bp": g["regions"]["utr3"]["length"],
            "Protein_aa": g["protein_length"],
            "Ekzon_Sayisi": g["exon_count"],
            "BPE_Token_Full": ts.get("full_tokens", 0),
            "BPE_Token_CDS": ts.get("cds_tokens", 0),
            "Bp_Per_Token_Full": ts.get("full_bp_per_token", 0.0),
            "GC_Yuzde": b["gc_pct"],
            "CDS_GC_Yuzde": cb["gc_pct"],
            "GC3_Yuzde": cu["gc3_pct"],
            "Tm_NN_Indeks_C": b["tm_c"],
            "Tm_Metot": b["tm_method"],
            "Tm_NN_40bp_C": b["tm_nn_40bp"],
            "MW_kDa": b["mw_kda"],
            "CpG_OE": b["cpg_oe"],
            "GC_Skew": b["gc_skew"],
            "Entropi_3mer": b["entropy_3mer"],
            "H_Bagi_Toplam": b["h_bonds"],
        })
    _write_csv(TABLES_DIR / "gen_ozet_tablosu.csv", gene_rows)

    var_cols = [
        "ID", "Gen", "Varyant", "HGVS", "Kategori", "Kodon_Degisimi", "AA_Degisimi",
        "Etki", "Alt_Sinif", "DNABERT2_Delta_PLL", "DNABERT2_Delta_PLL_per_bp",
        "DNABERT2_Delta_Center_LL", "DNABERT2_Local_L2", "DNABERT2_Local_Max_L2",
        "DNABERT2_Local_CosDist", "DNABERT2_Local_Max_CosDist",
        "BPE_Ref_Tokens", "BPE_Mut_Tokens", "BPE_Ref", "BPE_Mut", "BPE_Sinir_Kaymasi",
    ]
    var_rows = []
    for v in clinical_results:
        sc = v["scores"]
        var_rows.append({
            "ID": v["id"],
            "Gen": v["gene"],
            "Varyant": v["label"],
            "HGVS": v["hgvs_c"],
            "Kategori": v["category"],
            "Kodon_Degisimi": f"{v['ref_codon']}->{v['mut_codon']}",
            "AA_Degisimi": f"{v['ref_aa']}->{v['mut_aa']}",
            "Etki": v["consequence"],
            "Alt_Sinif": v["sub_class"],
            "DNABERT2_Delta_PLL": sc["delta_pll"],
            "DNABERT2_Delta_PLL_per_bp": sc["delta_pll_per_bp"],
            "DNABERT2_Delta_Center_LL": sc["delta_center_ll"],
            "DNABERT2_Local_L2": sc["local_l2_shift"],
            "DNABERT2_Local_Max_L2": sc["local_max_l2_shift"],
            "DNABERT2_Local_CosDist": sc["local_cosine_dist"],
            "DNABERT2_Local_Max_CosDist": sc["local_max_cosine_dist"],
            "BPE_Ref_Tokens": sc["ref_tokens"],
            "BPE_Mut_Tokens": sc["mut_tokens"],
            "BPE_Ref": sc["ref_center_bpe"],
            "BPE_Mut": sc["mut_center_bpe"],
            "BPE_Sinir_Kaymasi": sc["bpe_boundary_shift"],
        })
    _write_csv(TABLES_DIR / "klinik_varyant_skorlari.csv", var_rows, fieldnames=var_cols)

    ism_cols = [
        "cds_pos", "codon_num", "ref", "alt", "ref_aa", "mut_aa", "consequence",
        "l2_shift", "max_l2_shift", "cos_dist",
        "delta_pll_per_bp_window", "delta_pll_core_raw",
        "delta_pll", "delta_pll_per_bp",
        "delta_center_ll", "bpe_boundary_shift",
    ]
    _write_csv(
        TABLES_DIR / "ism_mutagenez_tablosu.csv",
        ism_result["records"] if ism_result else [],
        fieldnames=ism_cols,
    )

    disc_cols = [
        "Kaynak", "Metrik", "Yon", "ROC_AUC", "Mann_Whitney_U", "Mann_Whitney_p",
        "n_Patojenik", "n_Sessiz", "Ortalama_Patojenik", "Ortalama_Sessiz",
    ]
    disc_rows = []
    for source_key, source_label in (("", "ISM"), ("clinical", "Klinik panel")):
        block = variant_discrimination[source_key] if source_key else variant_discrimination
        for name in block.get("metrics_ranked", []):
            m = block["metrics"][name]
            disc_rows.append({
                "Kaynak": source_label,
                "Metrik": name,
                "Yon": m["direction"],
                "ROC_AUC": m["roc_auc"],
                "Mann_Whitney_U": m["mann_whitney_u"],
                "Mann_Whitney_p": m["mann_whitney_p"],
                "n_Patojenik": m["n_positive"],
                "n_Sessiz": m["n_negative"],
                "Ortalama_Patojenik": m["mean_positive"],
                "Ortalama_Sessiz": m["mean_negative"],
            })
    _write_csv(TABLES_DIR / "varyant_ayrim_metrikleri.csv", disc_rows, fieldnames=disc_cols)

    sim_rows = []
    syms = manifold["symbols"]
    for i, s1 in enumerate(syms):
        row: Dict[str, Any] = {"Gen": s1}
        for j, s2 in enumerate(syms):
            row[s2] = manifold["cosine_similarity_cds"][i][j]
        sim_rows.append(row)
    _write_csv(TABLES_DIR / "dnabert2_benzerlik_matrisi.csv", sim_rows, fieldnames=["Gen"] + syms)

    aln_cols = [
        "Karsilastirma", "Dizi_1", "Dizi_2", "Hizalama_Uzunlugu", "Ozdeslik_Yuzde",
        "SNP", "InDel", "Ti_Tv_Orani", "Jukes_Cantor", "Missense", "Synonymous",
        "Nonsense", "Frameshift", "DNABERT2_CosSim", "DNABERT2_MaxPool_CosSim",
        "SNP_MLM_Skorlanan", "SNP_MLM_Ort_Delta_PLL",
    ]
    aln_rows = []
    for key, aln in alignments.items():
        snp_mlm = aln.get("dnabert2_snp_mlm") or {}
        aln_rows.append({
            "Karsilastirma": key,
            "Dizi_1": aln["id1"],
            "Dizi_2": aln["id2"],
            "Hizalama_Uzunlugu": aln["alignment_length"],
            "Ozdeslik_Yuzde": aln["identity_pct"],
            "SNP": aln["snp_count"],
            "InDel": aln["indel_count"],
            "Ti_Tv_Orani": aln["ti_tv_ratio"] if aln["ti_tv_ratio"] is not None else "",
            "Jukes_Cantor": aln["jukes_cantor_distance"] if aln["jukes_cantor_distance"] is not None else "",
            "Missense": aln["missense"],
            "Synonymous": aln["synonymous"],
            "Nonsense": aln["nonsense"],
            "Frameshift": aln["frameshift"],
            "DNABERT2_CosSim": aln["dnabert2_semantics"]["cosine_similarity"],
            "DNABERT2_MaxPool_CosSim": aln["dnabert2_semantics"].get("max_pool_cosine_similarity", ""),
            "SNP_MLM_Skorlanan": snp_mlm.get("scored_count", 0),
            "SNP_MLM_Ort_Delta_PLL": snp_mlm.get("mean_delta_pll") if snp_mlm.get("mean_delta_pll") is not None else "",
        })
    _write_csv(TABLES_DIR / "ikili_hizalama_ozeti.csv", aln_rows, fieldnames=aln_cols)

    two_humans_snps = (
        alignments.get("two_humans_comparison", {}).get("dnabert2_snp_mlm", {}).get("snps", [])
    )
    two_humans_cols = [
        "pos", "pos_seq1_1based", "b1", "b2", "sub_type", "effect",
        "delta_pll", "delta_pll_per_bp", "delta_center_ll",
        "local_l2_shift", "local_max_l2_shift", "local_cosine_dist",
        "ref_center_bpe", "mut_center_bpe", "bpe_boundary_shift",
    ]
    _write_csv(
        TABLES_DIR / "iki_birey_snp_mlm_skorlari.csv",
        two_humans_snps,
        fieldnames=two_humans_cols,
    )

    lora_cols = ["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "val_mcc", "val_roc_auc"]
    _write_csv(
        TABLES_DIR / "lora_egitim_gecmisi.csv",
        lora_result.get("history", []) if lora_result.get("status") == "ok" else [],
        fieldnames=lora_cols,
    )

    print(f"\n[OK] Hesaplama aşaması tamamlandı -> {BUNDLE_PATH}")
    return BUNDLE_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Bioinformatics Compute Stage (BioPython + DNABERT-2 CUDA)")
    parser.add_argument("--config", type=Path, default=None, help="JSON konfigürasyon dosyası")
    parser.add_argument("--refresh-cache", action="store_true", help="NCBI önbelleğini yenile")
    parser.add_argument("--no-lora", action="store_true", help="PEFT LoRA ince ayarını atla")
    parser.add_argument("--fasta1", type=Path, default=None, help="Özel 1. FASTA (veya 2 dizili multi-FASTA)")
    parser.add_argument("--fasta2", type=Path, default=None, help="Özel 2. FASTA (opsiyonel)")
    parser.add_argument("--genes", nargs="+", default=None, help="Özel gen listesi: TP53=NM_000546.6 ...")
    args = parser.parse_args()

    run_compute_stage(
        config_path=args.config,
        force_refresh=args.refresh_cache,
        skip_lora=args.no_lora,
        fasta1=args.fasta1,
        fasta2=args.fasta2,
        custom_genes=args.genes,
    )


if __name__ == "__main__":
    main()
