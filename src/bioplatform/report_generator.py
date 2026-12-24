"""Scientific Markdown (yorum.md) and LaTeX/PDF (MiKTeX) report generator."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from bioplatform.config import find_pdflatex


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _fmt_num(val: Any, fmt_spec: str = ".3f", default: str = "N/A") -> str:
    if _is_finite_num(val):
        return format(float(val), fmt_spec)
    return default


def _fmt_ti_tv(aln: Dict[str, Any], latex: bool = False) -> str:
    ratio = aln.get("ti_tv_ratio")
    if _is_finite_num(ratio):
        return f"{float(ratio):.2f}"
    ti = aln.get("ti_count", 0)
    tv = aln.get("tv_count", 0)
    if ti > 0 and tv == 0:
        return r"$\infty$ (Tv=0)" if latex else "∞ (Tv=0)"
    return "N/A"


def _is_bpe_shift(sc: Dict[str, Any]) -> bool:
    if isinstance(sc.get("bpe_boundary_shift"), bool):
        return bool(sc["bpe_boundary_shift"])
    ref_bpe = sc.get("ref_center_bpe", "")
    mut_bpe = sc.get("mut_center_bpe", "")
    ref_tok = sc.get("ref_tokens")
    mut_tok = sc.get("mut_tokens")
    return (bool(ref_bpe and mut_bpe) and len(ref_bpe) != len(mut_bpe)) or (
        ref_tok is not None and mut_tok is not None and ref_tok != mut_tok
    )


def _tex_escape(text: Any) -> str:
    """Escape LaTeX special characters AND non-ASCII symbols for strict pdflatex [utf8]{inputenc} safety."""
    out = str(text)
    # 1. Standard LaTeX special chars first (backslash first!)
    specials = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for k, v in specials:
        out = out.replace(k, v)

    # 2. Unicode symbols that break MiKTeX pdflatex [utf8]{inputenc}
    unicode_map = [
        ("–", "--"),
        ("—", "---"),
        ("→", r"$\rightarrow$"),
        ("←", r"$\leftarrow$"),
        ("•", r"$\cdot$"),
        ("±", r"$\pm$"),
        ("°", r"$^\circ$"),
        ("Δ", r"$\Delta$"),
        ("ρ", r"$\rho$"),
        ("≥", r"$\ge$"),
        ("≤", r"$\le$"),
        ("≠", r"$\ne$"),
        ("×", r"$\times$"),
        ("∞", r"$\infty$"),
        ("≡", r"$\equiv$"),
        ("’", "'"),
        ("‘", "'"),
        ("“", "``"),
        ("”", "''"),
    ]
    for k, v in unicode_map:
        out = out.replace(k, v)
    return out


def _pair_similarities(manifold: Dict[str, Any]) -> Tuple[Tuple[float, str, str], Tuple[float, str, str]]:
    syms = manifold.get("symbols", [])
    sim_cds = manifold.get("cosine_similarity_cds", [])
    pair_sims: List[Tuple[float, str, str]] = []
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            pair_sims.append((float(sim_cds[i][j]), syms[i], syms[j]))
    pair_sims.sort(reverse=True)
    most_sim = pair_sims[0] if pair_sims else (0.0, "-", "-")
    least_sim = pair_sims[-1] if pair_sims else (0.0, "-", "-")
    return most_sim, least_sim


def _build_bpe_finding_stats(variants: List[Dict[str, Any]]) -> Dict[str, Any]:
    shifted = [v for v in variants if _is_bpe_shift(v.get("scores", {}))]
    preserved = [v for v in variants if not _is_bpe_shift(v.get("scores", {}))]
    strongest_preserved = (
        min(preserved, key=lambda v: v["scores"]["delta_pll"]) if preserved else None
    )
    return {
        "n_total": len(variants),
        "n_shifted": len(shifted),
        "n_preserved": len(preserved),
        "shifted_examples": shifted[:2],
        "strongest_preserved": strongest_preserved,
    }


PDF_FIGURE_MAX_WIDTH_PX = 2000


def prepare_pdf_figure(
    src: Path, dst: Path, max_width_px: int = PDF_FIGURE_MAX_WIDTH_PX
) -> Path:
    """Return a copy of ``src`` narrow enough to embed in the PDF, else ``src``.

    Figures are rendered at 300 DPI for print, which is roughly 780 DPI once a
    5400 px image is placed across a 17.5 cm text block: the PDF would carry
    several times the pixels it can ever show, and the report grew past the
    size PDF viewers open inline. Downsampling to ``max_width_px`` still leaves
    about 290 DPI at that width. The copy is also quantised to a 256-colour
    palette: resampling invents intermediate colours that PNG cannot pack, and
    these are flat-coloured plots, so the palette costs nothing visible while
    compressing roughly four times better than RGB. A JPEG would be smaller
    still, but would ring around the axis labels. The 300-DPI originals under
    ``results/figures/`` are never modified.

    Falls back to ``src`` whenever the copy cannot be made — Pillow is absent
    in the compute environment, the source is missing, or it is already narrow
    enough — so the report always builds.
    """
    if not src.exists():
        return src
    try:
        from PIL import Image
    except Exception:
        return src
    if Image is None:
        return src
    try:
        with Image.open(src) as img:
            if img.width <= max_width_px:
                return src
            height = max(1, round(img.height * max_width_px / img.width))
            # The figures are saved opaque (savefig facecolor), so flattening
            # RGBA onto the default background changes nothing visible.
            resized = img.convert("RGB").resize((max_width_px, height), Image.LANCZOS)
        palette = resized.quantize(colors=256, method=Image.MEDIANCUT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        palette.save(dst, format="PNG", optimize=True)
    except Exception:
        return src
    return dst


def generate_markdown_report(bundle: Dict[str, Any], out_path: Path) -> Path:
    """Write a rigorous, data-grounded scientific interpretation report to yorum.md."""
    meta = bundle.get("metadata", {})
    genes = bundle.get("genes", [])
    manifold = bundle.get("manifold", {})
    variants = bundle.get("clinical_variants", [])
    ism = bundle.get("ism")
    alns = bundle.get("alignments", {})
    lora = bundle.get("lora_benchmark", {})

    gene_by_sym = {g["symbol"]: g for g in genes}
    most_similar_pair, least_similar_pair = _pair_similarities(manifold)

    lines: List[str] = [
        f"# {meta.get('study_title', 'Birleşik Bioinformatik ve Derin Genomik Çalışması')}",
        "",
        f"> **Otomatik Bilimsel Rapor** • Oluşturulma: `{meta.get('generated_at', '-')}` • "
        f"Donanım: `{meta.get('gpu_name', 'CPU')}` (PyTorch `{meta.get('torch_version', '-')}`) • "
        f"Model: `{meta.get('model_name', 'DNABERT-2')}`",
        "",
        "## 1. Çalışmanın Amacı ve Yeniden Tasarım Mimarisi",
        "",
        "Bu çalışma, bilgisayarda kurulu tüm bioinformatik ve derin öğrenme bileşenlerini (NCBI RefSeq GenBank + BioPython biyofizik/hizalama motoru, yerel `DNABERT_2` reposu ve `DNABERT-2-117M` CUDA ağırlıkları, `peft` LoRA adaptasyonu, `scikit-learn`/`scipy` istatistiksel analizi ve 3B interaktif görselleştirme) tek bir tekrarlanabilir boru hattında birleştirir.",
        "",
        "Önceki prototip betiklerdeki üç kritik bilimsel sınır bu yeniden tasarımda giderilmiştir:",
        "1. **GenBank CDS/UTR Farkındalığı:** Ham FASTA yerine NCBI GenBank kayıtları indirilerek `5' UTR`, `CDS`, `3' UTR` ve ekzon sınırları tam koordinatlarıyla ayrıştırılmış; kodon ve amino asit çevirileri gerçek okuma çerçevesinde yapılmıştır.",
        "2. **DNABERT-2 Sıfır-Atış MLM & BPE Koordinat Hizalaması:** Tüm dizinin ortalamasını alıp tek nokta mutasyon sinyalini bastırmak yerine, özel tokenlar (`[CLS]`/`[SEP]`/`[PAD]`) maskelenmiş, BPE `offset_mapping` ile mutasyon odaklı **Pencereli Maskeli Sözde Log-Olasılık Farkı ($\\Delta\\text{PLL}$)** ve **±48 bp uzamsal temsil sapması** hesaplanmıştır.",
        "3. **İki Birey / Paralog Hizalaması + PEFT LoRA:** Kardeş projedeki BioPython `PairwiseAligner` varyant/kodon motoru derin öğrenme semantik skorlamasıyla birleştirilmiş; GTX 1650 (4 GB VRAM) üzerinde DNABERT-2'nin gerçek MosaicBERT katmanlarına (`Wqkv`, `dense`) PEFT LoRA ince ayarı uygulanmıştır.",
        "",
        "---",
        "",
        "## 2. Çoklu Gen Biyofizik ve Transkript Mimarisi Bulguları",
        "",
    ]

    if genes:
        highest_gc = max(genes, key=lambda g: g["biophysics"]["gc_pct"])
        lowest_gc = min(genes, key=lambda g: g["biophysics"]["gc_pct"])
        highest_cpg = max(genes, key=lambda g: g["biophysics"]["cpg_oe"])
        longest_gene = max(genes, key=lambda g: g["biophysics"]["length"])
        longest_utr3 = max(genes, key=lambda g: g["regions"]["utr3"]["length"])

        lines.extend([
            "| Gen | Erişim Kodu | Kromozom | Uzunluk (bp) | CDS (bp / aa) | Ekzon | GC% | CDS GC% | GC3% | Tm-NN indeksi (°C)[^tm] | CpG O/E | 3-mer Entropi |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for g in genes:
            b = g["biophysics"]
            cb = g["cds_biophysics"]
            cu = g["codon_usage"]
            lines.append(
                f"| **{g['symbol']}** | `{g['accession']}` | {g['chromosome']} | {b['length']:,} | "
                f"{g['regions']['cds']['length']:,} / {g['protein_length']} | {g['exon_count']} | "
                f"%{b['gc_pct']:.2f} | %{cb['gc_pct']:.2f} | %{cu['gc3_pct']:.2f} | "
                f"{b['tm_c']:.2f} | {b['cpg_oe']:.3f} | {b['entropy_3mer']:.3f} |"
            )

        lines.extend([
            "",
            "[^tm]: Nearest-neighbor (NN) modeli kısa oligonükleotidler için parametrelendirilmiştir. "
            "Çok-kilobaz bir transkripte uygulandığında elde edilen değer fiziksel bir erime sıcaklığı "
            "değil, bir dizi-bileşim indeksidir; bu nedenle burada **Tm-NN indeksi** olarak adlandırılır. "
            "Fiziksel olarak yorumlanabilir büyüklük, çakışmayan 40 bp pencereler üzerinden hesaplanan "
            "NN Tm medyanıdır (`tm_nn_40bp`) ve `gen_ozet_tablosu.csv` dosyasında raporlanır.",
        ])

        # Dynamic biological insights (no hardcoded gene assumptions if custom panel is used)
        if "INS" in gene_by_sym and ("HBB" in gene_by_sym or "HBD" in gene_by_sym):
            ins_g = gene_by_sym["INS"]
            gc_extra = (
                f" Özellikle `INS` geni `HBB`/`HBD` ile aynı kromozom kolunda (`11p15`) bulunmasına rağmen "
                f"yüksek GC3 kodon tercihine (**%{ins_g['codon_usage']['gc3_pct']:.2f}**) ve "
                f"`CpG O/E = {ins_g['biophysics']['cpg_oe']:.3f}` değerine sahiptir."
            )
        else:
            gc_extra = (
                f" En yüksek CpG korunumu **`{highest_cpg['symbol']}`** geninde "
                f"(`CpG O/E = {highest_cpg['biophysics']['cpg_oe']:.3f}`) ölçülmüştür."
            )

        if "TP53" in gene_by_sym and "CDKN1A" in gene_by_sym and any(s in gene_by_sym for s in ("HBB", "HBD", "HBA1")):
            utr_note = (
                f"En uzun transkript **`{longest_gene['symbol']}`** ({longest_gene['biophysics']['length']:,} bp, {longest_gene['exon_count']} ekzon) olup, "
                f"`TP53` ve hedefi `CDKN1A` (p21) uzun 3' UTR bölgeleriyle transkripsiyon sonrası (miRNA / RNA bağlayıcı protein) düzenlenmeye açıktır. "
                f"Buna karşılık globin genleri kompakt 3 ekzonlu yapı gösterir."
            )
        else:
            utr_note = (
                f"En uzun transkript **`{longest_gene['symbol']}`** ({longest_gene['biophysics']['length']:,} bp, {longest_gene['exon_count']} ekzon), "
                f"en geniş 3' UTR düzenleyici bölgesi ise **`{longest_utr3['symbol']}`** ({longest_utr3['regions']['utr3']['length']:,} bp) geninde gözlenmiştir."
            )

        lines.extend([
            "",
            "### Biyolojik Yorumlar",
            f"- **GC ve Kodon Tercihi (GC3%):** Panelde en yüksek GC içeriği **`{highest_gc['symbol']}`** geninde (**%{highest_gc['biophysics']['gc_pct']:.2f}**, CDS GC3=**%{highest_gc['codon_usage']['gc3_pct']:.2f}**, Tm-NN indeksi=**{highest_gc['biophysics']['tm_c']:.2f} °C**, 40 bp oligo Tm medyanı=**{highest_gc['biophysics']['tm_nn_40bp']} °C**), en düşük GC içeriği ise **`{lowest_gc['symbol']}`** geninde (**%{lowest_gc['biophysics']['gc_pct']:.2f}**) ölçülmüştür.{gc_extra}",
            f"- **Düzenleyici UTR Mimarisi:** {utr_note}",
        ])
    else:
        lines.append("*Bu çalıştırmada gen verisi bulunamadı.*")

    # Section 3: Manifold & Classification
    lines.extend([
        "",
        "---",
        "",
        "## 3. DNABERT-2 (117M) Derin Temsil Uzayı, Kümeleme ve Sınıflandırma",
        "",
    ])
    cluster_syms = manifold.get("cluster_symbols", [])
    if cluster_syms:
        lines.append(
            f"- **Evrimsel Homoloji Yakalama:** Hiyerarşik kümeleme sırası **`{' → '.join(cluster_syms)}`** şeklinde oluşmuştur. "
            f"CDS embedding kosinüs benzerliğinde en yakın çift **`{most_similar_pair[1]}` – `{most_similar_pair[2]}`** (`{most_similar_pair[0]:.4f}`), "
            f"en uzak çift ise **`{least_similar_pair[1]}` – `{least_similar_pair[2]}`** (`{least_similar_pair[0]:.4f}`) olarak bulunmuştur."
        )
    exp_var = manifold.get("pca_explained_variance_pct", [])
    corr = manifold.get("pca_biophysics_corr", {})
    windows = manifold.get("windows", [])
    if len(exp_var) >= 2 and windows:
        pc3_extra = f" + **%{exp_var[2]:.1f}** (PC3)" if len(exp_var) >= 3 else ""
        lines.append(
            f"- **PCA ve Biyofizik İlişkisi:** 192-bp kayan pencereler ({len(windows)} pencere) üzerinde temel bileşenler varyansın "
            f"**%{exp_var[0]:.1f}** (PC1) + **%{exp_var[1]:.1f}** (PC2){pc3_extra} kadarını açıklamaktadır. "
            f"PC1 yerel GC% ile Pearson `r = {_fmt_num(corr.get('pc1_gc_pearson_r'), '+.3f')}` (`p = {_fmt_num(corr.get('pc1_gc_p'), '.4g')}`), "
            f"PC2 yerel GC% ile Pearson `r = {_fmt_num(corr.get('pc2_gc_pearson_r'), '+.3f')}`, "
            f"CpG O/E ile Spearman `ρ = {_fmt_num(corr.get('pc1_cpg_spearman_r'), '+.3f')}` korelasyon göstermektedir."
        )

    probe = manifold.get("linear_probe_cds_vs_utr", {})
    if probe.get("status") == "ok":
        lines.append(
            f"- **Dondurulmuş DNABERT-2 Lineer Prob (CDS vs UTR, {probe.get('cv_folds', 5)}-Kat, {probe.get('split_strategy', 'bilinmiyor')}):** "
            f"Hiçbir ağırlık güncellenmeden yalnızca 768-boyutlu embedding'ler üzerinde "
            f"**Accuracy = {probe['accuracy']:.3f}**, **Macro-F1 = {probe['macro_f1']:.3f}**, "
            f"**MCC = {probe['mcc']:.3f}**, **ROC-AUC = {probe['roc_auc']:.3f}** elde edilmiştir "
            f"(`n = {probe['n_samples']}`, CDS={probe['n_cds']}, UTR={probe['n_utr']})."
        )

    fam_probe = manifold.get("linear_probe_gene_family", {})
    if fam_probe.get("status") == "ok":
        fam_auc_txt = (
            f", **ROC-AUC (OvR) = {fam_probe['roc_auc']:.3f}**"
            if _is_finite_num(fam_probe.get("roc_auc")) else ""
        )
        cls_txt = " / ".join(fam_probe.get("classes", [])) or "Gen Aileleri"
        lines.append(
            f"- **Gen Ailesi Ayrımı Probu ({fam_probe.get('cv_folds', 4)}-Kat, {fam_probe.get('split_strategy', 'bilinmiyor')}):** {cls_txt} ayrımında "
            f"**Accuracy = {fam_probe['accuracy']:.3f}**, **Macro-F1 = {fam_probe['macro_f1']:.3f}**, "
            f"**MCC = {fam_probe['mcc']:.3f}**{fam_auc_txt} ölçülmüştür."
        )

    pool_cmp = manifold.get("pooling_comparison")
    if isinstance(pool_cmp, dict) and pool_cmp.get("mean") and pool_cmp.get("max"):
        mc = pool_cmp.get("mean_max_concat") or {}
        lines.append(
            f"- **Temsil Havuzlama Karşılaştırması (CDS vs UTR):** "
            f"Mean-Pool AUC=`{_fmt_num(pool_cmp['mean'].get('roc_auc'))}`, "
            f"Max-Pool AUC=`{_fmt_num(pool_cmp['max'].get('roc_auc'))}`, "
            f"Mean+Max Birleşimi AUC=`{_fmt_num(mc.get('roc_auc'))}`."
        )

    if lora.get("status") == "ok" and lora.get("test_metrics"):
        tm = lora["test_metrics"]
        vram_txt = f", tepe VRAM: `{lora['peak_vram_mb']:.0f} MB`" if _is_finite_num(lora.get("peak_vram_mb")) else ""
        lines.extend([
            "",
            f"### PEFT LoRA İnce Ayar Sonucu ({meta.get('gpu_name', 'GPU')})",
            f"- **Parametre Verimliliği:** DNABERT-2'nin `{', '.join(lora.get('target_modules', []))}` doğrusal projeksiyon katmanlarına `r={lora['lora_r']}, alpha={lora['lora_alpha']}` LoRA adaptörü eklenerek toplam `{lora['total_params']:,}` parametrenin yalnızca **`{lora['trainable_params']:,}` (%{lora['trainable_pct']})** kadarı eğitilmiştir (`{lora['elapsed_sec']} sn`{vram_txt}).",
            f"- **Test Performansı (CDS vs UTR):** **Accuracy = {tm['accuracy']:.3f}**, **Macro-F1 = {tm['macro_f1']:.3f}**, **MCC = {tm['mcc']:.3f}**, **ROC-AUC = {tm['roc_auc']:.3f}**.",
        ])
        if lora.get("adapter_dir"):
            lines.append(
                f"- **Kaydedilen LoRA Adaptörü:** `{lora['adapter_dir']}` (`{_fmt_num(lora.get('adapter_size_kb'), '.1f')} KB`)."
            )
        ext = lora.get("external_repo", {})
        if ext:
            ext_line = f"- **Yerel `DNABERT_2` Reposu Doğrulaması:** `{ext.get('repo_path', '-')}` (`sample_data` bölünmeleri: `{ext.get('splits', {})}`)."
            ext_b = ext.get("benchmark")
            if isinstance(ext_b, dict) and ext_b.get("status") == "ok" and ext_b.get("test_metrics"):
                etm = ext_b["test_metrics"]
                ext_line += (
                    f" `sample_data` PEFT LoRA kıyaslaması: **Test Acc = {etm['accuracy']:.3f}**, "
                    f"**Macro-F1 = {etm['macro_f1']:.3f}**, **MCC = {etm['mcc']:.3f}** (`{ext_b.get('elapsed_sec', '-')} sn`)."
                )
            lines.append(ext_line)

    # Section 4: Clinical Variants & ISM
    lines.extend([
        "",
        "---",
        "",
        "## 4. Klinik Varyant Sıfır-Atış Skorlaması (MLM ΔPLL) ve In-Silico Mutagenez (ISM)",
        "",
    ])

    if variants:
        path_vars = [v for v in variants if "Patojenik" in v.get("category", "")]
        ctrl_vars = [v for v in variants if "Kontrol" in v.get("category", "")]
        most_neg_var = min(variants, key=lambda v: v["scores"]["delta_pll"])

        lines.extend([
            "| Varyant | Gen | HGVS | Kategori | Kodon / AA | MLM ΔPLL | ΔPLL / bp | Yerel L2 | BPE (Ref → Mut) |",
            "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for v in variants:
            sc = v["scores"]
            shift_mark = " ⚠" if _is_bpe_shift(sc) else ""
            lines.append(
                f"| **{v['label']}** | {v['gene']} | `{v['hgvs_c']}` | {v['category']} | "
                f"`{v['ref_codon']}→{v['mut_codon']}` ({v['ref_aa']}→{v['mut_aa']}) | "
                f"**{sc['delta_pll']:+.3f}** | {sc['delta_pll_per_bp']:+.4f} | {sc['local_l2_shift']:.4f} | "
                f"`{sc['ref_center_bpe']}→{sc['mut_center_bpe']}`{shift_mark} |"
            )

        lines.extend(["", "### Klinik Varyant ve ISM Değerlendirmesi"])
        if path_vars and ctrl_vars:
            avg_path_pll = sum(v["scores"]["delta_pll"] for v in path_vars) / len(path_vars)
            avg_ctrl_pll = sum(v["scores"]["delta_pll"] for v in ctrl_vars) / len(ctrl_vars)
            avg_path_l2 = sum(v["scores"]["local_l2_shift"] for v in path_vars) / len(path_vars)
            avg_ctrl_l2 = sum(v["scores"]["local_l2_shift"] for v in ctrl_vars) / len(ctrl_vars)
            lines.append(
                f"- **Patojenik vs Eşanlamlı Kontrol Karşılaştırması:** Patojenik varyantların ortalama MLM $\\Delta\\text{{PLL}}$ skoru **`{avg_path_pll:+.3f}`** (ortalama yerel L2: `{avg_path_l2:.4f}`), eşanlamlı negatif kontrollerin ortalama $\\Delta\\text{{PLL}}$ skoru ise **`{avg_ctrl_pll:+.3f}`** (ortalama yerel L2: `{avg_ctrl_l2:.4f}`) olarak hesaplanmıştır."
            )
        lines.append(
            f"- **En Güçlü Negatif Olasılık Cezası:** En düşük sıfır-atış $\\Delta\\text{{PLL}}$ skoru **`{most_neg_var['label']}`** (`{most_neg_var['gene']} {most_neg_var['hgvs_c']}`, $\\Delta\\text{{PLL}} = {most_neg_var['scores']['delta_pll']:+.3f}$) mutasyonunda gözlenmiştir."
        )

        # Dynamic BPE boundary shift analysis
        bpe_st = _build_bpe_finding_stats(variants)
        ex_parts = [
            f"`{v['label'].split('(')[0].strip()}` için `{v['scores']['ref_center_bpe']} → {v['scores']['mut_center_bpe']}`"
            for v in bpe_st["shifted_examples"]
        ]
        ex_clause = f" (örneğin {', '.join(ex_parts)})" if ex_parts else ""
        pres_v = bpe_st["strongest_preserved"]
        pres_clause = (
            f" Buna karşılık BPE sınırının korunduğu `{pres_v['label']}` (`{pres_v['scores']['ref_center_bpe']} → {pres_v['scores']['mut_center_bpe']}`) varyantında $\\Delta\\text{{PLL}} = {pres_v['scores']['delta_pll']:+.3f}$ elde edilmiştir."
            if pres_v else ""
        )
        lines.append(
            f"- **BPE Tokenizasyon Sınır Etkisi (Önemli Yöntemsel Bulgu):** İncelenen `{bpe_st['n_total']}` varyantın **`{bpe_st['n_shifted']}`** tanesinde tek bir baz değişimi DNABERT-2'nin Byte-Pair Encoding (BPE) token sınırlarını bölmüş veya birleştirmiştir{ex_clause}.{pres_clause} Bu durum, BPE tabanlı genomik dil modellerinde ham $\\Delta\\text{{PLL}}$ değerlerinin mutlaka $\\Delta\\text{{PLL}}/\\text{{bp}}$, uzamsal L2 temsil sapması ve kodon/protein düzeyindeki etkilerle birlikte yorumlanması gerektiğini nicel olarak ortaya koymaktadır."
        )
    else:
        lines.append("*Mevcut gen panelinde tanımlı klinik sıcak nokta varyantı eşleşmedi.*")

    if ism:
        st = ism["stats"]
        max_l2_clause = ""
        if _is_finite_num(st.get("max_l2_mann_whitney_p")):
            max_l2_clause = (
                f" Max-Pool L2 metriklerinde NonSyn=`{st['nonsynonymous_mean_max_l2']:.4f}` vs "
                f"Syn=`{st['synonymous_mean_max_l2']:.4f}` (`p = {st['max_l2_mann_whitney_p']:.4f}`)."
            )
        lines.append(
            f"- **In-Silico Doygunluk Mutagenezi ({ism['name']}):** `{st['n_variants']}` tek-baz mutasyonu sistematik olarak taranmıştır. "
            f"Eşanlamlı olmayan (missense/nonsense) mutasyonların ortalama L2 sapması **`{st['nonsynonymous_mean_l2']:.4f}`**, "
            f"eşanlamlı mutasyonlarınki **`{st['synonymous_mean_l2']:.4f}`** olup iki taraflı Mann-Whitney U testi "
            f"`U = {_fmt_num(st.get('mann_whitney_u'), '.1f')}, p = {_fmt_num(st.get('mann_whitney_p'), '.4f')}` vermiştir.{max_l2_clause}"
        )

    lines.append(
        "- **Metodolojik Şeffaflık Notu:** DNABERT-2, protein 3B katlanması veya klinik etiketler yerine çok-türlü ham DNA dizileri üzerinde maskeli dil modellemesiyle ön-eğitilmiştir. Dolayısıyla sıfır-atış $\\Delta\\text{PLL}$ ve L2 sapmaları evrimsel dizi olağandışılığını ve BPE bağlam hassasiyetini yansıtır; klinik tanı için protein-yapı tabanlı modeller (ör. AlphaMissense / ESM) ve fonksiyonel deneylerle birlikte değerlendirilmelidir."
    )

    # Section 5: Pairwise Alignments
    lines.extend([
        "",
        "---",
        "",
        "## 5. Çiftli Hizalama, Evrimsel Mesafe ve İki Birey Karşılaştırması",
        "",
    ])
    if alns:
        lines.extend([
            "| Karşılaştırma | Dizi 1 vs Dizi 2 | Uzunluk | Özdeşlik (%) | SNP | InDel | Ti/Tv | Jukes-Cantor | Missense / Sessiz | DNABERT-2 Cos |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for key, aln in alns.items():
            jc = _fmt_num(aln.get("jukes_cantor_distance"), ".4f")
            titv = _fmt_ti_tv(aln, latex=False)
            cos_val = _fmt_num(aln.get("dnabert2_semantics", {}).get("cosine_similarity"), ".4f")
            lines.append(
                f"| `{key}` | {aln['id1']} vs {aln['id2']} | {aln['alignment_length']} | "
                f"**%{aln['identity_pct']:.2f}** | {aln['snp_count']} | {aln['indel_count']} | "
                f"{titv} | {jc} | {aln['missense']} / {aln['synonymous']} | "
                f"**{cos_val}** |"
            )

        # Surface per-SNP MLM scores if populated (e.g., two_humans_comparison)
        snp_mlm_bullets = []
        for key, aln in alns.items():
            smlm = aln.get("dnabert2_snp_mlm")
            if isinstance(smlm, dict) and smlm.get("scored_count", 0) > 0:
                top_s = smlm.get("top_impact_snp")
                top_str = (
                    f" (en yüksek etki: `#{top_s['pos']} {top_s['b1']}→{top_s['b2']}`, "
                    f"$\\Delta\\text{{PLL}}={top_s['delta_pll']:+.3f}$)"
                    if isinstance(top_s, dict) else ""
                )
                snp_mlm_bullets.append(
                    f"- **`{key}` SNP Bazlı DNABERT-2 MLM:** `{smlm['scored_count']}/{smlm['total_snps']}` SNP skorlandı; "
                    f"ortalama $\\Delta\\text{{PLL}} = {_fmt_num(smlm.get('mean_delta_pll'), '+.3f')}$, "
                    f"ortalama yerel L2 = `{_fmt_num(smlm.get('mean_local_l2'), '.4f')}`{top_str}."
                )
        if snp_mlm_bullets:
            lines.extend(["", "### Hizalama SNP Bazlı DNABERT-2 MLM Skorlaması"] + snp_mlm_bullets)
    else:
        lines.append("*Bu çalıştırmada çiftli hizalama verisi üretilmedi.*")

    # Section 6 — the methodology audit: what the fix cost and what the scores are worth
    disc = bundle.get("variant_discrimination") or {}
    leaky = (probe or {}).get("leaky_random_cv") or {}
    lines.extend(["", "---", "", "## 6. Metot Doğrulama ve Bilinen Sınırlar", ""])

    if probe.get("status") == "ok" and leaky.get("status") == "ok":
        lines.extend([
            "### 6.1 Sızıntı Düzeltmesi: Rastgele Kat vs Gen Dışarıda-Bırakmalı CV",
            "",
            "Kayan pencereler `128 bp` genişlik / `40 bp` adımla üretilir, yani komşu pencereler "
            "`88 bp` örtüşür. Rastgele bölündüklerinde aynı transkriptin neredeyse aynı parçaları "
            "hem eğitimde hem testte yer alır ve metrikler şişer. Aşağıdaki tablo bu farkı gösterir.",
            "",
            "| Metrik | Rastgele kat (sızıntılı) | Gen dışarıda-bırakmalı | Fark |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for key, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"),
                           ("mcc", "MCC"), ("roc_auc", "ROC-AUC")):
            lv, hv = float(leaky[key]), float(probe[key])
            lines.append(f"| **{label}** | {lv:.3f} | {hv:.3f} | {hv - lv:+.3f} |")
        lines.extend([
            "",
            f"Bölme stratejisi: `{probe.get('split_strategy', 'bilinmiyor')}` — "
            f"`{probe.get('n_groups', '?')}` gen, `{probe.get('cv_folds', '?')}` kat, "
            f"`{probe.get('skipped_folds', 0)}` kat atlandı "
            f"(n = `{probe.get('n_samples', '?')}` pencere).",
            "",
        ])

    if disc.get("status") == "ok" and disc.get("metrics_ranked"):
        ranked = disc["metrics_ranked"]
        best = disc["metrics"][ranked[0]]
        lines.extend([
            "### 6.2 Varyant Skorlarının Ayrım Gücü",
            "",
            f"In-silico mutagenez taramasında `{disc.get('n_records', 0)}` varyant üretildi "
            f"(patojenik: {', '.join(disc.get('positive_classes', []))} vs "
            f"{', '.join(disc.get('negative_classes', []))}). Her skor yalnızca tanımlı olduğu "
            "varyantlar üzerinde ölçülür — ΔPLL ailesi MLM çekirdek penceresiyle sınırlıdır — "
            "bu yüzden satırların `n` sütunu farklıdır. ROC-AUC = 0.5 şans düzeyidir.",
            "",
            "| Metrik | Yön | ROC-AUC | n (patojenik / eşanlamlı) | Mann-Whitney U | p |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ])
        for name in ranked:
            m = disc["metrics"][name]
            direction = "yüksek = patojenik" if m["direction"] == "higher_is_pathogenic" else "düşük = patojenik"
            pv = m.get("mann_whitney_p")
            p_txt = "n/a" if pv is None else (f"{pv:.2e}" if pv < 1e-3 else f"{pv:.3f}")
            u_txt = "n/a" if m.get("mann_whitney_u") is None else f"{float(m['mann_whitney_u']):.1f}"
            n_pos, n_neg = m.get("n_positive"), m.get("n_negative")
            n_txt = "n/a" if n_pos is None or n_neg is None else \
                f"{int(n_pos) + int(n_neg)} ({int(n_pos)} / {int(n_neg)})"
            lines.append(
                f"| `{name}` | {direction} | **{float(m['roc_auc']):.3f}** | {n_txt} | {u_txt} | {p_txt} |"
            )
        lines.extend([
            "",
            f"En güçlü ayrım `{ranked[0]}` metriğindedir (ROC-AUC = **{float(best['roc_auc']):.3f}**). "
            "Tokenizasyondan bağımsız hale getirilmiş `delta_pll_per_bp_window` ile eski, "
            "karşılaştırılamaz `delta_pll_core_raw` değeri birlikte raporlanır; ikincisi yalnızca "
            "tanısal amaçlıdır ve manşet olarak kullanılmaz.",
            "",
        ])

    lines.extend(["### 6.3 Sınırlar", ""])
    limits = []
    if probe.get("n_groups"):
        limits.append(
            f"Panel `{probe['n_groups']}` genden oluşur; gen dışarıda-bırakmalı çapraz "
            "doğrulamanın istatistiksel gücü bu sayıyla sınırlıdır."
        )
    if probe.get("skipped_folds"):
        limits.append(
            f"`{probe['skipped_folds']}` kat, eğitim ya da test tarafında tek sınıf kaldığı için atlandı."
        )
    lora_b = bundle.get("lora_benchmark") or {}
    if lora_b.get("test_genes"):
        limits.append(
            f"LoRA bölmesi gen-ayrıktır (`{lora_b.get('split_strategy', 'group_shuffle_by_gene')}`): "
            f"test = `{', '.join(lora_b['test_genes'])}`, "
            f"doğrulama = `{', '.join(lora_b.get('val_genes', [])) or 'yok'}`. Doğrulama kümesi küçüktür."
        )
    clin = disc.get("clinical") or {}
    if clin.get("status") and clin["status"] != "ok":
        limits.append(
            f"Klinik varyant paneli için ayrım istatistiği hesaplanamadı (`{clin['status']}`): "
            "eşanlamlı kontrol sayısı sınıf başına üçün altındadır."
        )
    limits.append(
        "`Tm-NN indeksi` çok-kilobaz transkriptlere uygulanan nearest-neighbor değeridir ve "
        "fiziksel bir erime sıcaklığı değildir; yorumlanabilir büyüklük `tm_nn_40bp` sütunudur."
    )
    limits.append(
        "Tüm skorlar sıfır-atış temel çizgileridir; klinik karar desteği olarak kullanılamaz."
    )
    lines.extend([f"- {l}" for l in limits])

    lines.extend([
        "",
        "---",
        "",
        "## 7. Üretilen Çıktılar",
        "",
        "- **İnteraktif 3B Web Çalışma Ortamı:** `results/genomik_dashboard.html`",
        "- **Yüksek Çözünürlüklü (300 DPI) Grafikler:** `results/figures/01_*.png` – `06_*.png`",
        "- **Yapısal Veri Tabloları:** `results/tables/*.csv` ve tam JSON çıktısı `results/analysis_bundle.json`",
        "- **Akademik LaTeX / PDF Raporu:** `results/bilimsel_rapor.tex` ve `results/bilimsel_rapor.pdf`",
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def generate_latex_and_pdf_report(
    bundle: Dict[str, Any],
    figures_dir: Path,
    out_tex_path: Path,
    compile_pdf: bool = True,
) -> Dict[str, Any]:
    """Generate a clean LaTeX academic paper (built-in MiKTeX packages only) and optionally compile to PDF."""
    meta = bundle.get("metadata", {})
    genes = bundle.get("genes", [])
    variants = bundle.get("clinical_variants", [])
    ism = bundle.get("ism")
    alns = bundle.get("alignments", {})
    manifold = bundle.get("manifold", {})
    lora = bundle.get("lora_benchmark", {})
    probe = manifold.get("linear_probe_cds_vs_utr", {})
    fam_probe = manifold.get("linear_probe_gene_family", {})

    most_similar_pair, least_similar_pair = _pair_similarities(manifold)

    # Section 1: Gene table + dynamic highlights
    gene_rows_tex = []
    for g in genes:
        b = g["biophysics"]
        cb = g["cds_biophysics"]
        cu = g["codon_usage"]
        gene_rows_tex.append(
            f"\\textbf{{{_tex_escape(g['symbol'])}}} & {_tex_escape(g['accession'])} & {b['length']} & "
            f"{g['regions']['cds']['length']} ({g['protein_length']} aa) & {g['exon_count']} & "
            f"{b['gc_pct']:.1f}\\% & {cb['gc_pct']:.1f}\\% & {cu['gc3_pct']:.1f}\\% & {b['tm_c']:.1f} & {b['cpg_oe']:.2f} \\\\"
        )

    if gene_rows_tex:
        highest_gc = max(genes, key=lambda g: g["biophysics"]["gc_pct"])
        lowest_gc = min(genes, key=lambda g: g["biophysics"]["gc_pct"])
        longest_gene = max(genes, key=lambda g: g["biophysics"]["length"])
        highest_cpg = max(genes, key=lambda g: g["biophysics"]["cpg_oe"])
        gene_section_tex = f"""\\begin{{table}}[htbp]
\\centering
\\scriptsize
\\renewcommand{{\\arraystretch}}{{1.25}}
\\begin{{tabular}}{{llrrrrrrrc}}
\\hline
\\textbf{{Gen}} & \\textbf{{RefSeq}} & \\textbf{{Uzunluk}} & \\textbf{{CDS (aa)}} & \\textbf{{Ekzon}} & \\textbf{{GC\\%}} & \\textbf{{CDS GC}} & \\textbf{{GC3\\%}} & \\textbf{{$T_m$ ($^\\circ$C)}} & \\textbf{{CpG O/E}} \\\\
\\hline
{chr(10).join(gene_rows_tex)}
\\hline
\\end{{tabular}}
\\caption{{NCBI RefSeq GenBank gen paneli biyofizik ve transkript mimarisi özeti.}}
\\end{{table}}
\\begin{{itemize}}
  \\item \\textbf{{GC ve Kodon Tercihi:}} En yüksek GC oranı \\textbf{{{_tex_escape(highest_gc['symbol'])}}} (\\%{highest_gc['biophysics']['gc_pct']:.2f}, GC3=\\%{highest_gc['codon_usage']['gc3_pct']:.1f}, $T_m^{{NN}}$ indeksi={highest_gc['biophysics']['tm_c']:.1f}$^\\circ$C, 40\\,bp oligo medyani={highest_gc['biophysics']['tm_nn_40bp']}$^\\circ$C), en düşük GC oranı \\textbf{{{_tex_escape(lowest_gc['symbol'])}}} (\\%{lowest_gc['biophysics']['gc_pct']:.2f}) genindedir; en yüksek CpG korunumu \\textbf{{{_tex_escape(highest_cpg['symbol'])}}} (CpG O/E={highest_cpg['biophysics']['cpg_oe']:.3f}) geninde ölçülmüştür.
  \\item \\textbf{{Transkript Mimarisi:}} En uzun transkript \\textbf{{{_tex_escape(longest_gene['symbol'])}}} ({longest_gene['biophysics']['length']} bp, {longest_gene['exon_count']} ekzon, 3' UTR={longest_gene['regions']['utr3']['length']} bp) olup uzun 3' UTR bölgeleri transkripsiyon sonrası düzenlenme potansiyelini yansıtır.
\\end{{itemize}}"""
    else:
        gene_section_tex = "Bu çalıştırmada gen paneli verisi bulunamadı."

    # Section 2: Clinical Variants + ISM Stats + BPE Tokenization Finding
    var_bullets_tex: List[str] = []
    if variants:
        var_rows_tex = []
        for v in variants:
            sc = v["scores"]
            bpe_pair = f"{_tex_escape(sc['ref_center_bpe'])}$\\rightarrow${_tex_escape(sc['mut_center_bpe'])}"
            var_rows_tex.append(
                f"{_tex_escape(v['label'])} & {_tex_escape(v['gene'])} & {_tex_escape(v['hgvs_c'])} & "
                f"{_tex_escape(v['ref_codon'])}$\\rightarrow${_tex_escape(v['mut_codon'])} & "
                f"{sc['delta_pll']:+.3f} & {sc['delta_pll_per_bp']:+.4f} & {sc['local_l2_shift']:.4f} & "
                f"\\texttt{{{bpe_pair}}} \\\\"
            )
        var_table_tex = f"""\\begin{{table}}[htbp]
\\centering
\\scriptsize
\\renewcommand{{\\arraystretch}}{{1.25}}
\\begin{{tabular}}{{llllrrrl}}
\\hline
\\textbf{{Varyant}} & \\textbf{{Gen}} & \\textbf{{HGVS}} & \\textbf{{Kodon}} & \\textbf{{$\\Delta$PLL}} & \\textbf{{$\\Delta$PLL/bp}} & \\textbf{{Yerel L2}} & \\textbf{{BPE (Ref$\\rightarrow$Mut)}} \\\\
\\hline
{chr(10).join(var_rows_tex)}
\\hline
\\end{{tabular}}
\\caption{{Patojenik sıcak nokta mutasyonları ve eşanlamlı kontroller için DNABERT-2 sıfır-atış MLM ve BPE skorları.}}
\\end{{table}}"""

        path_vars = [v for v in variants if "Patojenik" in v.get("category", "")]
        ctrl_vars = [v for v in variants if "Kontrol" in v.get("category", "")]
        most_neg_var = min(variants, key=lambda v: v["scores"]["delta_pll"])
        if path_vars and ctrl_vars:
            avg_p = sum(v["scores"]["delta_pll"] for v in path_vars) / len(path_vars)
            avg_c = sum(v["scores"]["delta_pll"] for v in ctrl_vars) / len(ctrl_vars)
            avg_pl2 = sum(v["scores"]["local_l2_shift"] for v in path_vars) / len(path_vars)
            avg_cl2 = sum(v["scores"]["local_l2_shift"] for v in ctrl_vars) / len(ctrl_vars)
            var_bullets_tex.append(
                f"\\item \\textbf{{Patojenik vs Kontrol:}} Patojenik varyantlarda ortalama $\\Delta\\mathrm{{PLL}}={avg_p:+.3f}$ "
                f"(L2={avg_pl2:.4f}), eşanlamlı kontrollerde $\\Delta\\mathrm{{PLL}}={avg_c:+.3f}$ (L2={avg_cl2:.4f}); "
                f"en güçlü negatif olasılık cezası \\textbf{{{_tex_escape(most_neg_var['label'])}}} "
                f"($\\Delta\\mathrm{{PLL}}={most_neg_var['scores']['delta_pll']:+.3f}$) varyantında ölçülmüştür."
            )

        bpe_st = _build_bpe_finding_stats(variants)
        ex_str = ", ".join(
            f"{_tex_escape(v['label'].split('(')[0].strip())} (\\texttt{{{_tex_escape(v['scores']['ref_center_bpe'])}}}$\\rightarrow$\\texttt{{{_tex_escape(v['scores']['mut_center_bpe'])}}})"
            for v in bpe_st["shifted_examples"]
        )
        pres_v = bpe_st["strongest_preserved"]
        pres_tex = (
            f" BPE sınırının korunduğu \\textbf{{{_tex_escape(pres_v['label'])}}} "
            f"(\\texttt{{{_tex_escape(pres_v['scores']['ref_center_bpe'])}}}$\\rightarrow$\\texttt{{{_tex_escape(pres_v['scores']['mut_center_bpe'])}}}) "
            f"varyantında $\\Delta\\mathrm{{PLL}}={pres_v['scores']['delta_pll']:+.3f}$ elde edilmiştir."
            if pres_v else ""
        )
        var_bullets_tex.append(
            f"\\item \\textbf{{BPE Tokenizasyon Sınır Etkisi (Yöntemsel Bulgu):}} {bpe_st['n_total']} varyantın "
            f"\\textbf{{{bpe_st['n_shifted']}}} tanesinde tek baz değişimi DNABERT-2 BPE token sınırlarını kaydırmıştır"
            f"{' (' + ex_str + ')' if ex_str else ''}.{pres_tex} Bu nedenle BPE tabanlı genomik dil modellerinde ham "
            f"$\\Delta\\mathrm{{PLL}}$ skoru mutlaka $\\Delta\\mathrm{{PLL}}/\\mathrm{{bp}}$, uzamsal L2 temsil sapması ve kodon etkisiyle birlikte yorumlanmalıdır."
        )
    else:
        var_table_tex = "Mevcut gen panelinde eşleşen klinik sıcak nokta varyantı bulunmamaktadır."

    if ism:
        st = ism["stats"]
        max_l2_tex = ""
        if _is_finite_num(st.get("max_l2_mann_whitney_p")):
            max_l2_tex = (
                f" Max-Pool L2 sapmasında NonSyn={st['nonsynonymous_mean_max_l2']:.4f} vs "
                f"Syn={st['synonymous_mean_max_l2']:.4f} ($p={st['max_l2_mann_whitney_p']:.4f}$)."
            )
        var_bullets_tex.append(
            f"\\item \\textbf{{In-Silico Doygunluk Mutagenezi (ISM -- {_tex_escape(ism['name'])}):}} "
            f"{st['n_variants']} tek-baz mutasyonu taranmış; eşanlamlı olmayan (missense/nonsense) mutasyonların "
            f"ortalama L2 temsil sapması \\textbf{{{st['nonsynonymous_mean_l2']:.4f}}}, eşanlamlı mutasyonlarınki "
            f"\\textbf{{{st['synonymous_mean_l2']:.4f}}} bulunmuştur (iki taraflı Mann-Whitney $U={_fmt_num(st.get('mann_whitney_u'), '.1f')}$, "
            f"$p={_fmt_num(st.get('mann_whitney_p'), '.4f')}$).{max_l2_tex}"
        )

    var_bullets_tex.append(
        "\\item \\textbf{Metodolojik Şeffaflık:} DNABERT-2 ham çok-türlü DNA dizileri üzerinde ön-eğitilmiştir; sıfır-atış $\\Delta\\mathrm{PLL}$ ve L2 sapmaları evrimsel dizi olağandışılığını yansıtır ve klinik karar için yapısal/fonksiyonel kanıtlarla birlikte değerlendirilmelidir."
    )

    # Section 3: DNABERT-2 Manifold, Probes & PEFT LoRA
    manifold_items_tex: List[str] = []
    exp_var = manifold.get("pca_explained_variance_pct", [])
    corr = manifold.get("pca_biophysics_corr", {})
    wins = manifold.get("windows", [])
    if len(exp_var) >= 2 and wins:
        pc3_tex = f" + \\%{exp_var[2]:.1f} (PC3)" if len(exp_var) >= 3 else ""
        manifold_items_tex.append(
            f"\\item \\textbf{{PCA Manifold ve Biyofizik İlişkisi:}} {len(wins)} adet 192-bp pencere üzerinde açıklanan varyans "
            f"\\%{exp_var[0]:.1f} (PC1) + \\%{exp_var[1]:.1f} (PC2){pc3_tex} olup, PC1 yerel GC\\% ile "
            f"Pearson $r={_fmt_num(corr.get('pc1_gc_pearson_r'), '+.3f')}$ ($p={_fmt_num(corr.get('pc1_gc_p'), '.4g')}$), "
            f"PC2 yerel GC\\% ile $r={_fmt_num(corr.get('pc2_gc_pearson_r'), '+.3f')}$ ve "
            f"CpG O/E ile Spearman $\\rho={_fmt_num(corr.get('pc1_cpg_spearman_r'), '+.3f')}$ korelasyon göstermektedir."
        )

    if probe.get("status") == "ok":
        manifold_items_tex.append(
            f"\\item \\textbf{{Dondurulmuş DNABERT-2 Lineer Prob (CDS vs UTR, {probe.get('cv_folds', 5)}-Kat, gen dışarıda-bırakmalı):}} "
            f"Accuracy={probe['accuracy']:.3f}, Macro-F1={probe['macro_f1']:.3f}, MCC={probe['mcc']:.3f}, "
            f"ROC-AUC={probe['roc_auc']:.3f} ($n={probe['n_samples']}$, CDS={probe['n_cds']}, UTR={probe['n_utr']})."
        )
    else:
        manifold_items_tex.append("\\item \\textbf{Dondurulmuş Lineer Prob:} Bu çalıştırmada hesaplanmadı.")

    if fam_probe.get("status") == "ok":
        fam_auc_tex = (
            f", ROC-AUC (OvR)={fam_probe['roc_auc']:.3f}"
            if _is_finite_num(fam_probe.get("roc_auc")) else ""
        )
        manifold_items_tex.append(
            f"\\item \\textbf{{Gen Ailesi Ayrımı Probu ({fam_probe.get('cv_folds', 4)}-Kat, gen dışarıda-bırakmalı):}} "
            f"Accuracy={fam_probe['accuracy']:.3f}, Macro-F1={fam_probe['macro_f1']:.3f}, "
            f"MCC={fam_probe['mcc']:.3f}{fam_auc_tex}."
        )

    if lora.get("status") == "ok" and lora.get("test_metrics"):
        tm = lora["test_metrics"]
        vram_tex = f", tepe VRAM={lora['peak_vram_mb']:.0f} MB" if _is_finite_num(lora.get("peak_vram_mb")) else ""
        lora_item = (
            f"\\item \\textbf{{PEFT LoRA İnce Ayar ($r={lora['lora_r']}$, eğitilebilir=\\%{lora['trainable_pct']}, "
            f"süre={lora['elapsed_sec']}s{vram_tex}):}} Test Accuracy={tm['accuracy']:.3f}, "
            f"Macro-F1={tm['macro_f1']:.3f}, MCC={tm['mcc']:.3f}, ROC-AUC={tm['roc_auc']:.3f}."
        )
        ext_b = (lora.get("external_repo") or {}).get("benchmark")
        if isinstance(ext_b, dict) and ext_b.get("status") == "ok" and ext_b.get("test_metrics"):
            etm = ext_b["test_metrics"]
            lora_item += (
                f" Yerel \\texttt{{DNABERT\\_2}} \\texttt{{sample\\_data}} kıyaslaması: "
                f"Test Acc={etm['accuracy']:.3f}, F1={etm['macro_f1']:.3f}, MCC={etm['mcc']:.3f}."
            )
        manifold_items_tex.append(lora_item)
    else:
        manifold_items_tex.append(f"\\item \\textbf{{PEFT LoRA:}} Atlandı ({_tex_escape(lora.get('status', 'atlandı'))}).")

    cluster_syms = manifold.get("cluster_symbols", [])
    if cluster_syms:
        manifold_items_tex.append(
            f"\\item \\textbf{{Hiyerarşik CDS Kümeleme:}} \\texttt{{{_tex_escape(' -> '.join(cluster_syms))}}} "
            f"(en yakın CDS çifti: \\textbf{{{_tex_escape(most_similar_pair[1])}--{_tex_escape(most_similar_pair[2])}}} "
            f"cos={most_similar_pair[0]:.4f}; en uzak: \\textbf{{{_tex_escape(least_similar_pair[1])}--{_tex_escape(least_similar_pair[2])}}} "
            f"cos={least_similar_pair[0]:.4f})."
        )

    # Section 4: Pairwise Alignments Table (matching yorum.md)
    if alns:
        aln_rows_tex = []
        aln_mlm_items_tex = []
        for key, aln in alns.items():
            jc = _fmt_num(aln.get("jukes_cantor_distance"), ".4f")
            titv = _fmt_ti_tv(aln, latex=True)
            cos_val = _fmt_num(aln.get("dnabert2_semantics", {}).get("cosine_similarity"), ".4f")
            pair_lbl = f"{_tex_escape(aln['id1'])} vs {_tex_escape(aln['id2'])}"
            aln_rows_tex.append(
                f"\\texttt{{{_tex_escape(key)}}} & {pair_lbl} & {aln['alignment_length']} & "
                f"{aln['identity_pct']:.2f}\\% & {aln['snp_count']} & {aln['indel_count']} & "
                f"{titv} & {jc} & {aln['missense']}/{aln['synonymous']} & {cos_val} \\\\"
            )
            smlm = aln.get("dnabert2_snp_mlm")
            if isinstance(smlm, dict) and smlm.get("scored_count", 0) > 0:
                aln_mlm_items_tex.append(
                    f"\\item \\texttt{{{_tex_escape(key)}}}: {smlm['scored_count']}/{smlm['total_snps']} SNP DNABERT-2 MLM ile skorlandı "
                    f"(Ort $\\Delta\\mathrm{{PLL}}={_fmt_num(smlm.get('mean_delta_pll'), '+.3f')}$, Ort L2={_fmt_num(smlm.get('mean_local_l2'), '.4f')})."
                )
        aln_extra_tex = (
            "\\begin{itemize}\n" + "\n".join(aln_mlm_items_tex) + "\n\\end{itemize}"
            if aln_mlm_items_tex else ""
        )
        aln_section_tex = f"""\\begin{{table}}[htbp]
\\centering
\\scriptsize
\\renewcommand{{\\arraystretch}}{{1.25}}
\\begin{{tabular}}{{llrrrrrrrc}}
\\hline
\\textbf{{Karşılaştırma}} & \\textbf{{Dizi 1 vs Dizi 2}} & \\textbf{{Uz.}} & \\textbf{{Özdeşlik}} & \\textbf{{SNP}} & \\textbf{{InDel}} & \\textbf{{Ti/Tv}} & \\textbf{{JC}} & \\textbf{{Mis/Syn}} & \\textbf{{Cos}} \\\\
\\hline
{chr(10).join(aln_rows_tex)}
\\hline
\\end{{tabular}}
\\caption{{BioPython PairwiseAligner evrimsel hizalama metrikleri ve DNABERT-2 semantik kosinüs benzerlikleri.}}
\\end{{table}}
{aln_extra_tex}"""
    else:
        aln_section_tex = "Bu çalıştırmada çiftli hizalama verisi üretilmedi."

    # Section: method validation — the leakage fix and what the scores are worth
    disc_tex = bundle.get("variant_discrimination") or {}
    leaky_tex = (probe or {}).get("leaky_random_cv") or {}
    method_items_tex = []
    if probe.get("status") == "ok" and leaky_tex.get("status") == "ok":
        deltas = ", ".join(
            f"{lbl}: {float(leaky_tex[k]):.3f} $\\rightarrow$ {float(probe[k]):.3f} "
            f"({float(probe[k]) - float(leaky_tex[k]):+.3f})"
            for k, lbl in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"),
                           ("mcc", "MCC"), ("roc_auc", "ROC-AUC"))
        )
        method_items_tex.append(
            "\\item \\textbf{Sızıntı Düzeltmesi:} Kayan pencereler 128\\,bp / 40\\,bp adımla üretildiği için "
            "komşu pencereler 88\\,bp örtüşür; rastgele bölme aynı transkripti hem eğitime hem teste koyar. "
            "Rastgele kat $\\rightarrow$ gen dışarıda-bırakmalı geçişinde " + deltas + ". Bölme stratejisi: "
            f"\\texttt{{{_tex_escape(str(probe.get('split_strategy', 'bilinmiyor')))}}}, "
            f"{probe.get('n_groups', '?')} gen, {probe.get('skipped_folds', 0)} kat atlandı."
        )
    if disc_tex.get("status") == "ok" and disc_tex.get("metrics_ranked"):
        ranked_tex = disc_tex["metrics_ranked"]

        def _n_tex(entry: Dict[str, Any]) -> str:
            n_p, n_n = entry.get("n_positive"), entry.get("n_negative")
            return "" if n_p is None or n_n is None else f" ($n={int(n_p) + int(n_n)}$)"

        listed = "; ".join(
            f"\\texttt{{{_tex_escape(n)}}} AUC={float(disc_tex['metrics'][n]['roc_auc']):.3f}"
            f"{_n_tex(disc_tex['metrics'][n])}"
            for n in ranked_tex
        )
        method_items_tex.append(
            f"\\item \\textbf{{Varyant Skorlarının Ayrım Gücü:}} ISM taraması {disc_tex.get('n_records', 0)} "
            "varyant üretti; her skor yalnızca tanımlı olduğu varyantlar üzerinde ölçülür "
            "($\\Delta$PLL ailesi MLM çekirdek penceresiyle sınırlıdır), bu yüzden $n$ "
            "skordan skora değişir: "
            f"{listed}. ROC-AUC $=0.5$ şans düzeyidir."
        )
    clin_tex = disc_tex.get("clinical") or {}
    if clin_tex.get("status") and clin_tex["status"] != "ok":
        method_items_tex.append(
            "\\item \\textbf{Sınır:} Klinik varyant paneli için ayrım istatistiği hesaplanamadı "
            f"(\\texttt{{{_tex_escape(str(clin_tex['status']))}}}): eşanlamlı kontrol sayısı sınıf başına üçün altındadır."
        )
    method_items_tex.append(
        "\\item \\textbf{Sınır:} $T_m^{NN}$ indeksi çok-kilobaz transkriptlere uygulanan nearest-neighbor "
        "değeridir, fiziksel bir erime sıcaklığı değildir; yorumlanabilir büyüklük 40\\,bp oligo medyanıdır."
    )
    method_items_tex.append(
        "\\item \\textbf{Sınır:} Tüm skorlar sıfır-atış temel çizgileridir; klinik karar desteği değildir."
    )

    # Section 5: Figures (dynamic captions, downsampled copies for the PDF)
    ism_cap_part = (
        f" ve {_tex_escape(ism['gene'])} In-Silico Doygunluk Mutagenezi (ISM)"
        if ism else ""
    )
    fig_files = [
        ("01_gen_mimarisi_ve_biyofizik.png", "Çoklu Gen Mimarisi (5' UTR / CDS / 3' UTR), GC3 Kodon Tercihi ve Biyofiziksel Profil"),
        ("02_dnabert2_embedding_manifoldu.png", "DNABERT-2 (117M) PCA Manifold Uzayı, Hiyerarşik Kümeleme ve Sınıflandırma Performansı"),
        ("03_klinik_varyant_ve_ism_haritasi.png", f"Klinik Varyant Sıfır-Atış MLM $\\Delta$PLL Skorlaması{ism_cap_part}"),
        ("04_ikili_hizalama_ve_3d_sarmal.png", "3B Çift Sarmal Varyant Haritası ve Evrimsel Paralog / İki Birey Hizalama Karşılaştırması"),
        ("05_kodon_rscu_ve_lora_egitim.png", "Kodon Kullanım Eğilimi (RSCU) ve PEFT LoRA İnce Ayar Dinamikleri"),
        ("06_metot_dogrulama.png", "Metot Doğrulama: Rastgele Kat vs Gen Dışarıda-Bırakmalı Çapraz Doğrulama, Varyant Skorlarının Ayrım Gücü ve Koşunun Bilinen Sınırları"),
    ]

    fig_blocks = []
    for fname, cap in fig_files:
        fpath = (figures_dir / fname).resolve()
        if fpath.exists():
            embedded = prepare_pdf_figure(fpath, figures_dir / "pdf_embed" / fname)
            rel = (
                f"figures/pdf_embed/{fname}"
                if embedded != fpath
                else f"figures/{fname}"
            )
            fig_blocks.append(
                "\\begin{figure}[htbp]\n"
                "  \\centering\n"
                f"  \\includegraphics[width=0.98\\textwidth]{{{rel}}}\n"
                f"  \\caption{{{cap}}}\n"
                "\\end{figure}\n"
                "\\clearpage\n"
            )

    tex_content = f"""\\documentclass[10pt,a4paper]{{article}}
\\usepackage[utf8]{{inputenc}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{graphicx}}
\\usepackage[margin=1.7cm]{{geometry}}
\\DeclareUnicodeCharacter{{011F}}{{\\u{{g}}}}
\\DeclareUnicodeCharacter{{011E}}{{\\u{{G}}}}
\\DeclareUnicodeCharacter{{015F}}{{\\c{{s}}}}
\\DeclareUnicodeCharacter{{015E}}{{\\c{{S}}}}
\\DeclareUnicodeCharacter{{0131}}{{\\i}}
\\DeclareUnicodeCharacter{{0130}}{{\\.{{I}}}}

\\title{{\\textbf{{{_tex_escape(meta.get('study_title', 'Bioinformatik ve Derin Genomik Raporu'))}}}}}
\\author{{Birleşik Bioinformatik ve Derin Genomik Çalışma Hattı (v2.0)}}
\\date{{{_tex_escape(str(meta.get('generated_at', ''))[:10])}}}

\\begin{{document}}
\\maketitle

\\begin{{abstract}}
Bu rapor, NCBI RefSeq GenBank kayıtları üzerinde klasik BioPython biyofizik/hizalama analizlerini (5' UTR/CDS/3' UTR ekzon mimarisi, en yakın komşu erime sıcaklığı $T_m$, CpG O/E, RSCU kodon kullanımı, çiftli SNP/InDel ve Ti/Tv analizi) yerel \\texttt{{{_tex_escape(meta.get('model_name', 'DNABERT-2'))}}} temel modeli (GPU: {_tex_escape(meta.get('gpu_name', 'CPU'))}, PyTorch {_tex_escape(meta.get('torch_version', '-'))}) ile bütünleştiren yeniden tasarlanmış bioinformatik çalışmanın nicel sonuçlarını özetler. Çalışma; sıfır-atış Maskeli Dil Modeli ($\\Delta\\mathrm{{PLL}}$) klinik varyant skorlaması, In-Silico Doygunluk Mutagenezi (ISM), 768-boyutlu embedding manifold analizi, çiftli evrimsel/bireysel hizalama ve PEFT LoRA ince ayar deneyini içermektedir.
\\end{{abstract}}

\\section{{Gen Paneli ve Biyofiziksel Özet}}
{gene_section_tex}

\\section{{Klinik Varyant Sıfır-Atış Skorlaması (DNABERT-2 MLM) ve ISM}}
{var_table_tex}
\\begin{{itemize}}
  {chr(10).join('  ' + b for b in var_bullets_tex)}
\\end{{itemize}}

\\section{{DNABERT-2 Temsil Uzayı, Sınıflandırma Probları ve PEFT LoRA}}
\\begin{{itemize}}
  {chr(10).join('  ' + it for it in manifold_items_tex)}
\\end{{itemize}}

\\section{{Çiftli Hizalama, Evrimsel Mesafe ve İki Birey Karşılaştırması}}
{aln_section_tex}

\\section{{Metot Doğrulama ve Bilinen Sınırlar}}
\\begin{{itemize}}
  {chr(10).join('  ' + it for it in method_items_tex)}
\\end{{itemize}}

\\clearpage
\\section{{Görselleştirmeler}}
{chr(10).join(fig_blocks)}

\\end{{document}}
"""
    out_tex_path.write_text(tex_content, encoding="utf-8")

    result: Dict[str, Any] = {"tex_path": str(out_tex_path), "pdf_path": None, "pdf_compiled": False}
    if not compile_pdf:
        return result

    pdflatex = find_pdflatex()
    if pdflatex is None:
        result["note"] = "pdflatex bulunamadı"
        return result

    try:
        proc = subprocess.run(
            [str(pdflatex), "-interaction=nonstopmode", "-halt-on-error", out_tex_path.name],
            cwd=str(out_tex_path.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
        pdf_candidate = out_tex_path.with_suffix(".pdf")
        if proc.returncode == 0 and pdf_candidate.exists():
            # Second pass for clean references
            subprocess.run(
                [str(pdflatex), "-interaction=nonstopmode", out_tex_path.name],
                cwd=str(out_tex_path.parent),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
            result["pdf_path"] = str(pdf_candidate)
            result["pdf_compiled"] = True
            # Cleanup LaTeX aux/log/out clutter
            for ext in (".aux", ".log", ".out"):
                aux = out_tex_path.with_suffix(ext)
                if aux.exists():
                    aux.unlink()
        else:
            result["note"] = f"pdflatex kodu {proc.returncode}"
    except Exception as exc:
        result["note"] = str(exc)

    return result
