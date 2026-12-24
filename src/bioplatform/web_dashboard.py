"""Zero-dependency interactive 3D genomic HTML workbench generator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Infinity floats with None so embedded JSON is strictly valid JS."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _compact_bundle_for_web(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Prepare a sleek, browser-ready payload (keeping full CDS/protein sequences, exons, profiles, ISM, manifold, alignments)."""
    genes_web = []
    for g in bundle.get("genes", []):
        cds_seq = g.get("cds_sequence", "")
        prot_seq = g.get("protein_sequence", "")
        cu = g.get("codon_usage", {})
        genes_web.append({
            "symbol": g["symbol"],
            "accession": g["accession"],
            "family": g.get("family", ""),
            "chromosome": g.get("chromosome", "-"),
            "role": g.get("role", ""),
            "color": g.get("color", "#00E5FF"),
            "product": g.get("product", ""),
            "annotation_source": g.get("annotation_source"),
            "protein_length": g.get("protein_length", len(prot_seq)),
            "exon_count": g.get("exon_count", len(g.get("exons", []))),
            "exons": g.get("exons", []),
            "regions": g["regions"],
            "biophysics": g["biophysics"],
            "cds_biophysics": g["cds_biophysics"],
            "codon_usage": {
                "total_codons": cu.get("total_codons", 0),
                "gc1_pct": cu.get("gc1_pct", 0.0),
                "gc2_pct": cu.get("gc2_pct", 0.0),
                "gc3_pct": cu.get("gc3_pct", 0.0),
            },
            "profiles": g.get("profiles", {}),
            "cds_sequence": cds_seq,
            "protein_sequence": prot_seq,
            "cds_preview": cds_seq[:180],
            "protein_preview": prot_seq[:60],
        })

    return _sanitize_json({
        "metadata": bundle.get("metadata", {}),
        "genes": genes_web,
        "manifold": bundle.get("manifold", {}),
        "clinical_variants": bundle.get("clinical_variants", []),
        "ism": bundle.get("ism"),
        "alignments": bundle.get("alignments", {}),
        "lora_benchmark": bundle.get("lora_benchmark", {}),
        "variant_discrimination": bundle.get("variant_discrimination", {}),
    })


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Genomik &amp; DNABERT-2 İnteraktif 3B Çalışma Ortamı</title>
<style>
  :root {
    --bg: #070B13;
    --surface: #0F1626;
    --surface2: #151E32;
    --border: #1F2D46;
    --text: #F1F5F9;
    --muted: #94A3B8;
    --cyan: #00E5FF;
    --volt: #D2FF00;
    --coral: #F43F5E;
    --amber: #F59E0B;
    --emerald: #34D399;
    --violet: #A78BFA;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: radial-gradient(circle at 18% 0%, #111C33 0%, var(--bg) 52%);
    color: var(--text); font-family: 'Segoe UI', Inter, system-ui, sans-serif;
    line-height: 1.5; min-height: 100vh;
  }
  .container { max-width: 1440px; margin: 0 auto; padding: 24px 26px 56px; }
  header {
    display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 16px;
    border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 20px;
  }
  .eyebrow {
    font-family: ui-monospace, Consolas, monospace; font-size: 11px; letter-spacing: 0.16em;
    color: var(--volt); text-transform: uppercase; margin-bottom: 6px;
  }
  h1 { margin: 0; font-size: 26px; font-weight: 700; letter-spacing: -0.02em; }
  .subtitle { color: var(--muted); font-size: 13.5px; margin-top: 4px; }
  .telemetry { display: flex; gap: 10px; flex-wrap: wrap; }
  .pill {
    background: var(--surface); border: 1px solid var(--border); border-radius: 999px;
    padding: 6px 13px; font-size: 12px; font-family: ui-monospace, Consolas, monospace;
    display: flex; align-items: center; gap: 7px;
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--emerald); box-shadow: 0 0 8px var(--emerald); }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; margin-bottom: 22px;
  }
  .kpi {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }
  .kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
  .kpi-val { font-size: 22px; font-weight: 700; margin-top: 4px; font-family: ui-monospace, Consolas, monospace; }
  .kpi-sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }

  .tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 20px; }
  .tab-btn {
    background: var(--surface); color: var(--muted); border: 1px solid var(--border);
    padding: 10px 18px; border-radius: 10px; cursor: pointer; font-weight: 600; font-size: 13.5px;
    transition: all 0.18s ease;
  }
  .tab-btn:hover { color: var(--text); border-color: #334A70; }
  .tab-btn.active {
    background: linear-gradient(135deg, rgba(0,229,255,0.16), rgba(210,255,0,0.10));
    color: var(--text); border-color: var(--cyan); box-shadow: 0 0 20px rgba(0,229,255,0.12);
  }
  .panel { display: none; }
  .panel.active { display: block; }

  .grid-2 { display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; }
  @media (max-width: 1020px) { .grid-2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px 20px; box-shadow: 0 12px 32px rgba(0,0,0,0.32);
  }
  .card h2 {
    margin: 0 0 6px; font-size: 16px; font-weight: 700; display: flex;
    justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
  }
  .card-desc { color: var(--muted); font-size: 12.5px; margin-bottom: 14px; }
  .chip-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 14px; }
  .chip {
    background: var(--surface2); border: 1px solid var(--border); color: var(--muted);
    padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 12.5px; font-weight: 600;
    transition: all 0.15s;
  }
  .chip.sm { padding: 4px 10px; font-size: 11.5px; }
  .chip.active, .chip:hover { color: var(--text); border-color: var(--cyan); }
  .chip.active { background: rgba(0,229,255,0.14); }
  .chip.volt { border-color: rgba(210,255,0,0.45); color: var(--volt); }
  .chip.volt:hover, .chip.volt.active { background: rgba(210,255,0,0.15); border-color: var(--volt); }
  .chip:disabled { opacity: 0.4; cursor: not-allowed; }

  .ctrl-input, .ctrl-select {
    background: var(--surface2); border: 1px solid var(--border); color: var(--text);
    padding: 6px 11px; border-radius: 8px; font-size: 12.5px; outline: none;
  }
  .ctrl-input:focus, .ctrl-select:focus { border-color: var(--cyan); }
  input[type="range"] { accent-color: var(--cyan); cursor: pointer; }

  #helixCanvas {
    width: 100%; height: 410px; background: radial-gradient(circle at 50% 45%, #111D35 0%, #070B13 78%);
    border-radius: 12px; border: 1px solid var(--border); cursor: grab; display: block;
  }
  #helixCanvas:active { cursor: grabbing; }
  .helix-slider-bar {
    display: flex; align-items: center; gap: 10px; margin-top: 10px; padding: 8px 12px;
    background: var(--surface2); border: 1px solid var(--border); border-radius: 10px; font-size: 12px;
  }
  .helix-slider-bar input[type="range"] { flex: 1; }
  .helix-hud {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    margin-top: 8px; font-size: 12px; color: var(--muted); font-family: ui-monospace, Consolas, monospace;
  }
  .codon-viewer {
    margin-top: 12px; background: #070B13; border: 1px solid var(--border); border-radius: 10px;
    padding: 10px; max-height: 128px; overflow-y: auto; display: flex; flex-wrap: wrap; gap: 5px;
    font-family: ui-monospace, Consolas, monospace; font-size: 11px;
  }
  .codon-tile {
    padding: 3px 6px; border-radius: 6px; border: 1px solid var(--border); background: var(--surface);
    cursor: pointer; text-align: center; min-width: 52px; transition: all 0.12s;
  }
  .codon-tile:hover { border-color: var(--cyan); }
  .codon-tile.in-win { background: rgba(0,229,255,0.12); border-color: rgba(0,229,255,0.45); }
  .codon-tile.hotspot { border-color: var(--volt); box-shadow: inset 0 0 0 1px rgba(210,255,0,0.4); }
  .codon-tile.pinned { background: rgba(210,255,0,0.22); border-color: var(--volt); color: #FFF; }
  .codon-tile .c-num { font-size: 9px; color: var(--muted); display: block; line-height: 1.1; }
  .codon-tile .c-seq { font-weight: 700; color: var(--text); }
  .codon-tile .c-aa { color: var(--cyan); font-size: 10px; }

  .stat-grid {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 12px;
  }
  @media (max-width: 640px) { .stat-grid { grid-template-columns: repeat(2, 1fr); } }
  .stat-box {
    background: var(--surface2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
  }
  .stat-box .l { font-size: 11px; color: var(--muted); }
  .stat-box .v { font-size: 15px; font-weight: 700; font-family: ui-monospace, Consolas, monospace; margin-top: 2px; word-break: break-word; }

  .track-wrap { position: relative; margin: 10px 0 6px; }
  .track-bar {
    position: relative; display: flex; height: 32px; border-radius: 8px; overflow: hidden;
    border: 1px solid var(--border); font-size: 11px; font-weight: 700;
  }
  .track-seg {
    display: flex; align-items: center; justify-content: center; white-space: nowrap;
    overflow: hidden; cursor: pointer; transition: filter 0.14s;
  }
  .track-seg:hover { filter: brightness(1.18); }
  .exon-tick {
    position: absolute; top: 0; bottom: 0; width: 2px; background: var(--volt);
    box-shadow: 0 0 6px rgba(210,255,0,0.85); pointer-events: none; z-index: 3;
  }
  .exon-strip {
    position: relative; height: 18px; margin-top: 4px; background: #0B1120;
    border: 1px solid var(--border); border-radius: 6px; overflow: hidden;
  }
  .exon-block {
    position: absolute; top: 2px; bottom: 2px; background: rgba(210,255,0,0.22);
    border: 1px solid rgba(210,255,0,0.65); border-radius: 3px; cursor: pointer;
    font-size: 9px; color: var(--volt); display: flex; align-items: center; justify-content: center;
    overflow: hidden; font-family: ui-monospace, Consolas, monospace; transition: background 0.14s;
  }
  .exon-block:hover { background: rgba(210,255,0,0.45); color: #070B13; font-weight: 700; }

  .alert-banner {
    margin: 10px 0; padding: 9px 12px; border-radius: 9px; font-size: 12px;
    border: 1px solid var(--border); line-height: 1.45;
  }
  .alert-warn {
    background: rgba(245,158,11,0.14); border-color: rgba(245,158,11,0.55); color: #FDE68A;
  }
  .alert-ok {
    background: rgba(52,211,153,0.12); border-color: rgba(52,211,153,0.45); color: #A7F3D0;
  }

  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 8px 9px; text-align: left; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }
  tbody tr { cursor: pointer; transition: background 0.14s; }
  tbody tr:hover, tbody tr.selected { background: rgba(0,229,255,0.11); }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 10.5px; font-weight: 700;
  }
  .b-missense { background: rgba(244,63,94,0.18); color: #FDA4AF; border: 1px solid rgba(244,63,94,0.45); }
  .b-nonsense { background: rgba(245,158,11,0.18); color: #FCD34D; border: 1px solid rgba(245,158,11,0.45); }
  .b-silent { background: rgba(52,211,153,0.18); color: #6EE7B7; border: 1px solid rgba(52,211,153,0.45); }
  .b-bpe { background: rgba(245,158,11,0.2); color: #FCD34D; border: 1px solid rgba(245,158,11,0.5); }

  .ism-wrap { overflow-x: auto; padding-bottom: 6px; }
  .ism-grid { display: grid; gap: 2px; font-family: ui-monospace, Consolas, monospace; font-size: 10.5px; }
  .ism-cell {
    height: 30px; min-width: 24px; border-radius: 4px; display: flex; align-items: center;
    justify-content: center; cursor: pointer; transition: transform 0.12s; border: 1px solid transparent;
  }
  .ism-cell:hover { transform: scale(1.14); border-color: #FFF; z-index: 4; }
  .ism-cell.pinned { outline: 2px solid #FFF; box-shadow: 0 0 10px var(--cyan); z-index: 5; transform: scale(1.12); }
  .ism-hdr { color: var(--muted); text-align: center; font-size: 10px; padding-bottom: 2px; }

  .legend-row {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 8px 0 4px;
    font-size: 11.5px; color: var(--muted);
  }
  .legend-item { display: inline-flex; align-items: center; gap: 5px; }
  .swatch { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

  .aln-box {
    font-family: ui-monospace, Consolas, monospace; font-size: 12px; line-height: 1.55;
    background: #070B13; border: 1px solid var(--border); border-radius: 10px; padding: 14px;
    overflow-x: auto; white-space: pre; max-height: 340px; overflow-y: auto;
  }
  .aln-block { margin-bottom: 10px; padding: 3px 4px; border-radius: 6px; }
  .snp { background: rgba(210,255,0,0.22); color: var(--volt); font-weight: 700; border-radius: 3px; cursor: pointer; }
  .gap { background: rgba(244,63,94,0.26); color: #FDA4AF; font-weight: 700; border-radius: 3px; cursor: pointer; }
  .aln-focus {
    outline: 2px solid var(--cyan); background: rgba(0,229,255,0.35) !important; color: #FFF !important;
    box-shadow: 0 0 12px var(--cyan);
  }
  .tooltip-bar {
    min-height: 30px; margin-top: 8px; padding: 6px 12px; background: var(--surface2);
    border: 1px solid var(--border); border-radius: 8px; font-size: 12px;
    font-family: ui-monospace, Consolas, monospace; color: var(--cyan);
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
  }
  .empty-state {
    padding: 28px 16px; text-align: center; color: var(--muted);
    background: #0B1120; border: 1px dashed var(--border); border-radius: 10px; font-size: 13px;
  }
  svg { width: 100%; display: block; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <div class="eyebrow">BİYOFİZİK • DNABERT-2 (117M) • PEFT LORA • 3B GENOMİK</div>
      <h1 id="studyTitle">Çoklu Gen ve DNABERT-2 İnteraktif 3B Çalışma Ortamı</h1>
      <div class="subtitle" id="studySub"></div>
    </div>
    <div class="telemetry" id="telemetryPills"></div>
  </header>

  <div class="kpi-grid" id="kpiGrid"></div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="tab-helix">1. 3B DNA Sarmalı &amp; Gen Mimarisi</button>
    <button class="tab-btn" data-tab="tab-variants">2. Klinik Varyantlar &amp; ISM Mutagenez</button>
    <button class="tab-btn" data-tab="tab-manifold">3. DNABERT-2 Manifold &amp; PEFT LoRA</button>
    <button class="tab-btn" data-tab="tab-align">4. Çiftli Hizalama &amp; İki Birey</button>
    <button class="tab-btn" data-tab="tab-method">5. Metot Doğrulama</button>
  </div>

  <!-- TAB 1: 3D HELIX & GENE ARCHITECTURE -->
  <section id="tab-helix" class="panel active">
    <div class="chip-row" id="geneSelector"></div>
    <div class="grid-2">
      <div class="card">
        <h2>
          <span>İnteraktif 3B DNA Çift Sarmalı</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button class="chip sm active" id="btnAutoSpin">Otomatik Dönüş: Açık</button>
            <button class="chip sm" id="btnResetCam">Kamerayı Sıfırla</button>
            <button class="chip sm" id="btnClearPin" style="display:none;">Sabitlemeyi Kaldır</button>
          </div>
        </h2>
        <div class="card-desc">Fareyle sürükleyip 360° döndürün, tekerlekle yakınlaştırın, baz çiftine <b>tıklayarak sabitleyin</b> veya kaydırıcıyla tüm CDS boyunca yürüyün.</div>
        <canvas id="helixCanvas"></canvas>
        <div class="helix-slider-bar">
          <button class="chip sm" id="btnWinPrev">◀ -12 bp</button>
          <input type="range" id="helixSlider" min="0" max="0" step="3" value="0" />
          <button class="chip sm" id="btnWinNext">+12 bp ▶</button>
          <span id="helixWindowLabel" style="font-family:monospace;min-width:130px;text-align:right;color:var(--volt);"></span>
        </div>
        <div class="chip-row" id="helixHotspots" style="margin:8px 0 4px;"></div>
        <div class="tooltip-bar" id="helixHoverInfo">Baz çifti üzerine gelin veya tıklayarak sabitleyin.</div>
        <div class="helix-hud">
          <span><b style="color:#00E5FF">●</b> G≡C (3 H-bağı) &nbsp; <b style="color:#FB7185">●</b> A=T (2 H-bağı) &nbsp; <b style="color:#D2FF00">●</b> Klinik Sıcak Nokta</span>
          <span id="helixMeta"></span>
        </div>
        <div style="margin-top:12px;font-size:12px;font-weight:700;display:flex;justify-content:space-between;align-items:center;">
          <span>Kodon &amp; Protein Dizisi İnceleyici (Tıklayarak 3B Sarmala Atla)</span>
          <span id="codonViewerMeta" style="color:var(--muted);font-weight:400;font-family:monospace;"></span>
        </div>
        <div class="codon-viewer" id="codonViewer"></div>
      </div>

      <div class="card">
        <h2 id="geneCardTitle">Gen Mimarisi &amp; Biyofizik</h2>
        <div class="card-desc" id="geneCardRole"></div>
        <div style="font-size:11.5px;color:var(--muted);display:flex;justify-content:space-between;">
          <span>5' UTR • CDS (Kodlayan Bölge) • 3' UTR &amp; Ekzon Sınırları</span>
          <span id="exonCountLabel" style="color:var(--volt);font-family:monospace;"></span>
        </div>
        <div class="track-wrap">
          <div class="track-bar" id="geneTrackBar"></div>
          <div class="exon-strip" id="geneExonStrip"></div>
        </div>
        <div class="tooltip-bar" id="trackHoverInfo" style="margin-top:4px;">Bölge veya ekzon kutularının üzerine gelerek tam koordinatları ve GC%/CpG O/E değerlerini görün.</div>
        <div class="stat-grid" id="geneStatsGrid"></div>

        <div style="margin-top:16px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
          <span style="font-size:12.5px;font-weight:700;">Dizi Boyunca Kayan Pencere GC% &amp; CpG O/E Profili</span>
          <div style="display:flex;gap:6px;">
            <button class="chip sm active" id="btnToggleGc">GC%</button>
            <button class="chip sm active volt" id="btnToggleCpg">CpG O/E</button>
            <button class="chip sm" id="btnToggleEnt" style="display:none;">1-mer Entropi</button>
          </div>
        </div>
        <svg id="gcProfileSvg" viewBox="0 0 560 205"></svg>
        <div class="tooltip-bar" id="gcHoverInfo">Grafik üzerine gelerek yerel GC%, CpG O/E ve CpG adası eşiği (0.60) değerlerini okuyun.</div>
      </div>
    </div>
  </section>

  <!-- TAB 2: CLINICAL VARIANTS & ISM -->
  <section id="tab-variants" class="panel">
    <div class="chip-row" id="varFilterRow">
      <button class="chip active" data-cat="ALL">Tümü</button>
      <button class="chip" data-cat="Patojenik Missense">Patojenik Missense</button>
      <button class="chip" data-cat="Patojenik Nonsense">Patojenik Nonsense</button>
      <button class="chip" data-cat="Eşanlamlı Kontrol">Eşanlamlı Kontrol</button>
      <input type="text" id="varSearch" class="ctrl-input" placeholder="Gen, varyant, HGVS ara..." style="margin-left:auto;min-width:190px;" />
      <select id="varSort" class="ctrl-select">
        <option value="default">Sıralama: Varsayılan</option>
        <option value="pll_asc">ΔPLL (En Negatif → Pozitif)</option>
        <option value="pll_desc">ΔPLL (Pozitif → Negatif)</option>
        <option value="l2_desc">Yerel L2 (Yüksek → Düşük)</option>
        <option value="pos_asc">CDS Pozisyonu (Artan)</option>
      </select>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Klinik Varyant Sıfır-Atış Skor Tablosu (DNABERT-2 MLM)</h2>
        <div class="card-desc">Bir varyant satırına tıklayarak sağdaki kodon değişimini, BPE token sınır etkisini ve ±48 bp temsil sapma eğrisini inceleyin.</div>
        <div style="overflow-x:auto;">
          <table id="variantTable">
            <thead>
              <tr>
                <th>Varyant</th>
                <th>Kategori</th>
                <th>Kodon / AA</th>
                <th>ΔPLL</th>
                <th>ΔPLL/bp</th>
                <th>L2 Sapma</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2 id="varDetailTitle">Varyant Detay İnceleyici</h2>
        <div class="card-desc" id="varDetailNote"></div>
        <div id="varBpeBanner"></div>
        <div class="stat-grid" id="varDetailStats"></div>
        <div style="margin-top:16px;font-size:12.5px;font-weight:700;margin-bottom:6px;">Mutasyon Çevresinde Uzamsal DNABERT-2 L2 Temsil Sapması (±48 bp)</div>
        <svg id="varProfileSvg" viewBox="0 0 560 195"></svg>
        <div class="tooltip-bar" id="varProfileHover">Eğri üzerine gelerek mutasyon merkezinden uzaklığa göre gizli durum L2 sapmasını inceleyin.</div>
      </div>
    </div>

    <div class="card" style="margin-top:18px;">
      <h2>
        <span id="ismTitle">In-Silico Doygunluk Mutagenezi (ISM) Haritası</span>
        <div style="display:flex;gap:8px;flex-wrap:wrap;" id="ismModeBtns">
          <button class="chip sm active" id="btnIsmL2">Embedding L2</button>
          <button class="chip sm" id="btnIsmMaxL2" style="display:none;">Max-Pool L2</button>
          <button class="chip sm" id="btnIsmPll">MLM ΔPLL Çekirdek</button>
          <button class="chip sm" id="btnIsmClearPin" style="display:none;">Seçimi Temizle</button>
        </div>
      </h2>
      <div class="card-desc" id="ismStatsLine"></div>
      <div class="ism-wrap"><div id="ismContainer"></div></div>
      <div class="tooltip-bar" id="ismHoverInfo">Bir hücrenin üzerine gelin veya tıklayarak sabitleyin: pozisyon, kodon, AA değişimi ve DNABERT-2 skorunu inceleyin.</div>
    </div>
  </section>

  <!-- TAB 3: MANIFOLD & LORA -->
  <section id="tab-manifold" class="panel">
    <div class="grid-2">
      <div class="card">
        <h2>
          <span>DNABERT-2 768-B PCA Manifold Uzayı</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button class="chip sm active" data-pca-color="gene">Gen</button>
            <button class="chip sm" data-pca-color="region">Bölge (CDS/UTR)</button>
            <button class="chip sm" data-pca-color="gc">GC%</button>
          </div>
        </h2>
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
          <div class="card-desc" id="pcaSubtitle" style="margin-bottom:0;"></div>
          <div style="display:flex;gap:5px;" id="pcaAxisBtns">
            <button class="chip sm active" data-pca-axes="pc1_pc2">PC1 vs PC2</button>
            <button class="chip sm" data-pca-axes="pc1_pc3">PC1 vs PC3</button>
            <button class="chip sm" data-pca-axes="pc2_pc3">PC2 vs PC3</button>
          </div>
        </div>
        <div class="legend-row" id="pcaLegend"></div>
        <svg id="pcaSvg" viewBox="0 0 600 365"></svg>
        <div class="tooltip-bar" id="pcaHoverInfo">Bir pencere noktasına gelin veya tıklayın (● CDS, ▲ 5' UTR, ■ 3' UTR).</div>
        <div id="tokenStatsWrap" style="margin-top:14px;"></div>
      </div>

      <div class="card">
        <h2>
          <span>Genler Arası Kosinüs Benzerlik Matrisi</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;" id="simModeBtns">
            <button class="chip sm active" data-sim-mode="cds">CDS (Mean)</button>
            <button class="chip sm" data-sim-mode="full">Tüm Transkript</button>
            <button class="chip sm" data-sim-mode="cds_max" style="display:none;">CDS (Max-Pool)</button>
          </div>
        </h2>
        <div class="card-desc">Hiyerarşik kümeleme sırasına göre dizilmiş DNABERT-2 768-boyutlu kosinüs benzerlikleri.</div>
        <div id="simMatrixWrap"></div>

        <div style="margin-top:18px;font-size:13.5px;font-weight:700;margin-bottom:6px;">Dondurulmuş Prob vs PEFT LoRA İnce Ayar (CDS vs UTR) &amp; Gen Ailesi Probu</div>
        <svg id="probeCompareSvg" viewBox="0 0 540 205"></svg>
        <div class="tooltip-bar" id="probeHoverInfo" style="margin-top:6px;">Çubukların üzerine gelerek Dondurulmuş Prob, PEFT LoRA ve Gen Ailesi Probu skorlarını karşılaştırın.</div>
        <div id="probeSummaryGrid" class="stat-grid" style="margin-top:10px;"></div>

        <div style="margin-top:16px;font-size:13px;font-weight:700;margin-bottom:6px;">PEFT LoRA Epoch Eğitim &amp; Doğrulama Dinamikleri</div>
        <svg id="loraSvg" viewBox="0 0 540 195"></svg>
        <div class="tooltip-bar" id="loraHoverInfo" style="margin-top:6px;">Epoch noktalarının üzerine gelerek eğitim/doğrulama kaybı ve F1/AUC gelişimini inceleyin.</div>
      </div>
    </div>
  </section>

  <!-- TAB 4: PAIRWISE ALIGNMENT -->
  <section id="tab-align" class="panel">
    <div class="chip-row" id="alnSelector"></div>
    <div id="alnEmptyState" class="empty-state" style="display:none;">Bu çalıştırmada çiftli dizi hizalama verisi üretilmedi.</div>
    <div class="grid-2" id="alnMainGrid">
      <div class="card">
        <h2 id="alnTitle">Çiftli Dizi Hizalama Özeti</h2>
        <div class="card-desc" id="alnSubtitle">BioPython PairwiseAligner (SNP, InDel, Ti/Tv, Jukes-Cantor, Kodon Etkisi) + DNABERT-2 Semantik Benzerliği</div>
        <div class="stat-grid" id="alnStatsGrid"></div>

        <div style="margin-top:14px;font-size:12.5px;font-weight:700;margin-bottom:6px;">Kayan Pencere Dizi Korunum Profili</div>
        <svg id="alnSlideSvg" viewBox="0 0 560 155"></svg>
        <div class="tooltip-bar" id="alnSlideHover" style="margin-top:5px;">Profil üzerine gelerek yerel özdeşlik oranını görün; tıklayarak hizalamada ilgili konuma gidin.</div>

        <div style="margin-top:14px;font-size:12.5px;font-weight:700;margin-bottom:6px;">Baz Bazında Renkli Hizalama Önizlemesi (<span class="snp">SNP</span> / <span class="gap">InDel</span>)</div>
        <div class="aln-box" id="alnSequenceView"></div>
        <div class="tooltip-bar" id="alnJumpInfo" style="margin-top:6px;">Sağdaki varyant tablosundan bir satıra tıklayarak hizalamadaki tam konumuna atlayın.</div>
      </div>

      <div class="card">
        <h2>
          <span>Biyofizik Karşılaştırması (Dizi 1 vs Dizi 2)</span>
        </h2>
        <div class="card-desc">İki dizinin erime sıcaklığı (Tm), GC%, moleküler ağırlık (MW), hidrojen bağı ve CpG O/E karşılaştırması.</div>
        <div id="alnBioCompare" style="overflow-x:auto;margin-bottom:16px;"></div>

        <div id="alnSnpMlmWrap" style="margin-bottom:16px;display:none;"></div>

        <h2>
          <span>Tespit Edilen Varyantlar &amp; Kodon Etkileri</span>
          <button class="chip sm" id="btnAlnShowAll" style="display:none;">Tümünü Göster</button>
        </h2>
        <div class="card-desc" id="alnVarDesc">Varyant satırına tıklayarak soldaki hizalama penceresinde tam konumuna atlayın.</div>
        <div style="max-height:420px;overflow-y:auto;">
          <table id="alnVarTable">
            <thead>
              <tr id="alnVarHeadRow"><th>Pozisyon</th><th>Değişim</th><th>Tür</th><th>Kodon / AA Etkisi</th></tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <section id="tab-method" class="panel">
    <div class="grid-2">
      <div class="card">
        <h2>Sızıntı Düzeltmesi: Rastgele Kat vs Gen Dışarıda-Bırakmalı CV</h2>
        <div class="card-desc">
          Kayan pencereler 128 bp / 40 bp adımla üretilir, yani komşu pencereler 88 bp örtüşür.
          Rastgele bölündüklerinde aynı transkriptin neredeyse aynı parçaları hem eğitimde hem
          testte yer alır. Aşağıdaki fark, bu sızıntının şişirdiği kadarıdır.
        </div>
        <div id="methodProbeEmpty" class="empty-state" style="display:none;">Bu çalıştırmada prob karşılaştırması üretilmedi.</div>
        <table id="methodProbeTable">
          <thead><tr><th>Metrik</th><th>Rastgele kat (sızıntılı)</th><th>Gen dışarıda-bırakmalı</th><th>Fark</th></tr></thead>
          <tbody id="methodProbeBody"></tbody>
        </table>
        <div class="tooltip-bar" id="methodProbeNote" style="margin-top:10px;"></div>
      </div>

      <div class="card">
        <h2>Varyant Skorlarının Ayrım Gücü</h2>
        <div class="card-desc">
          Her skorun, in-silico mutagenez taramasındaki patojenik (Missense/Nonsense) varyantları
          eşanlamlı olanlardan ayırma gücü. ROC-AUC = 0.5 şans düzeyidir.
        </div>
        <div id="methodDiscEmpty" class="empty-state" style="display:none;">Ayrım analizi için her iki sınıftan yeterli varyant yok.</div>
        <table id="methodDiscTable">
          <thead><tr><th>Metrik</th><th>Yön</th><th>ROC-AUC</th><th>n</th><th>Mann-Whitney p</th></tr></thead>
          <tbody id="methodDiscBody"></tbody>
        </table>
        <div class="tooltip-bar" id="methodDiscNote" style="margin-top:10px;"></div>
      </div>
    </div>

    <div class="card" style="margin-top:14px;">
      <h2>Bu Koşunun Bilinen Sınırları</h2>
      <div class="card-desc">Sonuçları okurken geçerli olan kısıtlar; gizlenmek yerine burada listelenir.</div>
      <ul id="methodLimits" style="margin:10px 0 0;padding-left:20px;line-height:1.75;font-size:13px;"></ul>
    </div>
  </section>
</div>

<script>
const DATA = __BIOPLATFORM_DATA_JSON__;

// --- Utility helpers ---
function isNum(v) { return typeof v === "number" && Number.isFinite(v); }
function fmt(v, d = 3) { return isNum(v) ? v.toFixed(d) : "—"; }
function fmtSigned(v, d = 3) { return isNum(v) ? `${v >= 0 ? "+" : ""}${v.toFixed(d)}` : "—"; }
function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

// --- Header & KPIs ---
const META = DATA.metadata || {};
document.getElementById("studyTitle").textContent = META.study_title || "Genomik & DNABERT-2 İnteraktif 3B Çalışma Ortamı";
document.getElementById("studySub").textContent = META.study_subtitle || "";

const pills = [
  `${META.gpu_name || "CPU"} (${META.cuda_available ? "CUDA" : "CPU"})`,
  `Model: ${(META.model_name || "DNABERT-2").split("/").pop()}`,
  `PyTorch ${META.torch_version || "-"}`,
  `Üretim: ${(META.generated_at || "").replace("T", " ")}`
];
document.getElementById("telemetryPills").innerHTML = pills.map((p, i) =>
  `<div class="pill">${i === 0 ? '<span class="dot"></span>' : ''}${esc(p)}</div>`
).join("");

const manifold = DATA.manifold || {};
const probe = manifold.linear_probe_cds_vs_utr || {};
const famProbe = manifold.linear_probe_gene_family || {};
const lora = DATA.lora_benchmark || {};
const ism = DATA.ism || null;
const ismSt = (ism && ism.stats) || {};
const variantsAll = DATA.clinical_variants || [];
const pathCount = variantsAll.filter(v => (v.category || "").includes("Patojenik")).length;
const ctrlCount = variantsAll.filter(v => (v.category || "").includes("Kontrol")).length;

const ismSub = ism
  ? `${ism.gene} (4×${(ism.positions || []).length} bp, p=${fmt(ismSt.mann_whitney_p, 4)})`
  : "Bu çalıştırmada atlandı";
const loraSub = (lora.status === "ok" && lora.test_metrics)
  ? `AUC=${fmt(lora.test_metrics.roc_auc, 3)} • %${lora.trainable_pct}${isNum(lora.peak_vram_mb) ? ` • ${Math.round(lora.peak_vram_mb)} MB` : ""}`
  : (lora.status || "Atlandı");

const kpis = [
  { l: "RefSeq Gen Paneli", v: DATA.genes.length, s: DATA.genes.map(g => g.symbol).join(" • ") || "Yok", c: "var(--cyan)" },
  { l: "Klinik Varyant (MLM)", v: variantsAll.length, s: variantsAll.length ? `${pathCount} Patojenik • ${ctrlCount} Kontrol` : "Panelde tanımlı varyant yok", c: "var(--coral)" },
  { l: "ISM Mutasyon Tarama", v: isNum(ismSt.n_variants) ? ismSt.n_variants : 0, s: ismSub, c: "var(--volt)" },
  { l: "DNABERT-2 Prob AUC", v: probe.status === "ok" ? fmt(probe.roc_auc, 3) : "—", s: probe.status === "ok" ? `CDS vs UTR (MCC=${fmt(probe.mcc, 3)})` : "Hesaplanmadı", c: "var(--emerald)" },
  { l: "PEFT LoRA Test F1", v: (lora.status === "ok" && lora.test_metrics) ? fmt(lora.test_metrics.macro_f1, 3) : "—", s: loraSub, c: "var(--violet)" }
];
document.getElementById("kpiGrid").innerHTML = kpis.map(k => `
  <div class="kpi">
    <div class="kpi-label">${esc(k.l)}</div>
    <div class="kpi-val" style="color:${k.c}">${esc(k.v)}</div>
    <div class="kpi-sub">${esc(k.s)}</div>
  </div>
`).join("");

// --- Tabs (with RAF pause when Tab 1 hidden) ---
let helixRafId = null;
function startHelixLoop() {
  if (helixRafId === null && document.getElementById("tab-helix").classList.contains("active")) {
    helixRafId = requestAnimationFrame(drawHelixFrame);
  }
}
function stopHelixLoop() {
  if (helixRafId !== null) {
    cancelAnimationFrame(helixRafId);
    helixRafId = null;
  }
}

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "tab-helix") startHelixLoop();
    else stopHelixLoop();
  });
});

// =========================================================================
// TAB 5: Method Validation — what the leakage fix cost and what the scores are worth
// =========================================================================
(function renderMethodValidation() {
  const METRIC_LABELS = { accuracy: "Accuracy", macro_f1: "Macro-F1", mcc: "MCC", roc_auc: "ROC-AUC" };
  const probe = manifold.linear_probe_cds_vs_utr || {};
  const leaky = probe.leaky_random_cv || {};
  const probeBody = document.getElementById("methodProbeBody");
  const probeNote = document.getElementById("methodProbeNote");

  if (probe.status === "ok" && leaky.status === "ok") {
    probeBody.innerHTML = Object.keys(METRIC_LABELS).map(k => {
      const lv = Number(leaky[k]);
      const hv = Number(probe[k]);
      const diff = hv - lv;
      const col = diff < -0.001 ? "var(--coral)" : (diff > 0.001 ? "var(--emerald)" : "var(--muted)");
      return `<tr>
        <td><b>${METRIC_LABELS[k]}</b></td>
        <td style="color:var(--coral);font-weight:700;">${lv.toFixed(3)}</td>
        <td style="color:var(--cyan);font-weight:700;">${hv.toFixed(3)}</td>
        <td style="color:${col};font-weight:700;">${diff >= 0 ? "+" : ""}${diff.toFixed(3)}</td>
      </tr>`;
    }).join("");
    probeNote.textContent =
      `Bölme stratejisi: ${probe.split_strategy || "bilinmiyor"} — ${probe.n_groups || "?"} gen, ` +
      `${probe.cv_folds || "?"} kat, ${probe.skipped_folds || 0} kat atlandı. ` +
      `Değerlendirilen pencere sayısı: ${probe.n_samples || "?"}.`;
  } else {
    document.getElementById("methodProbeTable").style.display = "none";
    document.getElementById("methodProbeEmpty").style.display = "";
    probeNote.textContent = "";
  }

  const disc = DATA.variant_discrimination || {};
  const ranked = disc.metrics_ranked || [];
  const discBody = document.getElementById("methodDiscBody");
  const discNote = document.getElementById("methodDiscNote");

  if (disc.status === "ok" && ranked.length) {
    discBody.innerHTML = ranked.map(name => {
      const m = disc.metrics[name];
      const auc = Number(m.roc_auc);
      const col = auc >= 0.6 ? "var(--emerald)" : (auc >= 0.5 ? "var(--amber)" : "var(--coral)");
      const dir = m.direction === "higher_is_pathogenic" ? "yüksek = patojenik" : "düşük = patojenik";
      const pv = m.mann_whitney_p;
      const pTxt = (pv === null || pv === undefined) ? "n/a" : (pv < 0.001 ? pv.toExponential(1) : Number(pv).toFixed(3));
      const nTxt = (m.n_positive === null || m.n_positive === undefined || m.n_negative === null || m.n_negative === undefined)
        ? "n/a"
        : `${m.n_positive + m.n_negative} <span style="color:var(--muted);">(${m.n_positive}/${m.n_negative})</span>`;
      return `<tr>
        <td><code>${name}</code></td>
        <td style="color:var(--muted);">${dir}</td>
        <td style="color:${col};font-weight:700;">${auc.toFixed(3)}</td>
        <td>${nTxt}</td>
        <td style="color:${pv !== null && pv !== undefined && pv < 0.05 ? "var(--emerald)" : "var(--muted)"};">${pTxt}</td>
      </tr>`;
    }).join("");
    const best = disc.metrics[ranked[0]];
    discNote.textContent =
      `Kaynak: ISM taraması (${disc.n_records} varyant üretildi). Her skor yalnızca tanımlı olduğu ` +
      `varyantlar üzerinde ölçülür — ΔPLL ailesi MLM çekirdek penceresiyle sınırlıdır — bu yüzden ` +
      `n sütunu satırdan satıra değişir (patojenik/eşanlamlı). ` +
      `En iyi skor: ${ranked[0]} (ROC-AUC=${Number(best.roc_auc).toFixed(3)}).`;
  } else {
    document.getElementById("methodDiscTable").style.display = "none";
    document.getElementById("methodDiscEmpty").style.display = "";
    discNote.textContent = "";
  }

  const limits = [];
  if (probe.n_groups) {
    limits.push(`Panel <b>${probe.n_groups}</b> genden oluşur; gen dışarıda-bırakmalı çapraz doğrulamanın istatistiksel gücü bu sayıyla sınırlıdır.`);
  }
  if (probe.skipped_folds) {
    limits.push(`<b>${probe.skipped_folds}</b> kat, eğitim ya da test tarafında tek sınıf kaldığı için atlandı.`);
  }
  if (lora && lora.test_genes && lora.test_genes.length) {
    limits.push(`LoRA bölmesi gen-ayrıktır: test = <code>${lora.test_genes.join(", ")}</code>, doğrulama = <code>${(lora.val_genes || []).join(", ") || "yok"}</code>. Doğrulama kümesi küçüktür.`);
  }
  const clin = disc.clinical || {};
  if (clin.status && clin.status !== "ok") {
    limits.push(`Klinik varyant paneli için ayrım istatistiği hesaplanamadı (<code>${clin.status}</code>): eşanlamlı kontrol sayısı sınıf başına 3'ün altında.`);
  }
  if (disc.status === "ok" && ranked.length) {
    limits.push(`En güçlü skor bile ROC-AUC=${Number(disc.metrics[ranked[0]].roc_auc).toFixed(3)} düzeyindedir; bu bir sıfır-atış temel çizgisidir, klinik karar desteği değildir.`);
  }
  if (!limits.length) limits.push("Bu çalıştırma için kayıtlı bir sınırlama bulunamadı.");
  document.getElementById("methodLimits").innerHTML = limits.map(l => `<li>${l}</li>`).join("");
})();

// =========================================================================
// TAB 1: Interactive 3D Helix (Window Slider, Click-to-Pin, Reset, Codons)
//        + Gene Architecture (Exon Markers) + Dual GC% & CpG O/E Profile
// =========================================================================
let currentGene = DATA.genes.find(g => g.symbol === "HBB") || DATA.genes[0] || null;
let helixWinStart = 0; // 0-based CDS offset (step 3)
const HELIX_WIN_LEN = 36;
let pinnedBasePos = null; // 1-based CDS position
let showProfileGc = true;
let showProfileCpg = true;
let showProfileEnt = false;

function getGeneCds(g) {
  if (!g) return "";
  return g.cds_sequence || g.cds_preview || "";
}
function getGeneProtein(g) {
  if (!g) return "";
  return g.protein_sequence || g.protein_preview || "";
}
function getGeneHotspotPositions(g) {
  const map = {};
  if (!g) return map;
  variantsAll.forEach(v => {
    if (v.gene === g.symbol && isNum(v.cds_pos_1based)) {
      map[v.cds_pos_1based] = v;
    }
  });
  return map;
}

const geneSel = document.getElementById("geneSelector");
DATA.genes.forEach(g => {
  const b = document.createElement("button");
  b.className = "chip" + (currentGene && g.symbol === currentGene.symbol ? " active" : "");
  b.innerHTML = `<span style="color:${g.color}">●</span> ${esc(g.symbol)} <span style="opacity:0.65;font-weight:400">(${esc(g.accession)})</span>`;
  b.onclick = () => {
    currentGene = g;
    helixWinStart = 0;
    pinnedBasePos = null;
    updatePinUi();
    geneSel.querySelectorAll(".chip").forEach(c => c.classList.remove("active"));
    b.classList.add("active");
    renderGeneInfo();
  };
  geneSel.appendChild(b);
});

const helixSlider = document.getElementById("helixSlider");
function setHelixWindowStart(newStart) {
  if (!currentGene) return;
  const cds = getGeneCds(currentGene);
  const maxStart = Math.max(0, cds.length - HELIX_WIN_LEN);
  const clamped = Math.max(0, Math.min(maxStart, Math.floor(newStart / 3) * 3));
  helixWinStart = clamped;
  helixSlider.max = String(maxStart);
  helixSlider.value = String(clamped);
  const endBp = Math.min(cds.length, clamped + HELIX_WIN_LEN);
  const c1 = Math.floor(clamped / 3) + 1;
  const c2 = Math.ceil(endBp / 3);
  document.getElementById("helixWindowLabel").textContent = `bp ${clamped + 1}–${endBp} (Kodon ${c1}–${c2})`;
  document.getElementById("helixMeta").textContent = `${currentGene.symbol} CDS bp ${clamped + 1}–${endBp} / ${cds.length}`;
  renderCodonViewer();
}

helixSlider.addEventListener("input", () => setHelixWindowStart(Number(helixSlider.value)));
document.getElementById("btnWinPrev").onclick = () => setHelixWindowStart(helixWinStart - 12);
document.getElementById("btnWinNext").onclick = () => setHelixWindowStart(helixWinStart + 12);

function updatePinUi() {
  document.getElementById("btnClearPin").style.display = pinnedBasePos !== null ? "inline-block" : "none";
}
document.getElementById("btnClearPin").onclick = () => {
  pinnedBasePos = null;
  updatePinUi();
  document.getElementById("helixHoverInfo").textContent = "Sabitleme kaldırıldı. Baz çifti üzerine gelin veya tıklayarak sabitleyin.";
  renderCodonViewer();
};

function renderCodonViewer() {
  const viewer = document.getElementById("codonViewer");
  if (!currentGene) { viewer.innerHTML = ""; return; }
  const cds = getGeneCds(currentGene);
  const prot = getGeneProtein(currentGene);
  const hotspots = getGeneHotspotPositions(currentGene);
  const nCodons = Math.floor(cds.length / 3);
  const winEnd = helixWinStart + HELIX_WIN_LEN;
  document.getElementById("codonViewerMeta").textContent = `${nCodons} kodon (${prot.length} aa)`;

  let html = "";
  for (let ci = 0; ci < nCodons; ci++) {
    const bp0 = ci * 3;
    const cod = cds.slice(bp0, bp0 + 3);
    const aa = prot[ci] || (["TAA", "TAG", "TGA"].includes(cod) ? "*" : "?");
    const inWin = (bp0 >= helixWinStart && bp0 < winEnd);
    const hotVar = hotspots[bp0 + 1] || hotspots[bp0 + 2] || hotspots[bp0 + 3];
    const isPinned = pinnedBasePos !== null && Math.floor((pinnedBasePos - 1) / 3) === ci;
    const cls = ["codon-tile", inWin ? "in-win" : "", hotVar ? "hotspot" : "", isPinned ? "pinned" : ""].filter(Boolean).join(" ");
    const tip = hotVar ? `${hotVar.label} (${hotVar.hgvs_c})` : `Kodon ${ci + 1}: ${cod} (${aa}) • CDS bp ${bp0 + 1}–${bp0 + 3}`;
    html += `<div class="${cls}" data-bp="${bp0}" data-pos="${hotVar ? hotVar.cds_pos_1based : (bp0 + 1)}" title="${esc(tip)}"><span class="c-num">#${ci + 1}</span><span class="c-seq">${cod}</span> <span class="c-aa">${aa}</span></div>`;
  }
  viewer.innerHTML = html || `<span style="color:var(--muted)">CDS dizisi bulunamadı.</span>`;
  viewer.querySelectorAll(".codon-tile").forEach(tile => {
    tile.onclick = () => {
      const bp0 = Number(tile.dataset.bp);
      const targetPos = Number(tile.dataset.pos);
      const centered = Math.max(0, bp0 - Math.floor(HELIX_WIN_LEN / 2));
      pinnedBasePos = targetPos;
      updatePinUi();
      setHelixWindowStart(centered);
      showPinnedHelixInfo(targetPos);
    };
  });
}

function describeBasePair(pos1) {
  if (!currentGene) return "";
  const cds = getGeneCds(currentGene);
  const idx = pos1 - 1;
  if (idx < 0 || idx >= cds.length) return "";
  const base = cds[idx];
  const comp = COMP[base] || "N";
  const isGC = (base === "G" || base === "C");
  const codonIdx = Math.floor(idx / 3);
  const codonNum = codonIdx + 1;
  const codonSeq = cds.slice(codonIdx * 3, codonIdx * 3 + 3);
  const prot = getGeneProtein(currentGene);
  const aa = prot[codonIdx] || (["TAA", "TAG", "TGA"].includes(codonSeq) ? "*" : "?");
  const hBonds = isGC ? "3 H-bağı (G≡C)" : "2 H-bağı (A=T)";
  let ismTxt = "";
  if (ism && ism.gene === currentGene.symbol && Array.isArray(ism.positions)) {
    const ismIdx = ism.positions.indexOf(pos1);
    if (ismIdx >= 0 && isNum(ism.pos_mean_l2[ismIdx])) {
      ismTxt = ` | ISM Ort L2: ${ism.pos_mean_l2[ismIdx].toFixed(4)}`;
    }
  }
  const hotMap = getGeneHotspotPositions(currentGene);
  const hotV = hotMap[pos1];
  const hotTxt = hotV ? ` ★ ${hotV.label} (${hotV.hgvs_c})` : ((currentGene.symbol === "HBB" && pos1 >= 19 && pos1 <= 21) ? " ★ HBB Kodon 7 (HbS/HbC)" : "");
  return `${currentGene.symbol} CDS #${pos1} (Kodon ${codonNum}: ${codonSeq} → ${aa}) | ${base}-${comp} (${hBonds})${ismTxt}${hotTxt}`;
}

function showPinnedHelixInfo(pos1) {
  document.getElementById("helixHoverInfo").innerHTML =
    `<span><b>[SABİTLENDİ]</b> ${esc(describeBasePair(pos1))}</span>`;
}

function renderGcProfileSvg() {
  if (!currentGene) return;
  const g = currentGene;
  const prof = g.profiles || {};
  const xs = prof.x_pct || [];
  const xBps = prof.x_bp || [];
  const gcs = prof.gc_pct || [];
  const cpgs = prof.cpg_oe || [];
  const ents = prof.entropy_1mer || [];
  const svg = document.getElementById("gcProfileSvg");

  const hasEnt = Array.isArray(ents) && ents.length === xs.length && ents.length > 0;
  document.getElementById("btnToggleEnt").style.display = hasEnt ? "inline-block" : "none";
  if (!hasEnt) showProfileEnt = false;

  if (!xs.length) {
    svg.innerHTML = `<text x="280" y="100" fill="#94A3B8" text-anchor="middle" font-size="12">Kayan pencere profil verisi bulunamadı.</text>`;
    return;
  }

  const W = 560, H = 205, padL = 40, padR = 44, padT = 18, padB = 30;
  const xMap = x => padL + (x / 100) * (W - padL - padR);
  const gcMin = Math.min(20, Math.floor(Math.min(...gcs) / 10) * 10);
  const gcMax = Math.max(90, Math.ceil(Math.max(...gcs) / 10) * 10);
  const yGc = v => H - padB - ((v - gcMin) / Math.max(gcMax - gcMin, 1)) * (H - padT - padB);

  const cpgMax = Math.max(1.2, Math.ceil((Math.max(...cpgs, 0.7) + 0.15) * 5) / 5);
  const yCpg = v => H - padB - (Math.max(0, v) / cpgMax) * (H - padT - padB);
  const yEnt = v => H - padB - (Math.max(0, Math.min(2.0, v)) / 2.0) * (H - padT - padB);

  const y50 = yGc(50);
  const yIsland = yCpg(0.60);

  let inner = `<rect x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="#0B1120" stroke="#1F2D46" rx="6"/>`;
  // Reference lines
  if (showProfileGc) {
    inner += `<line x1="${padL}" y1="${y50.toFixed(1)}" x2="${W - padR}" y2="${y50.toFixed(1)}" stroke="#64748B" stroke-dasharray="4 4" stroke-width="1"/>`;
    const ptsGc = xs.map((x, i) => `${xMap(x).toFixed(1)},${yGc(gcs[i]).toFixed(1)}`).join(" ");
    const areaGc = `${xMap(xs[0]).toFixed(1)},${H - padB} ${ptsGc} ${xMap(xs[xs.length - 1]).toFixed(1)},${H - padB}`;
    inner += `<polygon points="${areaGc}" fill="${g.color}" fill-opacity="0.16"/>`;
    inner += `<polyline points="${ptsGc}" fill="none" stroke="${g.color}" stroke-width="2.2"/>`;
  }
  if (showProfileCpg && cpgs.length === xs.length) {
    inner += `<line x1="${padL}" y1="${yIsland.toFixed(1)}" x2="${W - padR}" y2="${yIsland.toFixed(1)}" stroke="#D2FF00" stroke-dasharray="3 3" stroke-width="1" opacity="0.55"/>`;
    inner += `<text x="${W - padR - 4}" y="${(yIsland - 4).toFixed(1)}" fill="#D2FF00" font-size="9" text-anchor="end" opacity="0.85">CpG Adası (0.60)</text>`;
    const ptsCpg = xs.map((x, i) => `${xMap(x).toFixed(1)},${yCpg(cpgs[i]).toFixed(1)}`).join(" ");
    inner += `<polyline points="${ptsCpg}" fill="none" stroke="#D2FF00" stroke-width="1.9" stroke-linejoin="round"/>`;
  }
  if (showProfileEnt && hasEnt) {
    const ptsEnt = xs.map((x, i) => `${xMap(x).toFixed(1)},${yEnt(ents[i]).toFixed(1)}`).join(" ");
    inner += `<polyline points="${ptsEnt}" fill="none" stroke="#A78BFA" stroke-width="1.6" stroke-dasharray="5 2"/>`;
  }

  // Left axis (GC%)
  inner += `<text x="${padL - 5}" y="${(padT + 6).toFixed(1)}" fill="${g.color}" font-size="9.5" text-anchor="end">${gcMax}%</text>`;
  inner += `<text x="${padL - 5}" y="${(y50 + 3).toFixed(1)}" fill="#94A3B8" font-size="9.5" text-anchor="end">50%</text>`;
  inner += `<text x="${padL - 5}" y="${(H - padB).toFixed(1)}" fill="#94A3B8" font-size="9.5" text-anchor="end">${gcMin}%</text>`;
  // Right axis (CpG O/E)
  inner += `<text x="${W - padR + 5}" y="${(padT + 6).toFixed(1)}" fill="#D2FF00" font-size="9.5" text-anchor="start">${cpgMax.toFixed(1)}</text>`;
  inner += `<text x="${W - padR + 5}" y="${(yIsland + 3).toFixed(1)}" fill="#D2FF00" font-size="9.5" text-anchor="start">0.60</text>`;
  inner += `<text x="${W - padR + 5}" y="${(H - padB).toFixed(1)}" fill="#94A3B8" font-size="9.5" text-anchor="start">0.0</text>`;
  // Axis labels
  inner += `<text x="${W / 2}" y="${H - 7}" fill="#94A3B8" font-size="10" text-anchor="middle">Normalize Transkript Pozisyonu (%) • Pencere: ${prof.window_bp || 120} bp</text>`;
  // Crosshair & markers (updated on mousemove)
  inner += `<line id="gcCrosshair" x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#FFFFFF" stroke-width="1" stroke-dasharray="3 2" opacity="0"/>`;
  inner += `<circle id="gcDotGc" cx="0" cy="0" r="4" fill="${g.color}" stroke="#FFF" stroke-width="1.2" opacity="0"/>`;
  inner += `<circle id="gcDotCpg" cx="0" cy="0" r="4" fill="#D2FF00" stroke="#070B13" stroke-width="1.2" opacity="0"/>`;
  inner += `<rect id="gcHitOverlay" x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="transparent" style="cursor:crosshair"/>`;

  svg.innerHTML = inner;

  const hit = document.getElementById("gcHitOverlay");
  const cross = document.getElementById("gcCrosshair");
  const dotGc = document.getElementById("gcDotGc");
  const dotCpg = document.getElementById("gcDotCpg");
  const reg = g.regions;

  hit.addEventListener("mousemove", e => {
    const rect = svg.getBoundingClientRect();
    const svgX = ((e.clientX - rect.left) / rect.width) * W;
    const pct = Math.max(0, Math.min(100, ((svgX - padL) / (W - padL - padR)) * 100));
    let bestI = 0, bestD = Infinity;
    for (let i = 0; i < xs.length; i++) {
      const d = Math.abs(xs[i] - pct);
      if (d < bestD) { bestD = d; bestI = i; }
    }
    const cx = xMap(xs[bestI]);
    cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("opacity", "0.7");
    if (showProfileGc) {
      dotGc.setAttribute("cx", cx); dotGc.setAttribute("cy", yGc(gcs[bestI])); dotGc.setAttribute("opacity", "1");
    } else { dotGc.setAttribute("opacity", "0"); }
    if (showProfileCpg && cpgs.length === xs.length) {
      dotCpg.setAttribute("cx", cx); dotCpg.setAttribute("cy", yCpg(cpgs[bestI])); dotCpg.setAttribute("opacity", "1");
    } else { dotCpg.setAttribute("opacity", "0"); }

    const bp = xBps[bestI] != null ? xBps[bestI] : Math.round((xs[bestI] / 100) * g.biophysics.length);
    const regionLbl = bp < reg.cds.start ? "5' UTR" : (bp < reg.cds.end ? "CDS" : "3' UTR");
    const cpgVal = cpgs[bestI];
    const islandTag = isNum(cpgVal) && cpgVal >= 0.60 ? " [CpG-Zengin]" : "";
    const entTxt = hasEnt ? ` | 1-mer Entropi: ${fmt(ents[bestI], 3)} bit` : "";
    document.getElementById("gcHoverInfo").textContent =
      `${g.symbol} @ ${bp} bp (%${xs[bestI].toFixed(1)}, ${regionLbl}) | Yerel GC: %${fmt(gcs[bestI], 1)} | CpG O/E: ${fmt(cpgVal, 3)}${islandTag}${entTxt}`;
  });
  hit.addEventListener("mouseleave", () => {
    cross.setAttribute("opacity", "0"); dotGc.setAttribute("opacity", "0"); dotCpg.setAttribute("opacity", "0");
  });
}

document.getElementById("btnToggleGc").onclick = function() {
  showProfileGc = !showProfileGc; this.classList.toggle("active", showProfileGc); renderGcProfileSvg();
};
document.getElementById("btnToggleCpg").onclick = function() {
  showProfileCpg = !showProfileCpg; this.classList.toggle("active", showProfileCpg); renderGcProfileSvg();
};
document.getElementById("btnToggleEnt").onclick = function() {
  showProfileEnt = !showProfileEnt; this.classList.toggle("active", showProfileEnt); renderGcProfileSvg();
};

function renderGeneInfo() {
  if (!currentGene) return;
  const g = currentGene;
  const b = g.biophysics;
  const reg = g.regions;
  document.getElementById("geneCardTitle").innerHTML = `<span style="color:${g.color}">${esc(g.symbol)}</span> — ${esc(g.accession)} (${esc(g.chromosome)})`;
  document.getElementById("geneCardRole").textContent = `${g.family} • ${g.role}${g.annotation_source ? ` [${g.annotation_source}]` : ""}`;
  document.getElementById("exonCountLabel").textContent = `${g.exon_count} ekzon`;

  const tot = Math.max(b.length, 1);
  const w5 = (reg.utr5.length / tot * 100);
  const wc = (reg.cds.length / tot * 100);
  const w3 = (reg.utr3.length / tot * 100);
  const exons = g.exons || [];

  // Render UTR/CDS segments + exon junction tick marks
  const tickHtml = exons.slice(0, -1).map(ex => {
    const leftPct = Math.max(0, Math.min(100, (ex.end / tot) * 100));
    return `<div class="exon-tick" style="left:${leftPct.toFixed(2)}%"></div>`;
  }).join("");

  document.getElementById("geneTrackBar").innerHTML = `
    <div class="track-seg" data-reg="utr5" style="width:${w5.toFixed(2)}%;background:#475569;">${w5 > 9 ? "5'UTR" : ""}</div>
    <div class="track-seg" data-reg="cds" style="width:${wc.toFixed(2)}%;background:${g.color};color:#070B13;">CDS (${reg.cds.length} bp)</div>
    <div class="track-seg" data-reg="utr3" style="width:${w3.toFixed(2)}%;background:#334155;">${w3 > 11 ? "3'UTR (" + reg.utr3.length + ")" : ""}</div>
    ${tickHtml}
  `;

  // Render interactive exon blocks bar underneath
  const exonStrip = document.getElementById("geneExonStrip");
  if (exons.length > 0) {
    exonStrip.style.display = "block";
    exonStrip.innerHTML = exons.map(ex => {
      const leftPct = (ex.start / tot) * 100;
      const widthPct = Math.max(0.8, (ex.length / tot) * 100);
      return `<div class="exon-block" data-exidx="${ex.index}" style="left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%;" title="Ekzon ${ex.index}: ${ex.start + 1}–${ex.end} bp (${ex.length} bp)">${widthPct > 6 ? "E" + ex.index : ""}</div>`;
    }).join("");
    exonStrip.querySelectorAll(".exon-block").forEach(el => {
      el.onmouseenter = () => {
        const ex = exons.find(x => String(x.index) === el.dataset.exidx);
        if (ex) {
          document.getElementById("trackHoverInfo").textContent =
            `${g.symbol} Ekzon ${ex.index}/${exons.length}: ${ex.start + 1}–${ex.end} bp (Uzunluk: ${ex.length} bp, Transkriptin %${((ex.length / tot) * 100).toFixed(1)}'i)`;
        }
      };
    });
  } else {
    exonStrip.style.display = "none";
  }

  document.querySelectorAll("#geneTrackBar .track-seg").forEach(seg => {
    seg.onmouseenter = () => {
      const rKey = seg.dataset.reg;
      const rObj = reg[rKey];
      const lbl = rKey === "utr5" ? "5' UTR" : (rKey === "cds" ? "CDS (Kodlayan Bölge)" : "3' UTR");
      document.getElementById("trackHoverInfo").textContent =
        `${g.symbol} ${lbl}: ${rObj.start + 1}–${rObj.end} bp (${rObj.length} bp, %${((rObj.length / tot) * 100).toFixed(1)}) | GC: %${fmt(rObj.gc_pct, 1)} | CpG O/E: ${fmt(rObj.cpg_oe, 3)}`;
    };
  });

  const tokInfo = (manifold.token_stats || {})[g.symbol];
  const stats = [
    ["Uzunluk", `${b.length.toLocaleString()} bp`],
    ["Protein / Ekzon", `${g.protein_length} aa • ${g.exon_count} ekzon`],
    ["GC% / CDS / GC3%", `%${fmt(b.gc_pct, 1)} / %${fmt(g.cds_biophysics.gc_pct, 1)} / %${fmt(g.codon_usage.gc3_pct, 1)}`],
    ["Tm-NN indeksi / 40bp oligo Tm / MW", `${fmt(b.tm_c, 1)} °C • ${fmt(b.tm_nn_40bp, 1)} °C • ${fmt(b.mw_kda, 0)} kDa`],
    ["CpG O/E / Entropi", `${fmt(b.cpg_oe, 3)} • ${fmt(b.entropy_3mer, 2)} bit`],
    tokInfo
      ? ["H-Bağı / BPE Token", `${b.h_bonds.toLocaleString()} • ${tokInfo.cds_tokens} CDS tok`]
      : ["Hidrojen Bağı", `${b.h_bonds.toLocaleString()} (${fmt(b.h_bonds_per_bp, 2)}/bp)`]
  ];
  document.getElementById("geneStatsGrid").innerHTML = stats.map(([l, v]) =>
    `<div class="stat-box"><div class="l">${esc(l)}</div><div class="v">${esc(v)}</div></div>`
  ).join("");

  // Quick-jump hotspot chips for this gene
  const hotVars = variantsAll.filter(v => v.gene === g.symbol);
  const hotRow = document.getElementById("helixHotspots");
  if (hotVars.length) {
    hotRow.innerHTML = `<span style="font-size:11px;color:var(--muted);">Sıcak Noktaya Atla:</span>` + hotVars.map(v =>
      `<button class="chip sm volt" data-jump-pos="${v.cds_pos_1based}" title="${esc(v.clinical_note)}">★ ${esc(v.label.split("(")[0].trim())} (${esc(v.hgvs_c)})</button>`
    ).join("");
    hotRow.querySelectorAll("[data-jump-pos]").forEach(btn => {
      btn.onclick = () => {
        const pos1 = Number(btn.dataset.jumpPos);
        const targetStart = Math.max(0, (pos1 - 1) - Math.floor(HELIX_WIN_LEN / 2));
        pinnedBasePos = pos1;
        updatePinUi();
        setHelixWindowStart(targetStart);
        showPinnedHelixInfo(pos1);
      };
    });
  } else {
    hotRow.innerHTML = "";
  }

  setHelixWindowStart(helixWinStart);
  renderGcProfileSvg();
}

// 3D Interactive Canvas DNA Helix
const canvas = document.getElementById("helixCanvas");
const ctx = canvas.getContext("2d");
let rotY = 0.4, rotX = 0.16, zoom = 1.0, autoSpin = true;
let dragging = false, dragDist = 0, lastX = 0, lastY = 0, mouseX = -999, mouseY = -999;
let hitTargets = [];
const COMP = { A: "T", T: "A", G: "C", C: "G" };

document.getElementById("btnAutoSpin").onclick = function() {
  autoSpin = !autoSpin;
  this.classList.toggle("active", autoSpin);
  this.textContent = `Otomatik Dönüş: ${autoSpin ? "Açık" : "Kapalı"}`;
};
document.getElementById("btnResetCam").onclick = () => {
  rotY = 0.4; rotX = 0.16; zoom = 1.0;
};

canvas.addEventListener("mousedown", e => {
  dragging = true; dragDist = 0; lastX = e.clientX; lastY = e.clientY;
});
window.addEventListener("mouseup", () => { dragging = false; });
window.addEventListener("mousemove", e => {
  const rect = canvas.getBoundingClientRect();
  mouseX = e.clientX - rect.left;
  mouseY = e.clientY - rect.top;
  if (dragging) {
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    dragDist += Math.hypot(dx, dy);
    rotY += dx * 0.01;
    rotX = Math.max(-0.65, Math.min(0.65, rotX + dy * 0.008));
    lastX = e.clientX; lastY = e.clientY;
  }
});
canvas.addEventListener("click", e => {
  if (dragDist > 5) return; // Ignore drag release
  const rect = canvas.getBoundingClientRect();
  const cx = e.clientX - rect.left;
  const cy = e.clientY - rect.top;
  let best = null, bestD = 22;
  for (const t of hitTargets) {
    const d = Math.hypot(cx - t.mx, cy - t.my);
    if (d < bestD) { bestD = d; best = t; }
  }
  if (best) {
    pinnedBasePos = (pinnedBasePos === best.pos) ? null : best.pos;
    updatePinUi();
    if (pinnedBasePos !== null) showPinnedHelixInfo(pinnedBasePos);
    else document.getElementById("helixHoverInfo").textContent = "Sabitleme kaldırıldı. Baz çifti üzerine gelin veya tıklayın.";
    renderCodonViewer();
  } else if (pinnedBasePos !== null) {
    pinnedBasePos = null;
    updatePinUi();
    renderCodonViewer();
  }
});
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  zoom = Math.max(0.65, Math.min(1.75, zoom - e.deltaY * 0.0008));
}, { passive: false });

function project3D(x, y, z, w, h) {
  const x1 = x * Math.cos(rotY) - z * Math.sin(rotY);
  const z1 = x * Math.sin(rotY) + z * Math.cos(rotY);
  const y2 = y * Math.cos(rotX) - z1 * Math.sin(rotX);
  const z2 = y * Math.sin(rotX) + z1 * Math.cos(rotX);
  const fov = 560 * zoom;
  const dist = 420;
  const scale = fov / (dist + z2);
  return { sx: w / 2 + x1 * scale, sy: h / 2 + y2 * scale, z: z2, scale };
}

function drawHelixFrame() {
  helixRafId = null;
  if (!document.getElementById("tab-helix").classList.contains("active")) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || 600;
  const h = canvas.clientHeight || 410;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  if (autoSpin && !dragging) rotY += 0.01;

  const fullCds = getGeneCds(currentGene) || "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGA";
  const seq = fullCds.slice(helixWinStart, helixWinStart + HELIX_WIN_LEN);
  const N = seq.length;
  hitTargets = [];

  if (N < 2) {
    ctx.fillStyle = "#94A3B8";
    ctx.font = "13px 'Segoe UI', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("3B sarmal için yeterli CDS dizisi yok.", w / 2, h / 2);
    helixRafId = requestAnimationFrame(drawHelixFrame);
    return;
  }

  const hotMap = getGeneHotspotPositions(currentGene);
  const R = 74;
  const Hspan = 316;
  const s1Pts = [], s2Pts = [];
  const drawItems = [];

  for (let i = 0; i < N; i++) {
    const t = i / (N - 1);
    const y = (t - 0.5) * Hspan;
    const ang = t * Math.PI * 3.8;
    const p1 = project3D(Math.cos(ang) * R, y, Math.sin(ang) * R, w, h);
    const p2 = project3D(Math.cos(ang + Math.PI) * R, y, Math.sin(ang + Math.PI) * R, w, h);
    s1Pts.push(p1); s2Pts.push(p2);

    const pos1 = helixWinStart + i + 1;
    const base = seq[i];
    const comp = COMP[base] || "N";
    const isGC = (base === "G" || base === "C");
    const isHotspot = Boolean(hotMap[pos1]) || (currentGene && currentGene.symbol === "HBB" && pos1 >= 19 && pos1 <= 21);
    const isPinned = (pinnedBasePos === pos1);
    const zAvg = (p1.z + p2.z) * 0.5;
    drawItems.push({ type: "rung", z: zAvg, p1, p2, base, comp, isGC, isHotspot, isPinned, pos: pos1 });
  }

  const strandColor = currentGene ? currentGene.color : "#00E5FF";
  for (let i = 0; i < N - 1; i++) {
    drawItems.push({ type: "seg", z: (s1Pts[i].z + s1Pts[i + 1].z) * 0.5, a: s1Pts[i], b: s1Pts[i + 1], col: strandColor });
    drawItems.push({ type: "seg", z: (s2Pts[i].z + s2Pts[i + 1].z) * 0.5, a: s2Pts[i], b: s2Pts[i + 1], col: "#CBD5E1" });
  }

  drawItems.sort((u, v) => v.z - u.z);
  let hovered = null, bestDist = 18;

  for (const it of drawItems) {
    const depthAlpha = Math.max(0.25, Math.min(1.0, 0.72 - it.z / 260));
    if (it.type === "seg") {
      ctx.beginPath();
      ctx.moveTo(it.a.sx, it.a.sy);
      ctx.lineTo(it.b.sx, it.b.sy);
      ctx.strokeStyle = it.col;
      ctx.globalAlpha = depthAlpha;
      ctx.lineWidth = Math.max(2, 4.2 * it.a.scale);
      ctx.lineCap = "round";
      ctx.stroke();
    } else {
      const col = it.isPinned ? "#FFFFFF" : (it.isHotspot ? "#D2FF00" : (it.isGC ? "#00E5FF" : "#FB7185"));
      ctx.beginPath();
      ctx.moveTo(it.p1.sx, it.p1.sy);
      ctx.lineTo(it.p2.sx, it.p2.sy);
      ctx.strokeStyle = col;
      ctx.globalAlpha = (it.isHotspot || it.isPinned) ? 1.0 : depthAlpha * 0.85;
      ctx.lineWidth = it.isPinned ? 4.4 : (it.isHotspot ? 3.4 : (it.isGC ? 2.4 : 1.8));
      ctx.stroke();

      for (const p of [it.p1, it.p2]) {
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, (it.isPinned ? 6.4 : (it.isHotspot ? 5.4 : 4.0)) * p.scale, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.globalAlpha = Math.min(1, depthAlpha + 0.18);
        ctx.fill();
        if (it.isPinned) {
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, 10.0 * p.scale, 0, Math.PI * 2);
          ctx.strokeStyle = "#00E5FF";
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
      }

      const mx = (it.p1.sx + it.p2.sx) * 0.5;
      const my = (it.p1.sy + it.p2.sy) * 0.5;
      hitTargets.push({ mx, my, pos: it.pos });
      const d = Math.hypot(mouseX - mx, mouseY - my);
      if (d < bestDist) { bestDist = d; hovered = it; }
    }
  }
  ctx.globalAlpha = 1;

  if (hovered && pinnedBasePos === null) {
    document.getElementById("helixHoverInfo").textContent = describeBasePair(hovered.pos);
  } else if (pinnedBasePos !== null) {
    const pinnedItem = drawItems.find(d => d.type === "rung" && d.isPinned);
    if (pinnedItem) {
      const mx = (pinnedItem.p1.sx + pinnedItem.p2.sx) * 0.5;
      const my = (pinnedItem.p1.sy + pinnedItem.p2.sy) * 0.5;
      ctx.fillStyle = "rgba(7,11,19,0.88)";
      ctx.strokeStyle = "#D2FF00";
      ctx.lineWidth = 1.2;
      const tag = `#${pinnedItem.pos} ${pinnedItem.base}-${pinnedItem.comp}`;
      ctx.font = "bold 11px ui-monospace, Consolas, monospace";
      const tw = ctx.measureText(tag).width + 12;
      ctx.fillRect(mx - tw / 2, my - 24, tw, 18);
      ctx.strokeRect(mx - tw / 2, my - 24, tw, 18);
      ctx.fillStyle = "#D2FF00";
      ctx.textAlign = "center";
      ctx.fillText(tag, mx, my - 11);
    }
  }

  helixRafId = requestAnimationFrame(drawHelixFrame);
}

renderGeneInfo();
startHelixLoop();

// =========================================================================
// TAB 2: Clinical Variants (Search, Sort, Filter-Sync, BPE Warning) + ISM
// =========================================================================
let activeCategory = "ALL";
let varSearchTerm = "";
let varSortMode = "default";
let selectedVar = variantsAll[0] || null;

// Populate category counts
document.querySelectorAll("#varFilterRow .chip").forEach(btn => {
  const cat = btn.dataset.cat;
  const cnt = cat === "ALL" ? variantsAll.length : variantsAll.filter(v => v.category === cat).length;
  btn.textContent = `${btn.textContent} (${cnt})`;
});

function badgeClass(cat) {
  if ((cat || "").includes("Missense")) return "b-missense";
  if ((cat || "").includes("Nonsense")) return "b-nonsense";
  return "b-silent";
}

function isBpeShift(sc) {
  if (!sc) return false;
  if (typeof sc.bpe_boundary_shift === "boolean") return sc.bpe_boundary_shift;
  const lenChanged = sc.ref_center_bpe && sc.mut_center_bpe && sc.ref_center_bpe.length !== sc.mut_center_bpe.length;
  const tokChanged = isNum(sc.ref_tokens) && isNum(sc.mut_tokens) && sc.ref_tokens !== sc.mut_tokens;
  return Boolean(lenChanged || tokChanged);
}

function getFilteredVariants() {
  const q = varSearchTerm.trim().toLowerCase();
  let rows = variantsAll.filter(v => {
    if (activeCategory !== "ALL" && v.category !== activeCategory) return false;
    if (q) {
      const hay = `${v.gene} ${v.label} ${v.hgvs_c} ${v.ref_codon} ${v.mut_codon} ${v.ref_aa} ${v.mut_aa} ${v.clinical_note || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  if (varSortMode === "pll_asc") rows = rows.slice().sort((a, b) => a.scores.delta_pll - b.scores.delta_pll);
  else if (varSortMode === "pll_desc") rows = rows.slice().sort((a, b) => b.scores.delta_pll - a.scores.delta_pll);
  else if (varSortMode === "l2_desc") rows = rows.slice().sort((a, b) => b.scores.local_l2_shift - a.scores.local_l2_shift);
  else if (varSortMode === "pos_asc") rows = rows.slice().sort((a, b) => (a.cds_pos_1based || 0) - (b.cds_pos_1based || 0));
  return rows;
}

function renderVariantTable() {
  const tbody = document.querySelector("#variantTable tbody");
  const rows = getFilteredVariants();

  // Fix filter edge case: keep selectedVar synced with visible rows
  if (!rows.length) {
    selectedVar = null;
  } else if (!selectedVar || !rows.some(v => v.id === selectedVar.id)) {
    selectedVar = rows[0];
  }

  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--muted);padding:20px;">Bu filtreyle eşleşen klinik varyant bulunamadı.</td></tr>`;
    renderVariantDetail();
    return;
  }

  tbody.innerHTML = rows.map(v => {
    const sc = v.scores || {};
    const bpeTag = isBpeShift(sc) ? `<span class="badge b-bpe" style="margin-left:4px;" title="BPE token sınır kayması">BPE!</span>` : "";
    return `
      <tr class="${selectedVar && v.id === selectedVar.id ? "selected" : ""}" data-vid="${esc(v.id)}">
        <td><b>${esc(v.label)}</b>${bpeTag}<div style="font-size:11px;color:var(--muted)">${esc(v.gene)} ${esc(v.hgvs_c)}</div></td>
        <td><span class="badge ${badgeClass(v.category)}">${esc(v.category)}</span></td>
        <td style="font-family:monospace">${esc(v.ref_codon)}→${esc(v.mut_codon)}<div style="font-size:11px;color:var(--muted)">${esc(v.ref_aa)}→${esc(v.mut_aa)}</div></td>
        <td style="font-family:monospace;font-weight:700;color:${sc.delta_pll < 0 ? "var(--coral)" : "var(--emerald)"}">${fmtSigned(sc.delta_pll, 2)}</td>
        <td style="font-family:monospace;font-size:11.5px;color:var(--muted)">${fmtSigned(sc.delta_pll_per_bp, 4)}</td>
        <td style="font-family:monospace">${fmt(sc.local_l2_shift, 4)}</td>
      </tr>
    `;
  }).join("");

  tbody.querySelectorAll("tr").forEach(tr => {
    tr.onclick = () => {
      selectedVar = variantsAll.find(v => v.id === tr.dataset.vid) || null;
      renderVariantTable();
    };
  });
  renderVariantDetail();
}

function renderVariantDetail() {
  const v = selectedVar;
  const titleEl = document.getElementById("varDetailTitle");
  const noteEl = document.getElementById("varDetailNote");
  const bannerEl = document.getElementById("varBpeBanner");
  const statsEl = document.getElementById("varDetailStats");
  const svg = document.getElementById("varProfileSvg");
  const hoverEl = document.getElementById("varProfileHover");

  if (!v) {
    titleEl.textContent = "Varyant Detay İnceleyici";
    noteEl.textContent = "Görüntülenecek klinik varyant bulunmuyor.";
    bannerEl.innerHTML = "";
    statsEl.innerHTML = "";
    svg.innerHTML = `<text x="280" y="98" fill="#94A3B8" text-anchor="middle" font-size="12">Varyant seçilmedi veya mevcut gen panelinde tanımlı klinik varyant yok.</text>`;
    hoverEl.textContent = "—";
    return;
  }

  const sc = v.scores || {};
  titleEl.textContent = `${v.label} (${v.gene} ${v.hgvs_c})`;
  noteEl.textContent = v.clinical_note || "";

  const shift = isBpeShift(sc);
  const tokDiff = (isNum(sc.ref_tokens) && isNum(sc.mut_tokens)) ? ` (${sc.ref_tokens} → ${sc.mut_tokens} token)` : "";
  bannerEl.innerHTML = shift
    ? `<div class="alert-banner alert-warn"><b>⚠ BPE Token Sınır Kayması:</b> <code>${esc(sc.ref_center_bpe)}</code> → <code>${esc(sc.mut_center_bpe)}</code>${tokDiff}. Tek baz değişimi DNABERT-2 BPE token sınırını böldüğü/birleştirdiği için ham ΔPLL değerini mutlaka <b>ΔPLL/bp</b> ve <b>Yerel L2 sapması</b> ile birlikte yorumlayın.</div>`
    : `<div class="alert-banner alert-ok"><b>✓ BPE Token Sınırı Korundu:</b> <code>${esc(sc.ref_center_bpe)}</code> → <code>${esc(sc.mut_center_bpe)}</code>${tokDiff}. Doğrudan karşılaştırılabilir sıfır-atış MLM olasılık farkı.</div>`;

  const l2Extra = isNum(sc.local_max_l2_shift) ? ` (Max: ${fmt(sc.local_max_l2_shift, 4)})` : "";
  const stats = [
    ["Kodon & AA", `${v.ref_codon}→${v.mut_codon} (${v.ref_aa}→${v.mut_aa})`],
    ["MLM ΔPLL / ΔPLL·bp⁻¹", `${fmtSigned(sc.delta_pll, 3)}  /  ${fmtSigned(sc.delta_pll_per_bp, 4)}`],
    ["Merkez Token ΔLL", fmtSigned(sc.delta_center_ll, 3)],
    ["Yerel L2 Sapma", `${fmt(sc.local_l2_shift, 4)}${l2Extra}`],
    ["BPE Token (Ref→Mut)", `${sc.ref_center_bpe || "—"} → ${sc.mut_center_bpe || "—"}`],
    ["Kosinüs Mesafe • Sınıf", `${fmt(sc.local_cosine_dist, 6)} • ${v.sub_class || "-"}`]
  ];
  statsEl.innerHTML = stats.map(([l, val]) =>
    `<div class="stat-box"><div class="l">${esc(l)}</div><div class="v" style="font-size:13px">${esc(val)}</div></div>`
  ).join("");

  const pp = sc.perturbation_profile;
  if (!pp || !pp.rel_bp || !pp.rel_bp.length) {
    svg.innerHTML = `<text x="280" y="98" fill="#94A3B8" text-anchor="middle" font-size="12">Uzamsal sapma profili bulunamadı.</text>`;
    return;
  }

  const W = 560, H = 195, padL = 42, padR = 16, padT = 18, padB = 28;
  const xs = pp.rel_bp, ys = pp.l2_shift;
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const maxY = Math.max(...ys, 0.1) * 1.15;
  const xm = x => padL + ((x - minX) / Math.max(maxX - minX, 1)) * (W - padL - padR);
  const ym = y => H - padB - (y / maxY) * (H - padT - padB);
  const pts = xs.map((x, i) => `${xm(x).toFixed(1)},${ym(ys[i]).toFixed(1)}`).join(" ");
  const area = `${xm(minX).toFixed(1)},${H - padB} ${pts} ${xm(maxX).toFixed(1)},${H - padB}`;
  const col = (v.category || "").includes("Kontrol") ? "#34D399" : ((v.category || "").includes("Nonsense") ? "#F59E0B" : "#F43F5E");

  svg.innerHTML = `
    <rect x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="#0B1120" stroke="#1F2D46" rx="6"/>
    <line x1="${xm(0).toFixed(1)}" y1="${padT}" x2="${xm(0).toFixed(1)}" y2="${H - padB}" stroke="#D2FF00" stroke-dasharray="4 3" stroke-width="1.3"/>
    <polygon points="${area}" fill="${col}" fill-opacity="0.18"/>
    <polyline points="${pts}" fill="none" stroke="${col}" stroke-width="2.3"/>
    <text x="${(xm(0) + 4).toFixed(1)}" y="${padT + 12}" fill="#D2FF00" font-size="10">Mutasyon (0 bp)</text>
    <text x="${padL - 6}" y="${padT + 8}" fill="#94A3B8" font-size="9.5" text-anchor="end">${maxY.toFixed(2)}</text>
    <text x="${padL - 6}" y="${H - padB}" fill="#94A3B8" font-size="9.5" text-anchor="end">0.0</text>
    <text x="${W / 2}" y="${H - 6}" fill="#94A3B8" font-size="10" text-anchor="middle">Göreceli Pozisyon (bp)</text>
    <line id="vpCross" x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#FFF" stroke-width="1" stroke-dasharray="3 2" opacity="0"/>
    <circle id="vpDot" cx="0" cy="0" r="4.5" fill="${col}" stroke="#FFF" stroke-width="1.3" opacity="0"/>
    <rect id="vpHit" x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="transparent" style="cursor:crosshair"/>
  `;

  const vpHit = document.getElementById("vpHit");
  const vpCross = document.getElementById("vpCross");
  const vpDot = document.getElementById("vpDot");
  vpHit.addEventListener("mousemove", e => {
    const rect = svg.getBoundingClientRect();
    const svgX = ((e.clientX - rect.left) / rect.width) * W;
    const relTarget = minX + ((svgX - padL) / (W - padL - padR)) * (maxX - minX);
    let bestI = 0, bestD = Infinity;
    for (let i = 0; i < xs.length; i++) {
      const d = Math.abs(xs[i] - relTarget);
      if (d < bestD) { bestD = d; bestI = i; }
    }
    const cx = xm(xs[bestI]), cy = ym(ys[bestI]);
    vpCross.setAttribute("x1", cx); vpCross.setAttribute("x2", cx); vpCross.setAttribute("opacity", "0.75");
    vpDot.setAttribute("cx", cx); vpDot.setAttribute("cy", cy); vpDot.setAttribute("opacity", "1");
    hoverEl.textContent = `${v.gene} ${v.hgvs_c} | Göreceli Konum: ${xs[bestI] >= 0 ? "+" : ""}${xs[bestI]} bp | Gizli Durum L2 Sapması: ${fmt(ys[bestI], 4)}`;
  });
  vpHit.addEventListener("mouseleave", () => {
    vpCross.setAttribute("opacity", "0"); vpDot.setAttribute("opacity", "0");
  });
}

document.querySelectorAll("#varFilterRow .chip").forEach(btn => {
  btn.onclick = () => {
    activeCategory = btn.dataset.cat;
    document.querySelectorAll("#varFilterRow .chip").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderVariantTable();
  };
});
document.getElementById("varSearch").addEventListener("input", e => {
  varSearchTerm = e.target.value;
  renderVariantTable();
});
document.getElementById("varSort").addEventListener("change", e => {
  varSortMode = e.target.value;
  renderVariantTable();
});
renderVariantTable();

// ISM Interactive Matrix (with Click-to-Pin + Dynamic Gene/Size + Optional Max-L2)
let ismMode = "l2";
let pinnedIsmKey = null; // `${p}_${b}`

function describeIsmCell(p, b, isRef, recMap, val, refBase) {
  if (!ism) return "";
  if (isRef) return `${ism.gene} CDS #${p} — Referans Baz: ${b}`;
  const r = recMap[`${p}_${b}`];
  if (r) {
    const pllTxt = isNum(r.delta_pll) ? ` | MLM ΔPLL: ${fmtSigned(r.delta_pll, 3)}` : "";
    const maxTxt = isNum(r.max_l2_shift) ? ` | Max-L2: ${fmt(r.max_l2_shift, 4)}` : "";
    return `${ism.gene} CDS #${p} (Kodon ${r.codon_num}) ${r.ref}→${r.alt} | ${r.ref_aa}→${r.mut_aa} [${r.consequence}] | L2: ${fmt(r.l2_shift, 4)}${maxTxt} | CosDist: ${fmt(r.cos_dist, 6)}${pllTxt}`;
  }
  return `${ism.gene} CDS #${p} ${refBase}→${b} | Değer: ${fmt(val, 4)}`;
}

function renderISM() {
  const cont = document.getElementById("ismContainer");
  const titleEl = document.getElementById("ismTitle");
  const statsEl = document.getElementById("ismStatsLine");
  const btnsWrap = document.getElementById("ismModeBtns");
  const infoEl = document.getElementById("ismHoverInfo");

  if (!ism || !ism.positions || !ism.positions.length) {
    titleEl.textContent = "In-Silico Doygunluk Mutagenezi (ISM) Haritası";
    statsEl.textContent = "Bu çalıştırmada ISM analizi üretilmedi.";
    btnsWrap.style.display = "none";
    cont.innerHTML = `<div class="empty-state">ISM taraması bu gen paneli için atlandı veya hedef gen mevcut değil.</div>`;
    infoEl.textContent = "—";
    return;
  }

  btnsWrap.style.display = "flex";
  const hasMaxL2 = Array.isArray(ism.max_l2_matrix) && ism.max_l2_matrix.length > 0;
  document.getElementById("btnIsmL2").textContent = `Embedding L2 (${ism.positions.length} bp)`;
  document.getElementById("btnIsmMaxL2").style.display = hasMaxL2 ? "inline-block" : "none";
  if (hasMaxL2) document.getElementById("btnIsmMaxL2").textContent = `Max-Pool L2 (${ism.positions.length} bp)`;
  const hasCorePll = Array.isArray(ism.mlm_core_positions) && ism.mlm_core_positions.length > 0;
  document.getElementById("btnIsmPll").style.display = hasCorePll ? "inline-block" : "none";
  if (hasCorePll) document.getElementById("btnIsmPll").textContent = `MLM ΔPLL Çekirdek (${ism.mlm_core_positions.length} bp)`;
  document.getElementById("btnIsmClearPin").style.display = pinnedIsmKey ? "inline-block" : "none";

  titleEl.textContent = `In-Silico Mutagenez (ISM): ${ism.name}`;
  const st = ism.stats || {};
  const maxStatTxt = isNum(st.max_l2_mann_whitney_p)
    ? ` | Max-L2 NonSyn=${fmt(st.nonsynonymous_mean_max_l2, 4)} vs Syn=${fmt(st.synonymous_mean_max_l2, 4)} (p=${fmt(st.max_l2_mann_whitney_p, 4)})`
    : "";
  statsEl.textContent =
    `Toplam ${st.n_variants || 0} tek-baz mutasyonu | Non-Syn Ort L2: ${fmt(st.nonsynonymous_mean_l2, 4)} vs Syn Ort L2: ${fmt(st.synonymous_mean_l2, 4)} (Mann-Whitney U=${fmt(st.mann_whitney_u, 1)}, p=${fmt(st.mann_whitney_p, 4)})${maxStatTxt}`;

  const bases = ism.bases;
  const isPllMode = (ismMode === "pll" && hasCorePll);
  const isMaxMode = (ismMode === "max_l2" && hasMaxL2);
  const positions = isPllMode ? ism.mlm_core_positions : ism.positions;
  const refBases = isPllMode ? ism.mlm_core_ref_bases : ism.ref_bases;
  const mat = isPllMode ? ism.mlm_delta_pll_matrix : (isMaxMode ? ism.max_l2_matrix : ism.l2_matrix);
  const isHbb = (ism.gene === "HBB");

  const flat = mat.flat().filter(isNum).map(Math.abs);
  const maxAbs = Math.max(...flat, 0.01);
  const recMap = {};
  (ism.records || []).forEach(r => { recMap[`${r.cds_pos}_${r.alt}`] = r; });

  const grid = document.createElement("div");
  grid.className = "ism-grid";
  grid.style.gridTemplateColumns = `34px repeat(${positions.length}, minmax(26px, 1fr))`;

  grid.innerHTML = `<div></div>` + positions.map((p, idx) =>
    `<div class="ism-hdr" style="color:${(isHbb && p >= 19 && p <= 21) ? "var(--volt)" : "var(--muted)"}">${refBases[idx]}<br>${p}</div>`
  ).join("");

  bases.forEach((b, rIdx) => {
    const rowLbl = document.createElement("div");
    rowLbl.style.cssText = "display:flex;align-items:center;justify-content:center;font-weight:700;color:var(--text)";
    rowLbl.textContent = b;
    grid.appendChild(rowLbl);

    positions.forEach((p, cIdx) => {
      const cell = document.createElement("div");
      const key = `${p}_${b}`;
      cell.className = "ism-cell" + (pinnedIsmKey === key ? " pinned" : "");
      const val = mat[rIdx][cIdx];
      const isRef = refBases[cIdx] === b;

      if (isRef) {
        cell.style.background = "rgba(0,229,255,0.22)";
        cell.style.color = "#00E5FF";
        cell.textContent = "•";
      } else if (!isPllMode) {
        const t = Math.min(1, Math.abs(val) / maxAbs);
        cell.style.background = isMaxMode
          ? `rgba(167, 139, 250, ${(0.12 + 0.82 * t).toFixed(2)})`
          : `rgba(244, 63, 94, ${(0.12 + 0.82 * t).toFixed(2)})`;
        cell.style.color = t > 0.45 ? "#FFF" : "#CBD5E1";
        cell.textContent = isHbb ? ((p === 20 && b === "T") ? "HbS" : ((p === 19 && b === "A") ? "HbC" : "")) : "";
      } else {
        const t = Math.min(1, Math.abs(val) / maxAbs);
        cell.style.background = val < 0
          ? `rgba(244, 63, 94, ${(0.16 + 0.78 * t).toFixed(2)})`
          : `rgba(0, 229, 255, ${(0.16 + 0.72 * t).toFixed(2)})`;
        cell.style.color = "#FFF";
        cell.textContent = isNum(val) ? val.toFixed(1) : "";
      }

      if (isHbb && ((p === 20 && b === "T") || (p === 19 && b === "A"))) {
        cell.style.borderColor = "#D2FF00";
        cell.style.borderWidth = "2px";
      }

      const desc = describeIsmCell(p, b, isRef, recMap, val, refBases[cIdx]);
      cell.onmouseenter = () => {
        if (!pinnedIsmKey) infoEl.textContent = desc;
      };
      cell.onclick = () => {
        pinnedIsmKey = (pinnedIsmKey === key) ? null : key;
        if (pinnedIsmKey) {
          infoEl.innerHTML = `<span><b>[SEÇİLİ HÜCRE]</b> ${esc(desc)}</span>`;
        } else {
          infoEl.textContent = "Seçim temizlendi. Başka bir hücreye gelin veya tıklayın.";
        }
        renderISM();
      };
      grid.appendChild(cell);
    });
  });

  cont.innerHTML = "";
  cont.appendChild(grid);
}

function setIsmMode(mode, activeBtnId) {
  ismMode = mode;
  ["btnIsmL2", "btnIsmMaxL2", "btnIsmPll"].forEach(id => {
    document.getElementById(id).classList.toggle("active", id === activeBtnId);
  });
  renderISM();
}
document.getElementById("btnIsmL2").onclick = () => setIsmMode("l2", "btnIsmL2");
document.getElementById("btnIsmMaxL2").onclick = () => setIsmMode("max_l2", "btnIsmMaxL2");
document.getElementById("btnIsmPll").onclick = () => setIsmMode("pll", "btnIsmPll");
document.getElementById("btnIsmClearPin").onclick = () => {
  pinnedIsmKey = null;
  document.getElementById("ismHoverInfo").textContent = "Seçim temizlendi. Bir hücrenin üzerine gelin veya tıklayın.";
  renderISM();
};
renderISM();

// =========================================================================
// TAB 3: PCA Manifold (Color Legend + PC3 Toggle + Token Stats)
//        + Cosine Matrix + Frozen Probe vs PEFT LoRA + Gene Family Probe
// =========================================================================
let pcaColorMode = "gene";
let pcaAxes = "pc1_pc2";
let pinnedPcaIdx = null;

function renderPcaLegend(wins) {
  const legEl = document.getElementById("pcaLegend");
  const shapeInfo = `<span style="margin-left:auto;font-family:monospace;">● CDS &nbsp; ▲ 5' UTR &nbsp; ■ 3' UTR</span>`;
  if (pcaColorMode === "gene") {
    const seen = [];
    wins.forEach(w => { if (!seen.some(x => x.gene === w.gene)) seen.push({ gene: w.gene, color: w.color }); });
    legEl.innerHTML = seen.map(g =>
      `<span class="legend-item"><span class="swatch" style="background:${g.color}"></span>${esc(g.gene)}</span>`
    ).join("") + shapeInfo;
  } else if (pcaColorMode === "region") {
    legEl.innerHTML = `
      <span class="legend-item"><span class="swatch" style="background:#D2FF00"></span>CDS</span>
      <span class="legend-item"><span class="swatch" style="background:#00E5FF"></span>5' UTR</span>
      <span class="legend-item"><span class="swatch" style="background:#F43F5E"></span>3' UTR</span>
      ${shapeInfo}
    `;
  } else {
    legEl.innerHTML = `
      <span class="legend-item">Yerel GC%: 30%
        <span style="display:inline-block;width:110px;height:10px;border-radius:5px;background:linear-gradient(90deg,hsl(200,92%,58%),hsl(125,92%,58%),hsl(50,92%,58%));border:1px solid var(--border);"></span>
        80%
      </span>
      ${shapeInfo}
    `;
  }
}

function renderPCA() {
  const wins = manifold.windows || [];
  const ev = manifold.pca_explained_variance_pct || [];
  const corr = manifold.pca_biophysics_corr || {};
  const svg = document.getElementById("pcaSvg");

  const hasPc3 = ev.length >= 3 && wins.length > 0 && isNum(wins[0].pc3);
  document.querySelectorAll("[data-pca-axes]").forEach(btn => {
    if (btn.dataset.pcaAxes.includes("pc3")) btn.disabled = !hasPc3;
  });
  if (!hasPc3 && pcaAxes.includes("pc3")) pcaAxes = "pc1_pc2";

  if (!wins.length || ev.length < 2) {
    document.getElementById("pcaSubtitle").textContent = "PCA için yeterli genomik pencere yok.";
    document.getElementById("pcaLegend").innerHTML = "";
    svg.innerHTML = `<text x="300" y="182" fill="#94A3B8" text-anchor="middle" font-size="13">PCA manifold verisi bulunamadı.</text>`;
    return;
  }

  const axisMeta = {
    pc1: { key: "pc1", label: `PC1 (%${fmt(ev[0], 1)})`, r: corr.pc1_gc_pearson_r },
    pc2: { key: "pc2", label: `PC2 (%${fmt(ev[1], 1)})`, r: corr.pc2_gc_pearson_r },
    pc3: { key: "pc3", label: `PC3 (%${fmt(ev[2], 1)})`, r: corr.pc3_gc_pearson_r }
  };
  const [axXKey, axYKey] = pcaAxes.split("_");
  const axX = axisMeta[axXKey] || axisMeta.pc1;
  const axY = axisMeta[axYKey] || axisMeta.pc2;

  const rTxtX = isNum(axX.r) ? ` (GC r=${fmtSigned(axX.r, 2)})` : "";
  const rTxtY = isNum(axY.r) ? ` (GC r=${fmtSigned(axY.r, 2)})` : "";
  document.getElementById("pcaSubtitle").textContent =
    `${axX.label}${rTxtX} • ${axY.label}${rTxtY} • Toplam ${wins.length} pencere`;

  renderPcaLegend(wins);

  const W = 600, H = 365, pad = 44;
  const xs = wins.map(w => w[axX.key]), ys = wins.map(w => w[axY.key]);
  const minX = Math.min(...xs) - 0.25, maxX = Math.max(...xs) + 0.25;
  const minY = Math.min(...ys) - 0.25, maxY = Math.max(...ys) + 0.25;
  const xm = x => pad + ((x - minX) / Math.max(maxX - minX, 0.01)) * (W - 2 * pad);
  const ym = y => H - pad - ((y - minY) / Math.max(maxY - minY, 0.01)) * (H - 1.6 * pad);

  const regColors = { "CDS": "#D2FF00", "5' UTR": "#00E5FF", "3' UTR": "#F43F5E" };
  let ptsHtml = `<rect x="${pad}" y="${pad * 0.45}" width="${W - 2 * pad}" height="${H - 1.45 * pad}" fill="#0B1120" stroke="#1F2D46" rx="8"/>`;

  wins.forEach((w, i) => {
    const cx = xm(w[axX.key]), cy = ym(w[axY.key]);
    let fill = w.color || "#00E5FF";
    if (pcaColorMode === "region") fill = regColors[w.region] || "#94A3B8";
    if (pcaColorMode === "gc") {
      const t = Math.max(0, Math.min(1, (w.gc_pct - 30) / 50));
      fill = `hsl(${(200 - t * 150).toFixed(0)}, 92%, 58%)`;
    }
    const isPin = (pinnedPcaIdx === i);
    const sw = isPin ? "2.2" : (w.region === "CDS" ? "1" : "0.8");
    const sc = isPin ? "#D2FF00" : (w.region === "CDS" ? "#070B13" : "#FFF");
    if (w.region === "CDS") {
      ptsHtml += `<circle class="pca-pt" data-idx="${i}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isPin ? 7.5 : 5.5}" fill="${fill}" stroke="${sc}" stroke-width="${sw}" style="cursor:pointer"/>`;
    } else if (w.region === "5' UTR") {
      ptsHtml += `<polygon class="pca-pt" data-idx="${i}" points="${cx.toFixed(1)},${(cy - 6).toFixed(1)} ${(cx - 5.5).toFixed(1)},${(cy + 4.5).toFixed(1)} ${(cx + 5.5).toFixed(1)},${(cy + 4.5).toFixed(1)}" fill="${fill}" stroke="${sc}" stroke-width="${sw}" style="cursor:pointer"/>`;
    } else {
      ptsHtml += `<rect class="pca-pt" data-idx="${i}" x="${(cx - 4.8).toFixed(1)}" y="${(cy - 4.8).toFixed(1)}" width="9.6" height="9.6" fill="${fill}" stroke="${sc}" stroke-width="${sw}" style="cursor:pointer"/>`;
    }
  });
  ptsHtml += `<text x="${W / 2}" y="${H - 8}" fill="#94A3B8" font-size="11" text-anchor="middle">${esc(axX.label)}</text>`;
  ptsHtml += `<text x="14" y="${H / 2}" fill="#94A3B8" font-size="11" text-anchor="middle" transform="rotate(-90 14 ${H / 2})">${esc(axY.label)}</text>`;

  svg.innerHTML = ptsHtml;
  const formatWin = w => {
    const pc3Txt = isNum(w.pc3) ? `, PC3=${w.pc3}` : "";
    const tokTxt = isNum(w.n_tokens) ? ` | ${w.n_tokens} BPE tok` : "";
    return `${w.gene} (${w.family}) | ${w.region} (${w.start_bp}–${w.end_bp} bp) | GC: %${fmt(w.gc_pct, 1)} | CpG O/E: ${fmt(w.cpg_oe, 3)}${tokTxt} | PC1=${w.pc1}, PC2=${w.pc2}${pc3Txt}`;
  };
  svg.querySelectorAll(".pca-pt").forEach(el => {
    el.onmouseenter = () => {
      if (pinnedPcaIdx === null) {
        document.getElementById("pcaHoverInfo").textContent = formatWin(wins[+el.dataset.idx]);
      }
    };
    el.onclick = () => {
      const idx = +el.dataset.idx;
      pinnedPcaIdx = (pinnedPcaIdx === idx) ? null : idx;
      if (pinnedPcaIdx !== null) {
        document.getElementById("pcaHoverInfo").innerHTML = `<span><b>[SABİT]</b> ${esc(formatWin(wins[idx]))}</span>`;
      } else {
        document.getElementById("pcaHoverInfo").textContent = "Sabitleme kaldırıldı. Bir pencere noktasına gelin.";
      }
      renderPCA();
    };
  });
}

document.querySelectorAll("[data-pca-color]").forEach(btn => {
  btn.onclick = () => {
    pcaColorMode = btn.dataset.pcaColor;
    document.querySelectorAll("[data-pca-color]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderPCA();
  };
});
document.querySelectorAll("[data-pca-axes]").forEach(btn => {
  btn.onclick = () => {
    if (btn.disabled) return;
    pcaAxes = btn.dataset.pcaAxes;
    document.querySelectorAll("[data-pca-axes]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderPCA();
  };
});
renderPCA();

// Render BPE Token Statistics compact table under PCA
(function renderTokenStats() {
  const wrap = document.getElementById("tokenStatsWrap");
  const ts = manifold.token_stats || {};
  const syms = Object.keys(ts);
  if (!syms.length) return;
  let html = `<div style="font-size:12px;font-weight:700;margin-bottom:6px;">DNABERT-2 BPE Tokenizasyon İstatistikleri</div>`;
  html += `<table><thead><tr><th>Gen</th><th>Tüm Transkript Token</th><th>CDS Token</th><th>bp / Token (CDS)</th></tr></thead><tbody>`;
  syms.forEach(s => {
    const t = ts[s];
    const gObj = DATA.genes.find(g => g.symbol === s);
    const ratio = isNum(t.cds_bp_per_token)
      ? t.cds_bp_per_token.toFixed(2)
      : (gObj && t.cds_tokens > 0 ? (gObj.regions.cds.length / t.cds_tokens).toFixed(2) : "—");
    html += `<tr><td><b>${esc(s)}</b></td><td style="font-family:monospace">${t.full_tokens}</td><td style="font-family:monospace">${t.cds_tokens}</td><td style="font-family:monospace">${ratio}</td></tr>`;
  });
  html += `</tbody></table>`;
  wrap.innerHTML = html;
})();

// Cosine Similarity Matrix
let simMode = "cds";
if (manifold.cosine_similarity_cds_max) {
  document.querySelector('[data-sim-mode="cds_max"]').style.display = "inline-block";
}
function renderSimMatrix() {
  const wrap = document.getElementById("simMatrixWrap");
  const symbols = manifold.symbols || [];
  const order = manifold.cluster_order || symbols.map((_, i) => i);
  if (!symbols.length) {
    wrap.innerHTML = `<div class="empty-state">Benzerlik matrisi bulunamadı.</div>`;
    return;
  }
  const syms = order.map(i => symbols[i]);
  let raw = manifold.cosine_similarity_cds;
  if (simMode === "full") raw = manifold.cosine_similarity_full;
  else if (simMode === "cds_max" && manifold.cosine_similarity_cds_max) raw = manifold.cosine_similarity_cds_max;

  let html = `<table><thead><tr><th>Gen</th>${syms.map(s => `<th style="text-align:center">${esc(s)}</th>`).join("")}</tr></thead><tbody>`;
  order.forEach((ri, rPos) => {
    html += `<tr><td><b>${esc(syms[rPos])}</b></td>`;
    order.forEach(ci => {
      const v = raw[ri][ci];
      const t = Math.max(0, Math.min(1, (v - 0.72) / 0.28));
      const bg = `rgba(0, 229, 255, ${(0.06 + 0.45 * t).toFixed(2)})`;
      html += `<td style="text-align:center;font-family:monospace;font-weight:700;background:${bg}">${fmt(v, 3)}</td>`;
    });
    html += `</tr>`;
  });
  html += `</tbody></table>`;
  wrap.innerHTML = html;
}
document.querySelectorAll("[data-sim-mode]").forEach(btn => {
  btn.onclick = () => {
    simMode = btn.dataset.simMode;
    document.querySelectorAll("[data-sim-mode]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderSimMatrix();
  };
});
renderSimMatrix();

// Frozen Probe vs PEFT LoRA vs Gene Family Probe Side-by-Side Comparison SVG
(function renderProbeCompareSvg() {
  const svg = document.getElementById("probeCompareSvg");
  const summaryEl = document.getElementById("probeSummaryGrid");
  const hoverEl = document.getElementById("probeHoverInfo");

  const series = [];
  if (probe.status === "ok") {
    series.push({
      name: `Dondurulmuş Prob (${probe.cv_folds || 5}-Kat CV)`,
      color: "#00E5FF",
      vals: [probe.accuracy, probe.macro_f1, Math.max(0, probe.mcc), probe.roc_auc]
    });
  }
  if (lora.status === "ok" && lora.test_metrics) {
    const tm = lora.test_metrics;
    series.push({
      name: `PEFT LoRA Test (r=${lora.lora_r}, %${lora.trainable_pct})`,
      color: "#D2FF00",
      vals: [tm.accuracy, tm.macro_f1, Math.max(0, tm.mcc), tm.roc_auc]
    });
  }
  if (famProbe.status === "ok") {
    series.push({
      name: `Gen Ailesi Probu (${famProbe.cv_folds || 4}-Kat CV)`,
      color: "#A78BFA",
      vals: [famProbe.accuracy, famProbe.macro_f1, Math.max(0, famProbe.mcc), isNum(famProbe.roc_auc) ? famProbe.roc_auc : null]
    });
  }

  if (!series.length) {
    svg.innerHTML = `<text x="270" y="102" fill="#94A3B8" text-anchor="middle" font-size="12.5">Sınıflandırma probu veya PEFT LoRA metrikleri bulunamadı.</text>`;
    return;
  }

  const metrics = ["Accuracy", "Macro-F1", "MCC", "ROC-AUC"];
  const W = 540, H = 205, padL = 38, padR = 14, padT = 30, padB = 30;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const ym = v => padT + (1 - Math.max(0, Math.min(1, v))) * plotH;

  let out = `<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#0B1120" stroke="#1F2D46" rx="6"/>`;
  [0.25, 0.5, 0.75, 1.0].forEach(g => {
    const gy = ym(g);
    out += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="#1F2D46" stroke-dasharray="3 3"/>`;
    out += `<text x="${padL - 5}" y="${(gy + 3).toFixed(1)}" fill="#94A3B8" font-size="9" text-anchor="end">${g.toFixed(2)}</text>`;
  });

  // Top legend
  series.forEach((s, si) => {
    const lx = padL + si * 170;
    out += `<rect x="${lx}" y="8" width="10" height="10" rx="2" fill="${s.color}"/>`;
    out += `<text x="${lx + 14}" y="17" fill="#E2E8F0" font-size="9.5">${esc(s.name.slice(0, 27))}</text>`;
  });

  const grpW = plotW / metrics.length;
  const barW = Math.min(28, (grpW * 0.74) / series.length);

  metrics.forEach((mLbl, mi) => {
    const cx = padL + grpW * (mi + 0.5);
    out += `<text x="${cx.toFixed(1)}" y="${H - 10}" fill="#E2E8F0" font-size="10.5" font-weight="700" text-anchor="middle">${mLbl}</text>`;
    series.forEach((s, si) => {
      const bx = cx + (si - (series.length - 1) / 2) * (barW + 3) - barW / 2;
      const val = s.vals[mi];
      if (isNum(val)) {
        const by = ym(val);
        const bh = Math.max(2, (H - padB) - by);
        out += `<rect class="probe-bar" data-tip="${esc(`${s.name} • ${mLbl}: ${val.toFixed(4)}`)}" x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${s.color}" opacity="0.92" style="cursor:pointer"/>`;
        out += `<text x="${(bx + barW / 2).toFixed(1)}" y="${(by - 3).toFixed(1)}" fill="#F1F5F9" font-size="8.8" font-weight="700" text-anchor="middle">${val.toFixed(2)}</text>`;
      } else {
        const naH = 18;
        const by = (H - padB) - naH;
        out += `<rect class="probe-bar" data-tip="${esc(`${s.name} • ${mLbl}: N/A (Çoklu sınıf ikili ROC-AUC yok)`)}" x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${naH}" rx="3" fill="none" stroke="${s.color}" stroke-dasharray="3 2" opacity="0.7" style="cursor:pointer"/>`;
        out += `<text x="${(bx + barW / 2).toFixed(1)}" y="${(by - 3).toFixed(1)}" fill="#94A3B8" font-size="8" text-anchor="middle">N/A</text>`;
      }
    });
  });

  svg.innerHTML = out;
  svg.querySelectorAll(".probe-bar").forEach(el => {
    el.onmouseenter = () => { hoverEl.textContent = el.dataset.tip; };
  });

  // Summary stat boxes (Probe, Family Probe, LoRA + External Repo Benchmark if available)
  const boxes = [];
  if (probe.status === "ok") {
    boxes.push(["Dondurulmuş Prob (CDS/UTR)", `Acc ${fmt(probe.accuracy, 3)} • AUC ${fmt(probe.roc_auc, 3)} (n=${probe.n_samples})`]);
  }
  if (famProbe.status === "ok") {
    const fAuc = isNum(famProbe.roc_auc) ? ` • AUC ${fmt(famProbe.roc_auc, 3)}` : "";
    boxes.push([`Gen Ailesi (${(famProbe.classes || []).length} sınıf)`, `Acc ${fmt(famProbe.accuracy, 3)} • F1 ${fmt(famProbe.macro_f1, 3)}${fAuc}`]);
  }
  if (lora.status === "ok") {
    const vramTxt = isNum(lora.peak_vram_mb) ? ` • ${Math.round(lora.peak_vram_mb)} MB` : "";
    boxes.push(["PEFT LoRA Adaptörü", `r=${lora.lora_r}, %${lora.trainable_pct} (${lora.elapsed_sec}s${vramTxt})`]);
  }
  const extBench = lora.external_repo && lora.external_repo.benchmark;
  if (extBench && extBench.status === "ok" && extBench.test_metrics) {
    boxes.push(["DNABERT_2 sample_data", `Test Acc ${fmt(extBench.test_metrics.accuracy, 3)} • F1 ${fmt(extBench.test_metrics.macro_f1, 3)}`]);
  }
  if (manifold.pooling_comparison && manifold.pooling_comparison.mean_max_concat) {
    const pc = manifold.pooling_comparison;
    boxes.push(["Havuzlama (Mean/Max/Concat)", `AUC ${fmt(pc.mean && pc.mean.roc_auc, 3)} / ${fmt(pc.max && pc.max.roc_auc, 3)} / ${fmt(pc.mean_max_concat.roc_auc, 3)}`]);
  }
  summaryEl.innerHTML = boxes.map(([l, v]) =>
    `<div class="stat-box"><div class="l">${esc(l)}</div><div class="v" style="font-size:12.5px">${esc(v)}</div></div>`
  ).join("");
})();

// PEFT LoRA Epoch Dynamics SVG (with Val Loss + Interactive Hover)
(function renderLoraSvg() {
  const svg = document.getElementById("loraSvg");
  const hoverEl = document.getElementById("loraHoverInfo");
  if (!lora || lora.status !== "ok" || !lora.history || !lora.history.length) {
    svg.innerHTML = `<text x="270" y="96" fill="#94A3B8" text-anchor="middle" font-size="13">PEFT LoRA çalıştırılmadı (${esc(lora.status || "atlandı")}).</text>`;
    hoverEl.textContent = "—";
    return;
  }
  const hist = lora.history;
  const W = 540, H = 195, padL = 38, padR = 16, padT = 26, padB = 28;
  const maxEp = hist[hist.length - 1].epoch;
  const maxY = Math.max(1.08, ...hist.map(h => Math.max(h.train_loss, h.val_loss, h.val_macro_f1, h.val_roc_auc)) ) * 1.08;
  const xm = e => padL + ((e - 1) / Math.max(maxEp - 1, 1)) * (W - padL - padR);
  const ym = v => H - padB - (v / maxY) * (H - padT - padB);
  const line = (key, col, dash = "") =>
    `<polyline fill="none" stroke="${col}" stroke-width="2.1" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${hist.map(h => `${xm(h.epoch).toFixed(1)},${ym(h[key]).toFixed(1)}`).join(" ")}"/>`;

  let dots = "";
  hist.forEach(h => {
    const ex = xm(h.epoch).toFixed(1);
    const tip = `Epoch ${h.epoch}: Train Loss=${fmt(h.train_loss, 4)} | Val Loss=${fmt(h.val_loss, 4)} | Val F1=${fmt(h.val_macro_f1, 3)} | Val AUC=${fmt(h.val_roc_auc, 3)}`;
    dots += `<circle class="lora-pt" data-tip="${esc(tip)}" cx="${ex}" cy="${ym(h.train_loss).toFixed(1)}" r="4" fill="#F43F5E" style="cursor:pointer"/>`;
    dots += `<circle class="lora-pt" data-tip="${esc(tip)}" cx="${ex}" cy="${ym(h.val_loss).toFixed(1)}" r="4" fill="#F59E0B" style="cursor:pointer"/>`;
    dots += `<circle class="lora-pt" data-tip="${esc(tip)}" cx="${ex}" cy="${ym(h.val_macro_f1).toFixed(1)}" r="4" fill="#00E5FF" style="cursor:pointer"/>`;
    dots += `<circle class="lora-pt" data-tip="${esc(tip)}" cx="${ex}" cy="${ym(h.val_roc_auc).toFixed(1)}" r="4" fill="#D2FF00" style="cursor:pointer"/>`;
    dots += `<text x="${ex}" y="${H - 12}" fill="#94A3B8" font-size="9" text-anchor="middle">${h.epoch}</text>`;
  });

  svg.innerHTML = `
    <rect x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="#0B1120" stroke="#1F2D46" rx="6"/>
    <text x="${padL - 5}" y="${padT + 8}" fill="#94A3B8" font-size="9" text-anchor="end">${maxY.toFixed(1)}</text>
    <text x="${padL - 5}" y="${ym(0.5).toFixed(1)}" fill="#94A3B8" font-size="9" text-anchor="end">0.5</text>
    <text x="${padL - 5}" y="${H - padB}" fill="#94A3B8" font-size="9" text-anchor="end">0.0</text>
    ${line("train_loss", "#F43F5E")}
    ${line("val_loss", "#F59E0B", "4 3")}
    ${line("val_macro_f1", "#00E5FF")}
    ${line("val_roc_auc", "#D2FF00")}
    ${dots}
    <text x="${padL}" y="15" fill="#F43F5E" font-size="9.5">■ Train Loss</text>
    <text x="${padL + 84}" y="15" fill="#F59E0B" font-size="9.5">▪ Val Loss</text>
    <text x="${padL + 156}" y="15" fill="#00E5FF" font-size="9.5">■ Val F1</text>
    <text x="${padL + 220}" y="15" fill="#D2FF00" font-size="9.5">■ Val AUC (Test AUC: ${fmt(lora.test_metrics && lora.test_metrics.roc_auc, 3)})</text>
    <text x="${W / 2}" y="${H - 1}" fill="#94A3B8" font-size="9.5" text-anchor="middle">Epoch (1 – ${maxEp})</text>
  `;
  svg.querySelectorAll(".lora-pt").forEach(pt => {
    pt.onmouseenter = () => { hoverEl.textContent = pt.dataset.tip; };
  });
})();

// =========================================================================
// TAB 4: Pairwise Alignment (Sliding Similarity + stats1 vs stats2 + Jump)
// =========================================================================
const alnsObj = DATA.alignments || {};
const alnKeys = Object.keys(alnsObj);
const alnPretty = {
  "clinical_HBB_WT_vs_HbS": "HBB WT vs Orak Hücre (HbS)",
  "paralog_HBB_vs_HBD": "HBB vs HBD (Yakın Paralog)",
  "superfamily_HBB_vs_HBA1": "HBB vs HBA1 (Uzak Paralog)",
  "two_humans_comparison": "İki Birey Gen Karşılaştırması"
};
let currentAlnKey = alnKeys[0] || null;
let showAllAlnVars = false;

const alnSel = document.getElementById("alnSelector");
alnKeys.forEach(k => {
  const b = document.createElement("button");
  b.className = "chip" + (k === currentAlnKey ? " active" : "");
  b.textContent = alnPretty[k] || `${alnsObj[k].id1} vs ${alnsObj[k].id2}`;
  b.onclick = () => {
    currentAlnKey = k;
    showAllAlnVars = false;
    alnSel.querySelectorAll(".chip").forEach(c => c.classList.remove("active"));
    b.classList.add("active");
    renderAlignment();
  };
  alnSel.appendChild(b);
});

function jumpToAlignmentPos(pos1, descText) {
  const box = document.getElementById("alnSequenceView");
  box.querySelectorAll(".aln-focus").forEach(el => el.classList.remove("aln-focus"));
  const target = document.getElementById(`aln-pos-${pos1}`) || box.querySelector(`[data-block-idx="${Math.floor((pos1 - 1) / 60)}"]`);
  if (target) {
    target.classList.add("aln-focus");
    target.scrollIntoView({ behavior: "smooth", block: "center" });
    document.getElementById("alnJumpInfo").textContent = descText || `Hizalama konumu #${pos1} vurgulandı.`;
  }
}

function renderAlignment() {
  if (!currentAlnKey || !alnsObj[currentAlnKey]) {
    document.getElementById("alnEmptyState").style.display = "block";
    document.getElementById("alnMainGrid").style.display = "none";
    return;
  }
  document.getElementById("alnEmptyState").style.display = "none";
  document.getElementById("alnMainGrid").style.display = "grid";

  const aln = alnsObj[currentAlnKey];
  document.getElementById("alnTitle").textContent = `${aln.id1}  vs  ${aln.id2}`;
  const srcNote = aln.source_file ? ` • Kaynak: ${aln.source_file.split(/[\\/]/).pop()}` : "";
  document.getElementById("alnSubtitle").textContent =
    `BioPython PairwiseAligner (${aln.mode || "global"}, skor=${fmt(aln.score, 1)}, uzunluk=${aln.alignment_length} bp)${srcNote}`;

  const sem = aln.dnabert2_semantics || {};
  const tiTvTxt = isNum(aln.ti_tv_ratio)
    ? aln.ti_tv_ratio.toFixed(2)
    : (aln.ti_count > 0 && aln.tv_count === 0 ? `∞ (${aln.ti_count} Ti / 0 Tv)` : "N/A");
  const cosExtra = isNum(sem.max_pool_cosine_similarity) ? ` (Max: ${fmt(sem.max_pool_cosine_similarity, 4)})` : "";
  const stats = [
    ["Özdeşlik / Korunan Seri", `%${fmt(aln.identity_pct, 2)} • Max ${aln.max_conserved_run || 0} bp`],
    ["DNABERT-2 Cos", `${fmt(sem.cosine_similarity, 4)}${cosExtra}`],
    ["SNP / InDel", `${aln.snp_count} / ${aln.indel_count} (Ins:${aln.ins_count || 0}, Del:${aln.del_count || 0})`],
    ["Ti / Tv Oranı", tiTvTxt],
    ["Jukes-Cantor (p-dist)", `${isNum(aln.jukes_cantor_distance) ? aln.jukes_cantor_distance.toFixed(4) : "N/A"} (${fmt(aln.p_distance, 4)})`],
    ["Kodon (Mis/Syn/Non/FS)", `${aln.missense || 0} / ${aln.synonymous || 0} / ${aln.nonsense || 0} / ${aln.frameshift || 0}`]
  ];
  document.getElementById("alnStatsGrid").innerHTML = stats.map(([l, v]) =>
    `<div class="stat-box"><div class="l">${esc(l)}</div><div class="v" style="font-size:13px">${esc(v)}</div></div>`
  ).join("");

  // Sliding window similarity SVG
  const slideSvg = document.getElementById("alnSlideSvg");
  const slideHover = document.getElementById("alnSlideHover");
  const sl = aln.sliding_similarity;
  if (sl && sl.x && sl.x.length > 1) {
    const W = 560, H = 155, padL = 38, padR = 14, padT = 14, padB = 26;
    const minX = Math.min(...sl.x), maxX = Math.max(...sl.x);
    const xm = x => padL + ((x - minX) / Math.max(maxX - minX, 1)) * (W - padL - padR);
    const ym = y => H - padB - (Math.max(0, Math.min(100, y)) / 100) * (H - padT - padB);
    const pts = sl.x.map((x, i) => `${xm(x).toFixed(1)},${ym(sl.y[i]).toFixed(1)}`).join(" ");
    const area = `${xm(minX).toFixed(1)},${H - padB} ${pts} ${xm(maxX).toFixed(1)},${H - padB}`;
    const yAvg = ym(aln.identity_pct);

    slideSvg.innerHTML = `
      <rect x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="#0B1120" stroke="#1F2D46" rx="6"/>
      <line x1="${padL}" y1="${yAvg.toFixed(1)}" x2="${W - padR}" y2="${yAvg.toFixed(1)}" stroke="#D2FF00" stroke-dasharray="4 3" stroke-width="1" opacity="0.7"/>
      <polygon points="${area}" fill="#34D399" fill-opacity="0.18"/>
      <polyline points="${pts}" fill="none" stroke="#34D399" stroke-width="2.1"/>
      <text x="${padL - 5}" y="${padT + 8}" fill="#94A3B8" font-size="9" text-anchor="end">100%</text>
      <text x="${padL - 5}" y="${ym(50).toFixed(1)}" fill="#94A3B8" font-size="9" text-anchor="end">50%</text>
      <text x="${padL - 5}" y="${H - padB}" fill="#94A3B8" font-size="9" text-anchor="end">0%</text>
      <text x="${W - padR - 4}" y="${Math.max(padT + 10, yAvg - 4).toFixed(1)}" fill="#D2FF00" font-size="9" text-anchor="end">Ort: %${fmt(aln.identity_pct, 1)}</text>
      <text x="${W / 2}" y="${H - 6}" fill="#94A3B8" font-size="9.5" text-anchor="middle">Hizalama Pozisyonu (bp) • Kayan Pencere: ${sl.window} bp</text>
      <line id="alnSlCross" x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#FFF" stroke-width="1" stroke-dasharray="3 2" opacity="0"/>
      <circle id="alnSlDot" cx="0" cy="0" r="4" fill="#34D399" stroke="#FFF" stroke-width="1.2" opacity="0"/>
      <rect id="alnSlHit" x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="transparent" style="cursor:pointer"/>
    `;
    const slHit = document.getElementById("alnSlHit");
    const slCross = document.getElementById("alnSlCross");
    const slDot = document.getElementById("alnSlDot");
    let lastBestPos = sl.x[0];
    slHit.addEventListener("mousemove", e => {
      const rect = slideSvg.getBoundingClientRect();
      const svgX = ((e.clientX - rect.left) / rect.width) * W;
      const targetX = minX + ((svgX - padL) / (W - padL - padR)) * (maxX - minX);
      let bi = 0, bd = Infinity;
      for (let i = 0; i < sl.x.length; i++) {
        const d = Math.abs(sl.x[i] - targetX);
        if (d < bd) { bd = d; bi = i; }
      }
      lastBestPos = Math.round(sl.x[bi]);
      slCross.setAttribute("x1", xm(sl.x[bi])); slCross.setAttribute("x2", xm(sl.x[bi])); slCross.setAttribute("opacity", "0.75");
      slDot.setAttribute("cx", xm(sl.x[bi])); slDot.setAttribute("cy", ym(sl.y[bi])); slDot.setAttribute("opacity", "1");
      slideHover.textContent = `Pozisyon ~${lastBestPos} bp | Yerel Özdeşlik (${sl.window} bp pencere): %${fmt(sl.y[bi], 1)}`;
    });
    slHit.addEventListener("mouseleave", () => {
      slCross.setAttribute("opacity", "0"); slDot.setAttribute("opacity", "0");
    });
    slHit.addEventListener("click", () => {
      jumpToAlignmentPos(lastBestPos, `Kayan pencere grafiğinden #${lastBestPos} bp bloğuna atlandı.`);
    });
  } else {
    slideSvg.innerHTML = `<text x="280" y="78" fill="#94A3B8" text-anchor="middle" font-size="11.5">Kayan pencere benzerlik verisi yok.</text>`;
  }

  // Biophysics Comparison Table: stats1 vs stats2
  const s1 = aln.stats1 || {};
  const s2 = aln.stats2 || {};
  const bioRows = [
    ["Uzunluk (bp)", s1.length, s2.length, 0, ""],
    ["GC Oranı (%)", s1.gc_pct, s2.gc_pct, 2, "%"],
    ["Tm-NN indeksi (°C)", s1.tm_c, s2.tm_c, 2, "°C"],
    ["Moleküler Ağırlık (kDa)", s1.mw_kda, s2.mw_kda, 2, " kDa"],
    ["Hidrojen Bağı", s1.h_bonds, s2.h_bonds, 0, ""],
    ["CpG O/E", s1.cpg_oe, s2.cpg_oe, 3, ""],
    ["3-mer Entropi (bit)", s1.entropy_3mer, s2.entropy_3mer, 3, ""]
  ];
  document.getElementById("alnBioCompare").innerHTML = `
    <table>
      <thead><tr><th>Biyofizik Ölçütü</th><th>${esc(aln.id1)}</th><th>${esc(aln.id2)}</th><th>Fark (Δ)</th></tr></thead>
      <tbody>
        ${bioRows.map(([lbl, v1, v2, dec, unit]) => {
          const diff = (isNum(v1) && isNum(v2)) ? (v2 - v1) : null;
          const dCol = diff === null || Math.abs(diff) < 1e-9 ? "var(--muted)" : (diff > 0 ? "var(--emerald)" : "var(--coral)");
          return `<tr>
            <td>${esc(lbl)}</td>
            <td style="font-family:monospace">${isNum(v1) ? v1.toFixed(dec) + unit : "—"}</td>
            <td style="font-family:monospace">${isNum(v2) ? v2.toFixed(dec) + unit : "—"}</td>
            <td style="font-family:monospace;font-weight:700;color:${dCol}">${diff !== null ? (diff >= 0 ? "+" : "") + diff.toFixed(dec) + unit : "—"}</td>
          </tr>`;
        }).join("")}
      </tbody>
    </table>
  `;

  // Optional DNABERT-2 Per-SNP MLM Scoring summary (when populated by backend-fixer)
  const mlmWrap = document.getElementById("alnSnpMlmWrap");
  const snpMlm = aln.dnabert2_snp_mlm;
  if (snpMlm && snpMlm.scored_count > 0) {
    mlmWrap.style.display = "block";
    const topSnp = snpMlm.top_impact_snp;
    const topTxt = topSnp ? `#${topSnp.pos} ${topSnp.b1}→${topSnp.b2} (ΔPLL ${fmtSigned(topSnp.delta_pll, 3)})` : "—";
    mlmWrap.innerHTML = `
      <div style="font-size:12.5px;font-weight:700;margin-bottom:6px;color:var(--volt);">DNABERT-2 SNP Bazlı Sıfır-Atış MLM Özeti (${snpMlm.scored_count}/${snpMlm.total_snps} SNP)</div>
      <div class="stat-grid" style="margin-top:0;">
        <div class="stat-box"><div class="l">Ort / Min ΔPLL</div><div class="v" style="font-size:12.5px">${fmtSigned(snpMlm.mean_delta_pll, 3)} / ${fmtSigned(snpMlm.min_delta_pll, 3)}</div></div>
        <div class="stat-box"><div class="l">Ort Yerel L2</div><div class="v" style="font-size:12.5px">${fmt(snpMlm.mean_local_l2, 4)}</div></div>
        <div class="stat-box"><div class="l">En Yüksek Etki • BPE Kayması</div><div class="v" style="font-size:12px">${esc(topTxt)} • ${snpMlm.bpe_shift_count || 0}</div></div>
      </div>
    `;
  } else {
    mlmWrap.style.display = "none";
    mlmWrap.innerHTML = "";
  }

  // Chunked 60-bp alignment viewer with addressable spans (escaped \n inside raw template!)
  const A = aln.aligned_a || "", B = aln.aligned_b || "";
  const blocks = [];
  for (let start = 0; start < A.length; start += 60) {
    let l1 = "", mid = "", l2 = "";
    const end = Math.min(A.length, start + 60);
    for (let i = start; i < end; i++) {
      const ca = A[i], cb = B[i];
      const pos1 = i + 1;
      if (ca === cb) {
        l1 += ca; mid += "|"; l2 += cb;
      } else if (ca === "-" || cb === "-") {
        l1 += `<span id="aln-pos-${pos1}" class="gap" title="Konum #${pos1}: ${ca} → ${cb}">${ca}</span>`;
        mid += " ";
        l2 += `<span class="gap" title="Konum #${pos1}: ${ca} → ${cb}">${cb}</span>`;
      } else {
        l1 += `<span id="aln-pos-${pos1}" class="snp" title="Konum #${pos1}: ${ca} → ${cb}">${ca}</span>`;
        mid += "·";
        l2 += `<span class="snp" title="Konum #${pos1}: ${ca} → ${cb}">${cb}</span>`;
      }
    }
    const posTag = String(start + 1).padStart(4, " ");
    const bIdx = Math.floor(start / 60);
    blocks.push(`<div class="aln-block" data-block-idx="${bIdx}">${posTag}  ${l1}\n      ${mid}\n      ${l2}</div>`);
  }
  document.getElementById("alnSequenceView").innerHTML = blocks.join("");

  // Variant Table with click-to-jump + optional MLM ΔPLL column
  const allVars = aln.variants || [];
  const totalVarCount = aln.total_variants || allVars.length;
  const hasPerSnpMlm = allVars.some(v => v.mlm_score && isNum(v.mlm_score.delta_pll));
  const shownVars = showAllAlnVars ? allVars : allVars.slice(0, 50);

  const btnShowAll = document.getElementById("btnAlnShowAll");
  if (allVars.length > 50) {
    btnShowAll.style.display = "inline-block";
    btnShowAll.textContent = showAllAlnVars ? "İlk 50'yi Göster" : `Tümünü Göster (${allVars.length})`;
  } else {
    btnShowAll.style.display = "none";
  }

  document.getElementById("alnVarDesc").textContent =
    `Gösterilen: ${shownVars.length} / ${totalVarCount} varyant — bir satıra tıklayarak soldaki hizalamada tam konumuna atlayın.`;

  document.getElementById("alnVarHeadRow").innerHTML = hasPerSnpMlm
    ? `<th>Pozisyon</th><th>Değişim</th><th>Tür</th><th>Kodon / AA Etkisi</th><th>MLM ΔPLL</th>`
    : `<th>Pozisyon</th><th>Değişim</th><th>Tür</th><th>Kodon / AA Etkisi</th>`;

  const tbody = document.querySelector("#alnVarTable tbody");
  tbody.innerHTML = shownVars.map(v => {
    const mlmCell = hasPerSnpMlm
      ? `<td style="font-family:monospace;font-weight:700;color:${v.mlm_score && v.mlm_score.delta_pll < 0 ? "var(--coral)" : "var(--emerald)"}">${v.mlm_score ? fmtSigned(v.mlm_score.delta_pll, 2) : "—"}</td>`
      : "";
    return `
      <tr data-jump="${v.pos}" data-desc="${esc(`#${v.pos} ${v.b1}→${v.b2} (${v.sub_type}) | ${v.effect}`)}">
        <td style="font-family:monospace">#${v.pos}</td>
        <td style="font-family:monospace;font-weight:700;color:${v.kind === "SNP" ? "var(--volt)" : "var(--coral)"}">${esc(v.b1)} → ${esc(v.b2)}</td>
        <td>${esc(v.sub_type)}</td>
        <td>${esc(v.effect)}</td>
        ${mlmCell}
      </tr>
    `;
  }).join("") || `<tr><td colspan="${hasPerSnpMlm ? 5 : 4}" style="color:var(--muted);text-align:center;">Farklılık bulunmadı.</td></tr>`;

  tbody.querySelectorAll("tr[data-jump]").forEach(tr => {
    tr.onclick = () => {
      tbody.querySelectorAll("tr").forEach(r => r.classList.remove("selected"));
      tr.classList.add("selected");
      jumpToAlignmentPos(Number(tr.dataset.jump), tr.dataset.desc);
    };
  });
}

document.getElementById("btnAlnShowAll").onclick = () => {
  showAllAlnVars = !showAllAlnVars;
  renderAlignment();
};
renderAlignment();
</script>
</body>
</html>
"""


def generate_interactive_dashboard(bundle: Dict[str, Any], out_path: Path) -> Path:
    """Build a standalone, offline-ready 3D interactive genomic dashboard HTML."""
    payload = _compact_bundle_for_web(bundle)
    # Safely embed strict JSON inside HTML <script>
    json_str = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    html_doc = HTML_TEMPLATE.replace("__BIOPLATFORM_DATA_JSON__", json_str)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
