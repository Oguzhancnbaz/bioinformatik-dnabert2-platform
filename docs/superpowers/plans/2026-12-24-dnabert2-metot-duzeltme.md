# DNABERT-2 Metot Düzeltmesi Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** DNABERT-2 varyant skorlamasını BPE tokenizasyon kaymasından arındırmak, sınıflandırma metriklerini gen-bazlı tutulan bölmeyle yeniden üretmek, depoyu kurulabilir/lisanslı/kişisel veriden arındırılmış hâle getirmek ve düzeltmelerin etkisini görselleştirmek.

**Architecture:** Yeni *saf* değerlendirme mantığı (gruplanmış bölme, ROC-AUC, Mann-Whitney) yalnızca `numpy`'a dayanan ayrı bir `evaluation.py` modülüne konur; böylece hem GPU ortamında (Conda `dna`, Python 3.8) hem render ortamında (Python 3.14) test edilebilir. Skorlama motoru (`dnabert_engine.py`) bu modülü kullanır ve manşet metriği, ref/mut pencerelerinin *tamamı* maskelenip bp'ye bölünen olabilirlik yoğunluğuna çevirir. Görselleştirme ve dashboard, bundle'da yeni anahtar yoksa boş panel çizerek geriye dönük uyumlu kalır.

**Tech Stack:** Python 3.8 (Conda `dna`: torch 1.13.1+cu117, transformers 4.29.2, peft 0.3.0, scikit-learn 1.2.2, scipy 1.10.1, biopython 1.83) · Python 3.14 (numpy 2.5.4, matplotlib 3.11.2, biopython 1.88, requests 2.34.2) · `unittest`

**Spec:** [docs/superpowers/specs/2026-12-24-dnabert2-metot-duzeltme-design.md](../specs/2026-12-24-dnabert2-metot-duzeltme-design.md)

## Global Constraints

- Test paketi `-W error` ile **sıfır uyarı** zorunluluğunda geçmeli; her iki ortamda da çalışmalı.
- Render ortamında (Python 3.14) **scipy ve scikit-learn yoktur**. Render yolunda çalışan hiçbir kod bunları içe aktaramaz.
- GPU ortamında (Conda `dna`) **matplotlib yoktur**. Compute yolunda çalışan hiçbir kod matplotlib içe aktaramaz.
- VRAM bütçesi: NVIDIA GTX 1650, 4 GB. Batch boyutu `study_config.json`'daki `batch_size` değerini aşmamalı.
- `analysis_bundle.json` **NaN/Inf içermemeli** (mevcut `_safe_float` sözleşmesi korunur).
- Hiçbir üretilen çıktıda mutlak kullanıcı yolu (`C:\Users\<ad>\...`) bulunmamalı.
- Mevcut JSON anahtarları silinmez; yalnızca eklenir veya yeniden adlandırılıp eski adı korunur (`tm_c` anahtarı aynen kalır).
- Varsayılan gen paneli, klinik varyant listesi ve ISM lokusu değiştirilmez.

## Review Focus

Spec'in ima ettiği ama hiçbir görevin doğal akışında sınanmayan, kullanıcıyı en çok ısırabilecek girdi sınıfları (her biri sahibi olan göreve test olarak eklendi):

1. **Eski bundle ile `--render-only`** — yeni anahtarlar (`variant_discrimination`, `split_strategy`, `tm_method`) yokken render çökmemeli, boş panel çizmeli. → Görev 9, Görev 10.
2. **3'ten az genli özel panel** (`--genes TP53=NM_000546.6`) — gruplanmış bölme için yeterli grup yok; `status` döndürmeli, çökmemeli. → Görev 1, Görev 3.
3. **Dizi kenarındaki varyant** (ilk ve son nükleotit) — pencere kırpılırken ref/mut eşit uzunlukta kalmalı, bp-normalizasyonu bozulmamalı. → Görev 2.
4. **Tek sınıflı ayrım girdisi** — ISM'de tüm varyantlar sessizse ROC-AUC tanımsız; `None`/`status` dönmeli, NaN yazmamalı. → Görev 1, Görev 5.
5. **ATGC dışı karakter (`N`)** içeren dizi — Tm ve skorlama yolları çökmemeli. → Görev 6.

---

## Dosya Yapısı

| Dosya | Sorumluluk | Durum |
| :--- | :--- | :--- |
| `src/bioplatform/evaluation.py` | Saf (numpy-only) değerlendirme: gruplanmış bölme indeksleri, ROC-AUC, Mann-Whitney U | **Yeni** |
| `src/bioplatform/dnabert_engine.py` | Tam-pencere PLL skorlaması, gen-gruplu problar, ayrım analizi | Değişiyor |
| `src/bioplatform/lora_benchmark.py` | Gen-ayrık LoRA bölmesi, yol gizliliği | Değişiyor |
| `src/bioplatform/genomics.py` | Tm yöntem etiketi, `tm_nn_40bp` | Değişiyor |
| `src/bioplatform/stage_compute.py` | Yeni blokların bundle/CSV'ye bağlanması | Değişiyor |
| `src/bioplatform/visualizations.py` | Figür 2D/3A güncellemesi, yeni Figür 06 | Değişiyor |
| `src/bioplatform/web_dashboard.py` | 5. sekme, göreli yollar | Değişiyor |
| `src/bioplatform/report_generator.py` | Göreli yollar, yeni bulgu bölümleri | Değişiyor |
| `src/bioplatform/config.py` | Taşınabilir yorumlayıcı keşfi, göreli yol yardımcısı | Değişiyor |
| `tests/test_bioplatform.py` | Tüm yeni davranışların testleri | Değişiyor |
| `requirements.txt`, `requirements-gpu.txt`, `environment-dna.yml`, `LICENSE` | Kurulabilirlik ve lisans | **Yeni** |

Test komutları (her görevde kullanılır):
- Render: `.\.venv\Scripts\python.exe -W error -m unittest discover -s tests -v`
- GPU: `conda run -n dna python -m unittest discover -s tests -v`

---

### Task 1: Saf değerlendirme modülü (`evaluation.py`)

Gruplanmış bölme ve ayrım istatistikleri yalnızca `numpy` ile yazılır; böylece scipy/sklearn'ün bulunmadığı render ortamında da test edilebilir ve yeni kod bu bağımlılıkları eklemez.

**Files:**
- Create: `src/bioplatform/evaluation.py`
- Test: `tests/test_bioplatform.py` (yeni `TestEvaluationPrimitives` sınıfı)

**Interfaces:**
- Consumes: yok (yalnızca `numpy`, `math`)
- Produces:
  - `grouped_split_indices(groups: Sequence[str], labels: Sequence[int], n_splits: int = 5, seed: int = 42) -> Dict[str, Any]` — `{"status": "ok"|"insufficient_groups", "folds": [(train_idx, test_idx), ...], "strategy": "leave_one_group_out"|"stratified_group_kfold", "skipped_folds": int, "n_groups": int}`. Hiçbir grup aynı anda train ve test'te yer almaz. Tek sınıflı test katları atlanır ve `skipped_folds`'a sayılır. 3'ten az grup → `status="insufficient_groups"`, `folds=[]`.
  - `roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> Optional[float]` — rank tabanlı (bağlar için ortalama rank). Tek sınıf → `None`.
  - `mann_whitney_u(a: Sequence[float], b: Sequence[float]) -> Tuple[Optional[float], Optional[float]]` — bağ düzeltmeli normal yaklaşım, çift yönlü p. Her iki grup da ≥3 eleman değilse `(None, None)`.
  - `disjoint_group_partition(groups: Sequence[str], labels: Sequence[int], seed: int = 42) -> Optional[Dict[str, List[int]]]` — gen-ayrık train/val/test indeksleri; her bölmede iki sınıf da bulunmalı, sağlanamazsa `None`.

- [ ] **Step 1: Write the failing tests**

```python
class TestEvaluationPrimitives(unittest.TestCase):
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestEvaluationPrimitives -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'bioplatform.evaluation'`

- [ ] **Step 3: Implement the four functions in `src/bioplatform/evaluation.py`**

ROC-AUC rank formülüyle: `auc = (sum_ranks_pos - n_pos*(n_pos+1)/2) / (n_pos*n_neg)`, bağlarda ortalama rank. Mann-Whitney için aynı rank toplamı, bağ düzeltmeli varyans ve `math.erfc` ile çift yönlü p. `grouped_split_indices`: grup sayısı ≤ `n_splits` ise leave-one-group-out, aksi hâlde grupları sınıf dengesine göre `n_splits` kovaya dağıt.

- [ ] **Step 4: Run tests in both environments to verify they pass**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestEvaluationPrimitives -v`
Then: `conda run -n dna python -m unittest tests.test_bioplatform.TestEvaluationPrimitives -v`
Expected: her ikisinde de PASS

- [ ] **Step 5: Cross-check `roc_auc` against scikit-learn in the GPU environment**

Run: `conda run -n dna python -c "import sys;sys.path.insert(0,'src');import numpy as np;from sklearn.metrics import roc_auc_score;from bioplatform.evaluation import roc_auc;rng=np.random.default_rng(0);y=rng.integers(0,2,300);s=rng.normal(size=300)+y*0.7;print(abs(roc_auc_score(y,s)-roc_auc(y,s)))"`
Expected: `< 1e-9`

- [ ] **Step 6: Commit**

```bash
git add src/bioplatform/evaluation.py tests/test_bioplatform.py
git commit -m "add numpy-only grouped split and discrimination primitives"
```

---

### Task 2: Tokenizasyondan bağımsız varyant skorlaması

**Files:**
- Modify: `src/bioplatform/dnabert_engine.py`
- Test: `tests/test_bioplatform.py` (`TestVariantScoringContract`)

**Interfaces:**
- Consumes: yok
- Produces: `DNABERT2Engine.score_variant_zero_shot(...)` dönüşüne eklenen alanlar — `delta_pll_per_bp_window: float`, `delta_pll_per_token: float`, `delta_pll_core_raw: float` (eski `delta_pll` değerinin yeni adı), `scoring_method: str = "full_window_masked_pll_per_bp"`, `window_pll_ref: float`, `window_pll_mut: float`, `n_window_tokens_ref: int`, `n_window_tokens_mut: int`. Mevcut `delta_pll`, `delta_pll_per_bp`, `bpe_boundary_shift`, `local_*` alanları korunur.

Yeni özel metot: `_compute_window_pll(window_seq: str) -> Dict[str, float]` — penceredeki *tüm* özel-olmayan tokenları tek batch'te maskeleyip log-olabilirlik toplar; `{"pll_sum", "n_tokens", "n_bp"}` döndürür.

- [ ] **Step 1: Write the failing test**

Torch gerektirmeyen sözleşme testi: skorlama çıktısının şeması ve bp-normalizasyonunun tutarlılığı sahte (stub) bir motorla sınanır — gerçek GPU testi Görev 11'deki tam koşumla yapılır.

```python
class TestVariantScoringContract(unittest.TestCase):
    def test_window_pll_normalisation_is_length_matched(self) -> None:
        # ref ve mut pencereleri aynı bp uzunluğunda olmali ki bp-normalizasyonu kiyaslanabilsin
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestVariantScoringContract -v`
Expected: FAIL — `ImportError: cannot import name 'window_bp_normalise'`

- [ ] **Step 3: Add `window_bp_normalise(pll_sum: float, n_bp: int) -> float` and `variant_window_bounds(pos0: int, seq_len: int, radius: int) -> Tuple[int, int, int]` to `src/bioplatform/evaluation.py`**

`variant_window_bounds`, `score_variant_zero_shot` içindeki mevcut `lo`/`hi`/`local_center` hesabının çıkarılmış hâlidir; dizi kenarlarında kırpma yapar ve merkezi pencereye göre döndürür.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestVariantScoringContract -v`
Expected: PASS

- [ ] **Step 5: Implement `_compute_window_pll` and rewire `score_variant_zero_shot` in `src/bioplatform/dnabert_engine.py`**

`score_variant_zero_shot`, `variant_window_bounds` kullanır; `_compute_window_pll`'i ref ve mut pencereleri için çağırır; `delta_pll_per_bp_window = window_bp_normalise(pll_mut) - window_bp_normalise(pll_ref)`; eski çekirdek hesabı korunur ama `delta_pll_core_raw` adıyla yazılır. Maskeleme, mevcut `_compute_local_pll`'deki tek-batch kalıbını izler; satır sayısı pencere token sayısı kadardır.

- [ ] **Step 6: Switch `top_impact_snp` to the new headline metric**

`score_alignment_snps_mlm` içindeki `min(scored_rows, key=lambda r: r["delta_pll"])` → `delta_pll_per_bp_window`. Özet alanlara `mean_delta_pll_per_bp_window` eklenir.

- [ ] **Step 7: Verify the engine still imports under the GPU environment**

Run: `conda run -n dna python -c "import sys;sys.path.insert(0,'src');from bioplatform.dnabert_engine import DNABERT2Engine;print('import ok')"`
Expected: `import ok`

- [ ] **Step 8: Commit**

```bash
git add src/bioplatform/evaluation.py src/bioplatform/dnabert_engine.py tests/test_bioplatform.py
git commit -m "score variants on full-window masked PLL normalised per bp"
```

---

### Task 3: Gen-gruplu dondurulmuş problar

**Files:**
- Modify: `src/bioplatform/dnabert_engine.py`
- Test: `tests/test_bioplatform.py` (`TestGroupedProbeContract`)

**Interfaces:**
- Consumes: `grouped_split_indices` (Görev 1)
- Produces: `analyze_gene_manifold(...)` içindeki `linear_probe_cds_vs_utr` ve `linear_probe_gene_family` sözlüklerine eklenen alanlar — `split_strategy: str`, `n_groups: int`, `skipped_folds: int`, ve kıyas için `leaky_random_cv: {"accuracy", "macro_f1", "mcc", "roc_auc"}` (eski `StratifiedKFold` sonucu, yalnızca metot-doğrulama figüründe kullanılmak üzere).

- [ ] **Step 1: Write the failing test**

```python
class TestGroupedProbeContract(unittest.TestCase):
    def test_probe_result_schema_declares_split_strategy(self) -> None:
        from bioplatform.evaluation import summarise_probe_split
        res = summarise_probe_split(
            groups=["TP53"] * 6 + ["HBB"] * 6 + ["HBD"] * 6 + ["INS"] * 6,
            labels=[1, 1, 1, 0, 0, 0] * 4, n_splits=4, seed=42,
        )
        self.assertEqual(res["status"], "ok")
        self.assertIn(res["split_strategy"], ("leave_one_group_out", "stratified_group_kfold"))
        self.assertEqual(res["n_groups"], 4)
        self.assertIsInstance(res["skipped_folds"], int)

    def test_probe_degrades_on_two_gene_panel(self) -> None:
        from bioplatform.evaluation import summarise_probe_split
        res = summarise_probe_split(["TP53"] * 6 + ["HBB"] * 6, [1, 1, 1, 0, 0, 0] * 2, n_splits=5, seed=42)
        self.assertEqual(res["status"], "insufficient_groups")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestGroupedProbeContract -v`
Expected: FAIL — `ImportError: cannot import name 'summarise_probe_split'`

- [ ] **Step 3: Implement `summarise_probe_split(groups, labels, n_splits, seed) -> Dict[str, Any]` in `src/bioplatform/evaluation.py`**

`grouped_split_indices`'i sarar ve `{"status", "split_strategy", "n_groups", "skipped_folds", "folds"}` döndürür.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestGroupedProbeContract -v`
Expected: PASS

- [ ] **Step 5: Rewire both probes in `analyze_gene_manifold`**

`_eval_binary_probe` ve gen-ailesi probu, pencere meta verisindeki `gene` alanını grup olarak kullanacak şekilde `summarise_probe_split` üzerinden katlara ayrılır. Eski `StratifiedKFold` sonucu ayrıca hesaplanıp `leaky_random_cv` altına yazılır. `pooling_comparison` da gruplanmış bölmeyi kullanır.

- [ ] **Step 6: Commit**

```bash
git add src/bioplatform/evaluation.py src/bioplatform/dnabert_engine.py tests/test_bioplatform.py
git commit -m "hold out whole genes in frozen probe cross-validation"
```

---

### Task 4: Gen-ayrık LoRA bölmesi

**Files:**
- Modify: `src/bioplatform/lora_benchmark.py`
- Test: `tests/test_bioplatform.py` (`TestLoraSplitHygiene`)

**Interfaces:**
- Consumes: `disjoint_group_partition` (Görev 1)
- Produces: `_build_cds_utr_dataset(...)` artık `Tuple[List[str], List[int], List[str]]` döndürür (üçüncü eleman: pencere başına gen sembolü). `run_lora_cds_vs_utr_benchmark(...)` sonucuna `split_strategy: "group_shuffle_by_gene"`, `train_genes/val_genes/test_genes: List[str]` eklenir; aynı alanlar `metrics.json`'a yazılır.

- [ ] **Step 1: Write the failing test**

```python
class TestLoraSplitHygiene(unittest.TestCase):
    def test_dataset_returns_gene_groups_aligned_with_sequences(self) -> None:
        from bioplatform.lora_benchmark import _build_cds_utr_dataset
        genes = [_fake_gene("TP53", cds=(60, 400)), _fake_gene("HBB", cds=(50, 330))]
        seqs, labels, groups = _build_cds_utr_dataset(genes)
        self.assertEqual(len(seqs), len(labels))
        self.assertEqual(len(seqs), len(groups))
        self.assertEqual(set(groups), {"TP53", "HBB"})
        self.assertEqual(set(labels), {0, 1})
```

`_fake_gene(symbol, cds)` test yardımcısı, mevcut `_build_edge_case_bundle` kalıbını izleyerek `sequence` ve `regions.cds` alanlarını üretir.

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n dna python -m unittest tests.test_bioplatform.TestLoraSplitHygiene -v`
Expected: FAIL — `ValueError: not enough values to unpack` (iki değer dönüyor)

- [ ] **Step 3: Add the gene group list to `_build_cds_utr_dataset` and replace the random split**

`train_test_split` çağrıları `disjoint_group_partition` ile değiştirilir. Bölme kurulamazsa (ör. 3'ten az gen) sonuç `status="skipped_insufficient_groups"` ile döner ve LoRA eğitimi atlanır.

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n dna python -m unittest tests.test_bioplatform.TestLoraSplitHygiene -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/bioplatform/lora_benchmark.py tests/test_bioplatform.py
git commit -m "split LoRA train/val/test by gene instead of at random"
```

---

### Task 5: Varyant ayrım analizi

**Files:**
- Modify: `src/bioplatform/dnabert_engine.py`, `src/bioplatform/stage_compute.py`
- Test: `tests/test_bioplatform.py` (`TestVariantDiscrimination`)

**Interfaces:**
- Consumes: `roc_auc`, `mann_whitney_u` (Görev 1)
- Produces: `build_variant_discrimination(ism_records: List[Dict], clinical_variants: List[Dict]) -> Dict[str, Any]` — `src/bioplatform/evaluation.py` içinde. Dönüş: her metrik adı için `{"roc_auc": Optional[float], "mann_whitney_u": Optional[float], "mann_whitney_p": Optional[float], "n_positive": int, "n_negative": int}`; ayrıca `status` ve `metrics_ranked: List[str]`. Bundle'a `variant_discrimination` anahtarı olarak yazılır; CSV olarak `results/tables/varyant_ayrim_metrikleri.csv`.

- [ ] **Step 1: Write the failing test**

```python
class TestVariantDiscrimination(unittest.TestCase):
    def test_ranks_metrics_and_reports_counts(self) -> None:
        from bioplatform.evaluation import build_variant_discrimination
        recs = (
            [{"consequence": "Missense", "l2_shift": 0.9, "delta_pll_per_bp_window": -0.8} for _ in range(6)]
            + [{"consequence": "Synonymous", "l2_shift": 0.2, "delta_pll_per_bp_window": 0.1} for _ in range(6)]
        )
        res = build_variant_discrimination(recs, [])
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["metrics"]["l2_shift"]["n_positive"], 6)
        self.assertEqual(res["metrics"]["l2_shift"]["n_negative"], 6)
        self.assertAlmostEqual(res["metrics"]["l2_shift"]["roc_auc"], 1.0, places=6)
        self.assertEqual(res["metrics_ranked"][0], "l2_shift")

    def test_single_class_returns_status_not_nan(self) -> None:
        from bioplatform.evaluation import build_variant_discrimination
        recs = [{"consequence": "Synonymous", "l2_shift": 0.2, "delta_pll_per_bp_window": 0.1} for _ in range(6)]
        res = build_variant_discrimination(recs, [])
        self.assertEqual(res["status"], "insufficient_classes")
        self.assertEqual(res["metrics"], {})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestVariantDiscrimination -v`
Expected: FAIL — `ImportError: cannot import name 'build_variant_discrimination'`

- [ ] **Step 3: Implement `build_variant_discrimination` in `src/bioplatform/evaluation.py`**

Pozitif sınıf = `Missense`/`Nonsense`, negatif = `Synonymous`. İşaret yönü metrik başına sabittir: sapma metriklerinde büyük = patojenik, olabilirlik metriklerinde küçük = patojenik (skor negatiflenerek ROC'a verilir). `metrics_ranked`, ROC-AUC'ye göre azalan sırada.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestVariantDiscrimination -v`
Expected: PASS

- [ ] **Step 5: Wire it into `run_compute_stage` and write the CSV**

Bundle'a `variant_discrimination` eklenir; `_write_csv` ile `results/tables/varyant_ayrim_metrikleri.csv` yazılır.

- [ ] **Step 6: Commit**

```bash
git add src/bioplatform/evaluation.py src/bioplatform/stage_compute.py tests/test_bioplatform.py
git commit -m "measure whether variant scores separate pathogenic from silent"
```

---

### Task 6: Tm yöntem etiketi

**Files:**
- Modify: `src/bioplatform/genomics.py`
- Test: `tests/test_bioplatform.py` (mevcut `TestGenomicsAndAlignment`'a ek)

**Interfaces:**
- Consumes: yok
- Produces: `compute_base_biophysics(...)` dönüşüne `tm_method: str` (`"nearest_neighbor"` | `"gc_approximation"`) ve `tm_nn_40bp: float` eklenir. `tm_c` anahtarı ve değeri uzun diziler için GC yaklaşımını taşır; kısa diziler için davranış değişmez.

- [ ] **Step 1: Write the failing test**

```python
    def test_tm_method_is_labelled_and_handles_ambiguous_bases(self) -> None:
        short = compute_base_biophysics("ATGCATGCATGCATGCATGC")
        self.assertEqual(short["tm_method"], "nearest_neighbor")
        long_seq = "ATGCATGCGG" * 60
        long_stats = compute_base_biophysics(long_seq)
        self.assertEqual(long_stats["tm_method"], "gc_approximation")
        self.assertGreater(long_stats["tm_nn_40bp"], 0.0)
        with_n = compute_base_biophysics("ATGCNNNNATGCATGCATGCNNNN")
        self.assertIn(with_n["tm_method"], ("nearest_neighbor", "gc_approximation"))
        self.assertFalse(math.isnan(with_n["tm_c"]))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestGenomicsAndAlignment.test_tm_method_is_labelled_and_handles_ambiguous_bases -v`
Expected: FAIL — `KeyError: 'tm_method'`

- [ ] **Step 3: Add the method label and 40-bp NN Tm to `compute_base_biophysics`**

Eşik: temizlenmiş dizi uzunluğu > 50 bp ise GC yaklaşımı, değilse NN. `tm_nn_40bp`, dizinin ilk 40 bp'si üzerinde `compute_tm_celsius` ile hesaplanır.

- [ ] **Step 4: Run the full suite to verify nothing regressed**

Run: `.\.venv\Scripts\python.exe -W error -m unittest discover -s tests -v`
Expected: tüm testler PASS

- [ ] **Step 5: Commit**

```bash
git add src/bioplatform/genomics.py tests/test_bioplatform.py
git commit -m "label which melting-temperature model each sequence used"
```

---

### Task 7: Kişisel yol temizliği

**Files:**
- Modify: `src/bioplatform/config.py`, `src/bioplatform/lora_benchmark.py`, `src/bioplatform/report_generator.py`, `src/bioplatform/web_dashboard.py`
- Test: `tests/test_bioplatform.py` (`TestOutputPrivacy`)

**Interfaces:**
- Consumes: yok
- Produces: `config.repo_relative(path: Path | str) -> str` — yolu `PROJECT_ROOT`'a göreli döndürür; dışarıdaysa yalnızca son iki bileşeni (`"<üst>/<ad>"`) döndürür, asla ev dizinini içermez.

- [ ] **Step 1: Write the failing test**

```python
class TestOutputPrivacy(unittest.TestCase):
    def test_repo_relative_strips_home_directory(self) -> None:
        from bioplatform.config import PROJECT_ROOT, repo_relative
        self.assertEqual(repo_relative(PROJECT_ROOT / "results" / "x.json"), "results/x.json")
        outside = repo_relative(Path.home() / "DNABERT_2" / "sample_data")
        self.assertNotIn(Path.home().name, outside)
        self.assertEqual(outside, "DNABERT_2/sample_data")

    def test_generated_outputs_contain_no_absolute_user_path(self) -> None:
        import re
        pattern = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+", re.IGNORECASE)
        for name in ("yorum.md", "results/genomik_dashboard.html", "results/analysis_bundle.json"):
            p = PROJECT_ROOT / name
            if p.exists():
                self.assertIsNone(pattern.search(p.read_text(encoding="utf-8")), f"{name} mutlak yol iceriyor")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestOutputPrivacy -v`
Expected: FAIL — `repo_relative` yok; ikinci test mevcut çıktılar yüzünden FAIL

- [ ] **Step 3: Implement `repo_relative` and route every emitted path through it**

`lora_benchmark.py`'deki adaptör yolu ve harici repo yolu, `report_generator.py`'deki rapor yolları, `web_dashboard.py`'deki kaynak dosya adları bu fonksiyondan geçer. `lora_benchmark.py:124` docstring'indeki sabit kullanıcı yolu da kaldırılır.

- [ ] **Step 4: Make interpreter discovery portable in `config.py`**

`find_conda_dna_python` ve `find_render_python`, mevcut adayların yanı sıra `CONDA_PREFIX`/`CONDA_EXE` köklerini ve `shutil.which` sonucunu dener; hiçbiri yoksa `sys.executable`'a düşer. `EXTERNAL_COMPARE_DIR` yoksa sessizce atlanır.

- [ ] **Step 5: Run the privacy test (second assertion still fails until Task 11 re-run)**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestOutputPrivacy.test_repo_relative_strips_home_directory -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/bioplatform/config.py src/bioplatform/lora_benchmark.py src/bioplatform/report_generator.py src/bioplatform/web_dashboard.py tests/test_bioplatform.py
git commit -m "keep absolute user paths out of generated outputs"
```

---

### Task 8: Bağımlılık dosyaları ve lisans

**Files:**
- Create: `requirements.txt`, `requirements-gpu.txt`, `environment-dna.yml`, `LICENSE`
- Modify: `README.md` (yalnızca kurulum bölümü)
- Test: `tests/test_bioplatform.py` (`TestPackagingManifests`)

**Interfaces:**
- Consumes: yok
- Produces: yok (yalnızca dosyalar)

- [ ] **Step 1: Write the failing test**

```python
class TestPackagingManifests(unittest.TestCase):
    def test_every_third_party_import_is_declared(self) -> None:
        declared = set()
        for name in ("requirements.txt", "requirements-gpu.txt"):
            for line in (PROJECT_ROOT / name).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith(("#", "-")):
                    declared.add(re.split(r"[=<>\[]", line)[0].strip().lower())
        aliases = {"bio": "biopython", "sklearn": "scikit-learn", "yaml": "pyyaml"}
        for mod in ("Bio", "numpy", "scipy", "sklearn", "matplotlib", "requests", "torch", "transformers", "peft"):
            self.assertIn(aliases.get(mod.lower(), mod.lower()), declared, f"{mod} bildirilmemis")

    def test_license_file_is_present_and_non_empty(self) -> None:
        text = (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT", text)
        self.assertGreater(len(text.strip()), 200)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestPackagingManifests -v`
Expected: FAIL — `FileNotFoundError: requirements.txt`

- [ ] **Step 3: Write the manifests with the versions measured on this machine**

`requirements.txt` (render, Python 3.14): `numpy==2.5.4`, `matplotlib==3.11.2`, `biopython==1.88`, `requests==2.34.2`.
`requirements-gpu.txt` (Conda `dna`, Python 3.8): `torch==1.13.1+cu117` (`--extra-index-url https://download.pytorch.org/whl/cu117`), `transformers==4.29.2`, `peft==0.3.0`, `einops==0.6.1`, `accelerate==0.20.3`, `scikit-learn==1.2.2`, `scipy==1.10.1`, `numpy==1.24.4`, `biopython==1.83`, `requests==2.32.4`.
`environment-dna.yml`: `python=3.8` + yukarıdaki pip bloğu.
`LICENSE`: MIT, telif sahibi `Oğuzhan Canbaz`, yıl `2026`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestPackagingManifests -v`
Expected: PASS

- [ ] **Step 5: Add an installation section to `README.md` naming both environments**

- [ ] **Step 6: Commit**

```bash
git add requirements.txt requirements-gpu.txt environment-dna.yml LICENSE README.md tests/test_bioplatform.py
git commit -m "make the project installable and license it"
```

---

### Task 9: Figürler — 2D/3A güncellemesi ve yeni Figür 06

**Files:**
- Modify: `src/bioplatform/visualizations.py`
- Test: `tests/test_bioplatform.py` (mevcut `TestVisualizationsEdgeCases`'e ek)

**Interfaces:**
- Consumes: bundle anahtarları `variant_discrimination`, `linear_probe_*.leaky_random_cv`, `linear_probe_*.split_strategy`
- Produces: `plot_method_validation(bundle: Dict[str, Any], out_path: Path) -> None`; `generate_all_figures` artık 6 yol döndürür (`06_metot_dogrulama.png` eklenir).

- [ ] **Step 1: Write the failing test**

```python
    def test_method_validation_figure_handles_missing_and_present_keys(self) -> None:
        from bioplatform.visualizations import generate_all_figures
        with tempfile.TemporaryDirectory() as td:
            legacy = _build_edge_case_bundle()          # yeni anahtarlar yok
            outs = generate_all_figures(legacy, Path(td))
            self.assertEqual(len(outs), 6)
            for p in outs:
                self.assertTrue(p.exists() and p.stat().st_size > 0)
            rich = _build_edge_case_bundle(with_optional_rich_fields=True)
            outs2 = generate_all_figures(rich, Path(td) / "rich")
            self.assertEqual(len(outs2), 6)
            for p in outs2:
                self.assertTrue(p.exists() and p.stat().st_size > 0)
```

`_build_edge_case_bundle(with_optional_rich_fields=True)`, `variant_discrimination` ve `leaky_random_cv` alanlarını da üretecek şekilde genişletilir.

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestVisualizationsEdgeCases -v`
Expected: FAIL — `ImportError: cannot import name 'plot_method_validation'` / `len(outs) == 5`

- [ ] **Step 3: Implement `plot_method_validation` with four panels**

(A) patojenik vs sessiz dağılımları + ROC eğrisi ve AUC, metrik başına; (B) ISM'in 135 varyantında Synonymous/Missense/Nonsense dağılımı; (C) BPE token sayısı farkı (x) ile `delta_pll_core_raw` (y) saçılımı — kirlenmenin doğrudan kanıtı; (D) rastgele-CV vs gen-held-out metrik kıyası. Mevcut palet sabitleri ve `_style_ax`/`_draw_empty_panel` kalıpları kullanılır; eksik anahtar varsa ilgili panel `_draw_empty_panel` ile "bu koşumda üretilmedi" yazar.

- [ ] **Step 4: Update Figure 2 Panel D and Figure 3 Panel A**

Figür 2D: çubuklar gen-held-out değerlerden çizilir; `leaky_random_cv` varsa yanına taralı/soluk "iyimser (kaçaklı)" çubuk eklenir. Figür 3A: manşet metrik `delta_pll_per_bp_window`; `bpe_boundary_shift` olan varyantların etiketine `⚠` eklenir ve eksen adı güncellenir.

- [ ] **Step 5: Run the visualization tests to verify they pass**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestVisualizationsEdgeCases -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/bioplatform/visualizations.py tests/test_bioplatform.py
git commit -m "show the tokenisation and leakage effects in the figures"
```

---

### Task 10: Dashboard metot-doğrulama sekmesi

**Files:**
- Modify: `src/bioplatform/web_dashboard.py`
- Test: `tests/test_bioplatform.py` (mevcut `TestWebDashboardAndReports`'a ek)

**Interfaces:**
- Consumes: `variant_discrimination`, `linear_probe_*.leaky_random_cv`
- Produces: dashboard HTML'inde `5. Metot Doğrulama` sekmesi

- [ ] **Step 1: Write the failing test**

```python
    def test_dashboard_renders_method_validation_tab_and_degrades(self) -> None:
        rich = _build_edge_case_bundle(with_optional_rich_fields=True)
        html = build_dashboard_html(rich)
        self.assertIn("Metot Doğrulama", html)
        _check_html_js_syntax_from_string(html)
        legacy = _build_edge_case_bundle()
        html2 = build_dashboard_html(legacy)      # yeni anahtarlar yok
        self.assertIn("Metot Doğrulama", html2)
        _check_html_js_syntax_from_string(html2)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestWebDashboardAndReports -v`
Expected: FAIL — `"Metot Doğrulama" not found`

- [ ] **Step 3: Add the fifth tab to `web_dashboard.py`**

Sekme, ayrım metriklerini ve rastgele-CV vs held-out kıyasını mevcut kart/SVG kalıplarıyla gösterir; sıfır-bağımlılık ilkesi korunur (harici CDN yok). Anahtar yoksa sekme "bu koşumda üretilmedi" kartı gösterir.

- [ ] **Step 4: Run the dashboard tests and the Node JS syntax check**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestWebDashboardAndReports -v`
Expected: PASS (JS sözdizimi kontrolü dahil)

- [ ] **Step 5: Commit**

```bash
git add src/bioplatform/web_dashboard.py tests/test_bioplatform.py
git commit -m "add a method-validation tab to the dashboard"
```

---

### Task 11: Tam yeniden koşum, rapor güncellemesi ve doğrulama

**Files:**
- Modify: `src/bioplatform/report_generator.py`, `README.md`, `yorum.md` (üretilir), `results/**` (üretilir)
- Test: `tests/test_bioplatform.py` (mevcut `TestGeneratedBundleAndCsvSchema` + `TestOutputPrivacy` tam hâli)

**Interfaces:**
- Consumes: Görev 1–10'un tamamı
- Produces: güncellenmiş `results/analysis_bundle.json`, 6 figür, 8 CSV, dashboard, `yorum.md`, `bilimsel_rapor.{tex,pdf}`

- [ ] **Step 1: Add the new findings to the report generator**

`yorum.md` ve LaTeX çıktısına iki bölüm eklenir: "Skorlama Metodu ve Tokenizasyon Sınırlaması" ve "Bölme Stratejisi ve Kaçak Kıyası". Her metrik, `split_strategy`/`scoring_method` alanıyla birlikte yazılır. 5' UTR'nin tek pencereyle temsil edildiği sınırlaması açıkça belirtilir.

- [ ] **Step 2: Run the full suite in both environments before the re-run**

Run: `.\.venv\Scripts\python.exe -W error -m unittest discover -s tests -v`
Then: `conda run -n dna python -m unittest discover -s tests -v`
Expected: her ikisinde de OK, sıfır uyarı

- [ ] **Step 3: Run the full pipeline on the GPU (background, ~15–25 min)**

Run: `python run_pipeline.py --open-dashboard` (arka planda)
Expected: "TÜM ÇALIŞMA HATTI BAŞARIYLA TAMAMLANDI!" ve `results/figures/` altında 6 PNG

- [ ] **Step 4: Verify the regenerated outputs**

Run: `.\.venv\Scripts\python.exe -W error -m unittest tests.test_bioplatform.TestOutputPrivacy tests.test_bioplatform.TestGeneratedBundleAndCsvSchema -v`
Expected: PASS — mutlak yol yok, şema tutarlı

- [ ] **Step 5: Confirm the headline numbers agree across bundle, CSV and report**

Run: bundle'daki `linear_probe_cds_vs_utr.roc_auc`, `lora_benchmark.test_metrics`, `variant_discrimination.metrics_ranked[0]` değerlerini `yorum.md` ve `results/tables/*.csv` ile karşılaştıran tek seferlik bir doğrulama betiği.
Expected: tüm kaynaklar aynı değerleri gösteriyor

- [ ] **Step 6: Update the README badges, findings table and methodological note with the new numbers**

Test rozeti yeni test sayısını, bulgu tablosu gen-held-out metrikleri gösterir. "Bilimsel & Metodolojik Not" bölümü tokenizasyon ve kaçak sınırlamalarını anlatır.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "regenerate all results with corrected scoring and gene-held-out splits"
```

---

## Self-Review

**1. Spec coverage:** 7.1 → Görev 2 + 5; 7.2 → Görev 1, 3, 4; 7.3 → Görev 6; 7.4 → Görev 7, 8; 7.5 → Görev 9, 10, 11; 7.6 yürütme sırası → görev sıralamasıyla birebir. 7.7'deki altı netleştirmenin hepsi bir göreve bağlı (`top_impact_snp` → Görev 2 Adım 6; `StratifiedGroupKFold` yedeği → Görev 1; LoRA bölmesi → Görev 4; `--render-only` uyumu → Görev 9 ve 10; `tm_c` korunması → Görev 6; iki yeni test → Görev 7 ve 4). Boşluk yok.

**2. Step scan:** Her adım tek ve kontrol edilebilir bir sonuç taşıyor. Gövde kodu yalnızca testlerde ve imzanın belirlemediği iki yerde (ROC rank formülü, Tm eşiği) verildi.

**3. Type consistency:** `grouped_split_indices` → `summarise_probe_split` → `analyze_gene_manifold` zinciri aynı `{"status", "split_strategy", "n_groups", "skipped_folds", "folds"}` sözleşmesini taşıyor. `_build_cds_utr_dataset`'in üçlü dönüşü yalnızca Görev 4'te tüketiliyor. `delta_pll_per_bp_window` adı Görev 2, 5, 9'da aynı.

**4. Review Focus:** Beş maddenin her biri bir görevin testine bağlandı (sırasıyla Görev 9/10, Görev 1/3, Görev 2, Görev 1/5, Görev 6).

**5. Proportion:** Plan ~420 satır, spec ~300 satır. Kod blokları ağırlıklı olarak test gövdeleri; uygulama gövdesi yazılmadı.
