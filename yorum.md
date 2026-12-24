# Çoklu Gen Biyofiziksel Analizi, Klinik Varyant Skorlaması ve DNABERT-2 Derin Genomik Çalışması

> **Otomatik Bilimsel Rapor** • Oluşturulma: `2026-12-25T00:09:57` • Donanım: `NVIDIA GeForce GTX 1650` (PyTorch `1.13.1+cu117`) • Model: `zhihan1996/DNABERT-2-117M`

## 1. Çalışmanın Amacı ve Yeniden Tasarım Mimarisi

Bu çalışma, bilgisayarda kurulu tüm bioinformatik ve derin öğrenme bileşenlerini (NCBI RefSeq GenBank + BioPython biyofizik/hizalama motoru, yerel `DNABERT_2` reposu ve `DNABERT-2-117M` CUDA ağırlıkları, `peft` LoRA adaptasyonu, `scikit-learn`/`scipy` istatistiksel analizi ve 3B interaktif görselleştirme) tek bir tekrarlanabilir boru hattında birleştirir.

Önceki prototip betiklerdeki üç kritik bilimsel sınır bu yeniden tasarımda giderilmiştir:
1. **GenBank CDS/UTR Farkındalığı:** Ham FASTA yerine NCBI GenBank kayıtları indirilerek `5' UTR`, `CDS`, `3' UTR` ve ekzon sınırları tam koordinatlarıyla ayrıştırılmış; kodon ve amino asit çevirileri gerçek okuma çerçevesinde yapılmıştır.
2. **DNABERT-2 Sıfır-Atış MLM & BPE Koordinat Hizalaması:** Tüm dizinin ortalamasını alıp tek nokta mutasyon sinyalini bastırmak yerine, özel tokenlar (`[CLS]`/`[SEP]`/`[PAD]`) maskelenmiş, BPE `offset_mapping` ile mutasyon odaklı **Pencereli Maskeli Sözde Log-Olasılık Farkı ($\Delta\text{PLL}$)** ve **±48 bp uzamsal temsil sapması** hesaplanmıştır.
3. **İki Birey / Paralog Hizalaması + PEFT LoRA:** Kardeş projedeki BioPython `PairwiseAligner` varyant/kodon motoru derin öğrenme semantik skorlamasıyla birleştirilmiş; GTX 1650 (4 GB VRAM) üzerinde DNABERT-2'nin gerçek MosaicBERT katmanlarına (`Wqkv`, `dense`) PEFT LoRA ince ayarı uygulanmıştır.

---

## 2. Çoklu Gen Biyofizik ve Transkript Mimarisi Bulguları

| Gen | Erişim Kodu | Kromozom | Uzunluk (bp) | CDS (bp / aa) | Ekzon | GC% | CDS GC% | GC3% | Tm-NN indeksi (°C)[^tm] | CpG O/E | 3-mer Entropi |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TP53** | `NM_000546.6` | 17p13.1 | 2,512 | 1,182 / 393 | 11 | %53.38 | %56.85 | %62.60 | 84.57 | 0.354 | 5.837 |
| **CDKN1A** | `NM_000389.5` | 6p21.2 | 2,117 | 495 / 164 | 3 | %57.30 | %63.64 | %68.90 | 86.07 | 0.357 | 5.787 |
| **HBB** | `NM_000518.5` | 11p15.4 | 628 | 444 / 147 | 3 | %51.27 | %56.08 | %65.99 | 83.05 | 0.145 | 5.696 |
| **HBD** | `NM_000519.4` | 11p15.4 | 620 | 444 / 147 | 3 | %50.65 | %54.50 | %63.95 | 82.59 | 0.076 | 5.664 |
| **HBA1** | `NM_000558.5` | 16p13.3 | 577 | 429 / 142 | 3 | %64.47 | %64.80 | %89.44 | 88.86 | 0.685 | 5.587 |
| **INS** | `NM_000207.3` | 11p15.5 | 465 | 333 / 110 | 3 | %63.87 | %64.56 | %80.00 | 88.30 | 0.317 | 5.503 |

[^tm]: Nearest-neighbor (NN) modeli kısa oligonükleotidler için parametrelendirilmiştir. Çok-kilobaz bir transkripte uygulandığında elde edilen değer fiziksel bir erime sıcaklığı değil, bir dizi-bileşim indeksidir; bu nedenle burada **Tm-NN indeksi** olarak adlandırılır. Fiziksel olarak yorumlanabilir büyüklük, çakışmayan 40 bp pencereler üzerinden hesaplanan NN Tm medyanıdır (`tm_nn_40bp`) ve `gen_ozet_tablosu.csv` dosyasında raporlanır.

### Biyolojik Yorumlar
- **GC ve Kodon Tercihi (GC3%):** Panelde en yüksek GC içeriği **`HBA1`** geninde (**%64.47**, CDS GC3=**%89.44**, Tm-NN indeksi=**88.86 °C**, 40 bp oligo Tm medyanı=**73.69 °C**), en düşük GC içeriği ise **`HBD`** geninde (**%50.65**) ölçülmüştür. Özellikle `INS` geni `HBB`/`HBD` ile aynı kromozom kolunda (`11p15`) bulunmasına rağmen yüksek GC3 kodon tercihine (**%80.00**) ve `CpG O/E = 0.317` değerine sahiptir.
- **Düzenleyici UTR Mimarisi:** En uzun transkript **`TP53`** (2,512 bp, 11 ekzon) olup, `TP53` ve hedefi `CDKN1A` (p21) uzun 3' UTR bölgeleriyle transkripsiyon sonrası (miRNA / RNA bağlayıcı protein) düzenlenmeye açıktır. Buna karşılık globin genleri kompakt 3 ekzonlu yapı gösterir.

---

## 3. DNABERT-2 (117M) Derin Temsil Uzayı, Kümeleme ve Sınıflandırma

- **Evrimsel Homoloji Yakalama:** Hiyerarşik kümeleme sırası **`HBA1 → HBB → HBD → INS → TP53 → CDKN1A`** şeklinde oluşmuştur. CDS embedding kosinüs benzerliğinde en yakın çift **`TP53` – `CDKN1A`** (`0.9681`), en uzak çift ise **`TP53` – `HBA1`** (`0.7884`) olarak bulunmuştur.
- **PCA ve Biyofizik İlişkisi:** 192-bp kayan pencereler (70 pencere) üzerinde temel bileşenler varyansın **%22.8** (PC1) + **%8.2** (PC2) + **%4.2** (PC3) kadarını açıklamaktadır. PC1 yerel GC% ile Pearson `r = +0.457` (`p = 7e-05`), PC2 yerel GC% ile Pearson `r = +0.819`, CpG O/E ile Spearman `ρ = +0.264` korelasyon göstermektedir.
- **Dondurulmuş DNABERT-2 Lineer Prob (CDS vs UTR, 5-Kat, stratified_group_kfold):** Hiçbir ağırlık güncellenmeden yalnızca 768-boyutlu embedding'ler üzerinde **Accuracy = 0.871**, **Macro-F1 = 0.871**, **MCC = 0.743**, **ROC-AUC = 0.943** elde edilmiştir (`n = 70`, CDS=36, UTR=34).
- **Temsil Havuzlama Karşılaştırması (CDS vs UTR):** Mean-Pool AUC=`0.943`, Max-Pool AUC=`0.816`, Mean+Max Birleşimi AUC=`0.942`.

### PEFT LoRA İnce Ayar Sonucu (NVIDIA GeForce GTX 1650)
- **Parametre Verimliliği:** DNABERT-2'nin `Wqkv, dense` doğrusal projeksiyon katmanlarına `r=8, alpha=16` LoRA adaptörü eklenerek toplam `117,526,276` parametrenin yalnızca **`457,732` (%0.389)** kadarı eğitilmiştir (`30.21 sn`, tepe VRAM: `806 MB`).
- **Test Performansı (CDS vs UTR):** **Accuracy = 0.600**, **Macro-F1 = 0.558**, **MCC = 0.236**, **ROC-AUC = 0.760**.
- **Kaydedilen LoRA Adaptörü:** `results/lora_adapter/cds_vs_utr` (`1801.1 KB`).
- **Yerel `DNABERT_2` Reposu Doğrulaması:** `~/DNABERT_2` (`sample_data` bölünmeleri: `{'train': 15, 'dev': 15, 'test': 15}`). `sample_data` PEFT LoRA kıyaslaması: **Test Acc = 0.733**, **Macro-F1 = 0.659**, **MCC = 0.480** (`8.37 sn`).

---

## 4. Klinik Varyant Sıfır-Atış Skorlaması (MLM ΔPLL) ve In-Silico Mutagenez (ISM)

| Varyant | Gen | HGVS | Kategori | Kodon / AA | MLM ΔPLL | ΔPLL / bp | Yerel L2 | BPE (Ref → Mut) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **HbS (Orak Hücre, p.Glu7Val)** | HBB | `c.20A>T` | Patojenik Missense | `GAG→GTG` (Glu→Val) | **+2.724** | +0.0908 | 0.2759 | `CTCCTGA→TGTG` ⚠ |
| **HbC (p.Glu7Lys)** | HBB | `c.19G>A` | Patojenik Missense | `GAG→AAG` (Glu→Lys) | **+1.060** | +0.0353 | 0.2531 | `CTCCTGA→TAA` ⚠ |
| **HbE (p.Glu27Lys)** | HBB | `c.79G>A` | Patojenik Missense | `GAG→AAG` (Glu→Lys) | **-2.425** | -0.0808 | 0.1110 | `GTGA→GTAA` |
| **Beta-Talasemi (p.Gln40*)** | HBB | `c.118C>T` | Patojenik Nonsense | `CAG→TAG` (Gln→Stop) | **-0.761** | -0.0293 | 0.1640 | `CCCAGA→CCTA` ⚠ |
| **HBB Kontrol (p.Glu7=, Sessiz)** | HBB | `c.21G>A` | Eşanlamlı Kontrol | `GAG→GAA` (Glu→Glu) | **+0.372** | +0.0149 | 0.3048 | `GGAGAA→TGAA` ⚠ |
| **TP53 R175H (p.Arg175His)** | TP53 | `c.524G>A` | Patojenik Missense | `CGC→CAC` (Arg→His) | **-1.155** | -0.0372 | 0.2375 | `CGCTG→GGCA` ⚠ |
| **TP53 R248W (p.Arg248Trp)** | TP53 | `c.742C>T` | Patojenik Missense | `CGG→TGG` (Arg→Trp) | **+0.391** | +0.0157 | 0.2295 | `CC→CTGGAGG` ⚠ |
| **TP53 R273H (p.Arg273His)** | TP53 | `c.818G>A` | Patojenik Missense | `CGT→CAT` (Arg→His) | **+0.865** | +0.0320 | 0.1643 | `CGTGTT→CATGTT` |
| **TP53 R213* (p.Arg213*)** | TP53 | `c.637C>T` | Patojenik Nonsense | `CGA→TGA` (Arg→Stop) | **+0.676** | +0.0218 | 0.1713 | `CGA→TGACATA` ⚠ |
| **TP53 Kontrol (p.Arg175=, Sessiz)** | TP53 | `c.525C>T` | Eşanlamlı Kontrol | `CGC→CGT` (Arg→Arg) | **-1.901** | -0.0613 | 0.1733 | `CGCTG→CGTT` ⚠ |

### Klinik Varyant ve ISM Değerlendirmesi
- **Patojenik vs Eşanlamlı Kontrol Karşılaştırması:** Patojenik varyantların ortalama MLM $\Delta\text{PLL}$ skoru **`+0.172`** (ortalama yerel L2: `0.2008`), eşanlamlı negatif kontrollerin ortalama $\Delta\text{PLL}$ skoru ise **`-0.764`** (ortalama yerel L2: `0.2391`) olarak hesaplanmıştır.
- **En Güçlü Negatif Olasılık Cezası:** En düşük sıfır-atış $\Delta\text{PLL}$ skoru **`HbE (p.Glu27Lys)`** (`HBB c.79G>A`, $\Delta\text{PLL} = -2.425$) mutasyonunda gözlenmiştir.
- **BPE Tokenizasyon Sınır Etkisi (Önemli Yöntemsel Bulgu):** İncelenen `10` varyantın **`8`** tanesinde tek bir baz değişimi DNABERT-2'nin Byte-Pair Encoding (BPE) token sınırlarını bölmüş veya birleştirmiştir (örneğin `HbS` için `CTCCTGA → TGTG`, `HbC` için `CTCCTGA → TAA`). Buna karşılık BPE sınırının korunduğu `HbE (p.Glu27Lys)` (`GTGA → GTAA`) varyantında $\Delta\text{PLL} = -2.425$ elde edilmiştir. Bu durum, BPE tabanlı genomik dil modellerinde ham $\Delta\text{PLL}$ değerlerinin mutlaka $\Delta\text{PLL}/\text{bp}$, uzamsal L2 temsil sapması ve kodon/protein düzeyindeki etkilerle birlikte yorumlanması gerektiğini nicel olarak ortaya koymaktadır.
- **In-Silico Doygunluk Mutagenezi (HBB N-Terminal (Kodon 1-15, HbS/HbC Sıcak Noktası)):** `135` tek-baz mutasyonu sistematik olarak taranmıştır. Eşanlamlı olmayan (missense/nonsense) mutasyonların ortalama L2 sapması **`0.2642`**, eşanlamlı mutasyonlarınki **`0.2310`** olup iki taraflı Mann-Whitney U testi `U = 2273.0, p = 0.0147` vermiştir. Max-Pool L2 metriklerinde NonSyn=`0.9784` vs Syn=`0.9045` (`p = 0.0660`).
- **Metodolojik Şeffaflık Notu:** DNABERT-2, protein 3B katlanması veya klinik etiketler yerine çok-türlü ham DNA dizileri üzerinde maskeli dil modellemesiyle ön-eğitilmiştir. Dolayısıyla sıfır-atış $\Delta\text{PLL}$ ve L2 sapmaları evrimsel dizi olağandışılığını ve BPE bağlam hassasiyetini yansıtır; klinik tanı için protein-yapı tabanlı modeller (ör. AlphaMissense / ESM) ve fonksiyonel deneylerle birlikte değerlendirilmelidir.

---

## 5. Çiftli Hizalama, Evrimsel Mesafe ve İki Birey Karşılaştırması

| Karşılaştırma | Dizi 1 vs Dizi 2 | Uzunluk | Özdeşlik (%) | SNP | InDel | Ti/Tv | Jukes-Cantor | Missense / Sessiz | DNABERT-2 Cos |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `paralog_HBB_vs_HBD` | HBB_CDS vs HBD_CDS | 445 | **%93.03** | 29 | 2 | 2.22 | 0.0685 | 11 / 18 | **0.9669** |
| `superfamily_HBB_vs_HBA1` | HBB_CDS vs HBA1_CDS | 465 | **%62.15** | 119 | 57 | 0.68 | 0.3694 | 90 / 19 | **0.8839** |
| `clinical_HBB_WT_vs_HbS` | HBB_Saglikli_WT vs HBB_OrakHucre_HbS | 90 | **%98.89** | 1 | 0 | 0.00 | 0.0112 | 1 / 0 | **0.9844** |
| `two_humans_comparison` | Kisi_1_Gen_Bolgesi vs Kisi_2_Gen_Bolgesi | 39 | **%97.44** | 1 | 0 | ∞ (Tv=0) | 0.0261 | 0 / 1 | **0.9716** |

### Hizalama SNP Bazlı DNABERT-2 MLM Skorlaması
- **`paralog_HBB_vs_HBD` SNP Bazlı DNABERT-2 MLM:** `20/29` SNP skorlandı; ortalama $\Delta\text{PLL} = -0.773$, ortalama yerel L2 = `0.2208` (en yüksek etki: `#351 A→G`, $\Delta\text{PLL}=-3.477$).
- **`clinical_HBB_WT_vs_HbS` SNP Bazlı DNABERT-2 MLM:** `1/1` SNP skorlandı; ortalama $\Delta\text{PLL} = +0.986$, ortalama yerel L2 = `0.4783` (en yüksek etki: `#20 A→T`, $\Delta\text{PLL}=+0.986$).
- **`two_humans_comparison` SNP Bazlı DNABERT-2 MLM:** `1/1` SNP skorlandı; ortalama $\Delta\text{PLL} = +0.001$, ortalama yerel L2 = `0.7039` (en yüksek etki: `#18 C→T`, $\Delta\text{PLL}=+0.001$).

---

## 6. Metot Doğrulama ve Bilinen Sınırlar

### 6.1 Sızıntı Düzeltmesi: Rastgele Kat vs Gen Dışarıda-Bırakmalı CV

Kayan pencereler `128 bp` genişlik / `40 bp` adımla üretilir, yani komşu pencereler `88 bp` örtüşür. Rastgele bölündüklerinde aynı transkriptin neredeyse aynı parçaları hem eğitimde hem testte yer alır ve metrikler şişer. Aşağıdaki tablo bu farkı gösterir.

| Metrik | Rastgele kat (sızıntılı) | Gen dışarıda-bırakmalı | Fark |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 0.957 | 0.871 | -0.086 |
| **Macro-F1** | 0.957 | 0.871 | -0.086 |
| **MCC** | 0.915 | 0.743 | -0.172 |
| **ROC-AUC** | 0.992 | 0.943 | -0.049 |

Bölme stratejisi: `stratified_group_kfold` — `6` gen, `5` kat, `0` kat atlandı (n = `70` pencere).

### 6.2 Varyant Skorlarının Ayrım Gücü

In-silico mutagenez taramasında `135` varyant üretildi (patojenik: Missense, Nonsense vs Synonymous). Her skor yalnızca tanımlı olduğu varyantlar üzerinde ölçülür — ΔPLL ailesi MLM çekirdek penceresiyle sınırlıdır — bu yüzden satırların `n` sütunu farklıdır. ROC-AUC = 0.5 şans düzeyidir.

| Metrik | Yön | ROC-AUC | n (patojenik / eşanlamlı) | Mann-Whitney U | p |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `cos_dist` | yüksek = patojenik | **0.640** | 135 (99 / 36) | 2281.5 | 0.013 |
| `l2_shift` | yüksek = patojenik | **0.637** | 135 (99 / 36) | 2272.0 | 0.015 |
| `max_l2_shift` | yüksek = patojenik | **0.604** | 135 (99 / 36) | 2152.0 | 0.066 |
| `delta_pll_per_bp_window` | düşük = patojenik | **0.581** | 63 (47 / 16) | 437.0 | 0.339 |
| `delta_pll` | düşük = patojenik | **0.420** | 63 (47 / 16) | 316.0 | 0.347 |
| `delta_pll_core_raw` | düşük = patojenik | **0.420** | 63 (47 / 16) | 316.0 | 0.347 |

En güçlü ayrım `cos_dist` metriğindedir (ROC-AUC = **0.640**). Tokenizasyondan bağımsız hale getirilmiş `delta_pll_per_bp_window` ile eski, karşılaştırılamaz `delta_pll_core_raw` değeri birlikte raporlanır; ikincisi yalnızca tanısal amaçlıdır ve manşet olarak kullanılmaz.

### 6.3 Sınırlar

- Panel `6` genden oluşur; gen dışarıda-bırakmalı çapraz doğrulamanın istatistiksel gücü bu sayıyla sınırlıdır.
- LoRA bölmesi gen-ayrıktır (`group_shuffle_by_gene`): test = `TP53`, doğrulama = `INS`. Doğrulama kümesi küçüktür.
- Klinik varyant paneli için ayrım istatistiği hesaplanamadı (`insufficient_classes`): eşanlamlı kontrol sayısı sınıf başına üçün altındadır.
- `Tm-NN indeksi` çok-kilobaz transkriptlere uygulanan nearest-neighbor değeridir ve fiziksel bir erime sıcaklığı değildir; yorumlanabilir büyüklük `tm_nn_40bp` sütunudur.
- Tüm skorlar sıfır-atış temel çizgileridir; klinik karar desteği olarak kullanılamaz.

---

## 7. Üretilen Çıktılar

- **İnteraktif 3B Web Çalışma Ortamı:** `results/genomik_dashboard.html`
- **Yüksek Çözünürlüklü (300 DPI) Grafikler:** `results/figures/01_*.png` – `06_*.png`
- **Yapısal Veri Tabloları:** `results/tables/*.csv` ve tam JSON çıktısı `results/analysis_bundle.json`
- **Akademik LaTeX / PDF Raporu:** `results/bilimsel_rapor.tex` ve `results/bilimsel_rapor.pdf`
