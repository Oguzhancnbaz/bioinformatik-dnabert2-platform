<div align="center">

# 🧬 Birleşik Bioinformatik & DNABERT-2 Derin Genomik Çalışma Platformu

**Klasik BioPython Biyofizik/Hizalama + DNABERT-2 (117M) CUDA + PEFT LoRA + İnteraktif 3B Web Çalışma Ortamı + MiKTeX Akademik PDF**

[![Python](https://img.shields.io/badge/Python-3.8%20%2B%203.14-3776AB?logo=python&logoColor=white)](#mimari--otomatik-ortam-köprüsü)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20GTX%201650-EE4C2C?logo=pytorch&logoColor=white)](#öne-çıkan-bilimsel-bulgular)
[![DNABERT-2](https://img.shields.io/badge/Model-DNABERT--2--117M-00E5FF)](#öne-çıkan-bilimsel-bulgular)
[![PEFT LoRA](https://img.shields.io/badge/Fine--Tuning-PEFT%20LoRA%20(%250.389)-A78BFA)](#öne-çıkan-bilimsel-bulgular)
[![BioPython](https://img.shields.io/badge/Genomics-BioPython%20RefSeq-34D399)](#proje-ne-yapar)
[![Tests](https://img.shields.io/badge/Tests-55%2F55%20Passing%20(0%20Warnings)-D2FF00)](#testler--doğrulama)
[![Split](https://img.shields.io/badge/Validation-Gene--Held--Out%20CV-F59E0B)](#bilimsel--metodolojik-not)

*An end-to-end computational genomics platform uniting NCBI RefSeq GenBank biophysics & pairwise variant alignment with GPU-accelerated DNABERT-2 (117M) zero-shot MLM scoring, In-Silico Saturation Mutagenesis, PEFT LoRA fine-tuning, a zero-dependency interactive 3D DNA workbench, and automated LaTeX/PDF scientific reporting.*

[3B İnteraktif Dashboard (`HTML`)](results/genomik_dashboard.html) •
[Akademik PDF Raporu (`PDF`)](results/bilimsel_rapor.pdf) •
[Bilimsel Yorum (`yorum.md`)](yorum.md) •
[CSV Veri Tabloları](results/tables/)

</div>

---

## Proje Ne Yapar?

Bu platform, **NCBI RefSeq GenBank** kayıtlarını ve/veya **iki farklı bireye ait özel FASTA DNA dizilerini** tek komutla alıp hem klasik biyofiziksel/evrimsel yöntemlerle hem de çok-türlü genomik temel dil modeli **DNABERT-2-117M** ile uçtan uca analiz eder:

1. **Gen Mimarisi & Biyofizik (BioPython + GenBank):** Ham FASTA yerine ekzon/UTR/CDS koordinatlarını gerçek GenBank kayıtlarından ayrıştırır; Nearest-Neighbor erime sıcaklığı ($T_m$), moleküler ağırlık (`kDa`), `CpG O/E`, 1-mer/3-mer Shannon entropisi, kayan pencere profilleri (`GC%`, `CpG O/E`, `1-mer entropi`), `GC3%` ve `RSCU` kodon tercihini hesaplar (çevrimdışı durumda yerel `.gb`/`.fasta` + en uzun ORF çıkarımıyla çalışmaya devam eder).
2. **DNABERT-2 Derin Temsil Uzayı (CUDA):** Özel tokenlar (`[CLS]`, `[SEP]`, `[PAD]`) maskelenerek çıkarılan 768-boyutlu Mean & Max-Pool embedding'ler üzerinde PCA (PC1/PC2/PC3), hiyerarşik paralog kümeleme, havuzlama karşılaştırması ve dondurulmuş lineer problar (`CDS vs UTR` ve çok-sınıflı `Gen Ailesi`) uygular.
3. **Klinik Varyant Sıfır-Atış Skorlaması & In-Silico Mutagenez (ISM):** Orak hücre anemisi (`HbS E7V`), `HbC`, `HbE`, beta-talasemi (`Q40*`) ve kanser sıcak noktaları (`TP53 R175H/R248W/R273H/R213*`) gibi 10 klinik/kontrol varyantını `AutoModelForMaskedLM` + BPE `offset_mapping` ile sıfır-atış $\Delta\text{PLL}$, $\Delta\text{PLL}/\text{bp}$, BPE sınır kayması ve ±48 bp uzamsal sapma açısından skorlar; ayrıca `HBB` N-terminalinde (Kodon 1–15) **135 tek-bazlık doygunluk mutagenezi** taraması yapar.
4. **GTX 1650 (4 GB VRAM) Üzerinde PEFT LoRA İnce Ayarı:** DNABERT-2'nin gerçek MosaicBERT projeksiyonlarına (`Wqkv`, `dense`) `r=8` LoRA adaptörü ekleyerek toplam ağırlıkların yalnızca **%0.389**'unu eğitir; adaptörleri Windows Unicode-güvenli biçimde `results/lora_adapter/` altına kaydeder ve harici `DNABERT_2/sample_data` veri setinde de kıyaslama yürütür.
5. **Çiftli Hizalama, İki Birey Karşılaştırması & Çoklu Yayın Çıktısı:** `PairwiseAligner` ile SNP, InDel, Ti/Tv, Jukes-Cantor evrimsel mesafesi, çerçeve kayması (`frameshift`), kodon/amino asit etkisi ve SNP bazlı DNABERT-2 MLM skorlaması üretir; tüm sonuçları **6 adet 300-DPI grafik**, **sıfır-bağımlılıklı 3B HTML dashboard**, **8 CSV tablosu**, **`yorum.md`** ve **MiKTeX PDF** olarak otomatik teslim eder.

---

## Öne Çıkan Bilimsel Bulgular

> Tüm sonuçlar **NVIDIA GeForce GTX 1650 (4 GB VRAM, PyTorch 1.13.1+cu117)** üzerinde deterministik tohumlarla (`seed=42`) çalıştırılarak doğrulanmıştır.

| Analiz Boyutu | Doğrulanmış Sonuç | Biyolojik / Yöntemsel Anlam |
| :--- | :--- | :--- |
| **6 Gen RefSeq Paneli** | `TP53`, `CDKN1A`, `HBB`, `HBD`, `HBA1`, `INS` | p53 tümör baskılayıcı yolağı, yakın/uzak globin paralogları ve yüksek-GC endokrin kontrol |
| **Evrimsel Kümeleme (CDS Cos)** | **`TP53–CDKN1A: 0.968`** · **`HBB–HBD: 0.967`** · `HBB–HBA1: 0.884` | DNABERT-2 hiçbir etiket görmeden hem p53 yolağını hem globin ailesini ayırdı (`HBB–HBA1` klasik özdeşliği yalnızca `%62.1`) |
| **CDS vs UTR Lineer Prob (5-Kat, gen dışarıda-bırakmalı)** | **ROC-AUC `0.943`** · Acc `0.871` · MCC `0.743` | Dondurulmuş 768-B temsiller, hiç görülmemiş bir gen üzerinde dahi kodlayan/kodlamayan bölgeyi ayırıyor. Aynı veriyi rastgele katlara bölmek `0.992 / 0.957 / 0.915` verir; aradaki fark örtüşen pencerelerin yarattığı sızıntıdır |
| **Gen Ailesi Probu (Çok-Sınıflı)** | Gen dışarıda-bırakmalı bölmede **hesaplanamıyor** (`insufficient_classes`, 4 kat atlandı) | Her aile tek-iki genden oluştuğu için bir gen dışarıda bırakılınca sınıf tamamen kayboluyor. Rastgele kat (sızıntılı) değeri `0.9993`'tür ve dürüst bir genelleme ölçüsü değildir |
| **HBB ISM Tarama (135 Mutasyon)** | NonSyn L2 `0.2642` vs Syn L2 `0.2310` (**`p = 0.0147`**) | Eşanlamlı olmayan mutasyonlar DNABERT-2 temsil uzayında istatistiksel olarak daha büyük sapma yaratıyor |
| **Varyant Skorlarının Ayrım Gücü (ISM)** | `cos_dist` **ROC-AUC `0.640`** (`p = 0.013`, n=135) · düzeltilmiş `ΔPLL/bp` `0.581` (n=63) · ham `ΔPLL` `0.420` | Temsil-uzayı sapması patojenik ve eşanlamlı varyantları zayıf ama anlamlı biçimde ayırıyor; ham `ΔPLL` şans düzeyinin altında kalıyor. Her skor yalnızca tanımlı olduğu varyantlar üzerinde ölçülür |
| **PEFT LoRA (CDS vs UTR, gen-ayrık)** | **Test ROC-AUC `0.760`** · Macro-F1 `0.558` · Acc `0.600` · `806 MB VRAM` | 117M parametrenin yalnızca **`%0.389`**'u eğitilerek ~30 saniyede uyarlandı. Test kümesi tümüyle `TP53`, doğrulama `INS`: eğitimde hiç görülmemiş genler |
| **Harici `DNABERT_2` LoRA Kıyaslama** | Test Acc `0.733` · **ROC-AUC `0.852`** (`739 MB VRAM`) | Yerel `DNABERT_2/sample_data` veri seti üzerinde uçtan uca LoRA doğrulaması |
| **BPE Sınır Kayması Bulgusu** | Klinik panelin `10` varyantından **`8`**'inde BPE sınırı kayıyor. Ham $\Delta\text{PLL}$: patojenik `HbS` **`+2.724`**, eşanlamlı `TP53` kontrolü **`-1.901`** | Ham $\Delta\text{PLL}$ yönü biyolojik etkiyi değil tokenizasyon kaymasını izliyor. Bu yüzden skorlama tam pencere üzerinden nükleotit başına normalize edildi; ham değer yalnızca tanısal amaçla `delta_pll_core_raw` altında saklanıyor |

---

## Görsel Galeri (300-DPI Çıktılar)

### 1. Çoklu Gen Yapısal Mimarisi (5' UTR / CDS / 3' UTR / Ekzon) ve Biyofizik
![Çoklu Gen Mimarisi ve Biyofizik](results/figures/01_gen_mimarisi_ve_biyofizik.png)

### 2. DNABERT-2 (117M) Temsil Manifoldu, Paralog Kümeleme ve Sınıflandırma
![DNABERT-2 Embedding Manifoldu](results/figures/02_dnabert2_embedding_manifoldu.png)

### 3. Klinik Varyant Sıfır-Atış MLM Skorlaması & HBB In-Silico Mutagenez (ISM)
![Klinik Varyant ve ISM Haritası](results/figures/03_klinik_varyant_ve_ism_haritasi.png)

### 4. 3B Çift Sarmal Varyant Haritası ve Evrimsel / İki Birey Hizalama
![3B Sarmal ve Çiftli Hizalama](results/figures/04_ikili_hizalama_ve_3d_sarmal.png)

### 5. Kodon Kullanım Eğilimi (RSCU) ve GTX 1650 PEFT LoRA İnce Ayar Dinamikleri
![Kodon RSCU ve LoRA Eğitimi](results/figures/05_kodon_rscu_ve_lora_egitim.png)

### 6. Metot Doğrulama: Sızıntı Düzeltmesi ve Varyant Skoru Ayrım Gücü
Rastgele kat bölmesi ile gen dışarıda-bırakmalı çapraz doğrulama yan yana; her varyant skorunun
patojenik-eşanlamlı ayrım gücü (ROC-AUC) ve bu koşunun bilinen sınırları.

![Metot Doğrulama](results/figures/06_metot_dogrulama.png)

---

## Mimari & Otomatik Ortam Köprüsü

Farklı Python sürüm gereksinimleri (`Conda dna` Python 3.8 + PyTorch CUDA 11.7 vs `.venv`/Global Python 3.14 + Matplotlib/Rich + MiKTeX) `run_pipeline.py` tarafından tek komut arkasında otomatik olarak köprülenir:

```mermaid
flowchart LR
    IN["NCBI RefSeq GenBank<br/>+ Özel FASTA / study_config.json"] --> S1
    subgraph GPU["Aşama 1 & 2 — Conda dna (Py 3.8 • GTX 1650 CUDA)"]
        S1["BioPython Biyofizik<br/>5'UTR/CDS/3'UTR • RSCU • PairwiseAligner"] --> S2["DNABERT-2-117M<br/>Embedding • MLM ΔPLL • ISM • PEFT LoRA"]
    end
    S2 --> JSON["results/analysis_bundle.json<br/>+ 8 CSV Tablosu + LoRA Adaptörleri"]
    subgraph REN["Aşama 3 — Python 3.14 + MiKTeX"]
        JSON --> R1["6 × 300-DPI PNG Grafik"]
        JSON --> R2["İnteraktif 3B HTML Dashboard"]
        JSON --> R3["yorum.md + LaTeX / PDF Raporu"]
    end
```

İsteğe bağlı ortam değişkenleri:
- `BIOPLATFORM_DNA_PYTHON`: Conda `dna` Python yürütülebilir dosya yolu
- `BIOPLATFORM_RENDER_PYTHON`: Görselleştirme/raporlama Python yürütülebilir dosya yolu

---

## İnteraktif 3B Web Çalışma Ortamı (`results/genomik_dashboard.html`)

Tek dosya, sıfır harici CDN bağımlılığı ve tamamen çevrimdışı çalışan 4 sekmeli etkileşimli arayüz:
1. **3B DNA Sarmalı & Gen Mimarisi:** Sürükle-döndür/yakınlaştır 3B çift sarmal, tüm CDS boyunca gezinen pencere kaydırıcısı, klinik sıcak nokta hızlı atlama butonları, tıklayarak baz çifti sabitleme, kamera sıfırlama, etkileşimli kodon/protein izleyici, ekzon sınır şeridi ve çift eksenli etkileşimli `GC% + CpG O/E (0.60 eşiği) + 1-mer Entropi` grafiği.
2. **Klinik Varyantlar & ISM Mutagenez:** Kategori sayımlı filtreleme, arama/sıralama, BPE token sınır kayması uyarı bandı, `ΔPLL / ΔPLL·bp⁻¹ / ΔCenter-LL / Max-L2`, ±48 bp etkileşimli sapma eğrisi ve tıklayarak sabitlenen ISM ısı haritası (`Embedding L2`, `Max-Pool L2`, `MLM ΔPLL Çekirdek`).
3. **DNABERT-2 Manifold & PEFT LoRA:** `Gen / Bölge / GC%` renk lejantlı ve `PC1/PC2/PC3` eksen seçicili PCA uzayı, BPE tokenizasyon tablosu, `CDS (Mean) / Tüm Transkript / CDS (Max-Pool)` kosinüs benzerlik matrisi, Dondurulmuş Prob vs PEFT LoRA vs Gen Ailesi Probu yan yana karşılaştırma grafiği ve LoRA epoch eğitim/doğrulama eğrileri.
4. **Çiftli Hizalama & İki Birey:** Kayan pencere korunum profili (tıklayarak bloğa atlama), Dizi 1 vs Dizi 2 biyofizik karşılaştırma tablosu (`Tm`, `GC%`, `MW`, `H-bağı`, `CpG O/E`), SNP bazlı DNABERT-2 MLM özeti ve varyant satırına tıklayınca renkli hizalama konumuna atlama.

---

## Kurulum

Proje **iki ayrı Python ortamı** kullanır; aşama köprüsü (`run_pipeline.py`) hangi
aşamayı hangi yorumlayıcıyla koşturacağını kendisi bulur.

| Ortam | Python | Manifest | Rolü | İçermez |
| :--- | :--- | :--- | :--- | :--- |
| Hesaplama | 3.8 (Conda `dna`, CUDA 11.7) | `environment-dna.yml` + `requirements-gpu.txt` | DNABERT-2 çıkarım, MLM/ISM, PEFT LoRA | `matplotlib` |
| Derleme | 3.14 | `requirements.txt` | Figürler, 3B dashboard, PDF/Markdown rapor, CLI tabloları | `torch`, `scipy`, `scikit-learn` |

```powershell
# 1) GPU hesaplama ortamı (DNABERT-2 + PEFT LoRA)
conda env create -f environment-dna.yml
conda activate dna
python -m pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements-gpu.txt
```

```powershell
# 2) Derleme ortamı (figür + dashboard + rapor)
python -m pip install -r requirements.txt
```

Derleme ortamında **`scipy` ve `scikit-learn` bulunmaz**: ROC-AUC, Mann-Whitney U ve
gruplu çapraz-doğrulama bölmeleri `src/bioplatform/evaluation.py` içinde yalnızca
`numpy` ile uygulanmıştır (her iki ortamda da aynı sonucu verir).

Lisans: [`LICENSE`](LICENSE) (MIT).

---

## Hızlı Kullanım

```powershell
# Tam çalışma hattı (6 Gen Paneli + DNABERT-2 CUDA + ISM + PEFT LoRA + 3B Dashboard + PDF)
powershell -ExecutionPolicy Bypass -File .\run.ps1
# veya doğrudan Python ile:
python run_pipeline.py

# Tamamlandığında 3B HTML dashboard'u tarayıcıda otomatik aç:
.\run.ps1 -OpenDashboard

# İki farklı bireye ait özel FASTA dosyalarını (tek multi-FASTA veya 2 ayrı FASTA) analize dahil et:
.\run.ps1 -Fasta1 data\sample_two_humans.fasta
python run_pipeline.py --fasta1 kisi1.fasta --fasta2 kisi2.fasta

# Özel NCBI gen paneli ile çalıştır (HBB/TP53 olmasa da otomatik ISM + çiftli hizalama yedekli):
.\run.ps1 -Genes "TP53=NM_000546.6","HBB=NM_000518.5","BRCA1=NM_007294.4"
python run_pipeline.py --genes TP53=NM_000546.6 HBB=NM_000518.5 BRCA1=NM_007294.4

# Sadece görselleştirme ve raporları yeniden üret (GPU aşamasını tekrarlamadan):
.\run.ps1 -RenderOnly
python run_pipeline.py --render-only --bundle results/analysis_bundle.json

# PEFT LoRA veya MiKTeX PDF derlemesini atlayarak hızlı çalıştır:
.\run.ps1 -NoLora -NoPdf
```

### CLI Parametre Eşliği (`run_pipeline.py` ↔ `run.ps1`)

| `run_pipeline.py` | `run.ps1` | Açıklama |
| :--- | :--- | :--- |
| `--config <yol>` | `-Config <yol>` | Özel `study_config.json` dosyası |
| `--genes SYM=ACC ...` | `-Genes "S1=A1","S2=A2"` | Özel NCBI RefSeq gen paneli |
| `--fasta1 <yol>` | `-Fasta1 <yol>` | İki birey karşılaştırması için 1. FASTA (veya 2 dizili multi-FASTA) |
| `--fasta2 <yol>` | `-Fasta2 <yol>` | İki birey karşılaştırması için 2. FASTA (opsiyonel) |
| `--no-lora` | `-NoLora` | PEFT LoRA ince ayarını ve harici `sample_data` kıyaslamasını atlar |
| `--no-pdf` | `-NoPdf` | MiKTeX `pdflatex` PDF derlemesini atlar (`.tex` yine üretilir) |
| `--render-only` | `-RenderOnly` | Yalnızca Aşama 3'ü (grafikler, HTML dashboard, `yorum.md`, LaTeX/PDF) çalıştırır |
| `--bundle <yol>` | `-Bundle <yol>` | Render aşaması için özel `analysis_bundle.json` yolu |
| `--refresh-cache` | `-RefreshCache` | NCBI GenBank önbelleğini yeniden indirir (çevrimdışıysa yerel yedeğe düşer) |
| `--open-dashboard` | `-OpenDashboard` | Çalışma tamamlandığında `results/genomik_dashboard.html` dosyasını tarayıcıda açar |

---

## Testler & Doğrulama

Test paketi hem Python 3.14 (`.venv`, `-W error` sıfır uyarı zorunlu) hem de Python 3.8 (Conda `dna`) üzerinde çalışır:

```powershell
# Python 3.14 (.venv — 55/55 test, sıfır uyarı + Matplotlib + Node JS sözdizimi kontrolü)
.\.venv\Scripts\python.exe -W error -m unittest discover -s tests -v

# Conda dna (Python 3.8 uyumluluk + biyofizik/hizalama/şema testleri; 6 Matplotlib/Pillow testi atlanır)
conda run -n dna python -m unittest discover -s tests -v
```

---

## Klasör Yapısı

```text
bioinformatik/
├── run_pipeline.py                # Birleşik ortam köprüsü (Conda dna -> Python 3.14 -> MiKTeX)
├── run.ps1                        # PowerShell tek komut başlatıcısı
├── configs/
│   └── study_config.json          # 6 gen paneli, 10 klinik varyant, ISM, DNABERT-2 ve LoRA ayarları
├── src/bioplatform/
│   ├── config.py                  # Dizin, konfigürasyon, Python/MiKTeX keşfi ve yol gizliliği
│   ├── evaluation.py              # Saf numpy ROC-AUC, Mann-Whitney U, gen-gruplu bölmeler, varyant ayrımı
│   ├── ncbi_fetcher.py            # NCBI RefSeq GenBank indirici, önbellek ve çevrimdışı FASTA yedeği
│   ├── genomics.py                # Biyofizik, 5'UTR/CDS/3'UTR/ekzon, en uzun ORF, RSCU, kayan profiller
│   ├── alignment.py               # BioPython PairwiseAligner, SNP/InDel, Ti/Tv, Jukes-Cantor, frameshift, kodon
│   ├── dnabert_engine.py          # DNABERT-2 CUDA motoru (mean/max embedding, PCA, problar, MLM ΔPLL, ISM)
│   ├── lora_benchmark.py          # PEFT LoRA ince ayar, Unicode-güvenli adaptör kaydı ve harici kıyaslama
│   ├── stage_compute.py           # Aşama 1+2 GPU hesaplama giriş noktası
│   ├── visualizations.py          # 6 × 300-DPI yayın kalitesinde Matplotlib grafik üreticisi
│   ├── web_dashboard.py           # Sıfır-bağımlılıklı İnteraktif 3B Canvas/SVG Web Çalışma Ortamı
│   ├── report_generator.py        # Otomatik yorum.md + MiKTeX LaTeX/PDF rapor üreticisi
│   └── stage_render.py            # Aşama 3 görselleştirme ve raporlama giriş noktası
├── data/
│   ├── cache/                     # Önbelleğe alınmış NCBI GenBank (.gb) ve FASTA kayıtları
│   └── sample_two_humans.fasta    # İki birey karşılaştırması için örnek multi-FASTA
├── results/
│   ├── analysis_bundle.json       # Katı şemalı tam analiz çıktısı (NaN/Inf içermez)
│   ├── genomik_dashboard.html     # Çevrimdışı 3B interaktif dashboard
│   ├── bilimsel_rapor.{tex,pdf}   # Akademik LaTeX kaynağı ve derlenmiş PDF raporu
│   ├── figures/01..06_*.png       # 6 adet 300-DPI bilimsel grafik
│   ├── figures/pdf_embed/         # PDF'e gömülen küçültülmüş kopyalar (300 DPI orijinaller korunur)
│   ├── tables/*.csv               # 8 yapısal CSV tablosu
│   └── lora_adapter/              # Eğitilmiş PEFT LoRA adaptör ağırlıkları
├── requirements.txt               # Derleme ortamı (Python 3.14) bağımlılıkları
├── requirements-gpu.txt           # Hesaplama ortamı (Conda dna) bağımlılıkları
├── environment-dna.yml            # Conda `dna` ortam tanımı
├── LICENSE                        # MIT
├── docs/superpowers/              # Tasarım notu ve uygulama planı
├── tests/test_bioplatform.py      # 55 kapsamlı birim, şema, CLI, gizlilik ve JS sözdizimi testi
├── legacy/                        # İlk prototip betikler (Main.py, karsilastirma.py, dnabert2_analiz.py)
└── yorum.md                       # Otomatik üretilen ayrıntılı bilimsel yorum raporu
```

---

## Bilimsel & Metodolojik Not

DNABERT-2 çok-türlü ham DNA dizileri üzerinde maskeli dil modellemesiyle ön-eğitilmiştir; klinik patojenite etiketleri veya 3B protein katlanmasıyla eğitilmemiştir. Bu nedenle sıfır-atış $\Delta\text{PLL}$ ve temsil sapması skorları evrimsel dizi olağandışılığını ve BPE bağlam duyarlılığını yansıtır; klinik tanı amaçlı kullanılamaz.

### Tokenizasyon: neden ham $\Delta\text{PLL}$ kullanılmıyor

Tek bir baz değişimi DNABERT-2'nin BPE token sınırlarını böler veya birleştirir — klinik panelin
`10` varyantından `8`'inde bu oluyor. Referans ve mutant diziler farklı sayıda token'a ayrıldığında
yalnızca mutasyon çekirdeği üzerinden toplanan log-olasılıklar karşılaştırılamaz hâle gelir ve
tokenizasyon kayması biyolojik sinyali bastırır. Bu koşuda skorlama **tam pencere** üzerinden
hesaplanıp **nükleotit başına** normalize edilir (`delta_pll_per_bp_window`). Ham değer silinmez,
tanısal amaçla `delta_pll_core_raw` altında saklanır ve hiçbir figürde manşet olarak kullanılmaz.

### Bölme stratejisi: örtüşen pencereler ve sızıntı

Kayan pencereler `128 bp` genişlik / `40 bp` adımla üretilir, yani komşu pencereler `88 bp`
örtüşür. Rastgele katlara bölündüklerinde aynı transkriptin neredeyse aynı parçaları hem eğitimde
hem testte yer alır ve metrikler şişer. Hem dondurulmuş prob hem LoRA ince ayarı artık
**gen-ayrık** bölünür: bir gen ya tamamen eğitimdedir ya tamamen testte. Fark Figür 6'da ve
`yorum.md` bölüm 6'da yan yana raporlanır — sızıntılı ROC-AUC `0.992`, dürüst değer `0.943`.

### Bu koşunun bilinen sınırları

- Panel `6` genden oluşur; gen dışarıda-bırakmalı çapraz doğrulamanın istatistiksel gücü bu sayıyla sınırlıdır.
- CDS/UTR pencerelerinin bölge dağılımı dengesizdir (`CDS 36`, `3' UTR 33`, `5' UTR 1`): karşılaştırma pratikte "CDS vs 3' UTR"dır.
- Gen ailesi probu gen-ayrık bölmede hesaplanamaz; her aile tek-iki gen içerir.
- Klinik varyant panelinde yalnızca `2` eşanlamlı kontrol vardır, bu yüzden klinik ayrım istatistiği (`insufficient_classes`) üretilmez; ayrım analizi `135` varyantlık ISM taraması üzerinden yapılır.
- `Tm-NN indeksi` çok-kilobaz transkriptlere uygulanan nearest-neighbor değeridir, fiziksel bir erime sıcaklığı değildir; yorumlanabilir büyüklük `Tm_NN_40bp_C` sütunudur.
