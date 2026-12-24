# DNABERT-2 Platformu: Metot Düzeltmesi, Repo Hijyeni ve Görsel Güçlendirme

**Tarih:** 2026-12-24
**Durum:** Onay bekliyor
**Kapsam:** `bioinformatik-dnabert2-platform` deposunun tamamı

---

## 1. Amaç ve Gerekçe

Depo teknik olarak çalışır durumda (13/13 test geçiyor, 5 figür + 3B dashboard + LaTeX/PDF
üretiliyor). Ancak kod incelemesi, testlerin yakalayamadığı **iki metodolojik hata** ortaya
çıkardı. Bu hatalar deponun manşet bilimsel iddialarını geçersiz kılıyor:

1. **Sıfır-atış ΔPLL skoru tokenizasyon kaymasıyla kirlenmiş.** Patojenik ve sessiz
   varyantlar ayrışmıyor; orak hücre HbS `+2.72` (model mutantı daha olası buluyor),
   sessiz TP53 kontrolü `−1.90`.
2. **Eğitim–test kaçağı.** Örtüşen pencereler rastgele bölündüğü için bildirilen
   ROC-AUC `0.992` ve LoRA Acc `0.875` şişkin.

Amaç: bu iki hatayı gidermek, rakamları dürüst değerleriyle yeniden üretmek, deponun
klonlanabilir ve güvenli hâle gelmesini sağlamak, ve düzeltmelerin kendisini görünür kılan
görseller eklemek.

**Neden şimdi:** Depo halka açık ve bir vitrin işlevi görüyor. Hatalı rakamlarla durması,
düzeltilmiş hâlde durmasından daha riskli.

**Başarı ölçütü:** Her bildirilen metrik, üretildiği yöntemle tutarlı; depoyu klonlayan biri
bağımlılıkları kurup boru hattını çalıştırabiliyor; hiçbir çıktıda kişisel yol bilgisi yok.

---

## 2. Hedefler

- Varyant skorlamasını tokenizasyon faktörizasyonundan bağımsız hâle getirmek.
- Sınıflandırma metriklerini gen-bazında tutulan (held-out) bölmeyle yeniden üretmek.
- Her metriğin yanında hangi yöntemle üretildiğini makine-okunur biçimde taşımak.
- Depoyu kurulabilir (`requirements`), lisanslı ve kişisel veriden arındırılmış hâle getirmek.
- Düzeltmelerin etkisini gösteren yeni görseller üretmek.

## 3. Hedef Olmayanlar

- Yeni gen paneli, yeni klinik varyant veya yeni model eklemek.
- DNABERT-2'yi başka bir temel modelle değiştirmek.
- 3B dashboard'un etkileşim mimarisini yeniden yazmak (mevcut hâli güçlü).
- Mevcut figürlerin görsel dilini (koyu palet, 300 DPI düzeni) değiştirmek.
- Sonuçları "daha iyi" göstermek için hiperparametre aramak.

## 4. Anti-Hedefler (teknik olarak çalışsa bile başarısızlık sayılacak durumlar)

- **Rakamların düşmesini gizlemek.** Gen-bazlı bölmeyle AUC'nin düşmesi beklenen ve
  doğru sonuçtur; README'de eski rakamın yanında durmamalı veya kıyas açıkça
  etiketlenmelidir.
- **Eski sonuçları sessizce silmek.** Değişen her manşet rakam, değiştiği belli olacak
  şekilde raporlanmalı.
- **Testleri geçirmek için testi gevşetmek.**
- Kişisel yol bilgisinin herhangi bir çıktıda kalması.

## 5. Kısıtlar

- Donanım: NVIDIA GTX 1650, 4 GB VRAM. Yeni skorlama bu bütçeyi aşmamalı.
- İki Python ortamı: Conda `dna` (3.8, PyTorch 1.13.1+cu117 — GPU aşaması) ve
  Python 3.14 (görselleştirme/rapor). Bu ayrım korunacak.
- Test paketi `-W error` ile sıfır uyarı zorunluluğunda çalışıyor; korunacak.
- NCBI erişilemeyebilir; mevcut çevrimdışı GenBank/FASTA yedeği korunacak.
- Yalnızca 6 gen / 70 pencere var. Gen-bazlı bölme çok küçük katlar üretir; bu bir
  sınırlama olarak raporlanacak, gizlenmeyecek.

---

## 6. Değerlendirilen Yaklaşımlar

### Yaklaşım A — Yalnızca repo hijyeni ve görsel (reddedildi)
Bilime dokunmadan bağımlılık/lisans/gizlilik eksiklerini kapatmak.
**Takas:** Hızlı ve risksiz; mevcut rakamlar korunur. Ancak deponun manşet iddiaları
geçersiz kalmaya devam eder — asıl sorun çözülmez.

### Yaklaşım B — Karşılaştırmalı ek (reddedildi)
Eski skorları bırakıp yanına kaçaksız sürümü eklemek, farkı bir panelde göstermek.
**Takas:** Mevcut emeği silmez ve metodolojik bir katkıya dönüşür. Ancak her metriğin iki
sürümü dolaşıma girer; README, PDF, dashboard ve CSV şeması iki katına çıkar. Okuyucu
hangi rakamın geçerli olduğunu kestiremez.

### Yaklaşım C — Tam düzeltme (**seçilen**)
Hatalı metrikleri doğrusuyla değiştirmek, boru hattını yeniden koşturmak, tüm türev
çıktıları (figür, dashboard, CSV, `yorum.md`, LaTeX/PDF, README) güncellemek. Eski ve yeni
rakamın kıyası yalnızca **tek bir yerde** — yeni "metot doğrulama" figüründe ve
`yorum.md`'nin bir bölümünde — bilinçli bir bulgu olarak sunulur.
**Takas:** GPU'da tam yeniden koşum gerekir (~15–20 dk) ve manşet rakamlar düşer.
**Seçilme gerekçesi:** Tek bir geçerli rakam kümesi bırakır; kıyası silmez ama dolaşıma da
sokmaz. Kullanıcı bu yolu seçti.

---

## 7. Tasarım

### 7.1 ΔPLL skorlamasının tokenizasyondan arındırılması

**Sorun.** `dnabert_engine.py` içinde `delta_pll = pll_mut − pll_ref`, iki toplam *farklı
sayıda* BPE token üzerinden alınıyor. 10 klinik varyantın 8'inde tokenizasyon kayıyor,
6'sında çekirdek token sayısı farklı (ör. HbS: ref 5 → mut 6 token). Her token ~1–3 nat'lık
negatif katkı verdiğinden, token sayısındaki ±1 değişim biyolojik sinyali bastırıyor.

**Çözüm.** Skorlamayı üç bağımsız eksene ayırmak ve manşeti tokenizasyona en az duyarlı
olana vermek:

| Metrik | Tanım | Tokenizasyona duyarlılık |
| :--- | :--- | :--- |
| `delta_pll_per_bp_window` (**yeni manşet**) | Pencerenin *tüm* tokenları maskelenip toplanan PLL, pencere uzunluğuna (bp) bölünür. Ref ve mut pencereleri aynı bp uzunluğunda olduğundan nükleotit başına olabilirlik yoğunluğu kıyaslanabilir. | Düşük |
| `delta_pll_per_token` | Aynı toplam, token sayısına bölünür. | Orta |
| `local_l2_shift`, `local_cosine_dist` (mevcut) | Gömme uzayında sapma. Faktörizasyondan tamamen bağımsız. | Yok |

- Mevcut çekirdek-pencere `delta_pll` alanı **kaldırılmaz**, `delta_pll_core_raw` olarak
  yeniden adlandırılıp "tanısal, kıyaslanabilir değil" notuyla saklanır. Figürlerde manşet
  olarak kullanılmaz.
- `bpe_boundary_shift` her çıktıda taşınmaya devam eder ve figürlerde **işaretlenir**.
- Her skor kaydına `scoring_method` alanı eklenir (`"full_window_masked_pll_per_bp"`).

**Maliyet.** Pencerenin tüm tokenlarını maskelemek, varyant başına ~50 satırlık tek bir
batch demek. Klinik varyantlar (10 × 2) önemsiz. ISM çekirdeği (21 pozisyon × 3 alt) için
referans pencere skoru pozisyon başına bir kez hesaplanıp önbelleğe alınır; tahmini ek süre
birkaç dakika, VRAM artışı yok (batch boyutu sabit).

**Doğrulama.** ISM'in 135 etiketli varyantı (Synonymous / Missense / Nonsense) üzerinde her
üç metrik için Mann-Whitney U ve ROC-AUC hesaplanır. Bu, "bu skor gerçekten ayırt ediyor
mu?" sorusunu ilk kez doğrudan cevaplar ve `analysis_bundle.json` içine
`variant_discrimination` bloğu olarak yazılır.

### 7.2 Eğitim–test kaçağının giderilmesi

**Sorun.** Pencereler aynı transkriptlerden örtüşerek üretiliyor, sonra rastgele bölünüyor:
- Dondurulmuş prob: 192 bp pencere / 96 bp adım (%50 örtüşme), `StratifiedKFold`.
- LoRA: 128 bp pencere / 40 bp adım (%69 örtüşme), `train_test_split`.

Komşu pencereler neredeyse aynı diziyi taşıdığı için hem eğitimde hem testte bulunuyorlar.

**Çözüm.** Bölmeyi **gen kimliğine göre gruplamak**. Gruplama tek başına yeterlidir: aynı
genin örtüşen pencereleri asla kat sınırını geçemez, dolayısıyla pencere boyutu/adımı
değişmeden kaçak ortadan kalkar ve örneklem sayısı korunur.

- Dondurulmuş prob (CDS vs UTR ve Gen Ailesi): `StratifiedKFold` → `StratifiedGroupKFold`
  (gruplar = gen sembolü). 6 gen olduğundan kat sayısı gen sayısıyla sınırlanır; mümkün
  olduğunda **leave-one-gene-out** kullanılır.
- LoRA: `train_test_split` → gen-ayrık bölme (`GroupShuffleSplit`), hangi genin hangi
  bölmeye gittiği `metrics.json` ve bundle içine yazılır.
- Her metrik kaydına `split_strategy` alanı eklenir
  (`"leave_one_gene_out"` / `"group_shuffle_by_gene"`).

**Beklenen etki.** ROC-AUC ve doğruluk belirgin biçimde düşecek. Bu beklenen ve doğru
sonuçtur. Eski (rastgele, kaçaklı) değer **yalnızca** metot-doğrulama figüründe ve
`yorum.md`'nin ilgili bölümünde, açıkça "iyimser / kaçaklı" etiketiyle kıyas olarak yer alır.

**Raporlanacak sınırlama.** Pencere dağılımı dengesiz (TP53 26, CDKN1A 22, HBB/HBD/HBA1 6,
INS 4) ve 5' UTR yalnızca 1 pencereye sahip — yani "CDS vs UTR" pratikte "CDS vs 3' UTR".
Bu, sonuç bölümünde açıkça belirtilecek.

### 7.3 Tm etiketinin düzeltilmesi

Nearest-Neighbor Tm modeli ~50 bp altı oligolar için geçerli; 2512 bp'lik bir transkript
için `84.6 °C` fiziksel anlam taşımıyor. Hesap kaldırılmaz, **doğru etiketlenir**:
- `biophysics` içine `tm_method` alanı (`"nearest_neighbor"` / `"gc_approximation"`).
- Tam transkript için GC-tabanlı yaklaşım kullanılır ve figür ekseni
  "Tm (GC yaklaşımı — NN uzun diziler için geçerli değil)" olarak yeniden adlandırılır.
- Ayrıca CDS'in ilk 40 bp'si için geçerli bir NN Tm ayrı alan olarak raporlanır.

### 7.4 Depo hijyeni

- **`requirements.txt`** (render ortamı: numpy, scipy, scikit-learn, matplotlib, biopython,
  requests) ve **`requirements-gpu.txt`** (torch cu117, transformers, peft, einops).
  Sürümler kurulu ortamlardan okunup sabitlenecek. `environment-dna.yml` ile Conda ortamı
  yeniden kurulabilir hâle getirilecek.
- **`LICENSE`** — MIT. *Bu benim kararım; başka bir lisans istersen değiştiririm.*
- **Kişisel yol temizliği.** `yorum.md`, `analysis_bundle.json`, `genomik_dashboard.html`
  ve `lora_benchmark.py` içindeki mutlak kullanıcı yolları (`<ev dizini>\...`) depo-göreli yollara
  çevrilecek; rapor üreticileri bundan böyle mutlak yol yazmayacak. Bir test bu kuralı
  koruyacak (çıktılarda mutlak kullanıcı yolu bulunmamalı).
- **`config.py` taşınabilirliği.** Sabit `Python314` / `miniconda3` yolları korunur ama
  genel keşif (herhangi bir conda kökü altında `envs/dna`, ardından `sys.executable`)
  eklenir; `EXTERNAL_COMPARE_DIR` isteğe bağlı hâle gelir.

### 7.5 Görsel güçlendirme

Mevcut 5 figürün görsel dili korunur. Değişiklikler bulguları görünür kılmaya odaklıdır:

- **Figür 2, Panel D:** Sınıflandırma metrikleri artık *gen-bazlı tutulan* değerlerle
  çizilir; yanına soluk/taralı biçimde eski rastgele-CV değeri "iyimser (kaçaklı)" etiketiyle
  eklenir. Kaçağın etkisi tek bakışta görünür.
- **Figür 3, Panel A:** Manşet metrik `delta_pll_per_bp_window` olur; tokenizasyonu kayan
  varyantlar çubuk üzerinde bir işaretle (⚠) ayrılır.
- **Yeni Figür 6 — "Metot Doğrulama":**
  - (A) Patojenik vs sessiz kontrol ayrımı: üç metrik için strip/box plot + ROC eğrisi ve AUC.
  - (B) ISM'in 135 varyantında Synonymous / Missense / Nonsense dağılımları.
  - (C) BPE token sayısı farkı ile ham ΔPLL arasındaki ilişki — kirlenmenin doğrudan kanıtı.
  - (D) Rastgele-CV vs gen-held-out metrik kıyası.
- **Dashboard:** Mevcut 4 sekmeye "5. Metot Doğrulama" sekmesi eklenir; aynı içerik
  etkileşimli olarak sunulur. Dashboard'un mevcut mimarisi ve sıfır-bağımlılık ilkesi korunur.
- **README:** Rozetler ve bulgu tablosu yeni rakamlarla güncellenir; "Bilimsel &
  Metodolojik Not" bölümü tokenizasyon ve kaçak sınırlamalarını açıkça anlatır.

### 7.6 Yürütme sırası

1. Kod değişiklikleri (7.1 → 7.4) ve test güncellemeleri.
2. Testler yeşil (`-W error`, 13+ test).
3. GPU'da tam yeniden koşum (`run_pipeline.py`, arka planda, ~15–20 dk).
4. Yeni figür + dashboard sekmesi (7.5) ve README/`yorum.md` güncellemesi.
5. Çıktı doğrulaması: mutlak yol yok, şema tutarlı, rakamlar figür/CSV/rapor arasında eşleşiyor.

---

## 7.7 Builder Kontrolü Sonrası Netleştirilenler

Tasarım, uygulamayı yapacak biri gözüyle yeniden okundu. Cevapsız kalan noktalar ve
verilen kararlar:

- **Pencere boyutu.** Tam-pencere PLL, mevcut `variant_context_radius = 128` ayarıyla
  257 bp'lik pencere üzerinde hesaplanır. Ref ve mut pencereleri eşit uzunlukta olduğundan
  bp-normalizasyonu kıyaslanabilir kalır.
- **`score_alignment_snps_mlm` içindeki `top_impact_snp`.** Şu an `min(delta_pll)` ile
  seçiliyor; yeni manşet metriğe (`delta_pll_per_bp_window`) geçirilecek. Aksi hâlde iki
  birey karşılaştırmasındaki "en etkili SNP" eski kirli metrikle seçilmeye devam ederdi.
- **`StratifiedGroupKFold` yedeği.** 6 gen ve dengesiz pencere dağılımı nedeniyle bazı
  katlar tek sınıflı kalabilir. Sıra: `StratifiedGroupKFold` → başarısızsa
  `LeaveOneGroupOut` → tek sınıflı kat atlanır ve atlanan kat sayısı metriklerle birlikte
  raporlanır (sessizce yutulmaz).
- **LoRA gen-ayrık bölme.** 4 gen eğitim / 1 gen doğrulama / 1 gen test, `seed` ile
  deterministik seçilir; her bölmede iki sınıfın da bulunması şartı aranır, sağlanamazsa
  bölme yeniden çekilir. Hangi genin nereye gittiği `metrics.json` ve bundle'a yazılır.
- **`--render-only` geriye dönük uyumu.** Eski bir `analysis_bundle.json` yeni anahtarları
  (`variant_discrimination`, `split_strategy`, `tm_method`) içermez. Render aşaması bu
  durumda çökmeyecek; mevcut `_draw_empty_panel` kalıbıyla ilgili paneli "bu koşumda
  üretilmedi" notuyla çizecek.
- **`tm_c` anahtarı korunuyor.** Dashboard ve testler `tm_c` okuyor; anahtar silinmez.
  Yanına `tm_method` ve CDS'in ilk 40 bp'si için `tm_nn_40bp` eklenir.
- **Test paketi.** `tests/test_bioplatform.py` şema testleri yeni alanlar için güncellenir;
  ayrıca iki yeni test eklenir: (1) çıktılarda mutlak kullanıcı yolu bulunmaması,
  (2) gruplanmış bölmede hiçbir genin aynı anda eğitim ve testte yer almaması.

---

## 8. Builder'a Bırakılanlar

- Tam-pencere PLL hesabında batch boyutu ve önbellek ayrıntıları (VRAM bütçesi içinde kalmak
  kaydıyla).
- `StratifiedGroupKFold` kat sayısının sınıf/grup dengesine göre uyarlanması.
- Yeni figürün tam panel yerleşimi ve renk ataması (mevcut palete sadık kalarak).
- Gereksinim dosyalarındaki sürüm sabitleme biçimi (`==` ya da `>=`).

---

## 9. Benim Kararlarım (kullanıcı onayı ile değişebilir)

| Karar | Gerekçe |
| :--- | :--- |
| Lisans MIT | Akademik/portföy deposu için en yaygın ve en az kısıtlayıcı seçenek. |
| Eski `delta_pll` silinmiyor, `delta_pll_core_raw` olarak saklanıyor | Geriye dönük kıyas mümkün kalsın, ama manşet olmasın. |
| Kaçaklı rakam yalnızca metot-doğrulama figüründe | İki rakam kümesinin dolaşıma girmemesi için (Yaklaşım B'nin reddedilme gerekçesi). |
| Tm hesabı kaldırılmıyor, etiketleniyor | Veri kaybı olmadan yanlış yorumun önlenmesi. |
| Gruplama = gen sembolü (pencere boyutu değişmiyor) | Kaçağı giderirken 70 pencerelik örneklemi korur. |
