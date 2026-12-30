# Robust-SOT-Defense

**Hedef takibinde görsel bozulmalara karşı dayanıklı izleme**
*Occlusion-robust single object tracking*

Derin Öğrenme dersi dönem projesi. **Geliştirme sürüyor.**

## Problem
Takip edilen bir hedef (araç, kişi) köprü, ağaç, bina ya da duman arkasına geçtiğinde hazır takipçiler hedefi kaybedebilir veya yanlış bir nesneye kayabilir. Bu proje, hazır bir derin takipçinin üstüne şu katmanı ekler:

1. Takipçi çıktısına güvenilip güvenilmeyeceğine karar vermek,
2. Güvenilmediğinde kutuyu Kalman filtresiyle tahmin etmek,
3. Hedef çıkınca onu yeniden bulmak ve bulunan şeyin aynı hedef olduğunu doğrulamak.

## Nasıl çalışır ?
```
Kare ──► [Donuk ViT takipçi] ──► kutu + güven skoru
                                   │
              [Güven kapısı: skor eşiği veya öğrenilmiş ağ]
                     │                          │
                  güvenilir                güvenilmez
                     │                          │
           Kalman güncelle            Kalman tahmini (kırmızı kutu). Takipçi arkada çalışır;
           (yeşil kutu)               büyüyen pencerede hedef aranır. Toparlanan takipçiye ya da
                                      bulunan adaya yalnızca kimlik kontrolünden geçerse dönülür.
```
- **Takipçi:** OpenCV ViT takipçisi, hazır ağırlıklarla (bu projede eğitilmez).
- **Öğrenilmiş kapı:** Son 8 karenin skor, skor farkı, kutu sıçraması, alan oranı ve şablon benzerliğini kullanan modeller: ilk sürümde scikit-learn MLP; sonrasında elle geri yayılımlı NumPy ağı ve PyTorch ile doğrusal sınıflandırıcı, MLP, RNN, LSTM, GRU, Transformer encoder.
- **Yeniden yakalama:** Şablon eşleştirme (NCC), ardından takipçi skoruyla doğrulama.
- **Kimlik kontrolü:** bulunan adayın, arkada çalışan takipçinin toparlanmasının ve aranan görüntünün güncellenmesinin ilk karedeki hedefe benzeyip benzemediği denetlenir (piksel, renk, hazır ResNet18 veya ince ayarlı Siyam ResNet18).
- **Varsayılan ayar** ([configs/tracker_config.py](configs/tracker_config.py)): skor eşiği 0,30, takipçi durdurulmaz, temiz ilk görüntüyle ve üç boyutta arama; kimlik için ince ayarlı ResNet18 (ağırlığı yoksa hazır ResNet18). Takipçiyi durdurmak ve kapanmayı art arda birkaç güvenilmeyen kareden sonra ilan etmek seçenek olarak durur.

## Güncel sonuçlar
Hepsi **ara sonuçtur**. OTB100 sayıları **doğrulama** bölmesindendir; ayarlar aynı veride karşılaştırıldığı için iyimser olabilir. **Nihai test ölçümü bir kez yapıldı (aşağıda); ayarlar sonradan değiştirilmedi.** Kısaca: ince ayarlı ResNet18 kimlik kontrolü ve çok ölçekli arama ile sistem doğrulamada hem normal videolarda hem yapay tam kapanmada hazır takipçiyi geçiyor. Bu seçimler aynı doğrulama verisinde yapıldı.

### OTB100, nihai test ölçümü (27 sekans; Human3 indirilemedi; tek seferlik, ayar sonradan değişmedi)
Ana sistem: `esik:0.3,surdur,kimlik=siam,olcek`. Aralıklar sekanslar üzerinden bootstrap %95.
- **Yapay kapanma** (3 tohum, 78 kesit): başarı AUC yalın takipçi 0,408, ana sistem 0,467; fark +0,059 [0,029; 0,091]. Kimlik ağının katkısı (ana sistem - kimliksiz) +0,077 [0,049; 0,106]. Tohum 1'de fark tek başına belirsiz (+0,034 [-0,015; 0,084]).
- **Gerçek OTB videoları (normal koşu):** takipçi 0,515, ana sistem 0,510; fark -0,005 [-0,028; 0,019]. Yani gerçek videolarda ne kazanç ne zarar var; kazanç yapay kapanmalarda görüldü.
- Hız: takipçi 44-63 fps, ana sistem 15-18 fps (CPU).

### OTB100, doğrulama bölmesi (19 sekans; 1 sekans indirilemedi)
Success AUC; yapay kapanma sütunları üç farklı engel yerleşiminin ortalamasıdır. Engeller aniden beliren yapay yamalardır ve gerçek kapanmanın yerini tutmaz.

| Sistem | Normal videolar | Yapay tam kapanma | Geri bulma (yapay) |
|---|---|---|---|
| Takipçi tek başına | 0,570 | 0,475 | 0,42 |
| Eşik 0,30, takipçi durdurulur | 0,501 | **0,565** | **0,63** |
| Eşik 0,30, takipçi durdurulmaz | 0,589 | 0,498 | 0,51 |
| Aynısı + yalnızca çok ölçekli arama (kimlik kontrolü yok) | 0,576 | 0,499 | 0,49 |
| Aynısı + çok ölçekli arama + piksel benzerliğiyle kimlik | 0,604 | 0,519 | 0,55 |
| Eşik 0,30, durdurulmaz + ResNet18 kimlik | **0,599** | 0,545 | 0,54 |
| Aynısı + temiz görüntüyle çok ölçekli arama | 0,586 | 0,551 | 0,53 |
| Eşik 0,30, durdurulmaz + ince ayarlı (Siyam) kimlik | 0,586 | 0,566 | 0,60 |
| **Aynısı + çok ölçekli arama** | **0,633** | **0,584** | **0,65** |

- Takipçiyi durduran tasarım yapay kapanmada fayda sağlıyor, normal videolarda zarar veriyor (19 sekansın 8'inde takipçiden kötü).
- Durdurmayan tasarım normal videolarda zararsıza yakın; oradaki 0,019'luk fark tek sekanstan geliyor (o çıkınca fark yaklaşık 0), takipçiden üstünlük gösterilmiş değil.
- **ResNet18 kimlik kontrolü** (ImageNet ağırlıkları, bu projede eğitilmedi): kapanmada takipçiye fark +0,070; üç engel yerleşiminde de benzer ve %95 aralığı sıfırın üstünde. Aynı tasarıma katkısı kapanmada yaklaşık +0,05. Normal videolardaki +0,029'luk farkın çoğu tek sekanstan geliyor (o çıkınca +0,011).
- **İnce ayarlı kimlik + çok ölçekli arama:** takipçiye fark normalde +0,063 (%95 aralık +0,003 ile +0,136), kapanmada +0,109 (+0,059 ile +0,166); 19 sekansın 1'inde takipçiden kötü. Normaldeki farkın büyük bölümü iki sekanstan geliyor (onlar çıkınca +0,017). Ölçeksiz halinin hazır ResNet18'e üstünlüğü yok (normalde -0,012, kapanmada +0,021).
- Renk histogramıyla kimlik kontrolü bu başarıyı vermedi (0,563 / 0,469).
- **Kazancın ayrışımı** (ölçüt sonuçlar görülmeden yazıldı; "temiz görüntüyle çok ölçekli arama" tek seçenek olarak ölçüldü, iki parçası ayrılmadı):
  - Kimlik kontrolü olmadan çok ölçekli arama fayda vermedi: ölçeksiz hale fark normalde -0,013, kapanmada +0,001.
  - Aynı ölçekli aramada ince ayarlı ağın katkısı (kimliksiz hale göre): kapanmada +0,084 (%95 aralık +0,039 ile +0,131; üç yerleşimde de benzer), normalde +0,056 (+0,002 ile +0,127). Normaldeki farkın çoğu üç sekanstan geliyor (en büyük ikisi çıkınca +0,013).
  - Hazır ResNet18'in aynı karşılaştırmadaki katkısı: kapanmada +0,052 (+0,015 ile +0,093), normalde +0,010 (kesin değil).
  - Basit piksel benzerliğine göre hazır ResNet18 üstünlük göstermedi (normalde -0,018, tek sekanstaki büyük kayıp; kapanmada +0,033, aralık sıfırı içeriyor). İnce ayarlı ağ ölçütü sağladı: kapanmada +0,065 (+0,022 ile +0,115), normalde +0,029 (kesin değil).
  - İnce ayarlı modelin epoch'u, öğrenme oranı ve eşiği doğrulamada seçildiği için bu karşılaştırmalar onun lehine iyimser olabilir.
- "Aynı nesne mi?" sorusunda doğrulama AUROC: piksel benzerliği 0,861, renk 0,833, hazır ResNet18 0,950, ince ayarlı ResNet18 0,980. Aynı doğru-hedef kabul oranında (%88) yanlış adayları reddetme: hazır %84,0, ince ayarlı %95,5.
- İnce ayarlı modelin eğitim sekanslarında seçilen eşiği yeni videolara uymadı (doğru hedeflerin yalnızca %36'sını kabul etti); bu yüzden onun eşiği doğrulama sekanslarında seçildi. Eğitimsiz yöntemlerin eşikleri eğitim sekanslarındandır.
- İnce ayarlı modelin epoch'u, öğrenme oranı ve eşiği doğrulamada seçildiği için doğrulama sayıları onun lehine daha iyimser olabilir.
- Eğitimi 4 farklı tohumla tekrarlayınca (lr 1e-4, epoch doğrulamada seçilir) dördü de hazır ağı geçti: AUROC 0,982 ± 0,006 (hazır 0,950), sekans içi 0,976 ± 0,005 (0,948), hazır ağın kabul oranında (%88) yanlış aday reddi %96,4 ± 1,6 (%84,0). Aynı tohumun yeniden koşusu bile bit düzeyinde aynı sonucu vermedi (GPU hesabı). Aynı kabul oranını veren eşik tohumdan tohuma 0,47 ile 0,62 arasında değişti: her yeni eğitimde eşik yeniden belirlenmelidir.
- Tasarım seçenekleri (tek tohum, açıklayıcı): son iki bloğu da eğitmek (AUROC 0,976), veri artırmayı kapatmak (0,972) ve toplu normalizasyonu açmak (0,976) tohumlar arası değişimden (0,974-0,989) açıkça ayrılmadı; ilk ve üçüncüsünde en iyi epoch 1'dir (hemen ezberleme).
- Doğrulamada 13 ayar karşılaştırıldı; seçim iyimserliği olabilir.
- Koddaki varsayılan artık tablonun son satırıdır. Eski varsayılan (eşik 0,45, durdurulur) normal videolarda 0,472 idi. Benzer görünümlü iki aracın olduğu bir geliştirme videosunda (elle etiketli) sistem hazır takipçiden kötü kaldı (AUC 0,47; takipçi 0,62): hedefi köprüden sonra daha erken yakaladı, ama bir süre sonra kutu iki aracı birden kapsayacak şekilde büyüdü. Bu, çok ölçekli arama olmadan da yaşandı (0,48).

### Güven modelleri
Doğrulama karelerinde "takipçi kutusu doğru mu?" (OTB eğitim sekanslarında eğitildi, 3 tohum, model başına öğrenme oranı araması):

| Takipçi skoru | Doğrusal | RNN | GRU | LSTM | MLP | NumPy ağı | Transformer |
|---|---|---|---|---|---|---|---|
| 0,924 | 0,936 | 0,936 | 0,934 | 0,929 | 0,928 | 0,927 | 0,921 |

Satırdaki değerler AUROC'tur. **Uçtan uca takipte bu modellerin hiçbiri basit skor eşiğini geçemedi.** Karar eşiği önce kare düzeyinde F1 ile seçildi; bu eşikte modeller çok daha sık yanlış alarm veriyordu. Bunun nedeni olup olmadığını sınamak için iki modelde (doğrusal, RNN) yanlış alarm oranı düşürülen eşikler, ölçütü önceden yazılarak ayrıca denendi: sekiz ayarın hiçbiri aynı tasarımdaki skor eşiğini hem normal hem kapanmalı videolarda geçemedi. Yani yalnızca eşik seçimi bu farkı açıklamıyor; nedeni henüz bilinmiyor.

Eğitim deneylerinde (MLP) belirleyici etken öğrenme oranıydı; optimizasyon yöntemleri ve öğrenme oranı planları benzer sonuç verdi, dropout sonucu hafifçe kötüleştirdi.

Ek eğitim deneyleri (hepsi açıklayıcı; 3 tohum, doğrulama; model değişmedi):
- **Aktivasyon, başlatma, normalizasyon, kayıp** (`scripts/run_experiments_ek.py`, MLP): tanh en iyi sonucu verdi (AUROC 0,937; ReLU 0,928; fark tohumlar arası değişimin üstünde). Sigmoid yavaş yakınsadı (60 epoch sınırına dayandı). He, Xavier ve küçük rastgele başlatma varsayılandan ayrılmadı; **hepsi sıfır başlatma hiç öğrenemedi** (AUROC 0,500, simetri). Yığın normalizasyonu ayrılmadı, katman normalizasyonu hafif kötüydü (0,921) ve en iyi epoch'u 19'dan 47'ye çıkardı. Sınıf ağırlıklı ve focal kayıp AUROC'u değiştirmedi (doğrulama kaybı düz cross-entropy olduğu için bu kayıplarda doğal olarak daha kötü görünür).
- **Gradyan normları** (`scripts/run_e11_gradyan.py`): RNN'de eski kareler karara çabuk etkisini yitirdi (K=16'da ilk adım / son adım gradyan oranı 0,012); LSTM bunu en iyi korudu (K=8'de 0,81, K=16'da 0,13), GRU ortada. K=32'de üçünde de çok küçük (0,006-0,007); eğitim zaten 1-2 epoch'ta durdu. Gradyan kırpma sonucu değiştirmedi (gradyan normları 0,2-1,0: patlama yok). Daha uzun pencere AUROC'u biraz artırdı (RNN 8 karede 0,936, 32 karede 0,940); takipte sınanmadı.
- **Görselleştirmeler** (`scripts/gorsellestir.py`, çıktı `videos/gorseller/`): ilk katman filtreleri; ince ayarda yalnızca layer4 değişti (göreli ağırlık değişimi %11,4); vanilla saliency; t-SNE (doğrulama kırpıntıları; hazır ve ince ayarlı gömme için aynı sekanstan komşu oranı 0,993 ve 0,990: iki ağ da hedefleri sekansa göre kümeliyor, ince ayarın kazancı bu ölçüde görünmüyor); güven modeli Transformer'ının dikkati neredeyse düz (8 karenin her birine yaklaşık %12,5).

### İlk sürümün sentetik veri sonuçları
Aşağıdakiler eski varsayılan ayar ve scikit-learn MLP ile ölçülmüştür.

**Sentetik test, kare düzeyinde "takipçi doğru mu?"** (70 videonun video bazında 42/14/14 eğitim/doğrulama/test bölmesi; eşikler doğrulamada seçildi)

| Kapı | AUROC | F1 |
|---|---|---|
| Skor eşiği | 0,847 | 0,886 |
| Öğrenilmiş ağ | 0,959 | 0,947 |

**Uçtan uca takip, 12 yeni sentetik video**

| Sistem | Success AUC | Precision@20px | Recovery |
|---|---|---|---|
| Takipçi tek başına | 0,634 | 0,713 | 0,58 |
| Skor eşiği + yeniden yakalama | 0,734 | 0,848 | 0,75 |
| Öğrenilmiş kapı + yeniden yakalama | 0,719 | 0,839 | 0,75 |

Öğrenilmiş ağ kare düzeyinde daha iyi, ancak uçtan uca ortalamada skor eşiğini geçemedi.

**Köprü videosu** (yapay zeka ile üretilmiş tek video; renkten çıkarılan **yaklaşık** etiketler, 218 kare)

| Sistem | Success AUC | Precision@20px |
|---|---|---|
| Takipçi tek başına | 0,350 | 0,405 |
| Skor eşiği 0,61 (sentetik doğrulamada seçilen) | 0,320 | 0,411 |
| Skor eşiği 0,45 (ilk sürümün varsayılanı) | 0,740 | 0,924 |
| Öğrenilmiş kapı | 0,645 | 0,903 |

Sonuç eşiğe çok duyarlı: sentetik veride seçilen eşik bu videoya uymuyor. Varsayılan 0,45 eşiğinin hangi veriye bakılarak belirlendiği bilinmediği için bağımsız bir seçim sayılmamalı. Tek videodan genel sonuç çıkarılamaz.

## Sınırlılıklar
- Kutu aniden büyüyünce güvenmeme kuralı (`,buyume=1.5`; kutu alanı son 5 güvenilen kutunun en eskisinin 1,5 katını aşarsa) denendi: benzer iki araçlı geliştirme videosunu düzeltti (AUC 0,468 -> 0,684), ama OTB doğrulamada ortalamayı düşürdü (normal 0,633 -> 0,591, kapanma 0,584 -> 0,564; en çok Crowds ve MotorRolling), bu yüzden varsayılan değil, kapalı bir seçenektir.
- Normal takipte kimlik denetimi (`,denetim=5`; kutu art arda 5 kare kimlik eşiğinin altında kalırsa hedef yeniden aranır) denendi. Jogging.1'de iki koşucuyu birden kapsayan kutuyu düzeltti (AUC 0,629 -> 0,665; takipçi 0,702), ama 17 doğrulama sekansında ortalama fayda göstermedi: normal videolarda -0,006 [-0,055; 0,049] (4 iyi, 5 kötü), yapay kapanmada -0,002 [-0,025; 0,018]. Biker ve MotorRolling'de zarar verdi, ClifBar'ın normal videosunda yarar sağladı. Bu yüzden kapalı bir seçenektir. Ölçümde hazır ResNet18 kullanıldı (ince ayarlı ağırlık yoktu); Rubik, Sylvester ve Walking indirilemedi. İnce ayarlı ağla Jogging.1'deki hata denetim olmadan da oluşmadı (AUC 0,712); bu tek videoluk bir gözlemdir, denetim ayarı ince ayarlı ağla ölçülmedi.
- Kapanma sırasında tahmin kutusu hedefin gerisinde kalabilir.
- Aday konumlar piksel benzerliğiyle üretilir. Kimlik kontrolü görünümü aynı olan iki nesneyi (ör. aynı model iki araç) ayıramaz.
- Güven modelleri yalnızca 5 sayısal özellik görüyor; görüntünün kendisine bakmıyor. ResNet18 yalnızca kimlik kontrolünde kullanılıyor.
- OTB'nin kapanma etiketi sekans düzeyindedir; hangi karelerin kapalı olduğunu söylemez.
- OpenCV takipçisi tepki haritası vermediği için PSR gibi ölçüler kullanılamıyor.

## Planlananlar
- Güven modellerinin takipte neden fayda sağlamadığının incelenmesi

## Kurulum
Python 3.11 veya üstü gerekir (sabitlenen sürümler için); mevcut takip ve eğitim kodu CPU'da çalışır. Denenen ortam: Windows 11, Python 3.13.5, OpenCV 4.10.0, NumPy 2.4.2.

```
git clone https://github.com/MelihAliCagman/Robust-SOT-Defense.git
cd Robust-SOT-Defense
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

PowerShell sanal ortamı etkinleştirmeyi engellerse: `Set-ExecutionPolicy -Scope Process Bypass`. OpenCV paketlerinden yalnızca `opencv-contrib-python` kurulu olmalıdır; birden fazla OpenCV paketi birbirinin dosyalarını ezer.

**PyTorch (planlanan derin modeller için), NVIDIA ekran kartıyla:**
```
pip install -r requirements-gpu.txt
```
Yaklaşık 2 GB indirir. Güncel bir NVIDIA sürücüsü gerekir. RTX 3050 Laptop (4 GB) üzerinde denendi.

**Kurulumu doğrulama** (PyTorch kurulduktan ve takipçi modeli indirildikten sonra):
```
python scripts/check_env.py vit.onnx
```

Takipçi modeli depoda yoktur, [OpenCV Zoo](https://github.com/opencv/opencv_zoo)'dan indirilir:
```
curl.exe -L -o vit.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_tracking_vittrack/object_tracking_vittrack_2023sep.onnx
```
Dosya 714726 bayt olmalıdır.

Linux veya macOS'ta sanal ortam `source .venv/bin/activate` ile açılır ve `curl.exe` yerine `curl` yazılır. Colab için [main_colab.ipynb](main_colab.ipynb) dosyasına bakın.

## Kullanım
```
# Kurulum testi (sentetik sahne)
python scripts/selftest.py vit.onnx

# Kendi videonuzda: takipçi ve sistem yan yana (mp4, skor grafiği, csv)
python scripts/run_video.py --video video.mp4 --start 0 --box X Y W H --model vit.onnx --out out

# Etkileşimli demo: hedefi fareyle seçin; takipçi ve sistem yan yana, altta sistemin o an ne yaptığı
python scripts/demo.py video.mp4

# Eğitim verisi üretimi
python scripts/dump_features.py vit.onnx 70 feats_synth.npz

# Güven ağını eğitme ve ölçme (confidence_net.pkl ve gate_thresholds.npz üretir)
python scripts/train_eval_gate.py feats_synth.npz

# Skor eşiği ve öğrenilmiş kapıyı sentetik videolarda karşılaştırma (önceki adımın iki çıktısını okur)
python scripts/compare_gates.py vit.onnx --num_videos 12

# İsteğe bağlı: aynı iki adım, ek olarak kırmızı hedefli bir videoda da ölçer
python scripts/train_eval_gate.py feats_synth.npz vit.onnx video.mp4 START X Y W H
python scripts/compare_gates.py vit.onnx video.mp4 START X Y W H 12
```
- Eğitim ve karşılaştırma her koşuyu `experiments/<tarih-saat>_<ad>/` altına kaydeder: `run.json` (ayarlar, tohum, kod sürümü, paket sürümleri, girdi dosyası özetleri), `metrics.json`, tablolar, grafikler ve eğitilen model. Özet satırları `experiments/summary.jsonl` dosyasında birikir. `--run_name` ile ad verilir. Bu klasör Git'e girmez.
- `X Y W H`: başlangıç karesindeki hedef kutusu (sol üst köşe, genişlik, yükseklik).
- `--video` bir görüntü klasörü de olabilir.
- Eğitim ve karşılaştırma video gerektirmez. İsteğe bağlı video bölümü yalnızca **kırmızı** hedefli videolarda anlamlıdır: etiket renkten yaklaşık olarak çıkarılır.
- Selftest için 27 Kasım 2026 ölçümü: takipçi 0,754 / skor + Kalman 0,421 / yeniden yakalamalı 0,828 (Success AUC). Farklı ortamlarda değerler değişebilir.
- `selftest.py` ve `compare_gates.py`, yukarıdaki ilk sürüm sayıları tekrarlanabilsin diye ilk sürümün ayarını (`FIRST_VERSION`) kullanır; kimlik ağı gerektirmez.
- `run_video.py` güncel varsayılan sistemi çalıştırır ve PyTorch ister (`requirements-gpu.txt`; hazır ResNet18 ağırlığı ilk çalıştırmada indirilir). Eğitilmiş ağırlık depoda olmadığı için, `train_siamese.py` çalıştırılmadıysa hazır ResNet18 kullanılır ve bu ekrana yazılır. `--kimlik yok` kimlik kontrolünü kapatır; bu birleşim ölçülmemiştir.

Videoda yeşil kutu takibi, kırmızı kutu kapanma durumundaki Kalman tahminini gösterir.

### Demo
Seçim ekranında `D/A` ve `E/Q` ile başlangıç karesine gidilir, hedef fareyle çizilir, `Enter` ile başlatılır. Oynarken: `Boşluk` durdurur, `E` tek kare ilerletir, `K` arama penceresi ve adayları gizler, `P` işlenen kareleri gerçek hızında yeniden oynatır, `R` yeni hedef seçtirir. Alt panelde durum açıklaması, takipçi skoru ve kimlik benzerliği (eşikleriyle), hafızadaki ilk görüntü, aranan görüntü ve zaman çizgisi bulunur. Normal takipte kimlik göstergesi gri çizilir: o sırada takibin sürmesine karar vermez (yalnızca geri dönüşlerde ve aranan görüntü güncellenirken kullanılır). Takip kararlarını `core/pipeline.py` verir; demo onları yalnızca gösterir.

- Seçim yapmadan başlatmak: `--start KARE --box X Y W H`. Pencere açmadan videoya kaydetmek: `--box ... --save demo.mp4 --headless`.
- Canlı oynatma videonun hızından yavaştır: iki takipçi işlemcide çalışır, ayrıca kimlik ağı ve ekran çizimi vardır. Hazır takipçi sistemle paralel çalışır, sıradaki kareler arka planda hazırlanır; arka planda eğitim koşarken bile RTX 3050 dizüstüde 720p videolarda saniyede yaklaşık 11 kare ölçüldü (sıralı yürütmede 8). Akıcı izlemek için `P` ile tekrar oynatılabilir.

### Kimlik ağı neye bakıyor? (Grad-CAM)
```
python scripts/gradcam.py video.mp4 --start 0 --box X Y W H --out gradcam.png
```
Videoyu varsayılan sistemle koşturup örnek kırpıntılar seçer (ilk görünüm, takip, yeniden bulunduğu kare, reddedilen adaylar) ve her birinde benzerlik puanını artıran bölgeleri hazır ve ince ayarlı ağ için yan yana gösterir ([core/gradcam.py](core/gradcam.py)). Okurken:
- `layer4` haritası 4 x 4 hücredir (`--layer layer3` ile 8 x 8). Bu katmanda harita puanın konumlara göre tam dökümüdür, ama kabadır ve merkezde toplanmaya yatkındır: düz, dokusuz bir kırpıntıda hazır ağın haritası da ortada tepe yaptı. Bu yüzden ortadaki bir leke tek başına "ağ nesneye bakıyor" kanıtı sayılmamalı.
- Kırpıntıyı kareye tamamlayan dolgu bölgelerine de katkı düşebiliyor; bunun puana etkisi incelenmedi.
- Her harita kendi içinde ölçeklenir. Reddedilen bir adayda parlayan bölge "ret nedeni" değil, düşük puana en çok katkı veren yerdir.
- Gradyan alınırken özellik vektörünün uzunluğu sabit sayılır; aksi halde birbirine çok benzeyen görüntülerde gradyan sıfıra gider ve harita gürültüye dönüşür.

## OTB100 verisi
```
python scripts/download_otb.py

# İnen veriyi denetle; istenirse seçilen sekansların kutularını çizip gözle kontrol et
python scripts/check_otb.py --preview David Jogging.2
```
Kodda sekanslar [utils/otb_dataset.py](utils/otb_dataset.py) ile okunur (`list_sequences()`, `load_sequence("David")`). Okuyucu kare ve etiket sayısı beklenmedik biçimde uyuşmazsa hata verir; David'de etiketler 300. kareden başlar. Gerçek kutusu geçersiz kareler `Sequence.valid` ile işaretlenir ve değerlendirmede sayılmamalıdır.

Eğitim, doğrulama ve test bölmesi [configs/otb_split.json](configs/otb_split.json) dosyasında sabittir (`load_split("val")`); [scripts/make_otb_split.py](scripts/make_otb_split.py) ile üretilmiştir. Aynı sahne veya kişiden gelen sekanslar aynı bölmededir. Test listesi, bu veri üzerinde hiçbir ayar ve eğitim yapılmadan belirlenmiştir.

### OTB değerlendirmesi
```
# Doğrulama bölmesinde takipçi tek başına ve güncel sistem (PyTorch ister; eğitilmiş ağırlık yoksa hazır ResNet18)
python scripts/run_benchmark.py --split val

# Birkaç ayarı birlikte karşılaştırma
python scripts/run_benchmark.py --split val --methods takipci esik:0.45 "esik:0.3,surdur" "esik:0.3,onay=3"
```
İki yöntemin farkı ve sekanslar üzerinden bootstrap %95 aralığı (birden çok koşu verilirse, ör. engel tohumları, önce sekans içinde ortalanır):
```
python scripts/bootstrap_fark.py experiments/<koşu> --method "esik:0.3,surdur,kimlik=siam,olcek" --reference takipci
```

`--synthetic_occlusion`: her sekanstan alınan bir kesite, hangi karelerde olduğu bilinen yapay bir engel eklenir ([utils/otb_occlusion.py](utils/otb_occlusion.py)); geri bulma oranı (10 kare içinde IoU > 0,5) ve kapanma sonrası AUC de ölçülür. Ayrıca `per_sequence.csv` dosyasına dönüş gecikmesi yazılır: hedef göründükten kaç kare sonra kutu 5 kare art arda IoU > 0,5 olmaya başlıyor (`reacquired`, `reacquire_delay`). Bu ikinci ölçü, hedefin engelin arkasından yavaş çıktığı videolarda 10 karelik sürenin yetmediği görülünce eklendi. Engeller gerçek kapanmanın yerini tutmaz.

`,surdur`: kapanmada takipçi durdurulmaz, kendi toparlanırsa ona dönülür. `,onay=N`: kapanma ancak art arda N güvenilmeyen kareden sonra ilan edilir. İkisi de verilmezse takipçi ilk güvenilmeyen karede durdurulur.
Kimlik kontrolü için önce eşikler belirlenir (ResNet18 ağırlıkları ilk çalıştırmada indirilir; `requirements-gpu.txt`):
```
python scripts/calibrate_identity.py
python scripts/run_benchmark.py --split val --methods takipci "esik:0.3,surdur" "esik:0.3,surdur,kimlik=resnet,olcek"
```
Kimlik ağını OTB eğitim sekanslarıyla ince ayarlamak (Siyam, üçlü kayıp; yalnızca son ResNet bloğu) ve eşiğini eklemek:
```
python scripts/train_siamese.py
python scripts/calibrate_identity.py
python scripts/run_benchmark.py --split val --methods takipci "esik:0.3,surdur,kimlik=siam,olcek"
```
Eğitilen ağırlıklar `models/` altına yazılır ve depoda tutulmaz. `configs/identity_thresholds.json` içindeki `siam` eşiği belirli bir eğitim koşusuna aittir; yeniden eğitince `calibrate_identity.py` tekrar çalıştırılmalıdır.

`,kimlik=<ncc|renk|resnet|siam>` kimlik kontrolünü, `,olcek` ise temiz ilk görüntüyle ve farklı boyutlarda aramayı açar. `,denetim=N` normal takipte de kimliğe bakar: kutu art arda N kare eşiğin altında kalırsa hedef yeniden aranır (demoda `--denetim N`).

Kendi videonuzda hedefi fareyle etiketleyip ölçmek için:
```
python scripts/label_video.py video.mp4
python scripts/eval_labeled.py video.mp4 --save_video
```

Her yöntem için Success AUC, Precision@20, FPS, kapanma etiketli sekansların ayrı ortalaması ve takipçi tek başınadan kötü/iyi olunan sekans sayısı raporlanır. Başarı, hassasiyet ve takipçi skorunun ROC grafiği ile bütün tahmin kutuları `experiments/` altına kaydedilir. Test bölmesi yalnızca nihai ölçüm içindir: test sekansı içeren her koşu `--final` ister. OTB hangi karelerin kapalı olduğunu belirtmediği için burada Recovery ölçülmez.

### Güven modeli eğitimi (PyTorch, `requirements-gpu.txt`)
```
# Eğitim ve doğrulama sekanslarından veri (test bölmesinden veri çıkarılmaz)
python scripts/dump_otb_features.py --split train --occlusion_seeds 100 101 102
python scripts/dump_otb_features.py --split val --occlusion_seeds 100

# Eğitim kodunun kontrolleri: başlangıç kaybı yaklaşık ln 2, küçük örnekte aşırı uyum
python scripts/check_training.py datasets/features/otb_train.npz

# Bütün güven modellerini eğitip doğrulamada karşılaştırma
python scripts/train_confidence.py --train datasets/features/otb_train.npz --val datasets/features/otb_val.npz

# Hiperparametre deneyleri: öğrenme oranı, optimizasyon yöntemi, öğrenme oranı planı, düzenleme
python scripts/run_experiments.py --train datasets/features/otb_train.npz --val datasets/features/otb_val.npz
```
```
# Her modele kendi öğrenme oranını arayarak eğitme; takipte kullanım için gates.json yazılır
python scripts/train_confidence.py --train datasets/features/otb_train.npz --val datasets/features/otb_val.npz --lr 3e-5 1e-4 3e-4 1e-3 --numpy_lr 0.005 0.01 0.05 --weight_decay 0.097 --batch_size 512

# Eğitilmiş bir modeli güven kapısı olarak uçtan uca ölçme
python scripts/run_benchmark.py --split val --gates experiments/<koşu>/gates.json --methods takipci ag:lstm "ag:lstm,surdur"
```
Modeller: elle geri yayılımlı NumPy ağı ([core/numpy_mlp.py](core/numpy_mlp.py)), doğrusal sınıflandırıcı, MLP, RNN, LSTM, GRU ve Transformer encoder ([core/torch_models.py](core/torch_models.py)); ortak eğitim döngüsü [core/torch_trainer.py](core/torch_trainer.py). 

Resmî site erişilemediği için betik Internet Archive kopyalarını indirir; bazı sekansların arşiv kopyası yoktur. Veri bu depoya dahil değildir ve buradan dağıtılmaz. Veri setinin hakları sahiplerine aittir; kullanım koşulları bu projede doğrulanmamıştır.

## Depo yapısı
```
configs/       eşikler ve ayarlar
core/          takipçi sarmalayıcı, Kalman, özellikler, güven ağı, durum makinesi
utils/         kutu işlemleri, OTB okuyucu, video okuma ve argümanları, çizim, sentetik sahne ve kapanma, renkten yaklaşık etiket
evaluation/    metrikler, sekans kümesi karşılaştırması, deney kaydı, grafikler
scripts/       kurulum kontrolü, test, video çalıştırma, eğitim, karşılaştırma, veri indirme ve denetleme
```

## Yapay zeka kullanımı
Bu proje gerçekleştirilirken yapay zeka araçlarından destek alınmıştır. Köprü örnek videosu da yapay zeka ile üretilmiştir.
