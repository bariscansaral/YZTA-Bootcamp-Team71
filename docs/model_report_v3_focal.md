# Sprint 3 Model Raporu (v3 — Focal Loss) — NİHAİ

**Proje:** NeuroScan AI · **Takım:** NeuroVision (Takım 71)
**Sorumlu:** Pelşin Gündüz (ML/DL Developer) · **Sprint:** 3

---

## 1. Motivasyon

v2 modelinde (bkz. `model_report_v2.md`) glioma recall düşüktü (0.73) ve
Grad-CAM analizi bunun nedeninin modelin glioma'da net bir ayırt edici
bölgeye kilitlenememesi olduğunu gösteriyordu. Sprint 3'te bu sorunu üç
farklı yaklaşımla test ettik.

## 2. Denenen Yaklaşımlar ve Sonuçlar

| Yaklaşım | Glioma recall | Meningioma recall | Accuracy | FN oranı* |
|---|---|---|---|---|
| v2 baseline (class_weight="balanced") | 0.734 | 0.72 | 0.847 | 0.0747 |
| v2 + karar eşiği (threshold=0.15) | 0.811 | 0.66 | 0.854 | 0.0698 |
| **v3 — focal loss (elle ayarlı alpha)** | **0.75** | **0.71** | **0.85** | 0.0757 |
| v3 + karar eşiği (threshold=0.15) | 0.868 | 0.56 | 0.845 | 0.0698 |

*FN oranı: gerçekte tümörlü olup "tümör yok" diye yanlış sınıflanan görüntü oranı (en kritik güvenlik metriği).

### 2.1 Threshold tuning (v2 üzerinde)

Model yeniden eğitilmeden, glioma olasılığı için karar eşiği düşürüldü.
Glioma recall'ü belirgin şekilde artırdı (0.734→0.811) ama bunu meningioma
recall'ünü feda ederek yaptı (0.72→0.66) — model sınırdaki vakaları
meningioma yerine glioma'ya kaydırdı. Detaylar: `threshold_tuning_notes.md`.

### 2.2 Focal loss — ilk deneme (sayıya dayalı alpha)

İlk denemede alpha, sınıf örnek sayısının tersiyle hesaplandı. Bu YANLIŞ
çıktı: glioma dört sınıf içinde en kalabalık olanı (1932 örnek), bu yüzden
count-tersi yaklaşım glioma'ya otomatik olarak EN DÜŞÜK ağırlığı verdi —
v2'deki class_weight ile aynı hatayı tekrarladı. Sonuç v2'den bile kötüydü
(accuracy 0.84, FN oranı 0.0826).

### 2.3 Focal loss — düzeltilmiş (zorluğa dayalı, elle alpha)

Alpha, örnek sayısı yerine hangi sınıfların birbirine karıştığına göre elle
belirlendi: glioma=1.3, meningioma=1.2, no=0.8, pituitary=0.8 (gamma=2.0).

**Bu, denediğimiz seçenekler arasında en dengeli sonucu verdi:** hem glioma
(0.75) hem meningioma (0.71) recall'ü kabul edilebilir seviyede, accuracy
v2'den bile hafif yüksek (0.85), FN oranı v2 baseline'a çok yakın (0.0757
vs 0.0747).

### 2.4 Threshold + focal loss birleşimi — denendi, reddedildi

v3 (focal) modeline threshold trick'i de uyguladık. Glioma recall'ü daha da
artırdı (0.868) ama meningioma recall'ünü **0.56'ya çökertti** — iki
düzeltme üst üste binince birbirini aşırı güçlendirdi. Bu kombinasyon
kullanılmıyor.

## 3. Karar

**Nihai model: `models/neuroscan_mobilenetv2_v3_focal.keras`, standart
argmax ile (ekstra karar eşiği kuralı YOK).**

Gerekçe:
- Tek bir sınıfı diğerinin pahasına iyileştirmiyor — glioma ve meningioma
  birlikte kabul edilebilir seviyede
- Uygulamada (App_demo.py / Taha'nın entegrasyonu) özel bir "eşik kuralı"
  eklemeye gerek kalmıyor — `model.predict()` çıktısı doğrudan kullanılabilir,
  bu hem daha temiz bir mimari hem klinik açıdan daha savunulabilir
  (standart olmayan karar kuralı yerine standart softmax + argmax)
- FN oranı v2 baseline ile pratikte aynı (0.0757 vs 0.0747) — kötüleşme yok

## 4. Bilinen Sınırlar (Sprint 4 / sonrası için)

- Glioma recall (0.75) hâlâ ideal değil; kök neden Grad-CAM'de görülen
  dağınık dikkat haritası — mimari düzeyde bir çözüm (örn. daha yüksek
  çözünürlüklü backbone, ek veri) gerekebilir
- Validation/test farkı (olası slice-level data leakage) çözülmedi;
  dataset'te hasta/vaka ID'si bulunmadığından grouped split uygulanamıyor
- Denemeler tek seed ile yapıldı; sonuçlarda bir miktar gürültü payı olabilir

## 5. Çıktılar

| Dosya | İçerik |
|---|---|
| `models/neuroscan_mobilenetv2_v3_focal.keras` | Nihai model |
| `models/labels.json` | Sınıf sırası |
| `assets/model_results/confusion_matrix_v3_focal.png` | Confusion matrix |
| `assets/model_results/classification_report_v3_focal.txt` | Precision/recall/F1 |
| `assets/model_results/training_curves_v3_focal.png` | Eğitim eğrileri |
| `docs/threshold_tuning_notes.md` | Threshold denemesi detayları (referans, kullanılmadı) |

## 6. Medikal Uyarı

Bu proje klinik tanı koymaz; eğitim ve karar destek prototipidir. Test
setinde ölçülen kaçırılan tümör oranı (%7.57), sistemin bir hekimin
değerlendirmesinin yerine geçemeyeceğini göstermektedir.
