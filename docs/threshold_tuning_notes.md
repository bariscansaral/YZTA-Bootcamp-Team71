# Sprint 3 — Threshold Tuning Notları

## Amaç
Modeli yeniden eğitmeden, glioma recall'ünü ve genel false negative (tümörü
kaçırma) oranını iyileştirmek.

## Yöntem
Standart argmax yerine, glioma olasılığı bir eşiği geçtiğinde doğrudan glioma
seçen özel bir karar kuralı kullanıldı. Eşik, precision-recall eğrisi taranarak
seçildi.

## Sonuç

| Metrik | Baseline (argmax) | Tuned (eşik=0.15) |
|---|---|---|
| Glioma recall | 0.753 | 0.868 |
| Glioma precision | 0.944 | 0.817 |
| Genel accuracy | 0.851 | 0.845 |
| False negative oranı (tümörü kaçırma) | 0.0757 | 0.0698 |

## Yorum
Bu bir "band-aid" çözümdür — modelin kendisi glioma'yı hâlâ net ayırt
edemiyor (Grad-CAM'de dağınık ısı haritası, bkz. model_report_v2.md §5.2).
Eşik ayarı, modelin zaten ürettiği olasılıkları farklı yorumlayarak
recall/precision dengesini kaydırır; glioma'nın altında yatan ayırt edilebilirlik
sorununu çözmez.

**Sprint 3 önerisi:** Eğer bu iyileştirme yeterli görülmezse, bir sonraki adım
focal loss ile modeli yeniden eğitmektir (bkz. Sprint 3 backlog).

## Kullanım (uygulamada)
`App_demo.py` içinde argmax yerine bu eşik kuralı uygulanabilir, ancak bu
demo/eğitim amaçlı bir prototip olduğundan medikal uyarı metninde
belirtilmelidir: eşik ayarı yanlış negatifi azaltırken yanlış pozitifi artırır.
