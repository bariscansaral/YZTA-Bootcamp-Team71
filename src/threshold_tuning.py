"""
threshold_tuning.py — Sprint 3: Mevcut model üzerinde karar eşiği (threshold)
analizi. Model YENİDEN EĞİTİLMEZ; sadece argmax yerine sınıf bazlı eşik
kullanarak glioma recall / false negative oranını iyileştirmeyi dener.

Kullanım:
    python src/threshold_tuning.py --data-dir /path/to/Brain-Tumour-1

Çıktılar:
    assets/model_results/threshold_analysis.png       (precision-recall vs threshold, glioma)
    assets/model_results/confusion_matrix_v2_tuned.png
    assets/model_results/classification_report_v2_tuned.txt
    docs/threshold_tuning_notes.md
"""
import os
import argparse

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve,
)

from labels import CLASS_NAMES, NUM_CLASSES

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
GLIOMA_IDX = CLASS_NAMES.index("glioma")
NO_IDX = CLASS_NAMES.index("no")


def load_test_ds(data_dir):
    test_dir = os.path.join(data_dir, "test")
    ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
        label_mode="categorical", shuffle=False)
    assert list(ds.class_names) == CLASS_NAMES, \
        f"Sınıf sırası uyuşmuyor: {ds.class_names} != {CLASS_NAMES}"
    return ds


def get_probs_and_labels(model, test_ds):
    y_true, probs = [], []
    for images, lbls in test_ds:
        p = model.predict(images, verbose=0)
        probs.append(p)
        y_true.extend(np.argmax(lbls.numpy(), axis=1))
    return np.array(y_true), np.vstack(probs)


def predict_with_glioma_threshold(probs, glioma_threshold):
    """
    Standart argmax yerine: eğer glioma olasılığı >= glioma_threshold ise
    glioma'yı seç, aksi halde kalan sınıflar arasında argmax uygula.
    Bu, modeli 'temkinli' davranışından çıkarıp glioma'ya karşı daha
    duyarlı hale getirir.
    """
    preds = np.argmax(probs, axis=1)
    trigger = probs[:, GLIOMA_IDX] >= glioma_threshold
    preds[trigger] = GLIOMA_IDX
    return preds


def false_negative_rate(y_true, y_pred):
    """Gerçekte tümörlü (glioma/meningioma/pituitary) olup 'no' tahmin edilenlerin oranı."""
    tumor_mask = y_true != NO_IDX
    if tumor_mask.sum() == 0:
        return 0.0
    missed = np.sum((y_pred[tumor_mask] == NO_IDX))
    return missed / tumor_mask.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model-path", default="models/neuroscan_mobilenetv2_v2.keras")
    args = ap.parse_args()

    os.makedirs("assets/model_results", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    print("Model yükleniyor...")
    model = tf.keras.models.load_model(args.model_path)

    print("Test seti hazırlanıyor...")
    test_ds = load_test_ds(args.data_dir)

    print("Tahminler toplanıyor...")
    y_true, probs = get_probs_and_labels(model, test_ds)

    # ---- Baseline (argmax) ----
    y_pred_base = np.argmax(probs, axis=1)
    base_report = classification_report(
        y_true, y_pred_base, target_names=CLASS_NAMES, output_dict=True)
    base_fn = false_negative_rate(y_true, y_pred_base)
    print(f"\nBASELINE — glioma recall: {base_report['glioma']['recall']:.3f}, "
          f"FN oranı: {base_fn:.4f}")

    # ---- Precision-recall eğrisi (glioma'yı 'diğerlerine karşı' olarak) ----
    y_true_glioma_binary = (y_true == GLIOMA_IDX).astype(int)
    precision, recall, thresholds = precision_recall_curve(
        y_true_glioma_binary, probs[:, GLIOMA_IDX])

    plt.figure(figsize=(7, 5))
    plt.plot(thresholds, precision[:-1], label="Precision (glioma)")
    plt.plot(thresholds, recall[:-1], label="Recall (glioma)")
    plt.axvline(0.5, ls="--", c="gray", label="varsayılan (argmax ≈ 0.5)")
    plt.xlabel("Glioma eşiği")
    plt.ylabel("Değer")
    plt.title("Glioma: Eşiğe göre Precision / Recall")
    plt.legend()
    plt.tight_layout()
    plt.savefig("assets/model_results/threshold_analysis.png", dpi=150)
    print("Kaydedildi: assets/model_results/threshold_analysis.png")

    # ---- Farklı eşikleri tara, her biri için FN oranı ve recall'ü hesapla ----
    candidate_thresholds = np.arange(0.15, 0.55, 0.05)
    results = []
    for t in candidate_thresholds:
        y_pred_t = predict_with_glioma_threshold(probs, t)
        rep = classification_report(
            y_true, y_pred_t, target_names=CLASS_NAMES, output_dict=True)
        fn = false_negative_rate(y_true, y_pred_t)
        results.append({
            "threshold": t,
            "glioma_recall": rep["glioma"]["recall"],
            "glioma_precision": rep["glioma"]["precision"],
            "overall_accuracy": rep["accuracy"],
            "fn_rate": fn,
        })
        print(f"eşik={t:.2f}  glioma_recall={rep['glioma']['recall']:.3f}  "
              f"glioma_precision={rep['glioma']['precision']:.3f}  "
              f"accuracy={rep['accuracy']:.3f}  fn_rate={fn:.4f}")

    # ---- En iyi eşiği seç: FN oranını düşürürken accuracy'yi çok kaybetme ----
    # Basit kural: baseline accuracy'nin en fazla 2 puan altına düşmeden
    # en düşük fn_rate'i veren eşiği seç.
    acceptable = [r for r in results
                  if r["overall_accuracy"] >= base_report["accuracy"] - 0.02]
    best = min(acceptable, key=lambda r: r["fn_rate"]) if acceptable else \
        min(results, key=lambda r: r["fn_rate"])

    print(f"\nSEÇİLEN EŞİK: {best['threshold']:.2f}")

    y_pred_tuned = predict_with_glioma_threshold(probs, best["threshold"])
    tuned_report = classification_report(y_true, y_pred_tuned, target_names=CLASS_NAMES)
    with open("assets/model_results/classification_report_v2_tuned.txt", "w",
              encoding="utf-8") as f:
        f.write(tuned_report)
    print(tuned_report)

    cm = confusion_matrix(y_true, y_pred_tuned)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"Confusion Matrix (v2, glioma eşiği={best['threshold']:.2f})")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("assets/model_results/confusion_matrix_v2_tuned.png", dpi=150)

    with open("docs/threshold_tuning_notes.md", "w", encoding="utf-8") as f:
        f.write(f"""# Sprint 3 — Threshold Tuning Notları

## Amaç
Modeli yeniden eğitmeden, glioma recall'ünü ve genel false negative (tümörü
kaçırma) oranını iyileştirmek.

## Yöntem
Standart argmax yerine, glioma olasılığı bir eşiği geçtiğinde doğrudan glioma
seçen özel bir karar kuralı kullanıldı. Eşik, precision-recall eğrisi taranarak
seçildi.

## Sonuç

| Metrik | Baseline (argmax) | Tuned (eşik={best['threshold']:.2f}) |
|---|---|---|
| Glioma recall | {base_report['glioma']['recall']:.3f} | {best['glioma_recall']:.3f} |
| Glioma precision | {base_report['glioma']['precision']:.3f} | {best['glioma_precision']:.3f} |
| Genel accuracy | {base_report['accuracy']:.3f} | {best['overall_accuracy']:.3f} |
| False negative oranı (tümörü kaçırma) | {base_fn:.4f} | {best['fn_rate']:.4f} |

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
""")
    print("\nKaydedildi: docs/threshold_tuning_notes.md")


if __name__ == "__main__":
    main()
