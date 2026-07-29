"""
train_finetune_focal.py — Sprint 3: focal loss ile yeniden eğitim.

train_finetune.py'nin neredeyse birebir aynısı; tek fark kayıp fonksiyonu.
Amaç: glioma ve meningioma birbirine karıştığı için (bkz. threshold_tuning
sonuçları, docs/threshold_tuning_notes.md), modelin "zor" örneklere daha
fazla ağırlık vermesini sağlamak.

class_weight YERİNE focal loss'un kendi alpha ağırlıklandırması kullanılıyor
— ikisini aynı anda kullanmak dengesizliği fazla abartabilir.

Kullanım:
    python src/train_finetune_focal.py --data-dir /path/to/Brain-Tumour-1

Çıktılar (v2'den ayırt etmek için _v3_focal soneki ile):
    models/neuroscan_mobilenetv2_v3_focal.keras
    assets/model_results/confusion_matrix_v3_focal.png
    assets/model_results/classification_report_v3_focal.txt
    docs/model_report_v3_focal.md
"""
import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from labels import CLASS_NAMES, DISPLAY_NAMES, NUM_CLASSES, save_labels

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

tf.random.set_seed(SEED)
np.random.seed(SEED)

MODEL_OUT = "models/neuroscan_mobilenetv2_v3_focal.keras"


def get_data_dir(args):
    if args.data_dir:
        return args.data_dir
    from roboflow import Roboflow
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("ROBOFLOW_API_KEY yok. --data-dir ver veya .env'e ekle.")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("saumya-roboflow").project("brain-tumour-u5c2b")
    dataset = project.version(1).download("folder")
    return dataset.location


def build_datasets(data_dir):
    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, validation_split=0.2, subset="training", seed=SEED,
        image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="categorical")
    valid_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, validation_split=0.2, subset="validation", seed=SEED,
        image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="categorical")
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
        label_mode="categorical", shuffle=False)

    found = train_ds.class_names
    print("Bulunan sınıf sırası:", found)
    print("Beklenen (labels.py) :", CLASS_NAMES)
    assert list(found) == CLASS_NAMES, (
        f"SINIF SIRASI UYUŞMUYOR! {found} != {CLASS_NAMES}. "
        "labels.py'yi klasör sırasına göre güncelle.")

    AUTOTUNE = tf.data.AUTOTUNE
    return (train_ds.prefetch(AUTOTUNE),
            valid_ds.prefetch(AUTOTUNE),
            test_ds.prefetch(AUTOTUNE), train_dir)


def build_model():
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.12),
        tf.keras.layers.RandomContrast(0.10),
    ], name="data_augmentation")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base_model


def alpha_from_counts(train_dir):
    """Sınıf sayılarının tersiyle orantılı alpha ağırlığı (focal loss için)."""
    counts = []
    for c in CLASS_NAMES:
        p = Path(train_dir) / c
        counts.append(sum(1 for _ in p.glob("*") if _.suffix.lower()
                          in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}))
    counts = np.array(counts, dtype=np.float32)
    alpha = (1.0 / counts)
    alpha = alpha / alpha.sum() * NUM_CLASSES  # ortalaması 1 olacak şekilde normalize
    print("Sınıf sayıları:", dict(zip(CLASS_NAMES, counts.astype(int))))
    print("Focal loss alpha:", dict(zip(CLASS_NAMES, np.round(alpha, 3))))
    return alpha.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--phase1-epochs", type=int, default=8)
    ap.add_argument("--phase2-epochs", type=int, default=12)
    ap.add_argument("--unfreeze", type=int, default=40)
    ap.add_argument("--gamma", type=float, default=2.0,
                    help="Focal loss odaklanma parametresi. Yüksek gamma = zor "
                         "örneklere daha fazla ağırlık.")
    args = ap.parse_args()

    for d in ["models", "assets/model_results", "docs"]:
        os.makedirs(d, exist_ok=True)

    data_dir = get_data_dir(args)
    train_ds, valid_ds, test_ds, train_dir = build_datasets(data_dir)
    model, base_model = build_model()
    alpha = alpha_from_counts(train_dir)

    # Keras 3 built-in focal loss (TF 2.16+ / keras>=3.0 gerektirir)
    focal_loss = tf.keras.losses.CategoricalFocalCrossentropy(
        alpha=alpha, gamma=args.gamma)

    ckpt = tf.keras.callbacks.ModelCheckpoint(
        MODEL_OUT, monitor="val_accuracy",
        save_best_only=True, mode="max", verbose=1)
    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=5, restore_best_weights=True)

    # ---- FAZ 1 ----
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=focal_loss, metrics=["accuracy"])
    h1 = model.fit(train_ds, validation_data=valid_ds,
                   epochs=args.phase1_epochs, callbacks=[ckpt, early])

    # ---- FAZ 2 ----
    base_model.trainable = True
    for layer in base_model.layers[:-args.unfreeze]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss=focal_loss, metrics=["accuracy"])
    h2 = model.fit(train_ds, validation_data=valid_ds,
                   epochs=args.phase2_epochs, callbacks=[ckpt, early])

    save_labels("models/labels.json")

    hist = pd.concat([pd.DataFrame(h1.history), pd.DataFrame(h2.history)],
                     ignore_index=True)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(hist["accuracy"], label="train"); plt.plot(hist["val_accuracy"], label="val")
    plt.axvline(args.phase1_epochs - 1, ls="--", c="gray", label="fine-tune başlangıç")
    plt.title("Accuracy"); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(hist["loss"], label="train"); plt.plot(hist["val_loss"], label="val")
    plt.title("Focal Loss"); plt.legend()
    plt.tight_layout()
    plt.savefig("assets/model_results/training_curves_v3_focal.png", dpi=150)

    best = tf.keras.models.load_model(MODEL_OUT)
    test_loss, test_acc = best.evaluate(test_ds)

    y_true, y_pred = [], []
    for images, lbls in test_ds:
        p = best.predict(images, verbose=0)
        y_true.extend(np.argmax(lbls.numpy(), axis=1))
        y_pred.extend(np.argmax(p, axis=1))
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    with open("assets/model_results/classification_report_v3_focal.txt", "w",
              encoding="utf-8") as f:
        f.write(report)
    print(report)

    # FN oranı (v2 raporuyla karşılaştırılabilir olsun diye aynı tanım)
    no_idx = CLASS_NAMES.index("no")
    tumor_mask = y_true != no_idx
    fn_rate = np.sum(y_pred[tumor_mask] == no_idx) / tumor_mask.sum()
    print(f"False negative oranı (tümörü kaçırma): {fn_rate:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title("Confusion Matrix (v3, focal loss)")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("assets/model_results/confusion_matrix_v3_focal.png", dpi=150)

    with open("docs/model_report_v3_focal.md", "w", encoding="utf-8") as f:
        f.write(f"""# Sprint 3 Model Raporu (v3 — Focal Loss)

## Motivasyon
v2 modelinde glioma recall düşüktü (0.73) ve threshold tuning denemesi
(bkz. docs/threshold_tuning_notes.md) bunun asıl sebebinin glioma↔meningioma
karışıklığı olduğunu gösterdi — eşik ayarı meningioma recall'ünü feda ederek
glioma'yı düzeltti, gerçek false negative oranını (%7.47) neredeyse hiç
değiştirmedi (%6.98'e indi).

## Değişiklik
`class_weight` yerine `CategoricalFocalCrossentropy` (gamma={args.gamma}) kullanıldı.
Focal loss, modelin kolay örneklerden (yüksek confidence'lı doğrular) ders
almayı bırakıp zor/karışık örneklere (glioma/meningioma sınırı) odaklanmasını
sağlar.

## Test Sonucu
- Test Accuracy: {test_acc:.4f} (v2: 0.8469)
- Test Loss (focal): {test_loss:.4f}
- False negative oranı: {fn_rate:.4f} (v2: 0.0747)

## Sınıf bazlı karşılaştırma
v2 ile bu raporu (classification_report_v3_focal.txt) yan yana koyup
özellikle glioma VE meningioma recall'lerinin birlikte iyileşip
iyileşmediğine bak — asıl hedef bu.

## Medikal Uyarı
Bu proje klinik tanı koymaz; eğitim ve karar destek prototipidir.
""")
    print("Bitti. v3 (focal loss) çıktıları üretildi.")


if __name__ == "__main__":
    main()
