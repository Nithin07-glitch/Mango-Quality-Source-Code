"""
DenseNet classifier for 5-level Health Assessment images with:
- Auto-resume training after shutdown/crash (BackupAndRestore)
- EarlyStopping and ModelCheckpoint (best .keras and weights .weights.h5)
- Final exports: .keras and .h5 for easy deployment
- CSV training log
- Accuracy/Loss plots
- ROC-AUC curves (per-class + micro/macro)

Tested targets:
- tensorflow==2.17.0
- keras==3.12.0
- numpy==1.26.4
- matplotlib==3.10.7
- scikit-learn==1.7.2
- pandas==2.3.3 (for CSV reading if needed)

Before running:
1) Set DATA_DIR to your folder that contains 5 subfolders:
   "1 - Very Healthy", "2 - Healthy", "3 - Moderately Healthy",
   "4 - Slightly Unhealthy", "5 - Very Unhealthy".
2) Run this script once. If you stop the PC at, say, epoch 3, rerun the script; it will
   continue automatically from the last saved training state.
"""

import os
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import (
    BackupAndRestore, EarlyStopping, ModelCheckpoint, CSVLogger, TensorBoard
)
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

# -----------------------
# User configuration
# -----------------------
DATA_DIR = r"C:\Users\Nithi\Downloads\Health Assessment"  # root folder containing 5 class subfolders
ARTIFACTS_DIR = Path("artifacts")   # where to save models, logs, plots
CHECKPOINT_DIR = Path("checkpoints") # for auto-resume (training state)
SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 100
VAL_SPLIT = 0.2
LEARNING_RATE = 1e-4
DROPOUT = 0.3

# Ensure artifact directories exist
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------
# Data pipeline + Show sample images
# -----------------------
import itertools

print("\n[INFO] Building datasets from:", DATA_DIR)
train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=VAL_SPLIT,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)
val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=VAL_SPLIT,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("[INFO] Classes:", class_names)

# Save class index mapping for deployment
with open(ARTIFACTS_DIR / "labels_index.json", "w", encoding="utf-8") as f:
    json.dump({i: name for i, name in enumerate(class_names)}, f, indent=2)

# Performance tweaks
AUTOTUNE = tf.data.AUTOTUNE

# Preprocessing
preproc = keras.Sequential([
    layers.Lambda(preprocess_input, name="densenet_preprocess")
], name="preprocessing")

# Optional data augmentation (comment out if not needed)
augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
], name="augmentation")

# Display 5 images per class BEFORE preprocessing
print("\n[INFO] Showing 5 sample images per class BEFORE preprocessing...")
for class_name in class_names:
    class_path = os.path.join(DATA_DIR, class_name)
    images = list(Path(class_path).glob("*.jpg"))[:5] or list(Path(class_path).glob("*.png"))[:5]
    if not images:
        continue
    fig, axes = plt.subplots(1, len(images), figsize=(15, 3))
    fig.suptitle(f"Class: {class_name}")
    if len(images) == 1:
        axes = [axes]
    for ax, img_path in itertools.zip_longest(axes, images):
        if img_path is None:
            ax.axis('off')
            continue
        img = plt.imread(str(img_path))
        ax.imshow(img)
        ax.axis('off')
    plt.show()

# Apply augmentation + preprocessing
train_ds = train_ds.shuffle(512, seed=SEED).map(
    lambda x, y: (augment(x, training=True), y), num_parallel_calls=AUTOTUNE
)
train_ds = train_ds.map(
    lambda x, y: (preproc(x, training=False), y), num_parallel_calls=AUTOTUNE
)
train_ds = train_ds.cache().prefetch(AUTOTUNE)

val_ds_for_fit = val_ds.map(
    lambda x, y: (preproc(x, training=False), y), num_parallel_calls=AUTOTUNE
)
val_ds_for_fit = val_ds_for_fit.cache().prefetch(AUTOTUNE)

# We'll also keep an un-augmented, preprocessed val_ds for evaluation/ROC computation
val_ds_clean = val_ds.map(
    lambda x, y: (preproc(x, training=False), y), num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

# -----------------------
# Model
# -----------------------
print("[INFO] Building DenseNet121 model…")
base = DenseNet121(include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,), pooling="avg")
base.trainable = True  # fine-tune whole network; set to False for feature extraction

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = base(inputs, training=True)
x = layers.Dropout(DROPOUT)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)
model = keras.Model(inputs, outputs, name="densenet121_health")

opt = keras.optimizers.Adam(learning_rate=LEARNING_RATE)
model.compile(
    optimizer=opt,
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"],
)

model.summary()

# -----------------------
# Callbacks (auto-resume, early stop, checkpoints, logs)
# -----------------------
callbacks = [
    BackupAndRestore(backup_dir=str(CHECKPOINT_DIR)),  # enables automatic resume
    EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True, mode="max"),
    ModelCheckpoint(
        filepath=str(ARTIFACTS_DIR / "best_model.keras"),
        monitor="val_accuracy", mode="max", save_best_only=True
    ),
    # Weights-only H5 for broad framework compatibility (Keras v3 requires ".weights.h5" suffix)
    ModelCheckpoint(
        filepath=str(ARTIFACTS_DIR / "best_weights.weights.h5"),
        monitor="val_accuracy", mode="max", save_best_only=True, save_weights_only=True
    ),
    CSVLogger(str(ARTIFACTS_DIR / "training_log.csv"), append=True),
    TensorBoard(log_dir=str(ARTIFACTS_DIR / "tb_logs"), update_freq="epoch"),
]

# -----------------------
# Train (will resume automatically if CHECKPOINT_DIR contains a valid training state)
# -----------------------
print("[INFO] Starting training (will auto-resume if previous state exists)…")
history = model.fit(
    train_ds,
    validation_data=val_ds_for_fit,
    epochs=EPOCHS,
    callbacks=callbacks,
)

# -----------------------
# Save final models for deployment
# -----------------------
print("[INFO] Saving final models…")
model.save(ARTIFACTS_DIR / "final_model.keras")  # full model + optimizer state
# H5 format (widely compatible). Note: does not include optimizer state.
model.save(ARTIFACTS_DIR / "final_model.h5")

# Also export SavedModel for TF Serving/TF Lite conversion ease
model.export(str(ARTIFACTS_DIR / "savedmodel_export"))

# -----------------------
# Plot training curves: Accuracy & Loss
# -----------------------
print("[INFO] Creating accuracy/loss plots…")
h = history.history
plt.figure(figsize=(7, 5))
plt.plot(h.get("accuracy", []), label="train_acc")
plt.plot(h.get("val_accuracy", []), label="val_acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy over epochs")
plt.legend()
plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "accuracy.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 5))
plt.plot(h.get("loss", []), label="train_loss")
plt.plot(h.get("val_loss", []), label="val_loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss over epochs")
plt.legend()
plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "loss.png", dpi=150)
plt.close()

# -----------------------
# ROC-AUC curves (one-vs-rest) on validation set
# -----------------------
print("[INFO] Computing ROC-AUC curves on validation set…")
# Collect true labels
y_true = []
for _, labels in val_ds:
    y_true.append(labels.numpy())
y_true = np.concatenate(y_true, axis=0)

# Predicted probabilities (aligned order with val_ds)
y_score = model.predict(val_ds_clean, verbose=0)

# Binarize labels for one-vs-rest ROC
Y = label_binarize(y_true, classes=list(range(num_classes)))  # shape [n_samples, num_classes]

# Compute per-class ROC
fpr, tpr, roc_auc = {}, {}, {}
for i in range(num_classes):
    fpr[i], tpr[i], _ = roc_curve(Y[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Micro-average
fpr["micro"], tpr["micro"], _ = roc_curve(Y.ravel(), y_score.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

# Macro-average
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(num_classes)]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(num_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
mean_tpr /= num_classes
fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

# Plot ROC curves
plt.figure(figsize=(8, 6))
plt.plot(fpr["micro"], tpr["micro"], linestyle='--', label=f"micro-average ROC (AUC = {roc_auc['micro']:.3f})")
plt.plot(fpr["macro"], tpr["macro"], linestyle='--', label=f"macro-average ROC (AUC = {roc_auc['macro']:.3f})")
for i, cname in enumerate(class_names):
    plt.plot(fpr[i], tpr[i], label=f"{cname} (AUC = {roc_auc[i]:.3f})")
plt.plot([0, 1], [0, 1], linestyle=':')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves (One-vs-Rest)")
plt.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "roc_auc.png", dpi=150)
plt.close()

print("\n[INFO] Done! Artifacts saved in:", ARTIFACTS_DIR.resolve())
print("- best_model.keras (best val_accuracy)")
print("- best_weights.weights.h5 (weights only)")
print("- final_model.keras / final_model.h5 / savedmodel_export/")
print("- training_log.csv, accuracy.png, loss.png, roc_auc.png")
print("- labels_index.json (class index mapping)")
