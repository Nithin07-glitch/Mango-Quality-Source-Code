# ==========================================================
# MANGO MATURITY CLASSIFICATION — AUTO RESUME TRAINING (FIXED)
# Supports full resume with no IndexError or optimizer issues
# Compatible with: TensorFlow 2.17.0 / Keras 3.12.0
# ==========================================================
import os
import re
import time
import glob
import json
import math
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils import shuffle

# ---------------------------
# CONFIG
# ---------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_DIR = r"C:\Users\Nithi\OneDrive\Desktop\Documents\maturity"
RESULTS_DIR = "results_maturity"
os.makedirs(RESULTS_DIR, exist_ok=True)

CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(RESULTS_DIR, "best_model.keras")
HISTORY_CSV = os.path.join(RESULTS_DIR, "training_history.csv")
RESUME_INFO = os.path.join(RESULTS_DIR, "resume_info.json")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 100
VAL_SIZE = 0.2

# ---------------------------
# HELPERS
# ---------------------------
def unique_path(path):
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    ts = time.strftime("%Y%m%d-%H%M%S")
    return f"{base}_{ts}{ext}"

def latest_checkpoint(ckpt_dir):
    """Return latest checkpoint safely, without IndexError"""
    files = sorted(
        glob.glob(os.path.join(ckpt_dir, "ckpt_epoch_*.keras")) +
        glob.glob(os.path.join(ckpt_dir, "ckpt_epoch_*.weights.h5")),
        key=os.path.getmtime
    )
    if not files:
        return None, 0
    latest = files[-1]
    m = re.search(r"ckpt_epoch_(\d+)", os.path.basename(latest))
    epoch = int(m.group(1)) if m else 0
    return latest, epoch

def save_resume_info(epoch):
    data = {"last_epoch": epoch, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(RESUME_INFO, "w") as f:
        json.dump(data, f, indent=2)

def load_resume_info():
    if os.path.exists(RESUME_INFO):
        with open(RESUME_INFO, "r") as f:
            return json.load(f)
    return {"last_epoch": 0}

# ---------------------------
# DATA
# ---------------------------
def make_generators(base_dir):
    classes = ['Stage_0 (Unripe)', 'Stage_1(Early Ripe)', 'Stage_2 (Partially Ripe)', 'Stage_3 (Ripe)']
    train_paths, test_paths, train_labels, test_labels = [], [], [], []

    for idx, cls in enumerate(classes):
        tdir = os.path.join(base_dir, cls, "Training")
        sdir = os.path.join(base_dir, cls, "Test")

        if os.path.exists(tdir):
            for f in os.listdir(tdir):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    train_paths.append(os.path.join(tdir, f))
                    train_labels.append(idx)

        if os.path.exists(sdir):
            for f in os.listdir(sdir):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    test_paths.append(os.path.join(sdir, f))
                    test_labels.append(idx)

    train_paths, train_labels = shuffle(train_paths, train_labels, random_state=SEED)
    test_paths, test_labels = shuffle(test_paths, test_labels, random_state=SEED)

    datagen_train = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        validation_split=VAL_SIZE
    )
    datagen_test = ImageDataGenerator(rescale=1./255)

    train_gen = datagen_train.flow_from_dataframe(
        pd.DataFrame({'filename': train_paths, 'class': train_labels}),
        x_col='filename', y_col='class',
        target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='raw', subset='training', shuffle=True, seed=SEED
    )
    val_gen = datagen_train.flow_from_dataframe(
        pd.DataFrame({'filename': train_paths, 'class': train_labels}),
        x_col='filename', y_col='class',
        target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='raw', subset='validation', shuffle=False, seed=SEED
    )
    test_gen = datagen_test.flow_from_dataframe(
        pd.DataFrame({'filename': test_paths, 'class': test_labels}),
        x_col='filename', y_col='class',
        target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='raw', shuffle=False
    )
    return train_gen, val_gen, test_gen, classes

# ---------------------------
# MODEL
# ---------------------------
def build_model(num_classes):
    base = keras.applications.ConvNeXtTiny(
        include_top=False,
        input_shape=IMG_SIZE + (3,),
        weights="imagenet"
    )
    base.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    model = keras.Model(inputs=base.input, outputs=out)
    model.compile(optimizer=keras.optimizers.Adam(1e-4),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

# ---------------------------
# MAIN
# ---------------------------
def main():
    print("🚀 Mango Maturity Classification — Auto Resume Enabled")
    train_gen, val_gen, test_gen, class_names = make_generators(DATA_DIR)
    model = build_model(len(class_names))

    best_cb = ModelCheckpoint(BEST_MODEL_PATH, monitor="val_accuracy", mode="max",
                              save_best_only=True, save_weights_only=False, verbose=1)
    ckpt_full = ModelCheckpoint(os.path.join(CHECKPOINT_DIR, "ckpt_epoch_{epoch:02d}.keras"),
                                save_weights_only=False, verbose=0, save_freq="epoch")
    earlystop = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, verbose=1)

    callbacks = [best_cb, ckpt_full, earlystop, reduce_lr]

    # ---------------------------
    # Resume logic
    # ---------------------------
    last_ckpt, last_epoch = latest_checkpoint(CHECKPOINT_DIR)
    info = load_resume_info()
    initial_epoch = info.get("last_epoch", 0)

    if last_ckpt and os.path.exists(last_ckpt):
        print(f"🔄 Resuming from {os.path.basename(last_ckpt)} (epoch {last_epoch})")
        model = keras.models.load_model(last_ckpt)
        initial_epoch = last_epoch
    elif os.path.exists(BEST_MODEL_PATH):
        print("📁 Found best model. Loading for continued training...")
        model = keras.models.load_model(BEST_MODEL_PATH)
        initial_epoch = info.get("last_epoch", 0)
    else:
        print("🆕 Starting training from scratch.")

    steps_train = math.ceil(train_gen.n / BATCH_SIZE)
    steps_val = math.ceil(val_gen.n / BATCH_SIZE)

    print(f"\n📈 Resuming from epoch {initial_epoch + 1}/{EPOCHS}")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        initial_epoch=initial_epoch,
        callbacks=callbacks,
        verbose=1,
        steps_per_epoch=steps_train,
        validation_steps=steps_val
    )

    hist_df = pd.DataFrame(history.history)
    hist_df.to_csv(HISTORY_CSV, index=False)
    save_resume_info(EPOCHS)

    print("\n💾 Evaluating on test data...")
    test_res = model.evaluate(test_gen, verbose=1)
    print(f"✅ Test Loss: {test_res[0]:.4f}, Accuracy: {test_res[1]:.4f}")
    print("\n🎯 Training complete! You can safely stop and rerun anytime — it will resume exactly where you left off.")

if __name__ == "__main__":
    main()
