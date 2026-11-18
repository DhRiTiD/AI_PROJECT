"""End-to-End Training, Quantization, and Benchmarking Pipeline for MobileNetV2 with FCN Head.

Usage:
    # Quick 1-minute test:
    python train_and_quantize.py --smoke

    # Full training schedule (Stage 1: 80 epochs head, Stage 2: 15 epochs fine-tuning):
    python train_and_quantize.py

Features:
    1. Implements Option B: Fully Convolutional Network (FCN) Head.
       (Eliminates FULLY_CONNECTED operator from TFLite Micro binary, saving ~15-25 KB Flash).
    2. Robust offline/online weight initialization (falls back to existing checkpoint if offline).
    3. Stage 1 (Frozen base) + Stage 2 (Fine-tuning top 30 layers with frozen BatchNorm).
    4. Automatic PTQ (Post-Training Quantization) to full INT8 using representative dataset.
    5. Automatic benchmark evaluation: accuracy, size, MACs, arena lower bound, and Cortex-M4 / ESP32 checks.
"""
import argparse
import csv
import gzip
import json
import os
import shutil
import tempfile
import time
import warnings

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

warnings.filterwarnings("ignore")
OPR = tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES


def parse_args():
    p = argparse.ArgumentParser(description="Train, Quantize, and Benchmark MobileNetV2 FCN")
    p.add_argument("--data", default="data", help="Directory containing X_train.npy, etc.")
    p.add_argument("--out", default="runs", help="Output directory for checkpoints and .tflite files")
    p.add_argument("--alpha", type=float, default=0.35, help="MobileNetV2 width multiplier")
    p.add_argument("--size", type=int, default=96, help="Input image dimension (96x96)")
    p.add_argument("--batch", type=int, default=32, help="Batch size")
    p.add_argument("--lr1", type=float, default=1e-3, help="Stage 1 learning rate (head only)")
    p.add_argument("--lr2", type=float, default=1e-5, help="Stage 2 learning rate (fine-tune)")
    p.add_argument("--epochs1", type=int, default=80, help="Stage 1 epochs")
    p.add_argument("--epochs2", type=int, default=15, help="Stage 2 epochs")
    p.add_argument("--unfreeze", type=int, default=30, help="Top N layers to fine-tune in Stage 2")
    p.add_argument("--patience", type=int, default=12, help="Early stopping patience")
    p.add_argument("--dropout", type=float, default=0.2, help="Dropout rate before FCN classifier")
    p.add_argument("--rep", type=int, default=300, help="Images for representative dataset in PTQ")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument("--smoke", action="store_true", help="Run tiny 2-epoch smoke test")
    return p.parse_args()


# ---------------------------------------------------------------- Data Loading & Augmentation
def load_data(data_dir, smoke=False):
    Xtr = np.load(f"{data_dir}/X_train.npy")
    ytr = np.load(f"{data_dir}/y_train.npy").astype("int32")
    Xva = np.load(f"{data_dir}/X_val.npy")
    yva = np.load(f"{data_dir}/y_val.npy").astype("int32")
    Xte = np.load(f"{data_dir}/X_test.npy")
    yte = np.load(f"{data_dir}/y_test.npy").astype("int32")

    if smoke:
        Xtr, ytr = Xtr[:640], ytr[:640]
        Xva, yva = Xva[:200], yva[:200]
        Xte, yte = Xte[:200], yte[:200]

    return (Xtr, ytr), (Xva, yva), (Xte, yte)


def make_dataset(X, y, S, batch_size, is_train, seed):
    def resize_img(a, b):
        x = tf.cast(a, tf.float32)
        if X.shape[1] != S:
            x = tf.image.resize(x, (S, S))
        return x, b

    def augment(x, y_label):
        x = tf.image.random_flip_left_right(x)
        x = tf.image.resize_with_crop_or_pad(x, S + 8, S + 8)
        x = tf.image.random_crop(x, (S, S, 3))
        x = tf.image.random_brightness(x, 25.0)
        return tf.clip_by_value(x, 0.0, 255.0), y_label

    ds = tf.data.Dataset.from_tensor_slices((X, y))
    ds = ds.map(resize_img, num_parallel_calls=tf.data.AUTOTUNE)
    if is_train:
        ds = ds.shuffle(len(X), seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------- Model Architecture (Option B: FCN)
def build_fcn_model(args, out_dir):
    S = args.size
    try:
        base = keras.applications.MobileNetV2(
            input_shape=(S, S, 3), alpha=args.alpha, include_top=False, weights="imagenet"
        )
    except Exception as e:
        # Fallback to local checkpoint if offline / sandbox network blocked
        existing_checkpoints = [
            f"{out_dir}/mv2_a{args.alpha}_{S}_float.keras",
            f"{out_dir}/mv2_fcn_a{args.alpha}_{S}_float.keras"
        ]
        ckpt = next((c for c in existing_checkpoints if os.path.exists(c)), None)
        if ckpt:
            print(f"[build] Network unavailable. Initializing base weights from: {ckpt}")
            prev = keras.models.load_model(ckpt)
            base = keras.applications.MobileNetV2(
                input_shape=(S, S, 3), alpha=args.alpha, include_top=False, weights=None
            )
            # Find matching MobileNetV2 layer
            base_layer = next((l for l in prev.layers if "mobilenetv2" in l.name.lower()), None)
            if base_layer:
                base.set_weights(base_layer.get_weights())
            else:
                print("[build] Warning: Could not find base layer in checkpoint; starting from random.")
        else:
            raise e

    inp = keras.Input((S, S, 3), name="input_image")
    # Preprocessing inside the model: 0..255 float in -> [-1, 1] normalized
    x = layers.Rescaling(1 / 127.5, offset=-1.0, name="rescale")(inp)
    x = base(x, training=False)

    # Option B: Fully Convolutional Network Head
    x = layers.Dropout(args.dropout, name="dropout")(x)
    x = layers.Conv2D(2, kernel_size=1, padding="same", name="classifier_conv")(x)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    out = layers.Softmax(name="head")(x)

    model = keras.Model(inp, out, name=f"mv2_fcn_a{args.alpha}_{S}")
    return model, base


# ---------------------------------------------------------------- Training Loop
def train_model(model, base, tr_ds, va_ds, args):
    epochs1 = 2 if args.smoke else args.epochs1
    epochs2 = 1 if args.smoke else args.epochs2

    cb = [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=args.patience, restore_best_weights=True)]

    # Stage 1: Frozen base (Head only)
    print("\n" + "=" * 70)
    print(f"STAGE 1: Training Head Only ({epochs1} max epochs, lr={args.lr1})")
    print("=" * 70)
    base.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(args.lr1), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h1 = model.fit(tr_ds, validation_data=va_ds, epochs=epochs1, callbacks=cb, verbose=1)
    print(f"Stage 1 complete in {time.time() - t0:.1f}s. Best val_acc: {max(h1.history['val_accuracy']):.4f}")

    # Stage 2: Fine-tune top layers with frozen BatchNorm
    print("\n" + "=" * 70)
    print(f"STAGE 2: Fine-Tuning Top {args.unfreeze} Layers ({epochs2} max epochs, lr={args.lr2})")
    print("=" * 70)
    base.trainable = True
    for l in base.layers[:-args.unfreeze]:
        l.trainable = False
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False

    model.compile(optimizer=keras.optimizers.Adam(args.lr2), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h2 = model.fit(tr_ds, validation_data=va_ds, epochs=epochs2, callbacks=cb, verbose=1)
    print(f"Stage 2 complete in {time.time() - t0:.1f}s. Best val_acc: {max(h2.history['val_accuracy']):.4f}")


# ---------------------------------------------------------------- Quantization (PTQ)
def quantize_model(model, Xtr, rep_count, out_paths, S=96):
    rng = np.random.default_rng(0)
    rep_idx = rng.choice(len(Xtr), min(rep_count, len(Xtr)), replace=False)

    def representative_dataset():
        for idx in rep_idx:
            img = Xtr[idx:idx + 1].astype(np.float32)
            if img.shape[1] != S:
                img = tf.image.resize(img, (S, S)).numpy()
            yield [img]

    tmp = tempfile.mkdtemp()
    model.export(tmp)

    # 1. Float32 TFLite
    print("\nConverting to Float32 TFLite...")
    conv_float = tf.lite.TFLiteConverter.from_saved_model(tmp)
    tfl_float = conv_float.convert()
    with open(out_paths["float32"], "wb") as f:
        f.write(tfl_float)
    print(f"Saved: {out_paths['float32']} ({len(tfl_float) / 1024:.1f} KB)")

    # 2. Full INT8 TFLite
    print("Converting to Full INT8 TFLite...")
    conv_int8 = tf.lite.TFLiteConverter.from_saved_model(tmp)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = representative_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.int8
    conv_int8.inference_output_type = tf.int8
    tfl_int8 = conv_int8.convert()
    with open(out_paths["int8"], "wb") as f:
        f.write(tfl_int8)
    print(f"Saved: {out_paths['int8']} ({len(tfl_int8) / 1024:.1f} KB)")

    shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- Evaluation & Verification
def run_evaluation(path, X, y, S=96):
    it = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=OPR)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    is_quant = (inp["dtype"] == np.int8)
    if is_quant:
        scale, zero_point = inp["quantization"]

    preds = np.empty(len(X), dtype=np.int32)
    for i in range(len(X)):
        img = X[i:i + 1].astype(np.float32)
        if img.shape[1] != S:
            img = tf.image.resize(img, (S, S)).numpy()
        if is_quant:
            img = np.clip(np.round(img / scale + zero_point), -128, 127).astype(np.int8)
        it.set_tensor(inp["index"], img)
        it.invoke()
        preds[i] = it.get_tensor(out["index"]).argmax()

    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y, preds):
        cm[t, p] += 1
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    acc = (tp + tn) / len(y)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return acc * 100.0, recall * 100.0, sorted({o["op_name"] for o in it._get_ops_details()})


def main():
    args = parse_args()
    keras.utils.set_random_seed(args.seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    os.makedirs(args.out, exist_ok=True)
    tag = f"mv2_fcn_a{args.alpha}_{args.size}{'_smoke' if args.smoke else ''}"

    print(f"=== Starting Pipeline: {tag} ===")
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load_data(args.data, smoke=args.smoke)
    print(f"Data splits: Train={len(Xtr)}, Val={len(Xva)}, Test={len(Xte)}")

    tr_ds = make_dataset(Xtr, ytr, args.size, args.batch, is_train=True, seed=args.seed)
    va_ds = make_dataset(Xva, yva, args.size, args.batch, is_train=False, seed=args.seed)

    model, base = build_fcn_model(args, args.out)
    model.summary()

    # Train
    train_model(model, base, tr_ds, va_ds, args)

    # Save Keras Model
    keras_path = f"{args.out}/{tag}_float.keras"
    model.save(keras_path)
    print(f"\nSaved Keras Model: {keras_path}")

    # Quantize
    out_paths = {
        "float32": f"{args.out}/{tag}_float32.tflite",
        "int8": f"{args.out}/{tag}_int8.tflite"
    }
    quantize_model(model, Xtr, args.rep, out_paths, S=args.size)

    # Quick Verification of Operators & Accuracy
    print("\n" + "=" * 70)
    print("VERIFICATION & ACCURACY CHECK")
    print("=" * 70)
    for k in ("float32", "int8"):
        p = out_paths[k]
        acc, rec, ops = run_evaluation(p, Xte, yte, S=args.size)
        size_kb = os.path.getsize(p) / 1024.0
        print(f"Model: {k.upper():<7} | Size: {size_kb:6.1f} KB | Test Acc: {acc:5.2f}% | Recall: {rec:5.2f}%")
        print(f"  Operators in TFLite: {ops}")
        has_fc = "FULLY_CONNECTED" in ops
        print(f"  -> FULLY_CONNECTED eliminated? {'YES (Pass)' if not has_fc else 'NO (Still present)'}")

    # Trigger Benchmark Suite
    benchmark_script = os.path.join(os.path.dirname(__file__), "benchmark_suite.py")
    if os.path.exists(benchmark_script):
        print("\n" + "=" * 70)
        print("RUNNING BENCHMARK SUITE")
        print("=" * 70)
        cmd = (
            f"{sys.executable} {benchmark_script} {args.out}/*.tflite "
            f"--data {args.data} --csv {args.out}/benchmark_matrix.csv --md {args.out}/benchmark_matrix.md"
        )
        os.system(cmd)


if __name__ == "__main__":
    main()
