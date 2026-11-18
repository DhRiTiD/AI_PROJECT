"""MobileNetV2 transfer learning on the VWW-style subset (float baseline).

Run from the folder that contains ./data (the output of build_vww.py):
    python train_mv2.py --summary    # print data stats + model structure + biggest tensors, then stop
    python train_mv2.py --smoke      # tiny 2-epoch run to test the whole pipeline in ~1 minute
    python train_mv2.py              # full run (paper schedule: 80 epochs head, 15 epochs fine-tune)

From the paper: ImageNet MobileNetV2, frozen base -> 80 epochs on the new head, then fine-tune
selected layers at a lower LR for 15 epochs, batch size 32, 96x96 input.
OUR choices (the paper does not specify them): alpha, Adam + learning rates, dropout,
augmentation, how many layers to unfreeze, early stopping. Report these as ours.
"""
import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
p.add_argument("--out", default="runs")
p.add_argument("--alpha", type=float, default=0.35)
p.add_argument("--size", type=int, default=96)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr1", type=float, default=1e-3)
p.add_argument("--lr2", type=float, default=1e-5)
p.add_argument("--epochs1", type=int, default=80)
p.add_argument("--epochs2", type=int, default=15)
p.add_argument("--unfreeze", type=int, default=30, help="top N layers of the base to fine-tune")
p.add_argument("--patience", type=int, default=12, help="early stopping on val accuracy")
p.add_argument("--dropout", type=float, default=0.2)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--summary", action="store_true")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()

keras.utils.set_random_seed(args.seed)
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)
print("TF", tf.__version__, "| Keras", keras.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))

S = args.size
os.makedirs(args.out, exist_ok=True)


# ---------------------------------------------------------------- data
def load(split):
    X = np.load(f"{args.data}/X_{split}.npy")                       # uint8 (N, 96, 96, 3), RGB
    y = np.load(f"{args.data}/y_{split}.npy").astype("int32")       # 0 = not-person, 1 = person
    return X, y


Xtr, ytr = load("train")
Xva, yva = load("val")
Xte, yte = load("test")
if args.smoke:
    Xtr, ytr, Xva, yva, Xte, yte = Xtr[:640], ytr[:640], Xva[:200], yva[:200], Xte[:200], yte[:200]
    args.epochs1, args.epochs2 = 2, 1
for n, X, y in (("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte)):
    print(f"{n}: X{X.shape} {X.dtype} | not-person={int((y == 0).sum())} person={int((y == 1).sum())}"
          f" | pixel range {X.min()}..{X.max()}")


def augment(x, y):
    """Per-image augmentation on raw 0..255 float pixels (train only)."""
    x = tf.image.random_flip_left_right(x)
    x = tf.image.resize_with_crop_or_pad(x, S + 8, S + 8)           # small random shift
    x = tf.image.random_crop(x, (S, S, 3))
    x = tf.image.random_brightness(x, 25.0)
    return tf.clip_by_value(x, 0.0, 255.0), y


def make_ds(X, y, train):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    ds = ds.map(lambda a, b: (tf.cast(a, tf.float32), b), num_parallel_calls=tf.data.AUTOTUNE)
    if train:
        ds = ds.shuffle(len(X), seed=args.seed, reshuffle_each_iteration=True)
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(args.batch).prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------- model
def build():
    try:
        base = keras.applications.MobileNetV2(input_shape=(S, S, 3), alpha=args.alpha,
                                              include_top=False, weights="imagenet")
    except Exception as e:
        ckpt = f"{args.out}/mv2_a{args.alpha}_{S}_float.keras"
        if os.path.exists(ckpt):
            print(f"[build] Network unavailable, loading base weights from {ckpt}...")
            prev = keras.models.load_model(ckpt)
            base = keras.applications.MobileNetV2(input_shape=(S, S, 3), alpha=args.alpha,
                                                  include_top=False, weights=None)
            base.set_weights(prev.get_layer("mobilenetv2_0.35_96").get_weights())
        else:
            raise e
    inp = keras.Input((S, S, 3))
    # Preprocessing lives INSIDE the model: raw 0..255 pixels in, [-1, 1] inside (what MobileNetV2 expects).
    # One source of truth for PC and board.
    x = layers.Rescaling(1 / 127.5, offset=-1.0, name="rescale")(inp)
    x = base(x, training=False)                                     # keeps BatchNorm in inference mode
    # Option B: Fully Convolutional Network (FCN) Head
    # Eliminates FULLY_CONNECTED op in TFLite Micro, saving ~15-25 KB Flash code size
    x = layers.Dropout(args.dropout, name="dropout")(x)
    x = layers.Conv2D(2, kernel_size=1, padding="same", name="classifier_conv")(x)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    out = layers.Softmax(name="head")(x)
    return keras.Model(inp, out), base


def biggest_tensors(base, k=8):
    """Largest single layer outputs, in KB if stored as int8. NOT the arena: peak = input + output (+ skip) at a layer."""
    rows = []
    for l in base.layers:
        try:
            shp = l.output.shape
        except Exception:
            continue
        n = int(np.prod([d for d in shp if d is not None]))
        rows.append((n, l.name, tuple(shp[1:])))
    rows.sort(reverse=True)
    print(f"\nLargest layer outputs (KB as int8):")
    for n, name, shp in rows[:k]:
        print(f"  {n / 1024:8.1f}  {name:32s} {shp}")


model, base = build()
if args.summary:
    base.summary(line_length=110)
    model.summary()
    print("\nbase layers:", len(base.layers), "| base params:", base.count_params(),
          "| total params:", model.count_params())
    biggest_tensors(base)
    raise SystemExit(0)


# ---------------------------------------------------------------- training
def compile_(lr):
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])


def fit(epochs, tag):
    cb = [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=args.patience,
                                        restore_best_weights=True)]
    t0 = time.time()
    h = model.fit(make_ds(Xtr, ytr, True), validation_data=make_ds(Xva, yva, False),
                  epochs=epochs, callbacks=cb, verbose=2)
    print(f"[{tag}] {len(h.history['loss'])} epochs, {time.time() - t0:.0f}s, "
          f"best val_acc={max(h.history['val_accuracy']):.4f}")
    return h


# Stage 1: frozen base, train only the new head
base.trainable = False
compile_(args.lr1)
h1 = fit(args.epochs1, "stage1 head")

# Stage 2: unfreeze the top N layers (BatchNorm stays frozen), recompile at a low LR
base.trainable = True
for l in base.layers[:-args.unfreeze]:
    l.trainable = False
for l in base.layers:
    if isinstance(l, layers.BatchNormalization):
        l.trainable = False
compile_(args.lr2)
h2 = fit(args.epochs2, "stage2 fine-tune")


# ---------------------------------------------------------------- evaluation (test set used ONCE, here)
def wilson(k, n, z=1.96):
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def evaluate(X, y):
    pred = model.predict(X.astype("float32"), batch_size=256, verbose=0).argmax(1)
    cm = np.zeros((2, 2), int)
    for t, q in zip(y, pred):
        cm[t, q] += 1                                               # rows = true, cols = predicted
    k = int((pred == y).sum())
    lo, hi = wilson(k, len(y))
    return dict(acc=k / len(y), ci95=[lo, hi], confusion=cm.tolist(),
                person_recall=float(cm[1, 1] / cm[1].sum()), notperson_recall=float(cm[0, 0] / cm[0].sum()))


res = dict(args=vars(args), tf=tf.__version__, keras=keras.__version__,
           base_layers=len(base.layers), params=int(model.count_params()),
           val=evaluate(Xva, yva), test=evaluate(Xte, yte))
tag = f"mv2_a{args.alpha}_{S}{'_smoke' if args.smoke else ''}"
model.save(f"{args.out}/{tag}_float.keras")
with open(f"{args.out}/{tag}_results.json", "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps({k: res[k] for k in ("params", "val", "test")}, indent=2))
print(f"saved: {args.out}/{tag}_float.keras and {tag}_results.json")