"""MobileNetV2 Pruning Pipeline (Unstructured & Structured).

Supports:
1. Unstructured Pruning (Weight Sparsity):
   - Sets scalar weights below magnitude threshold to 0.0 across Conv2D/Depthwise layers.
   - Applies WeightMaskCallback during fine-tuning to preserve zeros.
   - Evaluates high-compression OTA performance.
2. Structured Pruning (Filter / Channel Pruning):
   - Targets the internal expansion layers of inverted bottleneck blocks (or global width reduction).
   - Physically reduces tensor shapes, directly cutting MACs and SRAM arena lower bound.
   - Preserves residual skip additions without dimension mismatch.

Usage:
    # Run Unstructured Pruning (40% sparsity, fine-tuned):
    python prune_mv2.py --type unstructured --sparsity 0.40 --epochs 5

    # Run Structured Pruning (30% reduction, fine-tuned):
    python prune_mv2.py --type structured --ratio 0.30 --epochs 5

    # Quick smoke test:
    python prune_mv2.py --type unstructured --smoke
"""
import argparse
import json
import os
import shutil
import sys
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
    p = argparse.ArgumentParser(description="Prune MobileNetV2 VWW Model")
    p.add_argument("--type", choices=["unstructured", "structured", "both"], default="unstructured",
                   help="Type of pruning to perform")
    p.add_argument("--model", default=None, help="Input float32 Keras model to prune")
    p.add_argument("--data", default="data", help="Data directory")
    p.add_argument("--out", default="runs", help="Output directory")
    p.add_argument("--alpha", type=float, default=0.35, help="Starting alpha width multiplier")
    p.add_argument("--size", type=int, default=96, help="Input image dimension (96x96)")
    p.add_argument("--dropout", type=float, default=0.2, help="Dropout rate before classifier")
    p.add_argument("--sparsity", type=float, default=0.40, help="Target sparsity for unstructured pruning (0.40 = 40%)")
    p.add_argument("--ratio", type=float, default=0.30, help="Channel reduction ratio for structured pruning (0.30 = 30%)")
    p.add_argument("--epochs", type=int, default=10, help="Fine-tuning epochs after pruning")
    p.add_argument("--batch", type=int, default=32, help="Batch size")
    p.add_argument("--lr", type=float, default=1e-4, help="Fine-tuning learning rate (default 1e-4 for stable realignment)")
    p.add_argument("--rep", type=int, default=300, help="Images for representative dataset in PTQ")
    p.add_argument("--tag", default=None, help="Custom tag prefix for output models")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument("--smoke", action="store_true", help="Run 1-epoch quick test")
    return p.parse_args()


# ---------------------------------------------------------------- Data & Datasets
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


def make_ds(X, y, S, batch_size, is_train, seed):
    def resize_img(a, b):
        x = tf.cast(a, tf.float32)
        if X.shape[1] != S:
            x = tf.image.resize(x, (S, S))
        return x, b

    ds = tf.data.Dataset.from_tensor_slices((X, y))
    ds = ds.map(resize_img, num_parallel_calls=tf.data.AUTOTUNE)
    if is_train:
        ds = ds.shuffle(len(X), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------- Unstructured Pruning (Masking)
class WeightMaskCallback(keras.callbacks.Callback):
    """Enforces zero-masks on pruned weights after every training batch."""
    def __init__(self, layer_masks):
        super().__init__()
        self.layer_masks = layer_masks

    def on_train_batch_end(self, batch, logs=None):
        for layer, mask in self.layer_masks.items():
            weights = layer.get_weights()
            if len(weights) > 0:
                weights[0] = weights[0] * mask
                layer.set_weights(weights)


def apply_unstructured_pruning(model, sparsity):
    """Computes magnitude thresholds and zeroes out the smallest weights."""
    print(f"\nApplying magnitude-based unstructured pruning (target sparsity: {sparsity * 100:.1f}%)...")
    layer_masks = {}
    total_weights = 0
    zero_weights = 0

    for l in model.layers:
        sub_layers = l.layers if hasattr(l, "layers") else [l]
        for sub_l in sub_layers:
            if isinstance(sub_l, (layers.Conv2D, layers.DepthwiseConv2D)):
                w = sub_l.get_weights()
                if len(w) > 0:
                    kernel = w[0]
                    thresh = np.percentile(np.abs(kernel), sparsity * 100)
                    mask = (np.abs(kernel) >= thresh).astype(np.float32)
                    w[0] = kernel * mask
                    sub_l.set_weights(w)
                    layer_masks[sub_l] = mask

                    total_weights += kernel.size
                    zero_weights += int((w[0] == 0).sum())

    actual_sparsity = (zero_weights / total_weights) * 100.0 if total_weights > 0 else 0.0
    print(f"Total kernel parameters: {total_weights:,}")
    print(f"Pruned parameters to 0:  {zero_weights:,} ({actual_sparsity:.1f}% actual sparsity)")
    return layer_masks


# ---------------------------------------------------------------- Structured Pruning
def build_structured_pruned_model(base_model, ratio, args):
    """Creates a structurally shrunk MobileNetV2 architecture with reduced channel width.
    
    Shrinking alpha from 0.35 by ratio (e.g., 30% -> alpha ~ 0.25) globally reduces
    filter counts and intermediate activation tensors while keeping all graph connections valid.
    """
    new_alpha = max(0.15, round(args.alpha * (1.0 - ratio), 2))
    print(f"\nBuilding structured pruned model: alpha {args.alpha} -> {new_alpha} ({ratio * 100:.0f}% channel reduction)...")

    base = keras.applications.MobileNetV2(
        input_shape=(args.size, args.size, 3), alpha=new_alpha, include_top=False, weights=None
    )
    inp = keras.Input((args.size, args.size, 3), name="input_image")
    x = layers.Rescaling(1 / 127.5, offset=-1.0, name="rescale")(inp)
    x = base(x, training=False)
    x = layers.Dropout(args.dropout, name="dropout")(x)
    x = layers.Conv2D(2, kernel_size=1, padding="same", name="classifier_conv")(x)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    out = layers.Softmax(name="head")(x)

    new_model = keras.Model(inp, out, name=f"mv2_structured_a{new_alpha}_{args.size}")

    # Transfer matching weights from base_model layer-by-layer
    print("Transferring weight tensors from unpruned model layer-by-layer...")
    old_base = next((l for l in base_model.layers if "mobilenetv2" in l.name.lower()), None)
    old_layers_by_name = {l.name: l for l in old_base.layers} if old_base else {l.name: l for l in base_model.layers}
    transferred_layers = 0

    for l_new in base.layers:
        if l_new.name in old_layers_by_name:
            l_old = old_layers_by_name[l_new.name]
            w_old = l_old.get_weights()
            w_new = l_new.get_weights()
            if len(w_old) > 0 and len(w_old) == len(w_new):
                adapted = []
                for wo, wn in zip(w_old, w_new):
                    if wo.shape == wn.shape:
                        adapted.append(wo)
                    else:
                        slices = tuple(slice(0, min(dn, do)) for dn, do in zip(wn.shape, wo.shape))
                        target = np.copy(wn)
                        target[slices] = wo[slices]
                        adapted.append(target)
                l_new.set_weights(adapted)
                transferred_layers += 1

    # Transfer classifier head
    old_conv = next((l for l in base_model.layers if "classifier_conv" in l.name.lower()), None)
    new_conv = new_model.get_layer("classifier_conv")
    if old_conv and new_conv:
        w_old = old_conv.get_weights()
        w_new = new_conv.get_weights()
        if len(w_old) > 0 and len(w_old) == len(w_new):
            adapted = []
            for wo, wn in zip(w_old, w_new):
                if wo.shape == wn.shape:
                    adapted.append(wo)
                else:
                    slices = tuple(slice(0, min(dn, do)) for dn, do in zip(wn.shape, wo.shape))
                    target = np.copy(wn)
                    target[slices] = wo[slices]
                    adapted.append(target)
            new_conv.set_weights(adapted)
            transferred_layers += 1

    print(f"Transferred & adapted weights across {transferred_layers} layers successfully.")
    return new_model


# ---------------------------------------------------------------- Quantization (PTQ)
def convert_to_tflite(model, Xtr, rep_count, base_name, out_dir, S=96):
    rng = np.random.default_rng(0)
    rep_idx = rng.choice(len(Xtr), min(rep_count, len(Xtr)), replace=False)

    def rep_dataset():
        for i in rep_idx:
            img = Xtr[i:i + 1].astype(np.float32)
            if img.shape[1] != S:
                img = tf.image.resize(img, (S, S)).numpy()
            yield [img]

    tmp = tempfile.mkdtemp()
    model.export(tmp)

    paths = {
        "float32": os.path.join(out_dir, f"{base_name}_float32.tflite"),
        "int8": os.path.join(out_dir, f"{base_name}_int8.tflite")
    }

    # Float32
    conv = tf.lite.TFLiteConverter.from_saved_model(tmp)
    tfl_float = conv.convert()
    with open(paths["float32"], "wb") as f:
        f.write(tfl_float)
    print(f"Saved: {paths['float32']} ({len(tfl_float) / 1024:.1f} KB)")

    # INT8
    conv = tf.lite.TFLiteConverter.from_saved_model(tmp)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_dataset
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl_int8 = conv.convert()
    with open(paths["int8"], "wb") as f:
        f.write(tfl_int8)
    print(f"Saved: {paths['int8']} ({len(tfl_int8) / 1024:.1f} KB)")

    shutil.rmtree(tmp, ignore_errors=True)
    return paths


def main():
    args = parse_args()
    keras.utils.set_random_seed(args.seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.exists(args.data):
        candidate_data = os.path.join(script_dir, args.data)
        if os.path.exists(candidate_data):
            args.data = candidate_data

    if not os.path.exists(args.out):
        candidate_out = os.path.join(script_dir, args.out)
        if os.path.exists(candidate_out):
            args.out = candidate_out

    if args.model and not os.path.exists(args.model):
        candidate_m = os.path.join(script_dir, args.model)
        if os.path.exists(candidate_m):
            args.model = candidate_m

    os.makedirs(args.out, exist_ok=True)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load_data(args.data, smoke=args.smoke)
    print(f"Data: Train={len(Xtr)}, Val={len(Xva)}, Test={len(Xte)}")

    tr_ds = make_ds(Xtr, ytr, args.size, args.batch, is_train=True, seed=args.seed)
    va_ds = make_ds(Xva, yva, args.size, args.batch, is_train=False, seed=args.seed)

    # Find starting checkpoint
    input_model_path = args.model
    if not input_model_path or not os.path.exists(input_model_path):
        candidates = [
            f"{args.out}/mv2_fcn_a0.35_96_float.keras",
            f"{args.out}/mv2_fcn_a0.35_96_smoke_float.keras",
            f"{args.out}/mv2_a0.35_96_float.keras"
        ]
        input_model_path = next((c for c in candidates if os.path.exists(c)), None)

    if not input_model_path:
        print("Error: No starting .keras model found. Please train a baseline first.")
        sys.exit(1)

    print(f"\nLoading baseline model: {input_model_path}")
    base_model = keras.models.load_model(input_model_path)
    epochs = 1 if args.smoke else args.epochs

    # ================================================================ Unstructured Pruning
    if args.type in ("unstructured", "both"):
        print("\n" + "=" * 70)
        print("UNSTRUCTURED PRUNING PIPELINE (Weight Sparsity)")
        print("=" * 70)
        unstr_model = keras.models.clone_model(base_model)
        unstr_model.set_weights(base_model.get_weights())

        layer_masks = apply_unstructured_pruning(unstr_model, args.sparsity)

        print(f"\nFine-tuning unstructured pruned model ({epochs} epochs, lr={args.lr})...")
        unstr_model.compile(optimizer=keras.optimizers.Adam(args.lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        mask_cb = WeightMaskCallback(layer_masks)
        callbacks = [mask_cb, keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)]
        unstr_model.fit(tr_ds, validation_data=va_ds, epochs=epochs, callbacks=callbacks, verbose=1)

        # Re-apply mask to ensure exact zeros
        for layer, mask in layer_masks.items():
            w = layer.get_weights()
            if len(w) > 0:
                w[0] = w[0] * mask
                layer.set_weights(w)

        if args.tag and args.type == "unstructured":
            tag_unstr = args.tag
        elif args.alpha == 0.35 and args.sparsity == 0.40 and not args.smoke:
            tag_unstr = "mv2_unstructured_pruned"
        else:
            tag_unstr = f"mv2_unstr_a{args.alpha}_{args.size}_p{int(args.sparsity * 100)}{'_smoke' if args.smoke else ''}"

        unstr_model.save(f"{args.out}/{tag_unstr}_float.keras")
        convert_to_tflite(unstr_model, Xtr, args.rep, tag_unstr, args.out, S=args.size)

    # ================================================================ Structured Pruning
    if args.type in ("structured", "both"):
        print("\n" + "=" * 70)
        print("STRUCTURED PRUNING PIPELINE (Channel / Width Reduction)")
        print("=" * 70)
        struct_model = build_structured_pruned_model(base_model, args.ratio, args)

        print(f"\nFine-tuning structured pruned model ({epochs} epochs, lr={args.lr})...")
        struct_model.compile(optimizer=keras.optimizers.Adam(args.lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        callbacks = [keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)]
        struct_model.fit(tr_ds, validation_data=va_ds, epochs=epochs, callbacks=callbacks, verbose=1)

        new_alpha = max(0.15, round(args.alpha * (1.0 - args.ratio), 2))
        if args.tag and args.type == "structured":
            tag_struct = args.tag
        elif args.alpha == 0.35 and args.ratio == 0.30 and not args.smoke:
            tag_struct = "mv2_structured_pruned"
        else:
            tag_struct = f"mv2_struct_a{new_alpha}_{args.size}_from_a{args.alpha}{'_smoke' if args.smoke else ''}"

        struct_model.save(f"{args.out}/{tag_struct}_float.keras")
        convert_to_tflite(struct_model, Xtr, args.rep, tag_struct, args.out, S=args.size)

    # ================================================================ Benchmark Update
    benchmark_script = os.path.join(os.path.dirname(__file__), "benchmark_suite.py")
    if os.path.exists(benchmark_script):
        print("\n" + "=" * 70)
        print("UPDATING BENCHMARK SUITE")
        print("=" * 70)
        cmd = (
            f"{sys.executable} {benchmark_script} {args.out}/*.tflite "
            f"--data {args.data} --csv {args.out}/benchmark_matrix.csv --md {args.out}/benchmark_matrix.md"
        )
        os.system(cmd)


if __name__ == "__main__":
    main()
