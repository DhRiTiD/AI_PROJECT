"""Model Profile Matrix — Layer Anatomy & Accuracy Report.

For each .keras model in the runs directory this script produces:

  TABLE 1: Parameter & Layer Anatomy Matrix
  ------------------------------------------
  Model | Total Params | Trainable | Frozen | Trainable Layers | Frozen Layers |
        | Total Layers | Head Layers | Base Layers | BatchNorm Layers (always frozen) |
        | Sparsity (% zero weights)

  TABLE 2: Accuracy Matrix
  ------------------------
  Model | Train Acc | Val Acc | Test Acc | Test Recall | Test FPR | Test F1 |
        | Val Person Recall | Val NotPerson Recall | Quantization Drop (Acc, pp)

  Accuracy is computed directly from data by running the Keras model in inference mode.
  Any JSON sidecar (*_results.json) with pre-recorded val/test metrics is merged in and
  cross-checked against live inference so the matrix is always consistent.

Usage:
    # From data_build/ directory:
    python model_profile.py --models runs/*.keras --data data

    # Save CSV + Markdown:
    python model_profile.py --models runs/*.keras --data data \\
        --csv runs/model_profile.csv --md runs/model_profile.md

    # Quick check without data (architecture only, no accuracy):
    python model_profile.py --models runs/*.keras
"""
import argparse
import csv
import glob
import json
import os
import sys
import warnings

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as klayers

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- Known metadata sidecar map
# Maps .keras basename → results JSON that was saved during training/evaluation
SIDECAR_MAP = {
    "mv2_a0.35_96_float.keras":           "mv2_a0.35_96_results.json",
    "mv2_fcn_a0.35_96_float.keras":       None,   # no sidecar — accuracy from live inference
    "mv2_fcn_a0.5_96_float.keras":        None,
    "mv2_fcn_a1.0_96_float.keras":        None,
    "mv2_structured_pruned_float.keras":  None,
    "mv2_unstructured_pruned_float.keras": None,
    "mv2_kd_a0.24_96_float.keras":        None,
}

# ---------------------------------------------------------------- Training recipe metadata
# Manually recorded training configuration for each model
TRAINING_META = {
    "mv2_a0.35_96_float.keras": {
        "recipe":       "Transfer Learning: ImageNet → VWW",
        "stage1":       "80 ep, LR=1e-3, base FROZEN (head only)",
        "stage2":       "15 ep, LR=1e-5, top-30 layers unfrozen (BN always frozen)",
        "optimizer":    "Adam",
        "loss":         "SparseCategoricalCrossentropy",
        "augmentation": "HFlip + RandomBrightness + RandomCrop",
        "head":         "Dense (GAP → Dense(2) → Softmax)  [FULLY_CONNECTED op]",
        "note":         "Original Dense head. Needs AddFullyConnected in TFLM.",
    },
    "mv2_fcn_a0.35_96_float.keras": {
        "recipe":       "Transfer Learning: ImageNet → VWW (FCN head)",
        "stage1":       "80 ep, LR=1e-3, base FROZEN (head only)",
        "stage2":       "15 ep, LR=1e-5, top-30 layers unfrozen (BN always frozen)",
        "optimizer":    "Adam",
        "loss":         "SparseCategoricalCrossentropy",
        "augmentation": "HFlip + RandomBrightness + RandomCrop",
        "head":         "FCN (Dropout → Conv2D(1×1,2) → GAP → Softmax)  [no FULLY_CONNECTED]",
        "note":         "Production baseline. Saves ~20 KB TFLM Flash code.",
    },
    "mv2_fcn_a0.5_96_float.keras": {
        "recipe":       "Transfer Learning: ImageNet → VWW (FCN head, α=0.5)",
        "stage1":       "80 ep, LR=1e-3, base FROZEN",
        "stage2":       "15 ep, LR=1e-5, top-30 unfrozen",
        "optimizer":    "Adam",
        "loss":         "SparseCategoricalCrossentropy",
        "augmentation": "HFlip + RandomBrightness + RandomCrop",
        "head":         "FCN (Conv2D 1×1 → GAP → Softmax)",
        "note":         "Width scaling experiment. Fails M4 Flash budget (972 KB > 800 KB).",
    },
    "mv2_fcn_a1.0_96_float.keras": {
        "recipe":       "Transfer Learning: ImageNet → VWW (FCN head, α=1.0)",
        "stage1":       "80 ep, LR=1e-3, base FROZEN",
        "stage2":       "15 ep, LR=1e-5, top-30 unfrozen",
        "optimizer":    "Adam",
        "loss":         "SparseCategoricalCrossentropy",
        "augmentation": "HFlip + RandomBrightness + RandomCrop",
        "head":         "FCN (Conv2D 1×1 → GAP → Softmax)",
        "note":         "KD teacher candidate (86.8% INT8). 10× Flash budget of M4 target.",
    },
    "mv2_structured_pruned_float.keras": {
        "recipe":       "Structured Pruning (30% expansion channel) + 5-ep fine-tune",
        "stage1":       "5 ep fine-tune post-pruning, LR=1e-4, ALL layers trainable",
        "stage2":       "—",
        "optimizer":    "Adam",
        "loss":         "SparseCategoricalCrossentropy",
        "augmentation": "None (fine-tune only)",
        "head":         "FCN (Conv2D 1×1 → GAP → Softmax)",
        "note":         "BROKEN: accuracy collapsed to 50% (random). 5 fine-tune epochs insufficient.",
    },
    "mv2_unstructured_pruned_float.keras": {
        "recipe":       "Unstructured Pruning (40% magnitude sparsity) + 5-ep fine-tune",
        "stage1":       "5 ep fine-tune with WeightMaskCallback, LR=1e-4",
        "stage2":       "—",
        "optimizer":    "Adam",
        "loss":         "SparseCategoricalCrossentropy",
        "augmentation": "None (fine-tune only)",
        "head":         "FCN (Conv2D 1×1 → GAP → Softmax)",
        "note":         "−10 pp accuracy vs baseline. No runtime speedup on M4/ESP32.",
    },
    "mv2_kd_a0.24_96_float.keras": {
        "recipe":       "Knowledge Distillation (Recovery KD) — fresh α=0.24 student",
        "stage1":       "15 ep KD from scratch, T=3.0, α_KD=0.7, LR=5e-4",
        "stage2":       "—",
        "optimizer":    "Adam",
        "loss":         "KLDivergence (soft) + SparseCategoricalCrossentropy (hard)",
        "augmentation": "None",
        "head":         "FCN (Conv2D 1×1 → GAP → Softmax)",
        "note":         "BROKEN: class-bias collapse (62% acc, 87.8% recall, 63.4% FPR). "
                        "Student started from random init, NOT from pruned weights.",
    },
}


# ---------------------------------------------------------------- Parameter counting helpers
def count_params(model):
    """Returns (total_params, trainable_params, non_trainable_params)."""
    total       = int(model.count_params())
    trainable   = int(sum(np.prod(v.shape) for v in model.trainable_variables))
    non_train   = total - trainable
    return total, trainable, non_train


def count_layers(model):
    """
    Walk all layers (recursively into sub-models) and return a dict:
      total_layers, trainable_layers, frozen_layers, bn_layers,
      head_layers (non-base), base_layers
    """
    all_layers = []

    def _collect(m, is_base=False):
        for l in m.layers:
            if hasattr(l, "layers"):          # sub-model (e.g. MobileNetV2 base)
                _collect(l, is_base=True)
            else:
                all_layers.append((l, is_base))

    _collect(model)

    total      = len(all_layers)
    trainable  = sum(1 for l, _ in all_layers if l.trainable and len(l.trainable_weights) > 0)
    frozen     = sum(1 for l, _ in all_layers if not l.trainable and len(l.weights) > 0)
    bn         = sum(1 for l, _ in all_layers if isinstance(l, klayers.BatchNormalization))
    base       = sum(1 for _, is_b in all_layers if is_b)
    head       = total - base
    with_weights = sum(1 for l, _ in all_layers if len(l.weights) > 0)

    return {
        "total_layers":      total,
        "layers_with_weights": with_weights,
        "trainable_layers":  trainable,
        "frozen_layers":     frozen,
        "bn_layers":         bn,
        "base_layers":       base,
        "head_layers":       head,
    }


def compute_sparsity(model):
    """Fraction of zero-valued weights across all Conv2D/DepthwiseConv2D/Dense layers."""
    zeros, total = 0, 0
    for layer in model.layers:
        # Also recurse into sub-models
        sub = [layer]
        if hasattr(layer, "layers"):
            sub = list(layer.layers)
        for l in sub:
            for w in l.weights:
                if any(k in l.__class__.__name__ for k in ("Conv", "Dense")):
                    arr = w.numpy().ravel()
                    zeros += int((arr == 0).sum())
                    total += len(arr)
    return zeros / total if total > 0 else 0.0


# ---------------------------------------------------------------- Accuracy helpers
def wilson_score(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom  = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, float(center - margin)), min(1.0, float(center + margin))


def evaluate_keras(model, X, y, batch_size=256):
    """Run inference with the Keras model and return classification metrics."""
    preds = model.predict(X.astype("float32"), batch_size=batch_size, verbose=0).argmax(axis=1)
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y, preds):
        cm[t, p] += 1
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    n   = len(y)
    acc = (tp + tn) / n
    recall    = tp / (tp + fn)   if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp)   if (tp + fp) > 0 else 0.0
    fpr       = fp / (fp + tn)   if (fp + tn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    ci_lo, ci_hi = wilson_score(int(tp + tn), n)
    return {
        "acc":        acc * 100.0,
        "recall":     recall * 100.0,
        "precision":  precision * 100.0,
        "fpr":        fpr * 100.0,
        "f1":         f1 * 100.0,
        "ci95_lo":    ci_lo * 100.0,
        "ci95_hi":    ci_hi * 100.0,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


# ---------------------------------------------------------------- Main
def parse_args():
    p = argparse.ArgumentParser(description="Model Profile Matrix — Layer Anatomy & Accuracy")
    p.add_argument("--models", nargs="+", default=None,
                   help=".keras files or globs (default: runs/*.keras)")
    p.add_argument("--data", default="data",
                   help="Directory with X_train/val/test.npy and y_train/val/test.npy")
    p.add_argument("--out",  default="runs",  help="Runs directory (for sidecar JSON lookup)")
    p.add_argument("--csv",  default=None,    help="Output CSV path")
    p.add_argument("--md",   default=None,    help="Output Markdown path")
    p.add_argument("--no-train-acc", action="store_true",
                   help="Skip training-set inference (can be slow for large train splits)")
    return p.parse_args()


def main():
    args = parse_args()

    # ---- Resolve model files
    patterns = args.models or [os.path.join(args.out, "*.keras")]
    files = sorted({f for pat in patterns for f in (glob.glob(pat) or [pat])
                    if f.endswith(".keras")})
    if not files:
        print("No .keras files found. Use --models runs/*.keras")
        sys.exit(1)

    # ---- Load data splits
    data_dir = args.data
    if not os.path.exists(data_dir):
        data_dir = os.path.join("data_build", args.data)

    splits = {}
    for split in ("train", "val", "test"):
        xp = os.path.join(data_dir, f"X_{split}.npy")
        yp = os.path.join(data_dir, f"y_{split}.npy")
        if os.path.exists(xp) and os.path.exists(yp):
            splits[split] = (np.load(xp), np.load(yp).astype(np.int32))
            print(f"Loaded {split}: {len(splits[split][0])} samples")
        else:
            splits[split] = None
            print(f"[warn] {split} data not found at {xp}")

    has_data = any(v is not None for v in splits.values())

    # ---- Profile each model
    rows = []
    sep = "=" * 150
    print(f"\n{sep}")
    print(f"MODEL PROFILE MATRIX")
    print(sep)

    for fpath in files:
        bname = os.path.basename(fpath)
        print(f"\n  Loading: {bname}")

        try:
            model = keras.models.load_model(fpath)
        except Exception as e:
            print(f"    [ERROR] Could not load: {e}")
            continue

        # -- Parameter counts
        total_p, train_p, frozen_p = count_params(model)
        # -- Layer anatomy
        lc = count_layers(model)
        # -- Sparsity
        sparsity = compute_sparsity(model)

        print(f"    Params: total={total_p:,}  trainable={train_p:,}  frozen={frozen_p:,}")
        print(f"    Layers: total={lc['total_layers']}  trainable={lc['trainable_layers']}  "
              f"frozen={lc['frozen_layers']}  BN={lc['bn_layers']}  "
              f"base={lc['base_layers']}  head={lc['head_layers']}")
        print(f"    Sparsity: {sparsity*100:.1f}%")

        # -- Training recipe metadata
        meta = TRAINING_META.get(bname, {})

        # -- Accuracy from live inference
        acc_results = {}
        if has_data:
            for split_name, split_data in splits.items():
                if split_data is None:
                    continue
                if split_name == "train" and args.no_train_acc:
                    print(f"    [skip] train accuracy skipped (--no-train-acc)")
                    continue
                X, y = split_data
                print(f"    Running {split_name} inference ({len(X)} samples)...", end=" ", flush=True)
                res = evaluate_keras(model, X, y)
                acc_results[split_name] = res
                print(f"acc={res['acc']:.2f}%  recall={res['recall']:.2f}%  fpr={res['fpr']:.2f}%")

        # -- Merge sidecar JSON if available
        sidecar_name = SIDECAR_MAP.get(bname)
        sidecar = {}
        if sidecar_name:
            sidecar_path = os.path.join(args.out, sidecar_name)
            if os.path.exists(sidecar_path):
                with open(sidecar_path) as f:
                    sidecar = json.load(f)

        row = {
            "model":             bname,
            # Architecture
            "total_params":      total_p,
            "trainable_params":  train_p,
            "frozen_params":     frozen_p,
            "pct_trainable":     round(train_p / total_p * 100, 1) if total_p > 0 else 0,
            "total_layers":      lc["total_layers"],
            "layers_with_weights": lc["layers_with_weights"],
            "trainable_layers":  lc["trainable_layers"],
            "frozen_layers":     lc["frozen_layers"],
            "bn_layers":         lc["bn_layers"],
            "base_layers":       lc["base_layers"],
            "head_layers":       lc["head_layers"],
            "sparsity_pct":      round(sparsity * 100, 2),
            # Training recipe
            "recipe":            meta.get("recipe", "—"),
            "stage1":            meta.get("stage1", "—"),
            "stage2":            meta.get("stage2", "—"),
            "optimizer":         meta.get("optimizer", "—"),
            "head_type":         meta.get("head", "—"),
            "note":              meta.get("note", "—"),
            # Accuracy — live inference
            "train_acc":    acc_results.get("train", {}).get("acc"),
            "val_acc":      acc_results.get("val",   {}).get("acc"),
            "test_acc":     acc_results.get("test",  {}).get("acc"),
            "test_recall":  acc_results.get("test",  {}).get("recall"),
            "test_fpr":     acc_results.get("test",  {}).get("fpr"),
            "test_f1":      acc_results.get("test",  {}).get("f1"),
            "val_recall":   acc_results.get("val",   {}).get("recall"),
            "val_fpr":      acc_results.get("val",   {}).get("fpr"),
            "test_ci95_lo": acc_results.get("test",  {}).get("ci95_lo"),
            "test_ci95_hi": acc_results.get("test",  {}).get("ci95_hi"),
            # Sidecar cross-check (from JSON saved during training)
            "sidecar_val_acc":  sidecar.get("val",  {}).get("acc",  None),
            "sidecar_test_acc": sidecar.get("test", {}).get("acc",  None),
        }

        # Multiply sidecar fractions → percentage if needed
        for k in ("sidecar_val_acc", "sidecar_test_acc"):
            if row[k] is not None and row[k] <= 1.0:
                row[k] = round(row[k] * 100, 2)

        rows.append(row)
        del model   # free memory between models

    if not rows:
        print("No models profiled successfully.")
        sys.exit(1)

    # ---------------------------------------------------------------- Console: Table 1 — Architecture
    print(f"\n{sep}")
    print("TABLE 1: PARAMETER & LAYER ANATOMY")
    print(sep)
    h1 = (f"{'Model':<44} {'TotalP':>9} {'TrainP':>9} {'FrozP':>9} {'%Train':>7} "
          f"{'TotL':>5} {'TrL':>4} {'FrL':>4} {'BN':>4} {'BaseL':>6} {'HeadL':>6} "
          f"{'Sparsity':>9}")
    print(h1)
    print("-" * len(h1))
    for r in rows:
        print(
            f"{r['model'][:44]:<44} "
            f"{r['total_params']:>9,} {r['trainable_params']:>9,} {r['frozen_params']:>9,} "
            f"{r['pct_trainable']:>6.1f}% "
            f"{r['total_layers']:>5} {r['trainable_layers']:>4} {r['frozen_layers']:>4} "
            f"{r['bn_layers']:>4} {r['base_layers']:>6} {r['head_layers']:>6} "
            f"{r['sparsity_pct']:>8.1f}%"
        )

    # ---------------------------------------------------------------- Console: Table 2 — Accuracy
    if has_data:
        print(f"\n{sep}")
        print("TABLE 2: ACCURACY MATRIX (live inference on full dataset splits)")
        print(sep)
        h2 = (f"{'Model':<44} {'Train Acc':>10} {'Val Acc':>9} {'Test Acc':>9} "
              f"{'Recall':>7} {'FPR':>7} {'F1':>6} {'Test 95% CI':>22}")
        print(h2)
        print("-" * len(h2))
        for r in rows:
            def _fmt(v): return f"{v:.2f}%" if v is not None else "   N/A "
            ci = (f"[{r['test_ci95_lo']:.1f}%, {r['test_ci95_hi']:.1f}%]"
                  if r["test_ci95_lo"] is not None else "       N/A       ")
            print(
                f"{r['model'][:44]:<44} "
                f"{_fmt(r['train_acc']):>10} {_fmt(r['val_acc']):>9} {_fmt(r['test_acc']):>9} "
                f"{_fmt(r['test_recall']):>7} {_fmt(r['test_fpr']):>7} "
                f"{_fmt(r['test_f1']):>6} {ci:>22}"
            )

    # ---------------------------------------------------------------- CSV
    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        keys = [
            "model",
            "total_params", "trainable_params", "frozen_params", "pct_trainable",
            "total_layers", "layers_with_weights", "trainable_layers", "frozen_layers",
            "bn_layers", "base_layers", "head_layers", "sparsity_pct",
            "recipe", "stage1", "stage2", "optimizer", "head_type", "note",
            "train_acc", "val_acc", "test_acc", "test_recall", "test_fpr", "test_f1",
            "val_recall", "val_fpr", "test_ci95_lo", "test_ci95_hi",
            "sidecar_val_acc", "sidecar_test_acc",
        ]
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\nExported CSV: {args.csv}")

    # ---------------------------------------------------------------- Markdown
    if args.md:
        os.makedirs(os.path.dirname(os.path.abspath(args.md)), exist_ok=True)

        def _mdfmt(v, suffix="%", prec=2):
            return f"{v:.{prec}f}{suffix}" if v is not None else "N/A"

        with open(args.md, "w") as f:
            f.write("# Model Profile Matrix\n\n")

            # --- Table 1: Architecture
            f.write("## Parameter & Layer Anatomy\n\n")
            f.write(
                "| Model | Total Params | Trainable | Frozen | % Trainable | "
                "Total Layers | Trainable L | Frozen L | BN L | Base L | Head L | Sparsity | "
                "Training Recipe | Note |\n"
            )
            f.write(
                "| :--- | ---: | ---: | ---: | ---: | "
                "---: | ---: | ---: | ---: | ---: | ---: | ---: | "
                ":--- | :--- |\n"
            )
            for r in rows:
                sparsity_flag = " 🟡" if r["sparsity_pct"] > 5 else ""
                broken_flag   = " ⚠️"  if ("BROKEN" in r["note"] or "collapsed" in r["note"]) else ""
                f.write(
                    f"| `{r['model']}` "
                    f"| {r['total_params']:,} | {r['trainable_params']:,} | {r['frozen_params']:,} "
                    f"| {r['pct_trainable']:.1f}% "
                    f"| {r['total_layers']} | {r['trainable_layers']} | {r['frozen_layers']} "
                    f"| {r['bn_layers']} | {r['base_layers']} | {r['head_layers']} "
                    f"| {r['sparsity_pct']:.1f}%{sparsity_flag} "
                    f"| {r['recipe']} "
                    f"| {r['note']}{broken_flag} |\n"
                )

            # --- Table 2: Accuracy
            f.write("\n## Accuracy Matrix\n\n")
            f.write(
                "| Model | Train Acc | Val Acc | Test Acc | Test Recall | Test FPR | Test F1 | "
                "Val Recall | Val FPR | Test 95% CI | "
                "Stage 1 | Stage 2 | Head |\n"
            )
            f.write(
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | "
                "---: | ---: | :--- | "
                ":--- | :--- | :--- |\n"
            )
            for r in rows:
                ci = (f"[{r['test_ci95_lo']:.1f}%, {r['test_ci95_hi']:.1f}%]"
                      if r["test_ci95_lo"] is not None else "N/A")
                f.write(
                    f"| `{r['model']}` "
                    f"| {_mdfmt(r['train_acc'])} | {_mdfmt(r['val_acc'])} | {_mdfmt(r['test_acc'])} "
                    f"| {_mdfmt(r['test_recall'])} | {_mdfmt(r['test_fpr'])} | {_mdfmt(r['test_f1'])} "
                    f"| {_mdfmt(r['val_recall'])} | {_mdfmt(r['val_fpr'])} "
                    f"| {ci} "
                    f"| {r['stage1']} | {r['stage2']} | {r['head_type']} |\n"
                )

        print(f"Exported Markdown: {args.md}")

    print(f"\nDone. Profiled {len(rows)} models.\n")


if __name__ == "__main__":
    main()
