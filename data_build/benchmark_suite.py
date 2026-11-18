"""Unified Benchmark Suite for TinyML Model Evaluation.

Evaluates .tflite models across two hardware targets:

TARGET 1 — Paper Virtual Benchmark: ARM Cortex-M4 @ 64 MHz, 32-bit (from VWW paper)
  Flash : 1 MB total; model byte-array threshold = 800 KB (larger → linker/Flash overflow)
  SRAM  : 256 KB total chip SRAM (~250 KB needed by VWW activation buffers per paper)
  Clock : 64 MHz
  SW    : TensorFlow Lite Micro + CMSIS-NN kernels
  Camera: High-resolution module wired to MCU
  WiFi  : Separate 2.4 GHz 802.11n module, LoS up to 150 m
  Supply: 3.3 V, low power

TARGET 2 — Physical Hardware: AI-Thinker ESP32-CAM Module
  SoC   : ESP32-D0WDQ6 Dual-core Xtensa LX6 @ 240 MHz, 32-bit
  Flash : 4 MB SPI Flash (model byte-array fits easily; not the bottleneck)
  SRAM  : 520 KB internal SRAM; ~150–200 KB usable for tensor_arena without PSRAM
          (512 KB PSRAM also available but internal-only constraint is the safe budget)
  Camera: OV3660 3 MP (detected via PID=0x3660; brightness +1, saturation −2 applied at init)
  WiFi  : 802.11 b/g/n 2.4 GHz built-in
  BT    : Bluetooth 4.2 + BLE
  Supply: 5 V via USB or 3.3 V regulated

Metrics computed per model:
  1. Accuracy & Reliability  : Top-1 Accuracy, Wilson 95% CI, Person Recall, FPR, F1
  2. Storage                 : Uncompressed size (Flash), Gzip size (OTA), Compression ratio
  3. RAM & Compute           : Params, MACs, Peak Activation Arena Lower Bound
  4. M4 Budget Checks        : Flash ≤ 800 KB, SRAM ≤ 256 KB, estimated latency @ 64 MHz
  5. ESP32 Budget Checks     : Flash ≤ 4096 KB (never fails), SRAM ≤ 200 KB, estimated latency @ 240 MHz
  6. Model Pedigree          : Epochs, architecture type, key lessons learned

Usage:
    python benchmark_suite.py runs/*.tflite --data data --csv runs/benchmark_matrix.csv --md runs/benchmark_matrix.md
"""
import argparse
import csv
import gzip
import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import tensorflow as tf

warnings.filterwarnings("ignore")
OPR = tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES

# Model pedigree metadata lookup for structured learning reports
MODEL_METADATA = {
    "mv2_a0.35_96_float32.tflite": {
        "epochs": "95 (80+15)",
        "remarks": "Original Dense Head float32 baseline. Accuracy reference.",
        "lesson": "OOM on Cortex-M4 (Flash: 1.58MB > 800KB, SRAM: 540KB > 256KB)."
    },
    "mv2_a0.35_96_int8.tflite": {
        "epochs": "95 (80+15)",
        "remarks": "PTQ INT8 with Dense Head. Integer quantization.",
        "lesson": "Passes Cortex-M4 (628KB Flash, 135KB SRAM). Requires AddFullyConnected."
    },
    "mv2_fcn_a0.35_96_smoke_float32.tflite": {
        "epochs": "3 (2+1)",
        "remarks": "FCN Head (Option B) quick smoke test (float32).",
        "lesson": "Successfully eliminated FULLY_CONNECTED op. High float memory."
    },
    "mv2_fcn_a0.35_96_smoke_int8.tflite": {
        "epochs": "3 (2+1)",
        "remarks": "FCN Head (Option B) quick smoke test (INT8).",
        "lesson": "Passes M4 Flash/SRAM with zero FULLY_CONNECTED op overhead (~20KB Flash saved)."
    },
    "mv2_fcn_a0.35_96_float32.tflite": {
        "epochs": "95 (80+15)",
        "remarks": "Full FCN Head baseline (Option B, float32).",
        "lesson": "Full training baseline without FullyConnected op."
    },
    "mv2_fcn_a0.35_96_int8.tflite": {
        "epochs": "95 (80+15)",
        "remarks": "Full FCN Head baseline (Option B, INT8).",
        "lesson": "Primary production baseline for ESP32 and Cortex-M4."
    },
    "mv2_unstructured_pruned_float32.tflite": {
        "epochs": "100 (95+5)",
        "remarks": "40% Unstructured Weight Pruning (float32).",
        "lesson": "High weight sparsity, but dense MACs unchanged."
    },
    "mv2_unstructured_pruned_int8.tflite": {
        "epochs": "100 (95+5)",
        "remarks": "40% Unstructured Weight Pruning + PTQ INT8.",
        "lesson": "Compresses heavily with gzip for OTA. Execution latency identical to unpruned."
    },
    "mv2_structured_pruned_float32.tflite": {
        "epochs": "100 (95+5)",
        "remarks": "30% Expansion Layer Channel Pruning (float32).",
        "lesson": "Tensor shapes physically shrink; reduces theoretical MACs."
    },
    "mv2_structured_pruned_int8.tflite": {
        "epochs": "100 (95+5)",
        "remarks": "30% Expansion Layer Channel Pruning + PTQ INT8.",
        "lesson": "Direct hardware speedup on ESP32 & Cortex-M4; smaller SRAM arena lower bound."
    },
    "mv2_fcn_a0.5_96_float32.tflite": {
        "epochs": "95 (80+15)",
        "remarks": "FCN Head alpha=0.5 baseline (float32).",
        "lesson": "High capacity baseline for ESP32; exceeds M4 Flash ceiling (972.8 KB > 800 KB)."
    },
    "mv2_fcn_a0.5_96_int8.tflite": {
        "epochs": "95 (80+15)",
        "remarks": "FCN Head alpha=0.5 baseline (INT8).",
        "lesson": "83.9% Acc on ESP32-CAM (73 ms, 135 KB arena). Fails M4 Flash threshold (972.8 KB > 800 KB)."
    },
    "mv2_fcn_a1.0_96_float32.tflite": {
        "epochs": "95 (80+15)",
        "remarks": "Full capacity Teacher baseline (float32, alpha=1.0).",
        "lesson": "High accuracy ceiling (87.5% Acc) serving as KD Teacher."
    },
    "mv2_fcn_a1.0_96_int8.tflite": {
        "epochs": "95 (80+15)",
        "remarks": "Full capacity Teacher baseline (INT8, alpha=1.0).",
        "lesson": "86.8% Acc, 55M MACs. Reference teacher for distillation."
    },
    "mv2_fcn_a0.5_unstr_pruned_float32.tflite": {
        "epochs": "105 (95+10)",
        "remarks": "40% Unstructured Weight Pruned alpha=0.5 (float32).",
        "lesson": "Sparsity study on alpha=0.5."
    },
    "mv2_fcn_a0.5_unstr_pruned_int8.tflite": {
        "epochs": "105 (95+10)",
        "remarks": "40% Unstructured Weight Pruned alpha=0.5 + PTQ INT8.",
        "lesson": "Compresses heavily with gzip for OTA. Execution latency identical to unpruned (73 ms)."
    },
    "mv2_fcn_a0.5_struct_pruned_float32.tflite": {
        "epochs": "105 (95+10)",
        "remarks": "30% Channel Pruned alpha=0.5 -> alpha=0.35 (float32).",
        "lesson": "Physically shrinks filter channels to alpha=0.35 footprint."
    },
    "mv2_fcn_a0.5_struct_pruned_int8.tflite": {
        "epochs": "105 (95+10)",
        "remarks": "30% Channel Pruned alpha=0.5 -> alpha=0.35 + PTQ INT8.",
        "lesson": "Cuts Flash from 972.8 KB to ~632 KB (Passes M4 Flash!). Latency drops to 44 ms."
    },
    "mv2_fcn_a0.5_96_kd_float32.tflite": {
        "epochs": "110 (95+15)",
        "remarks": "Standard KD into alpha=0.5 (float32, Teacher alpha=1.0).",
        "lesson": "Distillation boosts student feature quality."
    },
    "mv2_fcn_a0.5_96_kd_int8.tflite": {
        "epochs": "110 (95+15)",
        "remarks": "Standard KD into alpha=0.5 + PTQ INT8 (Teacher alpha=1.0).",
        "lesson": "High accuracy on ESP32-CAM leveraging teacher dark knowledge."
    },
    "mv2_fcn_a0.5_struct_pruned_kd_float32.tflite": {
        "epochs": "120 (95+10+15)",
        "remarks": "Recovery KD on Structurally Pruned alpha=0.5 (float32).",
        "lesson": "Teacher a1.0 restores accuracy of sliced channels."
    },
    "mv2_fcn_a0.5_struct_pruned_kd_int8.tflite": {
        "epochs": "120 (95+10+15)",
        "remarks": "Recovery KD on Structurally Pruned alpha=0.5 + PTQ INT8.",
        "lesson": "Target design: Fits M4 Flash (632 KB <= 800 KB) & SRAM (135 KB <= 256 KB) with recovered accuracy."
    },
    "mv2_kd_a0.24_96_float32.tflite": {
        "epochs": "110 (95+15)",
        "remarks": "Initial KD attempt alpha=0.24 (float32).",
        "lesson": "Suffered from random student initialization."
    },
    "mv2_kd_a0.24_96_int8.tflite": {
        "epochs": "110 (95+15)",
        "remarks": "Initial KD attempt alpha=0.24 + PTQ INT8.",
        "lesson": "High FPR (63.4%) caused by random student initialization; prompted warm-start KD redesign."
    }
}


def nbytes(t):
    return int(np.prod(t["shape"])) * np.dtype(t["dtype"]).itemsize


def wilson_score(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, float(center - margin)), min(1.0, float(center + margin))


def analyze_graph(path):
    it = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=OPR)
    it.allocate_tensors()
    tdet = {t["index"]: t for t in it.get_tensor_details()}
    ops = it._get_ops_details()
    in_ids = [d["index"] for d in it.get_input_details()]
    out_ids = [d["index"] for d in it.get_output_details()]

    produced = {o for op in ops for o in op["outputs"] if o >= 0}
    acts = produced | set(in_ids)

    macs, params = 0, 0
    for op in ops:
        n, ins, outs = op["op_name"], [i for i in op["inputs"] if i >= 0], op["outputs"]
        if n in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED") and len(ins) >= 2:
            w, o = tdet[ins[1]]["shape"], tdet[outs[0]]["shape"]
            params += int(np.prod(w)) + (int(np.prod(tdet[ins[2]]["shape"])) if len(ins) > 2 else 0)
            if n == "CONV_2D":
                macs += int(o[1] * o[2] * o[3] * w[1] * w[2] * w[3])
            elif n == "DEPTHWISE_CONV_2D":
                macs += int(o[1] * o[2] * o[3] * w[1] * w[2])
            else:
                macs += int(np.prod(o[:-1]) * w[0] * w[1])

    first = {t: -1 for t in in_ids}
    last = {}
    for i, op in enumerate(ops):
        for o in op["outputs"]:
            if o >= 0:
                first[o] = i
                last.setdefault(o, i)
        for t in op["inputs"]:
            if t >= 0 and t in acts:
                last[t] = i
    for t in out_ids:
        last[t] = len(ops)

    peak = 0
    for i in range(len(ops)):
        live = [t for t in acts if first.get(t, 10**9) <= i <= last.get(t, -1)]
        s = sum(nbytes(tdet[t]) for t in live)
        if s > peak:
            peak = s

    d_in = it.get_input_details()[0]
    return {
        "params": params,
        "macs": macs,
        "arena_lb_kb": peak / 1024,
        "dtype": np.dtype(d_in["dtype"]).name,
        "input_shape": d_in["shape"].tolist(),
        "input_quant": [float(v) for v in d_in["quantization"]],
        "ops": sorted({o["op_name"] for o in ops})
    }


def evaluate_dataset(path, X, y):
    it = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=OPR)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    is_quant = (inp["dtype"] == np.int8)

    if is_quant:
        scale, zero_point = inp["quantization"]

    target_h = inp["shape"][1]
    target_w = inp["shape"][2]
    preds = np.empty(len(X), dtype=np.int32)
    start_time = time.time()
    for i in range(len(X)):
        img = X[i:i + 1].astype(np.float32)
        if img.shape[1] != target_h or img.shape[2] != target_w:
            img = tf.image.resize(img, (target_h, target_w)).numpy()
        if is_quant:
            img = np.clip(np.round(img / scale + zero_point), -128, 127).astype(np.int8)
        it.set_tensor(inp["index"], img)
        it.invoke()
        preds[i] = it.get_tensor(out["index"]).argmax()
    total_time = time.time() - start_time
    avg_inf_ms = (total_time / len(X)) * 1000.0

    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y, preds):
        cm[t, p] += 1

    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    acc = (tp + tn) / len(y)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    ci_low, ci_high = wilson_score(int(tp + tn), len(y))

    return {
        "acc": acc,
        "ci95": [ci_low, ci_high],
        "recall": recall,
        "precision": precision,
        "fpr": fpr,
        "f1": f1,
        "cm": cm.tolist(),
        "avg_pc_inf_ms": avg_inf_ms
    }


def get_gzip_size_kb(filepath):
    with open(filepath, "rb") as f_in:
        compressed = gzip.compress(f_in.read(), compresslevel=9)
    return len(compressed) / 1024.0


def get_keras_params(tflite_path, out_dir):
    """
    Try to load the paired .keras model and return (total_params, trainable_params).
    The paired .keras has the same stem with _float.keras instead of _float32/_int8.tflite.
    Returns (None, None) if no .keras is found.
    """
    bname = os.path.basename(tflite_path)
    # e.g. mv2_fcn_a0.35_96_int8.tflite  → mv2_fcn_a0.35_96_float.keras
    #      mv2_fcn_a0.35_96_float32.tflite → mv2_fcn_a0.35_96_float.keras
    stem = bname.replace("_int8.tflite", "").replace("_float32.tflite", "")
    keras_path = os.path.join(out_dir, stem + "_float.keras")
    if not os.path.exists(keras_path):
        return None, None
    try:
        import tensorflow as _tf
        m = _tf.keras.models.load_model(keras_path)
        total     = int(m.count_params())
        trainable = int(sum(_tf.experimental.numpy.prod(v.shape) for v in m.trainable_variables))
        del m
        return total, trainable
    except Exception:
        return None, None


# ---------------------------------------------------------------- Hardware Specs
# ARM Cortex-M4 @ 64 MHz (Paper virtual benchmark — from VWW paper)
M4_CLOCK_HZ        = 64e6    # 64 MHz
M4_FLASH_BUDGET_KB = 800.0   # 1 MB total Flash; model byte-array threshold = 800 KB
M4_SRAM_BUDGET_KB  = 256.0   # 256 KB total SRAM (VWW task needs ~250 KB per paper)
M4_CY_MAC_INT8     = 1.25    # CMSIS-NN SIMD int8: 2 MACs/cycle on SIMD32 → ~1.25 cy/MAC
M4_CY_MAC_FLOAT    = 4.5     # FPU single-precision including load/store overhead

# AI-Thinker ESP32-CAM (physical hardware target)
ESP_CLOCK_HZ        = 240e6  # 240 MHz Xtensa LX6 dual-core
ESP_FLASH_BUDGET_KB = 4096.0 # 4 MB SPI Flash — model always fits, never the bottleneck
ESP_SRAM_BUDGET_KB  = 200.0  # ~150–200 KB internal SRAM usable for tensor_arena (no PSRAM)
ESP_CY_MAC_INT8     = 1.0    # esp-nn optimised int8 MAC (single-issue SIMD)
ESP_CY_MAC_FLOAT    = 3.8    # Xtensa single-precision FPU, no fused MAC


def main():
    p = argparse.ArgumentParser(
        description="TinyML Benchmarking Suite — ARM Cortex-M4 (Paper) & AI-Thinker ESP32-CAM"
    )
    p.add_argument("models", nargs="+", help=".tflite files or globs")
    p.add_argument("--data", default="data", help="Directory containing X_test.npy, y_test.npy")
    # M4 overrides (defaults match paper specs)
    p.add_argument("--m4-flash-kb", type=float, default=800.0,
                   help="M4 Flash budget KB (paper: 800 KB threshold of 1 MB Flash)")
    p.add_argument("--m4-sram-kb",  type=float, default=256.0,
                   help="M4 SRAM budget KB (paper: 256 KB; VWW needs ~250 KB)")
    # ESP32 overrides (defaults match AI-Thinker CAM specs)
    p.add_argument("--esp-flash-kb", type=float, default=4096.0,
                   help="ESP32 Flash budget KB (AI-Thinker: 4 MB SPI Flash, never the bottleneck)")
    p.add_argument("--esp-sram-kb",  type=float, default=200.0,
                   help="ESP32 internal SRAM budget KB for tensor_arena (AI-Thinker: ~150-200 KB without PSRAM)")
    p.add_argument("--csv", default=None, help="Output CSV path")
    p.add_argument("--md",  default=None, help="Output Markdown table path")
    args = p.parse_args()

    files = sorted({f for m in args.models for f in (glob.glob(m) or [m]) if f.endswith(".tflite")})
    if not files:
        print("No .tflite files found.")
        sys.exit(1)

    data_dir = args.data if os.path.exists(args.data) else os.path.join("data_build", args.data)
    test_X_path = os.path.join(data_dir, "X_test.npy")
    test_y_path = os.path.join(data_dir, "y_test.npy")

    has_test = os.path.exists(test_X_path) and os.path.exists(test_y_path)
    if has_test:
        X_test = np.load(test_X_path)
        y_test = np.load(test_y_path).astype(np.int32)
        print(f"Loaded test split: {len(X_test)} samples from {test_X_path}")
    else:
        X_test, y_test = None, None

    # ---------------------------------------------------------------- Per-model profiling
    results = []
    print("\nRunning benchmark across models...")
    print(f"  Targets:")
    print(f"    ARM Cortex-M4 @ 64 MHz  — Flash ≤ {args.m4_flash_kb:.0f} KB, SRAM ≤ {args.m4_sram_kb:.0f} KB")
    print(f"    ESP32 AI-Thinker @ 240 MHz — Flash ≤ {args.esp_flash_kb:.0f} KB (4 MB), SRAM ≤ {args.esp_sram_kb:.0f} KB (internal)\n")

    for f in files:
        bname = os.path.basename(f)
        print(f"  -> Profiling {bname} ...")
        raw_size = os.path.getsize(f) / 1024.0
        gz_size  = get_gzip_size_kb(f)
        graph    = analyze_graph(f)

        is_int8 = ("int8" in graph["dtype"])

        # Latency models
        cy_m4  = M4_CY_MAC_INT8   if is_int8 else M4_CY_MAC_FLOAT
        cy_esp = ESP_CY_MAC_INT8  if is_int8 else ESP_CY_MAC_FLOAT
        est_m4_ms  = (graph["macs"] * cy_m4)  / M4_CLOCK_HZ  * 1000.0
        est_esp_ms = (graph["macs"] * cy_esp) / ESP_CLOCK_HZ * 1000.0

        # Budget checks
        # M4: Flash = raw model size vs 800 KB; SRAM = arena lower bound vs 256 KB
        m4_flash_ok = (raw_size               <= args.m4_flash_kb)
        m4_sram_ok  = (graph["arena_lb_kb"]   <= args.m4_sram_kb)
        # ESP32: Flash = raw model size vs 4096 KB (almost always passes); SRAM = arena vs 200 KB
        esp_flash_ok = (raw_size              <= args.esp_flash_kb)
        esp_sram_ok  = (graph["arena_lb_kb"]  <= args.esp_sram_kb)
        # Combined pass/fail per target
        m4_pass  = m4_flash_ok  and m4_sram_ok
        esp_pass = esp_flash_ok and esp_sram_ok

        meta = MODEL_METADATA.get(bname, {
            "epochs": "N/A",
            "remarks": "Experimental model variant.",
            "lesson": "Assessing memory and latency trade-offs."
        })

        item = {
            "name":               bname,
            "epochs":             meta["epochs"],
            "dtype":              graph["dtype"],
            "size_kb":            raw_size,
            "gzip_kb":            gz_size,
            "compression_ratio":  raw_size / gz_size if gz_size > 0 else 1.0,
            "params":             graph["params"],
            "macs_m":             graph["macs"] / 1e6,
            "arena_lb_kb":        graph["arena_lb_kb"],
            # ARM Cortex-M4 columns
            "m4_flash_ok":        m4_flash_ok,
            "m4_sram_ok":         m4_sram_ok,
            "m4_pass":            m4_pass,
            "m4_est_ms":          est_m4_ms,
            # AI-Thinker ESP32-CAM columns
            "esp_flash_ok":       esp_flash_ok,   # 4 MB Flash — almost never fails
            "esp_sram_ok":        esp_sram_ok,    # ≤200 KB internal SRAM
            "esp_pass":           esp_pass,
            "esp_est_ms":         est_esp_ms,
            # Accuracy
            "acc":    None,
            "recall": None,
            "fpr":    None,
            "f1":     None,
            # Metadata
            "ops":     " ".join(graph["ops"]),
            "remarks": meta["remarks"],
            "lesson":  meta["lesson"],
        }

        if has_test:
            eval_res = evaluate_dataset(f, X_test, y_test)
            item.update({
                "acc":    eval_res["acc"]    * 100.0,
                "recall": eval_res["recall"] * 100.0,
                "fpr":    eval_res["fpr"]    * 100.0,
                "f1":     eval_res["f1"]     * 100.0,
            })
        results.append(item)

    # ---------------------------------------------------------------- Console Summary Table
    sep = "-" * 130
    hdr = (
        f"{'Model':<38} {'Type':<7} {'Size KB':>8} {'MACs M':>7} {'ArenaKB':>8} "
        f"{'Acc':>7} {'Rec':>7} {'FPR':>6} "
        f"{'M4 Flash':>9} {'M4 SRAM':>8} {'M4 ms':>7}  "
        f"{'ESP Flash':>10} {'ESP SRAM':>9} {'ESP ms':>7}"
    )
    print("\n" + sep)
    print(hdr)
    print(sep)
    for r in results:
        acc_s = f"{r['acc']:.1f}%"    if r["acc"]    is not None else "  N/A "
        rec_s = f"{r['recall']:.1f}%" if r["recall"] is not None else "  N/A "
        fpr_s = f"{r['fpr']:.1f}%"    if r["fpr"]    is not None else "  N/A "
        def _flag(ok): return "PASS" if ok else "FAIL"
        print(
            f"{r['name'][:38]:<38} {r['dtype']:<7} {r['size_kb']:>7.1f}  {r['macs_m']:>6.2f}  {r['arena_lb_kb']:>7.1f}  "
            f"{acc_s:>7} {rec_s:>7} {fpr_s:>6}  "
            f"{_flag(r['m4_flash_ok']):>9} {_flag(r['m4_sram_ok']):>8} {r['m4_est_ms']:>6.0f}ms  "
            f"{_flag(r['esp_flash_ok']):>10} {_flag(r['esp_sram_ok']):>9} {r['esp_est_ms']:>6.0f}ms"
        )
    print(sep + "\n")
    print(f"  M4  budget : Flash ≤ {args.m4_flash_kb:.0f} KB (of 1 MB total), SRAM ≤ {args.m4_sram_kb:.0f} KB @ 64 MHz")
    print(f"  ESP budget : Flash ≤ {args.esp_flash_kb:.0f} KB (4 MB SPI), SRAM ≤ {args.esp_sram_kb:.0f} KB internal (no PSRAM) @ 240 MHz\n")

    # ---------------------------------------------------------------- CSV Export
    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        keys = [
            "name", "epochs", "dtype", "size_kb", "gzip_kb", "compression_ratio", "params",
            "macs_m", "arena_lb_kb",
            "acc", "recall", "fpr", "f1",
            "m4_flash_ok", "m4_sram_ok", "m4_pass", "m4_est_ms",
            "esp_flash_ok", "esp_sram_ok", "esp_pass", "esp_est_ms",
            "ops", "remarks", "lesson"
        ]
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            for r in results:
                writer.writerow(r)
        print(f"Exported CSV: {args.csv}")

    # ---------------------------------------------------------------- Markdown Export
    if args.md:
        os.makedirs(os.path.dirname(os.path.abspath(args.md)), exist_ok=True)
        def _md_flag(ok): return "✅ PASS" if ok else "❌ FAIL"
        with open(args.md, "w") as f:
            f.write("# Benchmark Comparison Matrix\n\n")
            f.write(
                "> **ARM Cortex-M4 @ 64 MHz** (Paper virtual target): "
                "Flash ≤ 800 KB (of 1 MB), SRAM ≤ 256 KB, TFLM + CMSIS-NN  \n"
                "> **AI-Thinker ESP32-CAM @ 240 MHz** (Physical target): "
                "Flash ≤ 4096 KB (4 MB SPI, rarely limiting), "
                "SRAM ≤ 200 KB internal tensor_arena (no PSRAM), esp-nn kernels, "
                "OV3660 3 MP camera (PID=0x3660)\n\n"
            )
            # Header
            f.write(
                "| Model | Epochs | Type | Size (KB) | Gzip (KB) | MACs (M) | Arena LB (KB) | "
                "Test Acc | Recall | FPR | F1 | "
                "M4 Flash ≤800KB | M4 SRAM ≤256KB | M4 Est (ms) | "
                "ESP Flash ≤4096KB | ESP SRAM ≤200KB | ESP Est (ms) | "
                "Remarks & Lessons |\n"
            )
            f.write(
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | "
                "---: | ---: | ---: | ---: | "
                ":---: | :---: | ---: | "
                ":---: | :---: | ---: | "
                ":--- |\n"
            )
            for r in results:
                acc_s = f"{r['acc']:.2f}%"    if r["acc"]    is not None else "N/A"
                rec_s = f"{r['recall']:.2f}%" if r["recall"] is not None else "N/A"
                fpr_s = f"{r['fpr']:.2f}%"    if r["fpr"]    is not None else "N/A"
                f1_s  = f"{r['f1']:.1f}"      if r["f1"]     is not None else "N/A"
                f.write(
                    f"| `{r['name']}` | {r['epochs']} | {r['dtype']} "
                    f"| {r['size_kb']:.1f} | {r['gzip_kb']:.1f} | {r['macs_m']:.2f} | {r['arena_lb_kb']:.1f} "
                    f"| {acc_s} | {rec_s} | {fpr_s} | {f1_s} "
                    f"| {_md_flag(r['m4_flash_ok'])} | {_md_flag(r['m4_sram_ok'])} | {r['m4_est_ms']:.0f} ms "
                    f"| {_md_flag(r['esp_flash_ok'])} | {_md_flag(r['esp_sram_ok'])} | {r['esp_est_ms']:.0f} ms "
                    f"| **{r['remarks']}** {r['lesson']} |\n"
                )
        print(f"Exported Markdown: {args.md}")


if __name__ == "__main__":
    main()
