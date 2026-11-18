"""Static ESP32 deployment report for one or more .tflite models (no board needed).

    python esp_report.py runs/*_int8.tflite runs/*_float32.tflite
    python esp_report.py runs/mv2_a0.35_96_int8.tflite --calib-model person_detect.tflite --calib-ms 380 --csv runs/model_report.csv

Per model it reports:
  * file size (= flash used by the model data)
  * parameters and MACs (conv / depthwise / fully-connected)
  * ops used, with the TFLM resolver call for each (register exactly these on the board)
  * ARENA LOWER BOUND: peak total size of simultaneously-live activation tensors.
    TFLM's real arena_used_bytes is HIGHER (scratch buffers, alignment, interpreter structures).
    Measure the real one on the board and compare.
  * fit checks against budgets you give it (defaults = the paper's budgets)
  * optional latency ESTIMATE, calibrated from ONE model you measured on your board.
    It scales MACs only, so treat it as a rough proxy (depthwise vs pointwise cost differently).
"""
import argparse
import csv
import glob
import os
import sys
import warnings

import numpy as np
import tensorflow as tf

warnings.filterwarnings("ignore")
OPR = tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES   # raw graph, no XNNPACK fusion

TFLM_ADD = {
    "CONV_2D": "AddConv2D", "DEPTHWISE_CONV_2D": "AddDepthwiseConv2D", "FULLY_CONNECTED": "AddFullyConnected",
    "ADD": "AddAdd", "MUL": "AddMul", "SUB": "AddSub", "AVERAGE_POOL_2D": "AddAveragePool2D",
    "MAX_POOL_2D": "AddMaxPool2D", "MEAN": "AddMean", "SOFTMAX": "AddSoftmax", "RESHAPE": "AddReshape",
    "QUANTIZE": "AddQuantize", "DEQUANTIZE": "AddDequantize", "PAD": "AddPad", "PADV2": "AddPadV2",
    "RELU": "AddRelu", "RELU6": "AddRelu6", "LOGISTIC": "AddLogistic", "HARD_SWISH": "AddHardSwish",
    "CONCATENATION": "AddConcatenation", "TRANSPOSE": "AddTranspose", "SQUEEZE": "AddSqueeze",
}


def nbytes(t):
    return int(np.prod(t["shape"])) * np.dtype(t["dtype"]).itemsize


def analyze(path):
    it = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=OPR)
    it.allocate_tensors()
    tdet = {t["index"]: t for t in it.get_tensor_details()}
    ops = it._get_ops_details()                      # private API, but stable for years
    in_ids = [d["index"] for d in it.get_input_details()]
    out_ids = [d["index"] for d in it.get_output_details()]

    produced = {o for op in ops for o in op["outputs"] if o >= 0}
    acts = produced | set(in_ids)                    # activations; everything else is a constant (weights, biases, shapes)

    # --- params and MACs
    macs, params = 0, 0
    for op in ops:
        n, ins, outs = op["op_name"], [i for i in op["inputs"] if i >= 0], op["outputs"]
        if n in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED") and len(ins) >= 2:
            w, o = tdet[ins[1]]["shape"], tdet[outs[0]]["shape"]
            params += int(np.prod(w)) + (int(np.prod(tdet[ins[2]]["shape"])) if len(ins) > 2 else 0)
            if n == "CONV_2D":                       # w = (out_c, kh, kw, in_c)
                macs += int(o[1] * o[2] * o[3] * w[1] * w[2] * w[3])
            elif n == "DEPTHWISE_CONV_2D":           # w = (1, kh, kw, out_c)
                macs += int(o[1] * o[2] * o[3] * w[1] * w[2])
            else:                                    # w = (out, in)
                macs += int(np.prod(o[:-1]) * w[0] * w[1])

    # --- activation lifetimes -> arena lower bound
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
    peak, peak_i, peak_live = 0, -1, []
    for i in range(len(ops)):
        live = [t for t in acts if first.get(t, 10**9) <= i <= last.get(t, -1)]
        s = sum(nbytes(tdet[t]) for t in live)
        if s > peak:
            peak, peak_i, peak_live = s, i, live

    counts = {}
    for op in ops:
        counts[op["op_name"]] = counts.get(op["op_name"], 0) + 1
    d_in = it.get_input_details()[0]
    return dict(
        path=path, name=os.path.basename(path), size_kb=os.path.getsize(path) / 1024,
        dtype=np.dtype(d_in["dtype"]).name, input_shape=d_in["shape"].tolist(), input_quant=[float(v) for v in d_in["quantization"]],
        params=params, macs=macs, n_ops=len(ops), op_counts=counts,
        const_kb=sum(nbytes(t) for i, t in tdet.items() if i not in acts) / 1024,
        arena_lb_kb=peak / 1024, peak_op=f"#{peak_i} {ops[peak_i]['op_name']}",
        peak_live=[(tdet[t]["name"].split("/")[-1][:40], tdet[t]["shape"].tolist(), nbytes(tdet[t]) / 1024) for t in peak_live],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", help=".tflite files (globs ok)")
    p.add_argument("--flash-kb", type=float, default=800, help="model-size budget (paper's byte-array threshold)")
    p.add_argument("--sram-kb", type=float, default=256, help="SRAM budget (paper's MCU)")
    p.add_argument("--esp-free-kb", type=float, default=None,
                   help="free internal RAM on YOUR board for the arena (measure with heap_caps_get_free_size)")
    p.add_argument("--calib-model", default=None, help="a .tflite you measured on the board (e.g. the stock person_detect)")
    p.add_argument("--calib-ms", type=float, default=None, help="its measured Invoke() latency in ms")
    p.add_argument("--csv", default=None)
    args = p.parse_args()

    paths = sorted({f for m in args.models for f in (glob.glob(m) or [m])})
    reps = [analyze(f) for f in paths]

    ms_per_mmac = None
    if args.calib_model and args.calib_ms:
        c = analyze(args.calib_model)
        ms_per_mmac = args.calib_ms / (c["macs"] / 1e6)
        print(f"latency calibration: {args.calib_model}: {c['macs'] / 1e6:.2f} MMACs measured at {args.calib_ms} ms "
              f"-> {ms_per_mmac:.2f} ms per MMAC (crude: assumes the same op mix)\n")

    rows = []
    for r in reps:
        r["est_ms"] = r["macs"] / 1e6 * ms_per_mmac if ms_per_mmac else None
        r["flash_ok"] = r["size_kb"] <= args.flash_kb
        r["sram_ok"] = r["arena_lb_kb"] <= args.sram_kb
        r["esp_ok"] = None if args.esp_free_kb is None else r["arena_lb_kb"] <= args.esp_free_kb
        print("=" * 78)
        print(f"{r['name']}   input {r['input_shape']} {r['dtype']}  quant(scale, zero_point)={r['input_quant']}")
        print(f"  size            {r['size_kb']:9.1f} KB")
        print(f"  params          {r['params']:9,d}")
        print(f"  MACs            {r['macs'] / 1e6:9.2f} M" + (f"   est. latency ~{r['est_ms']:.0f} ms (rough)" if r["est_ms"] else ""))
        print(f"  arena LB        {r['arena_lb_kb']:9.1f} KB   peak at {r['peak_op']}  (real arena will be higher)")
        for nm, shp, kb in sorted(r["peak_live"], key=lambda x: -x[2])[:4]:
            print(f"      live at peak: {kb:7.1f} KB  {shp}  {nm}")
        print(f"  fits flash <= {args.flash_kb:.0f} KB: {'YES' if r['flash_ok'] else 'NO '}   "
              f"fits SRAM <= {args.sram_kb:.0f} KB: {'YES' if r['sram_ok'] else 'NO '}"
              + ("" if r["esp_ok"] is None else f"   fits your board ({args.esp_free_kb:.0f} KB free): {'YES' if r['esp_ok'] else 'NO'}"))
        names = sorted(r["op_counts"])
        print(f"  ops ({len(names)} unique): " + ", ".join(f"{n} x{r['op_counts'][n]}" for n in names))
        print(f"  MicroMutableOpResolver<{len(names)}> resolver;  // check names against the TFLM header")
        for n in names:
            print(f"      resolver.{TFLM_ADD.get(n, '??? ' + n)}();")

    print("\n" + "=" * 78)
    print(f"{'model':38s} {'KB':>8s} {'params':>9s} {'MMACs':>7s} {'arenaLB':>8s} {'estms':>6s} flash sram")
    for r in reps:
        est = "%.0f" % r["est_ms"] if r["est_ms"] else "-"
        print(f"{r['name'][:38]:38s} {r['size_kb']:8.1f} {r['params']:9,d} {r['macs'] / 1e6:7.2f} {r['arena_lb_kb']:8.1f} "
              f"{est:>6s} {'ok' if r['flash_ok'] else 'NO':>5s} {'ok' if r['sram_ok'] else 'NO':>4s}")
    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "size_kb", "dtype", "params", "macs", "arena_lower_bound_kb", "est_ms", "flash_ok", "sram_ok", "ops"])
            for r in reps:
                w.writerow([r["name"], f"{r['size_kb']:.1f}", r["dtype"], r["params"], r["macs"], f"{r['arena_lb_kb']:.1f}",
                            "" if r["est_ms"] is None else f"{r['est_ms']:.0f}", r["flash_ok"], r["sram_ok"],
                            " ".join(sorted(r["op_counts"]))])
        print("wrote", args.csv)


if __name__ == "__main__":
    main()
