"""Convert the trained float Keras model to float32 and full-integer int8 .tflite, then evaluate both.

    python quantize_ptq.py --model runs/mv2_a0.35_96_float.keras --data data --out runs

Evaluates the actual .tflite files with the TFLite interpreter (not the Keras model), on val and test.
Input is RAW 0..255 pixels: the Rescaling layer lives inside the model, so the int8 input
quantization works out to a simple pixel offset. Check the printed input scale / zero_point.
"""
import argparse
import json
import os
import shutil
import tempfile
import warnings

import numpy as np
import tensorflow as tf
from tensorflow import keras

warnings.filterwarnings("ignore")
REF = tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES   # no XNNPACK; BUILTIN_REF aborts in TF 2.21

p = argparse.ArgumentParser()
p.add_argument("--model", default="runs/mv2_a0.35_96_float.keras")
p.add_argument("--data", default="data")
p.add_argument("--out", default="runs")
p.add_argument("--rep", type=int, default=300, help="images in the representative dataset")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
tag = os.path.basename(args.model).replace("_float.keras", "").replace(".keras", "")

Xtr = np.load(f"{args.data}/X_train.npy")
Xva, yva = np.load(f"{args.data}/X_val.npy"), np.load(f"{args.data}/y_val.npy").astype("int32")
Xte, yte = np.load(f"{args.data}/X_test.npy"), np.load(f"{args.data}/y_test.npy").astype("int32")

model = keras.models.load_model(args.model)
rng = np.random.default_rng(args.seed)
rep_idx = rng.choice(len(Xtr), args.rep, replace=False)      # TRAIN images only


def rep_data():
    for i in rep_idx:
        yield [Xtr[i:i + 1].astype(np.float32)]               # raw 0..255, same as inference


tmp = tempfile.mkdtemp()
model.export(tmp)                                             # TF SavedModel (robust path for Keras 3)

conv = tf.lite.TFLiteConverter.from_saved_model(tmp)
tfl_float = conv.convert()

conv = tf.lite.TFLiteConverter.from_saved_model(tmp)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep_data
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
tfl_int8 = conv.convert()
shutil.rmtree(tmp, ignore_errors=True)

paths = {"float32": f"{args.out}/{tag}_float32.tflite", "int8": f"{args.out}/{tag}_int8.tflite"}
for k, blob in (("float32", tfl_float), ("int8", tfl_int8)):
    with open(paths[k], "wb") as f:
        f.write(blob)


def wilson(k, n, z=1.96):
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def run_tflite(path, X, y):
    it = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=REF)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    quant = inp["dtype"] == np.int8
    if quant:
        s, zp = inp["quantization"]
    pred = np.empty(len(X), int)
    for i in range(len(X)):
        x = X[i:i + 1].astype(np.float32)
        if quant:
            x = np.clip(np.round(x / s + zp), -128, 127).astype(np.int8)
        it.set_tensor(inp["index"], x)
        it.invoke()
        pred[i] = it.get_tensor(out["index"]).argmax()
    cm = np.zeros((2, 2), int)
    for t, q in zip(y, pred):
        cm[t, q] += 1
    k = int((pred == y).sum())
    return dict(acc=k / len(y), ci95=wilson(k, len(y)), confusion=cm.tolist())


res = {"model": args.model, "tf": tf.__version__}
for k in ("float32", "int8"):
    it = tf.lite.Interpreter(model_path=paths[k], experimental_op_resolver_type=REF)
    it.allocate_tensors()
    d_in, d_out = it.get_input_details()[0], it.get_output_details()[0]
    entry = dict(size_kb=os.path.getsize(paths[k]) / 1024,
                 input=dict(dtype=str(d_in["dtype"].__name__), shape=d_in["shape"].tolist(),
                            quant=[float(v) for v in d_in["quantization"]]),
                 output=dict(dtype=str(d_out["dtype"].__name__), quant=[float(v) for v in d_out["quantization"]]),
                 val=run_tflite(paths[k], Xva, yva), test=run_tflite(paths[k], Xte, yte))
    try:                                                      # best-effort op list (private API)
        entry["ops"] = sorted({o["op_name"] for o in it._get_ops_details()})
    except Exception:
        entry["ops"] = "unavailable"
    res[k] = entry

keras_pred = model.predict(Xte.astype("float32"), batch_size=256, verbose=0).argmax(1)
res["keras_test_acc"] = float((keras_pred == yte).mean())
res["size_ratio_float_over_int8"] = res["float32"]["size_kb"] / res["int8"]["size_kb"]
res["int8_test_drop_points"] = 100 * (res["float32"]["test"]["acc"] - res["int8"]["test"]["acc"])

with open(f"{args.out}/{tag}_ptq_results.json", "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
print("saved:", paths, f"and {args.out}/{tag}_ptq_results.json")
