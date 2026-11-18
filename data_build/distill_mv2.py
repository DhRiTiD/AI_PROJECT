"""Knowledge Distillation (KD) Pipeline for Visual Wake Words (MobileNetV2).

Implements 3 Knowledge Distillation Paradigms:
1. Standard KD: High-Capacity Teacher (alpha=1.0 or 0.75) -> Compact Student (alpha=0.35)
2. Recovery KD: Baseline Teacher (alpha=0.35) -> Structurally Pruned Student (alpha=0.24)
   (Restores accuracy lost during 30% channel pruning while keeping 129ms / 438KB speed)
3. Cross-Resolution KD: High-Res Teacher (e.g. 160x160 or 224x224) -> Low-Res Student (96x96)

Usage:
    # 1. Standard KD (Teacher alpha=1.0 -> Student alpha=0.35):
    python distill_mv2.py --teacher runs/mv2_fcn_a1.0_96_float.keras --student-alpha 0.35 --epochs 15

    # 2. Recovery KD for Structurally Pruned Model:
    python distill_mv2.py --teacher runs/mv2_fcn_a0.35_96_float.keras --student-alpha 0.24 --epochs 15

    # Quick smoke test:
    python distill_mv2.py --smoke
"""
import argparse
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
    p = argparse.ArgumentParser(description="Knowledge Distillation for MobileNetV2 VWW")
    p.add_argument("--teacher", default=None, help="Path to trained Teacher .keras model")
    p.add_argument("--student-init", default=None, help="Path to existing Student .keras model for warm-start")
    p.add_argument("--data", default="data", help="Data directory")
    p.add_argument("--out", default="runs", help="Output directory")
    p.add_argument("--teacher-alpha", type=float, default=1.0, help="Teacher alpha if building on-the-fly")
    p.add_argument("--teacher-size", type=int, default=96, help="Teacher input size")
    p.add_argument("--student-alpha", type=float, default=0.35, help="Student alpha width multiplier")
    p.add_argument("--student-size", type=int, default=96, help="Student input dimension")
    p.add_argument("--temp", type=float, default=3.0, help="Distillation temperature (T)")
    p.add_argument("--alpha-kd", type=float, default=0.7, help="Weight for distillation loss vs CE loss (0.7 = 70% KD)")
    p.add_argument("--epochs", type=int, default=15, help="Distillation epochs")
    p.add_argument("--batch", type=int, default=32, help="Batch size")
    p.add_argument("--lr", type=float, default=3e-4, help="Student learning rate")
    p.add_argument("--weight-neg", type=float, default=1.0, help="Class weight for negative class (0: no-person)")
    p.add_argument("--weight-pos", type=float, default=1.0, help="Class weight for positive class (1: person)")
    p.add_argument("--tag", default=None, help="Custom tag prefix for output models")
    p.add_argument("--rep", type=int, default=300, help="Images for representative dataset in PTQ")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument("--smoke", action="store_true", help="Run 1-epoch quick test")
    return p.parse_args()


# ---------------------------------------------------------------- Distiller Custom Model
class Distiller(keras.Model):
    """Custom Keras model implementing Hinton Knowledge Distillation."""
    def __init__(self, student, teacher, alpha_kd=0.7, temperature=3.0, weight_neg=1.0, weight_pos=1.0):
        super().__init__()
        self.teacher = teacher
        self.student = student
        self.alpha_kd = alpha_kd
        self.temperature = temperature
        self.weight_neg = weight_neg
        self.weight_pos = weight_pos
        self.distill_loss_fn = keras.losses.KLDivergence()

    def compile(self, optimizer, metrics=None):
        super().compile(optimizer=optimizer, metrics=metrics)
        self.total_loss_tracker = keras.metrics.Mean(name="loss")
        self.ce_loss_tracker = keras.metrics.Mean(name="ce_loss")
        self.kd_loss_tracker = keras.metrics.Mean(name="kd_loss")
        self.acc_tracker = keras.metrics.SparseCategoricalAccuracy(name="accuracy")

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.ce_loss_tracker, self.kd_loss_tracker, self.acc_tracker]

    def train_step(self, data):
        x, y = data
        
        # Support cross-resolution teacher
        teacher_in_shape = getattr(self.teacher, "input_shape", None)
        if teacher_in_shape and len(teacher_in_shape) == 4 and teacher_in_shape[1] is not None and teacher_in_shape[1] != x.shape[1]:
            x_teacher = tf.image.resize(x, (teacher_in_shape[1], teacher_in_shape[2]))
        else:
            x_teacher = x

        teacher_pred = self.teacher(x_teacher, training=False)

        with tf.GradientTape() as tape:
            student_pred = self.student(x, training=True)
            
            # Weighted CE loss
            raw_ce = tf.keras.losses.sparse_categorical_crossentropy(y, student_pred)
            if self.weight_neg != 1.0 or self.weight_pos != 1.0:
                weights = tf.where(tf.equal(tf.cast(y, tf.int32), 0), self.weight_neg, self.weight_pos)
                ce_loss = tf.reduce_mean(weights * raw_ce)
            else:
                ce_loss = tf.reduce_mean(raw_ce)

            # Soften probabilities with temperature T
            eps = 1e-7
            teacher_soft = tf.nn.softmax(tf.math.log(teacher_pred + eps) / self.temperature)
            student_soft = tf.nn.softmax(tf.math.log(student_pred + eps) / self.temperature)
            kd_loss = self.distill_loss_fn(teacher_soft, student_soft) * (self.temperature ** 2)

            total_loss = (1.0 - self.alpha_kd) * ce_loss + self.alpha_kd * kd_loss

        grads = tape.gradient(total_loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.student.trainable_variables))

        self.total_loss_tracker.update_state(total_loss)
        self.ce_loss_tracker.update_state(ce_loss)
        self.kd_loss_tracker.update_state(kd_loss)
        self.acc_tracker.update_state(y, student_pred)
        return {
            "loss": self.total_loss_tracker.result(),
            "ce_loss": self.ce_loss_tracker.result(),
            "kd_loss": self.kd_loss_tracker.result(),
            "accuracy": self.acc_tracker.result(),
        }

    def test_step(self, data):
        x, y = data
        student_pred = self.student(x, training=False)
        raw_ce = tf.keras.losses.sparse_categorical_crossentropy(y, student_pred)
        ce_loss = tf.reduce_mean(raw_ce)
        self.ce_loss_tracker.update_state(ce_loss)
        self.acc_tracker.update_state(y, student_pred)
        return {"ce_loss": self.ce_loss_tracker.result(), "accuracy": self.acc_tracker.result()}


# ---------------------------------------------------------------- Model Builder
def build_fcn_model(alpha, S):
    base = keras.applications.MobileNetV2(
        input_shape=(S, S, 3), alpha=alpha, include_top=False, weights=None
    )
    inp = keras.Input((S, S, 3), name="input_image")
    x = layers.Rescaling(1 / 127.5, offset=-1.0, name="rescale")(inp)
    x = base(x, training=False)
    x = layers.Dropout(0.2, name="dropout")(x)
    x = layers.Conv2D(2, kernel_size=1, padding="same", name="classifier_conv")(x)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    out = layers.Softmax(name="head")(x)
    return keras.Model(inp, out, name=f"mv2_fcn_a{alpha}_{S}")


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

    if args.teacher and not os.path.exists(args.teacher):
        candidate_t = os.path.join(script_dir, args.teacher)
        if os.path.exists(candidate_t):
            args.teacher = candidate_t

    if args.student_init and not os.path.exists(args.student_init):
        candidate_s = os.path.join(script_dir, args.student_init)
        if os.path.exists(candidate_s):
            args.student_init = candidate_s

    os.makedirs(args.out, exist_ok=True)

    # 1. Load Data
    Xtr = np.load(f"{args.data}/X_train.npy")
    ytr = np.load(f"{args.data}/y_train.npy").astype("int32")
    Xva = np.load(f"{args.data}/X_val.npy")
    yva = np.load(f"{args.data}/y_val.npy").astype("int32")
    Xte = np.load(f"{args.data}/X_test.npy")
    yte = np.load(f"{args.data}/y_test.npy").astype("int32")

    if args.smoke:
        Xtr, ytr = Xtr[:640], ytr[:640]
        Xva, yva = Xva[:200], yva[:200]
        Xte, yte = Xte[:200], yte[:200]

    print(f"Data: Train={len(Xtr)}, Val={len(Xva)}, Test={len(Xte)}")

    def make_dataset(X, y):
        def resize_img(a, b):
            x = tf.cast(a, tf.float32)
            if X.shape[1] != args.student_size:
                x = tf.image.resize(x, (args.student_size, args.student_size))
            return x, b
        ds = tf.data.Dataset.from_tensor_slices((X, y))
        ds = ds.map(resize_img, num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(args.batch).prefetch(tf.data.AUTOTUNE)

    tr_ds = make_dataset(Xtr, ytr)
    va_ds = make_dataset(Xva, yva)

    # 2. Load or Build Teacher
    teacher_path = args.teacher
    if not teacher_path or not os.path.exists(teacher_path):
        candidates = [
            f"{args.out}/mv2_fcn_a{args.teacher_alpha}_{args.teacher_size}_float.keras",
            f"{args.out}/mv2_fcn_a0.35_96_float.keras",
            f"{args.out}/mv2_a0.35_96_float.keras"
        ]
        teacher_path = next((c for c in candidates if os.path.exists(c)), None)

    if teacher_path:
        print(f"\n[Teacher] Loading trained Teacher model: {teacher_path}")
        teacher = keras.models.load_model(teacher_path)
    else:
        print(f"\n[Teacher] Instantiating Teacher model on the fly (alpha={args.teacher_alpha}, size={args.teacher_size})...")
        teacher = build_fcn_model(args.teacher_alpha, args.teacher_size)

    # 3. Build or Load Student Model
    if args.student_init and os.path.exists(args.student_init):
        print(f"\n[Student] Warm-starting Student model from: {args.student_init}")
        student = keras.models.load_model(args.student_init)
    else:
        print(f"\n[Student] Building fresh Student model (alpha={args.student_alpha}, size={args.student_size})...")
        student = build_fcn_model(args.student_alpha, args.student_size)

    # 4. Distillation Training
    epochs = 1 if args.smoke else args.epochs
    print("\n" + "=" * 70)
    print(f"KNOWLEDGE DISTILLATION TRAINING ({epochs} epochs, T={args.temp}, alpha_kd={args.alpha_kd})")
    if args.weight_neg != 1.0 or args.weight_pos != 1.0:
        print(f"Class Weights: neg={args.weight_neg}, pos={args.weight_pos}")
    print("=" * 70)
    distiller = Distiller(
        student=student,
        teacher=teacher,
        alpha_kd=args.alpha_kd,
        temperature=args.temp,
        weight_neg=args.weight_neg,
        weight_pos=args.weight_pos,
    )
    distiller.compile(optimizer=keras.optimizers.Adam(args.lr))

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=3, mode="max", min_lr=1e-6, verbose=1)
    ]

    t0 = time.time()
    distiller.fit(tr_ds, validation_data=va_ds, epochs=epochs, callbacks=callbacks, verbose=1)
    print(f"Distillation complete in {time.time() - t0:.1f}s.")

    # 5. Save & Quantize Distilled Student
    tag = args.tag if args.tag else f"mv2_kd_a{args.student_alpha}_{args.student_size}{'_smoke' if args.smoke else ''}"
    student_save_path = f"{args.out}/{tag}_float.keras"
    student.save(student_save_path)
    print(f"\nSaved Distilled Student Keras Model: {student_save_path}")

    convert_to_tflite(student, Xtr, args.rep, tag, args.out, S=args.student_size)

    # 6. Update Benchmark Suite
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
