"""Trains the idle / pass model and exports it for the board."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
from pathlib import Path
import hashlib
import json
import runpy
import sys
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.neighbors import KNeighborsClassifier
from sklearn import svm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "generated"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 40
BATCH_SIZE = 32
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()

# must match the firmware
N_SC = 64
LIVE_SC = [c for c in range(N_SC) if c != 0 and not 27 <= c <= 37]  # the other 12 are always 0
CLIP_LEN = 400  # packets per clip
WINDOW = 100  # ~1 s
STRIDE = 25  # ~0.25 s
SMOOTH = 5  # moving average
LOW_BINS = (1, 3)
HIGH_BINS = (4, 10)
FRIEND_FIRST = 30  # clips from #31 on are my friend
PASS_MARGIN = 1.5  # how far above idle counts as a pass
HANN = np.hanning(WINDOW).astype(np.float32)


def load_clips(label):
    clips = []
    for f in sorted((DATA / label).glob("*.csv")):
        x = np.loadtxt(f, delimiter=",", dtype=np.float32)
        if x.shape != (CLIP_LEN, N_SC):
            print(f"skipping {f.name}: shape {x.shape}")
            continue
        clips.append((f.name, x))
    return clips


def preprocess(clip):
    # [T, 64] -> [T-4, 52]
    x = clip[:, LIVE_SC]
    # fixes the AGC jumps
    x = x / np.maximum(x.mean(axis=1, keepdims=True), 1e-6)
    # moving average
    c = np.cumsum(x, axis=0, dtype=np.float64)
    c[SMOOTH:] = c[SMOOTH:] - c[:-SMOOTH]
    return (c[SMOOTH - 1:] / SMOOTH).astype(np.float32)


def features(w):
    # 52 RMS + skew + kurtosis + low/high power
    d = w - w.mean(axis=0)
    rms = np.sqrt((d ** 2).mean(axis=0))
    sd = np.maximum(rms, 1e-6)
    skew = ((d ** 3).mean(axis=0) / sd ** 3).mean()
    kurt = ((d ** 4).mean(axis=0) / sd ** 4).mean()
    power = np.abs(np.fft.rfft(d * HANN[:, None], axis=0)) ** 2
    low = power[LOW_BINS[0]:LOW_BINS[1] + 1].sum(axis=0).mean()
    high = power[HIGH_BINS[0]:HIGH_BINS[1] + 1].sum(axis=0).mean()
    return np.concatenate([rms, [skew, kurt, low, high]]).astype(np.float32)


def clip_windows(clip):
    x = preprocess(clip)
    feats = [features(x[s:s + WINDOW]) for s in range(0, len(x) - WINDOW + 1, STRIDE)]
    feats = np.array(feats)
    return feats, feats[:, :len(LIVE_SC)].mean(axis=1)


def build_set(idle_idx, walk_idx, idle_w, walk_w, threshold):
    # walking windows below the threshold are dropped
    X, y, dropped = [], [], 0
    for i in idle_idx:
        X.append(idle_w[i][0]); y.append(np.zeros(len(idle_w[i][0])))
    for i in walk_idx:
        f, m = walk_w[i]
        keep = m > threshold
        dropped += int((~keep).sum())
        X.append(f[keep]); y.append(np.ones(int(keep.sum())))
    return np.concatenate(X), np.concatenate(y).astype(np.float32), dropped


def build_model(n_in):
    # sigmoid for idle / pass
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_in,), batch_size=1, dtype=tf.float32),
        tf.keras.layers.Dense(20, activation="relu"),
        tf.keras.layers.Dense(10, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def scores(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)}


def best_threshold(motion, y):
    cands = np.unique(motion)
    f1s = [f1_score(y, motion > t, zero_division=0) for t in cands]
    return float(cands[int(np.argmax(f1s))])


def run_experiment(name, idle_split, walk_split, idle_w, walk_w, verbose=0):
    (i_tr, i_va, i_te), (w_tr, w_va, w_te) = idle_split, walk_split
    # only use training clips for the threshold
    idle_motion = np.concatenate([idle_w[i][1] for i in i_tr])
    threshold = PASS_MARGIN * float(np.percentile(idle_motion, 99))

    X_tr, y_tr, d_tr = build_set(i_tr, w_tr, idle_w, walk_w, threshold)
    X_va, y_va, d_va = build_set(i_va, w_va, idle_w, walk_w, threshold)
    X_te, y_te, d_te = build_set(i_te, w_te, idle_w, walk_w, threshold)

    scaler = StandardScaler().fit(X_tr)  # fit on train only
    S_tr, S_va, S_te = (scaler.transform(a).astype(np.float32) for a in (X_tr, X_va, X_te))

    n0, n1 = int((y_tr == 0).sum()), int((y_tr == 1).sum())
    class_weight = {0: 1.0, 1: n0 / max(n1, 1)}  # more idle than pass

    model = build_model(S_tr.shape[1])
    history = model.fit(S_tr, y_tr, validation_data=(S_va, y_va), epochs=EPOCHS,
                        batch_size=BATCH_SIZE, class_weight=class_weight, verbose=verbose)
    p_te = model.predict(S_te, verbose=0).ravel()

    motion_tr, motion_te = X_tr[:, :len(LIVE_SC)].mean(1), X_te[:, :len(LIVE_SC)].mean(1)
    t_base = best_threshold(motion_tr, y_tr)
    knn = KNeighborsClassifier(n_neighbors=3).fit(S_tr, y_tr)
    svc = svm.SVC(kernel="rbf", class_weight=class_weight).fit(S_tr, y_tr)

    result = {
        "windows": {"train": [n0, n1], "val": [int((y_va == 0).sum()), int((y_va == 1).sum())],
                    "test": [int((y_te == 0).sum()), int((y_te == 1).sum())],
                    "dropped_walking_windows": d_tr + d_va + d_te},
        "pass_threshold_motion": round(threshold, 5),
        "mlp": scores(y_te, p_te >= 0.5),
        "baseline_threshold": scores(y_te, motion_te > t_base),
        "knn_k3": scores(y_te, knn.predict(S_te)),
        "svm_rbf": scores(y_te, svc.predict(S_te)),
    }
    print(f"\n=== {name} ===")
    print(f"windows [idle, pass]  train {result['windows']['train']}  val {result['windows']['val']}"
          f"  test {result['windows']['test']}  (dropped walking windows: {result['windows']['dropped_walking_windows']})")
    for k in ("mlp", "baseline_threshold", "knn_k3", "svm_rbf"):
        r = result[k]
        print(f"  {k:19s} acc {r['accuracy']:.3f}  prec {r['precision']:.3f}  rec {r['recall']:.3f}"
              f"  F1 {r['f1']:.3f}   TP {r['TP']} TN {r['TN']} FP {r['FP']} FN {r['FN']}")
    return result, model, scaler, history, (S_te, y_te)


idle_clips, walk_clips = load_clips("idle"), load_clips("walking")
print(f"clips: idle {len(idle_clips)}, walking {len(walk_clips)} "
      f"(you {min(FRIEND_FIRST, len(walk_clips))}, friend {max(0, len(walk_clips) - FRIEND_FIRST)})")
idle_w = [clip_windows(c) for _, c in idle_clips]
walk_w = [clip_windows(c) for _, c in walk_clips]

# split by clip because the windows overlap
def split(n):
    dev, te = train_test_split(np.arange(n), test_size=0.2, random_state=SEED)
    tr, va = train_test_split(dev, test_size=0.2, random_state=SEED)
    return tr, va, te

idle_split = split(len(idle_clips))
walk_split = split(len(walk_clips))

# A: random split, this is the exported model
res_a, model, scaler, history, (S_te, y_te) = run_experiment(
    "A: random clip split", idle_split, walk_split, idle_w, walk_w, verbose=2)

# B: train on me, test on my friend
you = np.arange(min(FRIEND_FIRST, len(walk_clips)))
friend = np.arange(FRIEND_FIRST, len(walk_clips))
res_b = None
if len(friend):
    y_tr_b, y_va_b = train_test_split(you, test_size=0.2, random_state=SEED)
    res_b, *_ = run_experiment("B: train on you, test on friend",
                               idle_split, (y_tr_b, y_va_b, friend), idle_w, walk_w)

# export
converter = tf.lite.TFLiteConverter.from_keras_model(model)
float_model = converter.convert()
(OUT / "pass_detector_float32.tflite").write_bytes(float_model)

interpreter = tf.lite.Interpreter(model_content=float_model, num_threads=1)
interpreter.allocate_tensors()
inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
n_feat = S_te.shape[1]
assert inp["shape"].tolist() == [1, n_feat], inp
assert out["shape"].tolist() == [1, 1], out
assert inp["dtype"] == out["dtype"] == np.float32
tfl_p = []
for row in S_te:
    interpreter.set_tensor(inp["index"], row.reshape(1, -1))
    interpreter.invoke()
    tfl_p.append(float(interpreter.get_tensor(out["index"])[0, 0]))
tflite_test = scores(y_te, np.array(tfl_p) >= 0.5)
print(f"\nTFLite float32 on test: F1 {tflite_test['f1']:.3f}  acc {tflite_test['accuracy']:.3f}")

# settings for the board
def c_array(name, values, ctype="float"):
    body = ", ".join(f"{v:.8g}f" if ctype == "float" else str(v) for v in values)
    return f"static const {ctype} {name}[{len(values)}] = {{{body}}};"

header = "\n".join([
    "// Generated by tools/train.py -- do not edit by hand.",
    "#pragma once",
    "#include <stdint.h>",
    f"#define PD_N_LIVE_SC {len(LIVE_SC)}",
    f"#define PD_N_FEATURES {n_feat}",
    f"#define PD_WINDOW {WINDOW}",
    f"#define PD_STRIDE {STRIDE}",
    f"#define PD_SMOOTH {SMOOTH}",
    f"#define PD_LOW_BIN_FIRST {LOW_BINS[0]}",
    f"#define PD_LOW_BIN_LAST {LOW_BINS[1]}",
    f"#define PD_HIGH_BIN_FIRST {HIGH_BINS[0]}",
    f"#define PD_HIGH_BIN_LAST {HIGH_BINS[1]}",
    c_array("PD_LIVE_SC", LIVE_SC, "uint8_t"),
    c_array("PD_SCALER_MEAN", scaler.mean_),
    c_array("PD_SCALER_SCALE", scaler.scale_),
    "",
])
(OUT / "pass_detector_config.h").write_text(header)

report = {
    "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
    "tensorflow": tf.__version__, "numpy": np.__version__,
    "clips": {"idle": len(idle_clips), "walking": len(walk_clips)},
    "window_packets": WINDOW, "stride_packets": STRIDE, "smooth_packets": SMOOTH,
    "features": n_feat, "parameters": model.count_params(),
    "experiment_A_random_split": res_a,
    "experiment_B_you_to_friend": res_b,
    "tflite_float32_test": tflite_test,
    "float_model_bytes": len(float_model),
    "float_model_sha256": hashlib.sha256(float_model).hexdigest(),
    "input_shape": [1, n_feat], "output_shape": [1, 1], "boundary_dtype": "float32",
}
(OUT / "training_report.json").write_text(json.dumps(report, indent=2))
(OUT / "history.json").write_text(json.dumps(history.history, indent=2))

helper = Path(__file__).resolve().parent / "tflite_to_cc.py"
old_args = sys.argv
sys.argv = [str(helper), str(OUT / "pass_detector_float32.tflite"), str(OUT / "model_data.cc")]
runpy.run_path(str(helper), run_name="__main__")
sys.argv = old_args
print("Outputs:", OUT)
