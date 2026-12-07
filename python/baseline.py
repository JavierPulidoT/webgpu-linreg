"""
baseline.py — Baseline 2: el mismo descenso de gradiente en Python (misma máquina).

Implementaciones:
  numpy  -> NumPy (CPU)
  tf     -> TensorFlow (CPU en Windows: sin GPU NVIDIA no hay CUDA)
  torch  -> PyTorch (CPU)

Mismos datos (data/), mismo alpha, mismas épocas, theta inicial = 0, float32.
Escribe results/python_results.csv (mismas columnas que la app web) y
results/python_histories.json (curvas de MSE).

Uso:
  py python\\baseline.py                        # todos los datasets en data/
  py python\\baseline.py --datasets N1000_D10   # uno solo
  py python\\baseline.py --impl numpy torch --epochs 200 --repeats 3
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np

COLUMNS = ["impl", "dataset", "n", "d", "epochs", "alpha", "rep", "warmup", "workgroupSize", "layout",
           "epochsPerSubmit", "initMs", "compileMs", "uploadMs", "trainMs", "msPerEpoch", "gpuMs",
           "readbackMs", "mse", "r2", "mseRef", "thetaMaxDiff"]


def now():
    return time.perf_counter() * 1000.0


def load(data_dir, name):
    meta = json.loads((data_dir / name / "meta.json").read_text())
    n, c = meta["N"], meta["cols"]
    X = np.fromfile(data_dir / name / "X.bin", dtype=np.float32).reshape(n, c)
    y = np.fromfile(data_dir / name / "y.bin", dtype=np.float32)
    return meta, X, y


def evaluate(X, y, theta):
    pred = X.astype(np.float64) @ np.asarray(theta, dtype=np.float64)
    sse = float(np.sum((pred - y) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return sse / len(y), 1.0 - sse / sst


# ---------------- Implementaciones ----------------
# Cada una devuelve: theta, history, compile_ms, upload_ms, train_ms, readback_ms

def run_numpy(X, y, epochs, alpha, log_every):
    n, c = X.shape
    scale = np.float32(alpha / n)
    theta = np.zeros(c, dtype=np.float32)
    hist = []
    t0 = now()
    for e in range(epochs):
        r = X @ theta - y
        if e % log_every == 0:
            hist.append((e, float(np.mean(r * r))))
        theta -= scale * (X.T @ r)
    r = X @ theta - y
    hist.append((epochs, float(np.mean(r * r))))
    return theta, hist, 0.0, 0.0, now() - t0, 0.0


def run_tf(X, y, epochs, alpha, log_every):
    import tensorflow as tf
    n, c = X.shape
    u0 = now()
    Xt = tf.constant(X)
    yt = tf.constant(y.reshape(n, 1))
    upload = now() - u0
    theta = tf.Variable(tf.zeros((c, 1), dtype=tf.float32))
    scale = tf.constant(alpha / n, dtype=tf.float32)

    @tf.function
    def step(log):  # log es un bool de Python: TF traza dos grafos (con y sin MSE)
        r = tf.matmul(Xt, theta) - yt
        theta.assign_sub(scale * tf.matmul(Xt, r, transpose_a=True))
        if log:
            return tf.reduce_mean(tf.square(r))
        return tf.constant(0.0)

    @tf.function
    def final_mse():
        r = tf.matmul(Xt, theta) - yt
        return tf.reduce_mean(tf.square(r))

    c0 = now()
    step(True).numpy()      # trazado y compilación de los grafos
    step(False).numpy()
    final_mse().numpy()
    compile_ms = now() - c0
    theta.assign(tf.zeros((c, 1), dtype=tf.float32))

    hist_t = []
    t0 = now()
    for e in range(epochs):
        log = e % log_every == 0
        m = step(log)
        if log:
            hist_t.append((e, m))
    hist_t.append((epochs, final_mse()))
    th = theta.numpy().ravel()
    train_ms = now() - t0
    r0 = now()
    hist = [(e, float(m.numpy())) for e, m in hist_t]
    return th, hist, compile_ms, upload, train_ms, now() - r0


def run_torch(X, y, epochs, alpha, log_every):
    import torch
    n, c = X.shape
    u0 = now()
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    upload = now() - u0
    theta = torch.zeros(c, dtype=torch.float32)
    scale = alpha / n
    hist = []
    t0 = now()
    with torch.no_grad():
        for e in range(epochs):
            r = Xt @ theta - yt
            if e % log_every == 0:
                hist.append((e, float(torch.mean(r * r))))
            theta -= scale * (Xt.T @ r)
        r = Xt @ theta - yt
        hist.append((epochs, float(torch.mean(r * r))))
    return theta.numpy(), hist, 0.0, upload, now() - t0, 0.0


IMPLS = {"numpy": ("python-numpy", run_numpy), "tf": ("python-tf-cpu", run_tf), "torch": ("python-torch-cpu", run_torch)}


def main():
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(root / "data"))
    p.add_argument("--datasets", nargs="*", help="por defecto, todos los de data/")
    p.add_argument("--impl", nargs="*", default=["numpy", "tf", "torch"], choices=list(IMPLS))
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3, help="repeticiones medidas (+1 de calentamiento)")
    p.add_argument("--out", default=str(root / "results"))
    a = p.parse_args()

    data_dir = Path(a.data)
    names = a.datasets or sorted(d.name for d in data_dir.iterdir() if (d / "meta.json").exists())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, histories = [], {}

    for name in names:
        meta, X, y = load(data_dir, name)
        for key in a.impl:
            label, fn = IMPLS[key]
            for rep in range(a.repeats + 1):
                theta, hist, comp, up, train, rb = fn(X, y, a.epochs, a.alpha, a.log_every)
                mse, r2 = evaluate(X, y, theta)
                diff = float(np.max(np.abs(np.asarray(theta, dtype=np.float64) - np.asarray(meta["theta_ref"]))))
                rows.append({
                    "impl": label, "dataset": name, "n": meta["N"], "d": meta["D"], "epochs": a.epochs,
                    "alpha": a.alpha, "rep": rep, "warmup": rep == 0, "workgroupSize": "", "layout": "row",
                    "epochsPerSubmit": "", "initMs": 0, "compileMs": round(comp, 4), "uploadMs": round(up, 4),
                    "trainMs": round(train, 4), "msPerEpoch": round(train / a.epochs, 6), "gpuMs": "",
                    "readbackMs": round(rb, 4), "mse": mse, "r2": r2, "mseRef": meta["mse_ref"], "thetaMaxDiff": diff,
                })
                histories[f"{label}|{name}"] = [{"epoch": e, "mse": m} for e, m in hist]
                tag = "calentamiento" if rep == 0 else f"rep {rep}"
                print(f"{name:>14}  {label:<17} {tag:<13} {train / a.epochs:9.4f} ms/época   mse={mse:.5f}")

    with open(out / "python_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (out / "python_histories.json").write_text(json.dumps(histories, indent=1))
    print(f"\nGuardado en {out / 'python_results.csv'} y python_histories.json")


if __name__ == "__main__":
    main()
