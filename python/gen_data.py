"""
gen_data.py — Genera los datasets X, y para el proyecto de regresión lineal en WebGPU.

Modelo sintético:  y = X·w_real + b_real + ruido

Por cada combinación (N, D) crea una carpeta data/N{N}_D{D}/ con:
  X.bin      float32, row-major, forma N x (D+1)  (última columna = 1, el sesgo)
  y.bin      float32, forma N
  meta.json  N, D, semilla, w/b reales y la solución exacta (theta_ref, mse_ref)

Los mismos archivos los leen el navegador (WebGPU y TF.js) y los scripts de Python,
así todas las implementaciones entrenan con datos idénticos.

Uso:
  python gen_data.py                 # rejilla completa
  python gen_data.py --quick         # solo datasets pequeños, para probar
  python gen_data.py --california    # agrega California Housing (dataset real)
  python gen_data.py --max-n 100000  # sin los datasets de 10^6 filas (versión web pública)
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEED = 42
NOISE_STD = 0.1


def standardize(X):
    """Media 0 y desviación 1 por columna. Sin esto el descenso de gradiente converge mal."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def save_dataset(out_dir, X, y, extra_meta):
    """Agrega la columna de sesgo, calcula la solución exacta y guarda en binario."""
    N, D = X.shape
    Xb = np.hstack([X, np.ones((N, 1))]).astype(np.float32)  # columna de unos = sesgo
    y = y.astype(np.float32)

    # Solución exacta en float64: referencia de "verdad" para medir precisión
    theta_ref, *_ = np.linalg.lstsq(Xb.astype(np.float64), y.astype(np.float64), rcond=None)
    resid = Xb.astype(np.float64) @ theta_ref - y
    mse_ref = float(np.mean(resid ** 2))

    out_dir.mkdir(parents=True, exist_ok=True)
    Xb.tofile(out_dir / "X.bin")  # float32 little-endian, igual que Float32Array en JS
    y.tofile(out_dir / "y.bin")
    meta = {
        "N": N,
        "D": D,
        "cols": D + 1,
        "bias_column": "last",
        "dtype": "float32",
        "layout": "row-major",
        "theta_ref": theta_ref.tolist(),
        "mse_ref": mse_ref,
        **extra_meta,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    size_mb = (Xb.nbytes + y.nbytes) / 1e6
    print(f"{out_dir.name:>16}  {size_mb:8.1f} MB   mse_ref={mse_ref:.5f}")


def make_synthetic(N, D, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D))
    w_real = rng.uniform(-1.0, 1.0, D)
    b_real = rng.uniform(-1.0, 1.0)
    y = X @ w_real + b_real + rng.normal(0.0, NOISE_STD, N)
    X = standardize(X)
    return X, y, {"source": "synthetic", "seed": seed, "noise_std": NOISE_STD,
                  "w_real": w_real.tolist(), "b_real": float(b_real)}


def make_california():
    from sklearn.datasets import fetch_california_housing  # requiere scikit-learn e internet
    data = fetch_california_housing()
    X = standardize(data.data)
    return X, data.target, {"source": "california_housing"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    p.add_argument("--quick", action="store_true", help="solo N=1e3 y 1e4")
    p.add_argument("--california", action="store_true", help="agregar dataset real")
    p.add_argument("--max-n", type=int, default=None,
                   help="omitir datasets con más filas (p. ej. 100000 para la versión web pública)")
    args = p.parse_args()

    Ns = [1_000, 10_000] if args.quick else [1_000, 10_000, 100_000, 1_000_000]
    if args.max_n:
        Ns = [n for n in Ns if n <= args.max_n]
    Ds = [2, 10, 100]
    out = Path(args.out)

    for N in Ns:
        for D in Ds:
            X, y, meta = make_synthetic(N, D, SEED)
            save_dataset(out / f"N{N}_D{D}", X, y, meta)

    if args.california:
        X, y, meta = make_california()
        save_dataset(out / "california", X, y, meta)


if __name__ == "__main__":
    main()
