"""
plots.py — Tablas y gráficas para el artículo a partir de los CSV de resultados.

Entradas (en results/):
  web_results.csv        descargado desde la app web
  python_results.csv     generado por python/baseline.py
  web_histories.json / python_histories.json   curvas de MSE (opcional)

Salidas:
  results/summary.csv            mediana y rango intercuartílico por dataset e implementación
  results/break_even.csv         punto de quiebre de WebGPU frente a cada baseline
  paper/figs/time_vs_n.(pdf|png) ms por época vs N, un panel por D
  paper/figs/speedup.(pdf|png)   speedup S = T_ref / T_webgpu (subida + entrenamiento)
  paper/figs/convergence.(pdf|png) curvas de MSE para un dataset

Uso:
  py python\\plots.py
  py python\\plots.py --convergence-dataset N100000_D100
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIGS = ROOT / "paper" / "figs"

LABELS = {
    "webgpu": "WebGPU (WGSL, propio)",
    "tfjs-webgpu": "TF.js WebGPU",
    "tfjs-webgl": "TF.js WebGL",
    "tfjs-cpu": "TF.js CPU",
    "python-numpy": "NumPy (CPU)",
    "python-tf-cpu": "TensorFlow (CPU)",
    "python-torch-cpu": "PyTorch (CPU)",
}
STYLE = {"webgpu": dict(lw=2.4, marker="o", zorder=5)}


def load_results():
    frames = [pd.read_csv(f) for f in [RES / "web_results.csv", RES / "python_results.csv"] if f.exists()]
    if not frames:
        raise SystemExit("No hay resultados. Guarda web_results.csv y/o corre baseline.py primero.")
    df = pd.concat(frames, ignore_index=True)
    df["warmup"] = df["warmup"].astype(str).str.lower().isin(["true", "1"])
    df = df[~df["warmup"]].copy()
    df["totalMs"] = df["uploadMs"].fillna(0) + df["trainMs"]
    return df


def summarize(df):
    q = lambda p: (lambda s: s.quantile(p))
    g = df.groupby(["dataset", "n", "d", "impl"])
    out = g.agg(
        reps=("trainMs", "size"),
        msPerEpoch_med=("msPerEpoch", "median"),
        msPerEpoch_q1=("msPerEpoch", q(0.25)),
        msPerEpoch_q3=("msPerEpoch", q(0.75)),
        trainMs_med=("trainMs", "median"),
        uploadMs_med=("uploadMs", "median"),
        compileMs_med=("compileMs", "median"),
        totalMs_med=("totalMs", "median"),
        mse=("mse", "median"),
        r2=("r2", "median"),
        mseRef=("mseRef", "first"),
        thetaMaxDiff=("thetaMaxDiff", "max"),
    ).reset_index().sort_values(["d", "n", "impl"])
    out.to_csv(RES / "summary.csv", index=False)
    return out


def plot_time_vs_n(s):
    ds = sorted(s["d"].unique())
    fig, axes = plt.subplots(1, len(ds), figsize=(4.2 * len(ds), 3.4), squeeze=False, sharey=True)
    for ax, d in zip(axes[0], ds):
        sub = s[s["d"] == d]
        for impl, g in sub.groupby("impl"):
            g = g.sort_values("n")
            ax.errorbar(g["n"], g["msPerEpoch_med"],
                        yerr=[g["msPerEpoch_med"] - g["msPerEpoch_q1"], g["msPerEpoch_q3"] - g["msPerEpoch_med"]],
                        label=LABELS.get(impl, impl), capsize=2, **STYLE.get(impl, dict(lw=1.3, marker=".")))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"D = {d}"); ax.set_xlabel("N (instancias)"); ax.grid(True, which="both", alpha=0.3)
    axes[0][0].set_ylabel("ms por época (mediana)")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"time_vs_n.{ext}", dpi=200)
    plt.close(fig)


def speedup_and_break_even(s):
    web = s[s["impl"] == "webgpu"].set_index(["n", "d"])["totalMs_med"]
    rows = []
    for impl in [i for i in s["impl"].unique() if i != "webgpu"]:
        ref = s[s["impl"] == impl].set_index(["n", "d"])["totalMs_med"]
        both = pd.concat([ref.rename("ref"), web.rename("web")], axis=1).dropna()
        for (n, d), r in both.iterrows():
            rows.append({"baseline": impl, "n": n, "d": d, "T_ref": r["ref"], "T_webgpu": r["web"], "speedup": r["ref"] / r["web"]})
    sp = pd.DataFrame(rows)
    if sp.empty:
        print("Sin pares WebGPU vs. baseline para calcular speedup.")
        return
    sp.to_csv(RES / "speedup.csv", index=False)

    be = []
    for (impl, d), g in sp.groupby(["baseline", "d"]):
        wins = g[g["speedup"] > 1].sort_values("n")
        be.append({"baseline": impl, "d": d, "break_even_n": int(wins["n"].iloc[0]) if len(wins) else "no alcanzado"})
    pd.DataFrame(be).to_csv(RES / "break_even.csv", index=False)

    ds = sorted(sp["d"].unique())
    fig, axes = plt.subplots(1, len(ds), figsize=(4.2 * len(ds), 3.4), squeeze=False, sharey=True)
    for ax, d in zip(axes[0], ds):
        for impl, g in sp[sp["d"] == d].groupby("baseline"):
            g = g.sort_values("n")
            ax.plot(g["n"], g["speedup"], marker="o", lw=1.4, label=LABELS.get(impl, impl))
        ax.axhline(1, color="gray", ls="--", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"D = {d}"); ax.set_xlabel("N (instancias)"); ax.grid(True, which="both", alpha=0.3)
    axes[0][0].set_ylabel("Speedup  S = T_ref / T_webgpu")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"speedup.{ext}", dpi=200)
    plt.close(fig)


def plot_convergence(dataset):
    hist = {}
    for f in [RES / "web_histories.json", RES / "python_histories.json"]:
        if f.exists():
            hist.update(json.loads(f.read_text()))
    curves = {k.split("|")[0]: v for k, v in hist.items() if k.split("|")[1] == dataset}
    if not curves:
        print(f"Sin curvas de MSE para {dataset}; se omite convergence.pdf")
        return
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for impl, pts in curves.items():
        ax.plot([p["epoch"] for p in pts], [p["mse"] for p in pts], label=LABELS.get(impl, impl),
                **({"lw": 2.4} if impl == "webgpu" else {"lw": 1.2, "ls": "--"}))
    ax.set_yscale("log"); ax.set_xlabel("Época"); ax.set_ylabel("MSE")
    ax.set_title(f"Convergencia en {dataset}"); ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"convergence.{ext}", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--convergence-dataset", default=None, help="por defecto, el dataset más grande medido")
    a = p.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    df = load_results()
    s = summarize(df)
    plot_time_vs_n(s)
    speedup_and_break_even(s)
    ds = a.convergence_dataset or s.sort_values(["n", "d"]).iloc[-1]["dataset"]
    plot_convergence(ds)
    print(s[["dataset", "impl", "reps", "msPerEpoch_med", "totalMs_med", "mse", "r2"]].to_string(index=False))
    print(f"\nTablas en {RES}, figuras en {FIGS}")


if __name__ == "__main__":
    main()
