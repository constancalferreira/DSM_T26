"""
Additive Gaussian FEATURE-noise experiment

Datasets:
- Bananas_real
- CreditCard_real
- ConceptDrift_Agrawal
- Agrawal_synth

Protocol:
- Prequential test-then-train
- Min-max scaling of the clean stream to [0, 1]
- Additive Gaussian noise AFTER scaling, with NO clipping:
      x_noisy[t, j] = x[t, j] + sigma * z[t, j],   z[t, j] ~ N(0, 1)
- One noise matrix Z is drawn per (dataset, seed) and REUSED for every sigma,
  so differences between noise levels come only from the noise magnitude.
- Labels are clean (label noise is handled in exp_label_noise.py).

Noise levels:
- sigma in {0.0, 0.1, 0.2, 0.4}
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from exp_sota_comparison import load_stream_to_numpy, min_max_scale

from exp_label_noise import (
    DATASETS,
    STREAM_LENGTHS,
    instantiate_models,
    prequential_nf,
    prequential_efs,
)


BASE_OUTDIR = Path("results_feature_noise")

SIGMAS = [0.0, 0.1, 0.2, 0.4]
SEEDS = [42]
PLOT_DPI = 300


def draw_feature_noise(shape: tuple, seed: int) -> np.ndarray:
    """Standard-normal noise matrix Z (n_samples x n_features), one per seed."""
    return np.random.default_rng(seed).standard_normal(size=shape)


def add_gaussian_feature_noise(X_scaled: np.ndarray, Z: np.ndarray, sigma: float) -> np.ndarray:
    """x_noisy = x + sigma * z, with no clipping back to [0, 1]."""
    if sigma == 0.0:
        return X_scaled.copy()
    return X_scaled + sigma * Z


def noise_sanity_check(X_clean: np.ndarray, X_noisy: np.ndarray) -> Dict[str, float]:
    """Check that the injected noise matches the intended level."""
    diff = X_noisy - X_clean
    return {
        "empirical_std": float(diff.std()),
        "frac_out_of_unit": float(np.mean((X_noisy < 0.0) | (X_noisy > 1.0))),
    }


def print_clean_vs_noisy(X_clean: np.ndarray, X_noisy: np.ndarray, n_rows: int = 3, n_cols: int = 4):
    """Print a few samples side by side to confirm the model really sees noisy values."""
    k = min(n_cols, X_clean.shape[1])
    for t in range(min(n_rows, len(X_clean))):
        c = ", ".join(f"{v:.3f}" for v in X_clean[t, :k])
        n = ", ".join(f"{v:.3f}" for v in X_noisy[t, :k])
        print(f"     x[{t}] clean=[{c}]  noisy=[{n}]")
    print(f"     identical to clean: {np.array_equal(X_clean, X_noisy)}")


def plot_clean_vs_noisy(dataset_name: str, X_clean: np.ndarray, X_noisy: np.ndarray,
                        y: np.ndarray, sigma: float, outdir: Path, n_points: int = 2000):
    """Scatter of the first two features, clean vs noisy (figure for the report)."""
    if X_clean.shape[1] < 2:
        return
    m = min(n_points, len(X_clean))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), sharex=True, sharey=True)
    for ax, X, title in [(axes[0], X_clean, "clean (min-max scaled)"),
                         (axes[1], X_noisy, f"noisy, sigma={sigma}")]:
        ax.scatter(X[:m, 0], X[:m, 1], c=y[:m], s=4, cmap="coolwarm", alpha=0.6)
        ax.set_title(title)
        ax.set_xlabel("feature 0")
        ax.axhline(0, color="gray", lw=0.5); ax.axhline(1, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5); ax.axvline(1, color="gray", lw=0.5)
    axes[0].set_ylabel("feature 1")
    fig.suptitle(dataset_name)
    fig.tight_layout()
    fig.savefig(outdir / f"{dataset_name}_clean_vs_noisy_s{int(sigma * 100):02d}.png", dpi=PLOT_DPI)
    plt.close(fig)


def plot_accuracy(dataset_name: str, sigma: float, curves: Dict[str, np.ndarray], outdir: Path):
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for model_name, acc in curves.items():
        ax.plot(np.arange(len(acc)), acc, label=model_name, linewidth=1.1)
    ax.set_title(f"{dataset_name} - Gaussian feature noise sigma={sigma}")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Prequential accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.30)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(outdir / f"{dataset_name}_feature_noise_s{int(sigma * 100):02d}.png", dpi=PLOT_DPI)
    plt.close(fig)


def build_summary(rows: List[Dict[str, Any]], outpath: Path):
    """LaTeX table aggregated over seeds (mean +- std), plus delta-acc vs sigma = 0."""
    agg: Dict[tuple, Dict[str, list]] = {}
    for r in rows:
        d = agg.setdefault((r["dataset"], r["model"], r["sigma"]), {"acc_mean": [], "acc_final": [], "rules": []})
        d["acc_mean"].append(r["acc_mean"])
        d["acc_final"].append(r["acc_final"])
        d["rules"].append(r["n_rules_final"])

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Online additive Gaussian feature-noise comparison (prequential accuracy, mean $\pm$ std over seeds).}",
        r"\begin{tabular}{lllcccc}",
        r"\toprule",
        r"Dataset & Model & $\sigma$ & Acc$_{mean}$ & $\Delta$Acc & Acc$_{final}$ & Rules \\",
        r"\midrule",
    ]
    for (ds, model, sigma), d in agg.items():
        m, s = np.mean(d["acc_mean"]), np.std(d["acc_mean"])
        clean = agg.get((ds, model, 0.0))
        delta = (np.mean(clean["acc_mean"]) - m) if clean else float("nan")
        ds_tex, model_tex = ds.replace("_", "\\_"), model.replace("_", "\\_")
        lines.append(
            f"{ds_tex} & {model_tex} & {sigma:.1f} & "
            f"{m:.3f} $\\pm$ {s:.3f} & {delta:+.3f} & {np.mean(d['acc_final']):.3f} & "
            f"{np.mean(d['rules']):.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    outpath.write_text("\n".join(lines), encoding="utf-8")


def save_csv(rows: List[Dict[str, Any]], outpath: Path):
    cols = ["dataset", "model", "sigma", "seed", "N", "acc_mean", "acc_final",
            "n_rules_final", "time_s", "noise_std_emp", "frac_out_of_unit"]
    with open(outpath, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--sigmas", type=float, nargs="+", default=SIGMAS)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()))
    parser.add_argument("--models", nargs="+", default=None, help="subset of model names (default: all)")
    parser.add_argument("--n-max", type=int, default=None, help="override stream length (for quick tests)")
    parser.add_argument("--outdir", type=Path, default=BASE_OUTDIR)
    args = parser.parse_args()

    if 0.0 not in args.sigmas:
        args.sigmas = [0.0] + list(args.sigmas)
    args.outdir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for dataset_name in args.datasets:
        print(f"\n=== DATASET: {dataset_name} ===")
        n_max = args.n_max or STREAM_LENGTHS[dataset_name]
        X_raw, y, _ = load_stream_to_numpy(DATASETS[dataset_name], n_max=n_max)
        X_clean, _, _ = min_max_scale(X_raw)
        n_samples, n_features = X_clean.shape
        n_classes = len(np.unique(y))

        dataset_dir = args.outdir / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)

        for seed in args.seeds:
            Z = draw_feature_noise(X_clean.shape, seed)  # same Z for every sigma

            for sigma in args.sigmas:
                X_noisy = add_gaussian_feature_noise(X_clean, Z, sigma)
                check = noise_sanity_check(X_clean, X_noisy)
                print(f"\n  -- seed={seed} sigma={sigma}  "
                      f"(empirical noise std={check['empirical_std']:.4f}, "
                      f"out of [0,1]={check['frac_out_of_unit']:.1%})")
                print_clean_vs_noisy(X_clean, X_noisy)
                if seed == args.seeds[0] and sigma > 0.0:
                    plot_clean_vs_noisy(dataset_name, X_clean, X_noisy, y, sigma, dataset_dir)

                curves: Dict[str, np.ndarray] = {}
                models = instantiate_models(n_features, n_classes)
                if args.models:
                    models = {k: v for k, v in models.items() if k in args.models}

                for model_name, model in models.items():
                    desc = f"{model_name} ({dataset_name}, sigma={sigma}, seed={seed})"
                    started = time.time()
                    loop = prequential_nf if model_name.startswith("ENF_Unim") else prequential_efs
                    result = loop(model, X_noisy, y, 0.0, seed, desc)  # label noise = 0
                    elapsed = time.time() - started

                    acc = result["accuracy"]
                    curves[model_name] = acc
                    rows.append({
                        "dataset": dataset_name, "model": model_name, "sigma": sigma,
                        "seed": seed, "N": n_samples,
                        "acc_mean": float(acc.mean()), "acc_final": float(acc[-1]),
                        "n_rules_final": int(result["n_rules_final"]),
                        "time_s": round(elapsed, 3),
                        "noise_std_emp": round(check["empirical_std"], 5),
                        "frac_out_of_unit": round(check["frac_out_of_unit"], 5),
                    })
                    print(f"[RESULT] {desc} Acc_mean={acc.mean():.4f} Acc_final={acc[-1]:.4f} "
                          f"rules={result['n_rules_final']}")

                if seed == args.seeds[0]:
                    plot_accuracy(dataset_name, sigma, curves, dataset_dir)

    save_csv(rows, args.outdir / "feature_noise_results.csv")
    build_summary(rows, args.outdir / "feature_noise_summary.tex")
    print(f"\nResults saved under: {args.outdir}")


if __name__ == "__main__":
    main()
