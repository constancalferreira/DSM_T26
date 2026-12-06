"""
Additive Gaussian FEATURE-noise experiment and runs the unified 4-mode noise experiment - csv + curves only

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
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from exp_sota_comparison import load_stream_to_numpy, min_max_scale
from metrics import add_relative_metrics, summarize_over_seeds
from modules_config import get_result_model_name, get_combo_tag

from exp_label_noise import (
    DATASETS,
    STREAM_LENGTHS,
    instantiate_models,
    prequential_nf,
    prequential_efs,
)


BASE_OUTDIR = Path("results_feature_noise")

SIGMAS = [0.2]
SEEDS = [0, 1, 2, 3, 4]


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


# def print_clean_vs_noisy(X_clean: np.ndarray, X_noisy: np.ndarray, n_rows: int = 3, n_cols: int = 4):
    """Print a few samples side by side to confirm the model really sees noisy values."""
    k = min(n_cols, X_clean.shape[1])
    for t in range(min(n_rows, len(X_clean))):
        c = ", ".join(f"{v:.3f}" for v in X_clean[t, :k])
        n = ", ".join(f"{v:.3f}" for v in X_noisy[t, :k])
        print(f"     x[{t}] clean=[{c}]  noisy=[{n}]")
    print(f"     identical to clean: {np.array_equal(X_clean, X_noisy)}")


# def plot_clean_vs_noisy(dataset_name: str, X_clean: np.ndarray, X_noisy: np.ndarray,
                        # y: np.ndarray, sigma: float, outdir: Path, n_points: int = 2000):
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


# def plot_accuracy(dataset_name: str, noise_mode: str, sigma: float, label_rate: float, curves: Dict[str, np.ndarray], outdir: Path):
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for model_name, acc in curves.items():
        ax.plot(np.arange(len(acc)), acc, label=model_name, linewidth=1.1)
    ax.set_title(f"{dataset_name} - Mode={noise_mode}, sigma={sigma}, label_rate= {label_rate}")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Prequential accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.30)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(outdir / f"{dataset_name}_{noise_mode}_s{int(sigma * 100):02d}_l{int(float(label_rate * 100)):02d}.png", dpi=PLOT_DPI)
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
    cols = ["dataset", "model", "combo",
            "feature_weight_smoothing_beta", "confidence_shrinkage",
            "hysteresis_threshold", "hysteresis_k",
            "weighted_novelty", "local_refresh_eta",
            "noise_mode", "sigma", "label_rate", "seed", "N",
            "acc_mean", "acc_final", "n_rules_final", "time_s",
            "noise_std_emp", "frac_out_of_unit", "acc", "macro_f1",
            "rules_created", "rules_removed", "churn_per_1000",
            "w_l1_mean", "w_rule_corr", "ms_per_sample"]
    with open(outpath, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")

KEY_COLS = ["dataset", "combo", "model", "noise_mode", "sigma", "label_rate", "seed"]
CLEAN_CSV_COLS = ["dataset", "combo", "model", "noise_mode", "sigma", "label_rate",
    "seed", "N", "acc_mean", "acc_final", "acc", "macro_f1", "rules_final", "rules_created",
    "rules_removed", "churn_per_1000", "w_l1_mean", "w_rule_corr", "ms_per_sample",
    "time_s", "noise_std_emp", "frac_out_of_unit", "feature_weight_smoothing_beta",
    "confidence_shrinkage", "hysteresis_threshold", "hysteresis_k", "weighted_novelty",
    "local_refresh_eta",
]

def upsert_results_csv(new_rows: List[Dict[str, Any]], outpath: Path) -> pd.DataFrame:
    """Append new rows to outpath if it exists, deduplicating by run key."""
    new_df = pd.DataFrame(new_rows)
    if new_df.empty:
        return pd.DataFrame()

    # Normalize rules_final / n_rules_final into a single clear column
    if "rules_final" not in new_df.columns and "n_rules_final" in new_df.columns:
        new_df["rules_final"] = new_df["n_rules_final"]

    if outpath.exists():
        existing_df = pd.read_csv(outpath)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    available_keys = [c for c in KEY_COLS if c in combined.columns]
    if available_keys:
        combined = combined.drop_duplicates(subset=available_keys, keep="last")

    ordered_cols = [c for c in CLEAN_CSV_COLS if c in combined.columns] + [
        c for c in combined.columns if c not in CLEAN_CSV_COLS
    ]
    combined = combined[ordered_cols].sort_values(
        by=[c for c in ["combo", "dataset", "model", "noise_mode", "seed"] if c in ordered_cols]
    ).reset_index(drop=True)

    combined.to_csv(outpath, index=False)
    return combined

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--sigmas", type=float, nargs="+", default=SIGMAS)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()))
    parser.add_argument("--models", nargs="+", default=None, help="subset of model names (default: all)")
    parser.add_argument("--n-max", type=int, default=None, help="override stream length (for quick tests)")
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--noise-mode", choices=["clean", "feature", "label", "both"], default="clean", help="clean: no feature or label noise; feature: add Gaussian noise to X; label: flip training labels; both: apply both")
    parser.add_argument("--label-rate", type=float, default=0.20, help="Symmetric label-noise rate used in 'label' and 'both' modes (default: 0.20)")
    # Module flags
    parser.add_argument("--beta", type=float, default=0.0, help="Module 1 weight smoothing beta (0 = off; e.g. 0.8)")
    parser.add_argument("--module4", choices=["on", "off"], default="off", help="enable or disable Module 4 weighted novelty distances for ENF_Unim_Safe")
    parser.add_argument("--hysteresis-threshold", type=float, default=0.0)
    parser.add_argument("--hysteresis-k", type=int, default=1, help="Hysteresis consecutive steps k (1 = off; e.g. 2)")
    parser.add_argument("--confidence-shrinkage",action="store_true",help="enable Module 2 confidence shrinkage for ENF_Unim_Safe")
    parser.add_argument("--local-refresh-eta", type=float, default=0.0, help="Module 5 local-weight refresh rate for ENF_Unim_Safe (0 = off; proposal value: 0.2)")
    args = parser.parse_args()

    if args.module4 == "on" and args.models and "ENF_Unim_Safe" not in args.models:
            parser.error("--module4 on requires ENF_Unim_Safe in --models.")

    
    # args.outdir = args.outdir or (
        #BASE_OUTDIR.with_name(f"{BASE_OUTDIR.name}_m2")
        #if args.confidence_shrinkage
        #else BASE_OUTDIR
    #)

    sigmas_to_run = [0.0] if args.noise_mode in ("clean", "label") else list(args.sigmas)
    combo_tag = get_combo_tag(
        beta=args.beta,
        confidence_shrinkage=args.confidence_shrinkage,
        hysteresis_threshold=args.hysteresis_threshold,
        hysteresis_k=args.hysteresis_k,
        weighted_novelty=(args.module4 == "on"),
        local_refresh_eta=args.local_refresh_eta,
    )
    
    args.outdir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    confidence_history_rows: List[Dict[str, Any]] = []

    for dataset_name in args.datasets:
        print(f"\n=== DATASET: {dataset_name} (combo={combo_tag}, mode={args.noise_mode}) ===")
        n_max = args.n_max or STREAM_LENGTHS[dataset_name]
        X_raw, y, _ = load_stream_to_numpy(DATASETS[dataset_name], n_max=n_max)
        X_clean, _, _ = min_max_scale(X_raw)
        n_samples, n_features = X_clean.shape
        n_classes = len(np.unique(y))

        curves_dir = args.outdir / dataset_name
        curves_dir.mkdir(parents=True, exist_ok=True)

        for seed in args.seeds:
            Z = draw_feature_noise(X_clean.shape, seed)  # same Z for every sigma

            for sigma in sigmas_to_run:
                if args.noise_mode == "clean":
                    X_noisy = X_clean.copy()
                    eff_label_rate = 0.0
                    eff_sigma = 0.0
                elif args.noise_mode == "feature":
                    X_noisy = add_gaussian_feature_noise(X_clean, Z, sigma)
                    eff_label_rate = 0.0
                    eff_sigma = sigma
                elif args.noise_mode == "label":
                    X_noisy = X_clean.copy()
                    eff_label_rate = float(args.label_rate)
                    eff_sigma = 0.0
                else:  # "both"
                    X_noisy = add_gaussian_feature_noise(X_clean, Z, sigma)
                    eff_label_rate = float(args.label_rate)
                    eff_sigma = sigma

                
                if args.noise_mode in ("feature", "both"):
                    check = noise_sanity_check(X_clean, X_noisy)
                    # print(f"\n  -- mode={args.noise_mode} seed={seed} sigma={eff_sigma} label_rate={eff_label_rate:.2f}  "
                          # f"(empirical noise std={check['empirical_std']:.4f}, "
                          # f"out of [0,1]={check['frac_out_of_unit']:.1%})")
                    # print_clean_vs_noisy(X_clean, X_noisy)
                    # if seed == args.seeds[0] and eff_sigma > 0.0:
                        # plot_clean_vs_noisy(dataset_name, X_clean, X_noisy, y, eff_sigma, dataset_dir)
                else:
                    check = {"empirical_std": 0.0, "frac_out_of_unit": 0.0}
                    # print(f"\n  -- mode={args.noise_mode} seed={seed} sigma={eff_sigma} label_rate={eff_label_rate:.2f}")

                models = instantiate_models(
                    n_features,
                    n_classes,
                    hysteresis_threshold=args.hysteresis_threshold,
                    hysteresis_k=args.hysteresis_k,
                    weighted_novelty=args.module4 == "on",
                    confidence_shrinkage=args.confidence_shrinkage,
                    local_refresh_eta=args.local_refresh_eta,
                    feature_weight_smoothing_beta=args.beta,
                )
                if args.models:
                    models = {k: v for k, v in models.items() if k in args.models}

                for model_name, model in models.items():
                    is_safe = model_name == "ENF_Unim_Safe"
                    result_model_name = get_result_model_name(model_name, combo_tag)
                    desc = (
                        f"{result_model_name} ({dataset_name}, combo={combo_tag}, "
                        f"mode={args.noise_mode}, sigma={eff_sigma}, lbl={eff_label_rate:.2f}, seed={seed})"
                    )
                    started = time.time()
                    loop = prequential_nf if model_name.startswith("ENF_Unim") else prequential_efs
                    result = loop(model, X_noisy, y, eff_label_rate, seed, desc)
                    elapsed = time.time() - started

                    acc = np.asarray(result["accuracy"], dtype=float)
                    np.savez_compressed(
                        curves_dir / f"{combo_tag}__{result_model_name}__{args.noise_mode}__seed{seed}.npz",
                        accuracy=acc,
                    )
                    
                    extra_metrics = {
                        k: v
                        for k, v in result.items()
                        if k not in ("accuracy", "y_pred", "n_rules_time", "n_rules_final", "pred_fallbacks")
                    }

                    rows.append({
                        "dataset": dataset_name,
                        "model": result_model_name,
                        "combo": combo_tag if is_safe else "baseline",
                        "feature_weight_smoothing_beta": args.beta if is_safe else 0.0,
                        "confidence_shrinkage": bool(is_safe and args.confidence_shrinkage),
                        "hysteresis_threshold": args.hysteresis_threshold,
                        "hysteresis_k": args.hysteresis_k,
                        "weighted_novelty": bool(is_safe and args.module4 == "on"),
                        "local_refresh_eta": args.local_refresh_eta if is_safe else 0.0,                        
                        "noise_mode": args.noise_mode,
                        "noise_type": args.noise_mode,
                        "sigma": eff_sigma,
                        "noise_level": eff_sigma if args.noise_mode in ("feature", "both") else eff_label_rate,
                        "label_rate": eff_label_rate if args.noise_mode in ("label", "both") else 0.0,
                        "seed": seed,
                        "N": n_samples,
                        "acc_mean": float(acc.mean()),
                        "acc_final": float(acc[-1]),
                        "n_rules_final": int(result["n_rules_final"]),
                        "time_s": round(elapsed, 3),
                        "noise_std_emp": round(check["empirical_std"], 5),
                        "frac_out_of_unit": round(check["frac_out_of_unit"], 5),
                        **extra_metrics,
                    })

                    if is_safe and args.confidence_shrinkage:
                        confidence_history_rows.extend(
                            {
                                "dataset": dataset_name,
                                "model": result_model_name,
                                "noise_mode": args.noise_mode,
                                "sigma": sigma,
                                "label_rate": eff_label_rate,
                                "seed": seed,
                                **diagnostics,
                            }
                            for diagnostics in model.sep_buffer.confidence_history
                        )
                    print(f"[RESULT] {desc} Acc_mean={acc.mean():.4f} Acc_final={acc[-1]:.4f} "
                          f"rules={result['n_rules_final']}")

    build_summary(rows, args.outdir / "feature_noise_summary.tex")

    if rows:
        raw_path = args.outdir / "raw_results.csv"
        df = upsert_results_csv(rows, raw_path)
        df_rel = add_relative_metrics(df)
        df_rel.to_csv(raw_path, index=False)

        summarize_over_seeds(df_rel, group=("dataset", "combo", "noise_mode", "sigma", "label_rate", "model"),).to_csv(args.outdir / "summary_mean_std.csv", index=False)

    if confidence_history_rows:
        history_path = args.outdir / "confidence_history.csv"
        hist_new = pd.DataFrame(confidence_history_rows)
        if history_path.exists():
            hist_all = pd.concat([pd.read_csv(history_path), hist_new], ignore_index=True)
            hist_keys = [c for c in ["dataset", "combo", "model", "noise_mode", "sigma", "label_rate", "seed", "sample_step"] if c in hist_all.columns]
            if hist_keys:
                hist_all = hist_all.drop_duplicates(subset=hist_keys, keep="last")
        else:
            hist_all = hist_new
        hist_all.to_csv(history_path, index=False)

    print(f"\nResults updated under: {args.outdir}")

if __name__ == "__main__":
    main()
