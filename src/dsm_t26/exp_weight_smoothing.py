"""Module 1 experiment: global feature-weight smoothing under four noise modes.

This follows the shared main experiment protocol: Bananas (stationary) and
ConceptDrift_Agrawal, five paired seeds, 5,000/10,000 samples, prequential
test-then-train evaluation, and clean labels for scoring. Only beta varies
between the baseline (0.0) and the proposed weight-smoothing module (0.8).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from river import datasets
from river.datasets import synth
from sklearn.metrics import balanced_accuracy_score

from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from exp_label_noise import corrupt_one_label
from exp_sota_comparison import load_stream_to_numpy, min_max_scale
from metrics import StructuralTracker, predictive_metrics, summarize_over_seeds


BASE_OUTDIR = Path("results_weight_smoothing")
DATASETS = {
    "Bananas_real": datasets.Bananas(),
    "ConceptDrift_Agrawal": synth.ConceptDriftStream(
        stream=synth.Agrawal(seed=1),
        drift_stream=synth.Agrawal(seed=2),
        seed=42,
        position=2500,
        width=1000,
    ),
}
STREAM_LENGTHS = {"Bananas_real": 5000, "ConceptDrift_Agrawal": 10000}
SEEDS = [0, 1, 2, 3, 4]
BETAS = [0.0, 0.8]
CONDITIONS = ("clean", "feature", "label", "combined")
FEATURE_SIGMA = 0.2
LABEL_NOISE_RATE = 0.2
PLOT_DPI = 300


def make_model(n_features: int, n_classes: int, beta: float, seed: int):
    """Instantiate the Safe model, varying only Module 1's beta."""
    return EvolvingNeuroFuzzyUnimSafe(
        n_features=n_features,
        n_classes=n_classes,
        max_rules=5,
        tau_merge=0.62,
        random_state=seed,
        feature_weight_smoothing_beta=beta,
    )


def run_prequential(model: Any, X: np.ndarray, y_clean: np.ndarray,
                    y_train: np.ndarray) -> dict[str, Any]:
    """Evaluate before training on each sample; retain trajectories for plots."""
    n = len(y_clean)
    predictions = np.zeros(n, dtype=int)
    accuracy = np.zeros(n, dtype=float)
    tracker = StructuralTracker(model)
    started = time.perf_counter()

    for t in range(n):
        x_t = X[t:t + 1]
        tracker.before_update(model)
        if t:
            try:
                pred = np.asarray(model.predict(x_t)).ravel()
                predictions[t] = int(pred[0]) if pred.size and np.isfinite(pred[0]) else 0
            except Exception:
                predictions[t] = 0
        accuracy[t] = float(np.mean(predictions[:t + 1] == y_clean[:t + 1]))
        model.partial_fit(x_t, np.asarray([y_train[t]], dtype=int))
        tracker.after_update(model)

    result = {
        **predictive_metrics(y_clean, predictions, start=1),
        "balanced_accuracy": float(balanced_accuracy_score(y_clean[1:], predictions[1:])),
        "accuracy_curve": accuracy,
        "runtime_s": time.perf_counter() - started,
        **tracker.summary(),
    }
    return result


def plot_accuracy_trajectory(dataset: str, condition: str,
                             beta_curves: dict[float, np.ndarray], outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for beta, values in beta_curves.items():
        ax.plot(np.arange(len(values)), values, label=f"beta={beta:g}", linewidth=1.1)
    ax.set_title(f"{dataset} — {condition} noise")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Prequential accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.30)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / f"{dataset}_{condition}_accuracy.png", dpi=PLOT_DPI)
    plt.close(fig)


def plot_condition_summary(df: pd.DataFrame, dataset: str, outdir: Path,
                           betas: list[float]) -> None:
    """Mean ± SD across seeds, matching the group's predictive/structure reporting."""
    part = df[df.dataset == dataset]
    metrics = [("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(12.0, 3.8))
    for ax, (metric, title) in zip(axes, metrics):
        for beta in betas:
            means, errors = [], []
            for condition in CONDITIONS:
                values = part[(part.beta == beta) & (part.condition == condition)][metric]
                means.append(float(values.mean()))
                errors.append(float(values.std(ddof=1)) if len(values) > 1 else 0.0)
            ax.errorbar(range(len(CONDITIONS)), means, yerr=errors, marker="o",
                        capsize=3, label=f"beta={beta:g}")
        ax.set_title(title)
        ax.set_xticks(range(len(CONDITIONS)), CONDITIONS, rotation=25)
        ax.grid(alpha=0.3)
        ax.set_ylim(0.0, 1.0)
    axes[0].legend()
    fig.suptitle(f"{dataset}: weight smoothing across noise conditions (mean ± SD)")
    fig.tight_layout()
    fig.savefig(outdir / f"{dataset}_summary_metrics.png", dpi=PLOT_DPI)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--betas", type=float, nargs="+", default=BETAS)
    parser.add_argument("--feature-sigma", type=float, default=FEATURE_SIGMA)
    parser.add_argument("--label-rate", type=float, default=LABEL_NOISE_RATE)
    parser.add_argument("--n-max", type=int, default=None, help="Shorten streams for a quick run")
    parser.add_argument("--outdir", type=Path, default=BASE_OUTDIR)
    args = parser.parse_args()
    if any(not 0.0 <= beta <= 1.0 for beta in args.betas):
        parser.error("Every beta must be in [0, 1].")
    args.outdir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for dataset_name in args.datasets:
        raw, y, _ = load_stream_to_numpy(
            DATASETS[dataset_name], n_max=args.n_max or STREAM_LENGTHS[dataset_name]
        )
        X, _, _ = min_max_scale(raw)
        n_classes = len(np.unique(y))
        dataset_dir = args.outdir / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)

        for seed in args.seeds:
            # One X-noise matrix and one label-corruption draw are paired across beta.
            Z = np.random.default_rng(seed + 100_000).standard_normal(X.shape)
            X_feature = X + args.feature_sigma * Z
            # Generate symmetric label noise with one continuing RNG stream, as in main.
            label_rng = np.random.default_rng(seed + 200_000)
            y_noisy = np.asarray([
                corrupt_one_label(int(label), n_classes, args.label_rate, label_rng)
                for label in y
            ], dtype=int)
            scenario = {
                "clean": (X, y),
                "feature": (X_feature, y),
                "label": (X, y_noisy),
                "combined": (X_feature, y_noisy),
            }
            for condition, (X_run, y_train) in scenario.items():
                curves: dict[float, np.ndarray] = {}
                for beta in args.betas:
                    result = run_prequential(
                        make_model(X.shape[1], n_classes, beta, seed),
                        X_run, y, y_train,
                    )
                    curves[beta] = result.pop("accuracy_curve")
                    record = {
                        "dataset": dataset_name, "condition": condition, "beta": beta,
                        "seed": seed, "N": len(y),
                        "feature_sigma": args.feature_sigma if condition in ("feature", "combined") else 0.0,
                        "feature_noise_empirical_std": float(np.std(X_run - X)),
                        "feature_fraction_outside_01": float(np.mean((X_run < 0.0) | (X_run > 1.0))),
                        "label_noise_rate": args.label_rate if condition in ("label", "combined") else 0.0,
                        "label_flip_rate_empirical": float(np.mean(y_train != y)),
                        **result,
                    }
                    rows.append(record)
                    print(f"[RESULT] {dataset_name} seed={seed} {condition} beta={beta:g} "
                          f"macro-F1={record['macro_f1']:.3f} "
                          f"balanced-acc={record['balanced_accuracy']:.3f} "
                          f"w-L1={record['w_l1_mean']:.4f}")
                if seed == args.seeds[0]:
                    plot_accuracy_trajectory(dataset_name, condition, curves, dataset_dir)

    df = pd.DataFrame(rows)
    df.to_csv(args.outdir / "raw_results.csv", index=False)
    summarize_over_seeds(
        df,
        metrics=["acc", "macro_f1", "balanced_accuracy", "w_l1_mean", "w_rule_corr",
                 "rules_final", "rules_created", "rules_removed", "churn_per_1000",
                 "ms_per_sample", "runtime_s"],
        group=("dataset", "condition", "beta"),
    ).to_csv(args.outdir / "summary_mean_std.csv", index=False)
    for dataset_name in args.datasets:
        plot_condition_summary(df, dataset_name, args.outdir, args.betas)
    print(f"\nResults saved under: {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
