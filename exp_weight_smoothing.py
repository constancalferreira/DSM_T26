"""Evaluate EMA smoothing of global feature weights under feature/label noise.

Conditions: clean, Gaussian feature noise, symmetric label noise, and both.
The paired comparison is beta=0 (baseline) versus beta=0.8 (proposed module).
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
from sklearn.metrics import balanced_accuracy_score, f1_score

from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from exp_sota_comparison import load_stream_to_numpy, min_max_scale
from exp_label_noise import corrupt_one_label
from metrics import StructuralTracker


BASE_OUTDIR = Path("results_weight_smoothing")
DATASET_LENGTHS = {"Bananas_real": 5000, "ConceptDrift_Agrawal": 10000}
SEEDS = [0, 1, 2, 3, 4]
BETAS = [0.0, 0.8]
FEATURE_SIGMA = 0.2
LABEL_NOISE_RATE = 0.2
CONDITIONS = ("clean", "feature", "label", "combined")


def make_dataset(name: str):
    if name == "Bananas_real":
        return datasets.Bananas()
    if name == "ConceptDrift_Agrawal":
        return synth.ConceptDriftStream(
            stream=synth.Agrawal(seed=1),
            drift_stream=synth.Agrawal(seed=2),
            seed=42,
            position=2500,
            width=1000,
        )
    raise ValueError(f"Unsupported dataset: {name}")


def instantiate_model(n_features: int, n_classes: int, beta: float, seed: int):
    return EvolvingNeuroFuzzyUnimSafe(
        n_features=n_features,
        n_classes=n_classes,
        max_rules=5,
        safe_threshold=0.07,
        min_firing_for_update=0.05,
        tau_merge=0.62,
        drift_sensitivity=0.35,
        random_state=seed,
        feature_weight_smoothing_beta=beta,
    )


def make_noisy_labels(y: np.ndarray, n_classes: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.asarray([
        corrupt_one_label(int(label), n_classes, LABEL_NOISE_RATE, rng)
        for label in y
    ], dtype=int)


def run_prequential(model: Any, X: np.ndarray, y_clean: np.ndarray,
                    y_observed: np.ndarray) -> dict[str, Any]:
    predictions = np.zeros(len(y_clean), dtype=int)
    tracker = StructuralTracker(model)
    started = time.perf_counter()

    for t, (x, y_true, y_train) in enumerate(zip(X, y_clean, y_observed)):
        x_t = x.reshape(1, -1)
        tracker.before_update(model)
        if t:
            try:
                prediction = np.asarray(model.predict(x_t)).ravel()
                predictions[t] = int(prediction[0]) if prediction.size else 0
            except Exception:
                predictions[t] = 0
        model.partial_fit(x_t, np.asarray([y_train], dtype=int))
        tracker.after_update(model)

    elapsed = time.perf_counter() - started
    # Exclude the first prediction, made before the model has seen any sample.
    truth = y_clean[1:]
    pred = predictions[1:]
    result = {
        "accuracy": float(np.mean(truth == pred)),
        "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
        "runtime_s": elapsed,
        "rules_final": int(model.n_rules_),
        **tracker.summary(),
    }
    return result


def plot_results(df: pd.DataFrame, output_dir: Path) -> None:
    for dataset, part in df.groupby("dataset"):
        grouped = part.groupby(["condition", "beta"])[
            ["accuracy", "macro_f1", "balanced_accuracy"]
        ].mean().reset_index()
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, metric in zip(axes, ["accuracy", "macro_f1", "balanced_accuracy"]):
            for beta in BETAS:
                curve = grouped[grouped.beta == beta].set_index("condition").reindex(CONDITIONS)
                ax.plot(CONDITIONS, curve[metric], marker="o", label=f"beta={beta:g}")
            ax.set_title(metric.replace("_", " "))
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            ax.tick_params(axis="x", rotation=25)
        axes[0].legend()
        fig.suptitle(f"{dataset}: weight smoothing by noise condition")
        fig.tight_layout()
        fig.savefig(output_dir / f"{dataset}_predictive_metrics.png", dpi=250)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        for beta in BETAS:
            curve = grouped[grouped.beta == beta].set_index("condition").reindex(CONDITIONS)
            ax.plot(CONDITIONS, curve["macro_f1"], marker="o", label=f"beta={beta:g}")
        ax.set_title(f"{dataset}: macro-F1 by noise condition")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Macro-F1")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"{dataset}_macro_f1.png", dpi=250)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_LENGTHS))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--n-max", type=int, default=None,
                        help="Shorten streams for a quick run")
    parser.add_argument("--outdir", type=Path, default=BASE_OUTDIR)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for dataset_name in args.datasets:
        raw, y, _ = load_stream_to_numpy(
            make_dataset(dataset_name),
            n_max=args.n_max or DATASET_LENGTHS[dataset_name],
        )
        X, _, _ = min_max_scale(raw)
        n_classes = len(np.unique(y))

        for seed in args.seeds:
            # Paired corruption draws: beta=0 and beta=0.8 see the same inputs.
            Z = np.random.default_rng(seed + 100_000).standard_normal(X.shape)
            X_feature_noisy = X + FEATURE_SIGMA * Z
            y_label_noisy = make_noisy_labels(y, n_classes, seed + 200_000)
            scenario_data = {
                "clean": (X, y),
                "feature": (X_feature_noisy, y),
                "label": (X, y_label_noisy),
                "combined": (X_feature_noisy, y_label_noisy),
            }

            for condition in CONDITIONS:
                X_run, y_train = scenario_data[condition]
                for beta in BETAS:
                    model = instantiate_model(X.shape[1], n_classes, beta, seed)
                    result = run_prequential(model, X_run, y, y_train)
                    record = {
                        "dataset": dataset_name,
                        "condition": condition,
                        "beta": beta,
                        "seed": seed,
                        "N": len(y),
                        "feature_sigma": FEATURE_SIGMA if condition in ("feature", "combined") else 0.0,
                        "feature_noise_empirical_std": float(np.std(X_run - X)),
                        "feature_fraction_outside_01": float(np.mean((X_run < 0.0) | (X_run > 1.0))),
                        "label_flip_rate": LABEL_NOISE_RATE if condition in ("label", "combined") else 0.0,
                        "label_flip_rate_empirical": float(np.mean(y_train != y)),
                        **result,
                    }
                    records.append(record)
                    print(
                        f"{dataset_name} seed={seed} {condition} beta={beta:g}: "
                        f"macro-F1={result['macro_f1']:.3f}, "
                        f"balanced-acc={result['balanced_accuracy']:.3f}, "
                        f"w-L1={result['w_l1_mean']:.4f}, churn={result['churn_per_1000']:.2f}"
                    )

    df = pd.DataFrame(records)
    df.to_csv(args.outdir / "weight_smoothing_raw.csv", index=False)
    summary = df.groupby(["dataset", "condition", "beta"], as_index=False).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_sd=("balanced_accuracy", "std"),
        w_l1_mean=("w_l1_mean", "mean"), churn_per_1000=("churn_per_1000", "mean"),
        rules_final=("rules_final", "mean"), runtime_s=("runtime_s", "mean"),
    )
    summary.to_csv(args.outdir / "weight_smoothing_summary.csv", index=False)
    plot_results(df, args.outdir)
    print(f"\nResults saved to {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
