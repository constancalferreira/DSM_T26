"""Evaluate Module 4 across noise modes and seeds, optionally with baseline."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from exp_feature_noise import add_gaussian_feature_noise, draw_feature_noise
from exp_label_noise import DATASETS, STREAM_LENGTHS, instantiate_models, prequential_nf
from exp_sota_comparison import load_stream_to_numpy, min_max_scale
from metrics import summarize_over_seeds


BASE_OUTDIR = Path("results_m4_all_noise_only")
DATASET_NAMES = ["Bananas_real", "ConceptDrift_Agrawal"]
SEEDS = [42, 43, 44, 45, 46]
NOISE_MODES = [
    ("clean", 0.0, 0.0, "Limpo"),
    ("feature", 0.2, 0.0, "Ruído nas features"),
    ("label", 0.0, 0.2, "Ruído nos rótulos"),
    ("both", 0.2, 0.2, "Ruído combinado"),
]
DEFAULT_MODELS = ["ENF_Unim_Safe_M4"]
MODEL_LABELS = {
    "ENF_Unim_Safe": "Baseline",
    "ENF_Unim_Safe_M4": "Módulo 4",
}
NOISE_COLORS = {
    "clean": "#666666",
    "feature": "#1f77b4",
    "label": "#ff7f0e",
    "both": "#9467bd",
}


def padded_axis_limits(values: List[float]) -> tuple[float, float]:
    finite_values = np.asarray(values, dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    if finite_values.size == 0:
        return 0.0, 1.0

    low = float(np.min(finite_values))
    high = float(np.max(finite_values))
    padding = max((high - low) * 0.12, 0.01)
    return max(0.0, low - padding), min(1.0, high + padding)


def build_models(
    n_features: int,
    n_classes: int,
    hysteresis_threshold: float,
    hysteresis_k: int,
    model_names: List[str],
    max_rules: int | None,
) -> Dict[str, Any]:
    models = instantiate_models(
        n_features,
        n_classes,
        hysteresis_threshold=hysteresis_threshold,
        hysteresis_k=hysteresis_k,
        include_module4=True,
        max_rules=max_rules,
    )
    return {name: models[name] for name in model_names}


def plot_dataset(
    dataset_name: str,
    model_names: List[str],
    curves: Dict[str, Dict[str, List[Dict[str, np.ndarray]]]],
    summary: pd.DataFrame,
    outdir: Path,
    experiment_name: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    accuracy_ax = axes[0, 0]
    macro_f1_ax = axes[0, 1]
    created_ax = axes[1, 0]
    active_ax = axes[1, 1]
    accuracy_bounds = []
    created_bounds = []
    active_bounds = []

    for mode, _, _, mode_label in NOISE_MODES:
        for model_name in model_names:
            runs = curves[mode][model_name]
            values = np.stack([run["accuracy"] for run in runs])
            mean = values.mean(axis=0)
            std = (
                values.std(axis=0, ddof=1)
                if values.shape[0] > 1
                else np.zeros(values.shape[1], dtype=float)
            )
            linestyle = "-" if model_name == "ENF_Unim_Safe_M4" else "--"
            label = f"{mode_label} — {MODEL_LABELS[model_name]}"
            accuracy_ax.plot(
                np.arange(len(mean)),
                mean,
                color=NOISE_COLORS[mode],
                linestyle=linestyle,
                linewidth=1.2,
                label=label,
            )
            accuracy_ax.fill_between(
                np.arange(len(mean)),
                mean - std,
                mean + std,
                color=NOISE_COLORS[mode],
                alpha=0.08,
                linewidth=0,
            )
            created_values = np.stack(
                [run["rules_created_time"] for run in runs]
            )
            created_mean = created_values.mean(axis=0)
            created_std = (
                created_values.std(axis=0, ddof=1)
                if created_values.shape[0] > 1
                else np.zeros(created_values.shape[1], dtype=float)
            )
            active_values = np.stack(
                [run["n_rules_time"] for run in runs]
            )
            active_mean = active_values.mean(axis=0)
            active_std = (
                active_values.std(axis=0, ddof=1)
                if active_values.shape[0] > 1
                else np.zeros(active_values.shape[1], dtype=float)
            )
            created_ax.plot(
                np.arange(len(created_mean)),
                created_mean,
                color=NOISE_COLORS[mode],
                linestyle=linestyle,
                linewidth=1.2,
                label=label,
            )
            created_ax.fill_between(
                np.arange(len(created_mean)),
                created_mean - created_std,
                created_mean + created_std,
                color=NOISE_COLORS[mode],
                alpha=0.08,
                linewidth=0,
            )
            active_ax.plot(
                np.arange(len(active_mean)),
                active_mean,
                color=NOISE_COLORS[mode],
                linestyle=linestyle,
                linewidth=1.2,
                label=label,
            )
            active_ax.fill_between(
                np.arange(len(active_mean)),
                active_mean - active_std,
                active_mean + active_std,
                color=NOISE_COLORS[mode],
                alpha=0.08,
                linewidth=0,
            )
            scale_start = max(1, int(len(mean) * 0.02))
            accuracy_bounds.extend(
                (mean[scale_start:] - std[scale_start:]).tolist()
            )
            accuracy_bounds.extend(
                (mean[scale_start:] + std[scale_start:]).tolist()
            )
            created_bounds.extend(
                (created_mean - created_std).tolist()
            )
            created_bounds.extend(
                (created_mean + created_std).tolist()
            )
            active_bounds.extend((active_mean - active_std).tolist())
            active_bounds.extend((active_mean + active_std).tolist())

    accuracy_ax.set_title(
        "Acurácia prequential (escala Y ajustada após os primeiros 2%)"
    )
    accuracy_ax.set_xlabel("Exemplo do fluxo")
    accuracy_ax.set_ylabel("Acurácia (média ± desvio-padrão)")
    accuracy_ax.set_ylim(*padded_axis_limits(accuracy_bounds))
    accuracy_ax.grid(alpha=0.25)
    accuracy_ax.legend(fontsize=8, ncol=2)

    x = np.arange(len(NOISE_MODES))
    width = 0.34 if len(model_names) > 1 else 0.5
    macro_f1_bounds = []
    for model_index, model_name in enumerate(model_names):
        means = []
        stds = []
        for mode, _, _, _ in NOISE_MODES:
            row = summary.loc[
                (summary["dataset"] == dataset_name)
                & (summary["noise_mode"] == mode)
                & (summary["model"] == model_name)
            ]
            means.append(float(row.iloc[0]["macro_f1_mean"]))
            value = row.iloc[0].get("macro_f1_std", np.nan)
            stds.append(float(value) if pd.notna(value) else 0.0)
        macro_f1_bounds.extend((np.asarray(means) - np.asarray(stds)).tolist())
        macro_f1_bounds.extend((np.asarray(means) + np.asarray(stds)).tolist())
        positions = x + (model_index - (len(model_names) - 1) / 2) * width
        macro_f1_ax.bar(
            positions,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=MODEL_LABELS[model_name],
            color="#f58518" if model_name == "ENF_Unim_Safe_M4" else "#4c78a8",
        )

    macro_f1_ax.set_title("Macro-F1 final (escala Y ajustada por dataset)")
    macro_f1_ax.set_ylabel("Macro-F1 (média ± desvio-padrão)")
    macro_f1_ax.set_xticks(x)
    macro_f1_ax.set_xticklabels(
        [mode_label for _, _, _, mode_label in NOISE_MODES],
        rotation=20,
        ha="right",
    )
    macro_f1_ax.set_ylim(*padded_axis_limits(macro_f1_bounds))
    macro_f1_ax.grid(axis="y", alpha=0.25)
    if len(model_names) > 1:
        macro_f1_ax.legend()

    created_ax.set_title("Regras criadas (total acumulado)")
    created_ax.set_xlabel("Exemplo do fluxo")
    created_ax.set_ylabel("Número de regras")
    created_ax.set_ylim(0, max(1.0, max(created_bounds) * 1.08))
    created_ax.grid(alpha=0.25)
    created_ax.legend(fontsize=8, ncol=2)

    active_ax.set_title("Regras ativas na base do modelo")
    active_ax.set_xlabel("Exemplo do fluxo")
    active_ax.set_ylabel("Número de regras")
    active_ax.set_ylim(0, max(1.0, max(active_bounds) * 1.08))
    active_ax.grid(alpha=0.25)
    active_ax.legend(fontsize=8, ncol=2)

    if len(model_names) > 1:
        title = "Baseline vs. Módulo 4"
    elif model_names[0] == "ENF_Unim_Safe":
        title = "Baseline nas quatro condições de ruído"
    else:
        title = "Módulo 4 nas quatro condições de ruído"
    fig.suptitle(f"{dataset_name} — {title}")
    fig.tight_layout()
    plot_name = (
        f"{dataset_name}_all_noise_comparison.png"
        if experiment_name == "module4_all_noise"
        else f"{dataset_name}_{experiment_name}_comparison.png"
    )
    fig.savefig(outdir / plot_name, dpi=300)
    plt.close(fig)


def run_experiment(
    datasets: List[str],
    seeds: List[int],
    n_max_override: int | None,
    outdir: Path,
    hysteresis_threshold: float,
    hysteresis_k: int,
    model_names: List[str],
    experiment_name: str,
    max_rules: int | None,
) -> pd.DataFrame:
    outdir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for dataset_name in datasets:
        print(f"\n=== DATASET: {dataset_name} ===")
        n_max = n_max_override or STREAM_LENGTHS[dataset_name]
        X_raw, y_clean, _ = load_stream_to_numpy(DATASETS[dataset_name], n_max=n_max)
        X_clean, _, _ = min_max_scale(X_raw)
        n_samples, n_features = X_clean.shape
        n_classes = len(np.unique(y_clean))
        curves = {
            mode: {model: [] for model in model_names}
            for mode, _, _, _ in NOISE_MODES
        }

        for seed in seeds:
            noise_matrix = draw_feature_noise(X_clean.shape, seed)

            for mode, sigma, label_rate, mode_label in NOISE_MODES:
                X_input = add_gaussian_feature_noise(X_clean, noise_matrix, sigma)
                models = build_models(
                    n_features,
                    n_classes,
                    hysteresis_threshold,
                    hysteresis_k,
                    model_names,
                    max_rules,
                )

                for model_name, model in models.items():
                    created_at_steps: List[int] = []
                    current_step = [0]
                    original_partial_fit = model.partial_fit

                    def track_partial_fit(
                        x_batch: np.ndarray,
                        y_batch: np.ndarray,
                        partial_fit=original_partial_fit,
                        steps=created_at_steps,
                        step_counter=current_step,
                    ) -> Any:
                        step = step_counter[0]
                        step_counter[0] += 1
                        create_rule = model._create_rule

                        def record_rule_creation(
                            x: np.ndarray,
                            y: int,
                            sigma: float,
                        ) -> None:
                            create_rule(x, y, sigma)
                            steps.append(step)

                        model._create_rule = record_rule_creation
                        try:
                            return partial_fit(x_batch, y_batch)
                        finally:
                            model._create_rule = create_rule

                    model.partial_fit = track_partial_fit
                    desc = (
                        f"{model_name} ({dataset_name}, {mode_label}, seed={seed})"
                    )
                    started = time.perf_counter()
                    result = prequential_nf(
                        model,
                        X_input,
                        y_clean,
                        label_rate,
                        seed,
                        desc,
                    )
                    elapsed = time.perf_counter() - started
                    rules_created_time = np.searchsorted(
                        np.asarray(created_at_steps, dtype=int),
                        np.arange(n_samples),
                        side="right",
                    )
                    tracked_creations = int(result.get("rules_created", 0))
                    if int(rules_created_time[-1]) != tracked_creations:
                        raise RuntimeError(
                            "Rule-creation history does not match the structural tracker."
                        )

                    rows.append({
                        "dataset": dataset_name,
                        "noise_mode": mode,
                        "sigma": sigma,
                        "label_rate": label_rate,
                        "model": model_name,
                        "weighted_novelty": model_name == "ENF_Unim_Safe_M4",
                        "hysteresis_threshold": hysteresis_threshold,
                        "hysteresis_k": hysteresis_k,
                        "max_rules": max_rules if max_rules is not None else "uncapped",
                        "seed": seed,
                        "N": n_samples,
                        "acc": result["acc"],
                        "macro_f1": result["macro_f1"],
                        "n_rules_final": result["n_rules_final"],
                        "rules_created": result.get("rules_created", np.nan),
                        "rules_removed": result.get("rules_removed", np.nan),
                        "churn_per_1000": result.get("churn_per_1000", np.nan),
                        "ms_per_sample": result.get("ms_per_sample", np.nan),
                        "time_s": elapsed,
                    })
                    curves[mode][model_name].append({
                        "accuracy": result["accuracy"],
                        "n_rules_time": result["n_rules_time"],
                        "rules_created_time": rules_created_time,
                    })
                    print(
                        f"[RESULT] {dataset_name} {mode} seed={seed} "
                        f"{MODEL_LABELS[model_name]} "
                        f"acc={result['acc']:.4f} "
                        f"macro_f1={result['macro_f1']:.4f} "
                        f"rules={result['n_rules_final']}"
                    )

        dataset_summary = summarize_over_seeds(
            pd.DataFrame(rows).loc[lambda frame: frame["dataset"] == dataset_name],
            metrics=[
                "acc",
                "macro_f1",
                "n_rules_final",
                "rules_created",
                "rules_removed",
                "churn_per_1000",
                "ms_per_sample",
            ],
            group=["dataset", "noise_mode", "model"],
        )
        plot_dataset(
            dataset_name,
            model_names,
            curves,
            dataset_summary,
            outdir,
            experiment_name,
        )

    raw = pd.DataFrame(rows)
    raw.to_csv(outdir / f"{experiment_name}_raw_results.csv", index=False)
    summary = summarize_over_seeds(
        raw,
        metrics=[
            "acc",
            "macro_f1",
            "n_rules_final",
            "rules_created",
            "rules_removed",
            "churn_per_1000",
            "ms_per_sample",
        ],
        group=["dataset", "noise_mode", "model"],
    )
    summary.to_csv(outdir / f"{experiment_name}_summary.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DATASET_NAMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--n-max", type=int, default=None)
    parser.add_argument("--outdir", type=Path, default=BASE_OUTDIR)
    parser.add_argument("--hysteresis-threshold", type=float, default=0.0)
    parser.add_argument("--hysteresis-k", type=int, default=1)
    parser.add_argument(
        "--include-baseline",
        action="store_true",
        help="also run ENF_Unim_Safe without Module 4",
    )
    args = parser.parse_args()

    unknown = sorted(set(args.datasets) - set(DATASETS))
    if unknown:
        parser.error(f"Unknown dataset(s): {', '.join(unknown)}")
    if not args.seeds:
        parser.error("Provide at least one seed.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique.")
    model_names = list(DEFAULT_MODELS)
    if args.include_baseline:
        model_names.insert(0, "ENF_Unim_Safe")

    summary = run_experiment(
        datasets=args.datasets,
        seeds=args.seeds,
        n_max_override=args.n_max,
        outdir=args.outdir,
        hysteresis_threshold=args.hysteresis_threshold,
        hysteresis_k=args.hysteresis_k,
        model_names=model_names,
        experiment_name="module4_all_noise",
        max_rules=5,
    )
    print(f"\nSummary saved under: {args.outdir}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
