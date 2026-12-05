"""
SOTA-style online symmetric label-noise experiment.

Datasets:
- Bananas_real
- CreditCard_real
- ConceptDrift_Agrawal
- Agrawal_synth

Protocol:
- Prequential test-then-train
- Min-max scaling
- Symmetric label noise applied one sample at a time
- Accuracy is evaluated against clean labels
- Models are updated with observed, possibly noisy labels

Noise rates:
- 0%, 10%, 20%, 30%
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from river import datasets
from river.datasets import synth
from tqdm.auto import tqdm
from evolvingfuzzysystems.eFS import ePL, ePL_plus, exTS, Simpl_eTS, eMG

from exp_sota_comparison import (
    SafeEFSWrapper,
    load_stream_to_numpy,
    min_max_scale,
)
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from ENF_UnimNeuron_Safe_M4 import EvolvingNeuroFuzzyUnimSafeM4
from ENF_UnimNeuron_PA import EvolvingNeuroFuzzyUnimPA

import pandas as pd
from metrics import StructuralTracker, predictive_metrics, add_relative_metrics, summarize_over_seeds


BASE_OUTDIR = Path("results_label_noise")
BASE_OUTDIR.mkdir(parents=True, exist_ok=True)

NOISE_RATES = [0.0, 0.10, 0.20, 0.30]
SEEDS = [0, 1, 2, 3, 4]

WARMUP = 200
BATCH_EVOLVE = 20
PLOT_DPI = 300

DATASETS = {
    "Bananas_real": datasets.Bananas(),
    "CreditCard_real": datasets.CreditCard(),
    "ConceptDrift_Agrawal": synth.ConceptDriftStream(
        stream=synth.Agrawal(seed=1),
        drift_stream=synth.Agrawal(seed=2),
        seed=42,
        position=2500,
        width=1000,
    ),
    "Agrawal_synth": synth.Agrawal(seed=42),
}

STREAM_LENGTHS = {
    "Bananas_real": 5000,
    "CreditCard_real": 5000,
    "ConceptDrift_Agrawal": 10000,
    "Agrawal_synth": 10000,
}


def instantiate_models(
        n_features: int,
        n_classes: int,
        hysteresis_threshold: float = 0.0,
        hysteresis_k: int = 1,
        include_module4: bool = False,
        max_rules: int | None = 5,
    ) -> Dict[str, Any]:
    models = {
        "ENF_Unim_Safe": EvolvingNeuroFuzzyUnimSafe(
            n_features=n_features,
            n_classes=n_classes,
            max_rules=max_rules,
            tau_merge=0.62,
            hysteresis_threshold=hysteresis_threshold,
            hysteresis_k=hysteresis_k,
        ),
        "ENF_Unim_PA": EvolvingNeuroFuzzyUnimPA(
            n_features=n_features,
            n_classes=n_classes,
            max_rules=5,
            C=0.25,
            use_PA_I=True,
            margin_threshold=0.8,
            decay_rate=1e-2,
            tau_merge=0.68,
        ),
        "ePL": ePL(),
        "ePL_plus": SafeEFSWrapper(ePL_plus(), name="ePL_plus"),
        "exTS": SafeEFSWrapper(exTS(), name="exTS"),
        "Simpl_eTS": SafeEFSWrapper(Simpl_eTS(), name="Simpl_eTS"),
        "eMG": SafeEFSWrapper(eMG(), name="eMG"),
    }
    if include_module4:
        models["ENF_Unim_Safe_M4"] = EvolvingNeuroFuzzyUnimSafeM4(
            n_features=n_features,
            n_classes=n_classes,
            max_rules=max_rules,
            tau_merge=0.62,
            hysteresis_threshold=hysteresis_threshold,
            hysteresis_k=hysteresis_k,
        )
    return models


def corrupt_one_label(
    y_true: int,
    n_classes: int,
    noise_rate: float,
    rng: np.random.Generator,
) -> int:
    if rng.random() < noise_rate:
        alternatives = [c for c in range(n_classes) if c != y_true]
        return int(rng.choice(alternatives))
    return int(y_true)


def prequential_nf(
    model: Any,
    X: np.ndarray,
    y_clean: np.ndarray,
    noise_rate: float,
    seed: int,
    desc: str,
) -> Dict[str, Any]:
    n = len(y_clean)
    n_classes = len(np.unique(y_clean))
    rng = np.random.default_rng(seed)

    correct = np.zeros(n, dtype=float)
    acc = np.zeros(n, dtype=float)
    n_rules_time = np.zeros(n, dtype=int)
    y_pred = np.zeros(n, dtype=int)
    pred_fallbacks = 0
    tracker = StructuralTracker(model)

    for t in tqdm(range(n), desc=desc, leave=False):
        x_t = X[t:t + 1]
        tracker.before_update(model)
        y_true = int(y_clean[t])
        y_observed = corrupt_one_label(
            y_true=y_true,
            n_classes=n_classes,
            noise_rate=noise_rate,
            rng=rng,
        )

        if t == 0:
            y_hat = 0
        else:
            try:
                raw = np.asarray(model.predict(x_t)).ravel()
                if raw.size == 0 or not np.isfinite(raw[0]):
                    raise FloatingPointError
                y_hat = int(raw[0])
            except Exception:
                y_hat = 0
                pred_fallbacks += 1

        y_pred[t] = y_hat
        correct[t] = 1.0 if y_hat == y_true else 0.0
        acc[t] = correct[:t + 1].mean()

        model.partial_fit(x_t, np.array([y_observed], dtype=int))
        tracker.after_update(model)

        if hasattr(model, "history_n_rules") and model.history_n_rules:
            n_rules_time[t] = int(model.history_n_rules[-1])
        elif hasattr(model, "n_rules_"):
            n_rules_time[t] = int(model.n_rules_)
        elif hasattr(model, "rules"):
            n_rules_time[t] = len(model.rules)

    n_rules_final = int(n_rules_time[-1]) if n_rules_time.size else -1
    return {
        "accuracy": acc,
        "y_pred": y_pred,
        "n_rules_final": n_rules_final,
        "n_rules_time": n_rules_time,
        "pred_fallbacks": pred_fallbacks,
        **predictive_metrics(y_clean, y_pred, start=1),
        **tracker.summary(),
    }


def prequential_efs(
    model: Any,
    X: np.ndarray,
    y_clean: np.ndarray,
    noise_rate: float,
    seed: int,
    desc: str,
) -> Dict[str, Any]:
    n = len(y_clean)
    n_classes = len(np.unique(y_clean))
    rng = np.random.default_rng(seed)

    correct = np.zeros(n, dtype=float)
    acc = np.full(n, np.nan, dtype=float)
    y_pred = np.zeros(n, dtype=int)

    warmup = min(WARMUP, max(1, n // 10))
    y_observed_warmup = np.array([
        corrupt_one_label(int(y_clean[t]), n_classes, noise_rate, rng)
        for t in range(warmup)
    ], dtype=int)
    model.fit(X[:warmup], y_observed_warmup.reshape(-1, 1))

    buffer_x = []
    buffer_y = []

    for t in tqdm(range(warmup, n), desc=desc, leave=False):
        x_t = X[t:t + 1]
        y_true = int(y_clean[t])
        y_observed = corrupt_one_label(
            y_true=y_true,
            n_classes=n_classes,
            noise_rate=noise_rate,
            rng=rng,
        )

        raw = np.asarray(model.predict(x_t)).ravel()
        if raw.size == 0:
            y_hat = 0
        elif 0.0 <= raw[0] <= 1.0:
            y_hat = int(raw[0] >= 0.5)
        else:
            y_hat = int(raw[0])

        y_pred[t] = y_hat
        correct[t] = 1.0 if y_hat == y_true else 0.0
        acc[t] = correct[warmup:t + 1].mean()

        buffer_x.append(x_t.ravel())
        buffer_y.append(y_observed)

        if len(buffer_y) >= BATCH_EVOLVE:
            model.fit(
                np.vstack(buffer_x),
                np.array(buffer_y, dtype=int).reshape(-1, 1),
            )
            buffer_x.clear()
            buffer_y.clear()

    try:
        n_rules_final = int(model.n_rules())
    except Exception:
        n_rules_final = -1

    return {
        "accuracy": acc,
        "y_pred": y_pred,
        "n_rules_final": n_rules_final,
        "n_rules_time": np.full(n, n_rules_final, dtype=float),
        "pred_fallbacks": int(getattr(model, "fallback_preds", 0)),
        **predictive_metrics(y_clean, y_pred, start=warmup)
    }


def plot_accuracy(
    dataset_name: str,
    noise_rate: float,
    curves: Dict[str, np.ndarray],
    outdir: Path,
):
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for model_name, acc in curves.items():
        ax.plot(np.arange(len(acc)), acc, label=model_name, linewidth=1.1)

    ax.set_title(f"{dataset_name} - label noise {noise_rate:.0%}")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Prequential accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.30)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()

    rate_label = f"{int(noise_rate * 100):02d}"
    fig.savefig(
        outdir / f"{dataset_name}_label_noise_{rate_label}.png",
        dpi=PLOT_DPI,
    )
    plt.close(fig)


def build_summary(rows: list[Dict[str, Any]], outpath: Path):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Online symmetric label-noise comparison using prequential accuracy.}",
        r"\begin{tabular}{lllcccc}",
        r"\toprule",
        r"Dataset & Model & Noise & $N$ & Acc$_{mean}$ & Acc$_{final}$ & Rules \\\\",
        r"\midrule",
    ]

    for row in rows:
        lines.append(
            f"{row['dataset']} & {row['model']} & {row['noise']:.0%} & "
            f"{row['N']} & {row['acc_mean']:.3f} & {row['acc_final']:.3f} & "
            f"{row['n_rules_final']} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    outpath.write_text("\n".join(lines), encoding="utf-8")


def main():
    summary_rows: list[Dict[str, Any]] = []

    for dataset_name, dataset in DATASETS.items():
        print(f"\n=== DATASET: {dataset_name} ===")
        X_raw, y_clean, _ = load_stream_to_numpy(
            dataset,
            n_max=STREAM_LENGTHS[dataset_name],
        )
        X, _, _ = min_max_scale(X_raw)
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y_clean))

        dataset_dir = BASE_OUTDIR / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)

        for base_seed, noise_rate in [(s, r) for s in SEEDS for r in NOISE_RATES]:
            print(f"\n  -- Label noise: {noise_rate:.0%} (seed {base_seed})")
            curves: Dict[str, np.ndarray] = {}

            models = instantiate_models(n_features, n_classes)
            for model_name, model in models.items():
                print(f"    -> Model: {model_name}")
                seed = base_seed + int(noise_rate * 100)

                started = time.time()
                if model_name.startswith("ENF_Unim"):
                    result = prequential_nf(
                        model,
                        X,
                        y_clean,
                        noise_rate,
                        seed,
                        f"{model_name} ({dataset_name}, noise={noise_rate:.0%})",
                    )
                else:
                    result = prequential_efs(
                        model,
                        X,
                        y_clean,
                        noise_rate,
                        seed,
                        f"{model_name} ({dataset_name}, noise={noise_rate:.0%})",
                    )
                elapsed = time.time() - started

                acc = result["accuracy"]
                curves[model_name] = acc

                summary_rows.append({
                    "dataset": dataset_name,
                    "model": model_name,
                    "noise": noise_rate,
                    "N": n_samples,
                    "acc_mean": float(np.nanmean(acc)),
                    "acc_final": float(acc[-1]),
                    "n_rules_final": int(result["n_rules_final"]),
                    "time": elapsed,
                    "seed": base_seed,
                    "noise_type": "symmetric",
                    "noise_level": noise_rate,
                    **{k: v for k, v in result.items()
                       if k not in ("accuracy", "y_pred", "n_rules_time", "n_rules_final", "pred_fallbacks")},
                })

                print(
                    f"[RESULT] dataset={dataset_name} noise={noise_rate:.0%} "
                    f"model={model_name} Acc_mean={np.nanmean(acc):.4f} "
                    f"Acc_final={acc[-1]:.4f}"
                )

            # Keep one plot per condition, using the first seed.
            if base_seed == SEEDS[0]:
                plot_accuracy(dataset_name, noise_rate, curves, dataset_dir)

    summary_path = BASE_OUTDIR / "label_noise_summary.tex"
    build_summary(summary_rows, summary_path)
    print(f"\nSummary saved to: {summary_path}")

    df = add_relative_metrics(pd.DataFrame(summary_rows))
    df.to_csv(BASE_OUTDIR / "raw_results.csv", index=False)
    summarize_over_seeds(df).to_csv(BASE_OUTDIR / "summary_mean_std.csv", index=False)

    print(f"Figures saved under: {BASE_OUTDIR}")


if __name__ == "__main__":
    main()
