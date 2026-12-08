"""Plot stored and created rules from capped or uncapped ENF experiment runs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_combinations import NOISE_COLORS, NOISE_LABELS, NOISE_MODES, load_all_results


RuleCurves = Tuple[np.ndarray, np.ndarray]
RuleTotals = Tuple[float, float, float, float]


def load_rule_curves(
    roots: List[Path],
    dataset: str,
    combo: str,
    model: str,
    noise_mode: str,
    seeds: List[int],
) -> Optional[RuleCurves]:
    stored_curves = []

    for seed in seeds:
        filename = f"{combo}__{model}__{noise_mode}__seed{seed}.npz"
        matches = [
            path
            for root in roots
            for path in root.rglob(filename)
            if path.parent.name == dataset
        ]
        if not matches:
            raise FileNotFoundError(
                f"Missing rule-count curve for {dataset}/{filename} under {roots}"
            )

        with np.load(matches[0]) as data:
            if "n_rules_time" not in data.files:
                raise ValueError(f"{matches[0]} does not contain the stored-rule series.")
            stored = np.asarray(data["n_rules_time"], dtype=float)
        stored_curves.append(stored)

    if not stored_curves:
        return None

    min_len = min(curve.size for curve in stored_curves)
    stored = np.stack([curve[:min_len] for curve in stored_curves])
    stored_std = stored.std(axis=0, ddof=1) if stored.shape[0] > 1 else np.zeros(min_len)
    return stored.mean(axis=0), stored_std


def _mean_std(values: pd.Series) -> Tuple[float, float]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if numeric.size == 0:
        return float("nan"), float("nan")
    std = float(numeric.std(ddof=1)) if numeric.size > 1 else 0.0
    return float(numeric.mean()), std


def plot_rule_counts(
    dataset: str,
    combo: str,
    model: str,
    rule_limit: str,
    stats_by_mode: Dict[str, RuleCurves],
    totals_by_mode: Dict[str, RuleTotals],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.0))

    for mode in NOISE_MODES:
        curves = stats_by_mode.get(mode)
        if curves is None:
            continue
        stored_mean, stored_std = curves
        x = np.arange(stored_mean.size)
        color = NOISE_COLORS[mode]
        label = NOISE_LABELS[mode]

        axes[0].plot(x, stored_mean, label=label, color=color, linewidth=1.25)
        if np.any(stored_std > 0):
            axes[0].fill_between(
                x, stored_mean - stored_std, stored_mean + stored_std,
                color=color, alpha=0.14,
            )

    modes = [mode for mode in NOISE_MODES if mode in totals_by_mode]
    x = np.arange(len(modes))
    width = 0.36
    created_means = [totals_by_mode[mode][0] for mode in modes]
    created_stds = [totals_by_mode[mode][1] for mode in modes]
    final_means = [totals_by_mode[mode][2] for mode in modes]
    final_stds = [totals_by_mode[mode][3] for mode in modes]
    axes[1].bar(
        x - width / 2, created_means, width, yerr=created_stds, capsize=3,
        label="Rules created (total)", color="#9467bd",
    )
    axes[1].bar(
        x + width / 2, final_means, width, yerr=final_stds, capsize=3,
        label="Rules stored at end", color="#17becf",
    )

    combo_display = combo.replace("+", " + ")
    fig.suptitle(f"{dataset} - {model}: {combo_display} ({rule_limit} rules)")
    axes[0].set_title("Rules currently stored in the model over time")
    axes[0].set_ylabel("Number of rules")
    axes[0].set_xlabel("Time step")
    axes[0].grid(alpha=0.30)
    axes[0].legend(loc="best", fontsize=7.5)
    axes[1].set_title("Total rules created vs rules stored at the end")
    axes[1].set_ylabel("Number of rules")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([NOISE_LABELS[mode] for mode in modes], rotation=10, ha="right")
    axes[1].grid(axis="y", alpha=0.30)
    axes[1].legend(loc="best", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    parser.add_argument("--rule-limit", choices=["capped", "uncapped"], default="uncapped")
    parser.add_argument("--outdir", type=Path, default=None)
    args = parser.parse_args()

    df = load_all_results(args.roots)
    if "rule_limit" not in df.columns:
        raise ValueError("raw_results.csv must contain the rule_limit column.")
    df = df[df["rule_limit"] == args.rule_limit]
    df = df[df["model"].astype(str).str.startswith("ENF_Unim")]
    outdir = args.outdir or Path(f"plots_{args.rule_limit}/rule_counts")

    for (combo, dataset, model), group in df.groupby(["combo", "dataset", "model"]):
        stats_by_mode: Dict[str, RuleCurves] = {}
        totals_by_mode: Dict[str, RuleTotals] = {}
        for mode in NOISE_MODES:
            mode_rows = group[group["noise_mode"] == mode]
            seeds = sorted(int(seed) for seed in mode_rows["seed"].dropna().unique())
            if not seeds:
                continue
            curves = load_rule_curves(
                roots=args.roots,
                dataset=dataset,
                combo=combo,
                model=model,
                noise_mode=mode,
                seeds=seeds,
            )
            if curves is not None:
                stats_by_mode[mode] = curves
            final_column = "rules_final" if "rules_final" in mode_rows.columns else "n_rules_final"
            if "rules_created" not in mode_rows.columns or final_column not in mode_rows.columns:
                raise ValueError("raw_results.csv must contain rules_created and rules_final metrics.")
            created_mean, created_std = _mean_std(mode_rows["rules_created"])
            final_mean, final_std = _mean_std(mode_rows[final_column])
            totals_by_mode[mode] = (created_mean, created_std, final_mean, final_std)

        if stats_by_mode and totals_by_mode:
            out_path = outdir / combo / f"{dataset}_{model}_rule_counts.png"
            plot_rule_counts(
                dataset, combo, model, args.rule_limit, stats_by_mode, totals_by_mode, out_path
            )

    print(f"Rule-count plots saved under: {outdir}")


if __name__ == "__main__":
    main()
