"""Compare module combinations under the fixed combined-noise scenario."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NOISE_MODE = "both"
SIGMA = 0.2
LABEL_RATE = 0.20


def load_results(roots: List[Path]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"Results root does not exist: {root}")
        for csv_path in root.rglob("raw_results.csv"):
            frame = pd.read_csv(csv_path)
            frame["_csv_dir"] = str(csv_path.parent)
            frames.append(frame)

    if not frames:
        raise FileNotFoundError(f"No raw_results.csv found under: {roots}")

    results = pd.concat(frames, ignore_index=True)
    required = {
        "dataset",
        "combo",
        "model",
        "noise_mode",
        "sigma",
        "label_rate",
        "seed",
    }
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Result CSVs are missing required columns: {sorted(missing)}")

    results["sigma"] = pd.to_numeric(results["sigma"], errors="coerce")
    results["label_rate"] = pd.to_numeric(results["label_rate"], errors="coerce")
    results["seed"] = pd.to_numeric(results["seed"], errors="coerce")
    results = results[
        (results["noise_mode"] == NOISE_MODE)
        & np.isclose(results["sigma"], SIGMA)
        & np.isclose(results["label_rate"], LABEL_RATE)
        & results["model"].astype(str).str.startswith("ENF_Unim_Safe")
    ]

    dedup_keys = [
        "dataset",
        "combo",
        "model",
        "noise_mode",
        "sigma",
        "label_rate",
        "seed",
    ]
    return results.drop_duplicates(subset=dedup_keys, keep="last").reset_index(drop=True)


def load_combo_curves(
    rows: pd.DataFrame,
    dataset: str,
    combo: str,
) -> Tuple[set[int], np.ndarray, np.ndarray]:
    combo_rows = rows[(rows["dataset"] == dataset) & (rows["combo"] == combo)]
    if combo_rows.empty:
        raise ValueError(
            f"No {NOISE_MODE} results for combo={combo}, dataset={dataset}, "
            f"sigma={SIGMA}, label_rate={LABEL_RATE}."
        )

    curves: List[np.ndarray] = []
    seeds: set[int] = set()
    for _, row in combo_rows.sort_values("seed").iterrows():
        seed = int(row["seed"])
        if seed in seeds:
            continue

        model = str(row["model"])
        filename = f"{combo}__{model}__{NOISE_MODE}__seed{seed}.npz"
        curve_path = Path(row["_csv_dir"]) / dataset / filename
        if not curve_path.exists():
            raise FileNotFoundError(f"Missing accuracy curve: {curve_path}")

        with np.load(curve_path) as curve_file:
            accuracy = np.asarray(curve_file["accuracy"], dtype=float)
        if accuracy.ndim != 1 or accuracy.size == 0:
            raise ValueError(f"Invalid accuracy curve: {curve_path}")

        seeds.add(seed)
        curves.append(accuracy)

    lengths = {curve.size for curve in curves}
    if len(lengths) != 1:
        raise ValueError(f"Curve lengths differ for combo={combo}, dataset={dataset}.")

    stacked = np.stack(curves, axis=0)
    mean_curve = np.mean(stacked, axis=0)
    std_curve = (
        np.std(stacked, axis=0, ddof=1)
        if stacked.shape[0] > 1
        else np.zeros_like(mean_curve)
    )
    return seeds, mean_curve, std_curve


def plot_dataset_comparison(
    dataset: str,
    combos: List[str],
    curves: List[Tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    annotation: str = "",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_full, ax_zoom) = plt.subplots(
        2,
        1,
        figsize=(9.0, 7.0),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.3]},
    )

    colors = plt.get_cmap("tab10")
    zoom_lows: List[float] = []
    zoom_highs: List[float] = []
    color_index = 0

    for combo, (mean_curve, std_curve) in zip(combos, curves):
        x = np.arange(mean_curve.size)
        if combo == "baseline":
            color = "#222222"
            label = "Baseline"
            linestyle = "--"
            linewidth = 1.5
            zorder = 4
        else:
            color = colors(color_index % 10)
            color_index += 1
            label = combo.replace("+", " + ")
            linestyle = "-"
            linewidth = 1.35
            zorder = 3
        lower = np.clip(mean_curve - std_curve, 0.0, 1.0)
        upper = np.clip(mean_curve + std_curve, 0.0, 1.0)

        for axis in (ax_full, ax_zoom):
            axis.plot(
                x,
                mean_curve,
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                zorder=zorder,
            )
            if np.any(std_curve > 0):
                axis.fill_between(x, lower, upper, color=color, alpha=0.12)

        start = max(1, int(0.05 * mean_curve.size))
        zoom_lows.append(float(np.min(lower[start:])))
        zoom_highs.append(float(np.max(upper[start:])))

    title = f"{dataset}: module combinations under combined noise"
    if annotation:
        title += f" ({annotation})"
    fig.suptitle(
        f"{title}\n"
        f"sigma={SIGMA}, label noise={LABEL_RATE:.0%}; mean accuracy across seeds",
        fontsize=11,
    )
    ax_full.set_title("Full accuracy scale", fontsize=9.5)
    ax_full.set_ylabel("Prequential accuracy", fontsize=8.5)
    ax_full.set_ylim(0.0, 1.0)
    ax_full.grid(alpha=0.3)
    ax_full.legend(loc="best", ncol=2, fontsize=8)

    low = min(zoom_lows)
    high = max(zoom_highs)
    padding = max(0.01, 0.12 * (high - low))
    ax_zoom.set_title("Zoomed y-scale (range fitted after first 5% of stream)", fontsize=9.5)
    ax_zoom.set_xlabel("Time step", fontsize=8.5)
    ax_zoom.set_ylabel("Prequential accuracy", fontsize=8.5)
    ax_zoom.set_ylim(max(0.0, low - padding), min(1.0, high + padding))
    ax_zoom.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roots",
        type=Path,
        nargs="+",
        required=True,
        help="Result directories containing combo folders and raw_results.csv files.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("plots_combo_comparison"),
        help="Directory for one comparison plot per dataset.",
    )
    parser.add_argument("--combos", nargs="+", required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument(
        "--annotation",
        default="",
        help="Optional label appended to each plot title.",
    )
    args = parser.parse_args()

    results = load_results(args.roots)
    for dataset in args.datasets:
        dataset_curves: List[Tuple[np.ndarray, np.ndarray]] = []
        expected_seeds: set[int] | None = None
        for combo in args.combos:
            seeds, mean_curve, std_curve = load_combo_curves(results, dataset, combo)
            if expected_seeds is None:
                expected_seeds = seeds
            elif seeds != expected_seeds:
                raise ValueError(
                    f"Seed sets differ for dataset={dataset}; combo={combo} has {sorted(seeds)}, "
                    f"expected {sorted(expected_seeds)}."
                )
            dataset_curves.append((mean_curve, std_curve))

        lengths = {mean.size for mean, _ in dataset_curves}
        if len(lengths) != 1:
            raise ValueError(f"Curve lengths differ across combos for dataset={dataset}.")

        out_path = args.outdir / f"{dataset}_combined_noise_combos.png"
        plot_dataset_comparison(
            dataset, args.combos, dataset_curves, out_path, args.annotation
        )
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
