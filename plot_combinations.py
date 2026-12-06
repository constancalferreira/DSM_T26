"""Generate per-combination 4-noise plots with full-scale + zoomed subplots."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modules_config import get_combo_tag

NOISE_MODES = ["clean", "feature", "label", "both"]
NOISE_LABELS = {
    "clean": "Clean",
    "feature": "Feature noise (sigma=0.2)",
    "label": "Label noise (20%)",
    "both": "Combined (sigma=0.2, label=20%)",
}
NOISE_COLORS = {
    "clean": "#1f77b4",    # blue
    "feature": "#ff7f0e",  # orange
    "label": "#2ca02c",    # green
    "both": "#d62728",     # red
}
PLOT_DPI = 300


def load_all_results(roots: List[Path]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for root in roots:
        for csv_path in root.rglob("raw_results.csv"):
            df = pd.read_csv(csv_path)
            df["_csv_dir"] = str(csv_path.parent)
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No raw_results.csv found under: {roots}")

    full = pd.concat(frames, ignore_index=True)

    if "combo" not in full.columns:
        full["combo"] = full.apply(
            lambda r: get_combo_tag(
                beta=float(r.get("feature_weight_smoothing_beta", 0.0)),
                confidence_shrinkage=bool(r.get("confidence_shrinkage", False)),
                hysteresis_threshold=float(r.get("hysteresis_threshold", 0.0)),
                hysteresis_k=int(r.get("hysteresis_k", 1)),
                weighted_novelty=bool(r.get("weighted_novelty", False)),
                local_refresh_eta=float(r.get("local_refresh_eta", 0.0)),
            ),
            axis=1,
        )

    if "noise_mode" not in full.columns and "noise_type" in full.columns:
        full["noise_mode"] = full["noise_type"]

    dedup_keys = [
        c for c in ["dataset", "combo", "model", "noise_mode", "sigma", "label_rate", "seed"]
        if c in full.columns
    ]
    if dedup_keys:
        full = full.drop_duplicates(subset=dedup_keys, keep="last").reset_index(drop=True)

    return full


def load_mean_std_curves(
    roots: List[Path],
    dataset: str,
    combo: str,
    model: str,
    noise_mode: str,
    seeds: List[int],
) -> Tuple[np.ndarray, np.ndarray] | None:
    """Return (mean_curve, std_curve) across seeds, or None if files are missing."""
    arrays: List[np.ndarray] = []
    for seed in seeds:
        filename = f"{combo}__{model}__{noise_mode}__seed{seed}.npz"
        for root in roots:
            direct = root / combo /dataset / filename
            if direct.exists():
                data = np.load(direct)
                arrays.append(np.asarray(data["accuracy"], dtype=float))
                break
            # Check directly under root/<dataset>/ or any nested run folder
            matches = list(root.rglob(f"{dataset}/{filename}"))
            if matches:
                data = np.load(matches[0])
                arrays.append(np.asarray(data["accuracy"], dtype=float))
                break

    if not arrays:
        return None

    min_len = min(arr.shape[0] for arr in arrays)
    stacked = np.stack([arr[:min_len] for arr in arrays], axis=0)
    mean_curve = np.nanmean(stacked, axis=0)
    std_curve = np.nanstd(stacked, axis=0, ddof=1) if stacked.shape[0] > 1 else np.zeros_like(mean_curve)
    return mean_curve, std_curve


def plot_combo_four_noises(
    dataset: str,
    combo: str,
    model: str,
    stats_by_mode: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Top: full [0, 1] scale. Bottom: zoomed y-axis fitted after first 5% of stream."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_full, ax_zoom) = plt.subplots(
        2, 1, figsize=(8.2, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.35]}
    )

    zoom_lows: List[float] = []
    zoom_highs: List[float] = []
    plotted_any = False

    for mode in NOISE_MODES:
        item = stats_by_mode.get(mode)
        if item is None:
            continue
        mean_c, std_c = item
        if mean_c.size == 0:
            continue

        x = np.arange(len(mean_c))
        color = NOISE_COLORS[mode]
        label = NOISE_LABELS[mode]

        for ax in (ax_full, ax_zoom):
            ax.plot(x, mean_c, label=label, color=color, linewidth=1.25)
            if np.any(std_c > 0):
                ax.fill_between(x, mean_c - std_c, mean_c + std_c, color=color, alpha=0.14)

        start_idx = max(1, int(0.05 * len(mean_c)))
        tail_low = mean_c[start_idx:] - std_c[start_idx:]
        tail_high = mean_c[start_idx:] + std_c[start_idx:]
        zoom_lows.append(float(np.nanmin(tail_low)))
        zoom_highs.append(float(np.nanmax(tail_high)))
        plotted_any = True

    if not plotted_any:
        plt.close(fig)
        return

    combo_display = combo.replace("+", " + ")
    fig.suptitle(
        f"{dataset} - {model}: {combo_display} fixed across noise scenarios\n"
        "Mean prequential accuracy across seeds",
        fontsize=10.5,
    )

    # Top panel: full scale
    ax_full.set_title("Full accuracy scale", fontsize=9.5)
    ax_full.set_ylabel("Accuracy (full scale)", fontsize=8.5)
    ax_full.set_ylim(0.0, 1.0)
    ax_full.grid(alpha=0.30)
    ax_full.legend(loc="upper right", ncol=2, fontsize=7.5)

    # Bottom panel: zoomed scale fitted after first 5% of stream
    y_min = min(zoom_lows)
    y_max = max(zoom_highs)
    pad = max(0.01, 0.12 * (y_max - y_min))
    ax_zoom.set_title("Zoomed accuracy scale (axis fitted after first 5% of stream)", fontsize=9.5)
    ax_zoom.set_xlabel("Time step", fontsize=8.5)
    ax_zoom.set_ylabel("Prequential accuracy", fontsize=8.5)
    ax_zoom.set_ylim(max(0.0, y_min - pad), min(1.0, y_max + pad))
    ax_zoom.grid(alpha=0.30)

    fig.tight_layout()
    fig.savefig(out_path, dpi=PLOT_DPI)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=Path, nargs="+", required=True, help="Result directories containing raw_results.csv and curves/")
    parser.add_argument("--outdir",type=Path, default=Path("plots_by_combo"), help="Output folder with one subfolder per module combination")
    parser.add_argument("--combos", nargs="+", default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    args = parser.parse_args()

    df = load_all_results(args.roots)

    combos = sorted(df["combo"].dropna().unique())
    if args.combos:
        combos = [c for c in combos if c in set(args.combos)]

    datasets = sorted(df["dataset"].dropna().unique())
    if args.datasets:
        datasets = [d for d in datasets if d in set(args.datasets)]

    for combo in combos:
        combo_df = df[df["combo"] == combo]
        for dataset in datasets:
            ds_df = combo_df[combo_df["dataset"] == dataset]
            if ds_df.empty:
                continue

            for model in sorted(ds_df["model"].dropna().unique()):
                model_df = ds_df[ds_df["model"] == model]
                stats_by_mode: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

                for mode in NOISE_MODES:
                    mode_seeds = sorted(
                        int(s)
                        for s in model_df[model_df["noise_mode"] == mode]["seed"].dropna().unique()
                    )
                    if not mode_seeds:
                        continue
                    stats = load_mean_std_curves(
                        roots=args.roots,
                        dataset=dataset,
                        combo=combo,
                        model=model,
                        noise_mode=mode,
                        seeds=mode_seeds,
                    )
                    if stats is not None:
                        stats_by_mode[mode] = stats

                if stats_by_mode:
                    out_file = args.outdir / combo / f"{dataset}_{model}_4noise.png"
                    plot_combo_four_noises(dataset, combo, model, stats_by_mode, out_file)

    print(f"Plots saved under: {args.outdir}")


if __name__ == "__main__":
    main()