"""Compare baseline and Module 4 with unlimited rules across all noise modes."""

from __future__ import annotations

import argparse
from pathlib import Path

from exp_label_noise import DATASETS
from exp_module4_all_noise import (
    DATASET_NAMES,
    SEEDS,
    run_experiment,
)


BASE_OUTDIR = Path("results_m4_unlimited_all_noise")
MODEL_NAMES = ["ENF_Unim_Safe", "ENF_Unim_Safe_M4"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DATASET_NAMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--n-max", type=int, default=None)
    parser.add_argument("--outdir", type=Path, default=BASE_OUTDIR)
    parser.add_argument("--hysteresis-threshold", type=float, default=0.0)
    parser.add_argument("--hysteresis-k", type=int, default=1)
    args = parser.parse_args()

    unknown = sorted(set(args.datasets) - set(DATASETS))
    if unknown:
        parser.error(f"Unknown dataset(s): {', '.join(unknown)}")
    if not args.seeds:
        parser.error("Provide at least one seed.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique.")

    summary = run_experiment(
        datasets=args.datasets,
        seeds=args.seeds,
        n_max_override=args.n_max,
        outdir=args.outdir,
        hysteresis_threshold=args.hysteresis_threshold,
        hysteresis_k=args.hysteresis_k,
        model_names=MODEL_NAMES,
        experiment_name="module4_unlimited_all_noise",
        max_rules=None,
    )
    print(f"\nSummary saved under: {args.outdir}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
