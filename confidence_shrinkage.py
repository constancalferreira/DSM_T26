"""Confidence-based shrinkage for feature relevance weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class ConfidenceShrinkage:
    """Shrink feature weights using class support and split-window stability."""

    minority_count_target: float = 10.0
    disagreement_scale: float = 0.8

    def apply(
        self,
        weights: np.ndarray,
        X: np.ndarray,
        labels: np.ndarray,
        compute_weights: Callable[[np.ndarray, np.ndarray], np.ndarray],
        enabled: bool = False,
    ) -> Tuple[np.ndarray, Optional[Dict[str, float | int]]]:
        weights = np.asarray(weights, dtype=float)
        X = np.asarray(X, dtype=float)
        labels = np.asarray(labels, dtype=int)

        if weights.ndim != 1 or X.ndim != 2 or labels.ndim != 1:
            raise ValueError("Weights, samples, and labels must have valid dimensions.")
        if X.shape[0] != labels.size or X.shape[1] != weights.size:
            raise ValueError("Samples, labels, and feature weights must align.")
        if not np.isfinite(weights).all():
            raise ValueError("Feature weights must contain only finite values.")

        if not enabled:
            return weights.copy(), None
        if self.minority_count_target <= 0.0 or self.disagreement_scale <= 0.0:
            raise ValueError("Confidence scales must be greater than zero.")

        split = labels.size // 2
        first_half_weights = np.asarray(
            compute_weights(X[:split], labels[:split]),
            dtype=float,
        )
        second_half_weights = np.asarray(
            compute_weights(X[split:], labels[split:]),
            dtype=float,
        )
        if (
            first_half_weights.shape != weights.shape
            or second_half_weights.shape != weights.shape
        ):
            raise ValueError("All feature-weight vectors must have matching shapes.")
        if not (
            np.isfinite(first_half_weights).all()
            and np.isfinite(second_half_weights).all()
        ):
            raise ValueError("Feature weights must contain only finite values.")

        class_counts = np.unique(labels, return_counts=True)[1]
        supported_counts = class_counts[class_counts >= 2]
        if supported_counts.size < 2:
            minority_count = 0
            sample_confidence = 0.0
        else:
            minority_count = int(supported_counts.min())
            sample_confidence = min(
                1.0,
                minority_count / self.minority_count_target,
            )

        disagreement = float(
            np.mean(np.abs(first_half_weights - second_half_weights))
        )
        stability_confidence = float(
            np.clip(1.0 - disagreement / self.disagreement_scale, 0.0, 1.0)
        )
        confidence = float(sample_confidence * stability_confidence)
        shrunk_weights = (
            confidence * weights
            + (1.0 - confidence) * np.ones_like(weights)
        )
        diagnostics: Dict[str, float | int] = {
            "n_min": minority_count,
            "n_supported_classes": int(supported_counts.size),
            "c_n": float(sample_confidence),
            "c_n_zero": int(sample_confidence == 0.0),
            "c_s": stability_confidence,
            "c": confidence,
        }
        return shrunk_weights, diagnostics