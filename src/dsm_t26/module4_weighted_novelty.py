"""Weighted novelty-distance calculations for Module 4."""

from __future__ import annotations

import numpy as np


class Module4WeightedNovelty:
    """Calculate novelty distances using the model's global feature weights."""

    def distances(
        self,
        x: np.ndarray,
        centers: np.ndarray,
        global_mean: np.ndarray,
        feature_weights: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        x = np.asarray(x, dtype=float).ravel()
        centers = np.asarray(centers, dtype=float)
        global_mean = np.asarray(global_mean, dtype=float).ravel()
        feature_weights = np.asarray(feature_weights, dtype=float).ravel()

        if (
            centers.ndim != 2
            or centers.shape[1] != x.size
            or global_mean.shape != x.shape
            or feature_weights.shape != x.shape
        ):
            raise ValueError("M4 distance inputs must have matching feature dimensions.")

        mean_weight = float(np.mean(feature_weights))
        if (
            not np.isfinite(feature_weights).all()
            or np.any(feature_weights < 0.0)
            or not np.isfinite(mean_weight)
            or mean_weight <= 0.0
        ):
            raise ValueError(
                "Feature weights must be finite, non-negative, and non-zero."
            )

        normalized_weights = feature_weights / mean_weight
        dist_centers = np.max(
            np.abs(centers - global_mean) * normalized_weights,
            axis=1,
        )
        dist_x = float(
            np.max(np.abs(x - global_mean) * normalized_weights)
        )
        distances_to_centers = np.max(
            np.abs(centers - x) * normalized_weights,
            axis=1,
        )
        return dist_centers, dist_x, distances_to_centers
