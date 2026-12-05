"""M3 Safe model with Module 4 weighted novelty distances."""

from __future__ import annotations

import numpy as np

from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe


class EvolvingNeuroFuzzyUnimSafeM4(EvolvingNeuroFuzzyUnimSafe):
    """Keep Module 3 hysteresis and weight novelty distances with feature weights."""

    def _update_one(self, x: np.ndarray, y: int) -> None:
        x = np.asarray(x, dtype=float).ravel()

        if self.K == 0:
            self.global_mean = x.copy()
            self.global_X2 = float(np.sum(x**2))
            self.K = 1
            self._create_rule(x, y, sigma=1.0)
            self.sep_buffer.add(x, y)
            return

        t = self.K + 1
        self.global_mean = (self.global_mean * (t - 1) + x) / t
        self.global_X2 = (
            self.global_X2 * (t - 1) + float(np.sum(x**2))
        ) / t
        self.K = t

        mean_norm2 = float(np.sum(self.global_mean**2))
        vc = float(np.sqrt(max(2.0 * (self.global_X2 - mean_norm2), 1e-12)))
        sigma_global = vc / 2.0

        if self.n_rules_ == 0:
            self._create_rule(x, y, sigma=sigma_global)
            self.sep_buffer.add(x, y)
            return

        weights = np.asarray(self.current_feature_weights, dtype=float)
        mean_weight = float(np.mean(weights))
        if (
            not np.isfinite(weights).all()
            or np.any(weights < 0.0)
            or not np.isfinite(mean_weight)
            or mean_weight <= 0.0
        ):
            raise ValueError("Feature weights must be finite, non-negative, and non-zero.")
        normalized_weights = weights / mean_weight

        centers = np.stack([rule.center for rule in self.rules], axis=0)
        dist_centers = np.max(
            np.abs(centers - self.global_mean) * normalized_weights,
            axis=1,
        )
        dist_x = float(
            np.max(np.abs(x - self.global_mean) * normalized_weights)
        )

        if float(np.min(dist_centers)) > dist_x or float(np.max(dist_centers)) < dist_x:
            self._create_rule(x, y, sigma=sigma_global)
            self._maybe_merge_last_rule()
        else:
            chebyshev_distances = np.max(
                np.abs(centers - x) * normalized_weights,
                axis=1,
            )
            idx = int(np.argmin(chebyshev_distances))
            nearest_distance = float(chebyshev_distances[idx])
            if nearest_distance < sigma_global:
                rule = self.rules[idx]
                new_support = rule.support + 1
                rule.center = (rule.center * rule.support + x) / float(new_support)
                rule.support = new_support
                rule.sigma = (
                    0.8 * rule.sigma + 0.2 * sigma_global
                    if rule.sigma > 0
                    else sigma_global
                )
            else:
                self._create_rule(x, y, sigma=sigma_global)
                self._maybe_merge_last_rule()

        self._safe_update_consequents(x, y)
        self.sep_buffer.add(x, y)
        if self.K % 50 == 0:
            candidate_weights = self.sep_buffer.compute_feature_weights()
            self.current_feature_weights, replaced = self._weight_hysteresis.apply(
                self.current_feature_weights,
                candidate_weights,
            )
            if replaced:
                self.hysteresis_replacement += 1
