"""Module 5 - Local-weight refresh."""

from __future__ import annotations

import numpy as np


class LocalWeightRefresh:
    """Nudges every rule's stored weights toward the global vector at a refresh."""

    def __init__(self, eta: float = 0.0):
        if not 0.0 <= eta <= 1.0:
            raise ValueError("local_refresh_eta must be in [0, 1]")
        self.eta = float(eta)

    @property
    def enabled(self) -> bool:
        return self.eta > 0.0

    def apply(self, rules, w_global: np.ndarray) -> None:
        w_global = np.asarray(w_global, dtype=float)
        for r in rules:
            r.w = r.w + self.eta * (w_global - r.w)
