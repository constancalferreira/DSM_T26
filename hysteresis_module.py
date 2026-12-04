from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class HysteresisController:
    """Limits vector updates at refresh using threshold and consecutive count k"""

    threshold: float = 0.0
    k: int = 1
    streak: int = 0

    def __post_init__(self) -> None:
        if self.threshold < 0.0:
            raise ValueError("hysteresis_threshold must be >= 0.0")
        if self.k < 1:
            raise ValueError("hysteresis_k must be >= 1")

    def reset(self) -> None:
        self.streak = 0

    def apply(self, accepted: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, bool]:
        """
        Decide whether `candidate` replaces `accepted` at a refresh step.

        avg_diff = mean(|candidate - accepted|)
        
        - Increments consecutive count if avg_diff > threshold, else resets to 0.
        - Replaces `accepted` when consecutive count reaches `k`, then resets count to 0.
        - With threshold=0.0 and k=1, any positive average difference replaces immediately.
        """
        acc = np.asarray(accepted, dtype=float)
        cand = np.asarray(candidate, dtype=float)
        if acc.shape != cand.shape:
            raise ValueError(f"Shape mismatch: accepted {acc.shape} vs candidate {cand.shape}")

        avg_diff = float(np.mean(np.abs(cand - acc)))
        if avg_diff > self.threshold:
            self.streak += 1
        else:
            self.streak = 0

        if self.streak >= self.k:
            self.streak = 0
            return cand.copy(), True

        return acc.copy(), False