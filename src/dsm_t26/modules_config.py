"""Shared module naming and CLI helpers for ENF_Unim_Safe combinations."""

from __future__ import annotations

from typing import List


def get_combo_tag(
    *,
    beta: float = 0.0,
    confidence_shrinkage: bool = False,
    hysteresis_threshold: float = 0.0,
    hysteresis_k: int = 1,
    weighted_novelty: bool = False,
    local_refresh_eta: float = 0.0,
) -> str:
    """Return canonical folder/label tag in fixed M1..M5 order."""
    active: List[str] = []
    if float(beta) > 0.0:
        active.append("M1")
    if bool(confidence_shrinkage):
        active.append("M2")
    if float(hysteresis_threshold) > 0.0 or int(hysteresis_k) > 1:
        active.append("M3")
    if bool(weighted_novelty):
        active.append("M4")
    if float(local_refresh_eta) > 0.0:
        active.append("M5")
    return "+".join(active) if active else "baseline"


def get_result_model_name(base_model_name: str, combo_tag: str) -> str:
    """Return model name with active module suffix (e.g., ENF_Unim_Safe_M2_M4)."""
    if base_model_name != "ENF_Unim_Safe" or combo_tag == "baseline":
        return base_model_name
    suffix = combo_tag.replace("+", "_")
    return f"{base_model_name}_{suffix}"