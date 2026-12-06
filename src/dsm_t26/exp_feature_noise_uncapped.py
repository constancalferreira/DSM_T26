"""Run the feature-noise experiment with no hard rule-count limit.

This wrapper leaves the capped experiment runner unchanged. Rule merging remains
enabled, and the uncapped run writes its own structural metrics and rule-count curves.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

import exp_feature_noise as runner


_original_instantiate_models = runner.instantiate_models
_original_prequential_nf = runner.prequential_nf
_original_savez_compressed = np.savez_compressed
_pending_rule_counts: Optional[np.ndarray] = None


def _instantiate_uncapped_models(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    models = _original_instantiate_models(*args, **kwargs)
    for model_name in ("ENF_Unim_Safe", "ENF_Unim_PA"):
        if model_name in models:
            models[model_name].max_rules = None
    return models


def _prequential_nf_with_rule_metrics(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    global _pending_rule_counts
    result = _original_prequential_nf(*args, **kwargs)
    rule_counts = np.asarray(result["n_rules_time"], dtype=int)
    valid_counts = rule_counts[rule_counts >= 0]
    result["rule_limit"] = "uncapped"
    result["rules_active_mean"] = (
        float(valid_counts.mean()) if valid_counts.size else float("nan")
    )
    result["rules_active_max"] = (
        int(valid_counts.max()) if valid_counts.size else float("nan")
    )
    _pending_rule_counts = rule_counts
    return result


def _savez_with_rule_counts(file: Any, *args: Any, **kwargs: Any) -> None:
    global _pending_rule_counts
    if _pending_rule_counts is not None:
        kwargs["n_rules_time"] = _pending_rule_counts
        _pending_rule_counts = None
    _original_savez_compressed(file, *args, **kwargs)


def main() -> None:
    global _pending_rule_counts
    try:
        runner.instantiate_models = _instantiate_uncapped_models
        runner.prequential_nf = _prequential_nf_with_rule_metrics
        np.savez_compressed = _savez_with_rule_counts
        runner.main()
    finally:
        runner.instantiate_models = _original_instantiate_models
        runner.prequential_nf = _original_prequential_nf
        np.savez_compressed = _original_savez_compressed
        _pending_rule_counts = None


if __name__ == "__main__":
    main()
