"""
Metrics from the research proposal 
(Shared by experiment scripts, so every condition is measured the same way)

Predictive:
    predictive_metrics()      accuracy and macro-F1, against the clean labels
    summarize_over_seeds()    mean +- std over the seeds
    add_relative_metrics()    delta_acc and inflation ratio R
    clean_cost_vs_baseline()  accuracy loss vs baseline on clean streams (< 1 pp, H3)

Structural, measured during the run with StructuralTracker:
    weight instability (H1), weight-rule correlation (H1),
    number of rules, rule churn (H2), runtime per sample
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score


def predictive_metrics(y_true: np.ndarray, y_pred: np.ndarray, start: int = 0) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)[start:]
    y_pred = np.asarray(y_pred, dtype=int)[start:]
    labels = np.unique(np.concatenate([y_true, y_pred]))
    return {
        "acc": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
    }

def _n_rules(model: Any) -> Optional[int]:
    if hasattr(model, "n_rules_"):
        return int(model.n_rules_)
    if hasattr(model, "rules"):
        return len(model.rules)
    return None


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b).statistic)


class StructuralTracker:

    def __init__(self, model: Any, refresh_every: int = 50, window: int = 100):
        self.refresh_every = int(refresh_every)  
        self.window = int(window)             
        self.n_created = 0
        if hasattr(model, "_create_rule"):
            original_create = model._create_rule

            def counted_create(*args, **kwargs):
                self.n_created += 1
                return original_create(*args, **kwargs)

            model._create_rule = counted_create

        self._n_rules_start = _n_rules(model) or 0
        self._created_before = 0
        self._t0 = 0.0
        self.n_rules_time: List[int] = []        
        self.created_per_step: List[int] = []
        self.step_seconds: List[float] = []

        self.has_weights = hasattr(model, "current_feature_weights")
        self.w_l1: List[float] = []
        self.w_l1_step: List[int] = []
        self._prev_w: Optional[np.ndarray] = None

    def before_update(self, model: Any) -> None:
        self._created_before = self.n_created
        self._t0 = time.perf_counter()

    def after_update(self, model: Any) -> None:
        self.step_seconds.append(time.perf_counter() - self._t0)
        t = len(self.n_rules_time)

        n_rules = _n_rules(model)
        self.n_rules_time.append(-1 if n_rules is None else n_rules)
        self.created_per_step.append(self.n_created - self._created_before)

        if self.has_weights and getattr(model, "K", 0) % self.refresh_every == 0:
            w = np.asarray(model.current_feature_weights, dtype=float).copy()
            if self._prev_w is not None:
                self.w_l1.append(float(np.abs(w - self._prev_w).sum()))
                self.w_l1_step.append(t)
            self._prev_w = w

    def _weight_rule_correlation(self) -> float:
        n_win = len(self.created_per_step) // self.window
        if n_win < 3 or not self.w_l1:
            return float("nan")
        w_change = np.zeros(n_win)
        for step, l1 in zip(self.w_l1_step, self.w_l1):
            k = step // self.window
            if k < n_win:
                w_change[k] += l1
        created = np.add.reduceat(np.asarray(self.created_per_step[: n_win * self.window]),
                                  np.arange(0, n_win * self.window, self.window))
        return _correlation(w_change, created)

    def summary(self) -> Dict[str, float]:
        n = len(self.n_rules_time)
        nan = float("nan")
        has_rules = n > 0 and self.n_rules_time[-1] >= 0

        if has_rules:
            rules_final = int(self.n_rules_time[-1])
            removed = self.n_created - (rules_final - self._n_rules_start)
            rules = {
                "rules_final": rules_final,
                "rules_created": self.n_created,
                "rules_removed": int(removed),
                "churn_per_1000": 1000.0 * (self.n_created + removed) / n,
            }
        else:
            rules = {k: nan for k in ["rules_final", "rules_created", "rules_removed", "churn_per_1000"]}

        weights = {
            "w_l1_mean": float(np.mean(self.w_l1)) if (self.has_weights and self.w_l1) else nan,
            "w_rule_corr": self._weight_rule_correlation() if self.has_weights else nan,
        }
        cost = {"ms_per_sample": 1000.0 * float(np.mean(self.step_seconds)) if n else nan}
        return {**rules, **weights, **cost}


def add_relative_metrics(df: pd.DataFrame, noise_col: str = "noise_level",
                         keys=("dataset", "combo", "model", "seed")) -> pd.DataFrame:
    out = df.copy()
    merge_keys = [k for k in keys if k in df.columns]

    if "noise_mode" in out.columns:
        is_clean = out["noise_mode"] == "clean"
    elif "noise_type" in out.columns:
        is_clean = out["noise_type"] == "clean"
    elif noise_col in out.columns:
        is_clean = out[noise_col] == 0
    else:
        is_clean = (out.get("sigma", 0) == 0) & (out.get("label_rate", 0) == 0)

    clean_sub = out[is_clean]
    if clean_sub.empty or not merge_keys:
        out["acc_clean"] = np.nan
        out["rules_clean"] = np.nan
        out["delta_acc"] = np.nan
        out["inflation_ratio"] = np.nan
        return out

    clean = (
        clean_sub[merge_keys + ["acc", "rules_final"]]
        .drop_duplicates(subset=merge_keys, keep="last")
        .rename(columns={"acc": "acc_clean", "rules_final": "rules_clean"})
    )
    out = out.drop(columns=["acc_clean", "rules_clean"], errors="ignore").merge(clean, on=merge_keys, how="left")
    out["delta_acc"] = out["acc_clean"] - out["acc"]
    out["inflation_ratio"] = out["rules_final"] / out["rules_clean"]
    return out


def clean_cost_vs_baseline(df, baseline: str = "baseline", threshold_pp: float = 1.0,
                           noise_col: str = "noise_level"):
    clean = df[df[noise_col] == 0]
    base = clean[clean["model"] == baseline][["dataset", "seed", "acc"]].rename(columns={"acc": "acc_base"})
    m = clean.merge(base, on=["dataset", "seed"], how="inner")
    m["loss_pp"] = 100.0 * (m["acc_base"] - m["acc"])
    out = m.groupby(["dataset", "model"])["loss_pp"].agg(["mean", "std"]).reset_index()
    out = out.rename(columns={"mean": "loss_pp_mean", "std": "loss_pp_std"})
    out["negligible"] = out["loss_pp_mean"] < threshold_pp
    return out


def summarize_over_seeds(df, metrics=None,
                         group=("dataset", "noise_type", "noise_level", "model")):
    group = [g for g in group if g in df.columns]
    if metrics is None:
        metrics = ["acc", "macro_f1", "delta_acc", "w_l1_mean", "w_rule_corr",
                   "rules_final", "inflation_ratio", "churn_per_1000", "ms_per_sample"]
    metrics = [m for m in metrics if m in df.columns]
    agg = df.groupby(group)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()
