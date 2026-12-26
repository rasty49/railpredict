"""Metrics with uncertainty.

Trains on the same day share weather, staff shortages and blocked tracks. Treating them as
independent would make confidence intervals far too narrow, so whole days are resampled.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, brier_score_loss

from railpredict.models import LATE_MIN

Array = NDArray[np.float64]


def regression_metrics(actual: Array, predicted: Array) -> dict[str, float]:
    error = predicted - actual
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "bias": float(error.mean()),
        "within_2_min": float((np.abs(error) <= 2).mean()),
    }


def day_bootstrap_mean(
    values: Array, days: pd.Series, *, rounds: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95 % interval for a mean, resampling whole days."""
    grouped = pd.DataFrame({"day": days.to_numpy(), "value": values}).groupby("day")["value"]
    totals, counts = grouped.sum().to_numpy(), grouped.count().to_numpy()
    picks = np.random.default_rng(seed).integers(0, len(totals), size=(rounds, len(totals)))
    means = totals[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def compare(
    frame: pd.DataFrame, predictions: dict[str, Array], *, reference: str = "persistence"
) -> list[dict[str, Any]]:
    """Metrics per method, with paired differences to the reference on the same trains."""
    actual = frame["delay"].to_numpy(float)
    reference_error = np.abs(predictions[reference] - actual)
    rows = []
    for name, predicted in predictions.items():
        error = np.abs(predicted - actual)
        row: dict[str, Any] = {"model": name} | regression_metrics(actual, predicted)
        row["mae_ci"] = day_bootstrap_mean(error, frame["service_date"])
        row["mae_change"] = float((error - reference_error).mean())
        row["mae_change_ci"] = day_bootstrap_mean(error - reference_error, frame["service_date"])
        rows.append(row)
    return rows


def classification_metrics(actual_late: NDArray[np.bool_], score: Array) -> dict[str, float]:
    chosen = score >= 0.5
    hits = float((chosen & actual_late).sum())
    return {
        "pr_auc": float(average_precision_score(actual_late, score)),
        # For the persistence score this is only indicative: it ranks, it is no probability.
        "brier": float(brier_score_loss(actual_late, np.clip(score, 0, 1))),
        "precision": hits / max(1.0, float(chosen.sum())),
        "recall": hits / max(1.0, float(actual_late.sum())),
        "late_share": float(actual_late.mean()),
    }


def persistence_late_score(frame: pd.DataFrame) -> Array:
    """The simplest classifier: late now means late then. Ranks by the current delay."""
    delay = frame["origin_delay"].to_numpy(float)
    return np.where(delay >= LATE_MIN, 0.5 + np.minimum(delay, 720) / 1440, 0.0) + np.where(
        delay < LATE_MIN, np.clip(delay + 30, 0, 35) / 80, 0.0
    )


def conformal_margin(actual: Array, low: Array, high: Array, coverage: float) -> float:
    """How much to widen an interval so that it covers enough of a calibration set."""
    miss = np.maximum(low - actual, actual - high)
    level = min(1.0, np.ceil((len(actual) + 1) * coverage) / len(actual))
    return float(np.quantile(miss, level, method="higher"))


def interval_metrics(actual: Array, low: Array, high: Array) -> dict[str, float]:
    return {
        "coverage": float(((actual >= low) & (actual <= high)).mean()),
        "mean_width": float((high - low).mean()),
        "median_width": float(np.median(high - low)),
    }
