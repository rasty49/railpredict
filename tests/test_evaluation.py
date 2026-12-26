from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from railpredict.evaluation import (
    classification_metrics,
    compare,
    conformal_margin,
    day_bootstrap_mean,
    interval_metrics,
    persistence_late_score,
    regression_metrics,
)


def test_regression_metrics_by_hand() -> None:
    result = regression_metrics(np.array([0.0, 10.0]), np.array([1.0, 6.0]))
    assert result["mae"] == 2.5
    assert result["rmse"] == pytest.approx(np.sqrt(8.5))
    assert result["bias"] == -1.5
    assert result["within_2_min"] == 0.5


def test_bootstrap_respects_correlated_days() -> None:
    """1000 trains on 10 days carry the evidence of 10 days, not of 1000 trains."""
    rng = np.random.default_rng(0)
    days = pd.Series(np.repeat(np.arange(10), 100))
    values = rng.normal(0, 1, 10)[days] + rng.normal(0, 0.1, 1000)
    low, high = day_bootstrap_mean(values, days)
    naive_width = 2 * 1.96 * values.std() / np.sqrt(len(values))
    assert low < values.mean() < high
    assert high - low > 4 * naive_width


def test_comparison_is_paired_with_the_reference() -> None:
    frame = pd.DataFrame({"delay": [0.0, 4.0], "service_date": [date(2026, 1, 1)] * 2})
    rows = compare(frame, {"persistence": np.array([1.0, 1.0]), "other": np.array([0.0, 4.0])})
    assert rows[0]["mae_change"] == 0
    assert rows[1]["mae_change"] == -2


def test_conformal_margin_reaches_the_target_on_new_data() -> None:
    rng = np.random.default_rng(1)
    known, new = rng.normal(0, 3, 5000), rng.normal(0, 3, 5000)
    narrow = np.full(5000, 1.0)
    margin = conformal_margin(known, -narrow, narrow, 0.8)
    assert margin > 0
    result = interval_metrics(new, -narrow - margin, narrow + margin)
    assert result["coverage"] == pytest.approx(0.8, abs=0.02)


def test_conformal_margin_can_shrink_wide_intervals() -> None:
    actual = np.linspace(-1, 1, 1001)
    wide = np.full(1001, 10.0)
    assert conformal_margin(actual, -wide, wide, 0.8) < 0


def test_persistence_score_agrees_with_its_rule() -> None:
    delays = np.array([-3.0, 0.0, 5.0, 6.0, 7.0, 90.0])
    score = persistence_late_score(pd.DataFrame({"origin_delay": delays}))
    assert (np.diff(score) > 0).all()
    assert ((score >= 0.5) == (delays >= 6)).all()


def test_classification_metrics_by_hand() -> None:
    late = np.array([True, True, False, False])
    result = classification_metrics(late, np.array([0.9, 0.2, 0.6, 0.1]))
    assert (result["precision"], result["recall"], result["late_share"]) == (0.5, 0.5, 0.5)
