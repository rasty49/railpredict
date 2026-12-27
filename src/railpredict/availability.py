"""What did a forecast really know? Training and validation data only, never the test month.

An independent AI audit found that version 1 used later station reports to decide which arrivals of
other trains counted as known (see ``examples.py``). This study measures how much that matters
in May 2026, with two corrected rules and with no information about other trains at all.
"""

from __future__ import annotations

import shutil
from typing import Any

import joblib
import numpy as np
import pandas as pd

from railpredict.audit import block_bootstrap_mean
from railpredict.config import (
    HORIZONS,
    INTERIM,
    KNOWN_AFTER_MIN,
    PROCESSED,
    RAW,
    SPLITS,
)
from railpredict.evaluation import regression_metrics
from railpredict.examples import OTHER_TRAINS, Context, build_examples
from railpredict.experiments import EXAMPLES, MODEL_DIR, _write
from railpredict.models import Array, Persistence, boosting
from railpredict.stops import _utc, connect

PARTS = ("train", "validation")
CORRECTED: tuple[Context, ...] = ("recorded", "archived")
KEYS = ["id", "horizon"]
MONTH = "2026-05"


def availability_study() -> dict[str, Any]:
    for context in CORRECTED:
        target = PROCESSED / f"examples-{context}"
        if not target.exists():
            unfinished = PROCESSED / f"unfinished-{context}"
            build_examples(
                connect("8GB", 6),
                f"{INTERIM.as_posix()}/stops-*.parquet",
                f"{INTERIM.as_posix()}/polls-*.parquet",
                unfinished,
                splits={name: SPLITS[name] for name in PARTS},
                context=context,
            )
            shutil.move(unfinished, target)
            print(f"{context}: examples built", flush=True)
    return _write(
        "availability",
        {str(horizon): _horizon(horizon) for horizon in HORIZONS} | {"archive": _archive()},
    )


def _read(folder: Any, horizon: int, split: str) -> pd.DataFrame:
    chosen = [("horizon", "==", horizon), ("split", "==", split)]
    frame = pd.read_parquet(folder, filters=chosen)
    return frame.sort_values(["forecast_time", "id"], ignore_index=True)


def _horizon(horizon: int) -> dict[str, Any]:
    saved = joblib.load(MODEL_DIR / f"horizon_{horizon}.joblib")["models"]["boosting"]
    valid = _read(EXAMPLES, horizon, "validation")
    train = _read(EXAMPLES, horizon, "train")
    predictions: dict[str, Array] = {
        "persistence": Persistence().predict(valid),
        "version_1": saved.predict(valid),
    }
    inputs = {}
    for context in CORRECTED:
        folder = PROCESSED / f"examples-{context}"
        now, past = _read(folder, horizon, "validation"), _read(folder, horizon, "train")
        _same_except_context(valid, now)
        _same_except_context(train, past)
        inputs[context] = _differences(valid, now)
        predictions[f"version_1_model_{context}_inputs"] = saved.predict(now)
        predictions[context] = boosting().fit(past).predict(now)
    predictions["own_train_only"] = (
        boosting().fit(_without_others(train)).predict(_without_others(valid))
    )

    actual = valid["delay"].to_numpy(float)
    errors = {name: np.abs(values - actual) for name, values in predictions.items()}
    report: dict[str, Any] = {"rows": len(valid), "changed_inputs": inputs, "methods": {}}
    for name, values in predictions.items():
        report["methods"][name] = regression_metrics(actual, values) | {
            f"minus_{other}": {
                "mae": float((errors[name] - errors[other]).mean()),
                "ci": block_bootstrap_mean(
                    errors[name] - errors[other], valid["service_date"], length=7
                ),
            }
            for other in ("persistence", "version_1")
        }
    print(horizon, {n: round(m["mae"], 4) for n, m in report["methods"].items()}, flush=True)
    return report


def _same_except_context(old: pd.DataFrame, new: pd.DataFrame) -> None:
    """Same forecasts, same targets, same other features. Only the context may differ."""
    pd.testing.assert_frame_equal(old.drop(columns=OTHER_TRAINS), new.drop(columns=OTHER_TRAINS))


def _differences(old: pd.DataFrame, new: pd.DataFrame) -> dict[str, float]:
    x, y = old[OTHER_TRAINS], new[OTHER_TRAINS]
    differs = ~(np.isclose(x.astype(float), y.astype(float), equal_nan=True))
    return {
        "forecasts_with_a_changed_input": float(differs.any(axis=1).mean()),
        "forecasts_without_recent_arrivals_before": float((x["station_arrivals_60"] == 0).mean()),
        "forecasts_without_recent_arrivals_after": float((y["station_arrivals_60"] == 0).mean()),
    }


def _without_others(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(**dict.fromkeys(OTHER_TRAINS, 0.0))


def _archive() -> dict[str, Any]:
    """How much had the archive itself recorded when the forecast was made?"""
    con = connect()
    change = (RAW / f"change-{MONTH}.parquet").as_posix()
    stops = (INTERIM / f"stops-{MONTH}.parquet").as_posix()
    examples = f"read_parquet('{EXAMPLES.as_posix()}/*.parquet') WHERE split = 'validation'"
    row = con.execute(f"""
        WITH origins AS (
            SELECT DISTINCT trip || '-' || stop_index AS id, forecast_time FROM {examples}
        ),
        seen AS (
            SELECT o.id, o.forecast_time, count(c.id) > 0 AS known FROM origins o
            LEFT JOIN '{change}' c ON c.id = o.id AND c.departure_change_time IS NOT NULL
                AND c.snapshot_timestamp <= o.forecast_time
                AND c.snapshot_timestamp >= o.forecast_time - INTERVAL {KNOWN_AFTER_MIN} MINUTE
            GROUP BY ALL
        )
        SELECT count(*), count(*) FILTER (known) FROM seen""").fetchone()
    assert row is not None
    cancelled = con.execute(f"""
        WITH pairs AS ({_cancelled_targets(stops)}),
        notice AS (
            SELECT id, {_utc("min(arrival_cancellation_time)")} AS decided,
                min(snapshot_timestamp) FILTER (arrival_cancellation_time IS NOT NULL) AS recorded
            FROM '{change}' WHERE id IN (SELECT id FROM pairs) GROUP BY id
        )
        SELECT horizon, count(*) AS cancelled, count(*) FILTER (decided IS NULL) AS no_time,
            count(*) FILTER (decided <= forecast_time) AS decided_before,
            count(*) FILTER (decided > forecast_time) AS decided_after,
            count(*) FILTER (recorded <= forecast_time) AS recorded_before
        FROM pairs LEFT JOIN notice USING (id) GROUP BY horizon ORDER BY horizon""").df()
    return {
        "month": MONTH,
        "departures": int(row[0]),
        "departures_recorded_by_forecast_time": int(row[1]),
        "cancelled_targets": cancelled.to_dict("records"),
    }


def _cancelled_targets(stops: str) -> str:
    """Forecasts that would exist if the target stop had not been cancelled."""
    start, end = SPLITS["validation"]
    parts = [
        f"""SELECT t.id, {horizon} AS horizon,
                o.d_final + INTERVAL {KNOWN_AFTER_MIN} MINUTE AS forecast_time
            FROM '{stops}' t JOIN '{stops}' o ON o.trip = t.trip AND o.idx < t.idx
            WHERE t.is_target AND t.a_cancelled AND t.service_date BETWEEN '{start}' AND '{end}'
                AND epoch(t.a_plan) - epoch(o.d_plan) BETWEEN {low * 60} AND {high * 60}
            QUALIFY row_number() OVER (PARTITION BY t.id ORDER BY
                abs(epoch(t.a_plan) - epoch(o.d_plan) - {horizon * 60}), o.idx DESC) = 1
                AND o.d_observed AND NOT o.d_cancelled"""
        for horizon, (low, high) in HORIZONS.items()
    ]
    return " UNION ALL ".join(f"({part})" for part in parts)
