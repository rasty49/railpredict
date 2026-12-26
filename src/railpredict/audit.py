"""Checks the finished study. Reads saved artefacts, trains nothing, chooses nothing.

* ``trace``: follows one forecast from the raw records to the published number.
* ``recompute_features``: rebuilds features with separate code that first deletes every
  record from after the forecast.
* ``selection_funnel``: which trains never reach the evaluation, and are they different?
* ``fitted_on_training_only``: compares fitted parameters with training-period statistics.
* ``paired_improvement``: intervals for the gain over persistence from saved predictions.
* ``error_anatomy``: why the best model by MAE is not the best by RMSE.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from railpredict import experiments
from railpredict.config import (
    EXCLUDED_DATES,
    HORIZONS,
    INTERIM,
    KNOWN_AFTER_MIN,
    MAX_ABS_DELAY_MIN,
    MAX_POLL_HOURS,
    PROCESSED,
    RAW,
    REPORTS,
    SPLITS,
)
from railpredict.evaluation import day_bootstrap_mean, regression_metrics
from railpredict.examples import CATEGORICAL, NUMERIC, _minutes
from railpredict.models import SEED, ChangeModel, HistoricalMedian

Array = NDArray[np.float64]
KNOWN = pd.Timedelta(minutes=KNOWN_AFTER_MIN)


# --- One forecast, step by step -------------------------------------------------------


def trace(example_id: str, horizon: int) -> dict[str, Any]:
    """Raw records, features and forecast for one test example, with what was known when."""
    con = duckdb.connect()
    month = f"20{example_id.split('-')[-2][:2]}-{example_id.split('-')[-2][2:4]}"
    trip = example_id.rsplit("-", 1)[0]
    example = con.execute(
        f"SELECT * FROM '{experiments.EXAMPLES.as_posix()}/*.parquet' WHERE id = ? AND horizon = ?",
        [example_id, horizon],
    ).df()
    now = example["forecast_time"].iloc[0]
    stops = con.execute(
        f"""SELECT idx, station, a_plan, a_final, d_plan, d_final, a_observed, d_observed
        FROM '{INTERIM.as_posix()}/stops-{month}.parquet' WHERE trip = ? ORDER BY idx""",
        [trip],
    ).df()
    stops["arrival_known"] = stops["a_final"] + KNOWN <= now
    stops["departure_known"] = stops["d_final"] + KNOWN <= now
    origin = f"{trip}-{example['stop_index'].iloc[0]}"
    polls = con.execute(
        f"""SELECT id, snapshot_timestamp::TIMESTAMP AS polled_utc,
            arrival_change_time::TIMESTAMP AS arrival_local,
            departure_change_time::TIMESTAMP AS departure_local
        FROM '{RAW.as_posix()}/change-{month}.parquet' WHERE id IN (?, ?)
        ORDER BY id, snapshot_timestamp""",
        [origin, example_id],
    ).df()
    saved = joblib.load(experiments.MODEL_DIR / f"horizon_{horizon}.joblib")
    forecast = {name: float(model.predict(example)[0]) for name, model in saved["models"].items()}
    stored = con.execute(
        f"SELECT * FROM '{PROCESSED.as_posix()}/test_predictions_{horizon}.parquet' WHERE id = ?",
        [example_id],
    ).df()
    return {
        "forecast_time_utc": now,
        "raw_polls": polls,
        "stops": stops,
        "features": example[[*NUMERIC, *CATEGORICAL]].iloc[0].to_dict(),
        "forecasts": forecast,
        "stored": stored.iloc[0].to_dict() if len(stored) else {},
        "actual_delay": float(example["delay"].iloc[0]),
    }


# --- Leakage --------------------------------------------------------------------------


def recompute_features(
    stops: str,
    polls: str,
    examples: pd.DataFrame,
    *,
    first_day: date = SPLITS["train"][0],
    excluded: Sequence[date] = EXCLUDED_DATES,
) -> pd.DataFrame:
    """Second implementation of the recorded and historical features, in plain pandas.

    For every example all records that became known after the forecast are deleted before
    anything is computed. Slow and simple on purpose.
    """
    table = _records(stops, polls, examples, first_day, excluded)
    by_trip: dict[Any, Any] = dict(
        iter(table[table["trip"].isin(examples["trip"])].groupby("trip"))
    )
    usable = table[table["is_target"] & table["snap"].notna() & table["a_delay"].notna()]
    by_station: dict[Any, Any] = dict(iter(usable.groupby("eva")))
    rows = [_one(row, by_trip, by_station) for row in examples.itertuples()]
    return pd.DataFrame(rows, index=examples.index)


def _records(
    stops: str, polls: str, examples: pd.DataFrame, first_day: date, excluded: Sequence[date]
) -> pd.DataFrame:
    """The examples' trains plus all arrivals at their stations. ``snap`` marks usable ones."""
    con = duckdb.connect()
    con.register("wanted", examples[["id", "trip"]].drop_duplicates())
    columns = """id, trip, idx, eva, train_type, line, train_number, service_date,
        a_plan, a_final, d_plan, d_final, a_observed AND NOT a_cancelled AS a_ok,
        d_observed AND NOT d_cancelled AS d_ok, is_target, last_snap"""
    table = con.execute(
        f"""WITH s AS (SELECT {columns} FROM read_parquet('{stops}'))
        SELECT * FROM s WHERE trip IN (SELECT trip FROM wanted) OR (is_target AND eva IN
            (SELECT eva FROM s WHERE id IN (SELECT id FROM wanted)))"""
    ).df()
    table = table.sort_values("last_snap", na_position="first").drop_duplicates("id", keep="last")
    days = pd.to_datetime(table["service_date"])
    table = table[(days >= pd.Timestamp(first_day)) & ~days.isin(pd.to_datetime(list(excluded)))]
    # The same definition of a usable arrival as in the pipeline: polled soon after the plan.
    polled = con.execute(f"SELECT DISTINCT eva, snap FROM read_parquet('{polls}')").df()
    table = pd.merge_asof(
        table.dropna(subset="a_plan").sort_values("a_plan"),
        polled.sort_values("snap"),
        left_on="a_plan",
        right_on="snap",
        by="eva",
        direction="forward",
        tolerance=pd.Timedelta(hours=MAX_POLL_HOURS),
    )[["id", "snap"]].merge(table, on="id", how="right")
    for kind in ("a", "d"):
        delay = (table[f"{kind}_final"] - table[f"{kind}_plan"]).dt.total_seconds() / 60
        table[f"{kind}_delay"] = delay.where(
            table[f"{kind}_ok"] & (delay.abs() <= MAX_ABS_DELAY_MIN)
        )
    return table


def recompute_usual_change(
    stops: str,
    polls: str,
    examples: pd.DataFrame,
    *,
    first_day: date = SPLITS["train"][0],
    excluded: Sequence[date] = EXCLUDED_DATES,
) -> pd.DataFrame:
    """Second implementation of ``hist_change``, the feature the models rely on most."""
    table = _records(stops, polls, examples, first_day, excluded)
    con = duckdb.connect()
    rows = []
    row: Any
    for row in examples.itertuples():
        target = table[table["id"] == row.id].iloc[0]
        limit = pd.Timestamp(row.service_date) - pd.Timedelta(days=2)
        past = table[
            table["is_target"]
            & table["snap"].notna()
            & table["a_delay"].notna()
            & (table["eva"] == target["eva"])
            & (table["train_type"] == target["train_type"])
            & (table["line"] == target["line"])
            & (pd.to_datetime(table["service_date"]) <= limit)
        ]
        con.register("past", past[["id", "trip", "idx", "a_plan", "a_final", "a_delay"]])
        earlier = con.execute(
            f"""SELECT p.id, p.a_plan, p.a_final, p.a_delay, o.idx, o.eva, o.d_plan, o.d_final,
                o.d_observed AND NOT o.d_cancelled AS ok, o.id AS origin_id, o.last_snap
            FROM read_parquet('{stops}') o JOIN past p ON o.trip = p.trip AND o.idx < p.idx"""
        ).df()
        origin_eva = table[(table["trip"] == row.trip) & (table["idx"] == row.stop_index)]
        changes = _changes(earlier, str(origin_eva["eva"].iloc[0]))
        rows.append({"hist_change": changes.mean(), "hist_change_n": float(len(changes))})
    return pd.DataFrame(rows, index=examples.index)


def _changes(earlier: pd.DataFrame, origin_eva: str) -> Any:
    """Past delay changes on one section. Each train's origin is picked by timetable first."""
    earlier = earlier.sort_values("last_snap", na_position="first")
    earlier = earlier.drop_duplicates(["id", "origin_id"], keep="last")
    running = (earlier["a_plan"] - earlier["d_plan"]).dt.total_seconds() / 60
    found = []
    for horizon, (low, high) in HORIZONS.items():
        window = earlier[(running >= low) & (running <= high)]
        window = window.assign(distance=(running.loc[window.index] - horizon).abs())
        window = window.sort_values(["distance", "idx"], ascending=[True, False])
        found.append(window.drop_duplicates("id"))
    pairs = pd.concat(found)
    left = (pairs["d_final"] - pairs["d_plan"]).dt.total_seconds() / 60
    good = (
        (pairs["eva"] == origin_eva)
        & pairs["ok"]
        & (left.abs() <= MAX_ABS_DELAY_MIN)
        & (pairs["a_final"] > pairs["d_final"] + KNOWN)
    )
    return (pairs["a_delay"] - left)[good].clip(-15, 60)


def _one(row: Any, by_trip: dict[str, Any], by_station: dict[str, Any]) -> dict[str, float]:
    now = row.forecast_time
    trip = by_trip[row.trip]
    target = trip[trip["id"] == row.id].iloc[0]
    trip = trip[trip["idx"] <= row.stop_index].sort_values("idx")
    left = trip.assign(d_delay=trip["d_delay"].where(trip["d_final"] + KNOWN <= now))
    before = left["d_delay"].to_numpy()
    here = trip.iloc[-1]

    seen = by_station[target["eva"]]
    seen = seen[seen["a_final"] + KNOWN <= now]
    recent = seen[seen["a_final"] + KNOWN > now - pd.Timedelta(minutes=60)]
    line = seen[(seen["train_type"] == row.train_type) & (seen["line"] == row.line)]
    latest = line[line["a_final"] == line["a_final"].max()]
    age = (now - latest["a_final"].max() - KNOWN).total_seconds() / 60 if len(latest) else np.inf
    limit = pd.Timestamp(row.service_date) - pd.Timedelta(days=2)
    past = seen[pd.to_datetime(seen["service_date"]) <= limit]
    usual = past[(past["train_type"] == row.train_type) & (past["line"] == row.line)]
    same = past[
        (past["train_type"] == row.train_type) & (past["train_number"] == target["train_number"])
    ]
    return {
        "origin_delay": before[-1],
        "origin_arrival_delay": here["a_delay"] if here["a_final"] + KNOWN <= now else np.nan,
        "previous_delay": before[-2] if len(before) > 1 else np.nan,
        "second_previous_delay": before[-3] if len(before) > 2 else np.nan,
        "first_delay": before[0],
        "station_arrivals_60": len(recent),
        "station_mean_delay_60": recent["a_delay"].clip(upper=60).mean(),
        "station_late_share_60": (recent["a_delay"] >= 6).mean() if len(recent) else np.nan,
        "line_last_delay": latest["a_delay"].mean() if age <= 180 else np.nan,
        "line_last_age_min": age if age <= 180 else np.nan,
        "hist_line_delay": usual["a_delay"].clip(-15, 60).mean(),
        "hist_train_delay": same["a_delay"].clip(-15, 60).mean(),
    }


def compare_features(stored: pd.DataFrame, rebuilt: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Share of equal values and largest difference per feature."""
    result: dict[str, dict[str, float]] = {}
    for name in map(str, rebuilt.columns):
        a, b = stored[name].to_numpy(float), rebuilt[name].to_numpy(float)
        same = np.isclose(a, b, atol=1e-6) | (np.isnan(a) & np.isnan(b))
        gap = np.abs(a - b)
        result[name] = {
            "equal": float(same.mean()),
            "largest_gap": float(np.nanmax(gap)) if np.isfinite(gap).any() else 0.0,
        }
    return result


def boundaries(examples: str) -> dict[str, Any]:
    """Do periods overlap in trips or in time? When was the last training label known?"""
    con = duckdb.connect()
    table = con.execute(f"""
        SELECT split, min(forecast_time) AS first_forecast,
            max(forecast_time + to_seconds(60 * (delay - minutes_past_plan))) AS last_arrival,
            count(DISTINCT trip) AS trips
        FROM '{examples}' GROUP BY split ORDER BY first_forecast""").df()
    shared = con.execute(f"""
        SELECT count(*) FROM (SELECT trip FROM '{examples}' GROUP BY trip
        HAVING count(DISTINCT split) > 1)""").fetchone()
    repeated = con.execute(f"""
        SELECT count(*) FROM (SELECT id FROM '{examples}' GROUP BY id, horizon
        HAVING count(*) > 1)""").fetchone()
    assert shared
    assert repeated
    ends = table["last_arrival"].shift()
    gaps = ((table["first_forecast"] - ends).dt.total_seconds() / 3600).dropna()
    return {
        "periods": json.loads(table.astype(str).to_json(orient="records")),
        "hours_between_periods": [round(float(gap), 1) for gap in gaps],
        "trips_in_two_periods": int(shared[0]),
        "repeated_examples": int(repeated[0]),
    }


# --- Selection ------------------------------------------------------------------------


def selection_funnel(stops: str, polls: str) -> pd.DataFrame:
    """Follow every scheduled forecast through the filters, in the order they apply.

    Counts each scheduled arrival with an upstream stop in a horizon window. ``origin_delay``
    is known at the forecast time, so it shows whether dropped trains were different.
    """
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'; SET threads=4")
    con.execute(f"""
        CREATE TEMP TABLE s AS SELECT *,
            CASE WHEN d_observed AND NOT d_cancelled THEN {_minutes("d_plan", "d_final")} END
                AS d_delay,
            CASE WHEN a_observed AND NOT a_cancelled THEN {_minutes("a_plan", "a_final")} END
                AS a_delay
        FROM read_parquet('{stops}')
        QUALIFY row_number() OVER (PARTITION BY id ORDER BY last_snap DESC NULLS LAST) = 1""")
    con.execute(f"""
        CREATE TEMP TABLE t AS
        SELECT s.*, coalesce(p.snap <= s.a_plan + INTERVAL {MAX_POLL_HOURS} HOUR, false) AS polled
        FROM (SELECT * FROM s WHERE is_target AND a_plan IS NOT NULL) s
        ASOF LEFT JOIN (SELECT DISTINCT eva, snap FROM read_parquet('{polls}')) p
            ON s.eva = p.eva AND p.snap >= s.a_plan""")
    parts = []
    for horizon, (low, high) in HORIZONS.items():
        running = _minutes("o.d_plan", "t.a_plan")
        parts.append(f"""
            SELECT {horizon} AS horizon, t.service_date, t.polled, t.a_cancelled, t.a_delay,
                t.a_final, o.d_delay, o.d_cancelled, o.d_final
            FROM t JOIN s o ON o.trip = t.trip AND o.idx < t.idx
            WHERE {running} BETWEEN {low} AND {high}
            QUALIFY row_number() OVER (PARTITION BY t.id
                ORDER BY abs({running} - {horizon}), o.idx DESC) = 1""")
    return con.execute(f"""
        SELECT horizon, service_date, CASE
            WHEN NOT polled THEN '1 station not polled in time'
            WHEN d_cancelled THEN '2 cancelled before the forecast'
            WHEN a_cancelled THEN '3 departed, then cancelled'
            WHEN d_delay IS NULL THEN '4 departure not recorded'
            WHEN a_delay IS NULL THEN '5 arrival not recorded'
            WHEN abs(a_delay) > {MAX_ABS_DELAY_MIN} OR abs(d_delay) > {MAX_ABS_DELAY_MIN}
                THEN '6 implausible delay'
            WHEN a_final <= d_final + INTERVAL {KNOWN_AFTER_MIN} MINUTE THEN '7 arrival before forecast'
            ELSE '8 evaluated' END AS outcome,
            count(*) AS n, count(d_delay) AS with_origin, sum(d_delay) AS origin_total,
            count(*) FILTER (d_delay >= 6) AS origin_late
        FROM ({" UNION ALL ".join(parts)}) GROUP BY ALL""").df()


def summarise_funnel(funnel: pd.DataFrame) -> dict[str, Any]:
    report: dict[str, Any] = {}
    days = pd.to_datetime(funnel["service_date"]).dt.date
    for split, (start, end) in SPLITS.items():
        chosen = funnel[(days >= start) & (days <= end)]
        for horizon, part in chosen.groupby("horizon"):
            total = part.groupby("outcome")[
                ["n", "with_origin", "origin_total", "origin_late"]
            ].sum()
            report[f"{split}_{horizon}"] = {
                str(outcome): {
                    "share": round(float(row["n"] / total["n"].sum()), 5),
                    "n": int(row["n"]),
                    "mean_origin_delay": _ratio(row["origin_total"], row["with_origin"]),
                    "late_at_origin": _ratio(row["origin_late"], row["with_origin"]),
                }
                for outcome, row in total.iterrows()
            }
    return report


def _ratio(top: float, bottom: float) -> float | None:
    return round(float(top / bottom), 3) if bottom else None


# --- Fitting --------------------------------------------------------------------------


def fitted_on_training_only(
    models: dict[str, Any], train: pd.DataFrame, other: pd.DataFrame
) -> dict[str, Any]:
    """Recompute what was fitted from training rows and compare with the saved models.

    ``if_other_period_included`` shows how far the value would move with later data, so a
    match is informative.
    """
    linear, forest, median = models["linear"], models["random_forest"], models["historical_median"]
    assert isinstance(linear, ChangeModel)
    assert isinstance(median, HistoricalMedian)
    both = pd.concat([train, other], ignore_index=True)

    def scaler_gap(frame: pd.DataFrame, rows: int) -> float:
        sample = frame.sample(rows, random_state=SEED) if len(frame) > rows else frame
        numbers = sample[NUMERIC].astype(np.float32).astype(float)
        fitted = linear.regressor[0].named_transformers_["n"]
        means = fitted[-1].mean_[: len(NUMERIC)]
        spread = fitted[-1].scale_[: len(NUMERIC)]
        return float(np.abs((numbers.mean().to_numpy() - means) / spread).max())

    def imputer_gap(frame: pd.DataFrame, rows: int) -> float:
        sample = frame.sample(rows, random_state=SEED) if len(frame) > rows else frame
        fitted = forest.regressor[0].statistics_[: len(NUMERIC)]
        return float(np.abs(sample[NUMERIC].astype(np.float32).median().to_numpy() - fitted).max())

    def table_gap(frame: pd.DataFrame) -> float:
        again = HistoricalMedian().fit(frame)._table.astype({"median": float})
        keys = list(HistoricalMedian.KEYS)
        merged = median._table.astype(dict.fromkeys(keys, str)).merge(
            again.astype(dict.fromkeys(keys, str)), on=keys, how="outer", suffixes=("", "_again")
        )
        return float((~np.isclose(merged["median"], merged["median_again"])).mean())

    unseen = {
        name: sorted(set(other[name].astype(str)) - set(linear._encoder._levels[name]))
        for name in CATEGORICAL
    }
    extra = {
        name: sorted(set(linear._encoder._levels[name]) - set(train[name].astype(str)))
        for name in CATEGORICAL
    }
    return {
        "scaler_means": {"gap": scaler_gap(train, 600_000), "if_other_period_included": scaler_gap(both, 600_000)},
        "forest_imputer_medians": {"gap": imputer_gap(train, 200_000), "if_other_period_included": imputer_gap(both, 200_000)},
        "historical_median_table": {"share_changed": table_gap(train), "if_other_period_included": table_gap(both)},
        "category_levels_not_in_training": extra,
        "categories_new_in_other_period": unseen,
    }  # fmt: skip


# --- Uncertainty of the improvement ---------------------------------------------------


def paired_improvement(predictions: pd.DataFrame) -> dict[str, Any]:
    """Gain over persistence on the same trains, with three kinds of interval."""
    actual = predictions["delay"].to_numpy(float)
    base = np.abs(predictions["persistence"].to_numpy(float) - actual)
    model = np.abs(predictions["boosting"].to_numpy(float) - actual)
    change = model - base
    days = predictions["service_date"]
    daily = pd.DataFrame({"day": days, "change": change}).groupby("day")["change"].mean()
    count = len(daily)
    centred = daily.to_numpy() - daily.mean()
    return {
        "forecasts": len(change),
        "days": count,
        "mae_persistence": float(base.mean()),
        "mae_boosting": float(model.mean()),
        "change": float(change.mean()),
        "ci_days": day_bootstrap_mean(change, days, rounds=10_000),
        "ci_weeks": block_bootstrap_mean(change, days, length=7),
        "ci_single_trains_too_narrow": _normal_interval(change),
        "relative_change": float(change.mean() / base.mean()),
        "relative_ci_days": ratio_interval(change, base, days),
        "days_improved": int((daily < 0).sum()),
        "lag_1_autocorrelation": float(
            (centred[1:] * centred[:-1]).sum() / max(float((centred**2).sum()), 1e-12)
        ),
        "share_better": float((change < 0).mean()),
        "share_worse": float((change > 0).mean()),
    }


def block_bootstrap_mean(
    values: Array, days: pd.Series, *, length: int, rounds: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """Resample runs of neighbouring days, because one bad day often follows another."""
    grouped = pd.DataFrame({"day": days.to_numpy(), "value": values}).groupby("day")["value"]
    totals, counts = grouped.sum().to_numpy(), grouped.count().to_numpy()
    size = len(totals)
    starts = np.random.default_rng(seed).integers(0, size, size=(rounds, -(-size // length)))
    picks = ((starts[:, :, None] + np.arange(length)) % size).reshape(rounds, -1)[:, :size]
    means = totals[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def ratio_interval(
    change: Array, base: Array, days: pd.Series, *, rounds: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """95 % interval for the relative change, resampling days."""
    frame = pd.DataFrame({"day": days.to_numpy(), "change": change, "base": base})
    totals = frame.groupby("day")[["change", "base"]].sum().to_numpy()
    picks = np.random.default_rng(seed).integers(0, len(totals), size=(rounds, len(totals)))
    sums = totals[picks].sum(axis=1)
    low, high = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
    return float(low), float(high)


def _normal_interval(values: Array) -> tuple[float, float]:
    half = 1.96 * float(values.std()) / float(np.sqrt(len(values)))
    return float(values.mean()) - half, float(values.mean()) + half


# --- MAE against RMSE -----------------------------------------------------------------


def split_rmse(rmse: float, bias: float) -> dict[str, float]:
    """MSE = bias² + variance of the error."""
    return {"mse": rmse**2, "bias_squared": bias**2, "error_variance": rmse**2 - bias**2}


def error_anatomy(frame: pd.DataFrame, models: dict[str, Any]) -> dict[str, Any]:
    """Where boosting and the forest differ, on the validation period."""
    actual = frame["delay"].to_numpy(float)
    change = actual - frame["origin_delay"].to_numpy(float)
    predicted = {name: models[name].predict(frame) for name in ("boosting", "random_forest")}
    errors = {name: values - actual for name, values in predicted.items()}
    order = np.sort(errors["boosting"] ** 2)[::-1]
    groups = pd.cut(
        change, [-np.inf, -2, 2, 10, np.inf], labels=["recovers", "stable", "grows", "jumps"]
    )
    early = (pd.to_datetime(frame["service_date"]).dt.day <= 15).to_numpy()
    shift = -float(errors["boosting"][early].mean())
    late = ~early
    return {
        "actual_change": {"mean": float(change.mean()), "median": float(np.median(change))},
        "predicted_change_mean": {
            name: float((values - frame["origin_delay"]).mean()) for name, values in predicted.items()
        },
        "squared_error_from_worst_1_percent": float(order[: len(order) // 100].sum() / order.sum()),
        "by_change": {
            str(group): {
                "share": float((groups == group).mean()),
                **{
                    f"{metric}_{name}": regression_metrics(
                        actual[groups == group], predicted[name][groups == group]
                    )[metric]
                    for name in predicted
                    for metric in ("mae", "rmse", "bias")
                },
            }
            for group in ("recovers", "stable", "grows", "jumps")
        },
        "constant_added_to_boosting": {
            "minutes": shift,
            "before": regression_metrics(actual[late], predicted["boosting"][late]),
            "after": regression_metrics(actual[late], predicted["boosting"][late] + shift),
            "random_forest": regression_metrics(actual[late], predicted["random_forest"][late]),
        },
    }  # fmt: skip


# --- Everything -----------------------------------------------------------------------


def run_audit(sample: int = 300) -> dict[str, Any]:
    """All checks on the real data. Takes a few minutes and writes ``reports/audit.json``."""
    pattern = (experiments.EXAMPLES / "*.parquet").as_posix()
    con = duckdb.connect()
    chosen = con.execute(
        f"SELECT * FROM (SELECT * FROM '{pattern}') USING SAMPLE reservoir({sample} ROWS) REPEATABLE (7)"
    ).df()
    few = chosen.head(sample // 10)
    sources = [f"{INTERIM.as_posix()}/{kind}-*.parquet" for kind in ("stops", "polls")]
    rebuilt = recompute_features(sources[0], sources[1], chosen)
    usual = recompute_usual_change(sources[0], sources[1], few)
    report: dict[str, Any] = {
        "boundaries": boundaries(pattern),
        "recomputed_features": {
            "examples": len(chosen),
            "features": compare_features(chosen, rebuilt),
            "usual_change_examples": len(few),
            "usual_change": compare_features(few, usual),
        },
    }  # fmt: skip
    print("features recomputed", flush=True)
    funnels = [
        selection_funnel(path.as_posix(), path.as_posix().replace("stops-", "polls-"))
        for path in sorted(INTERIM.glob("stops-*.parquet"))
    ]
    report["selection"] = summarise_funnel(pd.concat(funnels))
    print("selection checked", flush=True)
    test = json.loads((REPORTS / "test.json").read_text(encoding="utf-8"))
    for horizon in HORIZONS:
        models = joblib.load(experiments.MODEL_DIR / f"horizon_{horizon}.joblib")["models"]
        data = experiments.load(horizon, ["train", "validation"])
        saved = pd.read_parquet(PROCESSED / f"test_predictions_{horizon}.parquet")
        rows = {row["model"]: row for row in test[str(horizon)]["models"]}
        report[str(horizon)] = {
            "fitting": fitted_on_training_only(models, data["train"], data["validation"]),
            "improvement": paired_improvement(saved),
            "test_mse_parts": {
                name: split_rmse(rows[name]["rmse"], rows[name]["bias"])
                for name in ("boosting", "random_forest", "persistence")
            },
            "anatomy": error_anatomy(data["validation"], models),
        }
        print(f"{horizon} minutes checked", flush=True)
    return experiments._write("audit", report)


def show_trace(example_id: str = "", horizon: int = 30) -> None:
    """Print a trace. Without an id, takes the first late train to Bochum from 10 June that has made some stops."""
    if not example_id:
        found = (
            duckdb.connect()
            .execute(f"""
            SELECT id FROM '{(experiments.EXAMPLES / "*.parquet").as_posix()}'
            WHERE station = 'Bochum Hbf' AND stop_index >= 4 AND horizon = {horizon}
                AND service_date >= DATE '2026-06-10' AND origin_delay >= 6
            ORDER BY forecast_time LIMIT 1""")
            .fetchall()
        )
        assert found
        example_id = str(found[0][0])
    result = trace(example_id, horizon)
    print(f"example {example_id}, {horizon} minutes ahead")
    for name, value in result.items():
        text = value.to_string(index=False) if isinstance(value, pd.DataFrame) else value
        print(f"\n{name}:\n{text}")
