"""The most important tests of this project: features must not know the future."""

from __future__ import annotations

from datetime import date
from itertools import pairwise
from pathlib import Path

import pandas as pd
import pytest

from railpredict.config import KNOWN_AFTER_MIN, SPLITS
from railpredict.examples import (
    CATEGORICAL,
    NUMERIC,
    OTHER_TRAINS,
    TARGET,
    Context,
    build_examples,
)
from railpredict.stops import build_stops, connect
from tests.synthetic import write_source

TEST_SPLITS = {
    "train": (date(2026, 1, 5), date(2026, 1, 9)),
    "test": (date(2026, 1, 11), date(2026, 1, 12)),
}
FEATURES = NUMERIC + CATEGORICAL


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("world")
    processed, change = write_source(folder)
    build_stops(connect(), processed, change, folder / "stops.parquet", folder / "polls.parquet")
    return folder


def examples(world: Path, stops: pd.DataFrame | None = None) -> pd.DataFrame:
    source = world / "stops.parquet"
    if stops is not None:
        source = world / "changed.parquet"
        stops.to_parquet(source)
    out = world / "examples"
    build_examples(
        connect(), source.as_posix(), (world / "polls.parquet").as_posix(), out,
        splits=TEST_SPLITS, excluded=(),
    )  # fmt: skip
    return pd.read_parquet(out).sort_values(["id", "horizon"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def baseline(world: Path) -> pd.DataFrame:
    return examples(world)


def test_examples_exist_and_history_is_filled(baseline: pd.DataFrame) -> None:
    assert set(baseline["horizon"]) == {15, 30, 60}
    assert set(baseline["split"]) == {"train", "test"}
    late = baseline[baseline["split"] == "test"]
    filled = late[NUMERIC].notna().mean()
    assert (filled > 0.5).all(), filled[filled <= 0.5]


@pytest.mark.parametrize("position", [0.05, 0.3, 0.5, 0.7, 0.9, 0.99])
def test_changing_the_future_changes_no_feature(
    world: Path, baseline: pd.DataFrame, position: float
) -> None:
    """Shift every time that became known after a forecast. Its features must not move."""
    ordered = baseline.sort_values("forecast_time")
    chosen = ordered.iloc[int(position * (len(ordered) - 1))]
    now = chosen["forecast_time"]

    stops = pd.read_parquet(world / "stops.parquet")
    known_after = pd.Timedelta(minutes=KNOWN_AFTER_MIN)
    for column in ("a_final", "d_final"):
        future = stops[column] + known_after > now
        assert future.any()
        stops.loc[future, column] += pd.Timedelta(minutes=37)
    changed = examples(world, stops)

    # Every forecast made up to this moment, not just the chosen one.
    keys = ["id", "horizon"]
    before = baseline[baseline["forecast_time"] <= now].set_index(keys)
    after = changed.set_index(keys).loc[before.index]
    pd.testing.assert_frame_equal(before[FEATURES], after[FEATURES])
    assert chosen[TARGET] + 37 == after.loc[(chosen["id"], chosen["horizon"]), TARGET]


def test_later_cancellations_change_no_feature(world: Path, baseline: pd.DataFrame) -> None:
    """Every second stop after noon is cancelled. Forecasts made before noon must not know."""
    noon = pd.Timestamp("2026-01-12 12:00")
    stops = pd.read_parquet(world / "stops.parquet")
    later = stops[["a_final", "d_final"]].min(axis=1) + pd.Timedelta(minutes=KNOWN_AFTER_MIN) > noon
    chosen = later & (stops.index % 2 == 0)
    assert chosen.any()
    stops.loc[chosen, ["a_cancelled", "d_cancelled"]] = True
    keys = ["id", "horizon"]
    after = examples(world, stops).set_index(keys)
    before = baseline[baseline["forecast_time"] <= noon].set_index(keys)
    both = before.index.intersection(after.index)
    assert 100 < len(both) < len(before), "some targets are cancelled, most are not"
    pd.testing.assert_frame_equal(before.loc[both, FEATURES], after.loc[both, FEATURES])


def test_changing_the_past_does_change_features(world: Path, baseline: pd.DataFrame) -> None:
    """Shows that the test above can fail at all."""
    stops = pd.read_parquet(world / "stops.parquet")
    stops["a_final"] += pd.Timedelta(minutes=5)
    changed = examples(world, stops)
    for feature in ("station_mean_delay_60", "line_last_delay", "hist_line_delay"):
        assert not baseline[feature].equals(changed[feature]), feature


NOW = pd.Timestamp("2026-01-12 12:24")
NEXT_REPORT = pd.Timestamp("2026-01-12 17:51")


@pytest.fixture(scope="module")
def quiet_world(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, pd.DataFrame]:
    """Four reports a day, as in the real source."""
    folder = tmp_path_factory.mktemp("quiet")
    processed, change = write_source(folder, four_reports_a_day=True)
    return folder, processed, pd.read_parquet(change)


def rebuilt(
    quiet_world: tuple[Path, Path, pd.DataFrame], reports: pd.DataFrame, context: Context
) -> pd.DataFrame:
    """Forecasts made until 12:24, from the raw reports."""
    folder, processed, _ = quiet_world
    stops, polls, change = (folder / f"{name}.parquet" for name in ("stops", "polls", "reports"))
    reports.to_parquet(change)
    build_stops(connect(), processed, change, stops, polls)
    build_examples(
        connect(), stops.as_posix(), polls.as_posix(), folder / "examples",
        splits=TEST_SPLITS, excluded=(), context=context,
    )  # fmt: skip
    found = pd.read_parquet(folder / "examples").set_index(["id", "horizon"]).sort_index()
    return found[found["forecast_time"] <= NOW]


def changed_features(before: pd.DataFrame, after: pd.DataFrame) -> set[str]:
    both = before.index.intersection(after.index)
    assert len(both) > 100
    x, y = before.loc[both, FEATURES], after.loc[both, FEATURES]
    return {name for name in FEATURES if not x[name].equals(y[name])}


@pytest.mark.parametrize(
    ("context", "expected"),
    [("screened", set(OTHER_TRAINS)), ("recorded", set()), ("archived", set())],
)
def test_a_later_report_changes_no_feature(
    quiet_world: tuple[Path, Path, pd.DataFrame], context: Context, expected: set[str]
) -> None:
    """The next report comes 30 minutes later and says the same. Found by an independent AI audit:
    in version 1 ("screened"), this changes what earlier forecasts knew about other trains."""
    reports = quiet_world[2]
    late = reports.copy()
    late.loc[late["snapshot_timestamp"] == NEXT_REPORT, "snapshot_timestamp"] += pd.Timedelta(
        "30min"
    )
    before = rebuilt(quiet_world, reports, context)
    assert changed_features(before, rebuilt(quiet_world, late, context)) == expected


@pytest.mark.parametrize(("context", "same"), [("recorded", False), ("archived", True)])
def test_only_the_strict_context_works_without_later_reports(
    quiet_world: tuple[Path, Path, pd.DataFrame], context: Context, same: bool
) -> None:
    """Keep later reports for one train only. "recorded" then misses other trains: it assumes
    that somebody knew their times, although the archive learned them later."""
    reports = quiet_world[2]
    before = rebuilt(quiet_world, reports, context)
    trip = before.sort_values("forecast_time")["trip"].iloc[-1]
    keep = (reports["snapshot_timestamp"] <= NOW) | reports["id"].str.startswith(trip)
    after = rebuilt(quiet_world, reports[keep], context)
    x, y = (frame[frame["trip"] == trip][OTHER_TRAINS] for frame in (before, after))
    assert len(x) == len(y) > 0
    assert x["line_last_age_min"].notna().all(), "nothing to compare"
    assert x.equals(y) is same


def test_no_trip_is_in_two_splits(baseline: pd.DataFrame) -> None:
    assert (baseline.groupby("trip")["split"].nunique() == 1).all()


def test_real_splits_are_ordered_with_a_gap() -> None:
    periods = list(SPLITS.values())
    for (_, end), (start, _) in pairwise(periods):
        assert (start - end).days >= 2


def test_forecast_is_never_made_after_the_arrival(baseline: pd.DataFrame) -> None:
    """The label must lie after the forecast, or there is nothing to predict."""
    arrival = -baseline["minutes_past_plan"] + baseline[TARGET]
    assert (arrival > 0).all()
