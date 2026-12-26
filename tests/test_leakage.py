"""The most important tests of this project: features must not know the future."""

from __future__ import annotations

from datetime import date
from itertools import pairwise
from pathlib import Path

import pandas as pd
import pytest

from railpredict.config import KNOWN_AFTER_MIN, SPLITS
from railpredict.examples import CATEGORICAL, NUMERIC, TARGET, build_examples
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
    out = world / "examples.parquet"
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


def test_changing_the_past_does_change_features(world: Path, baseline: pd.DataFrame) -> None:
    """Shows that the test above can fail at all."""
    stops = pd.read_parquet(world / "stops.parquet")
    stops["a_final"] += pd.Timedelta(minutes=5)
    changed = examples(world, stops)
    for feature in ("station_mean_delay_60", "line_last_delay", "hist_line_delay"):
        assert not baseline[feature].equals(changed[feature]), feature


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
