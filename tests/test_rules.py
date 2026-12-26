"""The rules of the study. Breaking one would change the result without any error."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from railpredict import config
from railpredict.examples import build_examples
from railpredict.models import PersistenceWithHistory, SectionMedian
from railpredict.stops import build_stops, connect
from tests.synthetic import write_source
from tests.test_leakage import TEST_SPLITS


def test_protocol_values_are_pinned() -> None:
    """Literal copies from docs/protocol.md. Change them only for a new study."""
    assert config.KNOWN_AFTER_MIN == 2
    assert config.MAX_POLL_HOURS == 6
    assert config.HORIZONS == {15: (10, 20), 30: (25, 35), 60: (50, 70)}
    assert {
        "train": (date(2025, 12, 14), date(2026, 4, 29)),
        "validation": (date(2026, 5, 1), date(2026, 5, 30)),
        "test": (date(2026, 6, 1), date(2026, 6, 30)),
    } == config.SPLITS
    assert (date(2026, 3, 29),) == config.EXCLUDED_DATES
    assert len(config.TARGET_STATIONS) == 55


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("rules")
    processed, change = write_source(folder)
    build_stops(connect(), processed, change, folder / "stops.parquet", folder / "polls.parquet")
    return folder


def build(
    world: Path, stops: pd.DataFrame | None = None, polls: pd.DataFrame | None = None
) -> pd.DataFrame:
    paths = {}
    for name, changed in (("stops", stops), ("polls", polls)):
        paths[name] = world / f"{name}.parquet"
        if changed is not None:
            paths[name] = world / f"{name}-changed.parquet"
            changed.to_parquet(paths[name])
    out = world / "examples"
    build_examples(
        connect(), paths["stops"].as_posix(), paths["polls"].as_posix(), out,
        splits=TEST_SPLITS, excluded=(),
    )  # fmt: skip
    return pd.read_parquet(out).set_index(["id", "horizon"])


def test_missing_origin_drops_the_forecast(world: Path) -> None:
    """Moving to another origin would prefer stops that happen to have data."""
    stops, before = pd.read_parquet(world / "stops.parquet"), build(world)
    key = before.index[len(before) // 2]
    trip, origin = before.loc[key, ["trip", "stop_index"]]
    stops.loc[(stops["trip"] == trip) & (stops["idx"] == origin), "d_observed"] = False
    assert key not in build(world, stops).index


def test_forecast_values_are_not_accepted_as_arrivals(world: Path) -> None:
    stops, before = pd.read_parquet(world / "stops.parquet"), build(world)
    stop_id = before.index[len(before) // 2][0]
    stops.loc[stops["id"] == stop_id, "a_observed"] = False
    assert stop_id not in build(world, stops).index.get_level_values("id")


def test_poll_rule_looks_at_the_plan_only(world: Path) -> None:
    """Six hours after the real arrival would keep late trains and drop punctual ones."""
    stops, before = pd.read_parquet(world / "stops.parquet"), build(world)
    stop_id = before[before["delay"] >= 5].index[0][0]
    stop = stops[stops["id"] == stop_id].iloc[0]
    polls = pd.read_parquet(world / "polls.parquet")
    others = polls[polls["eva"] != stop["eva"]]

    def polled_after(minutes: int) -> bool:
        snap = stop["a_plan"] + pd.Timedelta(minutes=minutes)
        single = pd.DataFrame({"eva": [stop["eva"]], "snap": [snap]})
        found = build(world, polls=pd.concat([others, single]))
        return stop_id in found.index.get_level_values("id")

    assert polled_after(359)
    assert not polled_after(362)


def test_usual_change_is_added_and_shrunk() -> None:
    frame = pd.DataFrame(
        {
            "origin_delay": [3.0, 3.0],
            "hist_change": [2.0, -4.0],
            "hist_change_n": [20, 60],
            "minutes_past_plan": [-60.0, -60.0],
        }
    )
    # 3 + 2 * 20/40 and 3 - 4 * 60/80
    np.testing.assert_allclose(PersistenceWithHistory().predict(frame), [4.0, 0.0])


def section(changes: list[float], *, origin: str = "A", delay: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "train_type": "RE", "line": "1", "origin": origin, "station": "B",
            "origin_delay": delay, "delay": [delay + change for change in changes],
            "minutes_past_plan": -60.0,
        }
    )  # fmt: skip


def test_section_median_uses_the_band_then_the_section_then_nothing() -> None:
    train = pd.concat(
        [
            section([0.0] * 11 + [30.0] * 9),  # median 0, mean 13.5
            section([-4.0] * 40, delay=8.0),
            section([5.0] * 19, origin="C"),  # one train too few
        ]
    )
    model = SectionMedian().fit(train)

    def forecast(origin: str, delay: float) -> float:
        return float(model.predict(section([0.0], origin=origin, delay=delay))[0])

    assert forecast("A", 1.0) == 1.0
    assert forecast("A", 8.0) == 4.0
    assert forecast("A", 50.0) == 46.0, "no train was that late, so the whole section decides"
    assert forecast("C", 1.0) == 1.0
    assert forecast("unknown", 7.0) == 7.0
