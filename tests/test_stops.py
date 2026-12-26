from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from railpredict.stops import build_stops, connect
from tests.synthetic import write_source


def run(folder: Path) -> pd.DataFrame:
    build_stops(
        connect(), folder / "processed.parquet", folder / "change.parquet",
        folder / "stops.parquet", folder / "polls.parquet",
    )  # fmt: skip
    return pd.read_parquet(folder / "stops.parquet").set_index("id").sort_index()


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    write_source(tmp_path, days=1)
    return tmp_path


def test_last_snapshot_wins_and_times_are_utc(folder: Path) -> None:
    stops = run(folder)
    first = stops.loc["1111-2601050600-1"]
    assert first["d_plan"] == pd.Timestamp("2026-01-05 05:01")  # 06:01 in Germany
    assert (first["d_final"] - first["d_plan"]) < pd.Timedelta(minutes=20)
    assert first["d_observed"]
    assert str(first["service_date"])[:10] == "2026-01-05"


def test_value_seen_only_before_the_event_is_not_an_observation(folder: Path) -> None:
    change = pd.read_parquet(folder / "change.parquet")
    keep = change.groupby("id")["snapshot_timestamp"].transform("min")
    change[change["snapshot_timestamp"] == keep].to_parquet(folder / "change.parquet")
    stops = run(folder)
    assert not stops["a_observed"].any()
    assert not stops["d_observed"].any()


def test_stop_without_live_data_is_unknown_not_punctual(folder: Path) -> None:
    change = pd.read_parquet(folder / "change.parquet")
    missing = "1111-2601050600-5"
    change[change["id"] != missing].to_parquet(folder / "change.parquet")
    row = run(folder).loc[missing]
    assert pd.isna(row["a_final"])
    assert not row["a_observed"]


def test_buses_and_unplanned_stops_are_dropped(folder: Path) -> None:
    planned = pd.read_parquet(folder / "processed.parquet")
    bus = planned["id"].str.startswith("1111-")
    extra = planned["id"].str.startswith("2222-") & (planned["train_line_station_num"] == 3)
    planned.loc[bus, "train_type"] = "Bus"
    planned.loc[extra, "is_additional_stop"] = True
    planned.to_parquet(folder / "processed.parquet")
    ids = run(folder).index
    assert not ids.str.startswith("1111-").any()
    assert ids.str.startswith("2222-").sum() == 6
