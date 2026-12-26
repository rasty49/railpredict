from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from railpredict import audit
from railpredict.examples import build_examples
from railpredict.stops import build_stops, connect
from tests.synthetic import write_source

SPLITS = {
    "train": (date(2026, 1, 5), date(2026, 1, 9)),
    "test": (date(2026, 1, 11), date(2026, 1, 12)),
}


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("audit")
    processed, change = write_source(folder)
    build_stops(connect(), processed, change, folder / "stops.parquet", folder / "polls.parquet")
    build_examples(
        connect(), (folder / "stops.parquet").as_posix(), (folder / "polls.parquet").as_posix(),
        folder / "examples", splits=SPLITS, excluded=(),
    )  # fmt: skip
    return folder


@pytest.fixture(scope="module")
def examples(world: Path) -> pd.DataFrame:
    return pd.read_parquet(world / "examples")


def test_second_implementation_agrees_on_every_feature(world: Path, examples: pd.DataFrame) -> None:
    chosen = examples.sample(80, random_state=1)
    rebuilt = audit.recompute_features(
        (world / "stops.parquet").as_posix(), (world / "polls.parquet").as_posix(), chosen,
        first_day=SPLITS["train"][0],
    )  # fmt: skip
    result = audit.compare_features(chosen, rebuilt)
    assert {name: row["equal"] for name, row in result.items()} == dict.fromkeys(result, 1.0)


def test_second_implementation_of_the_usual_change_agrees(
    world: Path, examples: pd.DataFrame
) -> None:
    chosen = examples[examples["split"] == "test"].sample(12, random_state=1)
    assert (chosen["hist_change_n"] > 0).all()
    rebuilt = audit.recompute_usual_change(
        (world / "stops.parquet").as_posix(), (world / "polls.parquet").as_posix(), chosen
    )
    result = audit.compare_features(chosen, rebuilt)
    assert {name: row["equal"] for name, row in result.items()} == dict.fromkeys(result, 1.0)


def test_comparison_reports_a_wrong_feature() -> None:
    stored = pd.DataFrame({"origin_delay": [1.0, 2.0, np.nan, 4.0]})
    rebuilt = pd.DataFrame({"origin_delay": [1.0, 5.0, np.nan, np.nan]})
    assert audit.compare_features(stored, rebuilt) == {
        "origin_delay": {"equal": 0.5, "largest_gap": 3.0}
    }


def test_boundaries_find_overlap(tmp_path: Path, world: Path, examples: pd.DataFrame) -> None:
    clean = audit.boundaries((world / "examples" / "*.parquet").as_posix())
    assert clean["trips_in_two_periods"] == clean["repeated_examples"] == 0
    assert clean["hours_between_periods"][0] > 24

    leaked = examples[examples["split"] == "train"].head(3).assign(split="test")
    pd.concat([examples, leaked]).to_parquet(tmp_path / "leaked.parquet")
    found = audit.boundaries((tmp_path / "leaked.parquet").as_posix())
    assert found["trips_in_two_periods"] >= 1
    assert found["repeated_examples"] == 3
    assert found["hours_between_periods"][0] < 0


def test_funnel_counts_what_the_pipeline_keeps(world: Path, examples: pd.DataFrame) -> None:
    funnel = audit.selection_funnel(
        (world / "stops.parquet").as_posix(), (world / "polls.parquet").as_posix()
    )
    days = pd.to_datetime(funnel["service_date"]).dt.date
    kept = funnel[
        (funnel["outcome"] == "8 evaluated") & days.isin(set(map(_day, examples["service_date"])))
    ]
    assert kept["n"].sum() == len(examples)


def _day(value: pd.Timestamp) -> date:
    return pd.Timestamp(value).date()


def test_funnel_names_the_reason(tmp_path: Path) -> None:
    processed, change = write_source(tmp_path, days=1)
    planned = pd.read_parquet(processed)
    planned.loc[planned["id"].str.startswith("1111-") & (planned["station_name"] == "Essen Hbf"),
                "arrival_is_canceled"] = True  # fmt: skip
    planned.to_parquet(processed)
    seen = pd.read_parquet(change)
    seen[~(seen["id"].str.startswith("2222-") & seen["id"].str.endswith("-7"))].to_parquet(change)
    build_stops(connect(), processed, change, tmp_path / "s.parquet", tmp_path / "p.parquet")
    funnel = audit.selection_funnel(
        (tmp_path / "s.parquet").as_posix(), (tmp_path / "p.parquet").as_posix()
    )
    counts = funnel.groupby("outcome")["n"].sum()
    assert counts["3 departed, then cancelled"] == 3  # one arrival, three horizons
    assert counts["5 arrival not recorded"] == 3


def days(count: int, per_day: int = 50) -> pd.Series:
    return pd.Series(pd.date_range("2026-06-01", periods=count).repeat(per_day)).reset_index(
        drop=True
    )


def test_paired_improvement_on_a_known_gain() -> None:
    rng = np.random.default_rng(0)
    actual = rng.normal(5, 2, 1500)
    frame = pd.DataFrame(
        {
            "service_date": days(30),
            "delay": actual,
            "persistence": actual + 3,
            "boosting": actual + 1,
        }
    )
    result = audit.paired_improvement(frame)
    assert result["change"] == pytest.approx(-2)
    assert result["ci_days"] == pytest.approx((-2, -2))
    assert result["relative_change"] == pytest.approx(-2 / 3)
    assert result["days_improved"] == 30
    assert result["share_better"] == 1


def test_intervals_widen_when_errors_move_together() -> None:
    rng = np.random.default_rng(0)
    level = np.repeat(np.repeat(rng.normal(0, 1, 6), 5), 50)  # stays the same for five days
    values = level + rng.normal(0, 1, 1500)
    by_day = audit.day_bootstrap_mean(values, days(30))
    by_week = audit.block_bootstrap_mean(values, days(30), length=7)
    single = audit._normal_interval(values)
    width = [high - low for low, high in (single, by_day, by_week)]
    assert width[0] < width[1] < width[2]


def test_mse_is_bias_squared_plus_variance() -> None:
    error = np.array([1.0, 2.0, 6.0])
    parts = audit.split_rmse(float(np.sqrt((error**2).mean())), float(error.mean()))
    assert parts["error_variance"] == pytest.approx(error.var())
