from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from railpredict.clusters import STATE, NetworkState, hourly_panel
from railpredict.examples import build_examples
from railpredict.models import (
    BOOSTING,
    MODELS,
    HistoricalMedian,
    LateClassifier,
    Persistence,
    PersistenceWithHistory,
    boosting,
)
from railpredict.stops import build_stops, connect
from tests.synthetic import STATIONS, write_source
from tests.test_leakage import TEST_SPLITS


@pytest.fixture(autouse=True)
def small_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Few trees: these tests check behaviour, not accuracy."""
    monkeypatch.setitem(BOOSTING, "max_iter", 15)


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pd.DataFrame]:
    folder = tmp_path_factory.mktemp("models")
    stops, polls, out = (folder / name for name in ("stops.parquet", "polls.parquet", "examples"))
    build_stops(connect(), *write_source(folder), stops, polls, stations=STATIONS[2:])
    build_examples(
        connect(), stops.as_posix(), polls.as_posix(), out, splits=TEST_SPLITS, excluded=()
    )
    frame = pd.read_parquet(out)
    return {name: part.reset_index(drop=True) for name, part in frame.groupby("split")}


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_fits_and_never_predicts_the_past(
    data: dict[str, pd.DataFrame], name: str
) -> None:
    model = MODELS[name]().fit(data["train"])
    predicted = model.predict(data["test"])
    assert len(predicted) == len(data["test"])
    assert np.isfinite(predicted).all()
    assert (predicted >= data["test"]["minutes_past_plan"]).all()


def test_models_do_not_read_the_answer(data: dict[str, pd.DataFrame]) -> None:
    """Predictions must be the same when the target column is garbage."""
    hidden = data["test"].assign(delay=-999.0)
    for name, make in MODELS.items():
        model = make().fit(data["train"])
        # Threads add up trees in varying order, which changes the last digits.
        np.testing.assert_allclose(
            model.predict(data["test"]), model.predict(hidden), rtol=1e-9, atol=1e-9, err_msg=name
        )


@pytest.mark.parametrize("name", list(MODELS))
def test_saved_models_predict_the_same(
    data: dict[str, pd.DataFrame], name: str, tmp_path: Path
) -> None:
    model = MODELS[name]().fit(data["train"])
    joblib.dump(model, tmp_path / "model.joblib")
    loaded = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_allclose(loaded.predict(data["test"]), model.predict(data["test"]))


def test_persistence_is_the_current_delay(data: dict[str, pd.DataFrame]) -> None:
    predicted = Persistence().fit(data["train"]).predict(data["test"])
    np.testing.assert_array_equal(predicted, data["test"]["origin_delay"])


def test_unknown_line_falls_back_to_the_overall_median(data: dict[str, pd.DataFrame]) -> None:
    model = HistoricalMedian().fit(data["train"])
    unseen = data["test"].assign(line="RE99", minutes_past_plan=-60.0)
    np.testing.assert_array_equal(model.predict(unseen), data["train"]["delay"].median())


def test_history_is_ignored_when_there_is_none(data: dict[str, pd.DataFrame]) -> None:
    empty = data["test"].assign(hist_change=np.nan, hist_change_n=0)
    np.testing.assert_array_equal(
        PersistenceWithHistory().predict(empty), Persistence().predict(empty)
    )


def test_unseen_categories_are_accepted(data: dict[str, pd.DataFrame]) -> None:
    unseen = data["test"].assign(station="Neustadt", train_type="XYZ")
    assert np.isfinite(boosting().fit(data["train"]).predict(unseen)).all()
    probability = LateClassifier().fit(data["train"]).predict_proba(unseen)
    assert ((probability >= 0) & (probability <= 1)).all()


def test_network_state_uses_only_completed_hours(data: dict[str, pd.DataFrame]) -> None:
    panel = hourly_panel(data["train"], min_stations=1)
    state = NetworkState(2).fit(panel)
    features = state.features(data["train"], panel)
    assert list(features) == STATE
    assert features["state_cluster"].dropna().isin([0, 1]).all()

    example = data["train"].iloc[len(data["train"]) // 2]
    changed = panel.copy()
    changed.loc[changed.index >= example["forecast_time"].floor("h")] += 30
    after = state.features(data["train"], changed).loc[example.name]
    pd.testing.assert_series_equal(features.loc[example.name], after)


def test_hours_with_few_stations_are_dropped(data: dict[str, pd.DataFrame]) -> None:
    full = hourly_panel(data["train"], min_stations=1)
    strict = hourly_panel(data["train"], min_stations=3)
    assert 0 < len(strict) < len(full)
    assert (strict.notna().sum(axis=1) >= 3).all()
