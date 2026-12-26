"""Runs the whole study through the command line on the invented railway."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from railpredict import audit, cli, config, dashboard, examples, experiments, figures, models
from tests.synthetic import write_source

SPLITS = {
    "train": (date(2026, 1, 5), date(2026, 1, 12)),
    "validation": (date(2026, 1, 14), date(2026, 1, 17)),
    "test": (date(2026, 1, 19), date(2026, 1, 22)),
}


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    """Real code and real order of steps, but tiny data, few trees and a temporary folder."""
    root = tmp_path_factory.mktemp("study")
    raw = root / "raw"
    raw.mkdir()
    processed, change = write_source(raw, days=18)
    processed.rename(raw / "processed-2026-01.parquet")
    change.rename(raw / "change-2026-01.parquet")
    with pytest.MonkeyPatch.context() as patch:
        for module in (cli, audit):
            patch.setattr(module, "RAW", raw)
            patch.setattr(module, "INTERIM", root / "interim")
            patch.setattr(module, "PROCESSED", root / "processed")
        patch.setattr(cli, "MONTHS", ("2026-01",))
        patch.setattr(experiments, "PROCESSED", root / "processed")
        patch.setattr(experiments, "EXAMPLES", root / "processed" / "examples")
        patch.setattr(experiments, "MODEL_DIR", root / "models")
        patch.setattr(figures, "MODEL_DIR", root / "models")
        patch.setattr(figures, "FIGURES", root / "figures")
        for module in (experiments, figures, dashboard, audit):
            patch.setattr(module, "REPORTS", root / "reports")
        patch.setattr(audit, "SPLITS", SPLITS)
        patch.setitem(examples.build_examples.__kwdefaults__, "splits", SPLITS)
        patch.setitem(examples.build_examples.__kwdefaults__, "excluded", ())
        patch.setitem(models.BOOSTING, "max_iter", 5)
        patch.setitem(models.BOOSTING, "min_samples_leaf", 5)
        patch.setattr(experiments, "hourly_panel", _small_panel)
        for step in ("build", "tune", "validate", "loss", "importance", "clusters", "test"):
            run(patch, step)
        yield root, patch


def _small_panel(frame: pd.DataFrame) -> pd.DataFrame:
    from railpredict.clusters import hourly_panel

    return hourly_panel(frame, min_stations=1)


def run(patch: pytest.MonkeyPatch, step: str) -> None:
    patch.setattr(sys, "argv", ["railpredict", step])
    cli.main()


def report(root: Path, name: str) -> dict:  # type: ignore[type-arg]
    return json.loads((root / "reports" / f"{name}.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_every_step_writes_a_complete_report(study) -> None:  # type: ignore[no-untyped-def]
    root, _ = study
    result = report(root, "test")
    assert set(result) == {"15", "30", "60"}
    assert {row["model"] for row in result["30"]["models"]} == set(models.MODELS)
    assert len(report(root, "tuning")["results"]) == 4
    assert set(report(root, "importance")["30"]) == set(examples.NUMERIC + examples.CATEGORICAL)
    assert set(report(root, "clusters")["ablation"]) == {"15", "30", "60"}


def test_reported_errors_follow_from_the_saved_predictions(study) -> None:  # type: ignore[no-untyped-def]
    root, _ = study
    for horizon in config.HORIZONS:
        saved = pd.read_parquet(root / "processed" / f"test_predictions_{horizon}.parquet")
        rows = {row["model"]: row for row in report(root, "test")[str(horizon)]["models"]}
        for name in ("persistence", "boosting"):
            assert (saved[name] - saved["delay"]).abs().mean() == pytest.approx(rows[name]["mae"])


def test_second_test_run_is_refused(study) -> None:  # type: ignore[no-untyped-def]
    root, patch = study
    before = (root / "reports" / "test.json").read_bytes()
    with pytest.raises(SystemExit, match="once, by design"):
        run(patch, "test")
    assert (root / "reports" / "test.json").read_bytes() == before


def test_validation_reuses_finished_horizons(study, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    _, patch = study

    def fail(horizon: int) -> None:
        raise AssertionError("trained again")

    monkeypatch.setattr(experiments, "_validate_horizon", fail)
    run(patch, "validate")


def test_audit_confirms_the_small_study(study) -> None:  # type: ignore[no-untyped-def]
    root, patch = study
    run(patch, "audit")
    result = report(root, "audit")
    assert result["boundaries"]["trips_in_two_periods"] == 0
    features = result["recomputed_features"]["features"]
    assert all(row["equal"] == 1 for row in features.values()), features
    fitting = result["30"]["fitting"]
    assert (
        fitting["scaler_means"]["gap"] < 1e-6 < fitting["scaler_means"]["if_other_period_included"]
    )
    assert fitting["forest_imputer_medians"]["gap"] < 1e-6
    assert fitting["historical_median_table"]["share_changed"] == 0
    assert fitting["category_levels_not_in_training"] == {"train_type": [], "station": []}


def test_trace_reproduces_the_stored_forecast(study) -> None:  # type: ignore[no-untyped-def]
    root, _ = study
    stored = pd.read_parquet(root / "processed" / "test_predictions_30.parquet").iloc[7]
    result = audit.trace(stored["id"], 30)
    assert result["forecasts"]["boosting"] == pytest.approx(stored["boosting"])
    stops = result["stops"]
    assert stops["departure_known"].iloc[int(result["features"]["stop_index"]) - 1]
    assert not stops["arrival_known"].iloc[-1]


def test_figures_and_dashboard_are_written(study) -> None:  # type: ignore[no-untyped-def]
    root, patch = study
    run(patch, "figures")
    run(patch, "dashboard")
    assert len(list((root / "figures").glob("*.png"))) == 4
    assert "Test period" in (root / "reports" / "dashboard.html").read_text(encoding="utf-8")


def test_unknown_step_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["railpredict", "publish"])
    with pytest.raises(SystemExit):
        cli.main()
