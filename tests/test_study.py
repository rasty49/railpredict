"""Runs the whole study through the command line on the invented railway."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import pytest

from railpredict import (
    audit,
    availability,
    cli,
    config,
    dashboard,
    examples,
    experiments,
    figures,
    findings,
    lookup,
    models,
)
from tests.synthetic import write_source

joblib_load = joblib.load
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
        patch.setattr(findings, "PROCESSED", root / "processed")
        patch.setattr(lookup, "INTERIM", root / "interim")
        patch.setattr(lookup, "MODEL_DIR", root / "models")
        for name, value in {
            "RAW": raw, "INTERIM": root / "interim", "PROCESSED": root / "processed",
            "EXAMPLES": root / "processed" / "examples", "MODEL_DIR": root / "models",
            "SPLITS": SPLITS, "MONTH": "2026-01",
        }.items():  # fmt: skip
            patch.setattr(availability, name, value)
        for module in (experiments, figures, dashboard, audit, findings):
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


def test_frozen_models_cannot_be_replaced(study) -> None:  # type: ignore[no-untyped-def]
    root, patch = study
    before = (root / "models" / "horizon_30.joblib").read_bytes()
    with pytest.raises(SystemExit, match="frozen"):
        run(patch, "validate")
    assert (root / "models" / "horizon_30.joblib").read_bytes() == before


def test_reproduce_compares_without_changing_the_record(study) -> None:  # type: ignore[no-untyped-def]
    root, patch = study
    target = root / "reports" / "test.json"
    before = target.read_text(encoding="utf-8")
    run(patch, "reproduce")
    assert target.read_text(encoding="utf-8") == before
    changed = json.loads(before)
    changed["30"]["models"][-1]["mae"] *= 1.1
    target.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(SystemExit, match="Not reproduced"):
        run(patch, "reproduce")
    target.write_text(before, encoding="utf-8", newline="\n")


def test_interval_margin_is_applied(study) -> None:  # type: ignore[no-untyped-def]
    root, patch = study
    path = root / "models" / "horizon_30.joblib"
    saved = joblib.load(path)
    data = experiments.load(30, ["test"])["test"]
    expected = saved["bounds"][0].predict(data) - 5
    patch.setattr(experiments.joblib, "load", lambda _: saved | {"margin": 5})
    result = experiments._run_test()
    patch.setattr(experiments.joblib, "load", joblib_load)
    written = pd.read_parquet(root / "processed" / "test_predictions_30.parquet")
    assert written["low"].to_numpy() == pytest.approx(expected)
    assert result["30"]["interval"]["coverage"] == pytest.approx(
        ((written["delay"] >= written["low"]) & (written["delay"] <= written["high"])).mean()
    )
    run(patch, "reproduce")  # restores the predictions


def test_lookup_study_never_reads_the_test_period(study, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    root, patch = study
    asked: list[str] = []
    monkeypatch.setattr(
        lookup,
        "load",
        lambda horizon, splits: asked.extend(splits) or experiments.load(horizon, splits),
    )
    run(patch, "lookup")
    assert set(asked) == {"train", "validation"}
    validation = {row["model"]: row["mae"] for row in report(root, "validation")["30"]["models"]}
    methods = report(root, "lookup")["30"]["methods"]
    assert methods["persistence"]["mae"] == pytest.approx(validation["persistence"])
    assert methods["boosting"]["mae"] == pytest.approx(validation["boosting"])


def test_availability_study_never_reads_the_test_period(study) -> None:  # type: ignore[no-untyped-def]
    root, patch = study
    run(patch, "availability")
    for context in availability.CORRECTED:
        built = pd.read_parquet(root / "processed" / f"examples-{context}")
        assert set(built["split"]) == {"train", "validation"}
    result = report(root, "availability")
    validation = {row["model"]: row["mae"] for row in report(root, "validation")["30"]["models"]}
    methods = result["30"]["methods"]
    assert methods["persistence"]["mae"] == pytest.approx(validation["persistence"])
    assert methods["version_1"]["mae"] == pytest.approx(validation["boosting"])
    assert methods["version_1"]["minus_version_1"]["mae"] == 0
    assert result["archive"]["departures_recorded_by_forecast_time"] >= 0
    assert (
        result["archive"]["departures_recorded_by_forecast_time"] < result["archive"]["departures"]
    )


def test_findings_describe_all_saved_forecasts(study) -> None:  # type: ignore[no-untyped-def]
    root, patch = study
    run(patch, "findings")
    found = report(root, "findings")["30"]
    saved = pd.read_parquet(root / "processed" / "test_predictions_30.parquet")
    assert sum(row["share"] for row in found["by_change"]) == pytest.approx(1, abs=1e-3)
    assert sum(found["head_to_head"].values()) == pytest.approx(1, abs=1e-3)
    assert sum(row["rows"] for row in found["train_types"]) == len(saved)
    covered = saved["delay"].between(saved["low"], saved["high"]).mean()
    assert found["coverage"]["share"] == pytest.approx(covered, abs=1e-4)
    parts = found["coverage"]["share"] + found["coverage"]["above"] + found["coverage"]["below"]
    assert parts == pytest.approx(1, abs=1e-3)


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
    for step in ("lookup", "findings", "figures", "dashboard"):
        run(patch, step)
    assert len(list((root / "figures").glob("*.png"))) == 6
    assert "Test period" in (root / "reports" / "dashboard.html").read_text(encoding="utf-8")


def test_unknown_step_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["railpredict", "publish"])
    with pytest.raises(SystemExit):
        cli.main()
