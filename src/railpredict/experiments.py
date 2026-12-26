"""The experiments, in the order they are run. Each writes one JSON file to ``reports/``."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from railpredict.clusters import PANEL_COLUMNS, STATE, NetworkState, hourly_panel
from railpredict.config import HORIZONS, PROCESSED, REPORTS, ROOT
from railpredict.evaluation import (
    classification_metrics,
    compare,
    conformal_margin,
    day_bootstrap_mean,
    interval_metrics,
    persistence_late_score,
    regression_metrics,
)
from railpredict.models import (
    LATE_MIN,
    MODELS,
    ChangeModel,
    LateClassifier,
    Model,
    boosting,
)

EXAMPLES = PROCESSED / "examples"
MODEL_DIR = ROOT / "models"
COVERAGE = 0.8


def load(horizon: int, splits: Iterable[str]) -> dict[str, pd.DataFrame]:
    """Read one horizon. Asking for "test" is explicit, so it cannot happen by accident."""
    names = list(splits)
    frame = pd.read_parquet(
        EXAMPLES, filters=[("horizon", "==", horizon), ("split", "in", names)]
    ).sort_values(["forecast_time", "id"], ignore_index=True)
    return {name: frame[frame["split"] == name].reset_index(drop=True) for name in names}


def tune(horizon: int = 30) -> dict[str, Any]:
    """Small, documented search on the validation period. One horizon, to limit the cost."""
    data = load(horizon, ["train", "validation"])
    actual = data["validation"]["delay"].to_numpy(float)
    results = []
    for leaves, rate in ((31, 0.08), (63, 0.08), (127, 0.08), (63, 0.04)):
        started = time.perf_counter()
        options: dict[str, Any] = {"max_leaf_nodes": leaves, "learning_rate": rate}
        model = boosting(max_rows=300_000, **options).fit(data["train"])
        mae = float(np.abs(model.predict(data["validation"]) - actual).mean())
        results.append(options | {"mae": mae, "seconds": round(time.perf_counter() - started, 1)})
        print(results[-1], flush=True)
    return _write("tuning", {"horizon": horizon, "train_rows": 300_000, "results": results})


def validate() -> dict[str, Any]:
    """Compare all methods on the validation period and save the fitted models."""
    if (REPORTS / "test.json").exists() and (MODEL_DIR / "horizon_60.joblib").exists():
        raise SystemExit(
            f"The models in {MODEL_DIR} are frozen, because the test result exists. "
            "To train new ones, work in a copy and delete that folder first."
        )
    MODEL_DIR.mkdir(exist_ok=True)
    return _write("validation", {str(horizon): _validate_horizon(horizon) for horizon in HORIZONS})


def _validate_horizon(horizon: int) -> dict[str, Any]:
    data = load(horizon, ["train", "validation"])
    valid = data["validation"]
    actual = valid["delay"].to_numpy(float)
    seconds: dict[str, float] = {}

    def fit[M: Model](name: str, model: M) -> M:
        started = time.perf_counter()
        model.fit(data["train"])
        seconds[name] = round(time.perf_counter() - started, 1)
        print(f"{horizon} min: {name} trained in {seconds[name]} s", flush=True)
        return model

    fitted = {name: fit(name, make()) for name, make in MODELS.items()}
    late = LateClassifier().fit(data["train"])
    bounds = [
        fit(f"quantile {level:.1f}", boosting("quantile", quantile=level))
        for level in ((1 - COVERAGE) / 2, (1 + COVERAGE) / 2)
    ]
    predictions = {name: model.predict(valid) for name, model in fitted.items()}
    low, high = (bound.predict(valid) for bound in bounds)
    joblib.dump(
        {
            "models": fitted,
            "late": late,
            "bounds": bounds,
            "margin": conformal_margin(actual, low, high, COVERAGE),
        },
        MODEL_DIR / f"horizon_{horizon}.joblib",
        compress=3,
    )
    # Calibrate on the first half of the period, check on the second.
    first = (pd.to_datetime(valid["service_date"]).dt.day <= 15).to_numpy()
    margin = conformal_margin(actual[first], low[first], high[first], COVERAGE)
    truth, below, above = actual[~first], low[~first], high[~first]
    return {
        "rows": {name: len(part) for name, part in data.items()},
        "models": compare(valid, predictions),
        "late": _late_metrics(valid, late),
        "interval_raw": interval_metrics(truth, below, above),
        "interval_calibrated": interval_metrics(truth, below - margin, above + margin),
        "seconds": seconds,
    }


def loss_study() -> dict[str, Any]:
    """Is boosting better because of the method or because of its objective?

    The linear model and the forest minimise squared error, but the main metric is absolute
    error. This trains boosting on squared error too, so that all three are comparable.
    """
    report = {}
    for horizon in HORIZONS:
        data = load(horizon, ["train", "validation"])
        actual = data["validation"]["delay"].to_numpy(float)
        predicted = boosting("squared_error").fit(data["train"]).predict(data["validation"])
        report[str(horizon)] = regression_metrics(actual, predicted)
        print(horizon, report[str(horizon)], flush=True)
    return _write("loss_study", report)


def importance(rows: int = 40_000) -> dict[str, Any]:
    """Permutation importance on validation data: how much worse without one feature?"""
    report = {}
    for horizon in HORIZONS:
        valid = load(horizon, ["validation"])["validation"]
        valid = valid.sample(min(rows, len(valid)), random_state=0)
        model = joblib.load(MODEL_DIR / f"horizon_{horizon}.joblib")["models"]["boosting"]
        assert isinstance(model, ChangeModel)
        result = permutation_importance(
            model.regressor,
            model._encoder.transform(valid),
            valid["delay"] - valid["origin_delay"],
            scoring="neg_mean_absolute_error",
            n_repeats=3,
            random_state=0,
        )
        ranked = sorted(
            zip(model._encoder.columns, result.importances_mean, strict=True), key=lambda x: -x[1]
        )
        report[str(horizon)] = {name: round(float(value), 4) for name, value in ranked}
    return _write("importance", report)


def cluster_study() -> dict[str, Any]:
    """Do recurring disruption patterns exist, and do they improve the forecast?"""
    everything = [load(horizon, ["train", "validation"]) for horizon in HORIZONS]
    panels = {
        name: hourly_panel(pd.concat([part[name][PANEL_COLUMNS] for part in everything]))
        for name in ("train", "validation")
    }
    choices = {
        count: round(NetworkState(count).fit(panels["train"]).silhouette(panels["train"]), 3)
        for count in range(2, 9)
    }
    state = NetworkState(4).fit(panels["train"])
    labels = state.label(panels["train"])
    report: dict[str, Any] = {
        "hours": len(panels["train"]),
        "silhouette": choices,
        "explained_variance": [round(float(v), 3) for v in state.pca.explained_variance_ratio_],
        "clusters": [
            {
                "cluster": int(number),
                "share_of_hours": round(float((labels == number).mean()), 3),
                "mean_delay": round(float(panels["train"][labels == number].stack().mean()), 2),
            }
            for number in range(4)
        ],
        "ablation": {},
    }
    for horizon, data in zip(HORIZONS, everything, strict=True):
        parts = {
            name: pd.concat([part, state.features(part, panels[name])], axis=1)
            for name, part in data.items()
        }
        actual = parts["validation"]["delay"].to_numpy(float)
        errors = {
            name: np.abs(model.fit(parts["train"]).predict(parts["validation"]) - actual)
            for name, model in (("without", boosting()), ("with", boosting(extra=tuple(STATE))))
        }
        change = errors["with"] - errors["without"]
        report["ablation"][str(horizon)] = {
            "mae_without": float(errors["without"].mean()),
            "mae_with": float(errors["with"].mean()),
            "change": float(change.mean()),
            "change_ci": day_bootstrap_mean(change, parts["validation"]["service_date"]),
        }
        print(horizon, report["ablation"][str(horizon)], flush=True)
    joblib.dump({"state": state, "panel": panels["train"]}, MODEL_DIR / "network_state.joblib")
    return _write("clusters", report)


def final_test() -> dict[str, Any]:
    """Evaluate the frozen models on the test period. Refuses to run twice."""
    target = REPORTS / "test.json"
    if target.exists():
        raise SystemExit(
            f"{target} exists. The test period is evaluated once, by design. "
            "Use 'railpredict reproduce' to repeat that run and compare."
        )
    return _write("test", _run_test())


def reproduce(tolerance: float = 0.02) -> dict[str, float]:
    """Repeat the recorded test with your own trained models and compare. Changes no report.

    Writes the predictions, which later steps read and the repository does not contain.
    """
    recorded = json.loads((REPORTS / "test.json").read_text(encoding="utf-8"))
    repeated = _run_test()
    gaps = {
        f"{horizon} min, {old['model']}": new["mae"] / old["mae"] - 1
        for horizon in recorded
        for old, new in zip(recorded[horizon]["models"], repeated[horizon]["models"], strict=True)
    }
    for name, gap in gaps.items():
        print(f"{name:32} MAE differs by {gap:+.2%}")
    if max(abs(gap) for gap in gaps.values()) > tolerance:
        raise SystemExit(f"Not reproduced: some errors differ by more than {tolerance:.0%}.")
    print("Reproduced.")
    return gaps


def _run_test() -> dict[str, Any]:
    report: dict[str, Any] = {}
    for horizon in HORIZONS:
        test = load(horizon, ["test"])["test"]
        saved = joblib.load(MODEL_DIR / f"horizon_{horizon}.joblib")
        predictions = {name: model.predict(test) for name, model in saved["models"].items()}
        low, high = (bound.predict(test) for bound in saved["bounds"])
        actual = test["delay"].to_numpy(float)
        on_plan = (test["minutes_past_plan"] < 0).to_numpy()
        report[str(horizon)] = {
            "rows": len(test),
            "trips": int(test["trip"].nunique()),
            "models": compare(test, predictions),
            "late": _late_metrics(test, saved["late"]),
            "interval": interval_metrics(actual, low - saved["margin"], high + saved["margin"]),
            "by_situation": {
                "arrival still ahead": _short(test[on_plan], predictions, on_plan),
                "planned arrival already past": _short(test[~on_plan], predictions, ~on_plan),
            },
            "by_train_type": {
                kind: _short(test[mask], predictions, mask.to_numpy())
                for kind in ("S", "RB", "RE", "IC", "ICE")
                if (mask := test["train_type"] == kind).any()
            },
        }
        keep = ["id", "horizon", "service_date", "train_type", "delay", "origin_delay"]
        saved_predictions = test[keep].assign(
            persistence=predictions["persistence"],
            boosting=predictions["boosting"],
            low=low - saved["margin"],
            high=high + saved["margin"],
            late_probability=saved["late"].predict_proba(test),
        )
        saved_predictions.to_parquet(PROCESSED / f"test_predictions_{horizon}.parquet")
    return report


def _late_metrics(frame: pd.DataFrame, model: LateClassifier) -> dict[str, dict[str, float]]:
    late = (frame["delay"] >= LATE_MIN).to_numpy()
    return {
        "persistence": classification_metrics(late, persistence_late_score(frame)),
        "boosting": classification_metrics(late, model.predict_proba(frame)),
    }


def _short(frame: pd.DataFrame, predictions: dict[str, Any], mask: Any) -> dict[str, float]:
    actual = frame["delay"].to_numpy(float)
    picked = {name: predictions[name][mask] for name in ("persistence", "boosting")}
    return {"rows": len(frame)} | {
        f"mae_{name}": float(np.abs(values - actual).mean()) for name, values in picked.items()
    }


def _write(name: str, report: dict[str, Any]) -> dict[str, Any]:
    REPORTS.mkdir(exist_ok=True)
    path: Path = REPORTS / f"{name}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report
