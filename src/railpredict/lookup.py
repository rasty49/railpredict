"""How much of the gain does a simple table reach? Training and validation data only.

This study was added after the final test. Its table was never evaluated on the test
period, because that period had been used once already and the idea came afterwards.
"""

from __future__ import annotations

from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd

from railpredict.config import HORIZONS, INTERIM
from railpredict.evaluation import day_bootstrap_mean, regression_metrics
from railpredict.experiments import MODEL_DIR, _write, load
from railpredict.models import Array, Persistence, SectionMedian, boosting, with_floor


def lookup_study() -> dict[str, Any]:
    return _write("lookup", {str(horizon): _horizon(horizon) for horizon in HORIZONS})


def _horizon(horizon: int) -> dict[str, Any]:
    data = {
        name: with_origin(part) for name, part in load(horizon, ["train", "validation"]).items()
    }
    train, valid = data["train"], data["validation"]
    saved = joblib.load(MODEL_DIR / f"horizon_{horizon}.joblib")["models"]
    predictions: dict[str, Array] = {
        "persistence": Persistence().predict(valid),
        "mean_change": saved["persistence_history"].predict(valid),
        "section_median": SectionMedian().fit(train).predict(valid),
        "boosting": saved["boosting"].predict(valid),
        "boosting_with_origin": boosting(extra=("origin",)).fit(train).predict(valid),
    }
    predictions["boosting_rounded"] = with_floor(np.round(predictions["boosting"]), valid)
    actual = valid["delay"].to_numpy(float)
    errors = {name: np.abs(values - actual) for name, values in predictions.items()}

    def against(name: str, reference: str) -> dict[str, Any]:
        difference = errors[name] - errors[reference]
        by_day = pd.Series(difference).groupby(valid["service_date"].to_numpy()).mean()
        return {
            "mae_difference": float(difference.mean()),
            "ci": day_bootstrap_mean(difference, valid["service_date"]),
            "days_better": int((by_day < 0).sum()),
            "days": len(by_day),
        }

    result = {
        "rows": len(valid),
        "methods": {name: regression_metrics(actual, p) for name, p in predictions.items()},
        "boosting_vs_table": against("boosting", "section_median"),
        "boosting_with_origin_vs_table": against("boosting_with_origin", "section_median"),
        "boosting_with_origin_vs_boosting": against("boosting_with_origin", "boosting"),
    }
    print(horizon, result, flush=True)
    return result


def with_origin(frame: pd.DataFrame) -> pd.DataFrame:
    """Adds the station where the forecast is made. The example files do not contain it."""
    stops = (INTERIM / "stops-*.parquet").as_posix()
    connection = duckdb.connect(config={"threads": 4, "memory_limit": "4GB"})
    connection.register("wanted", frame[["trip", "stop_index"]].drop_duplicates())
    origins = connection.execute(
        f"""SELECT trip, stop_index, any_value(eva)::VARCHAR AS origin
            FROM (SELECT trip || '-' || stop_index AS id, trip, stop_index FROM wanted)
            JOIN (SELECT id, eva FROM '{stops}') USING (id) GROUP BY ALL"""
    ).df()
    return frame.merge(origins, how="left", on=["trip", "stop_index"], validate="many_to_one")
