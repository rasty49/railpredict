"""What the saved June forecasts look like. No model runs here.

Everything is computed from the predictions stored by the single test run. The results
describe that run. They were not used to choose anything.
"""

from __future__ import annotations

import json
from typing import Any

import duckdb

from railpredict.config import HORIZONS, PROCESSED, REPORTS

CHANGES = {"0 to 2 min": (0, 2), "3 to 10 min": (3, 10), "more than 10 min": (11, 100_000)}
"""How much the delay changed on the way. Recorded delays are whole minutes."""
MIN_ROWS = 2_000
"""Train types with fewer forecasts are shown together as "other"."""
LIMIT = 30
"""The forecast map shows delays from 0 to this many minutes."""
EXAMPLES = 40
SEED = "railpredict"


def write_findings() -> None:
    connection = duckdb.connect()
    found = {str(horizon): _horizon(connection, horizon) for horizon in HORIZONS}
    target = REPORTS / "findings.json"
    target.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"written: {target}")


def _horizon(connection: duckdb.DuckDBPyConnection, horizon: int) -> dict[str, Any]:
    path = (PROCESSED / f"test_predictions_{horizon}.parquet").as_posix()
    connection.execute(f"CREATE OR REPLACE VIEW forecasts AS SELECT * FROM '{path}'")
    return {
        "by_change": [_by_change(connection, *item) for item in CHANGES.items()],
        "head_to_head": _head_to_head(connection),
        "changes": _changes(connection),
        "days": _rows(
            connection,
            """SELECT strftime(service_date, '%Y-%m-%d') AS day,
                      round(avg(abs(persistence - delay)), 3) AS persistence,
                      round(avg(abs(boosting - delay)), 3) AS boosting
               FROM forecasts GROUP BY 1 ORDER BY 1""",
        ),
        "map": {name: _map(connection, name) for name in ("persistence", "boosting")},
        "train_types": _train_types(connection),
        "coverage": _coverage(connection),
        "examples": _examples(connection),
    }


def _by_change(
    connection: duckdb.DuckDBPyConnection, label: str, bounds: tuple[int, int]
) -> dict[str, Any]:
    low, high = bounds
    row = _rows(
        connection,
        f"""SELECT count(*) / (SELECT count(*) FROM forecasts) AS share,
                   avg(abs(persistence - delay)) AS persistence,
                   avg(abs(boosting - delay)) AS boosting
            FROM forecasts WHERE abs(delay - origin_delay) BETWEEN {low} AND {high}""",
    )[0]
    return {"change": label, **{key: round(value or 0, 4) for key, value in row.items()}}


def _head_to_head(connection: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """How often each method is closer. A small average gain can hide many losses."""
    row = _rows(
        connection,
        """SELECT avg((abs(boosting - delay) < abs(persistence - delay))::INT) AS model,
                  avg((abs(boosting - delay) > abs(persistence - delay))::INT) AS baseline,
                  avg((abs(boosting - delay) = abs(persistence - delay))::INT) AS tie
           FROM forecasts""",
    )[0]
    return {key: round(value, 4) for key, value in row.items()}


def _changes(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """The distribution of delay changes. Its long tail is why MAE and RMSE disagree."""
    summary = _rows(
        connection,
        """SELECT median(delay - origin_delay) AS median, avg(delay - origin_delay) AS mean
           FROM forecasts""",
    )[0]
    bars = _rows(
        connection,
        """SELECT greatest(-10, least(30, delay - origin_delay))::INT AS minutes,
                  round(count(*) / (SELECT count(*) FROM forecasts), 5) AS share
           FROM forecasts GROUP BY 1 ORDER BY 1""",
    )
    return {"median": summary["median"], "mean": round(summary["mean"], 3), "bars": bars}


def _map(connection: duckdb.DuckDBPyConnection, method: str) -> list[list[int]]:
    """``[forecast, observed, count]`` in whole minutes, for the forecast map."""
    return [
        list(row)
        for row in connection.execute(
            f"""SELECT round({method})::INT, delay::INT, count(*) FROM forecasts
                WHERE round({method}) BETWEEN 0 AND {LIMIT} AND delay BETWEEN 0 AND {LIMIT}
                GROUP BY 1, 2 ORDER BY 1, 2"""
        ).fetchall()
    ]


def _train_types(connection: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Every train type. Showing a selection would hide where the model is weak."""
    return _rows(
        connection,
        f"""WITH named AS (
                SELECT *, CASE WHEN count(*) OVER (PARTITION BY train_type) >= {MIN_ROWS}
                               THEN train_type ELSE 'other' END AS train FROM forecasts)
            SELECT train, count(*) AS rows,
                   round(avg(abs(persistence - delay)), 3) AS persistence,
                   round(avg(abs(boosting - delay)), 3) AS boosting
            FROM named GROUP BY 1 ORDER BY train = 'other', rows DESC""",
    )


def _coverage(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Where the 80 % interval keeps its promise. The average hides bad days."""
    inside = "avg((delay BETWEEN low AND high)::INT)"
    days = [
        day["share"]
        for day in _rows(
            connection, f"SELECT {inside} AS share FROM forecasts GROUP BY service_date"
        )
    ]
    total = _rows(
        connection,
        f"""SELECT {inside} AS share, avg((delay > high)::INT) AS above,
                   avg((delay < low)::INT) AS below FROM forecasts""",
    )[0]
    by_delay = _rows(
        connection,
        f"""SELECT CASE WHEN origin_delay < 6 THEN 'less than 6 min'
                        WHEN origin_delay < 30 THEN '6 to 29 min' ELSE '30 min or more' END AS now,
                   round({inside}, 4) AS share, count(*) AS rows
            FROM forecasts GROUP BY 1 ORDER BY min(origin_delay)""",
    )
    return {
        **{key: round(value, 4) for key, value in total.items()},
        "worst_day": round(min(days), 4),
        "best_day": round(max(days), 4),
        "days_below_75": sum(share < 0.75 for share in days),
        "by_current_delay": by_delay,
    }


def _examples(connection: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Trains drawn by a fixed hash, not by how well the model did."""
    return _rows(
        connection,
        f"""SELECT train_type AS train, strftime(service_date, '%Y-%m-%d') AS day,
                   persistence, round(boosting, 1) AS boosting,
                   round(low, 1) AS low, round(high, 1) AS high, delay
            FROM forecasts WHERE delay != 0 OR origin_delay != 0
            ORDER BY md5(id || '{SEED}') LIMIT {EXAMPLES}""",
    )


def _rows(connection: duckdb.DuckDBPyConnection, query: str) -> list[dict[str, Any]]:
    cursor = connection.execute(query)
    names = [column[0] for column in cursor.description or []]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]
