"""Step 2: training examples whose features were all known when the forecast is made.

One example is one arrival at a target station, seen from an upstream stop of the same
train. The forecast time is the final departure there plus ``KNOWN_AFTER_MIN``.

Every feature is one of:

* timetable: known in advance;
* recorded: used only if the recorded time plus ``KNOWN_AFTER_MIN`` is not after the
  forecast time;
* historical: averages over service dates at least two days earlier.

``tests/test_leakage.py`` changes everything after the forecast time and checks that no
feature moves.

**Known flaw of version 1.** The rule that screens targets looks at a station report up to six
hours later. Version 1 also used it to choose the recent arrivals of *other* trains
(``context="screened"``). So a later report could decide whether an earlier forecast knew
about an arrival. An independent AI audit found this after the test. ``CONTEXTS`` lists the rule of
version 1 and two corrected ones.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Literal

import duckdb

from railpredict.config import (
    EXCLUDED_DATES,
    HORIZONS,
    KNOWN_AFTER_MIN,
    MAX_ABS_DELAY_MIN,
    MAX_POLL_HOURS,
    SPLITS,
)

KEYS = ["id", "trip", "service_date", "split", "horizon", "forecast_time", "station", "line"]
TARGET = "delay"
NUMERIC = [
    "running_min", "stops_between", "planned_dwell_min", "stop_index",
    "origin_delay", "origin_arrival_delay", "previous_delay", "second_previous_delay",
    "first_delay", "minutes_past_plan",
    "hour", "minute_of_day_sin", "minute_of_day_cos", "weekday",
    "station_arrivals_60", "station_mean_delay_60", "station_late_share_60",
    "line_last_delay", "line_last_age_min",
    "hist_line_delay", "hist_line_n", "hist_train_delay", "hist_train_n",
    "hist_change", "hist_change_n",
]  # fmt: skip
CATEGORICAL = ["train_type", "station"]
OTHER_TRAINS = [
    "station_arrivals_60", "station_mean_delay_60", "station_late_share_60",
    "line_last_delay", "line_last_age_min",
]  # fmt: skip
"""Features about the last hours at the target station. Only they depend on ``Context``."""

Context = Literal["screened", "recorded", "archived"]
CONTEXTS: dict[Context, str] = {
    "screened": "Version 1. Arrivals that pass the target rule, which looks into the future",
    "recorded": "Every recorded arrival, assumed known two minutes later",
    "archived": "Only arrivals before the last station report the archive has at forecast time",
}


def build_examples(
    con: duckdb.DuckDBPyConnection,
    stops: str,
    polls: str,
    out: Path,
    *,
    splits: Mapping[str, tuple[date, date]] = SPLITS,
    excluded: Sequence[date] = EXCLUDED_DATES,
    context: Context = "screened",
) -> None:
    """Read monthly stop and poll files (globs allowed) and write one example file per month
    into the folder ``out``. The default context repeats version 1, including its flaw."""
    first = min(start for start, _ in splits.values())
    last = max(end for _, end in splits.values())
    skip = ", ".join(f"DATE '{day}'" for day in excluded) or "NULL::DATE"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE stops AS
        WITH unique_stops AS (
            -- A trip across a month boundary is split over two files; stops may repeat.
            SELECT * FROM read_parquet('{stops}')
            QUALIFY row_number() OVER (PARTITION BY id ORDER BY last_snap DESC NULLS LAST) = 1
        ),
        timed AS (
            SELECT *,
                CASE WHEN a_observed AND NOT a_cancelled THEN {_minutes("a_plan", "a_final")} END
                    AS a_delay,
                CASE WHEN d_observed AND NOT d_cancelled THEN {_minutes("d_plan", "d_final")} END
                    AS d_delay,
                a_final + INTERVAL {KNOWN_AFTER_MIN} MINUTE AS a_known,
                d_final + INTERVAL {KNOWN_AFTER_MIN} MINUTE AS d_known,
                coalesce({_minutes("a_plan", "d_plan")}, 0) AS dwell
            FROM unique_stops
            WHERE service_date BETWEEN DATE '{first}' AND DATE '{last}'
                AND coalesce(service_date NOT IN ({skip}), true)
        )
        SELECT * REPLACE (
                CASE WHEN abs(a_delay) <= {MAX_ABS_DELAY_MIN} THEN a_delay END AS a_delay,
                CASE WHEN abs(d_delay) <= {MAX_ABS_DELAY_MIN} THEN d_delay END AS d_delay),
            row_number() OVER trip_order AS position,
            coalesce(sum(dwell) OVER (trip_order ROWS BETWEEN UNBOUNDED PRECEDING
                AND 1 PRECEDING), 0) AS dwell_before,
            lag(d_delay, 1) OVER trip_order AS delay_1, lag(d_known, 1) OVER trip_order AS known_1,
            lag(d_delay, 2) OVER trip_order AS delay_2, lag(d_known, 2) OVER trip_order AS known_2,
            first_value(d_delay) OVER trip_order AS delay_0,
            first_value(d_known) OVER trip_order AS known_0
        FROM timed WINDOW trip_order AS (PARTITION BY trip ORDER BY idx)""")

    # Arrivals with a trustworthy label. The poll rule looks at the plan only, so it cannot
    # favour late or punctual trains.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE arrivals AS
        SELECT s.* FROM stops s
        ASOF JOIN (SELECT DISTINCT eva, snap FROM read_parquet('{polls}')) p
            ON s.eva = p.eva AND p.snap >= s.a_plan
        WHERE s.is_target AND s.a_delay IS NOT NULL
            AND p.snap <= s.a_plan + INTERVAL {MAX_POLL_HOURS} HOUR""")
    _build_context(con, context)

    parts = []
    for horizon, (low, high) in HORIZONS.items():
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE pair_{horizon} AS
            SELECT t.id, t.trip, t.service_date, {horizon} AS horizon, t.eva, t.station, t.line,
                t.train_type, t.train_number, o.eva AS origin_eva,
                t.a_plan, t.a_final, t.a_delay AS delay, o.d_known AS forecast_time, o.d_plan AS origin_plan,
                {_minutes("o.d_plan", "t.a_plan")} AS running_min,
                t.position - o.position - 1 AS stops_between,
                t.dwell_before - o.dwell_before - o.dwell AS planned_dwell_min,
                o.idx AS stop_index, o.d_delay AS origin_delay,
                CASE WHEN o.a_known <= o.d_known THEN o.a_delay END AS origin_arrival_delay,
                CASE WHEN o.known_1 <= o.d_known THEN o.delay_1 END AS previous_delay,
                CASE WHEN o.known_2 <= o.d_known THEN o.delay_2 END AS second_previous_delay,
                CASE WHEN o.known_0 <= o.d_known THEN o.delay_0 END AS first_delay
            FROM arrivals t JOIN stops o ON o.trip = t.trip AND o.idx < t.idx
            WHERE {_minutes("o.d_plan", "t.a_plan")} BETWEEN {low} AND {high}
            -- The origin is chosen by timetable alone, before looking at any outcome.
            QUALIFY row_number() OVER (
                PARTITION BY t.id
                ORDER BY abs({_minutes("o.d_plan", "t.a_plan")} - {horizon}), o.idx DESC) = 1""")
        # A recorded arrival before the forecast time leaves nothing to predict. This
        # happens only through recording errors.
        parts.append(
            f"SELECT * EXCLUDE (a_final) FROM pair_{horizon} "
            "WHERE origin_delay IS NOT NULL AND a_final > forecast_time"
        )
    con.execute(f"CREATE OR REPLACE TEMP TABLE pairs AS {' UNION ALL '.join(parts)}")
    for horizon in HORIZONS:
        con.execute(f"DROP TABLE pair_{horizon}")

    _build_history(con, "hist_line", "arrivals", "train_type, line, eva", "a_delay")
    _build_history(con, "hist_train", "arrivals", "train_type, train_number, eva", "a_delay")
    _build_history(
        con, "hist_change", "pairs", "train_type, line, origin_eva, eva", "delay - origin_delay"
    )
    split = " ".join(
        f"WHEN service_date BETWEEN DATE '{start}' AND DATE '{end}' THEN '{name}'"
        for name, (start, end) in splits.items()
    )
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE dated AS
        SELECT pairs.*, CASE {split} END AS split, service_date - 2 AS history_until,
            forecast_time - INTERVAL 60 MINUTE AS hour_ago,
            origin_plan AT TIME ZONE 'UTC' AT TIME ZONE 'Europe/Berlin' AS local,
            {_seen_until(context)} AS seen_until
        FROM pairs {_last_report(polls) if context == "archived" else ""}""")
    con.execute("DROP TABLE pairs; DROP TABLE stops; DROP TABLE arrivals")

    # One month at a time keeps the seven joins in memory on a 16 GB laptop.
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("part-*.parquet"):
        old.unlink()
    months = con.execute(
        "SELECT DISTINCT date_trunc('month', service_date)::DATE FROM dated "
        "WHERE split IS NOT NULL ORDER BY 1"
    ).fetchall()
    for (month,) in months:
        _write_month(con, month, out / f"part-{month:%Y-%m}.parquet")


def _write_month(con: duckdb.DuckDBPyConnection, month: date, target: Path) -> None:
    """Attach context and history to the examples of one month."""
    con.execute(f"""
        COPY (
            SELECT e.id, e.trip, e.service_date, e.split, e.horizon, e.forecast_time,
                e.station, e.line, e.train_type, e.delay,
                e.running_min, e.stops_between, e.planned_dwell_min, e.stop_index,
                e.origin_delay, e.origin_arrival_delay, e.previous_delay,
                e.second_previous_delay, e.first_delay,
                {_minutes("e.a_plan", "e.forecast_time")} AS minutes_past_plan,
                hour(e.local) AS hour,
                sin(2 * pi() * (hour(e.local) * 60 + minute(e.local)) / 1440) AS minute_of_day_sin,
                cos(2 * pi() * (hour(e.local) * 60 + minute(e.local)) / 1440) AS minute_of_day_cos,
                isodow(e.local) AS weekday,
                coalesce(now.n, 0) - coalesce(before.n, 0) AS station_arrivals_60,
                (now.total - coalesce(before.total, 0)) / nullif(now.n - coalesce(before.n, 0), 0)
                    AS station_mean_delay_60,
                (now.late - coalesce(before.late, 0)) / nullif(now.n - coalesce(before.n, 0), 0)
                    AS station_late_share_60,
                CASE WHEN {_minutes("l.a_known", "e.forecast_time")} <= 180 THEN l.a_delay END
                    AS line_last_delay,
                CASE WHEN {_minutes("l.a_known", "e.forecast_time")} <= 180
                    THEN {_minutes("l.a_known", "e.forecast_time")} END AS line_last_age_min,
                h1.total / h1.n AS hist_line_delay, coalesce(h1.n, 0) AS hist_line_n,
                h2.total / h2.n AS hist_train_delay, coalesce(h2.n, 0) AS hist_train_n,
                h3.total / h3.n AS hist_change, coalesce(h3.n, 0) AS hist_change_n
            FROM (
                SELECT * FROM dated
                WHERE split IS NOT NULL AND date_trunc('month', service_date) = DATE '{month}'
            ) e
            ASOF LEFT JOIN station_state now
                -- Not before "before", or the difference would be negative.
                ON e.eva = now.eva AND greatest(e.seen_until, e.hour_ago) >= now.a_known
            ASOF LEFT JOIN station_state before
                ON e.eva = before.eva AND e.hour_ago >= before.a_known
            ASOF LEFT JOIN line_state l
                ON e.eva = l.eva AND e.train_type = l.train_type AND e.line = l.line
                AND e.seen_until >= l.a_known
            ASOF LEFT JOIN hist_line h1
                ON e.train_type = h1.train_type AND e.line = h1.line AND e.eva = h1.eva
                AND e.history_until >= h1.service_date
            ASOF LEFT JOIN hist_train h2
                ON e.train_type = h2.train_type AND e.train_number = h2.train_number
                AND e.eva = h2.eva AND e.history_until >= h2.service_date
            ASOF LEFT JOIN hist_change h3
                ON e.train_type = h3.train_type AND e.line = h3.line
                AND e.origin_eva = h3.origin_eva AND e.eva = h3.eva
                AND e.history_until >= h3.service_date
        ) TO '{target.as_posix()}' (FORMAT parquet)""")


def _last_report(polls: str) -> str:
    return f"""ASOF LEFT JOIN (SELECT DISTINCT eva, snap FROM read_parquet('{polls}')) report
        ON pairs.eva = report.eva AND pairs.forecast_time >= report.snap"""


def _seen_until(context: Context) -> str:
    """Arrivals count if their ``a_known`` is not later than this."""
    if context != "archived":
        return "forecast_time"
    return f"""least(forecast_time, coalesce(report.snap, forecast_time - INTERVAL 1 DAY)
        + INTERVAL {KNOWN_AFTER_MIN} MINUTE)"""


def _build_context(con: duckdb.DuckDBPyConnection, context: Context) -> None:
    """Running totals by the time an arrival became known, for "last 60 minutes" features."""
    screened = context == "screened"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE recent AS
        SELECT eva, train_type, line, a_known, a_delay FROM {"arrivals" if screened else "stops"}
        WHERE is_target AND a_delay IS NOT NULL""")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE station_state AS
        WITH moments AS (
            SELECT eva, a_known, count(*) AS n, sum(least(a_delay, 60)) AS total,
                count(*) FILTER (a_delay >= 6) AS late
            FROM recent GROUP BY eva, a_known
        )
        SELECT eva, a_known, sum(n) OVER w AS n, sum(total) OVER w AS total, sum(late) OVER w AS late
        FROM moments WINDOW w AS (PARTITION BY eva ORDER BY a_known)""")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE line_state AS
        SELECT eva, train_type, line, a_known, avg(a_delay) AS a_delay
        FROM recent GROUP BY ALL""")
    con.execute("DROP TABLE recent")


def _build_history(
    con: duckdb.DuckDBPyConnection, name: str, source: str, keys: str, value: str
) -> None:
    """Cumulative mean per key and day. The caller joins only on days that are over."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE {name} AS
        WITH daily AS (
            SELECT {keys}, service_date, count(*) AS n, sum(greatest(-15, least({value}, 60))) AS total
            FROM {source} GROUP BY ALL
        )
        SELECT {keys}, service_date, sum(n) OVER w AS n, sum(total) OVER w AS total
        FROM daily WINDOW w AS (PARTITION BY {keys} ORDER BY service_date)""")


def _minutes(start: str, end: str) -> str:
    return f"((epoch({end}) - epoch({start})) / 60.0)"
