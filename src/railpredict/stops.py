"""Step 1: one tidy row per train stop, with the last recorded times. All times in UTC."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import duckdb

from railpredict.config import TARGET_STATIONS


def connect(memory: str = "5GB", threads: int = 4) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory}'; SET threads={threads}")
    con.execute("SET preserve_insertion_order=false")
    return con


def build_stops(
    con: duckdb.DuckDBPyConnection,
    processed: Path,
    change: Path,
    stops_out: Path,
    polls_out: Path,
    stations: Sequence[str] = TARGET_STATIONS,
) -> None:
    """Keep every stop of every train that calls at a target station.

    The processed file gives the timetable. The final times come from the change file,
    because the processed file silently replaces missing values with the plan.
    """
    con.execute("CREATE OR REPLACE TEMP TABLE targets(station VARCHAR)")
    con.executemany("INSERT INTO targets VALUES (?)", [[name] for name in stations])
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE planned AS
        WITH source AS (
            SELECT *, regexp_replace(id, '-\\d+$', '') AS trip
            FROM '{processed.as_posix()}' WHERE train_type <> 'Bus'
        )
        SELECT * FROM source SEMI JOIN (
            SELECT DISTINCT trip FROM source WHERE station_name IN (SELECT station FROM targets)
        ) USING (trip)""")
    con.execute(f"""
        COPY (
            WITH final AS (
                SELECT id,
                    arg_max(arrival_change_time, snapshot_timestamp)
                        FILTER (arrival_change_time IS NOT NULL) AS a_last,
                    max(snapshot_timestamp) FILTER (arrival_change_time IS NOT NULL) AS a_snap,
                    arg_max(departure_change_time, snapshot_timestamp)
                        FILTER (departure_change_time IS NOT NULL) AS d_last,
                    max(snapshot_timestamp) FILTER (departure_change_time IS NOT NULL) AS d_snap,
                    max(snapshot_timestamp) AS last_snap
                FROM '{change.as_posix()}' SEMI JOIN planned USING (id) GROUP BY id
            )
            SELECT p.id, p.trip,
                strptime('20' || regexp_extract(p.id, '-(\\d{{6}})\\d{{4}}-\\d+$', 1), '%Y%m%d')::DATE
                    AS service_date,
                p.train_line_station_num AS idx, p.eva, p.station_name AS station,
                p.station_name IN (SELECT station FROM targets) AS is_target,
                p.train_type, coalesce(p.line_number, p.train_type) AS line, p.train_number,
                {_utc("p.arrival_planned_time")} AS a_plan,
                {_utc("p.departure_planned_time")} AS d_plan,
                {_utc("f.a_last")} AS a_final, {_utc("f.d_last")} AS d_final,
                -- An observation was recorded after the event. Otherwise it is a forecast.
                coalesce(f.a_snap >= {_utc("f.a_last")}, false) AS a_observed,
                coalesce(f.d_snap >= {_utc("f.d_last")}, false) AS d_observed,
                coalesce(p.arrival_is_canceled, false) AS a_cancelled,
                coalesce(p.departure_is_canceled, false) AS d_cancelled,
                f.last_snap::TIMESTAMP AS last_snap
            FROM planned p LEFT JOIN final f USING (id)
            WHERE NOT coalesce(p.is_additional_stop, false) AND p.has_plan_record
        ) TO '{stops_out.as_posix()}' (FORMAT parquet)""")
    con.execute(f"""
        COPY (
            SELECT DISTINCT eva, snapshot_timestamp::TIMESTAMP AS snap FROM '{change.as_posix()}'
            WHERE eva IN (SELECT DISTINCT eva FROM planned
                          WHERE station_name IN (SELECT station FROM targets))
        ) TO '{polls_out.as_posix()}' (FORMAT parquet)""")


def _utc(column: str) -> str:
    """The source stores naive German local time. Snapshots are already UTC."""
    return f"(({column})::TIMESTAMP AT TIME ZONE 'Europe/Berlin' AT TIME ZONE 'UTC')"
