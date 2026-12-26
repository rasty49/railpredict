"""Audit of piebro/deutsche-bahn-data: can it support short-horizon delay forecasting?

Reproduces every number in docs/dataset_audit.md.

    uv run --no-project --python 3.12 --with duckdb python scripts/audit_dataset.py

Inputs (looked up in --raw-dir, otherwise read over HTTPS from Hugging Face):
    processed-YYYY-MM.parquet  = monthly_processed_data/data-YYYY-MM.parquet
    change-YYYY-MM.parquet     = monthly_processed_data_change/data-YYYY-MM.parquet
The NRW subset of each month is cached in --work-dir; pass --rebuild to redo it.

Data: Deutsche Bahn Timetables API, CC BY 4.0, collected by Piet Broemmel (piebro).

Clock convention: event times in the files are naive Europe/Berlin, snapshot_timestamp is
naive UTC (section q1 proves it). Everything is converted to UTC before subtracting.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/datasets/piebro/deutsche-bahn-data/resolve/main"

# Major NRW stations: every measurement about "events" is restricted to these.
NRW_STATIONS = [
    "Aachen Hbf", "Bielefeld Hbf", "Bochum Hbf", "Bonn Hbf", "Bonn-Beuel", "Bottrop Hbf",
    "Dortmund Hbf", "Dortmund-Hörde", "Duisburg Hbf", "Düren", "Düsseldorf Flughafen",
    "Düsseldorf Hbf", "Düsseldorf-Benrath", "Düsseldorf-Bilk", "Essen Hbf", "Essen-Altenessen",
    "Essen-Steele", "Gelsenkirchen Hbf", "Gütersloh Hbf", "Hagen Hbf", "Hamm (Westf) Hbf",
    "Herford", "Herne", "Iserlohn", "Krefeld Hbf", "Köln Hbf", "Köln Messe/Deutz",
    "Köln-Ehrenfeld", "Köln-Mülheim", "Leverkusen Mitte", "Lippstadt", "Lünen Hbf",
    "Minden (Westf)", "Mönchengladbach Hbf", "Mülheim (Ruhr) Hbf", "Münster (Westf) Hbf",
    "Neuss Hbf", "Oberhausen Hbf", "Paderborn Hbf", "Recklinghausen Hbf", "Rheine",
    "Rheydt Hbf", "Siegburg/Bonn", "Siegen Hbf", "Soest", "Solingen Hbf", "Troisdorf", "Unna",
    "Wanne-Eickel Hbf", "Wesel", "Witten Hbf", "Wuppertal Hbf", "Wuppertal-Barmen",
    "Wuppertal-Oberbarmen", "Wuppertal-Vohwinkel",
]  # fmt: skip

# Planned running time from upstream departure to downstream arrival, minutes.
HORIZONS = {"15": (10, 20), "30": (25, 35), "60": (50, 70)}

# Polling cadence is read from parquet footers only, so all months are cheap.
POLL_MONTHS = ["2025-11", "2025-12", *(f"2026-{m:02d}" for m in range(1, 12))]

GAP_BIN = """CASE WHEN {g} < 2 THEN 'a: 0-2h' WHEN {g} < 4 THEN 'b: 2-4h' WHEN {g} < 6 THEN 'c: 4-6h'
  WHEN {g} < 7 THEN 'd: 6-7h' WHEN {g} < 8 THEN 'e: 7-8h' WHEN {g} < 10 THEN 'f: 8-10h' ELSE 'g: >10h' END"""


def utc(col: str) -> str:
    """Naive Berlin wall time -> naive UTC."""
    return f"(({col})::TIMESTAMP AT TIME ZONE 'Europe/Berlin' AT TIME ZONE 'UTC')"


def berlin(col: str) -> str:
    """Naive UTC -> naive Berlin wall time."""
    return f"(({col})::TIMESTAMP AT TIME ZONE 'UTC' AT TIME ZONE 'Europe/Berlin')"


def minutes(a: str, b: str) -> str:
    """b - a in minutes (float)."""
    return f"(epoch({b}) - epoch({a})) / 60.0"


def rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict]:
    cur = con.execute(sql)
    names = [d[0] for d in cur.description]
    # v != v is true only for NaN (0/0 in DuckDB), which JSON cannot represent.
    return [
        {n: None if v != v else v for n, v in zip(names, r, strict=True)} for r in cur.fetchall()
    ]


def one(con: duckdb.DuckDBPyConnection, sql: str) -> dict:
    return rows(con, sql)[0]


def source(kind: str, month: str, raw_dir: Path) -> str:
    local = raw_dir / f"{kind}-{month}.parquet"
    if local.exists():
        return local.as_posix()
    folder = "monthly_processed_data" + ("_change" if kind == "change" else "")
    return f"{HF}/{folder}/data-{month}.parquet"


def build(con: duckdb.DuckDBPyConnection, month: str, raw_dir: Path) -> None:
    """Cache all stops of every train that calls at an NRW station, plus their change snapshots."""
    processed, change = (source(k, month, raw_dir) for k in ("processed", "change"))
    names = ", ".join("'" + n.replace("'", "''") + "'" for n in NRW_STATIONS)
    con.execute(f"""
        CREATE OR REPLACE TABLE ev AS
        WITH trips AS (
            SELECT DISTINCT regexp_replace(id, '-\\d+$', '') AS trip
            FROM '{processed}' WHERE station_name IN ({names}))
        SELECT id, regexp_replace(id, '-\\d+$', '') AS trip, train_line_ride_id AS ride,
            regexp_extract(id, '-(\\d{{10}})-\\d+$', 1) AS stamp, train_line_station_num AS idx,
            eva, station_name AS station, station_name IN ({names}) AS nrw,
            train_type, line_number, train_number,
            arrival_planned_time::TIMESTAMP AS a_pt, arrival_change_time::TIMESTAMP AS a_ct,
            departure_planned_time::TIMESTAMP AS d_pt, departure_change_time::TIMESTAMP AS d_ct,
            arrival_is_canceled AS a_x, departure_is_canceled AS d_x, is_additional_stop AS extra,
            is_replacement_train AS repl, has_plan_record AS has_plan, delay_in_min
        FROM '{processed}' SEMI JOIN trips
            ON regexp_replace(id, '-\\d+$', '') = trips.trip""")
    con.execute(f"""
        CREATE OR REPLACE TABLE chg AS
        SELECT DISTINCT id, snapshot_timestamp::TIMESTAMP AS snap,
            arrival_planned_time::TIMESTAMP AS a_pt, departure_planned_time::TIMESTAMP AS d_pt,
            arrival_change_time::TIMESTAMP AS a_ct, departure_change_time::TIMESTAMP AS d_ct,
            arrival_change_status AS a_cs, departure_change_status AS d_cs,
            arrival_cancellation_time::TIMESTAMP AS a_clt,
            departure_cancellation_time::TIMESTAMP AS d_clt
        FROM '{change}' SEMI JOIN ev USING (id)""")
    con.execute(f"""
        CREATE OR REPLACE TABLE polls AS
        SELECT DISTINCT eva, snapshot_timestamp::TIMESTAMP AS snap FROM '{change}'
        WHERE eva IN (SELECT eva FROM ev WHERE nrw)""")
    # One row per arrival or departure event at an NRW station, with the last recorded value.
    parts = []
    for k, other in (("a", "d"), ("d", "a")):
        parts.append(f"""
        SELECT '{"arrival" if k == "a" else "departure"}' AS kind, e.id, e.trip, e.idx, e.eva,
            e.station, e.train_type, e.{k}_pt AS pt, e.{k}_ct AS proc_ct, e.{k}_x AS cancelled,
            e.{other}_pt IS NULL AS solo, coalesce(c.n_rows, 0) AS n_rows,
            coalesce(c.n_ct, 0) AS n_ct, c.last_ct, c.last_ct_snap, c.last_row
        FROM ev e LEFT JOIN (
            SELECT id, count(*) AS n_rows, count({k}_ct) AS n_ct, max(snap) AS last_row,
                arg_max({k}_ct, snap) FILTER ({k}_ct IS NOT NULL) AS last_ct,
                max(snap) FILTER ({k}_ct IS NOT NULL) AS last_ct_snap
            FROM chg GROUP BY id) c USING (id)
        WHERE e.nrw AND e.{k}_pt IS NOT NULL AND NOT e.extra AND e.has_plan""")
    con.execute(f"""
        CREATE OR REPLACE TABLE event AS
        WITH u AS ({" UNION ALL ".join(parts)}),
        v AS (SELECT *, {utc("pt")} AS pt_utc, {utc("coalesce(last_ct, pt)")} AS t_utc FROM u)
        SELECT v.*, p.snap AS next_poll, {minutes("pt_utc", "p.snap")} / 60 AS poll_h,
            {minutes("t_utc", "last_ct_snap")} AS lag_min,
            date_diff('minute', pt, last_ct) AS delay
        FROM v ASOF LEFT JOIN polls p ON v.eva = p.eva AND p.snap >= v.pt_utc""")


def q1_clock(con: duckdb.DuckDBPyConnection, month: str, raw_dir: Path) -> dict:
    """Timezone of snapshot_timestamp, and what the DST nights look like."""
    change = source("change", month, raw_dir)
    # A cancellation time cannot be later than the request that reported it. If snapshots
    # were Berlin time the maximum would be ~0; UTC gives ~+60 (winter) / ~+120 (summer).
    out = {
        "cancellation_time_minus_snapshot_min": rows(
            con,
            f"""
            SELECT strftime({berlin("snapshot_timestamp")}, '%Y-%m-%d') AS day_berlin, count(*) AS n,
                round(quantile_cont({minutes("snapshot_timestamp", "arrival_cancellation_time")}, 0.999), 1)
                    AS p999,
                round(max({minutes("snapshot_timestamp", "arrival_cancellation_time")}), 1) AS max
            FROM '{change}' WHERE arrival_cancellation_time IS NOT NULL
            GROUP BY 1 HAVING count(*) > 1000 ORDER BY 1""",
        ),
    }
    night = {"2026-03": ("2026-03-29", "2026-03-22"), "2026-10": ("2026-10-25", "2026-10-18")}.get(
        month
    )
    if night:
        out["dst_night"] = rows(
            con,
            f"""
            SELECT coalesce(d_pt, a_pt)::DATE::VARCHAR AS day, hour(coalesce(d_pt, a_pt)) AS hour,
                count(*) AS stops, count(*) FILTER (abs(delay_in_min) BETWEEN 50 AND 70) AS delay_50_70
            FROM ev WHERE coalesce(d_pt, a_pt)::DATE IN ('{night[0]}', '{night[1]}')
                AND hour(coalesce(d_pt, a_pt)) < 5 GROUP BY ALL ORDER BY 1, 2""",
        )
        out["dst_nonmonotone_trips"] = rows(
            con,
            f"""
            WITH s AS (SELECT trip, left(stamp, 6) AS day, coalesce(a_pt, d_pt) AS t,
                    lag(coalesce(d_pt, a_pt)) OVER (PARTITION BY trip ORDER BY idx) AS prev
                FROM ev WHERE has_plan AND NOT extra)
            SELECT day, count(DISTINCT trip) AS trips, count(DISTINCT trip) FILTER (t < prev) AS nonmonotone
            FROM s WHERE strptime(day, '%y%m%d')::DATE BETWEEN DATE '{night[0]}' - 2 AND DATE '{night[0]}' + 1
            GROUP BY 1 ORDER BY 1""",
        )
    return out


def q2_observed(con: duckdb.DuckDBPyConnection) -> dict:
    live = "FROM event WHERE NOT cancelled"
    out = {
        "events": rows(
            con,
            f"""
            SELECT kind, count(*) AS events, round(avg((n_ct > 0)::INT), 4) AS share_with_realtime,
                round(count(*) FILTER (lag_min >= 0) / count(*) FILTER (n_ct > 0), 4) AS rt_last_seen_after_event,
                round(count(*) FILTER (lag_min < 0) / count(*) FILTER (n_ct > 0), 4) AS rt_last_seen_before_event,
                round(count(*) FILTER (lag_min >= 0) / count(*), 4) AS all_events_observed
            {live} GROUP BY kind ORDER BY kind""",
        ),
        "lag_hours_quantiles": rows(
            con,
            f"""
            SELECT kind, [round(x / 60, 2) FOR x IN
                quantile_cont(lag_min, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])] AS p1_5_25_50_75_95_99
            {live} AND n_ct > 0 GROUP BY kind ORDER BY kind""",
        ),
        # Processing keeps only the newest change row; if that row has lost the arrival time,
        # the processed file silently reports the planned time.
        "realtime_lost_in_processed_file": rows(
            con,
            f"""
            SELECT kind, count(*) AS with_realtime,
                count(*) FILTER (proc_ct IS DISTINCT FROM last_ct) AS differs_from_last_known,
                count(*) FILTER (proc_ct = pt AND last_ct <> pt) AS reset_to_plan
            {live} AND n_ct > 0 GROUP BY kind ORDER BY kind""",
        ),
    }
    steps = []
    latency = []
    for k in ("a", "d"):
        kind = "arrival" if k == "a" else "departure"
        steps.append(f"""
            SELECT '{kind}' AS kind, c.snap, {utc(f"c.{k}_ct")} AS t, c.{k}_ct AS ct,
                lead(c.{k}_ct) OVER w AS nxt, lead(c.snap) OVER w AS nxt_snap
            FROM chg c JOIN event e ON e.id = c.id AND e.kind = '{kind}' AND NOT e.cancelled
            WHERE c.{k}_ct IS NOT NULL WINDOW w AS (PARTITION BY c.id ORDER BY c.snap)""")
        latency.append(f"""
            SELECT '{kind}' AS kind, e.train_type, {minutes("e.t_utc", "p.snap")} AS after_min,
                c.{k}_ct AS ct, e.last_ct
            FROM event e JOIN polls p ON p.eva = e.eva
                AND p.snap BETWEEN e.t_utc - INTERVAL 1 HOUR AND e.t_utc + INTERVAL 1 HOUR
                AND p.snap < e.last_ct_snap - INTERVAL 1 HOUR
            LEFT JOIN chg c ON c.id = e.id AND c.snap = p.snap
            WHERE e.kind = '{kind}' AND NOT e.cancelled AND e.lag_min > 120""")
    # Does a value move between consecutive snapshots, before vs after the event time it states?
    out["revision_between_snapshots"] = rows(
        con,
        f"""
        WITH s AS ({" UNION ALL ".join(steps)})
        SELECT kind, CASE WHEN snap > t + INTERVAL 5 MINUTE THEN 'c: both after event'
                WHEN nxt_snap > t THEN 'b: before -> after' ELSE 'a: both before' END AS phase,
            count(*) AS pairs, round(avg((ct <> nxt)::INT), 4) AS share_changed,
            round(avg((abs(date_diff('minute', ct, nxt)) >= 5)::INT), 4) AS share_changed_5min,
            round(avg(abs(date_diff('minute', ct, nxt))) FILTER (abs(date_diff('minute', ct, nxt)) < 720), 2)
                AS mean_abs_change
        FROM s WHERE nxt IS NOT NULL GROUP BY ALL ORDER BY 1, 2""",
    )
    # Knowability: a snapshot taken m minutes after the final event time - does it already hold
    # the final value? Only events confirmed again at least an hour later are used.
    con.execute(f"CREATE OR REPLACE TEMP TABLE latency AS {' UNION ALL '.join(latency)}")
    known = """count(*) AS n, round(avg((ct IS NOT NULL)::INT), 4) AS has_value,
        round(count(*) FILTER (ct = last_ct) / count(*), 4) AS equals_final,
        round(count(*) FILTER (abs(date_diff('minute', ct, last_ct)) <= 1) / count(*), 4) AS within_1min"""
    out["latency_after_event"] = rows(
        con,
        f"""
        SELECT kind, CASE WHEN after_min < -30 THEN 'a: -60..-30' WHEN after_min < -10 THEN 'b: -30..-10'
                WHEN after_min < -2 THEN 'c: -10..-2' WHEN after_min < 0 THEN 'd: -2..0'
                WHEN after_min < 1 THEN 'e: 0..1' WHEN after_min < 2 THEN 'f: 1..2'
                WHEN after_min < 5 THEN 'g: 2..5' WHEN after_min < 10 THEN 'h: 5..10'
                WHEN after_min < 30 THEN 'i: 10..30' ELSE 'j: 30..60' END AS snapshot_minus_event_min, {known}
        FROM latency GROUP BY ALL ORDER BY 1, 2""",
    )
    out["departure_known_2_to_10min_later_by_type"] = rows(
        con,
        f"""
        SELECT train_type, {known} FROM latency WHERE kind = 'departure' AND after_min BETWEEN 2 AND 10
        GROUP BY 1 HAVING count(*) >= 100 ORDER BY 2 DESC""",
    )
    # Same check at all other stations on these trips (only polls that returned a row for the stop).
    out["departure_known_2_to_10min_later_minor_stations"] = one(
        con,
        f"""
        WITH l AS (SELECT id, arg_max(d_ct, snap) AS last_ct, max(snap) AS last_snap
            FROM chg WHERE d_ct IS NOT NULL GROUP BY id),
        s AS (SELECT c.d_ct AS ct, l.last_ct FROM l JOIN chg c USING (id) JOIN ev e USING (id)
            WHERE NOT e.nrw AND NOT e.d_x AND l.last_snap > c.snap + INTERVAL 1 HOUR
            AND {minutes(utc("l.last_ct"), "c.snap")} BETWEEN 2 AND 10)
        SELECT {known} FROM s""",
    )
    return out


def q3_journeys(con: duckdb.DuckDBPyConnection) -> dict:
    """Trip key, order, gaps and service date; trips touching the first/last day are cut by the file."""
    con.execute("""
        CREATE OR REPLACE TEMP TABLE seq AS
        SELECT trip, ride, stamp, idx, train_type, train_number, a_pt, d_pt, a_ct, d_ct, extra, has_plan,
            lag(coalesce(d_pt, a_pt)) OVER w AS prev_pt, lag(coalesce(d_ct, a_ct)) OVER w AS prev_ct,
            lag(idx) OVER w AS prev_idx
        FROM ev WHERE NOT extra WINDOW w AS (PARTITION BY trip ORDER BY idx)""")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE trip AS
        SELECT trip, any_value(ride) AS ride, any_value(stamp) AS stamp, any_value(train_type) AS train_type,
            count(*) AS stops, count(DISTINCT idx) AS idxs, min(idx) AS lo, max(idx) AS hi,
            count(DISTINCT train_number) AS numbers,
            coalesce(bool_or(coalesce(a_pt, d_pt) < prev_pt), false) AS bad_plan,
            coalesce(bool_or(coalesce(a_ct, d_ct) < prev_ct - INTERVAL 1 MINUTE), false) AS bad_actual,
            min(coalesce(a_pt, d_pt)) AS t0, max(coalesce(a_pt, d_pt)) AS t1,
            max(d_pt) FILTER (idx = 1) AS first_dep
        FROM seq GROUP BY trip""")
    inner = """FROM trip WHERE strptime(stamp, '%y%m%d%H%M') BETWEEN
        (SELECT date_trunc('month', median(strptime(stamp, '%y%m%d%H%M'))) + INTERVAL 1 DAY FROM trip) AND
        (SELECT last_day(median(strptime(stamp, '%y%m%d%H%M'))) - INTERVAL 1 DAY FROM trip)"""
    fields = """count(*) AS trips, count(DISTINCT ride) AS ride_ids, median(stops) AS median_stops,
        round(avg((stops >= 2)::INT), 4) AS two_or_more_stops,
        round(avg((stops <> idxs)::INT), 5) AS duplicate_index,
        round(avg((numbers > 1)::INT), 5) AS several_train_numbers,
        round(avg((lo = 1)::INT), 4) AS starts_at_index_1,
        round(avg((hi - lo + 1 = idxs)::INT), 4) AS no_internal_gap,
        round(avg(bad_plan::INT), 5) AS planned_times_out_of_order,
        round(avg(bad_actual::INT), 5) AS actual_times_out_of_order,
        round(avg((t0::DATE <> t1::DATE)::INT), 4) AS crosses_midnight,
        round(avg((strftime(first_dep, '%y%m%d%H%M') = stamp)::INT) FILTER (first_dep IS NOT NULL), 5)
            AS id_stamp_equals_first_departure"""
    return {
        "all": one(con, f"SELECT {fields} {inner}"),
        "by_type": rows(
            con,
            f"SELECT train_type, {fields} {inner} GROUP BY 1 HAVING count(*) > 2000 ORDER BY 2 DESC",
        ),
        "service_date_key": one(
            con,
            f"""SELECT count(*) AS trips,
            count(DISTINCT ride || left(stamp, 6)) AS distinct_ride_plus_date {inner}""",
        ),
        "id_format": one(
            con,
            """SELECT count(*) AS ids, count(DISTINCT id) AS distinct_ids,
            round(avg(regexp_full_match(id, '-?\\d+-\\d{10}-\\d+')::INT), 6) AS matches_pattern FROM ev""",
        ),
        "impossible_delays": one(
            con,
            """SELECT count(*) AS stops,
            count(*) FILTER (abs(delay_in_min) > 720) AS abs_over_720,
            count(*) FILTER (delay_in_min < -10) AS below_minus_10, min(delay_in_min) AS min,
            max(delay_in_min) AS max FROM ev""",
        ),
    }


def q5_feasibility(con: duckdb.DuckDBPyConnection) -> dict:
    out: dict = {}
    # A: origin = snapshot. Upcoming NRW arrivals whose planned time is h minutes ahead.
    out["A_snapshot_origin"] = []
    for h, (lo, hi) in HORIZONS.items():
        out["A_snapshot_origin"].append(
            {"horizon": h}
            | one(
                con,
                f"""
            WITH s AS (
                SELECT e.*, c.a_ct AS ct, {minutes("p.snap", "e.pt_utc")} AS ahead, p.snap
                FROM polls p JOIN event e ON e.eva = p.eva AND e.kind = 'arrival' AND NOT e.cancelled
                    AND e.pt_utc BETWEEN p.snap + INTERVAL {lo} MINUTE AND p.snap + INTERVAL {hi} MINUTE
                LEFT JOIN chg c ON c.id = e.id AND c.snap = p.snap)
            SELECT count(*) AS n, count(*) FILTER (lag_min >= 0 AND ct IS NOT NULL) AS usable,
                count(DISTINCT snap::DATE) AS days,
                count(DISTINCT hour({berlin("snap")})) AS distinct_local_hours,
                round(avg(abs(date_diff('minute', ct, last_ct)))
                    FILTER (lag_min >= 0 AND abs(date_diff('minute', ct, last_ct)) < 720), 2)
                    AS db_forecast_mae FROM s""",
            )
        )
    # B: origin = departure from an upstream stop k; target = arrival at an NRW stop j > k.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE obs AS
        SELECT e.id, e.trip, e.idx, e.nrw, e.train_type, e.a_pt, e.d_pt, e.a_x, e.d_x,
            c.a_last, c.d_last,
            c.a_snap >= {utc("c.a_last")} AS a_obs, c.d_snap >= {utc("c.d_last")} AS d_obs
        FROM ev e LEFT JOIN (
            SELECT id, arg_max(a_ct, snap) FILTER (a_ct IS NOT NULL) AS a_last,
                arg_max(d_ct, snap) FILTER (d_ct IS NOT NULL) AS d_last,
                max(snap) FILTER (a_ct IS NOT NULL) AS a_snap, max(snap) FILTER (d_ct IS NOT NULL) AS d_snap
            FROM chg GROUP BY id) c USING (id)
        WHERE NOT e.extra AND e.has_plan""")
    out["B_upstream_departure_origin"] = []
    out["B_by_type"] = []
    for h, (lo, hi) in HORIZONS.items():
        # One k per target: the upstream stop whose planned running time is closest to h.
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE pair AS
            SELECT j.id, j.trip, j.train_type, date_diff('minute', k.d_pt, j.a_pt) AS run,
                coalesce(k.d_x, false) AS kx, coalesce(j.a_x, false) AS jx,
                coalesce(k.d_obs, false) AS k_obs, coalesce(j.a_obs, false) AS j_obs,
                date_diff('minute', k.d_pt, k.d_last) AS dk, date_diff('minute', j.a_pt, j.a_last) AS dj,
                j.a_pt <= k.d_last AS overdue,
                j.train_type <> 'Bus' AND coalesce(ej.poll_h < 6, false) AS in_rule
            FROM obs j JOIN obs k ON k.trip = j.trip AND k.idx < j.idx
                AND date_diff('minute', k.d_pt, j.a_pt) BETWEEN {lo} AND {hi}
            LEFT JOIN event ej ON ej.id = j.id AND ej.kind = 'arrival'
            WHERE j.nrw""")
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE best AS SELECT * FROM pair
            QUALIFY row_number() OVER (PARTITION BY id ORDER BY abs(run - {h}), run) = 1""")
        cols = """count(*) AS targets, count(DISTINCT trip) AS trips,
            count(*) FILTER (NOT kx AND NOT jx AND k_obs AND j_obs) AS usable,
            count(*) FILTER (NOT kx AND NOT jx AND k_obs AND j_obs AND in_rule) AS usable_in_rule,
            round(count(*) FILTER (NOT kx AND NOT jx AND k_obs AND j_obs AND in_rule)
                / count(*) FILTER (NOT kx AND NOT jx AND in_rule), 4) AS in_rule_usable_share,
            round(count(*) FILTER (jx AND NOT kx) / count(*) FILTER (NOT kx), 4) AS cancelled_after_origin,
            round(avg(overdue::INT) FILTER (NOT kx AND NOT jx AND k_obs AND j_obs), 4) AS planned_arrival_already_past,
            round(avg(abs(dj - dk)) FILTER (NOT kx AND NOT jx AND k_obs AND j_obs
                AND abs(dj) < 720 AND abs(dk) < 720), 2) AS persistence_mae,
            round(avg((abs(dj - dk) >= 3)::INT) FILTER (NOT kx AND NOT jx AND k_obs AND j_obs), 4)
                AS delay_moves_3min_or_more"""
        out["B_upstream_departure_origin"].append(
            {
                "horizon": h,
                "all_pairs": one(
                    con,
                    """
            SELECT count(*) FILTER (NOT kx AND NOT jx AND k_obs AND j_obs) AS n FROM pair""",
                )["n"],
            }
            | one(con, f"SELECT {cols} FROM best")
        )
        out["B_by_type"] += [
            {"horizon": h} | r
            for r in rows(
                con,
                f"""
            SELECT train_type, {cols} FROM best GROUP BY 1 HAVING count(*) > 1000 ORDER BY 2 DESC LIMIT 12""",
            )
        ]
    return out


def q6_polling(con: duckdb.DuckDBPyConnection) -> dict:
    stats = """count(*) AS events, round(avg((n_ct = 0)::INT), 4) AS no_realtime,
        round(count(*) FILTER (n_ct > 0 AND lag_min < 0) / count(*), 4) AS only_forecast,
        round(count(*) FILTER (lag_min >= 0) / count(*), 4) AS observed,
        round(avg(date_diff('minute', pt, proc_ct)) FILTER (abs(date_diff('minute', pt, proc_ct)) < 720), 2)
            AS mean_delay_processed,
        round(avg((date_diff('minute', pt, proc_ct) >= 6)::INT), 4) AS share_6min_processed,
        round(avg(delay) FILTER (lag_min >= 0 AND abs(delay) < 720), 2) AS mean_delay_observed,
        round(avg((delay >= 6)::INT) FILTER (lag_min >= 0), 4) AS share_6min_observed,
        round(avg((delay >= 30)::INT) FILTER (lag_min >= 0), 4) AS share_30min_observed"""
    gap = GAP_BIN.format(g="poll_h")
    who = "CASE WHEN kind = 'departure' THEN 'departure' WHEN solo THEN 'arrival, terminus' ELSE 'arrival, through' END"
    live = "FROM event WHERE NOT cancelled AND poll_h IS NOT NULL"
    # Direct retention test: events already seen after they happened (within 3 h). Are they
    # still in later polls of the same station? Age is measured from the planned time.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE seen AS
        SELECT e.id, e.eva, e.pt_utc, e.solo, e.cancelled, min(c.snap) AS s1,
            CASE WHEN e.cancelled THEN 'cancelled' WHEN any_value(e.delay) < 6 THEN 'delay <6'
                WHEN any_value(e.delay) < 30 THEN 'delay 6-29' ELSE 'delay >=30' END AS status
        FROM event e JOIN chg c ON c.id = e.id AND c.snap BETWEEN
            (CASE WHEN e.cancelled THEN e.pt_utc ELSE e.t_utc END) AND e.pt_utc + INTERVAL 3 HOUR
        WHERE e.kind = 'arrival' AND CASE WHEN e.cancelled THEN c.a_cs = 'c' ELSE c.a_ct IS NOT NULL END
        GROUP BY e.id, e.eva, e.pt_utc, e.solo, e.cancelled""")
    retention = f"""
        SELECT s.solo, s.status, floor({minutes("s.pt_utc", "p.snap")} / 60)::INT AS age_h,
            CASE WHEN s.cancelled THEN c.a_cs = 'c' ELSE c.a_ct IS NOT NULL END AS kept
        FROM seen s JOIN polls p ON p.eva = s.eva AND p.snap > s.s1 AND p.snap < s.pt_utc + INTERVAL 14 HOUR
        LEFT JOIN chg c ON c.id = s.id AND c.snap = p.snap"""
    rule = "kind = 'arrival' AND NOT cancelled AND train_type <> 'Bus'"
    kept = "coalesce(poll_h < 6, false)"
    return {
        # Proposed inclusion rule: rail only, station polled within 6 h after the PLANNED time.
        # It depends on poll timing only, never on the outcome.
        "inclusion_rule": one(
            con,
            f"""SELECT count(*) AS rail_arrivals,
            round(count(*) FILTER (lag_min >= 0) / count(*), 4) AS observed_without_rule,
            round(avg(({kept})::INT), 4) AS kept,
            round(count(*) FILTER ({kept} AND lag_min >= 0) / count(*) FILTER ({kept}), 4) AS kept_observed,
            round(count(*) FILTER ({kept} AND lag_min < 0) / count(*) FILTER ({kept}), 4) AS kept_forecast_only,
            round(count(*) FILTER ({kept} AND n_ct = 0) / count(*) FILTER ({kept}), 4) AS kept_no_realtime,
            round(count(*) FILTER (NOT {kept} AND lag_min >= 0) / nullif(count(*) FILTER (NOT {kept}), 0), 4)
                AS dropped_observed
            FROM event WHERE {rule}""",
        ),
        "retention_by_age": rows(
            con,
            f"""SELECT CASE WHEN solo THEN 'terminus' ELSE 'through' END AS stop,
            age_h, count(*) AS n, round(avg(coalesce(kept, false)::INT), 4) AS still_in_feed
            FROM ({retention}) WHERE age_h >= 3 GROUP BY ALL ORDER BY 1, 2""",
        ),
        "retention_by_status_7_to_10h": rows(
            con,
            f"""SELECT CASE WHEN solo THEN 'terminus' ELSE 'through' END
            AS stop, status, count(*) AS n, round(avg(coalesce(kept, false)::INT), 4) AS still_in_feed
            FROM ({retention}) WHERE age_h BETWEEN 7 AND 9 GROUP BY ALL ORDER BY 1, 2""",
        ),
        "by_gap": rows(
            con,
            f"""SELECT {who} AS event, {gap} AS next_poll_after, {stats} {live}
            GROUP BY ALL ORDER BY 1, 2""",
        ),
        # Same clock hours, different poll timing: separates the polling effect from rush hour.
        "same_hours_10_to_16": rows(
            con,
            f"""SELECT {who} AS event, poll_h >= 7 AS poll_later_than_7h, {stats}
            {live} AND hour(pt) BETWEEN 10 AND 16 GROUP BY ALL ORDER BY 1, 2""",
        ),
        "by_hour": rows(
            con,
            f"""SELECT hour(pt) AS hour, round(avg(poll_h), 2) AS mean_h_to_poll, {stats}
            {live} AND kind = 'arrival' GROUP BY 1 ORDER BY 1""",
        ),
        "cancelled_by_gap": rows(
            con,
            """SELECT poll_h >= 7 AS poll_later_than_7h, count(*) AS events,
            round(avg(cancelled::INT), 4) AS cancelled FROM event WHERE poll_h IS NOT NULL AND kind = 'arrival'
            AND hour(pt) BETWEEN 10 AND 16 GROUP BY 1 ORDER BY 1""",
        ),
    }


def q7_no_record(con: duckdb.DuckDBPyConnection) -> dict:
    con.execute("""CREATE OR REPLACE TEMP TABLE ride_rt AS
        SELECT DISTINCT regexp_replace(id, '-\\d+$', '') AS trip FROM chg
        WHERE a_ct IS NOT NULL OR d_ct IS NOT NULL""")
    cols = """count(*) AS events, round(avg(cancelled::INT), 4) AS cancelled,
        round(avg((NOT cancelled AND n_rows = 0)::INT), 4) AS no_change_row,
        round(avg((NOT cancelled AND n_rows > 0 AND n_ct = 0)::INT), 4) AS row_without_time,
        round(count(*) FILTER (NOT cancelled AND last_ct = pt) / count(*), 4) AS confirmed_on_time,
        round(count(*) FILTER (NOT cancelled AND last_ct <> pt) / count(*), 4) AS changed_time,
        round(count(*) FILTER (NOT cancelled AND proc_ct = pt AND n_ct = 0)
            / nullif(count(*) FILTER (NOT cancelled AND proc_ct = pt), 0), 4) AS zero_delay_rows_unconfirmed,
        round(count(*) FILTER (NOT cancelled AND n_ct = 0 AND r.trip IS NULL)
            / nullif(count(*) FILTER (NOT cancelled AND n_ct = 0), 0), 4) AS missing_whole_trip_silent"""
    base = "FROM event e LEFT JOIN ride_rt r USING (trip) WHERE e.kind = 'arrival'"
    return {
        "all": one(con, f"SELECT {cols} {base}"),
        "all_polled_within_6h": one(con, f"SELECT {cols} {base} AND poll_h < 6"),
        "rail_only_polled_within_6h": one(
            con, f"SELECT {cols} {base} AND poll_h < 6 AND train_type <> 'Bus'"
        ),
        "by_type": rows(
            con,
            f"SELECT train_type, {cols} {base} GROUP BY 1 HAVING count(*) > 1000 ORDER BY 2 DESC",
        ),
        "days_with_most_missing_plan": rows(
            con,
            """SELECT coalesce(d_ct, a_ct)::DATE::VARCHAR AS day,
            count(*) AS stops, round(avg((NOT has_plan)::INT), 4) AS no_plan FROM ev WHERE nrw
            GROUP BY 1 ORDER BY 3 DESC LIMIT 5""",
        ),
        "has_plan_record": one(
            con,
            """SELECT count(*) AS stops, round(avg(has_plan::INT), 5) AS has_plan,
            round(avg(extra::INT), 5) AS additional, round(avg(repl::INT), 5) AS replacement
            FROM ev WHERE nrw""",
        ),
    }


def spot_check(con: duckdb.DuckDBPyConnection, raw_dir: Path) -> list[dict]:
    """Days 10-12 of every month: is the final arrival time observed? Rail, major NRW stations."""
    names = ", ".join("'" + n.replace("'", "''") + "'" for n in NRW_STATIONS)
    out = []
    for m in POLL_MONTHS:
        processed, change = (source(k, m, raw_dir) for k in ("processed", "change"))
        out.append(
            {"month": m}
            | one(
                con,
                f"""
            WITH e AS (SELECT id, arrival_planned_time::TIMESTAMP AS pt, arrival_change_time::TIMESTAMP AS ct
                FROM '{processed}' WHERE time >= '{m}-10' AND time < '{m}-13'
                AND station_name IN ({names}) AND arrival_planned_time IS NOT NULL
                AND NOT arrival_is_canceled AND has_plan_record AND NOT is_additional_stop
                AND train_type <> 'Bus'),
            c AS (SELECT id, max(snapshot_timestamp)::TIMESTAMP AS snap FROM '{change}'
                WHERE snapshot_timestamp >= TIMESTAMP '{m}-09 12:00' AND snapshot_timestamp < TIMESTAMP '{m}-14'
                AND arrival_change_time IS NOT NULL AND id IN (SELECT id FROM e) GROUP BY id)
            SELECT count(*) AS rail_arrivals,
                round(count(*) FILTER (snap >= {utc("ct")}) / count(*), 4) AS observed,
                round(count(*) FILTER (snap < {utc("ct")}) / count(*), 4) AS forecast_only,
                round(count(*) FILTER (snap IS NULL) / count(*), 4) AS no_realtime,
                round(avg(date_diff('minute', pt, ct)) FILTER (abs(date_diff('minute', pt, ct)) < 720), 2)
                    AS mean_delay_processed
            FROM e LEFT JOIN c USING (id)""",
            )
        )
    return out


def poll_cadence(con: duckdb.DuckDBPyConnection) -> list[dict]:
    files = [f"{HF}/monthly_processed_data_change/data-{m}.parquet" for m in POLL_MONTHS]
    return rows(
        con,
        f"""
        WITH g AS (SELECT regexp_extract(file_name, 'data-(.{{7}})', 1) AS month,
                stats_min_value::TIMESTAMP AS t FROM parquet_metadata({files})
            WHERE path_in_schema = 'snapshot_timestamp'),
        x AS (SELECT *, {minutes("t", "lead(t) OVER (PARTITION BY month ORDER BY t)")} / 60 AS h FROM g),
        y AS (SELECT * FROM x WHERE strftime(t, '%Y-%m') = month)
        SELECT month, count(*) AS polls, round(count(*) / count(DISTINCT t::DATE), 2) AS per_day,
            round(median(h), 1) AS median_gap_h, round(max(h), 1) AS max_gap_h,
            round(sum(h) FILTER (h > 7) / sum(h), 3) AS time_in_gaps_over_7h,
            round(sum(greatest(h - 7, 0)) / sum(h), 3) AS time_over_7h_before_next_poll
        FROM y GROUP BY 1 ORDER BY 1""",
    )


def audit_month(month: str, args: argparse.Namespace, timing: dict[str, float]) -> dict:
    db = args.work_dir / f"audit-{month}.duckdb"
    if args.rebuild:
        db.unlink(missing_ok=True)
    fresh = not db.exists()
    con = duckdb.connect(str(db))
    con.execute("SET threads = 3; SET memory_limit = '3GB'; SET preserve_insertion_order = false")
    for ext in ("icu", "httpfs"):
        con.execute(f"INSTALL {ext}; LOAD {ext}")
    steps = {
        "size": lambda: one(
            con,
            """SELECT (SELECT count(*) FROM ev) AS stops_of_nrw_trips,
            (SELECT count(*) FROM ev WHERE nrw) AS stops_at_nrw_stations,
            (SELECT count(DISTINCT station) FROM ev WHERE nrw) AS stations_found,
            (SELECT count(*) FROM chg) AS change_rows""",
        ),
        "q1": lambda: q1_clock(con, month, args.raw_dir),
        "q2": lambda: q2_observed(con),
        "q3": lambda: q3_journeys(con),
        "q5": lambda: q5_feasibility(con),
        "q6": lambda: q6_polling(con),
        "q7": lambda: q7_no_record(con),
    }
    if fresh:
        t = time.time()
        build(con, month, args.raw_dir)
        timing[f"{month} build"] = round(time.time() - t, 1)
    out = {}
    for name, step in steps.items():
        t = time.time()
        out[name] = step()
        timing[f"{month} {name}"] = round(time.time() - t, 1)
    con.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--months", nargs="+", default=["2026-03", "2026-10"])
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "data" / "work")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "dataset_audit.json")
    ap.add_argument("--rebuild", action="store_true", help="recreate the cached NRW subsets")
    ap.add_argument("--skip-cadence", action="store_true", help="skip the remote all-month checks")
    args = ap.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    result: dict = {
        "source": "Deutsche Bahn Timetables API, CC BY 4.0, via piebro/deutsche-bahn-data",
        "stations": NRW_STATIONS, "horizon_buckets_min": HORIZONS, "months": {},
    }  # fmt: skip
    timing: dict[str, float] = {}
    for month in args.months:
        result["months"][month] = audit_month(month, args, timing)
    if not args.skip_cadence:
        con = duckdb.connect()
        con.execute("SET threads = 3; SET memory_limit = '3GB'")
        for ext in ("icu", "httpfs"):
            con.execute(f"INSTALL {ext}; LOAD {ext}")
        for name, fn in (("poll_cadence", lambda: poll_cadence(con)),
                         ("spot_check_days_10_to_12", lambda: spot_check(con, args.raw_dir))):  # fmt: skip
            t = time.time()
            result[name] = fn()
            timing[name] = round(time.time() - t, 1)
    result["runtime_seconds"] = timing
    text = json.dumps(result, indent=1, ensure_ascii=False, default=str)
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
