"""Is a recorded time final two minutes later? Reproduces the check in docs/protocol.md.

The truth comes only from a poll at least 30 minutes after the early one. Otherwise the
early value could be compared with itself. Uses a 25 % sample of all stops in March 2026.
Departures decide the forecast time. Arrivals feed the "recent arrivals" features.
"""

from __future__ import annotations

import duckdb

from railpredict.config import RAW

SOURCE = (RAW / "change-2026-03.parquet").as_posix()


def main() -> None:
    con = duckdb.connect()
    con.execute("SET threads=3; SET memory_limit='3GB'")
    for kind in ("departure", "arrival"):
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE seen AS
            SELECT id, {kind}_change_time::TIMESTAMP AS value,
                snapshot_timestamp::TIMESTAMP AT TIME ZONE 'UTC' AT TIME ZONE 'Europe/Berlin'
                    AS polled
            FROM '{SOURCE}' WHERE {kind}_change_time IS NOT NULL AND hash(id) % 4 = 0""")
        result = con.execute("""
            WITH final AS (
                SELECT id, arg_max(value, polled) AS truth, max(polled) AS last_poll
                FROM seen GROUP BY id
            ),
            early AS (
                SELECT epoch(polled - truth) / 60 AS minutes, value = truth AS exact,
                    abs(epoch(value - truth)) <= 60 AS close, epoch(value - truth) / 60 AS gap
                FROM seen JOIN final USING (id) WHERE last_poll > polled + INTERVAL 30 MINUTE
            )
            SELECT count(*), avg(exact::INT), avg(close::INT), avg(gap), avg(abs(gap)) FROM early
            WHERE minutes >= 2 AND minutes < 5""").fetchone()
        assert result
        count, exact, close, gap, size = result
        print(
            f"2 to 5 minutes after the {kind}: n={count}, exact={exact:.1%}, "
            f"within 1 min={close:.1%}, mean gap={gap:+.3f} min, mean absolute gap={size:.3f} min"
        )


if __name__ == "__main__":
    main()
