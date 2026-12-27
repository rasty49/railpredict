"""A tiny invented railway in the format of the source files. SYNTHETIC, for tests only."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

BERLIN = ZoneInfo("Europe/Berlin")
STATIONS = ["Adorf", "Bstadt", "Cburg", "Dhausen", "Bochum Hbf", "Eheim", "Essen Hbf"]
STEP = 14  # minutes from one stop to the next


def local(moment: datetime) -> datetime:
    return moment.astimezone(BERLIN).replace(tzinfo=None)


def to_report(moment: datetime, *, later: bool) -> datetime:
    """The next or the previous of the four daily reports."""
    start = datetime(2026, 1, 1, 5, 51, tzinfo=UTC)
    number, rest = divmod(moment - start, timedelta(hours=6))
    return start + (number + (1 if later and rest else 0)) * timedelta(hours=6)


def write_source(
    folder: Path, days: int = 8, seed: int = 1, *, four_reports_a_day: bool = False
) -> tuple[Path, Path]:
    """Trains every 40 minutes on two lines. Each stop is polled before and after.

    The real source has about four reports a day. Then they come at 05:51, 11:51, 17:51 and
    23:51 UTC, and a station can be silent for hours after a forecast."""
    rng = random.Random(seed)
    planned_rows, change_rows = [], []
    for day in range(days):
        for number in range(24):
            start = datetime(2026, 1, 5 + day, 5, 0, tzinfo=UTC) + timedelta(minutes=40 * number)
            trip = f"{(number + 1) * 1111}-{local(start):%y%m%d%H%M}"
            delay = rng.choice([0, 0, 1, 4, 12])
            for index, station in enumerate(STATIONS, start=1):
                arrive = start + timedelta(minutes=STEP * (index - 1)) if index > 1 else None
                leave = start + timedelta(minutes=STEP * (index - 1) + 1)
                leave = leave if index < len(STATIONS) else None
                stop_id = f"{trip}-{index}"
                delay = max(0, delay + rng.choice([-2, -1, 0, 1, 3]))
                planned_rows.append(
                    {
                        "id": stop_id,
                        "station_name": station,
                        "eva": f"80{index}",
                        "train_type": "RE",
                        "line_number": f"RE{number % 2}",
                        "train_number": str(number),
                        "train_line_station_num": index,
                        "arrival_planned_time": local(arrive) if arrive else None,
                        "departure_planned_time": local(leave) if leave else None,
                        "arrival_is_canceled": False,
                        "departure_is_canceled": False,
                        "is_additional_stop": False,
                        "has_plan_record": True,
                    }
                )
                late = timedelta(minutes=delay)
                moment = arrive or leave
                assert moment
                for offset, wrong in ((-timedelta(hours=1), 5), (timedelta(hours=3), 0)):
                    shift = late + timedelta(minutes=wrong)
                    report = moment + offset
                    if four_reports_a_day:
                        report = moment - timedelta(hours=1) if wrong else (leave or moment) + late
                        report = to_report(report, later=not wrong)
                    change_rows.append(
                        {
                            "id": stop_id,
                            "eva": f"80{index}",
                            "snapshot_timestamp": report.replace(tzinfo=None),
                            "arrival_change_time": local(arrive + shift) if arrive else None,
                            "departure_change_time": local(leave + shift) if leave else None,
                            "arrival_cancellation_time": pd.NaT,
                        }
                    )
    paths = folder / "processed.parquet", folder / "change.parquet"
    pd.DataFrame(planned_rows).to_parquet(paths[0])
    pd.DataFrame(change_rows).to_parquet(paths[1])
    return paths
