"""The experiment protocol. Fixed before any model was trained."""

from __future__ import annotations

from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW, INTERIM, PROCESSED = (ROOT / "data" / name for name in ("raw", "interim", "processed"))
REPORTS = ROOT / "reports"

DATASET = "piebro/deutsche-bahn-data"
REVISION = "049650ce6c895ee4c348af9b906e657560ca0de6"
MONTHS = ("2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06")

# Minutes of scheduled running time counted as "about 15, 30 or 60 minutes".
HORIZONS: dict[int, tuple[int, int]] = {15: (10, 20), 30: (25, 35), 60: (50, 70)}

# A departure time is treated as known this long after the departure (see the audit).
KNOWN_AFTER_MIN = 2
# A target counts only if its station was polled this soon after the planned arrival.
MAX_POLL_HOURS = 6
MAX_ABS_DELAY_MIN = 720

# Service dates, both ends included. One day is left out between neighbouring periods.
SPLITS: dict[str, tuple[date, date]] = {
    "train": (date(2025, 12, 14), date(2026, 4, 29)),
    "validation": (date(2026, 5, 1), date(2026, 5, 30)),
    "test": (date(2026, 6, 1), date(2026, 6, 30)),
}
EXCLUDED_DATES = (date(2026, 3, 29),)  # clock change

TARGET_STATIONS = (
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
)  # fmt: skip
