"""Writes the results as one self-contained web page. No server needed."""

from __future__ import annotations

import json
from importlib.resources import files

from railpredict.config import REPORTS
from railpredict.figures import NAMES


def write_dashboard(source: str = "test") -> None:
    results = json.loads((REPORTS / f"{source}.json").read_text(encoding="utf-8"))
    period = {
        "test": "Test period: June 2026, evaluated once.",
        "validation": "Validation period: May 2026. Not the final result.",
    }[source]
    data = json.dumps({"results": results, "names": NAMES, "period": period}).replace(
        "<", "\\u003c"
    )
    page = files("railpredict").joinpath("dashboard.html").read_text(encoding="utf-8")
    target = REPORTS / "dashboard.html"
    target.write_text(page.replace("/*DATA*/", data), encoding="utf-8", newline="\n")
    print(f"written: {target}")
