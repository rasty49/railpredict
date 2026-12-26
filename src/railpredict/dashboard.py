"""Writes the findings as one self-contained web page. No server needed."""

from __future__ import annotations

import json
from importlib.resources import files

from railpredict.config import REPORTS
from railpredict.figures import NAMES


def write_dashboard() -> None:
    results, findings, lookup = (
        json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("test", "findings", "lookup")
    )
    content = {
        "results": results,
        "findings": findings,
        "lookup": lookup,
        "names": NAMES,
        "period": "Test period: June 2026, evaluated once.",
    }
    data = json.dumps(content, separators=(",", ":")).replace("<", "\\u003c")
    page = files("railpredict").joinpath("dashboard.html").read_text(encoding="utf-8")
    target = REPORTS / "dashboard.html"
    target.write_text(page.replace("/*DATA*/", data), encoding="utf-8", newline="\n")
    print(f"written: {target}")
