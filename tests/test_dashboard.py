from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from railpredict import dashboard


def test_page_contains_the_results_and_cannot_be_broken_by_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = {"15": {"models": [], "note": "</script><b>"}}
    (tmp_path / "test.json").write_text(json.dumps(results), encoding="utf-8")
    for name in ("findings", "lookup"):
        (tmp_path / f"{name}.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(dashboard, "REPORTS", tmp_path)
    dashboard.write_dashboard()
    page = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)
    assert match is not None
    assert json.loads(match[1])["results"] == results
