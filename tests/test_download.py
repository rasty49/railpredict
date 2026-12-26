from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest

from railpredict import download

CONTENT = {"processed": b"timetable", "change": b"live values"}


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A fake Hugging Face. Any other address fails the test."""
    requests: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        requests.append(path)
        for kind, folder in download.FOLDERS.items():
            name = f"{folder}/data-2026-01.parquet"
            if path.endswith(f"/tree/{download.REVISION}/{folder}"):
                digest = hashlib.sha256(CONTENT[kind]).hexdigest()
                return httpx.Response(
                    200, json=[{"path": name, "lfs": {"oid": digest}}, {"path": "x"}]
                )
            if path.endswith(f"/resolve/{download.REVISION}/{name}"):
                return httpx.Response(200, content=CONTENT[kind])
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(answer))
    monkeypatch.setattr(download.httpx, "get", client.get)
    monkeypatch.setattr(download.httpx, "stream", client.stream)
    return requests


def test_downloads_the_pinned_files_once(server: list[str], tmp_path: Path) -> None:
    download.download_all(("2026-01",), tmp_path)
    assert (tmp_path / "change-2026-01.parquet").read_bytes() == b"live values"
    assert not list(tmp_path.glob("*.partial"))
    server.clear()
    download.download_all(("2026-01",), tmp_path)
    assert not [path for path in server if "/resolve/" in path]


def test_damaged_file_is_rejected(server: list[str], tmp_path: Path) -> None:
    (tmp_path / "change-2026-01.parquet").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        download.download_all(("2026-01",), tmp_path)


def test_missing_month_stops_with_an_error(server: list[str], tmp_path: Path) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        download._fetch("change", "2020-01", target=tmp_path, checksums={})
    assert not (tmp_path / "change-2020-01.parquet").exists()
