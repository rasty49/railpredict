"""Downloads the monthly source files at a pinned revision and verifies their checksums."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from railpredict.config import DATASET, MONTHS, RAW, REVISION

FOLDERS = {"processed": "monthly_processed_data", "change": "monthly_processed_data_change"}
_API = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}"
_FILES = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"


def download_all(months: tuple[str, ...] = MONTHS, target: Path = RAW) -> None:
    """Fetch what is missing, two files at a time. Existing files are only verified."""
    target.mkdir(parents=True, exist_ok=True)
    checksums = _expected_checksums()
    jobs = [(kind, month) for month in months for kind in FOLDERS]
    with ThreadPoolExecutor(2) as pool:
        for line in pool.map(lambda job: _fetch(*job, target=target, checksums=checksums), jobs):
            print(line, flush=True)


def _expected_checksums() -> dict[str, str]:
    found: dict[str, str] = {}
    for folder in FOLDERS.values():
        response = httpx.get(f"{_API}/{folder}", timeout=60).raise_for_status()
        found |= {item["path"]: item["lfs"]["oid"] for item in response.json() if "lfs" in item}
    return found


def _fetch(kind: str, month: str, *, target: Path, checksums: dict[str, str]) -> str:
    remote = f"{FOLDERS[kind]}/data-{month}.parquet"
    local = target / f"{kind}-{month}.parquet"
    status = "already present"
    if not local.exists():
        partial = local.with_suffix(".partial")
        with (
            httpx.stream("GET", f"{_FILES}/{remote}", timeout=120, follow_redirects=True) as reply,
            partial.open("wb") as file,
        ):
            reply.raise_for_status()
            for chunk in reply.iter_bytes(1 << 20):
                file.write(chunk)
        partial.replace(local)
        status = "downloaded"
    with local.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != checksums[remote]:
        raise ValueError(f"{local} does not match the published checksum; delete it and retry")
    return f"{local.name}: {status}, checksum ok"
