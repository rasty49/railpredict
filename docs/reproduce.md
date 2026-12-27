# Reproduction guide

## Check without the data (about 2 minutes)

```bash
uv sync
uv run pytest
```

This runs every step below on a small invented railway.

## Repeat the study (about an hour, 10 GB of disk space)

Tested on Windows 11 with 8 cores and 16 GB of memory. DuckDB may use up to 8 GB.

| Step | What it does | Time |
|---|---|---|
| `uv run railpredict download` | 6 GB of source files, pinned version, checksums | depends on your connection |
| `uv run railpredict build` | Forecast examples from raw data | up to 15 min |
| `uv run railpredict validate` | Trains all methods, tests them on May | about 10 min |
| `uv run railpredict reproduce` | Tests your models on June and compares with the recorded result | about 1 min |

`reproduce` prints the difference for each method and fails if one is larger than 2 %. It never changes `reports/test.json`. It also writes the single forecasts to `data/processed/`, which the steps below need.

| Then, in any order | Writes |
|---|---|
| `uv run railpredict tune`, `loss`, `importance`, `clusters` | The side studies on May |
| `uv run railpredict lookup` | The lookup table against the model, on May (3 min) |
| `uv run railpredict availability` | The effect of the leak in version 1, on May (14 min) |
| `uv run railpredict audit`, `trace` | The checks of the finished study |
| `uv run railpredict findings`, then `figures`, `dashboard` | Tables, figures and the web page |

Small differences are normal: training uses several threads, and sums in a different order round differently.

## What is protected

- `test` refuses to run while `reports/test.json` exists. June was meant to be opened once.
- `validate` refuses to replace models once a test result and models exist. To train again, work in a copy and delete `models/`.
- `build` keeps finished months. After changing `stops.py`, delete `data/interim/` first.
- `reports/frozen.sha256` lists the hashes of the original models and forecasts. Your own files will have other hashes, because the files also store details such as library versions.

## Use a new month

Do not look at the data first. Write down the question, the methods and the metric, then train, then test once. Two things should be in that plan: the lookup table as the main reference, and forecasts rounded to whole minutes, since recorded delays are whole minutes.
