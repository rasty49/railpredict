# Architecture

RailPredict is a pipeline of small commands. Each step reads files, writes files and can be repeated on its own.

```mermaid
flowchart LR
    HF[Hugging Face<br/>monthly files] -->|download| Raw[data/raw]
    Raw -->|build| Ex[data/processed/examples]
    Ex -->|tune, validate| Models[models/]
    Models -->|loss, importance, clusters| Reports[reports/*.json]
    Models -->|test, once| Reports
    Reports -->|figures, dashboard| Out[Figures and web page]
```

| Module | Task |
|---|---|
| `config.py` | Study rules: horizons, periods, stations, data version |
| `download.py` | Fetches fixed file versions and checks their SHA-256 |
| `stops.py` | Cleans raw records into one row per train and stop |
| `examples.py` | Builds forecast examples from what counts as known at the time |
| `models.py` | Baselines and models behind one interface: `fit` and `predict` |
| `evaluation.py` | Metrics, day-block intervals, interval calibration |
| `clusters.py` | Hourly network state for the disruption study |
| `experiments.py` | Runs the studies and guards the test period |
| `lookup.py` | Compares the model with a table of medians, on validation data |
| `availability.py` | Measures the leak of version 1 and two corrections, on validation data |
| `findings.py` | Describes the saved June forecasts. Runs no model |
| `audit.py` | Checks the finished study with separate code. Trains and chooses nothing |
| `figures.py`, `dashboard.py` | Present saved results. They never compute new ones |

## Decisions

**DuckDB for preparation, pandas for models.** The raw data has too many rows to join comfortably in memory. DuckDB can use the disk and has an `ASOF JOIN`, which finds the latest value known before a moment. That is exactly the question a leakage-free feature asks.

**One month at a time.** Joining all months at once wrote about 5 GB of temporary files. Month by month needs less than 1 GB.

**Models predict the change, not the delay.** The target is the delay on arrival minus the current delay. Every model therefore starts from the strong baseline and only learns the difference.

**Results are JSON files in Git.** Figures, dashboard and text can be checked against them. Data and trained models are too large and stay local.

**Not connected to TransitCore yet.** The history comes from a different source. Live forecasts would need recent arrivals at the target station, see the [model card](model_card.md).
