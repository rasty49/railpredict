# RailPredict

How accurately can German train delays be predicted 15, 30 and 60 minutes ahead?

**About 10 to 12 % better than assuming that the current delay stays the same.** That is the honest answer from 773,000 forecasts in June 2026, a month no model had seen.

![Forecast error by horizon](reports/figures/error_by_horizon.png)

| Mean absolute error | 15 min | 30 min | 60 min |
|---|---|---|---|
| Assume on time | 5.1 min | 7.4 min | 10.3 min |
| Delay stays the same | 2.0 min | 3.3 min | 5.9 min |
| **Gradient boosting** | **1.8 min** | **2.9 min** | **5.1 min** |

## What makes the evaluation trustworthy

- **No look into the future.** A test shifts everything that became known after a forecast and checks that no input changes.
- **Rules before results.** The [protocol](docs/protocol.md) was committed before any model was evaluated.
- **One test run.** The command refuses to evaluate the test month twice.
- **A strong baseline.** Results are compared with the current delay, not with a naive guess.
- **Realistic uncertainty.** Intervals resample whole days, because trains on one day share the same disruptions.
- **The data was audited first.** The [audit](docs/dataset_audit.md) found, among other things, that the source's documentation gives the wrong time zone for one column.

## Read more

| Document | Content |
|---|---|
| [Results](docs/results.md) | All findings and limitations |
| [Model card](docs/model_card.md) | Intended use and weaknesses |
| [Notebook](notebooks/results.ipynb) | Exploration and results, already executed |
| `reports/dashboard.html` | Interactive dashboard, open it in a browser |
| [Architecture](docs/architecture.md) | Pipeline and design decisions |
| [Learning notes](docs/learning/README.md) | The ideas explained |

## Reproduce

Requires Python 3.12, [uv](https://docs.astral.sh/uv/) and about 10 GB of disk space. Tested on a laptop with 16 GB of memory. The times are rough and get much longer on battery power.

```bash
uv sync
uv run railpredict download    # 6 GB from Hugging Face, pinned and checked
uv run railpredict build       # up to 15 minutes
uv run railpredict validate    # about 10 minutes
uv run railpredict loss
uv run railpredict importance
uv run railpredict clusters
uv run railpredict test        # only if reports/test.json does not exist
uv run railpredict figures
uv run railpredict dashboard
```

Tests need no download. They use a small invented railway:

```bash
uv run pytest
```

## Limitations

Only trains, only major stations in North Rhine-Westphalia, only trains that arrived, and one test month. Details are in the [results](docs/results.md#limitations).

[Bahn-Vorhersage](https://gitlab.com/bahnvorhersage/bahnvorhersage) is a mature project for connection forecasts with far more data. RailPredict is a small, reproducible study, not a competitor.

## Data and licence

Code: [MIT](LICENSE). Data: Deutsche Bahn, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), collected by Piet Brömmel as [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data). The data was filtered, cleaned and aggregated for this study. It is not included here.
