# RailPredict

**How accurately can German train delays be predicted 15, 30 and 60 minutes ahead, and how sure can we be?**

A reproducible study on 789,000 German train runs, with a strict separation between what was known and what happened later.

![Forecast error by horizon](reports/figures/error_by_horizon.png)

## Result

Tested once, on June 2026, a month no model had seen (773,180 forecasts):

| Mean absolute error | 15 min | 30 min | 60 min |
|---|---|---|---|
| Assume on time | 5.07 min | 7.37 min | 10.33 min |
| Assume the delay stays the same | 1.96 min | 3.31 min | 5.87 min |
| **Gradient boosting** | **1.76 min** | **2.94 min** | **5.14 min** |
| Improvement over "stays the same" | 10.0 % | 11.3 % | 12.4 % |
| 95 % interval, in minutes | 0.18 to 0.21 | 0.34 to 0.42 | 0.63 to 0.83 |

- **The gain is small but reliable.** Boosting was better on each of the 30 test days.
- **The best model depends on the question.** Random Forest wins when large errors count more.
- **The numbers hold only for trains that arrive.** Up to 6 % of the trains on their way were cancelled later.

![Improvement over persistence](reports/figures/improvement.png)

## Why you can trust the evaluation

| Risk | Protection |
|---|---|
| Features that know the future | A test shifts everything after a forecast and checks that no feature moves. Separate code rebuilt the features of 300 real examples and got identical values |
| Choosing the best of many results | The [protocol](docs/protocol.md) was committed before any model was evaluated. The command refuses a second test run |
| A weak baseline | The reference is the current delay, not the timetable |
| Intervals that are too narrow | Whole blocks of days are resampled, because bad days come in groups |
| Errors nobody looked for | A critical [audit](docs/audit.md) after the results, including what it could not check |

## Read more

| Document | Content |
|---|---|
| [Scientific report](docs/report.md) | Question, formulas, results, limitations |
| [Audit](docs/audit.md) | One forecast traced from raw data to output, leakage, selection bias |
| [Notebook](notebooks/results.ipynb) | Exploration and results, already executed |
| `reports/dashboard.html` | Interactive dashboard. Download it and open it in a browser |
| [Model card](docs/model_card.md) | Intended use and weaknesses |
| [Architecture](docs/architecture.md) | Pipeline and design decisions |
| [Data audit](docs/dataset_audit.md) | What the source can and cannot support |
| [Learning notes](docs/learning/README.md) | The ideas explained |

## Quick start

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if needed.

```bash
uv sync
uv run pytest
```

The tests need no download. They run the complete study on a small invented railway in about two minutes.

## Reproduce the study

Needs about 10 GB of disk space. Tested on a laptop with 16 GB of memory.

```bash
uv run railpredict download     # 6 GB, pinned version, checksums verified
uv run railpredict build        # examples from raw data, up to 15 minutes
uv run railpredict tune         # settings on validation data
uv run railpredict validate     # all methods, about 10 minutes
uv run railpredict loss         # same model, different objective
uv run railpredict importance   # what the model relies on
uv run railpredict clusters     # disruption patterns
uv run railpredict test         # refuses if reports/test.json exists
uv run railpredict audit        # checks of the finished study
uv run railpredict trace        # one forecast, step by step
uv run railpredict figures
uv run railpredict dashboard
```

`test` refuses to run in this repository, because the result is already recorded. To repeat it, delete `reports/test.json` in a copy.

## Limitations

Only trains that arrive, only major stations in North Rhine-Westphalia, one test month, and forecasts at departures only. RailPredict makes no live forecasts. The [report](docs/report.md#5-limitations) has the full list.

[Bahn-Vorhersage](https://gitlab.com/bahnvorhersage/bahnvorhersage) is a mature project for connection forecasts with far more data. RailPredict is a small, transparent study, not a competitor.

## Data and licence

Code: [MIT](LICENSE). Data: Deutsche Bahn, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), collected by Piet Brömmel as [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data). The data was filtered, cleaned and aggregated for this study. It is not included here.
