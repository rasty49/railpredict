# RailPredict

**Can machine learning predict German train delays better than assuming the current delay persists?**

Yes, by about 10 %. But a lookup table does most of that without any learning, and 15 minutes ahead it even beats the model.

![Average error of the simple rule and the model, and where the gain comes from](reports/figures/headline.png)

When a train is 5 minutes late now, the obvious guess is that it will be 5 minutes late at the next big station too. This study asks how much better a trained model can do for trains in North Rhine-Westphalia, 15, 30 and 60 minutes ahead. It tests on a month that no model had seen. It works with archived data: what was known at each moment is reconstructed, not recorded live.

## What I found

**1. The model beats the simple rule on every test day.** June 2026, 773,180 forecasts, evaluated once:

| Average error (MAE) | 15 min | 30 min | 60 min |
|---|---|---|---|
| Delay stays the same | 1.96 min | 3.31 min | 5.87 min |
| Gradient boosting | **1.76 min** | **2.94 min** | **5.14 min** |
| Gain, 95 % interval over 7-day blocks | 0.18 to 0.21 | 0.34 to 0.42 | 0.63 to 0.83 |

**2. The gain comes from trains whose delay changes.** When it barely changes, the simple rule is better at 30 and 60 minutes. The simple rule also lands within 2 minutes slightly more often at every horizon (79.4 against 78.2 % at 15 minutes).

**3. Most of the gain needs no machine learning.** After the test, a review pointed out that my "smart" baseline was badly chosen. A table with the median change per section of track and current delay does much better:

![Average error of the simple rule, a lookup table and the model in May 2026](reports/figures/lookup.png)

This comparison uses May, because June may be used only once. The table still has to prove itself on a new month.

**4. "Which model is best?" depends on how you count.** Gradient boosting wins on average error, Random Forest on squared error. [Why](docs/explained.md#mae-or-rmse)

## Look at it yourself

![Interactive page with forecasts against outcomes](docs/images/page.png)

Download [`reports/dashboard.html`](reports/dashboard.html) and open it in a browser. It shows forecasts against outcomes, trains drawn by lot, and a slider that explains MAE and RMSE. No installation needed.

To run the code, you need [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
```

The tests run the complete study on a small invented railway in about two minutes, without a download. Repeating the real study takes about 10 GB of disk space and an hour: [reproduction guide](docs/reproduce.md).

## What is technically interesting

- **Hunting for leakage, and finding some.** DuckDB's `ASOF JOIN` picks the latest value before each forecast, and a test moves every later event by 37 minutes. An independent AI audit still found a gap: a *station report* hours later could decide whether an earlier forecast knew about another train. It touched 1.5 % of the forecasts in May and changed the average error by at most 0.003 minutes. [What happened](docs/audit.md#8-a-leak-that-the-tests-missed)
- **A test month opened once.** The [protocol](docs/protocol.md) was written first. The test command refuses a second run.
- **Two errors in the source data found and handled:** German local time stored without a zone, and old forecasts that look like observations. [Data audit](docs/dataset_audit.md)
- **Intervals that respect bad days.** Trains on one day share disruptions, so whole blocks of days are resampled.

## Limitations

- **Only trains that arrive.** For up to 6 % of the trains on their way, the target stop was cancelled. They are not in the numbers. Some of these cancellations were already decided when the forecast was made.
- **55 stations in North Rhine-Westphalia, one test month.** Winter, strikes or another timetable may differ.
- **Not a live test.** We assume that a time was known 2 minutes after the event. Where it could be checked, it was right within a minute in 99 % of cases. But the archive itself had recorded only 0.6 % of the departures by then, because it asks a few times a day.
- **The June result contains the leak described above.** It was not repeated, because June may be used only once.
- **15, 30 and 60 minutes are timetable minutes.** For a late train, the arrival can be further away or closer.
- **The freeze is self-reported.** Commit times prove little. [Hashes](reports/frozen.sha256) of models and forecasts were recorded after the test.
- **No live forecasts**, and no comparison with Deutsche Bahn's own.

[Bahn-Vorhersage](https://gitlab.com/bahnvorhersage/bahnvorhersage) is a mature project for connection forecasts with far more data. RailPredict is a small, transparent study.

## Read more

- [Scientific report](docs/report.md): formulas, all results, limitations
- [Explained simply](docs/explained.md): MAE and RMSE, leakage, intervals
- [Audit](docs/audit.md): what was checked afterwards and what was wrong
- [Reproduction guide](docs/reproduce.md) and [architecture](docs/architecture.md)
- [Model card](docs/model_card.md), [notebook](notebooks/results.ipynb), [changelog](CHANGELOG.md)

## Data and licence

Code: [MIT](LICENSE). Data: Deutsche Bahn, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), collected by Piet Brömmel as [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data). It was filtered, cleaned and aggregated for this study and is not included here. This project is not affiliated with Deutsche Bahn.
