# Protocol for a second study: what does machine learning add?

**Status: draft of 27 December 2026. No new test month has been downloaded or evaluated for it.** The study starts only after the author has approved this text and the approved version is committed and tagged as `protocol-2`. Later changes are listed at the end, with their reason.

The first study, its [protocol](protocol.md), models and results stay unchanged. This one gets its own code paths and result files.

## 1. Question

> How much predictive value does machine learning provide beyond simple statistical delay correction methods?

**Why ask?** In the first study, gradient boosting beat "the delay stays the same" by 10 to 12 %. A later check on May data showed that a lookup table of medians reaches 121, 88 and 78 % of that gain at 15, 30 and 60 minutes. That check was made after the fact, on data that had also been used to choose boosting's settings. It suggests an answer but cannot settle it.

**The first comparison was not fair to either side.** This protocol removes the known differences:

| Difference in the first study | Now |
|---|---|
| The table knew the station where the forecast starts. The models did not | All learned models get it |
| The table predicts the median. The linear model and the forest predict the mean | Every method aims at the median. Mean versions are reported separately |
| The table saw all training rows. The models saw 200,000 to 600,000 | Same rows for all in the main comparison, plus a learning curve |
| Table values are often whole minutes, like the records. The models predict fractions | Results with and without rounding for all |

## 2. Methods

Let $d_o$ be the delay at departure from the origin, $d_g$ the delay at the target, and $y = d_g - d_o$ the change. As before, no method may predict an arrival before the forecast time.

| # | Method | Forecast | Uses |
|---|---|---|---|
| 1 | Persistence | $d_o$ | Current delay |
| 2 | Historical median | median of $d_g$ per train type, line and target | No live data |
| 3 | Lookup table | $d_o +$ median of $y$ per train type, line, origin, target and band of $d_o$ | Current delay and history |
| 4 | Linear regression | $d_o + x^\top\beta$, minimising $\sum\lvert y - x^\top\beta\rvert + \lambda\lVert\beta\rVert^2$ | All features |
| 5 | Random Forest | $d_o +$ mean over trees of the leaf median of $y$ | All features |
| 6 | Gradient boosting | $d_o + f(x)$, minimising $\sum\lvert y - f(x)\rvert$ | All features |

- **The table is taken as it is:** bands with upper ends 0, 2, 5, 10 and 20 minutes, at least 20 trains per entry, then the section without bands, then no change.
- **Boosting keeps its settings:** 300 trees, 63 leaves, learning rate 0.08.
- **The linear model and the forest** get four settings each, chosen on May by MAE at 30 minutes, like boosting in the first study.
- **"All features"** are the 27 of the first study plus the origin station. No new features are added. The question is what learning adds, not what more data adds.

## 3. Data

| Period | Dates | Use |
|---|---|---|
| Fit | 14 December 2025 to 29 April 2026 | Fit all methods while choosing settings |
| Choice | 1 to 30 May 2026 | Choose settings and check the code |
| Final fit | 14 December 2025 to 30 May 2026 | All methods are fitted once more, with fixed settings |
| *Not used* | June 2026 | Already used as a test. It is neither a test nor a basis for choices here |
| *History only* | July 2026 | Only as past days for the historical averages |
| **Test A** | **1 to 31 August 2026** | One evaluation |
| **Test B** | **1 to 28 February 2027** | One evaluation. The data does not exist yet |

The cleaning rules, the 55 target stations, the horizons and the two-minute delay are those of the first study.

### Why these months

What we know about each month comes from the [data audit](dataset_audit.md#6-does-polling-create-bias). It looked at how often stations were polled, not at forecast errors.

**August is not completely unseen.** The audit also computed one number from its delays: the mean delay at the target stations on 10 to 12 August, 7.42 minutes. It says nothing about which method is better. As a check, the main result is repeated without these three days.

| Month | Time in polling gaps over 7 h | Verdict |
|---|---|---|
| July 2024 to October 2025 | not checked | Unsuitable: far fewer stations, so earlier stops of a train are often missing |
| November 2025 | 9 % | Unsuitable as a test: it lies before the training period, and nothing comparable lies before it |
| December 2025 to May 2026 | 1 to 10 % | Used for training and choices |
| June 2026 | 13 % | Used up |
| July 2026 | 48 % | Unsuitable |
| **August 2026** | **19 %** | **Suitable, with the checks below.** 99.98 % of arrivals observed in a sample of three days |
| September 2026 | 44 % | Unsuitable |
| October, November 2026 | 65 %, 91 % | Unsuitable |
| December 2026 | not checked; 112 hours missing | Unsuitable. The timetable also changes on 13 December |
| **February 2027** | unknown | **Suitable if it passes the checks.** Otherwise March, then April 2027 |

- **Test A asks:** does the result hold in another season, under the same timetable? August lies largely in the school holidays. The report of the first study called all months from July to November unsuitable. For August that was too strict.
- **Test B asks:** does it survive a new timetable? It is also the stronger test, because its data is recorded after this protocol. It is evaluated twice: with the methods of the final fit, unchanged, and after a new fit on 13 December 2026 to 30 January 2027 with the same settings.

### Fixed data version for Test A

Dataset `piebro/deutsche-bahn-data`, revision `049650ce6c895ee4c348af9b906e657560ca0de6`, as in the first study.

| File | SHA-256 |
|---|---|
| `monthly_processed_data/data-2026-07.parquet` | `d697af2df5a98574161929a1874b8a4f01a5da3e676695179567552008139377` |
| `monthly_processed_data_change/data-2026-07.parquet` | `cb58efb70b8b89ce875a8e83944a54db2f1ac0d7037d05426b00a02096fa7732` |
| `monthly_processed_data/data-2026-08.parquet` | `d14e9e1ea9afdafc259fa480ce03732c1c81c296df519770d37f8dfcf7b25456` |
| `monthly_processed_data_change/data-2026-08.parquet` | `6e174da23e2b0d6094e79d45ddc2f3662d8f84bb28228a5ed7d9e780056574ed` |

The hashes come from the file list. The files were not downloaded for this study.

### Checks before a test month is opened

They use planned times and polling times only, never delays. A month fails if one of them fails.

1. At most 20 % of the time lies in polling gaps of more than 7 hours.
2. At least 70 % of the planned arrivals were polled within 6 hours.
3. At least 24 days remain after days with less than 50 % such arrivals are dropped.

If August fails, there is no Test A, and that is reported.

**A remaining bias:** the gaps hit certain hours more than others. As a check, the main result is repeated with each hour of the day weighted by its planned number of arrivals.

## 4. Main result

For each horizon, on the same trains:

$$\Delta = \mathrm{MAE}_{\text{table}} - \mathrm{MAE}_{\text{boosting}}$$

**Smallest difference that matters: 0.1 minutes.** That is one minute for every tenth train. The records themselves are whole minutes. The number is a judgement, and it was fixed knowing the May results: −0.04 at 15 minutes and +0.15 at 60, without the origin station for boosting.

| The interval for $\Delta$ lies | Conclusion |
|---|---|
| entirely above 0.1 | Machine learning adds relevant value |
| entirely below 0.1 | It adds no relevant value beyond the table |
| across 0.1 | Undecided |

**Interval:** paired differences, blocks of 7 days resampled 10,000 times. Three horizons are tested, so each interval has 98.3 % ($1 - 0.05/3$). Blocks of 1 and 3 days are reported too.

**Is one month enough?** On May data this interval was −0.046 to −0.033 at 15 minutes and 0.118 to 0.188 at 60. The width is well below 0.1. But 31 days hold only four or five blocks, so the interval is probably too narrow, and it covers only the season tested. That is why there is a Test B.

**Share of the gain,** as a description:

$$G = \frac{\mathrm{MAE}_{\text{persistence}} - \mathrm{MAE}_{\text{table}}}{\mathrm{MAE}_{\text{persistence}} - \mathrm{MAE}_{\text{boosting}}}$$

It is unstable when the denominator is small, so it never decides anything.

### Hypotheses

1. At 15 minutes, boosting adds no relevant value ($\Delta < 0.1$).
2. At 60 minutes, it does ($\Delta > 0.1$).
3. $\Delta$ grows with the horizon.
4. $\Delta$ comes mainly from trains that are already 10 or more minutes late, not from the rest.
5. Under a new timetable without a new fit (Test B), the table loses more than boosting, because its keys no longer match.

Hypotheses 1 and 2 are decided by the table above. The others are described with intervals and called exploratory.

## 5. Further measures

**Prediction.** MAE, RMSE, mean error and share within 2 minutes for all six methods, as in the first study. Also the squared-error versions of methods 4 to 6, and all methods with rounded forecasts.

**Robustness.** $\Delta$ and MAE for:

| View | Groups |
|---|---|
| Amount of training data | 10,000, 50,000, 200,000, 600,000 and all rows, three random draws each. The forest stops at 600,000 |
| Known sections | Rows where the table uses the band, only the section, or nothing |
| Current delay | under 3, 3 to 9, 10 and more minutes |
| Disruption | Days in three groups by mean delay |
| Train type | All types with at least 2,000 forecasts |
| Missing live data | The values of the target station and the last train of the line are removed at prediction time. The table does not need them |
| Timetable change | Test B without and with a new fit |

**Cost.** Measured on one named computer, with nothing else running. These measurements need no test data.

| Quantity | How |
|---|---|
| Training time | Wall time and processor time, median of 3 runs, 4 threads |
| Memory for training | Peak memory of a fresh process, minus the same process after loading the data |
| Size of the model | File size without compression, and memory after loading |
| Time for one forecast | 1,000 single calls after 100 warm-up calls: median and 99th percentile, 1 thread |
| Time for many forecasts | 100,000 rows at once, 4 threads |
| Input needed | Number of features, and time to compute them for one train. The table needs five known values. The models also need recent arrivals at the target station |

Each method is measured in a form one would really use. For the table, that is a dictionary, not a join of data frames. Both forms must give the same forecasts.

**There is no combined score of quality and cost.** The report shows a chart of MAE against time per forecast and lets readers weigh them.

## 6. Rules for the work

1. Approve this protocol, commit it and tag it.
2. Write and test all code on the invented railway and on data up to May. Measure the costs.
3. Fit the final models. Commit their hashes.
4. Run the checks for August. Commit the result.
5. Evaluate Test A once. The command refuses a second run, as in the first study.
6. Write down the result of Test A before the data of Test B is opened.
7. If an error in the code is found after a test, the old result stays in the report next to the corrected one, with the reason.

Results that contradict the hypotheses are reported like the others.

## 7. Known limits before seeing results

- **The author knows the May and June results.** The hypotheses are therefore not blind guesses.
- **Only trains that arrive** are counted. In June, up to 5.9 % were cancelled on the way.
- **One set of features.** A richer model, for example with the trains ahead on the track, could add more. This study cannot exclude that.
- **One region and one data source.** The true delay is Deutsche Bahn's own record.
- **The table was designed after the first test.** Its form was not tuned, but it was built knowing the data up to June.
- **Costs depend on the computer and on scikit-learn.** Differences below a factor of two should not be interpreted.

## Changes after approval

None.
