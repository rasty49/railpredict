# Results

Test period: June 2026, 55 major stations in North Rhine-Westphalia, evaluated once. The rules were fixed beforehand in [protocol.md](protocol.md).

## Answer

**Delays can be predicted with an average error of 1.8, 2.9 and 5.1 minutes about 15, 30 and 60 minutes ahead.** This is 10 to 12 % better than assuming that the current delay stays the same. The gain is reliable but modest: most of what can be known is already in the current delay.

![Forecast error by horizon](../reports/figures/error_by_horizon.png)

## Main comparison

Mean absolute error in minutes, with 95 % intervals over days.

| Method | 15 min | 30 min | 60 min |
|---|---|---|---|
| Assume on time | 5.07 | 7.37 | 10.33 |
| Historical median | 4.51 | 6.38 | 8.73 |
| **Delay stays the same** | 1.96 (1.83 to 2.08) | 3.31 (3.08 to 3.55) | 5.87 (5.36 to 6.39) |
| Delay + usual change | 1.92 | 3.22 | 5.49 |
| Linear regression | 1.92 | 3.20 | 5.43 |
| Random Forest | 1.94 | 3.19 | 5.40 |
| **Gradient boosting** | **1.76** (1.64 to 1.88) | **2.94** (2.72 to 3.16) | **5.14** (4.68 to 5.61) |
| Boosting against persistence | -0.20 (-0.20 to -0.19) | -0.37 (-0.40 to -0.35) | -0.73 (-0.79 to -0.66) |
| Forecasts | 342,369 | 261,609 | 169,202 |

![Improvement over persistence](../reports/figures/improvement.png)

## What stands behind the numbers

**The training objective matters more than the algorithm.** Boosting minimises absolute error; the linear model and the forest minimise squared error. On validation data, boosting with squared error is only slightly ahead of them:

| Validation, MAE | 15 min | 30 min | 60 min |
|---|---|---|---|
| Linear regression | 1.75 | 2.90 | 4.78 |
| Random Forest | 1.74 | 2.87 | 4.74 |
| Boosting, squared error | 1.70 | 2.81 | 4.65 |
| Boosting, absolute error | 1.59 | 2.62 | 4.39 |

The forest was also trained on fewer examples (200,000 instead of 600,000).

**The best model depends on the metric.** By RMSE, which punishes large errors, the Random Forest wins on the test period: 4.20, 6.66 and 10.61 minutes against 4.38, 6.87 and 11.06 for boosting.

**The model underestimates on average**, by 1.0, 1.6 and 3.1 minutes. It predicts the median, while a few very large delays pull the mean up. It is not a bug, but it matters if someone needs average delay.

**A rule of thumb goes far.** Adding the usual change on a section to the current delay needs no machine learning. At 60 minutes it achieves about half of the improvement.

## Which trains arrive late?

"Late" means 6 minutes or more.

| | 15 min | 30 min | 60 min |
|---|---|---|---|
| Share of late trains | 35 % | 38 % | 45 % |
| PR-AUC, current delay | 0.915 | 0.855 | 0.782 |
| PR-AUC, boosting | 0.947 | 0.904 | 0.857 |
| Precision, boosting | 95 % | 91 % | 85 % |
| Recall, boosting | 81 % | 71 % | 61 % |

An hour ahead, about 4 in 10 late trains are missed at the default threshold of 50 %.

## Can the uncertainty be trusted?

| 80 % interval | 15 min | 30 min | 60 min |
|---|---|---|---|
| Measured coverage | 81.2 % | 78.6 % | 77.5 % |
| Median width | 4.3 min | 6.7 min | 10.8 min |

Coverage is slightly too low at 60 minutes. June had more delays than May, on which the intervals were calibrated.

## Do disruption patterns exist?

Not as separate types. k-means found no clear groups (silhouette below 0.17 for every number of clusters). Hours lie on a line from calm to disrupted.

As a feature, the groups did not help. The error rose by 0.002 and 0.003 minutes at 15 and 30 minutes, and did not change measurably at 60.

A first run found an "extreme disruption" group with 52 minutes mean delay. It consisted of hours in which about 4 of 55 stations reported at all. Such hours are now excluded.

## Hypotheses

| Hypothesis | Outcome |
|---|---|
| Persistence is hard to beat at 15 minutes | Supported: 0.2 minutes, 10 % |
| The advantage grows with the horizon | Supported in minutes (0.20 to 0.73); in percent only slightly (10 to 12 %) |
| Clusters add little once the current delay is known | Supported on validation data |

## Limitations

- **Only trains that arrived** are included. Cancellations are not predicted.
- **One month of testing.** Results in winter or during strikes may differ.
- **No independent truth.** The recorded delay is DB's own.
- **Major NRW stations only,** and forecasts start only at departures.
- **16.5 % of the 15-minute forecasts** concern trains whose planned arrival had already passed. Without them, the error is 1.60 minutes for boosting and 1.78 for persistence.
- **No comparison with DB's own forecast** on the same trains. The data does not contain it at the right moments.
- **Weather, construction sites and other trains ahead on the track** are not used directly.
