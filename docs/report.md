# Predicting train delays 15, 30 and 60 minutes ahead

*Scientific report, December 2026. Test period: June 2026, evaluated once. Independent check: [audit.md](audit.md).*

## Summary

When a train leaves an upstream stop, its arrival delay at a major station in North Rhine-Westphalia can be predicted with a mean absolute error of **1.76, 2.94 and 5.14 minutes** about 15, 30 and 60 minutes ahead. That is **10 to 12 % better than assuming that the current delay stays the same**. The gain is small but was present on every one of 30 test days. Most of what can be known is already in the current delay. The results hold only for trains that arrive.

## 1. Research question

> When a train leaves an upstream stop, how accurately can its arrival delay be predicted at a major NRW station that it should reach about 15, 30 or 60 minutes later, using only information available at that moment? How much better is this than assuming that the current delay stays the same?

The original question covered all public transport at any moment. The data only covers trains and is polled about four times a day, so the question was narrowed before any model was evaluated.

## 2. Data

Deutsche Bahn timetable and live data, collected by [piebro](https://huggingface.co/datasets/piebro/deutsche-bahn-data), CC BY 4.0. The version is pinned and checked by SHA-256.

| Period | Dates | Forecasts (15 / 30 / 60 min) | Use |
|---|---|---|---|
| Training | 14 Dec 2025 to 29 Apr 2026 | 1,699,826 / 1,320,959 / 878,611 | Fitting |
| Validation | 1 to 30 May 2026 | 347,073 / 267,388 / 176,046 | Settings, interval margin |
| Test | 1 to 30 June 2026 | 342,369 / 261,609 / 169,202 | One evaluation |

Targets are 55 major stations. The [data audit](dataset_audit.md) explains the cleaning rules.

## 3. Mathematical formulation

**Delay.** For train run $i$ and stop $s$ with planned time $p$ and recorded time $r$:

$$d_{i,s} = r_{i,s} - p_{i,s} \quad \text{(minutes)}$$

**Forecast.** The train leaves stop $o$ at $r_{i,o}$. The forecast is made at $t = r_{i,o} + 2$. It estimates the arrival delay $d_{i,g}$ at target $g$, where the planned running time $p_{i,g} - p_{i,o}$ lies in $[10,20]$, $[25,35]$ or $[50,70]$ minutes.

**Allowed information.** A recorded value with time $r$ may be used only if it was known at the forecast time. Historical averages use days that ended before:

$$\mathcal{I}_t = \{\text{timetable}\} \cup \{\,r : r + 2 \le t\,\} \cup \{\text{averages up to day}(i) - 2\}$$

**Baseline.** $\hat d^{\,\text{pers}} = d_{i,o}$

**Models** learn the change and add it to the current delay:

$$\hat d_{i,g} = \max\bigl(d_{i,o} + f(x_i),\; t - p_{i,g}\bigr), \qquad x_i \in \mathcal{I}_t$$

The maximum applies to every method: a train still on its way cannot have arrived already.

**Objectives.** The choice decides what a model predicts:

| Model | Minimises | Predicts |
|---|---|---|
| Ridge regression | $\sum (y - x^\top\beta)^2 + 10\lVert\beta\rVert^2$ | Mean |
| Random Forest | $\sum (y - f(x))^2$ | Mean |
| Gradient boosting | $\sum \lvert y - f(x)\rvert$ | Median |
| Interval bounds | $\sum \max(\tau u, (\tau - 1)u)$ with $u = y - f(x)$, $\tau \in \{0.1, 0.9\}$ | Quantiles |

The bounds are widened by a constant so that they cover 80 % of the validation period.

**Uncertainty.** The improvement is the mean paired difference $\Delta = \frac{1}{n}\sum_i \bigl(\lvert\hat d_i - d_i\rvert - \lvert\hat d_i^{\,\text{pers}} - d_i\rvert\bigr)$. Trains on one day share disruptions, so blocks of whole days are resampled, 10,000 times.

## 4. Results

![Forecast error by horizon](../reports/figures/error_by_horizon.png)

| Mean absolute error, minutes | 15 min | 30 min | 60 min |
|---|---|---|---|
| Assume on time | 5.07 | 7.37 | 10.33 |
| Historical median | 4.51 | 6.38 | 8.73 |
| **Delay stays the same** | 1.96 | 3.31 | 5.87 |
| Delay + usual change | 1.92 | 3.22 | 5.49 |
| Linear regression | 1.92 | 3.20 | 5.43 |
| Random Forest | 1.94 | 3.19 | 5.40 |
| **Gradient boosting** | **1.76** | **2.94** | **5.14** |

### Improvement over persistence

| | 15 min | 30 min | 60 min |
|---|---|---|---|
| Change in minutes | -0.20 | -0.37 | -0.72 |
| 95 % interval, 7-day blocks | -0.21 to -0.18 | -0.42 to -0.34 | -0.83 to -0.63 |
| Relative change | -10.0 % | -11.3 % | -12.4 % |
| Better on | 30 of 30 days | 30 of 30 days | 30 of 30 days |

![Improvement over persistence](../reports/figures/improvement.png)

**A simple rule goes far.** Adding the usual change on a section needs no machine learning. At 60 minutes it reaches about half of the improvement.

### The best model depends on the metric

| Root mean squared error, minutes | 15 min | 30 min | 60 min |
|---|---|---|---|
| Random Forest | **4.20** | **6.66** | **10.61** |
| Gradient boosting | 4.38 | 6.87 | 11.06 |

Boosting predicts the median, the forest the mean. Delay changes are skewed: most trains keep their delay, a few get much worse. The median therefore lies below the mean, and boosting underestimates by 1.0, 1.6 and 3.1 minutes on average. This bias explains 65 to 90 % of the gap in squared error. With the same objective, boosting beat the forest on both metrics in validation. The full evidence is in the [audit](audit.md#6-why-boosting-wins-on-mae-and-the-forest-on-rmse).

### Late trains and intervals

"Late" means 6 minutes or more.

| | 15 min | 30 min | 60 min |
|---|---|---|---|
| Late trains | 35 % | 38 % | 45 % |
| PR-AUC, current delay | 0.915 | 0.855 | 0.782 |
| PR-AUC, boosting | 0.947 | 0.904 | 0.857 |
| Precision / recall, boosting | 95 / 81 % | 91 / 71 % | 85 / 61 % |
| Coverage of the 80 % interval | 81.2 % | 78.6 % | 77.5 % |
| Median interval width | 4.3 min | 6.7 min | 10.8 min |

At 60 minutes, coverage is slightly too low. June had more delays than May, on which the margin was set.

### Disruption patterns

k-means on hourly delays at all stations found no separate types (silhouette below 0.17). Hours lie on a line from calm to disrupted. As model inputs, the groups did not help on validation data: +0.002, +0.003 and -0.001 minutes.

### Hypotheses, fixed beforehand

| Hypothesis | Outcome |
|---|---|
| Persistence is hard to beat at 15 minutes | Supported: 0.2 minutes |
| The advantage grows with the horizon | Supported in minutes. In percent it grows only from 10 to 12 |
| Clusters add little once the current delay is known | Supported on validation data |

## 5. Limitations

- **Only trains that arrive.** Of the trains that had left the upstream stop, 1.1, 3.0 and 5.9 % were cancelled before the target. They were already 16 to 18 minutes late on average.
- **Reconstructed knowledge.** We assume that a time was known 2 minutes after the event. Where this could be checked, 99.4 % were correct within one minute.
- **One test month.** Winter, strikes and a new timetable may give other results. The intervals do not cover this.
- **No independent truth.** Recorded delays are DB's own.
- **Major stations in NRW** and forecasts at departures only.
- **16.5 % of the 15-minute forecasts** concern trains whose planned arrival had already passed. Without them, the errors are 1.60 (boosting) and 1.78 (persistence).
- **Unequal training size.** The forest saw 200,000 examples, the other models up to 600,000.
- **No comparison with DB's own forecast**, which the data does not contain at the right moments.

## 6. Future work

1. **Predict cancellation together with delay**, which removes the largest limitation.
2. **Test on a new, untouched period.** June 2026 is used up. The polling gaps from July to November 2026 make those months unsuitable, so a later month is needed. Its rules must be fixed before it is opened.
3. **Record forecasts live**, to replace the 2-minute assumption with measured knowledge.
4. **Give intervals that adapt** to the recent level of disruption.
5. **Add inputs** from outside: weather, construction sites, trains ahead on the same track.
