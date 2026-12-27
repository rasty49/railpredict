# Predicting train delays 15, 30 and 60 minutes ahead

*Scientific report, December 2026. Test period: June 2026, evaluated once. Independent check: [audit.md](audit.md).*

## Summary

When a train leaves an upstream stop, its arrival delay at a major station in North Rhine-Westphalia can be predicted with a mean absolute error of **1.76, 2.94 and 5.14 minutes** about 15, 30 and 60 minutes ahead. That is **10 to 12 % better than assuming that the current delay stays the same**. The gain was present on every one of 30 test days. However, a lookup table without any learning reaches most of it on validation data and is better at 15 minutes, and the simple rule lands within 2 minutes slightly more often. The results hold only for trains that arrive.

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

**Allowed information.** A recorded value with time $r$ may be used only if it was known at the forecast time. Historical averages use days that ended before. (Version 1 breaks this rule in one place, see [below](#how-much-did-the-leak-matter).)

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

A constant is added to the bounds so that they cover 80 % of the validation period. It turned out to be almost zero (0.00, 0.00 and 0.02 minutes), so these are practically the plain quantile forecasts.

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

### Where the model loses

These results were computed from the saved forecasts after the test. The first version of this report did not mention them.

| Share of forecasts within 2 minutes (secondary metric of the protocol) | 15 min | 30 min | 60 min |
|---|---|---|---|
| Delay stays the same | **79.4 %** | **63.1 %** | **46.2 %** |
| Gradient boosting | 78.2 % | 62.5 % | 45.2 % |
| Boosting better on | 0 of 30 days | 6 of 30 | 6 of 30 |

| MAE by real change of the delay, 60 min ahead | 0 to 2 min | 3 to 10 min | more than 10 min |
|---|---|---|---|
| Share of trains | 46 % | 39 % | 15 % |
| Delay stays the same | **0.96** | 5.33 | 22.6 |
| Gradient boosting | 1.53 | **3.84** | **19.9** |

Recorded delays are whole minutes, and boosting predicts fractions. On May data, rounding its forecasts raises the share within 2 minutes from 80, 66 and 50 % to 84, 72 and 57 % and does not harm the MAE. We did not try this on June.

### A better simple rule

The baseline "delay + usual change" uses the mean change on a section. For MAE, the median is the right choice ([explanation](explained.md#mae-or-rmse)). A review after the test pointed this out. We then built one table, without tuning it: the median change per train type, line, origin, target and range of the current delay, from the training period. It needs at least 20 trains per entry, else it uses the whole section, else no change.

**May 2026, validation data. The table has not been tested on June.**

| MAE, minutes | 15 min | 30 min | 60 min |
|---|---|---|---|
| Delay stays the same | 1.78 | 2.98 | 5.06 |
| Delay + mean change | 1.77 | 2.96 | 4.87 |
| **Lookup table of medians** | **1.55** | 2.66 | 4.54 |
| Gradient boosting | 1.59 | **2.62** | **4.39** |
| Boosting minus table, 95 % interval over days | +0.036 to +0.044 | -0.051 to -0.038 | -0.172 to -0.129 |
| Share of boosting's gain that the table reaches | 121 % | 88 % | 78 % |

- **15 minutes ahead, the table is better on all 30 days.**
- **At 30 minutes, learning adds 0.04 minutes**, less than 3 seconds. At 60 minutes it adds 0.15 minutes.
- **One reason is a gap in our features:** the model was never told at which station the forecast starts. With that station added, its error at 15 minutes falls to 1.57. That closes about half of the distance.

Boosting's settings were chosen on the same May data, so this comparison slightly favours the model.

### How much did the leak matter?

An independent AI audit found that version 1 chose the recent arrivals of *other* trains with a rule that looks at station reports up to six hours later. Five of 27 features depend on it. Two corrected versions and a version without these features were trained and compared on **May** data. June was not used again.

| Mean absolute error in May, minutes | 15 min | 30 min | 60 min |
|---|---|---|---|
| Delay stays the same | 1.783 | 2.983 | 5.059 |
| Boosting, version 1 | 1.589 | 2.617 | 4.391 |
| **Boosting, corrected:** every recorded arrival, assumed known after 2 minutes | **1.588** | **2.620** | **4.390** |
| Boosting, strict: other trains only if the archive had them by then | 1.602 | 2.641 | 4.444 |
| Boosting without other trains | 1.591 | 2.640 | 4.451 |

- **The leak hardly mattered.** It changed an input in 1.4 to 1.6 % of the forecasts. The error changed by at most 0.003 minutes, and not always in favour of version 1.
- **Without other trains, 91 to 99 % of the gain remains.** So most of what boosting learned comes from the train itself, the timetable and past days.
- **What this does not show:** that a live system would do as well. Every version assumes that the delay of the train itself is known 2 minutes after departure. The archive had recorded that for 3,300 of 585,750 departures (0.6 %).
- **For June, this is an indication, not a proof.** The same flaw is in the June result, and we did not measure its effect there.

`uv run railpredict availability` repeats this. The numbers are in `reports/availability.json`.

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
| Precision / recall, current delay | 92 / 80 % | 87 / 69 % | 84 / 53 % |
| Precision / recall, boosting | 95 / 81 % | 91 / 71 % | 85 / 61 % |
| Coverage of the 80 % interval | 81.2 % | 78.6 % | 77.5 % |
| Coverage on the worst day | 78 % | 72 % | 68 % |
| Coverage for trains already 30 minutes late | 76 % | 78 % | 74 % |
| Median interval width | 4.3 min | 6.7 min | 10.8 min |

At 60 minutes, coverage is too low: below 75 % on 8 of 30 days. When the interval misses, the train is usually later than its upper end (15 % against 7 % below). June had more delays than May.

### Train types

60 minutes ahead, all types with at least 2,000 forecasts. NX, ERB, VIA and WFB are regional trains of other operators.

| Type | Forecasts | Delay stays the same | Gradient boosting |
|---|---|---|---|
| NX | 40,639 | 7.33 | 6.47 |
| S | 40,089 | 4.21 | 3.79 |
| RE | 23,254 | 5.40 | 4.50 |
| ICE | 17,555 | 7.71 | 6.79 |
| RB | 14,153 | 4.28 | 3.85 |
| ERB | 12,785 | 5.64 | 4.93 |
| VIA | 5,551 | 7.25 | 6.00 |
| IC | 4,647 | 6.46 | 5.67 |
| WFB | 2,568 | 4.91 | 4.48 |
| other | 7,961 | 6.22 | 5.33 |

At every horizon, boosting is better for each type of this size. Among the rare types it can be worse: SBH, 15 minutes ahead, 710 forecasts, 1.63 against 1.49.

### Disruption patterns

k-means on hourly delays at all stations found no separate types (silhouette below 0.17). Hours lie on a line from calm to disrupted. As model inputs, the groups did not help on validation data: +0.002, +0.003 and -0.001 minutes.

### Hypotheses, fixed beforehand

| Hypothesis | Outcome |
|---|---|
| Persistence is hard to beat at 15 minutes | Not supported. The gain is 0.2 minutes, but on every day, and on May data a lookup table gains 13 %. We had fixed no threshold for "hard" |
| The advantage grows with the horizon | Supported in minutes. In percent it grows only from 10 to 12 |
| Clusters add little once the current delay is known | Supported on validation data |

## 5. Limitations

- **Only trains that arrive.** Of the trains that had left the upstream stop, 1.1, 3.0 and 5.9 % did not arrive because the target stop was cancelled. They were already 16 to 18 minutes late on average. An earlier version of this report said "cancelled before the target", as if it had always happened on the way. In May, 78, 62 and 37 % of these cancellations had a decision time before the forecast (15, 30 and 60 minutes). A cancelled stop can also mean that the train ran but skipped it.
- **Reconstructed knowledge.** This is a retrospective study. We assume that a time was known 2 minutes after the event. Where this could be checked, 99.4 % were correct within one minute. That shows the times are accurate, not that they were available: the archive had 0.6 % of the departures by then.
- **A leak in version 1.** Later station reports could change five features. The effect in May was [very small](#how-much-did-the-leak-matter). The June result contains it.
- **The horizon is timetable time.** The real time until arrival differs when a train is late.
- **One test month.** Winter, strikes and a new timetable may give other results. The intervals do not cover this.
- **No independent truth.** Recorded delays are DB's own.
- **Major stations in NRW** and forecasts at departures only.
- **16.5 % of the 15-minute forecasts** concern trains whose planned arrival had already passed. Without them, the errors are 1.60 (boosting) and 1.78 (persistence).
- **Unequal training size.** The forest saw 200,000 examples, the other models up to 600,000.
- **No comparison with DB's own forecast** on the same trains. For other trains in March, its error is listed in the [data audit](dataset_audit.md).
- **Few independent days.** 30 days are about four blocks of 7 days, so the intervals are probably still too narrow.

## 6. Future work

1. **Predict cancellation together with delay**, which removes the largest limitation.
2. **Test on a new, untouched period.** June 2026 is used up. A [protocol for a second study](ml_value_protocol.md) plans tests on August 2026 and February 2027, with the lookup table as the main reference and the origin station as a feature.
3. **Record forecasts live**, to replace the 2-minute assumption with measured knowledge.
4. **Give intervals that adapt** to the recent level of disruption.
5. **Add inputs** from outside: weather, construction sites, trains ahead on the same track.
