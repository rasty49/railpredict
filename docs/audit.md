# Audit of the finished study

Done on 26 December 2026, after the test period had been evaluated. Nothing was tuned or evaluated again. The test predictions were saved during the single test run, and this audit reads them.

Reproduce with `uv run railpredict audit` and `uv run railpredict trace`. Numbers: [reports/audit.json](../reports/audit.json).

## Verdict

**No error was found that would invalidate the June results.** They stay frozen. Two limits turned out to be more important than first reported:

1. **The results hold only for trains that arrive.** In June, 1.1 %, 3.0 % and 5.9 % of the trains that had left the upstream stop were cancelled before the target (15, 30 and 60 minutes).
2. **Knowledge at forecast time is reconstructed.** The source did not record what was known at that minute. See the trace below.

## 1. One forecast, from raw data to output

S1 from Düsseldorf to Dortmund on 10 June 2026, forecast for Bochum Hbf. Times are UTC. Run `-6460516812909385421-2606100337`.

| Step | Value |
|---|---|
| Upstream stop | Mülheim-Styrum, planned departure 02:12, recorded 02:37: **25 minutes late** |
| **Forecast time** | 02:37 + 2 minutes = **02:39** |
| Target | Bochum Hbf, planned arrival 02:43, 31 minutes of scheduled running time |
| Baseline: delay stays the same | 25.0 minutes |
| Gradient boosting | **25.9 minutes**, 80 % interval 21.7 to 30.4 |
| What happened | Arrived 03:11: **28 minutes late** |

**Known at 02:39:** the timetable, all 13 departures up to Styrum, 3 arrivals at Bochum in the last hour (8.7 minutes late on average), and averages from 8 June or earlier (this line usually gains 1.5 minutes on this section).

**Not known, and not used:** the next stop, Mülheim Hbf, was reached at 02:40, one minute after the forecast. That record and all later ones are excluded.

**The weak point.** The source polled Styrum at 04:53, more than two hours after the forecast. We therefore assume that DB knew the departure at 02:39. We cannot see it in this row. The evidence comes from the stops that happened to be polled 2 to 5 minutes after an event, and polled again at least 30 minutes later:

| March 2026 | n | Already final | Within 1 minute | Mean error |
|---|---|---|---|---|
| Departures | 30,749 | 97.2 % | 99.4 % | 0.05 min |
| Arrivals | 30,075 | 98.2 % | 99.6 % | 0.03 min |

The arrival check is new. Before, the rule for "recent arrivals" was assumed from the departure check.

## 2. Leakage

| Risk | Check | Result |
|---|---|---|
| **Temporal leakage** | Separate code deletes every record from after the forecast, then rebuilds the features for 300 random real examples | All 12 features identical |
| Same, for the most important feature (`hist_change`) | Separate code, 30 examples | Value and count identical |
| **Target leakage** | A test shifts all times after a forecast by 37 minutes | No feature changes. **But see [section 8](#8-a-leak-that-the-tests-missed)** |
| **Trip overlap** | Trips that appear in two periods | 0 of 788,856 |
| **Time overlap** | Hours between the last training arrival and the first validation forecast, and likewise for the test | 18.7 and 14.7 hours |
| Repeated examples | Same arrival twice within a horizon | 0 |

**The first comparison failed**, for up to 96 % of examples. The cause was the audit code: it had left out two data rules of the study, the start date and the polling rule. With the same rules, every value matched. **This was a warning, and we misread it:** the polling rule does not belong in the features. See [section 8](#8-a-leak-that-the-tests-missed).

**Historical averages keep moving during the test.** On 20 June, "usual delay" includes trains up to 18 June. A live system would know this too, so it is not leakage. The model itself was frozen.

## 3. Selection bias

Every scheduled forecast in June, 60 minutes ahead:

| Outcome | Share | Delay at the upstream stop |
|---|---|---|
| Evaluated | 81.8 % | 6.5 min |
| Cancelled before the forecast | 10.7 % | No forecast would be made |
| **Left the upstream stop, target stop cancelled** | **5.1 %** | **16.1 min** |
| Station not polled within 6 hours | 2.3 % | 11.3 min |
| Arrival or departure not recorded | 0.15 % | 21.0 min |

- **These trains were already very late.** Not all were cancelled *after* the forecast: see the [report](report.md#5-limitations). A traveller on such a train gets a forecast that never comes true. The published errors do not include this.
- **June was harder than the training months.** The share cancelled before the forecast doubled from 5 % to 11 %.
- **The polling rule is not perfectly neutral.** It ignores the outcome, but the dropped hours had somewhat more delay.
- **Unrecorded arrivals** are too few to matter.

## 4. What was fitted, and on what?

The fitted values were recomputed from training rows and compared with the saved models. The last column shows that the check would notice extra data.

| Fitted part | Difference to training data | If May were included |
|---|---|---|
| Means for scaling (linear) | < 0.00000001 standard deviations | 0.3 |
| Medians for missing values (forest) | 0 | up to 507 |
| Table of historical medians | 0 % of entries | 18 to 21 % of entries |
| Station and train-type codes | None outside training | |
| k-means, PCA | Fitted on training hours. Validation hours are only assigned | |

**The interval margin** was set on May, as planned in the protocol. May also chose the model settings, so May results are slightly optimistic. June results are not affected.

## 5. How certain is the improvement?

Paired differences on the same trains, from the saved test predictions.

| Change in mean absolute error | 15 min | 30 min | 60 min |
|---|---|---|---|
| **Boosting against persistence** | **-0.196** | **-0.375** | **-0.725** |
| 95 % interval, resampling days | -0.204 to -0.188 | -0.396 to -0.354 | -0.787 to -0.665 |
| **95 % interval, resampling 7-day blocks** | -0.211 to -0.181 | -0.415 to -0.337 | -0.829 to -0.630 |
| Relative | -10.0 % | -11.3 % | -12.4 % |
| 95 % interval of the relative change | -10.5 to -9.6 % | -11.8 to -10.8 % | -13.0 to -11.7 % |
| Days on which boosting was better | 30 of 30 | 30 of 30 | 30 of 30 |
| Single forecasts: better / worse | 43 / 33 % | 57 / 43 % | 60 / 40 % |

**Neighbouring days are related** (autocorrelation about 0.4), so resampling single days gives intervals that are too narrow. The intervals from 7-day blocks are more honest. They are wider, but the conclusion is the same.

These intervals describe June 2026. They say nothing about other seasons.

## 6. Why boosting wins on MAE and the forest on RMSE

**Because they were trained to answer different questions.** Boosting minimises absolute error and therefore predicts the median. The forest minimises squared error and predicts the mean. Delay changes are skewed: the median change over 30 minutes is 0, the mean is +1.5.

**Evidence 1: bias explains most of the gap.** Mean squared error is bias² plus variance. In the test:

| | 15 min | 30 min | 60 min |
|---|---|---|---|
| MSE, boosting minus forest | 1.58 | 2.90 | 9.71 |
| of which bias² | 1.03 (65 %) | 2.49 (86 %) | 8.77 (90 %) |

**Evidence 2: a constant repairs it.** On the second half of May, we added the bias from the first half to every boosting forecast:

| 30 min, second half of May | MAE | RMSE |
|---|---|---|
| Boosting | 2.66 | 6.70 |
| Boosting plus 1.34 minutes | 2.97 | 6.55 |
| Random Forest | 2.92 | 6.54 |

RMSE falls to the level of the forest, and MAE becomes worse than the forest.

**Evidence 3: with the same objective, boosting wins both.** Trained on squared error, it had a lower RMSE than the forest at every horizon on validation data (3.71, 5.87, 9.22 against 3.73, 5.91, 9.25), and also a lower MAE.

**Evidence 4: where it happens.** 30 minutes ahead, in May:

| Change in delay | Share | Boosting, MAE | Forest, MAE |
|---|---|---|---|
| Shrinks by more than 2 min | 18 % | **1.90** | 3.12 |
| Within 2 min | 57 % | **0.95** | 1.48 |
| Grows by 2 to 10 min | 20 % | 4.20 | **3.14** |
| Grows by more than 10 min | 5 % | 19.5 | **18.0** |

Boosting is better on the 76 % of ordinary trains, the forest on the 24 % that get much worse. The worst 1 % of forecasts cause 62 % of the squared error, so RMSE listens mainly to them.

**Which is better depends on the use.** For "when should I be there?", use boosting. If one long delay costs more than many short ones, use the forest or a high quantile.

## 7. What this audit missed

A second review, by a separate AI agent, found four problems on the same day. None changes the June numbers. All of them made the model look better than it is.

| Missed | Now |
|---|---|
| The baseline "delay + usual change" used the mean, although MAE rewards the median. Section 6 explains this very effect, and still nobody applied it to the baseline | Lookup table of medians, measured on May: [report](report.md#a-better-simple-rule) |
| The simple rule lands within 2 minutes more often. The protocol lists this metric, but the report did not mention it | In the README and the report |
| Precision and recall were shown for the model only | Both shown |
| The table of train types covered 60 % of the forecasts | All types shown |

The review also changed the code in 12 ways that break a rule of the study. Seven went unnoticed by the tests, for example counting old forecasts as observations. `tests/test_rules.py` now covers these rules.

**How far the leakage check reaches.** It rebuilt 12 of 27 features, for 300 examples of which 44 are from June. The most important feature, `hist_change`, was rebuilt for 30 examples, of which one is from June. The second implementation reads the same cleaned files, so an error in the cleaning step would be shared.

## 8. A leak that the tests missed

After version 0.1.0, another AI system audited the study and repeated it with its own code. No human expert has reviewed it. The audit confirmed the June errors to within 0.005 minutes and found a real flaw.

**The flaw.** A target counts only if its station sent a report within six hours of the planned arrival. That is a fair rule for choosing *targets*. But the same list also supplied the "recent arrivals" of other trains, which are *inputs*. So a report at 12:01 instead of 11:51 could decide whether a forecast at 06:25 knew about an earlier arrival.

**Why did nobody notice?**

- The leakage test moved later *events*, but not later *reports*.
- The invented railway sends reports all the time, so the rule never mattered in the tests.
- Our own check in section 2 failed for this very reason. We added the rule to the checking code instead of asking whether it was right.

**What was checked here:**

| Claim of the audit | Our result |
|---|---|
| A later report can change earlier inputs | Confirmed with a new test. It affects five features. The audit lists three and also names the line features as affected |
| 96.2 % of the June forecasts were exposed | Not repeated, because it needs June. On May data, an input really changed for 1.4 to 1.6 % |
| The effect on the error is unknown | On May data at most 0.003 minutes, see the [report](report.md#how-much-did-the-leak-matter) |
| Few departures were recorded by forecast time (0.54 % in June) | May: 0.56 % |
| Some cancellations were known before the forecast | Confirmed on May data, and worded correctly now |

**What changed:** `examples.py` offers three rules for other trains. The default repeats version 1, so that its result can still be reproduced. The [second study](ml_value_protocol.md) uses the corrected rule. New tests use an invented railway with four reports a day. They show that version 1 fails and that the corrected rules pass.

**What remains assumed:** that somebody knew each time two minutes after the event, and that the archive's last value is what was known then. Later corrections of a past time would still go unnoticed.

## 9. Tests and reproducibility

| | Before | Now |
|---|---|---|
| Tests | 46 | 66 |
| Coverage | 62 % | 99 % |

The new tests run the whole study through the command line on a small invented railway, including downloads from a fake server and the refusal of a second test run.

**A fresh clone gave the same results.** On the same computer, with the locked package versions:

| Rebuilt from scratch | Compared with the original |
|---|---|
| Cleaned stops for February 2026, from the raw files | Identical |
| Examples for January, May and June 2026 (2,443,712 rows) | Identical |
| All seven methods, 60 minutes, trained again and tested on May | Same mean absolute error, to at least 12 digits |

The other months of cleaned stops were copied. Another processor or package version may change the last digits.

## What was not checked

- Whether the recorded times match real train movements. There is no second source.
- Whether results hold in winter, during strikes or after the timetable change.
- The 2-minute rule at hours when the source never polls.
