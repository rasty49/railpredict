# Study protocol

Written and committed on 26 December 2026, before any model was evaluated.

## Research question

When a train leaves an upstream stop, how accurately can its arrival delay be predicted at a major NRW station that it is scheduled to reach about 15, 30 or 60 minutes later, using only information available at that moment? How much better is this than assuming that the current delay stays the same?

This narrows the original question, "How accurately can public transport delays be predicted?":

- **Trains only**, because the data source covers trains.
- **Forecasts start at a departure**, not at an arbitrary moment. The source is polled about four times a day, which is too rare for forecasts at any time.
- **The horizon is scheduled running time.** A late train may already be past its planned arrival.

The evidence is in [dataset_audit.md](dataset_audit.md).

## Forecast time

Final departure time at the upstream stop plus 2 minutes. By then the recorded departure has almost always reached its final value. We checked this twice:

| Check | Share already final |
|---|---|
| Audit, NRW stations, March 2026 (n = 3,899) | 99.3 % |
| Stricter check, all Germany, truth taken only from a poll at least 30 minutes later (n = 30,749) | 97.2 %; 99.4 % within one minute |

## Data split

| Period | Service dates | Use |
|---|---|---|
| Training | 14 Dec 2025 to 29 Apr 2026 | Fit models |
| Validation | 1 to 30 May 2026 | Choose settings, calibrate intervals |
| Test | 1 to 30 June 2026 | One final evaluation |

One day is left out between periods. 29 March is excluded (clock change). A train run belongs to exactly one period.

## Methods

| Method | Idea |
|---|---|
| On time | Delay is zero |
| Historical median | Usual delay of this line at this station |
| **Persistence** | Current delay stays the same. Main reference |
| Persistence with history | Current delay plus the usual change on this section |
| Linear (ridge) | Weighted sum of all features, trained on up to 600,000 examples |
| Random Forest | Trained on 200,000 examples, to limit run time |
| Gradient boosting | Trained on up to 600,000 examples per horizon |

No method may predict an arrival before the forecast time.

## Evaluation

- **Primary metric:** mean absolute error (MAE) per horizon, as a paired difference to persistence.
- **Secondary:** RMSE, bias, share within 2 minutes. For "6 or more minutes late": PR-AUC, precision, recall, Brier score.
- **Intervals:** 80 % prediction intervals, judged by measured coverage.
- **Uncertainty:** 95 % intervals from resampling whole days, because trains on one day are not independent.

## Hypotheses

1. Persistence is hard to beat at 15 minutes.
2. The advantage of learned models grows with the horizon.
3. Disruption clusters add little once the current delay is known.

Results that contradict these will be reported as such.

## Known limits, before seeing results

- Only trains that arrive are evaluated. Cancellations are a separate question.
- Seven months cannot show yearly seasonality, and the test covers one month.
- The "true" delay is DB's own record.
- Final status flags, such as "additional stop", are used to clean the data, although they are not known in advance.
- Weather is not used.

## Choices made on validation data

Added after the validation run and before the test period was evaluated.

- **Main model:** gradient boosting with absolute-error loss. It had the lowest MAE at all three horizons.
- **Settings:** 300 trees, 63 leaves, learning rate 0.08. All four candidates were within 0.5 %.
- **Clusters are not used.** They did not improve any horizon.
- **Hours with fewer than 20 reporting stations are ignored in the clustering.** A first run produced an "extreme disruption" group that turned out to be nearly empty hours.
- **Added control:** boosting with squared-error loss, because the linear model and the forest use that loss. It is a validation result only.
- **Intervals:** calibrated on all of May.

The test period is evaluated once, with the models saved at this point.
