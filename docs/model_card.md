# Model card: RailPredict gradient boosting

| | |
|---|---|
| **Task** | Predict arrival delay in minutes when a train leaves an upstream stop |
| **Model** | scikit-learn `HistGradientBoostingRegressor`, one per horizon, absolute-error loss |
| **Extras** | Two quantile models for 80 % intervals, one classifier for "6 or more minutes late" |
| **Training data** | 14 Dec 2025 to 29 Apr 2026, a random 600,000 examples per horizon |
| **Source** | Deutsche Bahn, CC BY 4.0, via piebro/deutsche-bahn-data |
| **Inputs** | 27 features: timetable, delay so far, recent arrivals at the target station, usual delay of the line |

## Performance on June 2026

| Horizon | Mean absolute error | Delay stays the same | 80 % interval covers |
|---|---|---|---|
| 15 min | 1.76 min | 1.96 min | 81 % |
| 30 min | 2.94 min | 3.31 min | 79 % |
| 60 min | 5.14 min | 5.87 min | 78 % |

By train type, 60 minutes ahead: S-Bahn 3.8, RB 3.9, RE 4.5, IC 5.7, NX 6.5 and ICE 6.8 minutes. The [report](report.md#train-types) lists all types.

**A lookup table may be enough.** On May data, the median change per section is better than this model 15 minutes ahead and reaches 88 and 78 % of its gain at 30 and 60 minutes.

## Intended use

Learning, research and demonstrations of delay forecasting.

## Not suitable for

- Safety, operations or passenger-rights decisions
- Predicting cancellations. The errors describe only trains that arrived
- Buses, trams, small stations or regions outside NRW
- Forecasts at arbitrary times. The model assumes that the train has just departed

## Known weaknesses

- **Trained with a small leak.** Later station reports could change five inputs about other trains. On May data, correcting this changed the error by at most 0.003 minutes. [Details](audit.md#8-a-leak-that-the-tests-missed)
- Underestimates on average, because it predicts the median.
- Lands within 2 minutes slightly less often than "the delay stays the same".
- Does not know at which station the forecast starts.
- The 80 % interval held only 68 % on the worst test day, 60 minutes ahead.
- Misses about 4 in 10 late trains an hour ahead.
- Learned one timetable year. It should be retrained after the change in December.
- Evaluated on archived data only. Live use has not been tested. The features need recent arrivals at the target station, which TransitCore does not yet provide in this form.
