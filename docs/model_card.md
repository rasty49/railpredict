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

By train type, 60 minutes ahead: S-Bahn 3.8, RB 3.9, RE 4.5, IC 5.7 and ICE 6.8 minutes. All five improve on persistence at every horizon.

## Intended use

Learning, research and demonstrations of delay forecasting.

## Not suitable for

- Safety, operations or passenger-rights decisions
- Predicting cancellations. The errors describe only trains that arrived
- Buses, trams, small stations or regions outside NRW
- Forecasts at arbitrary times. The model assumes that the train has just departed

## Known weaknesses

- Underestimates on average, because it predicts the median.
- Misses about 4 in 10 late trains an hour ahead.
- Learned one timetable year. It should be retrained after the change in December.
- Live use has not been tested. The features need recent arrivals at the target station, which TransitCore does not yet provide in this form.
