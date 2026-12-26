# Evaluation

## Why persistence is the reference

"The delay stays as it is" needs no training and is already good. A model that only beats "every train is on time" has shown nothing.

## Why MAE

Delays have a long tail: most are small, a few are huge. RMSE squares errors, so a handful of extreme trains dominate it. MAE answers a traveller's question: how many minutes off is the forecast on average? We report both.

MAE is minimised by the **median**, RMSE by the **mean**. That is why the boosting model uses absolute error as its loss.

## Honest confidence intervals

Hundreds of thousands of trains suggest tiny uncertainty. But one storm delays a whole day, so the errors are not independent. We resample **days**, which gives far wider and more honest intervals.

Differences to persistence are **paired**: both methods are compared on the same trains. Bad days then affect both and largely cancel out.

## Prediction intervals

1. Two models predict the 10 % and 90 % quantiles.
2. On validation data we measure how often the truth falls outside.
3. The interval is widened, or narrowed, until 80 % are covered. This is **conformal calibration**.

The guarantee assumes that future data resembles the calibration data. June may differ from May, so the measured coverage on the test period is what counts.

## One look at the test data

Trying many variants on the test set and keeping the best is also leakage. The test command refuses to run twice.
