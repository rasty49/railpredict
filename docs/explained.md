# Explained simply

## The simple rule to beat

A train is 5 minutes late now, so expect 5 minutes at the next big station. This rule is called **persistence**. It needs no training and is already good. A model that only beats "every train is on time" has shown nothing.

The models predict how the delay will *change* and add the current delay. "No change" is then the simple rule, so a model starts from there.

## MAE or RMSE?

Both measure how wrong forecasts are.

- **MAE**: how many minutes off on average. Ten minutes count ten times as much as one.
- **RMSE**: squares each error first. Ten minutes count a hundred times as much as one.

An invented example with five trains. Their delays change by 0, 0, 0, 1 and 14 minutes, and you must give one number for all:

| Your number | MAE | RMSE |
|---|---|---|
| 0 (the median) | **3.0** | 6.3 |
| 3 (the mean) | 4.4 | **5.5** |

Neither answer is wrong. The median is right for most trains. The mean is wrong for all of them, but less wrong for the one that matters most to RMSE.

Real delays look like this: 30 minutes ahead, the median change is 0 and the mean is +1.8 minutes. Boosting was trained on absolute error, so it predicts the median. Random Forest was trained on squared error, so it predicts the mean. Each wins its own contest.

**For travellers:** "When should I be there?" is a question for the median. "How bad could it get?" is not. That needs the upper end of an interval.

### Why the median, in one step

Let $F(c)$ be the share of trains whose change is at most $c$. Raising the guess $c$ a little moves it away from the share $F(c)$ and closer to the share $1 - F(c)$:

$$\frac{d}{dc}\,\mathbb{E}\lvert Y - c\rvert = F(c) - (1 - F(c)) = 2F(c) - 1$$

This is zero at $F(c) = \tfrac12$, the median. For squared error, $\frac{d}{dc}\,\mathbb{E}(Y-c)^2 = 2(c - \mathbb{E}Y)$ is zero at the mean.

### The mistake this explains

The baseline "delay + usual change" in this study uses the **mean** change. The contest is MAE, so it should have been the **median**. The [report](report.md#a-better-simple-rule) shows how much that matters.

## Leakage: knowing the future by accident

A forecast at 10:00 must not use anything recorded at 10:05. With tables of finished train runs, this happens easily.

| Trap | What we do |
|---|---|
| Random split into training and test | Split by date, because trains on one day share disruptions |
| Train number as the key | The same number runs every day, so the date is part of the key |
| "Delay at departure" from the final table | The final value appears up to two minutes later, so the forecast starts then |
| Average delay "of this line" | Only days that ended at least a day earlier |
| A quality check that looks ahead | Use it to choose what is *scored*, never what the model *sees*. Version 1 got this wrong: [the story](audit.md#8-a-leak-that-the-tests-missed) |

Reading the code is not enough, because mistakes hide in joins. The test therefore moves every time after a forecast by 37 minutes, rebuilds everything and expects identical features. A second test delays the later *reports* as well. It was added after an independent AI audit, because the first test had missed a leak.

Trying many variants on the test month and keeping the best would be leakage too. That is why it was opened once.

## How sure are we?

Hundreds of thousands of trains suggest great certainty. But one storm delays a whole day, and works last for weeks. So we redraw whole blocks of 7 days, thousands of times, and look at how much the result moves. Both methods are compared on the same trains, so a bad day affects both.

30 days are only about four such blocks. The true uncertainty is probably larger, and says nothing about winter.

## The 80 % range

Two more models predict the value that 10 % and 90 % of trains stay below. On May data we measured how far the range had to be widened to contain 80 % of the trains. The answer was almost nothing, so the range is what these models say. In June it held 78 to 81 % on average, and only 68 % on the worst day an hour ahead.
