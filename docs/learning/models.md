# Models

## Predicting the change

The learned models predict how much the delay will *change*, and we add the current delay. Persistence is then "change = 0", so a model starts from the baseline and spends its capacity on the difference. It also helps trees: they cannot extrapolate beyond the largest delay seen in training.

## Comparison

| Model | Idea | Cost of training |
|---|---|---|
| Ridge | Weighted sum of features, weights kept small | About O(n · p²) |
| Random Forest | Average of independent deep trees, reduces variance | O(trees · n log n · p) |
| Gradient boosting | Each small tree corrects the ones before, reduces bias | O(trees · n · p) with binned values |

*n* is the number of examples, *p* the number of features. Histogram-based boosting groups each feature into at most 255 bins, which is why it handles more rows than the forest.

## Missing values

A first stop has no earlier delay. Boosting learns which way missing values should go. The linear model gets the mean plus a "was missing" flag, the forest the median.

## Clustering

One row is one hour, one column one station. k-means groups hours with similar delay patterns. PCA compresses the 55 columns so they can be drawn.

A forecast may only use the last completed hour. Whether this helps is decided by an **ablation**: train the same model with and without the cluster features and compare.

## Why no neural network

The data is a table with about 25 features. Boosted trees are strong there and need little tuning. A network would be justified for sequences of all stops or for the network graph, and only if boosting leaves a clear gap.
