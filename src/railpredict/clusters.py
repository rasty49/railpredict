"""Unsupervised view of the network: which disruption patterns recur?

One row is one hour, one column one station, the value the mean delay of the arrivals that
became known in that hour. A forecast may only use the last *completed* hour.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from railpredict.config import KNOWN_AFTER_MIN
from railpredict.models import SEED

PANEL_COLUMNS = ["id", "station", "delay", "minutes_past_plan", "forecast_time"]


MIN_STATIONS = 20


def hourly_panel(examples: pd.DataFrame, min_stations: int = MIN_STATIONS) -> pd.DataFrame:
    """Mean delay per hour and station. Delays are capped so one train cannot dominate.

    Hours with few reporting stations are dropped. Late at night only very late trains may
    remain, which would look like a network-wide disruption.
    """
    arrivals = examples.drop_duplicates("id")
    until_arrival = arrivals["delay"] - arrivals["minutes_past_plan"] + KNOWN_AFTER_MIN
    known = arrivals["forecast_time"] + pd.to_timedelta(until_arrival, unit="min")
    capped = arrivals["delay"].clip(-5, 60)
    panel = capped.groupby([known.dt.floor("h"), arrivals["station"].astype(str)]).mean()
    table = panel.unstack()
    return table[table.notna().sum(axis=1) >= min_stations]


class NetworkState:
    """k-means on hourly delay patterns, fitted on the training period only."""

    def __init__(self, clusters: int) -> None:
        self.clusters = clusters

    def fit(self, panel: pd.DataFrame) -> Self:
        self.columns = panel.columns
        self._mean = panel.mean()
        filled = self._transform(panel)
        self.pca = PCA(n_components=min(5, *filled.shape), random_state=SEED).fit(filled)
        self.kmeans = KMeans(self.clusters, n_init=10, random_state=SEED).fit(filled)
        level = self._fill(panel).groupby(self.kmeans.labels_).mean().mean(axis=1).to_numpy()
        self._rank = np.empty(self.clusters, dtype=int)
        self._rank[np.argsort(level)] = np.arange(self.clusters)  # 0 = calmest pattern
        return self

    def label(self, panel: pd.DataFrame) -> NDArray[np.int_]:
        labels: NDArray[np.int_] = self._rank[self.kmeans.predict(self._transform(panel))]
        return labels

    def project(self, panel: pd.DataFrame) -> NDArray[np.float64]:
        points: NDArray[np.float64] = self.pca.transform(self._transform(panel))
        return points

    def silhouette(self, panel: pd.DataFrame) -> float:
        data = self._transform(panel)
        return float(silhouette_score(data, self.kmeans.predict(data), random_state=SEED))

    def features(self, examples: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
        """State of the last completed hour before each forecast. Missing if unknown."""
        points = self.project(panel)[:, :3]  # fewer than three with fewer than three stations
        table = pd.DataFrame(points, index=panel.index, columns=STATE[1:][: points.shape[1]])
        table = table.assign(**{STATE[0]: self.label(panel).astype(float)}).reindex(columns=STATE)
        hour = examples["forecast_time"].dt.floor("h") - pd.Timedelta(hours=1)
        found = table.reindex(hour)
        found.index = examples.index
        return found

    def _fill(self, panel: pd.DataFrame) -> pd.DataFrame:
        """A quiet station gets the hour's average, relative to what is usual there."""
        aligned = panel.reindex(columns=self.columns)
        level = (aligned - self._mean).mean(axis=1).fillna(0)
        usual = pd.DataFrame(
            np.add.outer(level.to_numpy(), self._mean.to_numpy()),
            index=aligned.index,
            columns=self.columns,
        )
        return aligned.fillna(usual)

    def _transform(self, panel: pd.DataFrame) -> pd.DataFrame:
        filled = self._fill(panel).clip(lower=0)
        return pd.DataFrame(np.log1p(filled), index=filled.index, columns=filled.columns)


STATE = ["state_cluster", "state_pc1", "state_pc2", "state_pc3"]
