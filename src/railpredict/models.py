"""Baselines and models. All of them return a predicted arrival delay in minutes.

The learned models predict how the delay *changes* from the origin to the target. Adding
the current delay back gives the forecast, so they start from the persistence baseline
instead of having to rediscover it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor as Forest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from railpredict.examples import CATEGORICAL, NUMERIC, TARGET

Array = NDArray[np.float64]
LATE_MIN = 6
"""Deutsche Bahn counts a stop as late from 6 minutes."""
SEED = 0


class Model(Protocol):
    def fit(self, frame: pd.DataFrame) -> Self: ...
    def predict(self, frame: pd.DataFrame) -> Array: ...


def with_floor(prediction: Array, frame: pd.DataFrame) -> Array:
    """A train still on its way cannot have arrived already. Applied to every method."""
    floor: Array = np.maximum(prediction, frame["minutes_past_plan"].to_numpy(float))
    return floor


class OnTime:
    """Assumes the timetable holds."""

    def fit(self, frame: pd.DataFrame) -> Self:
        return self

    def predict(self, frame: pd.DataFrame) -> Array:
        return with_floor(np.zeros(len(frame)), frame)


class Persistence:
    """Assumes the current delay stays the same."""

    def fit(self, frame: pd.DataFrame) -> Self:
        return self

    def predict(self, frame: pd.DataFrame) -> Array:
        return with_floor(frame["origin_delay"].to_numpy(float), frame)


class HistoricalMedian:
    """Median delay of this line at this station in the training period."""

    KEYS = ("train_type", "line", "station")

    def fit(self, frame: pd.DataFrame) -> Self:
        self._overall = float(frame[TARGET].median())
        self._table = frame.groupby(list(self.KEYS))[TARGET].median().rename("median").reset_index()
        return self

    def predict(self, frame: pd.DataFrame) -> Array:
        keys = frame[list(self.KEYS)].astype(object)
        table = self._table.astype(dict.fromkeys(self.KEYS, object))
        merged = keys.merge(table, how="left", on=list(self.KEYS))
        return with_floor(merged["median"].fillna(self._overall).to_numpy(float), frame)


class PersistenceWithHistory:
    """Current delay plus the usual change on this section, shrunk when data is thin."""

    STRENGTH = 20

    def fit(self, frame: pd.DataFrame) -> Self:
        return self

    def predict(self, frame: pd.DataFrame) -> Array:
        count = frame["hist_change_n"].to_numpy(float)
        usual = frame["hist_change"].fillna(0).to_numpy(float) * count / (count + self.STRENGTH)
        return with_floor(frame["origin_delay"].to_numpy(float) + usual, frame)


class SectionMedian:
    """Current delay plus the median change on this section at this delay. No learning.

    Not one of the ``MODELS`` in the study: it was added after the final test, when a review
    pointed out that the baseline above uses the mean although the metric rewards the median.
    """

    SECTION = ("train_type", "line", "origin", "station")
    DELAY_BANDS = (0, 2, 5, 10, 20)
    MIN_TRAINS = 20

    def fit(self, frame: pd.DataFrame) -> Self:
        change = self._keys(frame).assign(change=(frame[TARGET] - frame["origin_delay"]).to_numpy())
        self._tables = []
        for keys in ([*self.SECTION, "band"], [*self.SECTION]):
            table = change.groupby(keys)["change"].agg(["median", "size"]).reset_index()
            self._tables.append(table[table["size"] >= self.MIN_TRAINS].drop(columns="size"))
        return self

    def predict(self, frame: pd.DataFrame) -> Array:
        """Uses the section at this delay, else the section, else no change."""
        keys = self._keys(frame)
        usual = pd.Series(np.nan, index=range(len(frame)))
        for table in self._tables:
            on = [name for name in table if name != "median"]
            usual = usual.fillna(keys.merge(table, how="left", on=on)["median"])
        return with_floor(frame["origin_delay"].to_numpy(float) + usual.fillna(0).to_numpy(), frame)

    def _keys(self, frame: pd.DataFrame) -> pd.DataFrame:
        keys = frame[[*self.SECTION]].astype(str).reset_index(drop=True)
        return keys.assign(band=np.searchsorted(self.DELAY_BANDS, frame["origin_delay"]))


class ChangeModel:
    """Wraps a regressor that learns ``target delay - current delay``."""

    def __init__(
        self,
        make: Callable[[], Any],
        *,
        max_rows: int | None = None,
        extra: tuple[str, ...] = (),
    ) -> None:
        self._make = make
        self._max_rows = max_rows
        self._encoder = Encoder(extra)

    def __getstate__(self) -> dict[str, Any]:
        """The recipe is a local function and cannot be saved. The fitted model can."""
        return {name: value for name, value in vars(self).items() if name != "_make"}

    def fit(self, frame: pd.DataFrame) -> Self:
        if self._max_rows is not None and len(frame) > self._max_rows:
            frame = frame.sample(self._max_rows, random_state=SEED)
        self.regressor = self._make()
        change = frame[TARGET] - frame["origin_delay"]
        self.regressor.fit(self._encoder.fit(frame).transform(frame), change)
        return self

    def predict(self, frame: pd.DataFrame) -> Array:
        change = self.regressor.predict(self._encoder.transform(frame))
        return with_floor(frame["origin_delay"].to_numpy(float) + change, frame)


def is_category(name: str) -> bool:
    return name in CATEGORICAL or name == "origin"


class Encoder:
    """Numbers plus category codes. Unseen categories become missing values."""

    def __init__(self, extra: tuple[str, ...] = ()) -> None:
        self.columns = [*NUMERIC, *extra, *CATEGORICAL]
        self._categories = [name for name in self.columns if is_category(name)]

    def fit(self, frame: pd.DataFrame) -> Self:
        self._levels = {
            # Boosting accepts 255 categories. Rarer ones become missing, like unseen ones.
            name: sorted(frame[name].astype(str).value_counts().index[:255])
            for name in self._categories
        }
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        coded = frame[self.columns].copy()
        for name, levels in self._levels.items():
            codes = pd.Index(levels).get_indexer(frame[name].astype(str))
            coded[name] = np.where(codes < 0, np.nan, codes)
        return coded.astype(np.float32)


def linear() -> ChangeModel:
    """Ridge regression on standardised numbers and one-hot categories."""

    def make() -> Any:
        from sklearn.compose import ColumnTransformer

        numbers = make_pipeline(SimpleImputer(add_indicator=True), StandardScaler())
        categories = make_pipeline(
            SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
        )
        columns = ColumnTransformer([("n", numbers, NUMERIC), ("c", categories, CATEGORICAL)])
        return make_pipeline(columns, Ridge(alpha=10.0))

    return ChangeModel(make, max_rows=600_000)


def random_forest(max_rows: int = 200_000) -> ChangeModel:
    return ChangeModel(
        lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            Forest(
                n_estimators=100,
                min_samples_leaf=20,
                max_features=0.4,
                n_jobs=4,
                random_state=SEED,
            ),
        ),
        max_rows=max_rows,
    )


BOOSTING: dict[str, Any] = {
    "learning_rate": 0.08,
    "max_iter": 300,
    "max_leaf_nodes": 63,
    "min_samples_leaf": 100,
    "l2_regularization": 1.0,
}
"""Chosen on validation data (``reports/tuning.json``). All four candidates were within 0.5 %
of each other; 127 leaves gained 0.2 % for twice the training time."""


def boosting(
    loss: str = "absolute_error",
    *,
    quantile: float | None = None,
    max_rows: int | None = 600_000,
    extra: tuple[str, ...] = (),
    **overrides: Any,
) -> ChangeModel:
    options = BOOSTING | overrides
    categorical = [is_category(name) for name in [*NUMERIC, *extra, *CATEGORICAL]]
    return ChangeModel(
        lambda: HistGradientBoostingRegressor(
            loss=loss,
            quantile=quantile,
            categorical_features=categorical,
            early_stopping=False,
            random_state=SEED,
            **options,
        ),
        max_rows=max_rows,
        extra=extra,
    )


class LateClassifier:
    """Probability that the train arrives at least ``LATE_MIN`` minutes late."""

    def __init__(self, max_rows: int = 600_000, **overrides: Any) -> None:
        self._options = BOOSTING | overrides
        self._max_rows = max_rows
        self._encoder = Encoder()

    def fit(self, frame: pd.DataFrame) -> Self:
        if len(frame) > self._max_rows:
            frame = frame.sample(self._max_rows, random_state=SEED)
        self._model = HistGradientBoostingClassifier(
            categorical_features=[name in CATEGORICAL for name in self._encoder.columns],
            early_stopping=False,
            random_state=SEED,
            **self._options,
        )
        self._model.fit(self._encoder.fit(frame).transform(frame), frame[TARGET] >= LATE_MIN)
        return self

    def predict_proba(self, frame: pd.DataFrame) -> Array:
        probability: Array = self._model.predict_proba(self._encoder.transform(frame))[:, 1]
        return probability


MODELS: dict[str, Callable[[], Model]] = {
    "on_time": OnTime,
    "historical_median": HistoricalMedian,
    "persistence": Persistence,
    "persistence_history": PersistenceWithHistory,
    "linear": linear,
    "random_forest": random_forest,
    "boosting": boosting,
}
