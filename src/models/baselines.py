import numpy as np
import pandas as pd

from src.models.dataset import previous_share

SERIES = ["appid", "type"]


class Naive:
    """Same share as the series' latest week."""

    def fit(self, history):
        pass

    def predict(self, history, rows):
        return previous_share(history, rows)


class MovingAverage:
    """Pooled share over the last `weeks`; use all history if `weeks` is None.

    Weeks with more reviews count more. If the window has no data, use the latest share.
    """

    def __init__(self, weeks=None):
        self.weeks = weeks

    def fit(self, history):
        pass

    def predict(self, history, rows):
        window = history
        if self.weeks is not None:
            window = history[
                history["week"] >= rows["week"].iloc[0] - pd.Timedelta(weeks=self.weeks)
            ]
        pooled = window.groupby(SERIES)[["n_type", "n_typed"]].sum()
        share = pooled["n_type"] / pooled["n_typed"]
        keys = pd.MultiIndex.from_frame(rows[SERIES])
        found = pd.Series(share.reindex(keys).to_numpy(), index=rows.index)
        return found.fillna(previous_share(history, rows))


class TypeMean:
    """Pooled share for this type across all games in the last `weeks` weeks."""

    def __init__(self, weeks=12):
        self.weeks = weeks

    def fit(self, history):
        pass

    def predict(self, history, rows):
        start = rows["week"].iloc[0] - pd.Timedelta(weeks=self.weeks)
        pooled = history[history["week"] >= start].groupby("type")[["n_type", "n_typed"]].sum()
        share = pooled["n_type"] / pooled["n_typed"]
        return pd.Series(rows["type"].map(share).to_numpy(), index=rows.index)


class ExponentialSmoothing:
    """Smooth each series' shares and forecast its latest level.

    Pick α by the lowest weighted squared error over the last `fit_weeks`. Use at most
    `memory_weeks` to calculate the level.
    """

    def __init__(self, alphas=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0), fit_weeks=52, memory_weeks=104):
        self.alphas, self.fit_weeks, self.memory_weeks = alphas, fit_weeks, memory_weeks
        self.alpha = None

    def fit(self, history):
        history = self._recent(history, self.fit_weeks + self.memory_weeks)
        recent = history["week"] >= history["week"].max() - pd.Timedelta(weeks=self.fit_weeks)
        errors = {}
        for alpha in self.alphas:
            forecast = _levels(history, alpha).groupby([history["appid"], history["type"]]).shift(1)
            error = (history["share"] - forecast)[recent]
            weight = history["weight"][recent]
            ok = error.notna()
            errors[alpha] = (weight[ok] * error[ok] ** 2).sum() / weight[ok].sum()
        self.alpha = min(errors, key=errors.get)

    def predict(self, history, rows):
        recent = self._recent(history, self.memory_weeks)
        level = _levels(recent, self.alpha).groupby([recent["appid"], recent["type"]]).last()
        keys = pd.MultiIndex.from_frame(rows[SERIES])
        found = pd.Series(level.reindex(keys).to_numpy(), index=rows.index)
        return found.fillna(previous_share(history, rows))  # fall back if recent data is missing

    @staticmethod
    def _recent(history, weeks):
        history = history[history["week"] >= history["week"].max() - pd.Timedelta(weeks=weeks)]
        return history.sort_values("week")


def _levels(history: pd.DataFrame, alpha: float) -> pd.Series:
    """Smoothed level after each row (history sorted by week), aligned with history."""
    grouped = history.groupby(SERIES)["share"]
    return grouped.transform(lambda s: s.ewm(alpha=alpha, adjust=False).mean()).astype(np.float64)
