import numpy as np
import pandas as pd

from src.models.dataset import SERIES, by_series, previous_share, recent_weeks


class Naive:
    """Same share as the series' latest week."""

    def fit(self, history):
        pass

    def predict(self, history, rows):
        return previous_share(history, rows)


class MovingAverage:
    """Pooled share over the last `weeks` (None: all history)."""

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
        return by_series(share, rows).fillna(previous_share(history, rows))


class TypeMean:
    """Pooled share of the type over all games in the last `weeks`."""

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
    """Smoothed level per series; α chosen on the last `fit_weeks`."""

    def __init__(self, alphas=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0), fit_weeks=52, memory_weeks=104):
        self.alphas, self.fit_weeks, self.memory_weeks = alphas, fit_weeks, memory_weeks
        self.alpha = None

    def fit(self, history):
        history = recent_weeks(history, self.fit_weeks + self.memory_weeks).sort_values("week")
        recent = history["week"] >= history["week"].max() - pd.Timedelta(weeks=self.fit_weeks)
        errors = {}
        for alpha in self.alphas:
            forecast = _levels(history, alpha).groupby([history[c] for c in SERIES]).shift(1)
            error = (history["share"] - forecast)[recent]
            weight = history["weight"][recent]
            ok = error.notna()
            errors[alpha] = (weight[ok] * error[ok] ** 2).sum() / weight[ok].sum()
        self.alpha = min(errors, key=errors.get)

    def predict(self, history, rows):
        recent = recent_weeks(history, self.memory_weeks).sort_values("week")
        level = _levels(recent, self.alpha).groupby([recent[c] for c in SERIES]).last()
        return by_series(level, rows).fillna(previous_share(history, rows))


def _levels(history: pd.DataFrame, alpha: float) -> pd.Series:
    """Smoothed level after each row, aligned with history."""
    grouped = history.groupby(SERIES)["share"]
    return grouped.transform(lambda s: s.ewm(alpha=alpha, adjust=False).mean()).astype(np.float64)
