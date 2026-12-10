import numpy as np
import pandas as pd

from src.models.dataset import HISTORY_WEEKS, recent_weeks
from src.models.features import make_features, training_rows
from src.models.metrics import r2_vs_naive


class GlobalModel:
    """One model for all series, learning the change from lag_1."""

    def __init__(self, games, history_weeks=HISTORY_WEEKS, train_share=1.0, seed=0):
        self.games, self.seed = games, seed
        self.history_weeks, self.train_share = history_weeks, train_share

    def fit(self, history: pd.DataFrame):
        x, rows, valid = training_rows(
            history, self.games, self.history_weeks, self.train_share, self.seed
        )
        self.train_rows = int((~valid).sum())
        self._train(x, rows.assign(change=rows["share"] - x["lag_1"]), valid)

    def predict(self, history: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
        frame = pd.concat([recent_weeks(history, self.history_weeks), rows])
        x = make_features(frame, self.games).loc[rows.index]
        return pd.Series(self.forecast(x), index=rows.index).where(x["lag_1"].notna())

    def forecast(self, x: pd.DataFrame, **kwargs) -> np.ndarray:
        """Shares from features."""
        return np.clip(x["lag_1"].to_numpy() + self._change(x, **kwargs), 0, 1)

    def _valid_r2(self, x, rows, valid, **kwargs) -> float:
        """R² against naive on the validation weeks."""
        x, rows = x[valid], rows[valid]
        return r2_vs_naive(rows["share"], self.forecast(x, **kwargs), x["lag_1"], rows["weight"])

    def _train(self, x, rows, valid):
        raise NotImplementedError

    def _change(self, x, **kwargs) -> np.ndarray:
        raise NotImplementedError
