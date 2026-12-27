"""Per-series ETS and SARIMAX, clipped to the series' past range; naive without a fit."""

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX as StatsmodelsSARIMAX

from src.models.dataset import HISTORY_WEEKS, SERIES, by_series, previous_share, recent_weeks
from src.models.features import WEEK

MIN_WEEKS = 12
# the game's previous week, used as SARIMAX regressors
EXOG = [
    "log_reviews",
    "patch_size",
    "bombing_days",
    "negative_days",
    "spike_days",
    "steam_wide_days",
]
# (p, d, q) and trend; each series takes the lowest AIC
ORDERS = (((1, 0, 1), "c"), ((0, 1, 1), "n"), ((1, 1, 1), "n"))


class _PerSeries:
    """Fit one model per series in parallel."""

    def __init__(self, games=None, history_weeks=HISTORY_WEEKS, n_jobs=-1):
        self.games, self.history_weeks, self.n_jobs = games, history_weeks, n_jobs
        self.fitted = {}

    def fit(self, history: pd.DataFrame):
        history = recent_weeks(history, self.history_weeks)
        tasks = [
            (key, self._data(key, frame, frame["week"].max() + WEEK))
            for key, frame in history.groupby(SERIES, sort=False)
            if frame["share"].notna().sum() >= MIN_WEEKS
        ]
        fitted = Parallel(n_jobs=self.n_jobs, batch_size=32)(
            delayed(_quietly)(self._fit_one, data) for _, data in tasks
        )
        self.fitted = {key: f for (key, _), f in zip(tasks, fitted, strict=True) if f is not None}
        self.train_rows = int(sum(len(data[0]) for _, data in tasks))
        self.failed = len(tasks) - len(self.fitted)

    def predict(self, history: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
        history = recent_weeks(history, self.history_weeks)
        groups = dict(list(history.groupby(SERIES, sort=False)))
        tasks = []
        for index, appid, type_, week in rows[[*SERIES, "week"]].itertuples():
            key = (appid, type_)
            if key in self.fitted and key in groups:
                tasks.append((index, self.fitted[key], self._data(key, groups[key], week)))
        forecasts = Parallel(n_jobs=self.n_jobs, batch_size=64)(
            delayed(_quietly)(self._forecast_one, fitted, data) for _, fitted, data in tasks
        )
        out = pd.Series(np.nan, index=rows.index)
        out.loc[[t[0] for t in tasks]] = forecasts
        # keep within the series' past range
        bounds = history.groupby(SERIES)["share"].agg(["min", "max"])
        out = out.astype(float).clip(by_series(bounds["min"], rows), by_series(bounds["max"], rows))
        return out.fillna(previous_share(history, rows))


class ETS(_PerSeries):
    """ETS with no trend or a damped trend, by AIC."""

    @staticmethod
    def _data(key, frame, until):
        y = frame.loc[frame["week"] < until].sort_values("week")["share"].dropna()
        return (y.to_numpy(dtype=float),)

    @staticmethod
    def _fit_one(data):
        (y,) = data
        best = None
        for trend in (None, "add"):
            spec = {"error": "add", "trend": trend, "damped_trend": trend is not None}
            result = ETSModel(y, initialization_method="heuristic", **spec).fit(disp=False)
            if best is None or result.aic < best[2]:
                best = (spec, result.params, result.aic)
        return best[:2]

    @staticmethod
    def _forecast_one(fitted, data):
        spec, params = fitted
        (y,) = data
        model = ETSModel(y, initialization_method="heuristic", **spec)
        return float(model.smooth(params).forecast(1)[0])


class SARIMAX(_PerSeries):
    """ARIMA by AIC with the game's previous week and yearly Fourier terms as regressors."""

    def _data(self, key, frame, until):
        """Weekly shares before `until` (gaps as NaN), their regressors and `until`'s."""
        frame = frame.loc[frame["week"] < until]
        weeks = pd.date_range(frame["week"].min(), until, freq="7D")
        y = frame.set_index("week")["share"].reindex(weeks[:-1])
        x = self._exog(key[0], weeks)
        return y.to_numpy(dtype=float), x[:-1], x[-1:]

    def _exog(self, appid, weeks):
        previous = pd.MultiIndex.from_arrays([np.full(len(weeks), appid), weeks - WEEK])
        game = self.games.reindex(index=previous, columns=EXOG).fillna(0).to_numpy(dtype=float)
        angle = 2 * np.pi * weeks.isocalendar().week.to_numpy(dtype=float) / 52.18
        return np.column_stack([game, np.sin(angle), np.cos(angle)])

    @staticmethod
    def _fit_one(data):
        y, x, _ = data
        used = x.std(axis=0) > 0  # constant ones break the fit
        best = None
        for order, trend in ORDERS:
            model = StatsmodelsSARIMAX(y, exog=_columns(x, used), order=order, trend=trend)
            result = model.fit(disp=False, maxiter=50)
            if np.isfinite(result.aic) and (best is None or result.aic < best[3]):
                best = (order, trend, result.params, result.aic)
        return None if best is None else (*best[:3], used)

    @staticmethod
    def _forecast_one(fitted, data):
        order, trend, params, used = fitted
        y, x, x_next = data
        model = StatsmodelsSARIMAX(y, exog=_columns(x, used), order=order, trend=trend)
        return float(model.filter(params).forecast(1, exog=_columns(x_next, used))[0])


def _columns(x, used):
    return x[:, used] if used.any() else None


def _quietly(function, *args):
    """None if the call fails."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return function(*args)
        except (ValueError, np.linalg.LinAlgError, IndexError, OverflowError):
            return None
