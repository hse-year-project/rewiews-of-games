import numpy as np
import pandas as pd
from scipy import stats

from src.models.dataset import KEYS


def r2_vs_naive(share, prediction, naive, weight) -> float:
    """Compare a forecast with "same as last week" using $R^2$ (0 = tie, 1 = perfect)."""
    w = np.asarray(weight, dtype=float)
    error = np.asarray(share) - np.asarray(prediction)
    naive_error = np.asarray(share) - np.asarray(naive)
    return 1 - (w * error**2).sum() / (w * naive_error**2).sum()


def weighted_r2(share, prediction, weight) -> float:
    """Plain weighted $R^2$, used to compare with $R^2$ against naive."""
    w, y = np.asarray(weight, dtype=float), np.asarray(share)
    total = (w * (y - np.average(y, weights=w)) ** 2).sum()
    return 1 - (w * (y - np.asarray(prediction)) ** 2).sum() / total


def weighted_rmse(share, prediction, weight) -> float:
    w = np.asarray(weight, dtype=float)
    return float(np.sqrt((w * (np.asarray(share) - np.asarray(prediction)) ** 2).sum() / w.sum()))


def weighted_mae(share, prediction, weight) -> float:
    w = np.asarray(weight, dtype=float)
    return float((w * np.abs(np.asarray(share) - np.asarray(prediction))).sum() / w.sum())


def noise_floor(expected_share, n_typed, weight) -> float:
    """Estimate the error caused by random variation in a share based on `n_typed` reviews."""
    p = np.clip(np.asarray(expected_share, dtype=float), 0, 1)
    w = np.asarray(weight, dtype=float)
    return float(np.sqrt((w * p * (1 - p) / np.asarray(n_typed, dtype=float)).sum() / w.sum()))


def common_rows(results: pd.DataFrame) -> pd.DataFrame:
    """Keep only game-type-weeks every model predicted and with a naive forecast."""
    missing = results["prediction"].isna() | results["naive"].isna()
    bad = pd.MultiIndex.from_frame(results.loc[missing, KEYS]).unique()
    return results[~pd.MultiIndex.from_frame(results[KEYS]).isin(bad)]


def scores(results: pd.DataFrame, by=()) -> pd.DataFrame:
    """Score each model overall or by columns such as type or appid."""

    def one(g):
        return pd.Series(
            {
                "r2_vs_naive": r2_vs_naive(g["share"], g["prediction"], g["naive"], g["weight"]),
                "rmse": weighted_rmse(g["share"], g["prediction"], g["weight"]),
                "mae": weighted_mae(g["share"], g["prediction"], g["weight"]),
                "rows": len(g),
            }
        )

    return common_rows(results).groupby(["model", *by]).apply(one)


def weekly_loss(results: pd.DataFrame, model: str) -> pd.Series:
    """Return the model's weighted mean squared error for each test week."""
    rows = common_rows(results)
    rows = rows[rows["model"] == model]
    squared = rows["weight"] * (rows["share"] - rows["prediction"]) ** 2
    return squared.groupby(rows["week"]).sum() / rows["weight"].groupby(rows["week"]).sum()


def diebold_mariano(results: pd.DataFrame, model_a: str, model_b: str) -> dict:
    """Test whether two models' weekly errors differ beyond chance. A negative mean favors A."""
    d = (weekly_loss(results, model_a) - weekly_loss(results, model_b)).dropna()
    t = len(d)
    statistic = d.mean() / np.sqrt(d.var(ddof=0) / t) * np.sqrt((t - 1) / t)
    return {
        "weeks": t,
        "mean_difference": d.mean(),
        "statistic": statistic,
        "p": 2 * stats.t.sf(abs(statistic), df=t - 1),
    }


def bootstrap_games(results, model_a, model_b, n=2000, seed=0) -> dict:
    """Compare model RMSE after resampling games. A negative difference favors A."""
    rows = common_rows(results)
    per_game = {}
    for name in (model_a, model_b):
        r = rows[rows["model"] == name]
        sq = (r["weight"] * (r["share"] - r["prediction"]) ** 2).groupby(r["appid"]).sum()
        per_game[name] = sq
    weight = rows[rows["model"] == model_a].groupby("appid")["weight"].sum()
    games = weight.index
    counts = np.random.default_rng(seed).multinomial(
        len(games), np.ones(len(games)) / len(games), n
    )
    total_weight = counts @ weight.to_numpy()

    def rmse(name):
        return np.sqrt(counts @ per_game[name].reindex(games).to_numpy() / total_weight)

    difference = rmse(model_a) - rmse(model_b)
    low, high = np.percentile(difference, [2.5, 97.5])
    observed = np.sqrt(per_game[model_a].sum() / weight.sum()) - np.sqrt(
        per_game[model_b].sum() / weight.sum()
    )
    return {"difference": observed, "low": low, "high": high, "games": len(games)}
