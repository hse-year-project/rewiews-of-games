import numpy as np
import pandas as pd

from src.models.dataset import KEYS, SERIES

CLASSES = [
    "event in the predicted week",
    "sampling noise",
    "small week",
    "new series",
    "level shift",
    "overreaction",
    "other",
]
EVENT_COLUMNS = ["bombing_days", "negative_days", "spike_days", "steam_wide_days", "patch_size"]


def classify_errors(results, panel, games, small=100, new_weeks=12, noise_z=2.0) -> pd.DataFrame:
    """Backtest rows (results) with their error and an error class, first match in CLASSES:

    - event in the predicted week: review bombing, a negative or spike day, a Steam-wide event
      or a patch in that week (`games`: game_weeks) — unknown when the forecast was made;
    - sampling noise: |error| within `noise_z` standard errors of a share from n reviews;
    - small week: fewer than `small` reviews with a type;
    - new series: fewer than `new_weeks` earlier weeks of the series in `panel`;
    - level shift: the share moved and stayed (the series' next week is closer to this week's
      actual than to the forecast): the model lagged behind;
    - overreaction: the forecast moved away from last week more than twice as far as the actual;
    - other.

    Added columns: error (actual − forecast), squared (weighted), z (error in standard errors),
    event, history_weeks, next_share, error_class.
    """
    out = results.copy()
    out["error"] = out["share"] - out["prediction"]
    out["squared"] = out["weight"] * out["error"] ** 2
    p = out["prediction"].clip(0.001, 0.999)
    sd = np.sqrt(p * (1 - p) / out["n_typed"])
    out["z"] = out["error"] / sd

    target_week = pd.MultiIndex.from_frame(out[["appid", "week"]])
    events = games.reindex(target_week)[EVENT_COLUMNS]
    out["event"] = (events.fillna(0).to_numpy() > 0).any(axis=1)

    ordered = panel.sort_values(KEYS)
    by_series = ordered.groupby(SERIES, sort=False)
    history = pd.Series(
        by_series.cumcount().to_numpy(), index=pd.MultiIndex.from_frame(ordered[KEYS])
    )
    following = pd.Series(by_series["share"].shift(-1).to_numpy(), index=history.index)
    keys = pd.MultiIndex.from_frame(out[KEYS])
    out["history_weeks"] = history.reindex(keys).to_numpy()
    out["next_share"] = following.reindex(keys).to_numpy()

    moved = (out["share"] - out["naive"]).abs() > noise_z * sd
    stayed = (out["next_share"] - out["share"]).abs() < (
        out["next_share"] - out["prediction"]
    ).abs()
    forecast_move, actual_move = out["prediction"] - out["naive"], out["share"] - out["naive"]
    overreacted = (forecast_move.abs() > 2 * actual_move.abs()) & (
        np.sign(-out["error"]) == np.sign(forecast_move)
    )
    conditions = [
        out["event"],
        out["z"].abs() <= noise_z,
        out["n_typed"] < small,
        out["history_weeks"] < new_weeks,
        moved & stayed,
        overreacted,
    ]
    out["error_class"] = np.select(conditions, CLASSES[:-1], default=CLASSES[-1])
    return out


def class_summary(classified: pd.DataFrame, top=0.01) -> pd.DataFrame:
    """Per model and error class: share of rows, share of the squared error, share of the
    model's worst `top` rows."""
    rows = []
    for model, g in classified.groupby("model"):
        worst = g.nlargest(max(1, int(len(g) * top)), "squared")
        for name in CLASSES:
            mask = g["error_class"] == name
            rows.append(
                {
                    "model": model,
                    "error class": name,
                    "rows": mask.mean(),
                    "squared error": g.loc[mask, "squared"].sum() / g["squared"].sum(),
                    f"worst {top:.0%}": (worst["error_class"] == name).mean(),
                }
            )
    return pd.DataFrame(rows).set_index(["model", "error class"])


def bias(classified: pd.DataFrame, by) -> pd.DataFrame:
    """Weighted mean signed error (actual − forecast) per model and `by`: above 0 = the model
    predicts too low, below 0 = too high; with the weighted mean |error| for scale."""

    def one(g):
        w = g["weight"]
        return pd.Series(
            {
                "bias": (w * g["error"]).sum() / w.sum(),
                "mean |error|": (w * g["error"].abs()).sum() / w.sum(),
                "rows": len(g),
            }
        )

    return classified.groupby(["model", *([by] if isinstance(by, str) else by)]).apply(one)


def calibration(classified: pd.DataFrame, model: str, bins=10) -> pd.DataFrame:
    """The model's predicted change from last week, in `bins` quantile bins, against the actual
    change: a slope below 1 means real changes are bigger than predicted (too cautious)."""
    g = classified[classified["model"] == model]
    predicted, actual = g["prediction"] - g["naive"], g["share"] - g["naive"]
    group = pd.qcut(predicted, bins, duplicates="drop")
    w = g["weight"]
    return pd.DataFrame(
        {
            "predicted change": (w * predicted).groupby(group, observed=True).sum()
            / w.groupby(group, observed=True).sum(),
            "actual change": (w * actual).groupby(group, observed=True).sum()
            / w.groupby(group, observed=True).sum(),
            "rows": predicted.groupby(group, observed=True).size(),
        }
    ).reset_index(drop=True)
