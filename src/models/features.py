import numpy as np
import pandas as pd

from src.features.anomalies import KINDS, platform_days, review_anomalies
from src.features.daily import daily_series, daily_text_features, launch_window
from src.features.events import SIZES, patches
from src.models.dataset import HISTORY_WEEKS, SERIES, recent_weeks
from src.text.style import PATTERNS

VALID_WEEKS = 8  # early stopping and model choice
WEEK = pd.Timedelta(weeks=1)
TEXT_FEATURES = [*PATTERNS, "under_2h", "free_copy", "early_access", "steam_deck"]
SMOOTHING_ALPHA = 0.2


def load_game_weeks(appids, text=None) -> pd.DataFrame:
    """game_weeks of these games from the database and text cache."""
    series = daily_series(appids)
    first_review = series.index.to_frame(index=False).groupby("appid")["day"].min()
    found = review_anomalies(series, exclude=launch_window(series.index, first_review))
    text = daily_text_features(appids) if text is None else text
    return game_weeks(series, text, found, patches(appids))


def game_weeks(series, text, found, patch_table) -> pd.DataFrame:
    """What happened in each game-week: reviews, players, patches, events, text."""
    daily = series[["n", "n_positive", "players"]].copy()
    for kind in KINDS:
        daily[kind] = found["kind"].reindex(series.index).eq(kind).astype(int)
    steam_wide = platform_days(found)["platform"]
    daily["steam_wide"] = (
        series.index.get_level_values("day").map(steam_wide).fillna(False).astype(int)
    )
    size = patch_table.assign(size=patch_table["size"].map({s: i + 1 for i, s in enumerate(SIZES)}))
    daily["patch_size"] = (
        size.groupby(["appid", "day"])["size"].max().reindex(series.index).fillna(0)
    )
    counts = text[[c for c in text.columns if c.startswith("n_") and c != "n_reviews"]]
    daily = daily.join(counts.reindex(series.index).fillna(0))

    rules = {"players": "mean", "patch_size": "max"}
    week = daily.index.get_level_values("day").to_period("W").start_time
    grouped = daily.groupby([daily.index.get_level_values("appid"), week])
    out = grouped.agg({c: rules.get(c, "sum") for c in daily.columns})
    out.index.names = ["appid", "week"]

    features = pd.DataFrame(index=out.index)
    features["log_reviews"] = np.log1p(out["n"])
    features["positive"] = out["n_positive"] / out["n"].where(out["n"] > 0)
    features["log_players"] = np.log(out["players"].where(out["players"] > 0))
    features["patch_size"] = out["patch_size"]
    for column in [*KINDS, "steam_wide"]:
        features[f"{column}_days"] = out[column]
    for name in TEXT_FEATURES:
        eligible = out[f"n_{name}_eligible"]
        features[f"{name}_share"] = out[f"n_{name}"] / eligible.where(eligible > 0)
    weeks = features.index.get_level_values("week")
    first = pd.Series(weeks, index=features.index).groupby(level="appid").transform("min")
    features["weeks_since_first"] = (weeks - first.to_numpy()).days // 7
    patched = pd.Series(np.where(out["patch_size"] > 0, weeks, pd.NaT), index=features.index)
    last_patch = patched.groupby(level="appid").ffill()
    features["weeks_since_patch"] = (weeks - pd.DatetimeIndex(last_patch)).days // 7
    return features


def make_features(frame: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Features per row from earlier weeks only."""
    f = frame.sort_values([*SERIES, "week"])
    by_series = f.groupby(SERIES, sort=False, observed=True)
    out = pd.DataFrame(index=f.index)
    for k in (1, 2, 4):
        out[f"lag_{k}"] = by_series["share"].shift(k)
    n_type, n_typed = f["n_type"].astype(float).fillna(0), f["n_typed"].astype(float).fillna(0)
    past_type, past_typed = by_series["n_type"].shift(1), by_series["n_typed"].shift(1)
    for window in (4, 12):
        type_sum = past_type.groupby([f["appid"], f["type"]], observed=True).transform(
            lambda s, w=window: s.rolling(w, min_periods=1).sum()
        )
        typed_sum = past_typed.groupby([f["appid"], f["type"]], observed=True).transform(
            lambda s, w=window: s.rolling(w, min_periods=1).sum()
        )
        out[f"mean_{window}"] = type_sum / typed_sum.where(typed_sum > 0)
    level = by_series["share"].transform(
        lambda s: s.ewm(alpha=SMOOTHING_ALPHA, adjust=False).mean()
    )
    out["smoothed"] = level.groupby([f["appid"], f["type"]], observed=True).shift(1)
    cum_type = n_type.groupby([f["appid"], f["type"]], observed=True).cumsum() - n_type.fillna(0)
    cum_typed = n_typed.groupby([f["appid"], f["type"]], observed=True).cumsum() - n_typed
    out["long_run"] = cum_type / cum_typed.where(cum_typed > 0)
    out["log_typed_last"] = np.log1p(past_typed)
    out["weeks_since_last"] = (f["week"] - by_series["week"].shift(1)).dt.days // 7

    known = f.dropna(subset=["share"])
    type_week = known.groupby(["type", "week"])[["n_type", "n_typed"]].sum()
    type_share = (type_week["n_type"] / type_week["n_typed"]).rename("type_last_week")
    previous = pd.MultiIndex.from_arrays([f["type"], f["week"] - WEEK])
    out["type_last_week"] = type_share.reindex(previous).to_numpy()

    game_key = pd.MultiIndex.from_arrays([f["appid"], f["week"] - WEEK])
    out = out.join(games.reindex(game_key).set_axis(f.index).add_prefix("game_"))
    out["week_of_year"] = f["week"].dt.isocalendar().week.astype(int).to_numpy()
    out["type"] = f["type"].astype("category")
    out["appid"] = f["appid"].astype("category")
    return out.reindex(frame.index)


def training_rows(history, games, history_weeks=HISTORY_WEEKS, train_share=1.0, seed=0):
    """Features, rows and validation mask for training."""
    history = recent_weeks(history, history_weeks)
    x = make_features(history, games)
    keep = x["lag_1"].notna()
    x, rows = x[keep], history[keep]
    valid = (rows["week"] >= rows["week"].max() - pd.Timedelta(weeks=VALID_WEEKS - 1)).to_numpy()
    if train_share < 1:
        series = rows[SERIES].drop_duplicates()
        chosen = series.sample(frac=train_share, random_state=seed)
        picked = pd.MultiIndex.from_frame(rows[SERIES]).isin(pd.MultiIndex.from_frame(chosen))
        x, rows, valid = x[picked | valid], rows[picked | valid], valid[picked | valid]
    return x, rows, valid
