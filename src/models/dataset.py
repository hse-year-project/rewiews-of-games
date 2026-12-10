import pandas as pd

from src.config import TOPIC_NOISE, TOPIC_SHORT
from src.features.daily import collection, daily_topics, label_counts, weekly
from src.text.topics import FIXED_LABELS

MAX_WEIGHT = 500  # cap the weight so the largest games do not dominate
SERIES = ["appid", "type"]
KEYS = [*SERIES, "week"]
HISTORY_WEEKS = 156


def weekly_topic_panel(appids=None, max_weight=MAX_WEIGHT) -> pd.DataFrame:
    """Weekly review-type shares of complete weeks and games."""
    if appids is None:
        collected = collection()
        appids = collected.index[collected["complete"].ne(False)]
    special = [FIXED_LABELS[TOPIC_SHORT], FIXED_LABELS[TOPIC_NOISE]]
    counts = label_counts(daily_topics(appids)).drop(columns=special, errors="ignore")
    return topic_panel(weekly(counts), max_weight)


def topic_panel(week_counts: pd.DataFrame, max_weight=MAX_WEIGHT) -> pd.DataFrame:
    """Weekly type counts to rows of game, type, week with share and weight."""
    n_typed = week_counts.sum(axis=1)
    week_counts = week_counts[n_typed > 0].rename_axis(columns="type")
    long = week_counts.stack().rename("n_type").reset_index().rename(columns={"day": "week"})
    long["n_typed"] = n_typed.reindex(pd.MultiIndex.from_frame(long[["appid", "week"]])).to_numpy()
    long["share"] = long["n_type"] / long["n_typed"]
    long["weight"] = long["n_typed"].clip(upper=max_weight)
    return long[[*KEYS, "n_type", "n_typed", "share", "weight"]].sort_values(
        KEYS, ignore_index=True
    )


def recent_weeks(history: pd.DataFrame, weeks) -> pd.DataFrame:
    """The last `weeks` weeks (None: all)."""
    if weeks is None:
        return history
    return history[history["week"] >= history["week"].max() - pd.Timedelta(weeks=weeks)]


def by_series(values: pd.Series, rows: pd.DataFrame) -> pd.Series:
    """Per-series `values` aligned with `rows`."""
    keys = pd.MultiIndex.from_frame(rows[SERIES])
    return pd.Series(values.reindex(keys).to_numpy(), index=rows.index)


def previous_share(history: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
    """Each series' latest share (NaN if none)."""
    return by_series(history.sort_values("week").groupby(SERIES)["share"].last(), rows)
