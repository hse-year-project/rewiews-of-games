import pandas as pd

from src.config import TOPIC_NOISE, TOPIC_SHORT
from src.features.daily import collection, daily_topics, label_counts, weekly
from src.text.topics import FIXED_LABELS

MAX_WEIGHT = 500  # cap the weight so the largest games do not dominate
KEYS = ["appid", "type", "week"]


def weekly_topic_panel(appids=None, max_weight=MAX_WEIGHT) -> pd.DataFrame:
    """Build weekly review-type shares for complete weeks and fully collected games."""
    if appids is None:
        collected = collection()
        appids = collected.index[collected["complete"].ne(False)]
    special = [FIXED_LABELS[TOPIC_SHORT], FIXED_LABELS[TOPIC_NOISE]]
    counts = label_counts(daily_topics(appids)).drop(columns=special, errors="ignore")
    return topic_panel(weekly(counts), max_weight)


def topic_panel(week_counts: pd.DataFrame, max_weight=MAX_WEIGHT) -> pd.DataFrame:
    """Turn weekly type counts into one row per game, type and week.

    `share` is the type count divided by all typed reviews that week. `weight` is that total,
    capped at `max_weight`. Weeks with no typed reviews are left out.
    """
    n_typed = week_counts.sum(axis=1)
    week_counts = week_counts[n_typed > 0].rename_axis(columns="type")
    long = week_counts.stack().rename("n_type").reset_index().rename(columns={"day": "week"})
    long["n_typed"] = n_typed.reindex(pd.MultiIndex.from_frame(long[["appid", "week"]])).to_numpy()
    long["share"] = long["n_type"] / long["n_typed"]
    long["weight"] = long["n_typed"].clip(upper=max_weight)
    return long[[*KEYS, "n_type", "n_typed", "share", "weight"]].sort_values(
        KEYS, ignore_index=True
    )


def previous_share(history: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
    """Return each series' latest share, or NaN if it has no earlier data."""
    last = history.sort_values("week").groupby(["appid", "type"])["share"].last()
    return pd.Series(
        last.reindex(pd.MultiIndex.from_frame(rows[["appid", "type"]])).to_numpy(), index=rows.index
    )
