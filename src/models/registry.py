"""Model versions: a fitted LightGBM saved as a folder that the web service loads.

<model_dir>/<version>/
  meta.json          parameters, backtest metrics, data cutoff, training time, feature names
  model.txt          the LightGBM booster
  next_week.parquet  keys and features of each series' next week

Loading needs only lightgbm and pandas; training imports the feature code inside the functions.
Train a version from the database: uv run python -m src.models.registry
"""

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KIND = "lightgbm"


def next_week_rows(panel: pd.DataFrame, model, games: pd.DataFrame) -> pd.DataFrame:
    """Keys and features of each series' next week, after its game's last complete week."""
    from src.models.dataset import SERIES, recent_weeks
    from src.models.features import WEEK, make_features

    last_week = panel.groupby("appid")["week"].max()
    latest = panel[panel["week"] == panel["appid"].map(last_week)]
    rows = latest[SERIES].assign(week=latest["week"] + WEEK)
    rows.index = pd.RangeIndex(len(rows)) + (panel.index.max() + 1)
    history = recent_weeks(panel, model.history_weeks)
    x = make_features(pd.concat([history, rows]), games).loc[rows.index]
    return pd.concat([rows, x.drop(columns=SERIES)], axis=1).reset_index(drop=True)


def save_version(
    model,
    panel: pd.DataFrame,
    games: pd.DataFrame,
    model_dir: Path,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Save a fitted LightGBM as a new version folder."""
    data_until = (panel["week"].max() + pd.Timedelta(days=6)).date()
    prefix = f"{KIND}-{data_until:%Y%m%d}-"
    taken = [_number(p.name) for p in model_dir.glob(f"{prefix}*")]
    version = f"{prefix}{max(taken, default=0) + 1}"
    path = model_dir / version
    path.mkdir(parents=True)

    next_week = next_week_rows(panel, model, games)
    next_week.to_parquet(path / "next_week.parquet")
    model.model.booster_.save_model(path / "model.txt")
    meta = {
        "version": version,
        "kind": KIND,
        "params": {
            "delta": model.delta,
            "history_weeks": model.history_weeks,
            "trees": model.model.best_iteration_,
        },
        "metrics": metrics or {},
        "data_until": data_until.isoformat(),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "games": int(next_week["appid"].nunique()),
        "series": len(next_week),
        "features": list(model.model.feature_name_),
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2, default=_json_default))
    return path


@dataclass
class Version:
    """A loaded model version: forecasts its series' next week."""

    path: Path
    meta: dict[str, Any]
    next_week: pd.DataFrame
    model: Any

    @property
    def appids(self) -> set[int]:
        return set(self.next_week["appid"].astype(int))

    @property
    def types(self) -> set[str]:
        return set(self.next_week["type"].astype(str))

    def forecast(self, appid: int, types: list[str] | None = None) -> pd.DataFrame:
        """type, week, share, last_share of one game, highest share first."""
        rows = self.next_week[self.next_week["appid"] == appid]
        if types is not None:
            rows = rows[rows["type"].isin(types)]
        if rows.empty:
            return pd.DataFrame(columns=["type", "week", "share", "last_share"])
        x = rows[self.meta["features"]].copy()
        for column in ("type", "appid"):
            x[column] = x[column].astype("category")
        share = np.clip(x["lag_1"].to_numpy() + self.model.predict(x), 0, 1)
        return pd.DataFrame(
            {
                "type": rows["type"].to_numpy(),
                "week": rows["week"].to_numpy(),
                "share": share,
                "last_share": rows["lag_1"].to_numpy(),
            }
        ).sort_values("share", ascending=False, ignore_index=True)


def load_version(path: Path) -> Version:
    import lightgbm as lgb

    next_week = pd.read_parquet(path / "next_week.parquet")
    model = lgb.Booster(model_file=str(path / "model.txt"))
    return Version(path, read_meta(path), next_week, model)


def read_meta(path: Path) -> dict[str, Any]:
    return json.loads((path / "meta.json").read_text())


def list_versions(model_dir: Path) -> list[Path]:
    """Version folders (with meta.json), oldest first."""
    if not model_dir.exists():
        return []
    folders = [p for p in model_dir.iterdir() if (p / "meta.json").exists()]
    return sorted(folders, key=lambda p: (read_meta(p)["trained_at"], _number(p.name)))


def train_version(
    panel: pd.DataFrame, games: pd.DataFrame, model_dir: Path, test_weeks: int = 8, **params
) -> Path:
    """Backtest on the last test weeks for the metrics, then fit on all weeks and save."""
    from src.models.backtest import backtest
    from src.models.boosting import LightGBM
    from src.models.metrics import scores

    results = backtest(panel, {KIND: LightGBM(games, **params)}, test_weeks=test_weeks)
    score = scores(results).loc[KIND]
    metrics = {
        "rmse": float(score["rmse"]),
        "mae": float(score["mae"]),
        "r2_vs_naive": float(score["r2_vs_naive"]),
        "backtest_weeks": test_weeks,
    }
    model = LightGBM(games, **params)
    model.fit(panel)
    return save_version(model, panel, games, model_dir, metrics)


def main() -> None:
    from src.config import ROOT
    from src.models.dataset import weekly_topic_panel
    from src.models.features import load_game_weeks

    parser = argparse.ArgumentParser(description="Train a model version from the database.")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "data" / "weights")
    parser.add_argument("--test-weeks", type=int, default=8)
    args = parser.parse_args()
    panel = weekly_topic_panel()
    games = load_game_weeks(panel["appid"].unique())
    print(train_version(panel, games, args.model_dir, args.test_weeks))


def _number(version: str) -> int:
    tail = version.rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.isoformat()
    return str(value)


if __name__ == "__main__":
    main()
