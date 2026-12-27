"""Test data: fake model versions instead of trained ones."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

USER, PASSWORD = "analyst", "password-123"
SECRET = "test-secret-test-secret-test-secret"
GAME, GAME_2 = 730, 570
OTHER_GAME = 440
TYPES = ["Cheaters, bots and bans", "Servers and connection", "Short praise"]
LAST = [0.2, 0.1, 0.05]


class FakeForecaster:
    """Forecasts last week's share + 1 point for every type."""

    def __init__(self, path: Path) -> None:
        self.meta: dict[str, Any] = json.loads((path / "meta.json").read_text())

    @property
    def appids(self) -> set[int]:
        return {GAME, GAME_2}

    @property
    def types(self) -> set[str]:
        return set(TYPES)

    def forecast(self, appid: int, types: list[str] | None = None) -> pd.DataFrame:
        chosen = [t for t in TYPES if types is None or t in types]
        last = [LAST[TYPES.index(t)] for t in chosen]
        return pd.DataFrame(
            {
                "type": chosen,
                "week": pd.Timestamp("2026-11-09"),
                "share": [s + 0.01 for s in last],
                "last_share": last,
            }
        )


def write_version(model_dir: Path, version: str, trained_at: str) -> None:
    path = model_dir / version
    path.mkdir(parents=True)
    meta = {
        "version": version,
        "kind": "fake",
        "params": {"delta": 0.15, "history_weeks": 156, "trees": 10},
        "metrics": {"rmse": 0.01, "mae": 0.005, "r2_vs_naive": 0.3, "backtest_weeks": 8},
        "data_until": "2026-11-08",
        "trained_at": trained_at,
        "games": 2,
        "series": 6,
    }
    (path / "meta.json").write_text(json.dumps(meta))
