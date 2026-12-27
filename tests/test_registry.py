import numpy as np
import pandas as pd

from src.models import registry
from src.models.boosting import LightGBM

MONDAY = pd.Timestamp("2026-01-05")
TYPES = ("a", "b", "c")


def toy_panel(games: int, weeks: int, seed: int = 0) -> pd.DataFrame:
    """Weekly type shares of a few games, drawn from a fixed mix per game."""
    rng = np.random.default_rng(seed)
    rows = []
    for appid in range(1, games + 1):
        mix = rng.dirichlet(np.ones(len(TYPES)))
        for week in range(weeks):
            n_typed = int(rng.integers(50, 400))
            for type_, n in zip(TYPES, rng.multinomial(n_typed, mix), strict=True):
                rows.append(
                    {
                        "appid": appid,
                        "type": type_,
                        "week": MONDAY + pd.Timedelta(weeks=week),
                        "n_type": n,
                        "n_typed": n_typed,
                        "share": n / n_typed,
                        "weight": min(n_typed, 500),
                    }
                )
    return pd.DataFrame(rows)


def toy_games(panel: pd.DataFrame) -> pd.DataFrame:
    """Game-week features: one numeric column."""
    weeks = panel[["appid", "week"]].drop_duplicates()
    return pd.DataFrame(
        {"log_reviews": np.arange(len(weeks), dtype=float)}, index=pd.MultiIndex.from_frame(weeks)
    )


def test_save_load_forecast(tmp_path):
    panel = toy_panel(games=3, weeks=30)
    last = panel["week"].max()
    panel = panel[~((panel["appid"] == 3) & (panel["week"] == last))]  # game 3 ends a week earlier
    games = toy_games(panel)
    model = LightGBM(games, n_estimators=20)
    model.fit(panel)
    path = registry.save_version(model, panel, games, tmp_path, metrics={"rmse": 0.01})

    assert path.name == f"lightgbm-{(last + pd.Timedelta(days=6)):%Y%m%d}-1"
    version = registry.load_version(path)
    assert version.appids == {1, 2, 3} and version.types == set(TYPES)
    assert version.meta["metrics"] == {"rmse": 0.01}
    assert version.meta["params"]["delta"] == 0.15 and version.meta["params"]["trees"] >= 1
    assert version.meta["games"] == 3 and version.meta["series"] == 9

    # each game's next week follows its own last week
    weeks = version.next_week.groupby("appid")["week"].first()
    assert weeks[1] == last + pd.Timedelta(weeks=1) and weeks[3] == last

    # the loaded version forecasts what the fitted model predicts
    rows = version.next_week[["appid", "type", "week"]]
    rows.index = rows.index + panel.index.max() + 1
    direct = model.predict(panel, rows).to_numpy()
    for appid in (1, 3):
        forecast = version.forecast(appid).set_index("type")
        mine = pd.Series(
            direct[(rows["appid"] == appid).to_numpy()],
            index=rows.loc[rows["appid"] == appid, "type"],
        )
        assert np.allclose(forecast["share"], mine.reindex(forecast.index), atol=1e-6)
        assert forecast["share"].between(0, 1).all()
    assert version.forecast(1, ["b"])["type"].tolist() == ["b"]
    assert version.forecast(99).empty


def test_versions_are_numbered_and_listed(tmp_path):
    panel = toy_panel(games=2, weeks=20)
    games = toy_games(panel)
    model = LightGBM(games, n_estimators=5)
    model.fit(panel)
    first = registry.save_version(model, panel, games, tmp_path)
    second = registry.save_version(model, panel, games, tmp_path)
    assert first.name.endswith("-1") and second.name.endswith("-2")
    assert registry.list_versions(tmp_path) == [first, second]
    assert registry.list_versions(tmp_path / "missing") == []
