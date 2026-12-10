import pandas as pd

from src.models.dataset import KEYS, previous_share

TEST_WEEKS = 26  # weeks to score
REFIT = 4


def backtest(panel: pd.DataFrame, models: dict, test_weeks=TEST_WEEKS, refit=REFIT) -> pd.DataFrame:
    """Rolling backtest of the last `test_weeks`, refitting every `refit` weeks."""
    weeks = sorted(panel["week"].unique())[-test_weeks:]
    results = []
    for name, model in models.items():
        for i, week in enumerate(weeks):
            history = panel[panel["week"] < week]
            if i % refit == 0:
                model.fit(history)
            rows = panel[panel["week"] == week]
            prediction = model.predict(history, rows[KEYS])
            results.append(
                rows[[*KEYS, "share", "n_typed", "weight"]].assign(
                    naive=previous_share(history, rows),
                    prediction=prediction.reindex(rows.index).to_numpy(),
                    model=name,
                )
            )
    return pd.concat(results, ignore_index=True)
