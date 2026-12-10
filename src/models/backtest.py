from typing import Protocol

import pandas as pd

from src.models.dataset import KEYS, previous_share

TEST_WEEKS = 26  # weeks to score
REFIT = 4  # refit every 4 weeks

def backtest(panel: pd.DataFrame, models: dict, test_weeks=TEST_WEEKS, refit=REFIT) -> pd.DataFrame:
    """Predict the last `test_weeks` using earlier data; refit every `refit` weeks.

    Returns each model's prediction, the actual share, review count, weight and naive forecast.
    """
    weeks = sorted(panel["week"].unique())[-test_weeks:]
    results = []
    for name, model in models.items():
        for i, week in enumerate(weeks):
            history = panel[panel["week"] < week]
            if i % refit == 0:
                model.fit(history)
            rows = panel[panel["week"] == week]
            prediction = model.predict(history, rows.drop(columns=["share", "n_type"]))
            results.append(
                rows[[*KEYS, "share", "n_typed", "weight"]].assign(
                    naive=previous_share(history, rows),
                    prediction=prediction.reindex(rows.index).to_numpy(),
                    model=name,
                )
            )
    return pd.concat(results, ignore_index=True)
