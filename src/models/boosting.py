import lightgbm as lgb
import pandas as pd

from src.models.backtest import TEST_WEEKS
from src.models.base import GlobalModel
from src.models.dataset import HISTORY_WEEKS

DELTAS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)  # ≥ 0.5: plain squared error


class LightGBM(GlobalModel):
    """Global LightGBM with weighted Huber loss (δ in share units)."""

    def __init__(
        self,
        games: pd.DataFrame,
        delta=0.15,
        history_weeks=HISTORY_WEEKS,
        train_share=1.0,
        seed=0,
        **params,
    ):
        super().__init__(games, history_weeks, train_share, seed)
        self.delta = delta
        self.params = {
            "n_estimators": 3000,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "random_state": seed,
            "verbose": -1,
            **params,
        }
        self.model = None

    def _train(self, x, rows, valid):
        self.model = lgb.LGBMRegressor(objective="huber", alpha=self.delta, **self.params)
        self.model.fit(
            x[~valid],
            rows["change"][~valid],
            sample_weight=rows["weight"][~valid],
            eval_X=x[valid],
            eval_y=rows["change"][valid],
            eval_sample_weight=[rows["weight"][valid]],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(100, first_metric_only=False, verbose=False)],
        )
        self.valid_r2 = self._valid_r2(x, rows, valid)

    def _change(self, x):
        return self.model.predict(x)

    def importance(self) -> pd.Series:
        """Share of total gain per feature."""
        gain = pd.Series(
            self.model.booster_.feature_importance("gain"), index=self.model.feature_name_
        )
        return (gain / gain.sum()).sort_values(ascending=False)


def choose_delta(panel, games, deltas=DELTAS, test_weeks=TEST_WEEKS, **kwargs) -> pd.DataFrame:
    """Validation R² and trees per δ, on the weeks before the test weeks."""
    before_test = panel[panel["week"] < sorted(panel["week"].unique())[-test_weeks]]
    table = {}
    for delta in deltas:
        model = LightGBM(games, delta=delta, **kwargs)
        model.fit(before_test)
        table[delta] = {"validation R²": model.valid_r2, "trees": model.model.best_iteration_}
    return pd.DataFrame(table).T.rename_axis("δ")
