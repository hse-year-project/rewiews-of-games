from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field


class ModelParams(BaseModel):
    delta: float = Field(description="Huber loss threshold, in share units", examples=[0.15])
    history_weeks: int | None = Field(description="training weeks (None: all)", examples=[156])
    trees: int = Field(description="trees after early stopping", examples=[640])


class ModelMetrics(BaseModel):
    """Rolling-origin backtest, one week ahead."""

    rmse: float = Field(description="weighted RMSE, share units", examples=[0.0099])
    mae: float = Field(description="weighted MAE, share units", examples=[0.0046])
    r2_vs_naive: float = Field(description="R² against last week's share", examples=[0.34])
    backtest_weeks: int = Field(examples=[8])


class ModelInfo(BaseModel):
    version: str = Field(examples=["lightgbm-20261108-1"])
    kind: str = Field(examples=["lightgbm"])
    data_until: date = Field(description="last day of the training data")
    trained_at: datetime
    games: int
    series: int = Field(description="game × review type pairs")
    params: ModelParams
    metrics: ModelMetrics


class InfoOut(BaseModel):
    name: str
    description: str
    target: str
    metric: str
    research: list[str] = Field(description="notebooks behind the model")
    model: ModelInfo | None = Field(description="the served model version")
    docs: str = "/docs"


class HealthOut(BaseModel):
    status: Literal["ok", "unavailable"]
    database: bool
    model: str | None = Field(description="loaded model version")
