from datetime import UTC, date, datetime

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator


class ForwardIn(BaseModel):
    appid: int = Field(gt=0, description="Steam appid of the game", examples=[730])
    types: list[str] | None = Field(
        default=None,
        min_length=1,
        description="Review types to forecast (default: all of them)",
        examples=[["Cheaters, bots and bans", "Servers and connection"]],
    )

    model_config = ConfigDict(extra="forbid")


class TypeForecast(BaseModel):
    type: str = Field(examples=["Cheaters, bots and bans"])
    share: float = Field(ge=0, le=1, description="forecast share of the game's typed reviews")
    last_share: float = Field(ge=0, le=1, description="share in the game's last complete week")

    model_config = ConfigDict(from_attributes=True)

    @computed_field(description="share - last_share")  # type: ignore[prop-decorator]
    @property
    def change(self) -> float:
        return self.share - self.last_share


class PredictionOut(BaseModel):
    id: int
    user_id: int
    appid: int
    forecast_week: date = Field(description="Monday of the forecast week")
    model_version: str = Field(examples=["lightgbm-20261108-1"])
    created_at: datetime
    items: list[TypeForecast] = Field(description="highest share first")

    model_config = ConfigDict(from_attributes=True)

    @field_validator("created_at")
    @classmethod
    def in_utc(cls, value: datetime) -> datetime:
        return value if value.tzinfo else value.replace(tzinfo=UTC)


class HistoryPage(BaseModel):
    total: int = Field(description="predictions matching the filter")
    limit: int
    offset: int
    items: list[PredictionOut] = Field(description="newest first (by id)")


class DeletedOut(BaseModel):
    deleted: int = Field(description="predictions deleted")


class GameOut(BaseModel):
    appid: int
    name: str | None
    forecast_week: date
    types: int = Field(description="review types with a forecast")
