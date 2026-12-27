from datetime import datetime

from pydantic import BaseModel, Field


class RouteStats(BaseModel):
    method: str
    route: str = Field(examples=["/forward"])
    calls: int
    client_errors: float = Field(description="share of 4xx responses")
    server_errors: float = Field(description="share of 5xx responses")
    p50_ms: float
    p90_ms: float
    p99_ms: float


class StatsOut(BaseModel):
    since: datetime | None
    calls: int
    routes: list[RouteStats]
