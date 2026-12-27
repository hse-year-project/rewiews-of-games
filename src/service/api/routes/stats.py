from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Query

from src.service.api.deps import SessionDep
from src.service.schemas.stats import StatsOut
from src.service.services.stats import route_stats

router = APIRouter(tags=["service"])


@router.get("/stats", response_model=StatsOut, summary="Calls and response times per route")
def stats(
    session: SessionDep,
    since: Annotated[datetime | None, Query(description="only requests since (ISO time)")] = None,
) -> StatsOut:
    return route_stats(session, since)
