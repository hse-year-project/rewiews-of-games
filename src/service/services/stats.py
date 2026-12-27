from datetime import datetime

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.service.db.models import RequestLog
from src.service.schemas.stats import RouteStats, StatsOut


def log_request(
    session_factory: sessionmaker[Session],
    method: str,
    route: str,
    status_code: int,
    duration_ms: float,
    user_id: int | None,
) -> None:
    with session_factory() as session:
        session.add(
            RequestLog(
                method=method,
                route=route,
                status_code=status_code,
                duration_ms=duration_ms,
                user_id=user_id,
            )
        )
        session.commit()


def route_stats(session: Session, since: datetime | None) -> StatsOut:
    """Per route: calls, shares of 4xx and 5xx, response-time quantiles."""
    query = select(
        RequestLog.method, RequestLog.route, RequestLog.status_code, RequestLog.duration_ms
    )
    if since is not None:
        query = query.where(RequestLog.created_at >= since)
    groups: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for method, route, status_code, duration in session.execute(query):
        groups.setdefault((route, method), []).append((status_code, duration))
    routes = []
    for (route, method), rows in sorted(groups.items()):
        codes = np.array([r[0] for r in rows])
        p50, p90, p99 = np.percentile([r[1] for r in rows], [50, 90, 99])
        routes.append(
            RouteStats(
                method=method,
                route=route,
                calls=len(rows),
                client_errors=float(((codes >= 400) & (codes < 500)).mean()),
                server_errors=float((codes >= 500).mean()),
                p50_ms=round(float(p50), 2),
                p90_ms=round(float(p90), 2),
                p99_ms=round(float(p99), 2),
            )
        )
    return StatsOut(since=since, calls=sum(r.calls for r in routes), routes=routes)
