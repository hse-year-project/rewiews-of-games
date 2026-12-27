"""The web service: uvicorn --factory src.service.main:create_app"""

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session, sessionmaker
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.models.registry import load_version
from src.service.api.routes import auth, forward, history, info, models, stats
from src.service.config import ServiceSettings, get_settings
from src.service.db.session import make_engine, make_session_factory
from src.service.schemas.common import ErrorOut
from src.service.services.auth import ensure_user
from src.service.services.errors import ServiceError
from src.service.services.model import Loader
from src.service.services.model_registry import load_active, sync_versions
from src.service.services.stats import log_request

log = logging.getLogger(__name__)
NOT_LOGGED = {"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json", "/health"}


def create_app(
    settings: ServiceSettings | None = None,
    session_factory: sessionmaker[Session] | None = None,
    loader: Loader = load_version,
) -> FastAPI:
    """The app; tests pass their own settings, database and model loader."""
    settings = settings or get_settings()
    factory = session_factory or make_session_factory(make_engine(settings.sqlalchemy_url))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with factory() as session:
            ensure_user(session, settings)
            sync_versions(session, settings.model_dir)
            app.state.model = load_active(session, settings.model_version, loader)
        if app.state.model is None:
            log.warning("no model version in %s: /forward answers 503", settings.model_dir)
        yield

    app = FastAPI(
        title="Steam review topics forecast",
        version="1.0.0",
        summary="Next week's share of each review type for a Steam game",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.session_factory = factory
    app.state.model = None
    app.state.loader = loader

    for router in (info, auth, forward, history, models, stats):
        app.include_router(router.router)

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, error: ServiceError) -> JSONResponse:
        headers = {"WWW-Authenticate": "Bearer"} if error.status_code == 401 else None
        body = ErrorOut(detail=error.detail, code=error.code)
        return JSONResponse(body.model_dump(), status_code=error.status_code, headers=headers)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, error: StarletteHTTPException) -> JSONResponse:
        body = ErrorOut(detail=str(error.detail), code=f"http_{error.status_code}")
        return JSONResponse(body.model_dump(), status_code=error.status_code, headers=error.headers)

    @app.middleware("http")
    async def request_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        route = getattr(request.scope.get("route"), "path", "<unmatched>")
        if route not in NOT_LOGGED:
            try:
                await run_in_threadpool(
                    log_request,
                    factory,
                    request.method,
                    route,
                    response.status_code,
                    duration_ms,
                    getattr(request.state, "user_id", None),
                )
            except Exception:  # statistics never break a response
                log.exception("could not log the request")
        return response

    return app
