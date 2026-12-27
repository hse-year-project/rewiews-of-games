"""The web service: uvicorn --factory src.service.main:create_app"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session, sessionmaker
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.models.registry import load_version
from src.service.api.routes import auth, forward, history, info
from src.service.config import ServiceSettings, get_settings
from src.service.db.session import make_engine, make_session_factory
from src.service.schemas.common import ErrorOut
from src.service.services.auth import ensure_user
from src.service.services.errors import ServiceError
from src.service.services.model import Loader, load_model

log = logging.getLogger(__name__)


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
        app.state.model = load_model(settings.model_dir, settings.model_version, loader)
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

    for router in (info, auth, forward, history):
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

    return app
