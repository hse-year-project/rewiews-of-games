from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from src.service.config import ServiceSettings
from src.service.db.models import User
from src.service.services.auth import decode_token
from src.service.services.errors import Unauthorized, Unavailable
from src.service.services.model import Forecaster

bearer = HTTPBearer(auto_error=False, description="Token from POST /auth/token")


def get_settings(request: Request) -> ServiceSettings:
    settings: ServiceSettings = request.app.state.settings
    return settings


def get_session(request: Request) -> Iterator[Session]:
    """One database session per request, closed after the response."""
    with request.app.state.session_factory() as session:
        yield session


def get_model(request: Request) -> Forecaster:
    """The model loaded at startup; 503 without one."""
    model: Forecaster | None = request.app.state.model
    if model is None:
        raise Unavailable("no model version loaded", "no_model")
    return model


SettingsDep = Annotated[ServiceSettings, Depends(get_settings)]
SessionDep = Annotated[Session, Depends(get_session)]
ModelDep = Annotated[Forecaster, Depends(get_model)]


def get_current_user(
    session: SessionDep,
    settings: SettingsDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> User:
    """The token's user; 401 for a missing, invalid or expired token."""
    if credentials is None:
        raise Unauthorized("not authenticated")
    user = session.get(User, decode_token(credentials.credentials, settings))
    if user is None:
        raise Unauthorized("user no longer exists", "invalid_token")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
