from fastapi import APIRouter

from src.service.api.deps import SessionDep, SettingsDep
from src.service.schemas.auth import LoginIn, TokenOut
from src.service.schemas.common import errors
from src.service.services import auth

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/token",
    response_model=TokenOut,
    summary="Log in: username and password → JWT",
    responses=errors(401),
)
def token(body: LoginIn, session: SessionDep, settings: SettingsDep) -> TokenOut:
    user = auth.authenticate(session, body.username, body.password)
    access_token, lifetime = auth.create_token(user, settings)
    return TokenOut(access_token=access_token, expires_in=lifetime)
