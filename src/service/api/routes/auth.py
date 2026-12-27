from fastapi import APIRouter, status

from src.service.api.deps import AdminUser, SessionDep, SettingsDep
from src.service.schemas.auth import LoginIn, TokenOut, UserCreate, UserOut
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


@router.post(
    "/users",
    response_model=UserOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create a user (admin)",
    responses=errors(401, 403, 409),
)
def create_user(body: UserCreate, session: SessionDep, admin: AdminUser) -> UserOut:
    user = auth.create_user(session, body.username, body.password, body.role)
    return UserOut.model_validate(user)
