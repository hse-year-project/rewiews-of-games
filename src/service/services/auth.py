from datetime import UTC, datetime, timedelta

import jwt
from pwdlib import PasswordHash
from pwdlib.hashers.bcrypt import BcryptHasher
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.service.config import ServiceSettings
from src.service.db.models import User
from src.service.services.errors import Unauthorized

ALGORITHM = "HS256"
_hasher = PasswordHash((BcryptHasher(),))


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return _hasher.verify(password, password_hash)


def create_token(user: User, settings: ServiceSettings) -> tuple[str, int]:
    """JWT with the user id (sub) and expiry (exp); returns it and its lifetime in seconds."""
    lifetime = settings.jwt_expire_minutes * 60
    claims = {"sub": str(user.id), "exp": datetime.now(UTC) + timedelta(seconds=lifetime)}
    token = jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm=ALGORITHM)
    return token, lifetime


def decode_token(token: str, settings: ServiceSettings) -> int:
    """User id of a token with a valid signature and expiry."""
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            options={"require": ["sub", "exp"]},
        )
        return int(claims["sub"])
    except jwt.ExpiredSignatureError as error:
        raise Unauthorized("token expired", "token_expired") from error
    except (jwt.PyJWTError, ValueError) as error:
        raise Unauthorized("invalid token", "invalid_token") from error


def authenticate(session: Session, username: str, password: str) -> User:
    user = session.scalar(select(User).where(User.username == username))
    if user is None or not verify_password(password, user.password_hash):
        raise Unauthorized("wrong username or password", "wrong_credentials")
    return user


def ensure_user(session: Session, settings: ServiceSettings) -> None:
    """Create the predefined user, or update its password from the settings."""
    if settings.api_password is None:
        return
    password = settings.api_password.get_secret_value()
    user = session.scalar(select(User).where(User.username == settings.api_user))
    if user is None:
        session.add(User(username=settings.api_user, password_hash=hash_password(password)))
    elif not verify_password(password, user.password_hash):
        user.password_hash = hash_password(password)
    session.commit()
