from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

from src.config import ROOT


class DatabaseSettings(BaseSettings):
    """Database connection from the environment or .env; all that Alembic needs."""

    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    pg_host: str = "localhost"
    pg_port: int = 5433
    pg_db: str = "steam"
    pg_user: str = "steam"
    pg_password: SecretStr = SecretStr("")
    database_url: str | None = None

    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        return URL.create(
            "postgresql+psycopg",
            username=self.pg_user,
            password=self.pg_password.get_secret_value(),
            host=self.pg_host,
            port=self.pg_port,
            database=self.pg_db,
        ).render_as_string(hide_password=False)


class ServiceSettings(DatabaseSettings):
    jwt_secret: SecretStr
    jwt_expire_minutes: int = Field(default=60, gt=0)
    api_user: str = "analyst"
    api_password: SecretStr | None = None
    model_dir: Path = ROOT / "data" / "weights"
    model_version: str | None = None

    @field_validator("jwt_secret")
    @classmethod
    def long_secret(cls, secret: SecretStr) -> SecretStr:
        if len(secret.get_secret_value()) < 32:
            raise ValueError("JWT_SECRET must have at least 32 characters")
        return secret


@lru_cache
def get_settings() -> ServiceSettings:
    return ServiceSettings()
