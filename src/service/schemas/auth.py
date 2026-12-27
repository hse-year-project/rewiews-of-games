from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from src.service.db.models import Role


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=64, examples=["analyst"])
    password: str = Field(min_length=1, max_length=128, examples=["change-me"])

    model_config = ConfigDict(extra="forbid")


class TokenOut(BaseModel):
    access_token: str
    token_type: str = Field(default="bearer", examples=["bearer"])
    expires_in: int = Field(description="seconds", examples=[3600])


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)
    role: Role = Role.user

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"username": "viewer", "password": "s3cret-pass"}]},
    )


class UserOut(BaseModel):
    id: int
    username: str
    role: Role
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
