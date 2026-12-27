from pydantic import BaseModel, Field


class ErrorOut(BaseModel):
    """Body of every error response except 422 (FastAPI's list of invalid fields)."""

    detail: str = Field(examples=["unknown game 123"])
    code: str = Field(examples=["game_not_found"])


DESCRIPTIONS = {
    401: "Missing, invalid or expired token",
    403: "The user lacks the admin role",
    404: "Not found",
    409: "Conflict",
    503: "No model loaded",
}


def errors(*codes: int) -> dict[int | str, dict[str, object]]:
    """`responses=` of a route, so /docs shows its error bodies."""
    return {code: {"model": ErrorOut, "description": DESCRIPTIONS[code]} for code in codes}
