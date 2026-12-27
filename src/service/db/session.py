from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.service.db.base import SCHEMA


def make_engine(url: str, **kwargs: object) -> Engine:
    """Postgres keeps the tables in schema "service"; SQLite (tests) has no schemas."""
    if url.startswith("sqlite"):
        return create_engine(url, **kwargs).execution_options(schema_translate_map={SCHEMA: None})
    return create_engine(url, pool_pre_ping=True, **kwargs)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)
