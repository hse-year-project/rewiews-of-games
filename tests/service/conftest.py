"""Service tests on a SQLite file and fake model versions: no Postgres or trained model."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.service.config import ServiceSettings
from src.service.db.base import Base
from src.service.db.session import make_engine, make_session_factory
from src.service.main import create_app
from tests.service.fakes import PASSWORD, SECRET, USER, FakeForecaster, write_version

Start = Callable[[], AbstractContextManager[TestClient]]


@pytest.fixture
def settings(tmp_path: Path) -> ServiceSettings:
    model_dir = tmp_path / "models"
    write_version(model_dir, "fake-1", "2026-11-10T00:00:00+00:00")
    write_version(model_dir, "fake-2", "2026-11-11T00:00:00+00:00")
    return ServiceSettings(
        jwt_secret=SecretStr(SECRET),
        api_user=USER,
        api_password=SecretStr(PASSWORD),
        model_dir=model_dir,
        database_url=f"sqlite:///{tmp_path / 'service.db'}",
    )


@pytest.fixture
def start(settings: ServiceSettings) -> Start:
    """Starts the app on the same database file; call it again to restart."""
    engine = make_engine(settings.sqlalchemy_url)
    Base.metadata.create_all(engine)
    engine.dispose()

    @contextmanager
    def run() -> Iterator[TestClient]:
        engine = make_engine(settings.sqlalchemy_url)
        app = create_app(settings, make_session_factory(engine), FakeForecaster)
        with TestClient(app) as test_client:
            yield test_client
        engine.dispose()

    return run


@pytest.fixture
def client(start: Start) -> Iterator[TestClient]:
    with start() as test_client:
        yield test_client


def login(client: TestClient, username: str = USER, password: str = PASSWORD) -> dict[str, str]:
    response = client.post("/auth/token", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


@pytest.fixture
def headers(client: TestClient) -> dict[str, str]:
    return login(client)
