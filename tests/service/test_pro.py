from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from tests.service.conftest import Start, login
from tests.service.fakes import GAME, GAME_2

VIEWER = {"username": "viewer", "password": "viewer-pass-1"}


@pytest.fixture
def viewer(client: TestClient, headers: dict[str, str]) -> dict[str, str]:
    """A user without the admin role."""
    assert client.post("/auth/users", json=VIEWER, headers=headers).status_code == 201
    return login(client, **VIEWER)


def test_create_user(client: TestClient, headers: dict[str, str], viewer: dict[str, str]) -> None:
    again = client.post("/auth/users", json=VIEWER, headers=headers)
    assert again.status_code == 409 and again.json()["code"] == "user_exists"
    other = {"username": "other", "password": "other-pass-1"}
    forbidden = client.post("/auth/users", json=other, headers=viewer)
    assert forbidden.status_code == 403 and forbidden.json()["code"] == "forbidden"
    assert client.post("/auth/users", json=other).status_code == 401
    short = {"username": "x", "password": "short"}
    assert client.post("/auth/users", json=short, headers=headers).status_code == 422


def test_history_by_role(
    client: TestClient, headers: dict[str, str], viewer: dict[str, str]
) -> None:
    mine = client.post("/forward", json={"appid": GAME}, headers=viewer).json()
    admins = client.post("/forward", json={"appid": GAME_2}, headers=headers).json()
    assert [p["id"] for p in client.get("/history", headers=viewer).json()["items"]] == [mine["id"]]
    assert client.get("/history", headers=headers).json()["total"] == 2
    assert client.get(f"/history/{admins['id']}", headers=viewer).status_code == 404
    assert client.get(f"/history/{mine['id']}", headers=headers).status_code == 200


def test_delete_history_needs_admin(start: Start) -> None:
    with start() as client:
        headers = login(client)
        client.post("/auth/users", json=VIEWER, headers=headers)
        viewer = login(client, **VIEWER)
        client.post("/forward", json={"appid": GAME}, headers=viewer)
        client.post("/forward", json={"appid": GAME}, headers=headers)
        before = client.get("/history", headers=headers).json()

        assert client.delete("/history", headers=viewer).status_code == 403
        assert client.delete("/history").status_code == 401
        assert client.get("/history", headers=headers).json() == before  # unchanged

        assert client.delete("/history", headers=headers).json() == {"deleted": 2}
    with start() as client:
        assert client.get("/history", headers=login(client)).json()["total"] == 0


def test_models(start: Start) -> None:
    with start() as client:
        versions = client.get("/models").json()
        assert [v["version"] for v in versions] == ["fake-2", "fake-1"]
        assert versions[0]["is_active"] is True  # the newest, at the first start
        assert versions[0]["metrics"]["backtest_weeks"] == 8
        assert client.get("/models/nope").status_code == 404

        headers = login(client)
        client.post("/auth/users", json=VIEWER, headers=headers)
        viewer = login(client, **VIEWER)
        assert client.post("/models/fake-1/activate", headers=viewer).status_code == 403
        assert client.post("/models/nope/activate", headers=headers).status_code == 404
        activated = client.post("/models/fake-1/activate", headers=headers)
        assert activated.status_code == 200 and activated.json()["is_active"] is True
        assert client.get("/models/fake-2").json()["is_active"] is False
        assert client.get("/info").json()["model"]["version"] == "fake-1"
        forward = client.post("/forward", json={"appid": GAME}, headers=headers)
        assert forward.json()["model_version"] == "fake-1"
    with start() as client:  # the choice survives a restart
        assert client.get("/health").json()["model"] == "fake-1"


def test_stats(client: TestClient, headers: dict[str, str]) -> None:
    client.get("/info")
    client.get("/info")
    client.get("/health")
    client.post("/forward", json={}, headers=headers)  # 422
    client.get("/no-such-route")
    stats = client.get("/stats").json()
    routes = {(r["route"], r["method"]): r for r in stats["routes"]}
    assert routes[("/info", "GET")]["calls"] == 2
    assert routes[("/forward", "POST")]["client_errors"] == 1.0
    assert routes[("<unmatched>", "GET")]["calls"] == 1
    assert ("/health", "GET") not in routes
    info = routes[("/info", "GET")]
    assert info["p99_ms"] >= info["p90_ms"] >= info["p50_ms"] >= 0
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    assert client.get("/stats", params={"since": future}).json() == {
        "since": future.replace("+00:00", "Z"),
        "calls": 0,
        "routes": [],
    }


def test_openapi_documents_roles(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {"401", "403"} <= set(paths["/history"]["delete"]["responses"])
    assert {"401", "403", "409"} <= set(paths["/auth/users"]["post"]["responses"])
