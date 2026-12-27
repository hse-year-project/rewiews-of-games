from datetime import UTC, datetime, timedelta

import jwt
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.service.config import ServiceSettings
from tests.service.conftest import Start, login
from tests.service.fakes import GAME, GAME_2, LAST, OTHER_GAME, SECRET, TYPES, USER


def test_info(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "Steam review topics forecast" and body["docs"] == "/docs"
    assert body["model"]["version"] == "fake-2"
    assert body["model"]["metrics"]["r2_vs_naive"] == 0.3


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "database": True, "model": "fake-2"}


def test_forward(client: TestClient, headers: dict[str, str]) -> None:
    response = client.post("/forward", json={"appid": GAME}, headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["appid"] == GAME and body["model_version"] == "fake-2"
    assert body["forecast_week"] == "2026-11-09"
    assert [i["type"] for i in body["items"]] == TYPES
    assert [i["last_share"] for i in body["items"]] == LAST
    assert all(abs(i["change"] - 0.01) < 1e-9 for i in body["items"])
    assert client.get(f"/history/{body['id']}", headers=headers).json() == body

    subset = client.post(
        "/forward", json={"appid": GAME, "types": TYPES[1:]}, headers=headers
    ).json()
    assert [i["type"] for i in subset["items"]] == TYPES[1:]


def test_forward_validation_error(client: TestClient, headers: dict[str, str]) -> None:
    for body in (
        {},
        {"appid": "abc"},
        {"appid": -1},
        {"appid": GAME, "types": []},
        {"appid": GAME, "types": "Short praise"},
        {"appid": GAME, "extra": 1},
    ):
        response = client.post("/forward", json=body, headers=headers)
        assert response.status_code == 422, body


def test_forward_not_found(client: TestClient, headers: dict[str, str]) -> None:
    unknown = client.post("/forward", json={"appid": 999999999}, headers=headers)
    assert unknown.status_code == 404 and unknown.json()["code"] == "game_not_found"
    bad_type = client.post("/forward", json={"appid": GAME, "types": ["Nope"]}, headers=headers)
    assert bad_type.status_code == 404 and bad_type.json()["code"] == "type_not_found"
    other = client.post("/forward", json={"appid": OTHER_GAME}, headers=headers)
    assert other.status_code == 404 and other.json()["code"] == "game_not_found"
    assert client.get("/history/12345", headers=headers).status_code == 404


def test_token(client: TestClient) -> None:
    response = client.post("/auth/token", json={"username": USER, "password": "password-123"})
    assert response.status_code == 200
    body = response.json()
    claims = jwt.decode(body["access_token"], SECRET, algorithms=["HS256"])
    assert set(claims) == {"sub", "exp"} and claims["sub"] == "1"
    assert body["expires_in"] == 3600 and body["token_type"] == "bearer"
    wrong = client.post("/auth/token", json={"username": USER, "password": "wrong-password"})
    assert wrong.status_code == 401 and wrong.json()["code"] == "wrong_credentials"
    assert client.post("/auth/token", json={"username": USER}).status_code == 422


def test_protected_without_valid_token(client: TestClient) -> None:
    expired = jwt.encode(
        {"sub": "1", "exp": datetime.now(UTC) - timedelta(minutes=1)}, SECRET, algorithm="HS256"
    )
    foreign = jwt.encode(
        {"sub": "1", "exp": datetime.now(UTC) + timedelta(minutes=5)},
        "another-secret-another-secret-another",
        algorithm="HS256",
    )
    cases = {
        "not_authenticated": [{}, {"Authorization": "Basic abc"}],
        "invalid_token": [
            {"Authorization": "Bearer nonsense"},
            {"Authorization": f"Bearer {foreign}"},
        ],
        "token_expired": [{"Authorization": f"Bearer {expired}"}],
    }
    for code, header_sets in cases.items():
        for headers in header_sets:
            response = client.post("/forward", json={"appid": GAME}, headers=headers)
            assert response.status_code == 401, headers
            assert response.json()["code"] == code
            assert response.headers["WWW-Authenticate"] == "Bearer"
            assert client.get("/history", headers=headers).status_code == 401


def test_history_pages(client: TestClient, headers: dict[str, str]) -> None:
    ids = {GAME: [], GAME_2: []}
    for appid in (GAME, GAME_2, GAME, GAME, GAME_2, GAME):
        ids[appid].append(
            client.post("/forward", json={"appid": appid}, headers=headers).json()["id"]
        )

    def page(**params: int) -> dict:
        return client.get("/history", params=params, headers=headers).json()

    first, second, third = (page(appid=GAME, limit=2, offset=o) for o in (0, 2, 4))
    assert first["total"] == second["total"] == 4
    shown = [p["id"] for p in first["items"] + second["items"]]
    assert shown == sorted(ids[GAME], reverse=True)
    assert third["items"] == []
    assert page()["total"] == 6
    assert page(appid=OTHER_GAME) == {"total": 0, "limit": 20, "offset": 0, "items": []}

    for params in ({"limit": 0}, {"limit": -1}, {"offset": -1}, {"limit": 101}):
        assert client.get("/history", params=params, headers=headers).status_code == 422


def test_records_survive_restart(start: Start) -> None:
    with start() as client:
        prediction = client.post("/forward", json={"appid": GAME}, headers=login(client)).json()
    with start() as client:
        headers = login(client)
        assert client.get("/history", headers=headers).json()["items"] == [prediction]


def test_delete_history(start: Start) -> None:
    with start() as client:
        headers = login(client)
        for _ in range(3):
            client.post("/forward", json={"appid": GAME}, headers=headers)
        before = client.get("/history", headers=headers).json()

        for bad in ({}, {"Authorization": "Bearer nonsense"}):
            assert client.delete("/history", headers=bad).status_code == 401
        assert client.get("/history", headers=headers).json() == before

        assert client.delete("/history", headers=headers).json() == {"deleted": 3}
        assert client.get("/history", headers=headers).json()["total"] == 0

    with start() as client:
        assert client.get("/history", headers=login(client)).json()["total"] == 0


def test_password_follows_settings(start: Start, settings: ServiceSettings) -> None:
    with start():
        pass
    settings.api_password = SecretStr("new-password-456")
    with start() as client:
        login(client, password="new-password-456")
        response = client.post("/auth/token", json={"username": USER, "password": "password-123"})
        assert response.status_code == 401


def test_games(client: TestClient) -> None:
    games = client.get("/games").json()
    assert [g["appid"] for g in games] == [GAME_2, GAME]
    assert games[1] == {
        "appid": GAME,
        "name": "Counter-Strike 2",
        "forecast_week": "2026-11-09",
        "types": 3,
    }


def test_openapi_documents_auth(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    forward = spec["paths"]["/forward"]["post"]
    assert forward["security"] == [{"HTTPBearer": []}]
    assert {"200", "401", "404", "422", "503"} <= set(forward["responses"])
    assert "security" not in spec["paths"]["/info"]["get"]
    assert "change" in spec["components"]["schemas"]["TypeForecast"]["properties"]


def test_unknown_route(client: TestClient) -> None:
    response = client.get("/no-such-route")
    assert response.status_code == 404 and response.json()["code"] == "http_404"
