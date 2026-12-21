from fastapi import FastAPI
from fastapi.testclient import TestClient

from website.backend.app.routes_players import router


def test_comparison_matches_the_existing_snapshot_and_keeps_player_order():
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        result = client.get("/api/players/compare", params={
            "left": "bukayo saka", "right": "Cole Palmer",
        })
        assert result.status_code == 200
        payload = result.json()
        assert payload["season"] == "2024/25"
        assert [row["player"] for row in payload["players"]] == ["Bukayo Saka", "Cole Palmer"]
        assert payload["players"][0] == client.get("/api/players/Bukayo Saka").json()
        assert payload["players"][1]["stats"]["Assists"] == 8


def test_comparison_rejects_partial_names_and_duplicate_players():
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        result = client.get("/api/players/compare", params={"left": "Onana", "right": "Cole Palmer"})
        assert result.status_code == 404
        result = client.get("/api/players/compare", params={"left": "Cole Palmer", "right": " cole palmer "})
        assert result.status_code == 422
