from fastapi.testclient import TestClient

from cfb_predictor import public_snapshot as ps
from cfb_predictor.api import routes
from cfb_predictor.api.main import app

PAYLOAD = {"sport": "cfb", "season": 2026, "teams": [{"team": "Georgia"}], "games": []}


def test_playoffs_route_serves_snapshot(monkeypatch):
    monkeypatch.setattr(routes, "PUBLIC_MODE", True)
    monkeypatch.setattr(routes, "_public_snapshot", lambda: {"season": 2026, "playoffs": PAYLOAD})
    monkeypatch.setattr(routes, "_get_playoffs_live", lambda s: (_ for _ in ()).throw(AssertionError("live")))
    r = TestClient(app).get("/api/playoffs?season=2026")
    assert r.status_code == 200 and r.json() == PAYLOAD


def test_playoffs_route_404_without_bracket(monkeypatch):
    monkeypatch.setattr(routes, "PUBLIC_MODE", False)
    r = TestClient(app).get("/api/playoffs?season=1999")
    assert r.status_code == 404


def test_snapshot_keeps_previous_playoffs_on_failure(monkeypatch):
    def boom(season):
        raise RuntimeError("cfbd down")

    monkeypatch.setattr(ps.routes, "_get_playoffs_live", boom)
    previous = {"season": 2026, "playoffs": PAYLOAD}
    assert ps._build_playoffs(2026, previous, stale_previous=False) == PAYLOAD
    assert ps._build_playoffs(2026, previous, stale_previous=True) is None
    assert ps._build_playoffs(2026, {"season": 2025, "playoffs": PAYLOAD}, stale_previous=False) is None


def test_snapshot_drops_playoffs_when_no_bracket(monkeypatch):
    from fastapi import HTTPException

    def none(season):
        raise HTTPException(status_code=404, detail="no bracket")

    monkeypatch.setattr(ps.routes, "_get_playoffs_live", none)
    assert ps._build_playoffs(2026, {"season": 2026, "playoffs": PAYLOAD}, stale_previous=False) is None


def test_public_mode_without_snapshot_payload_is_503_not_live(monkeypatch):
    monkeypatch.setattr(routes, "PUBLIC_MODE", True)
    monkeypatch.setattr(routes, "_public_snapshot", lambda: {"season": 2026})
    monkeypatch.setattr(routes, "_get_playoffs_live", lambda s: (_ for _ in ()).throw(AssertionError("live")))
    assert TestClient(app).get("/api/playoffs?season=2026").status_code == 503


def test_rest_override_reaches_the_model(monkeypatch):
    import pandas as pd
    from cfb_predictor.api import routes

    row = pd.Series({"rating_diff": 0.0, "home_rest_days": 27.0, "away_rest_days": 20.0})
    monkeypatch.setattr(routes.feature_build, "build_features_for_game", lambda *a, **k: row.copy())
    got = {}
    monkeypatch.setattr(routes.game_outcome, "predict_margin_elo", lambda p, d, hr, ar: got.update(h=hr, a=ar) or 0.0)
    models = {"chosen_candidate": "elo", "feature_cols": [], "sigma": 12.0, "total_sigma": 10.0, "total_model": type("M", (), {"predict": lambda self, X: [50.0]})()}
    routes._predict_game_from_models(models, "Georgia", "BYU", pd.DataFrame(), gameday="2027-01-01", rest_days=(None, 14))
    assert got == {"h": 27.0, "a": 14}  # None keeps the history-based value
