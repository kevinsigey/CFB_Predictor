import pandas as pd

from cfb_predictor import public_snapshot
from cfb_predictor.data import games as games_data


def test_a_reused_week_is_rebuilt_when_its_games_moved(monkeypatch):
    monkeypatch.setattr(games_data, "fetch_week_games", lambda season, week: pd.DataFrame({"game_id": ["a", "b"]}))
    assert public_snapshot._games_moved(2026, 1, {"games": [{"game_id": "a"}, {"game_id": "b"}, {"game_id": "bowl"}]})
    assert not public_snapshot._games_moved(2026, 1, {"games": [{"game_id": "a"}, {"game_id": "b"}]})


def test_an_unreadable_schedule_keeps_the_copy(monkeypatch):
    def boom(season, week):
        raise RuntimeError("no schedule")

    monkeypatch.setattr(games_data, "fetch_week_games", boom)
    assert not public_snapshot._games_moved(2026, 1, {"games": [{"game_id": "x"}]})
