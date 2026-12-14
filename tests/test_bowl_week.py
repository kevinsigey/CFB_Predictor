import pandas as pd

from cfb_predictor.data import games


def test_bowls_get_their_own_week_after_the_regular_season():
    df = pd.DataFrame({
        "season": [2026, 2026, 2026, 2026],
        "week": [1, 14, 15, 1],
        "gameday": pd.to_datetime(
            ["2026-08-29T16:00Z", "2026-12-05T20:00Z", "2026-12-12T20:00Z", "2026-12-31T17:00Z"]
        ),
    })
    out = games._number_bowl_week(df)
    assert out["week"].tolist() == [1, 14, 15, 16]
