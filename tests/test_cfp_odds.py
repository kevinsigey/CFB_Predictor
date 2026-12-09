from pathlib import Path

from cfb_predictor.playoffs.cfp import build_cfp_odds, load_bracket

REAL = Path(__file__).resolve().parents[1] / "data" / "playoffs" / "cfp_2026.json"


def bracket():
    import json
    return load_bracket(REAL, set(json.loads(REAL.read_text())["seeds"]))


def build(predict=lambda h, a, d: 0.6, market_game=lambda h, a, d: None, market_title=None):
    return build_cfp_odds(bracket(), predict, market_game, market_title or {}, n_sims=20_000)


def game(out, gid):
    return next(g for g in out["games"] if g["id"] == gid)


def test_neutral_averages_orientations():
    b = bracket()
    b["games"][0]["winner"] = "BYU"  # QF-Peach becomes Georgia v BYU, both known
    out = build_cfp_odds(b, lambda h, a, d: 0.6, lambda *_: None, {}, n_sims=20_000)
    g = game(out, "QF-Peach")
    assert g["p_a_raw_a_home"] == 0.6 and abs(g["p_a_raw_b_home"] - 0.4) < 1e-12  # a away: 1 - P(b home)
    assert abs(g["p_a"] - 0.5) < 1e-12


def test_campus_game_uses_home_orientation_only():
    g = game(build(), "R1-8v9")
    assert g["p_a"] == 0.6 and g["p_a_raw_a_home"] == 0.6 and g["p_a_raw_b_home"] is None


def test_unknown_matchup_has_no_game_probabilities():
    g = game(build(), "SF-Orange")
    assert g["p_a"] is None and g["market_p_a"] is None


def test_missing_market_is_none():
    out = build(market_game=lambda h, a, d: 0.55 if h == "Texas" else None, market_title={"Georgia": 0.3})
    assert game(out, "R1-5v12")["market_p_a"] == 0.55
    assert game(out, "R1-8v9")["market_p_a"] is None
    by_team = {t["team"]: t for t in out["teams"]}
    assert by_team["Georgia"]["market_champion"] == 0.3 and by_team["Utah"]["market_champion"] is None


def test_teams_sorted_and_sum_to_one():
    out = build(predict=lambda h, a, d: 0.7)
    champs = [t["champion"] for t in out["teams"]]
    assert champs == sorted(champs, reverse=True) and abs(sum(champs) - 1) < 1e-9
    assert len(out["teams"]) == 12 and out["teams"][0]["seed"] in range(1, 13)
    assert set(out) >= {"season", "rounds", "n_sims", "teams", "games"}


def test_fixed_result_removes_loser():
    b = bracket()
    b["games"][0]["winner"] = "Indiana"
    out = build_cfp_odds(b, lambda h, a, d: 0.6, lambda *_: None, {}, n_sims=20_000)
    by_team = {t["team"]: t for t in out["teams"]}
    assert by_team["BYU"]["champion"] == 0 and by_team["Indiana"]["reach"]["2"] == 1
