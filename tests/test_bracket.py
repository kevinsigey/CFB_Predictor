from cfb_predictor.playoffs.bracket import simulate_bracket


def four_team():  # SF1 A v B, SF2 C v D, final neutral
    return [
        {"id": "SF1", "round": 1, "a": "A", "b": "B", "site": "neutral", "date": "2026-12-31", "winner": None},
        {"id": "SF2", "round": 1, "a": "C", "b": "D", "site": "neutral", "date": "2026-12-31", "winner": None},
        {"id": "F", "round": 2, "a": "W:SF1", "b": "W:SF2", "site": "neutral", "date": "2027-01-19", "winner": None},
    ]


P = {("A", "B"): .7, ("C", "D"): .6, ("A", "C"): .55, ("A", "D"): .65, ("B", "C"): .4, ("B", "D"): .5}


def pw(a, b, site, date):
    return P[(a, b)] if (a, b) in P else 1 - P[(b, a)]


def test_two_team_returns_p():
    g = [{"id": "F", "round": 1, "a": "A", "b": "B", "site": "neutral", "date": "d", "winner": None}]
    out = simulate_bracket(g, lambda *_: 0.7)
    assert abs(out["A"]["champion"] - 0.7) < 0.005


def test_four_team_matches_exact():
    out = simulate_bracket(four_team(), pw)
    exact_a = .7 * (.6 * .55 + .4 * .65)
    assert abs(out["A"]["champion"] - exact_a) < 0.005
    assert abs(sum(t["champion"] for t in out.values()) - 1) < 1e-9
    assert abs(sum(t["reach"][2] for t in out.values()) - 2) < 1e-9


def test_fixed_winner_is_respected():
    g = four_team()
    g[0]["winner"] = "B"
    out = simulate_bracket(g, pw)
    assert out["A"]["reach"][2] == 0 and out["B"]["reach"][2] == 1


def test_bye_team_reaches_later_round_with_certainty():
    g = [
        {"id": "R1", "round": 1, "a": "B", "b": "C", "site": "a_home", "date": "d1", "winner": None},
        {"id": "QF", "round": 2, "a": "A", "b": "W:R1", "site": "neutral", "date": "d2", "winner": None},
    ]
    out = simulate_bracket(g, lambda *_: 0.5)
    assert out["A"]["reach"] == {1: 0.0, 2: 1.0}


def test_deterministic_and_cached():
    calls = []

    def counting(*args):
        calls.append(args)
        return pw(*args)

    a = simulate_bracket(four_team(), counting)
    b = simulate_bracket(four_team(), pw)
    assert a == b and len(calls) == len(set(calls))
