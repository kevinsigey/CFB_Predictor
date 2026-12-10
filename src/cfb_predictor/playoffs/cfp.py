"""cfp.py — the College Football Playoff on top of the bracket engine.

The field is a hand-entered file (data/playoffs/cfp_<season>.json) transcribed from the official announcement:
the committee picks it, so there is nothing to predict about who is in. Results are entered by setting a game's
`winner` after it is played. The loader refuses anything it can't trust, above all a team name CFBD doesn't know:
the feature builder zero-fills an unknown team, which would silently turn its games into near coin flips.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .bracket import simulate_bracket

SITES = ("a_home", "b_home", "neutral")


def load_bracket(path: Path, fbs_teams: set[str]) -> dict:
    data = json.loads(Path(path).read_text())
    games = sorted(data["games"], key=lambda g: g["round"])
    possible: dict[str, set[str]] = {}  # game id -> teams that can come out of it
    round_of = {g["id"]: g["round"] for g in games}
    if len(round_of) != len(games):
        raise ValueError("duplicate game id in bracket file")

    def side(value: str, game: dict) -> set[str]:
        if value.startswith("W:"):
            ref = value[2:]
            if ref not in possible or round_of[ref] >= game["round"]:
                raise ValueError(f"game {game['id']}: {value} must refer to a game in an earlier round ({ref})")
            return possible[ref]
        if value not in fbs_teams:
            raise ValueError(f"game {game['id']}: team {value!r} is not a CFBD FBS team name")
        return {value}

    for g in games:
        if g["site"] not in SITES:
            raise ValueError(f"game {g['id']}: site {g['site']!r} not one of {SITES}")
        participants = side(g["a"], g) | side(g["b"], g)
        if g.get("winner"):
            if any(len(side(v, g)) > 1 for v in (g["a"], g["b"])):
                raise ValueError(f"game {g['id']}: winner {g['winner']!r} entered while an earlier game is undecided")
            if g["winner"] not in participants:
                raise ValueError(f"game {g['id']}: winner {g['winner']!r} cannot play in this game")
        possible[g["id"]] = {g["winner"]} if g.get("winner") else participants
    for team in data["seeds"]:
        if team not in fbs_teams:
            raise ValueError(f"seed list: team {team!r} is not a CFBD FBS team name")
    in_games = {v for g in games for v in (g["a"], g["b"]) if not v.startswith("W:")}
    if in_games != set(data["seeds"]):
        raise ValueError(f"seeds and games disagree: {sorted(in_games ^ set(data['seeds']))}")
    return {**data, "games": games}


def build_cfp_odds(
    bracket: dict,
    predict_home: Callable[[str, str, str, str | None, str | None], float],
    market_game: Callable[[str, str, str], float | None],
    market_title: dict[str, float],
    n_sims: int = 100_000,
) -> dict:
    """Round-by-round and title odds for every team, plus per-game probabilities where both teams are known.

    `predict_home(home, away, date, home_prev, away_prev)` is the unchanged game model's P(home wins); `*_prev` is the
    date of the team's previous bracket game (None in its first playoff game: loaded history decides its rest, which
    covers byes). A neutral site averages both orientations, which cancels the model's home edge without touching
    the model; both raw values are kept.
    """
    cache: dict[tuple, float] = {}
    by_id = {g["id"]: g for g in bracket["games"]}

    def feeders(value: str) -> set[str]:
        if not value.startswith("W:"):
            return {value}
        g = by_id[value[2:]]
        return feeders(g["a"]) | feeders(g["b"])

    prev: dict[tuple[str, str], str] = {}  # (team, game date) -> date of the bracket game it came from
    for g in bracket["games"]:
        for side in (g["a"], g["b"]):
            if side.startswith("W:"):
                for team in feeders(side):
                    prev[(team, g["date"])] = by_id[side[2:]]["date"]

    def home_p(home: str, away: str, date: str) -> float:
        key = (home, away, date)
        if key not in cache:
            cache[key] = float(predict_home(home, away, date, prev.get((home, date)), prev.get((away, date))))
        return cache[key]

    def raw(a: str, b: str, site: str, date: str) -> tuple[float | None, float | None]:
        a_home = home_p(a, b, date) if site in ("a_home", "neutral") else None
        b_home = 1 - home_p(b, a, date) if site in ("b_home", "neutral") else None
        return a_home, b_home

    def p_win(a: str, b: str, site: str, date: str) -> float:
        vals = [v for v in raw(a, b, site, date) if v is not None]
        return sum(vals) / len(vals)

    sims = simulate_bracket(bracket["games"], p_win, n_sims=n_sims)

    decided: dict[str, str] = {}

    def known(value: str) -> str | None:
        return decided.get(value[2:]) if value.startswith("W:") else value

    games = []
    for g in bracket["games"]:
        a, b = known(g["a"]), known(g["b"])
        row = {k: g.get(k) for k in ("id", "round", "date", "site", "bowl", "winner")}
        row.update(a=a or g["a"], b=b or g["b"], p_a_raw_a_home=None, p_a_raw_b_home=None, p_a=None, market_p_a=None)
        if a and b:
            row["p_a_raw_a_home"], row["p_a_raw_b_home"] = raw(a, b, g["site"], g["date"])
            row["p_a"] = p_win(a, b, g["site"], g["date"])
            market = market_game(a, b, g["date"])
            row["market_p_a"] = None if market is None else float(market)
        if g.get("winner"):
            decided[g["id"]] = g["winner"]
        games.append(row)

    teams = [
        {
            "team": team,
            "seed": bracket["seeds"].get(team),
            "reach": {str(r): p for r, p in odds["reach"].items()},
            "champion": odds["champion"],
            "market_champion": market_title.get(team),
        }
        for team, odds in sims.items()
    ]
    teams.sort(key=lambda t: (-t["champion"], t["seed"] or 99))
    return {
        "sport": "cfb",
        "season": bracket["season"],
        "source": bracket.get("source"),
        "rounds": bracket.get("rounds", {}),
        "n_sims": n_sims,
        "teams": teams,
        "games": games,
    }
