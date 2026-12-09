"""cfp.py — the College Football Playoff on top of the bracket engine.

The field is a hand-entered file (data/playoffs/cfp_<season>.json) transcribed from the official announcement:
the committee picks it, so there is nothing to predict about who is in. Results are entered by setting a game's
`winner` after it is played. The loader refuses anything it can't trust, above all a team name CFBD doesn't know:
the feature builder zero-fills an unknown team, which would silently turn its games into near coin flips.
"""

from __future__ import annotations

import json
from pathlib import Path

SITES = ("a_home", "b_home", "neutral")


def load_bracket(path: Path, fbs_teams: set[str]) -> dict:
    data = json.loads(Path(path).read_text())
    games = sorted(data["games"], key=lambda g: g["round"])
    possible: dict[str, set[str]] = {}  # game id -> teams that can come out of it

    def side(value: str, game: dict) -> set[str]:
        if value.startswith("W:"):
            ref = value[2:]
            if ref not in possible:
                raise ValueError(f"game {game['id']}: {value} refers to an unknown or later-round game {ref}")
            return possible[ref]
        if value not in fbs_teams:
            raise ValueError(f"game {game['id']}: team {value!r} is not a CFBD FBS team name")
        return {value}

    for g in games:
        if g["site"] not in SITES:
            raise ValueError(f"game {g['id']}: site {g['site']!r} not one of {SITES}")
        participants = side(g["a"], g) | side(g["b"], g)
        if g.get("winner") and g["winner"] not in participants:
            raise ValueError(f"game {g['id']}: winner {g['winner']!r} cannot play in this game")
        possible[g["id"]] = {g["winner"]} if g.get("winner") else participants
    for team in data["seeds"]:
        if team not in fbs_teams:
            raise ValueError(f"seed list: team {team!r} is not a CFBD FBS team name")
    return {**data, "games": games}
