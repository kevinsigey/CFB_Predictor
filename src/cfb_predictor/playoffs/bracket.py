"""bracket.py — Monte Carlo playoff bracket engine.

Pure: no model, no I/O. The sport supplies the games and a `p_win(a, b, site, date)` function giving P(a beats b).
Each game's `a`/`b` is a team name or "W:<game id>" (the winner of an earlier game); a team with a bye simply first
appears in a later round. A game with `winner` set is fixed in every simulation (results entered as rounds finish).

Copied verbatim into NFL_Predictor (plan 3 adds reseeding there); keep the two files and their tests identical.
"""

from __future__ import annotations

from typing import Callable, Literal, TypedDict

import numpy as np


class Game(TypedDict):
    id: str
    round: int
    a: str
    b: str
    site: Literal["a_home", "b_home", "neutral"]
    date: str
    winner: str | None


PWin = Callable[[str, str, str, str], float]


def simulate_bracket(games: list[Game], p_win: PWin, n_sims: int = 100_000, seed: int = 0) -> dict[str, dict]:
    """{team: {"reach": {round: P(plays a game in that round)}, "champion": P(wins the last round's game)}}."""
    rng = np.random.default_rng(seed)
    ordered = sorted(games, key=lambda g: g["round"])
    rounds = sorted({g["round"] for g in ordered})
    teams: list[str] = []
    for g in ordered:
        for side in (g["a"], g["b"]):
            if not side.startswith("W:") and side not in teams:
                teams.append(side)
    index = {t: i for i, t in enumerate(teams)}
    reach = np.zeros((len(teams), len(rounds)))
    winners: dict[str, np.ndarray] = {}
    cache: dict[tuple, float] = {}

    def side_array(side: str) -> np.ndarray:
        return winners[side[2:]] if side.startswith("W:") else np.full(n_sims, index[side])

    for g in ordered:
        a, b = side_array(g["a"]), side_array(g["b"])
        r = rounds.index(g["round"])
        for arr in (a, b):
            reach[:, r] += np.bincount(arr, minlength=len(teams))
        if g.get("winner"):
            winner = index[g["winner"]]
            # ponytail: a fixed winner is trusted here; the loader validates it is a possible participant.
            winners[g["id"]] = np.full(n_sims, winner)
            continue
        p = np.empty(n_sims)
        pairs, inverse = np.unique(np.stack([a, b], axis=1), axis=0, return_inverse=True)
        for k, (ia, ib) in enumerate(pairs):
            key = (teams[ia], teams[ib], g["site"], g["date"])
            if key not in cache:
                cache[key] = float(p_win(*key))
            p[inverse.ravel() == k] = cache[key]
        winners[g["id"]] = np.where(rng.random(n_sims) < p, a, b)

    final = ordered[-1]
    champ = np.bincount(winners[final["id"]], minlength=len(teams)) / n_sims
    return {
        t: {"reach": {rd: float(reach[i, j] / n_sims) for j, rd in enumerate(rounds)}, "champion": float(champ[i])}
        for t, i in index.items()
    }
