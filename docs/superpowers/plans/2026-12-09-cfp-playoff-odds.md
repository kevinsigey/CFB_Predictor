# CFP Playoff Odds Implementation Plan (plan 1 of 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Before the CFP first round (Dec 19), show each CFP team's chance to reach each round and to win the title, using the current CFB model unchanged, with Kalshi prices alongside.

**Architecture:** A pure Monte Carlo bracket engine (`playoffs/bracket.py`), which plan 3 copies to NFL_Predictor. A hand-entered 2026 bracket file. A CFP builder that wires the existing `_predict_game_from_models` in as `p_win` (neutral sites average both orientations). Output goes into the existing public snapshot and a new `GET /playoffs` route. A Playoffs tab in Sports_Predictor reads it.

**Tech Stack:** Python 3.11+, numpy, FastAPI, pytest (CFB_Predictor); React 19, TypeScript, Tailwind 4, vitest (Sports_Predictor).

**Spec:** `docs/superpowers/specs/2026-12-09-playoffs-predictor-design.md` (sections 1-3, 7, 8).

**Scope:** This plan is the deadline piece. Plan 2 (preregistration, postseason data and the walk-forward evaluation of the season-only and blend candidates) and plan 3 (NFL season simulation, tiebreakers, `reseed=True` in the engine, NFL `/playoffs`) are written after this ships.

## Global Constraints

- The current production CFB model is used unchanged. This is display only, so no model-change gate applies. No new model or feature code.
- Raw model output is stored beside derived output: per game, both orientations' raw P plus the neutral-averaged P.
- A missing figure is `None` in the API and "—" in the UI, never 0. The payload carries `generated_at`; the UI shows it.
- Hub design rules: the default view fits 1440×900; lists show at most 5 rows plus "Show all"; aggregate first (title odds on top); no horizontal scroll at 375px; about 60 words of visible prose at most.
- Engine: 100,000 sims, `seed=0`, deterministic.
- Work in `/Users/sigey/Documents/Projects.nosync/_wt/` worktrees off `origin/main` (CFB: `_wt/cfp-odds`, frontend: `_wt/sp-playoffs`). Never merge Kevin-gated PRs.
- CFBD quota is 1,000 calls a month: no new CFBD calls per request. Everything runs in the snapshot job.

## Review Focus

1. **Team name mismatch:** a bracket team spelled differently from CFBD (e.g. "Miami" vs "Miami (FL)") silently gets an all-zero feature row (`fillna(0)`) and a near-coin-flip P. Expected: the loader rejects any team not in the season's FBS team set. Test in Task 2.
2. **Entering a result:** a `winner` set on a game. Expected: downstream rounds use it, and a winner that isn't one of that game's possible teams is rejected. Tests in Tasks 1 and 2.
3. **Snapshot step failure:** expected: last run's `playoffs` payload is kept, never blanked. Test in Task 3.
4. **No Kalshi market for a game or team:** expected `None` and "—", not 0. Tests in Tasks 3 and 5.
5. **NFL tab before the NFL endpoint exists:** `/playoffs` returns 404 on NFL. Expected: a one-line "NFL bracket arrives in January" state, not an error. Test in Task 5.

---

### Task 1: Bracket engine

**Files:**
- Create: `src/cfb_predictor/playoffs/__init__.py` (empty), `src/cfb_predictor/playoffs/bracket.py`
- Test: `tests/test_bracket.py`

**Interfaces:**
- Produces:
  - `Game = TypedDict("Game", {"id": str, "round": int, "a": str, "b": str, "site": Literal["a_home","b_home","neutral"], "date": str, "winner": str | None})`. `a` and `b` are team names or `"W:<game id>"` (the winner of an earlier game).
  - `simulate_bracket(games: list[Game], p_win: Callable[[str, str, str, str], float], n_sims: int = 100_000, seed: int = 0) -> dict[str, dict]`. `p_win(a, b, site, date)` is P(a beats b). Returns `{team: {"reach": {round: prob}, "champion": prob}}`, where "reach round r" means playing in a round-r game. The champion is the winner of the highest-round game.
  - `p_win` is called once per distinct `(a, b, site, date)` (cache inside).

- [ ] **Step 1: Write the failing tests**

```python
def four_team():  # SF1 A v B, SF2 C v D, final neutral
    return [
        {"id": "SF1", "round": 1, "a": "A", "b": "B", "site": "neutral", "date": "2026-12-31", "winner": None},
        {"id": "SF2", "round": 1, "a": "C", "b": "D", "site": "neutral", "date": "2026-12-31", "winner": None},
        {"id": "F", "round": 2, "a": "W:SF1", "b": "W:SF2", "site": "neutral", "date": "2027-01-19", "winner": None},
    ]
P = {("A","B"): .7, ("C","D"): .6, ("A","C"): .55, ("A","D"): .65, ("B","C"): .4, ("B","D"): .5}
def pw(a, b, site, date): return P[(a, b)] if (a, b) in P else 1 - P[(b, a)]

def test_two_team_returns_p():
    g = [{"id": "F", "round": 1, "a": "A", "b": "B", "site": "neutral", "date": "d", "winner": None}]
    out = simulate_bracket(g, lambda *_: 0.7)
    assert abs(out["A"]["champion"] - 0.7) < 0.005

def test_four_team_matches_exact():
    out = simulate_bracket(four_team(), pw)
    exact_A = .7 * (.6 * .55 + .4 * .65)
    assert abs(out["A"]["champion"] - exact_A) < 0.005
    assert abs(sum(t["champion"] for t in out.values()) - 1) < 1e-9
    assert abs(sum(t["reach"][2] for t in out.values()) - 2) < 1e-9

def test_fixed_winner_is_respected():
    g = four_team(); g[0]["winner"] = "B"
    out = simulate_bracket(g, pw)
    assert out["A"]["reach"][2] == 0 and out["B"]["reach"][2] == 1

def test_deterministic_and_cached():
    calls = []
    def counting(*args): calls.append(args); return pw(*args)
    a = simulate_bracket(four_team(), counting); b = simulate_bracket(four_team(), pw)
    assert a == b and len(calls) == len(set(calls))
```

- [ ] **Step 2:** Run `pytest tests/test_bracket.py -v`. Expected: FAIL (module not found).
- [ ] **Step 3: Implement `simulate_bracket`.** Process games in round order. Keep a `(n_sims,)` array of winner indices per game; resolve `W:` references from earlier games' arrays. For each distinct (a, b) pair present, draw `rng.random(n) < p`. Use `numpy.random.default_rng(seed)`. A fixed `winner` overrides the draw for every sim.
- [ ] **Step 4:** Run `pytest tests/test_bracket.py -v`. Expected: 4 passed.
- [ ] **Step 5: Commit** `feat(playoffs): Monte Carlo bracket engine`.

### Task 2: 2026 CFP bracket file and loader

**Files:**
- Create: `data/playoffs/cfp_2026.json`, `src/cfb_predictor/playoffs/cfp.py`
- Test: `tests/test_cfp_bracket.py`

**Interfaces:**
- Consumes: `Game` (Task 1).
- Produces: `load_bracket(path: Path, fbs_teams: set[str]) -> dict` returning `{"season": int, "seeds": {team: int}, "games": list[Game]}`. It raises `ValueError` naming the problem on: a team not in `fbs_teams`; a `W:` reference to an unknown or later-round game; a `site` not in the three allowed values; a `winner` that isn't a possible participant (a literal team, or a team that can come out of the referenced game).

- [ ] **Step 1: Write the bracket file** from the official announcement (collegefootballplayoff.com), cross-checked against CFBD's postseason games or the final CFP rankings. Format: 12 seeds; first round as 4 games (5v12, 6v11, 7v10, 8v9), each `site: "a_home"` with `a` the higher seed; quarterfinals with the bye seed (1-4) as `a` vs `W:R1-x`, `neutral`, with the bowl and date; semifinals and final `neutral`. Use the bracket pairings exactly as announced, not computed from seeds. Use CFBD team spellings (check them against `games.fetch_fbs_teams(2026)`). All `winner: null`. List the source URL in a `"source"` key.
- [ ] **Step 2: Write failing tests:** `test_real_file_loads` (loads `cfp_2026.json` with a fixture FBS set built from its own teams: 12 seeds, 11 games, rounds 1-4); `test_unknown_team_rejected` ("Miami" not in the set → `ValueError` containing "Miami"); `test_bad_reference_rejected`; `test_bad_winner_rejected` (winner "Z" on R1 → `ValueError`).
- [ ] **Step 3:** Run `pytest tests/test_cfp_bracket.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement `load_bracket`.**
- [ ] **Step 5:** Run the tests. Expected: 4 passed. **Then show Kevin the 12 seeds and pairings before Task 3 is merged.** The file is hand transcription and the one input no test can check against reality.
- [ ] **Step 6: Commit** `feat(playoffs): 2026 CFP bracket and loader`.

### Task 3: CFP odds payload, snapshot step, `/playoffs` route

**Files:**
- Modify: `src/cfb_predictor/playoffs/cfp.py`; `src/cfb_predictor/api/routes.py` (new route next to `get_standings`, about line 904); `src/cfb_predictor/public_snapshot.py` (new step after power rankings, about line 342; add `"playoffs"` to the returned dict, about line 372)
- Test: `tests/test_cfp_odds.py`, plus one case in `tests/test_api_routes.py`

**Interfaces:**
- Consumes: `simulate_bracket` and `load_bracket`; `routes._predict_game_from_models(models, home, away, history, gameday=...)["home_win_prob"]`; `routes._load_models_cached()`, `routes._load_game_history(season)`, `games.fetch_fbs_teams(season)`; `kalshi_lines.game_win_probability(home, away, kickoff_utc) -> float | None`; `championship_prices()` (Task 4).
- Produces:
  - `build_cfp_odds(bracket: dict, predict_home: Callable[[str, str, str], float], market_game: Callable[[str, str, str], float | None], market_title: dict[str, float]) -> dict`, where `predict_home(home, away, date)` is P(home wins).
  - Returned payload, served verbatim:

```
{"sport": "cfb", "season": 2026, "generated_at": iso, "model_version": str, "n_sims": 100000,
 "rounds": {"1": "First round", "2": "Quarterfinals", "3": "Semifinals", "4": "Final"},
 "teams": [{"team", "seed", "reach": {"1".."4": p}, "champion": p, "market_champion": p|None}],   # sorted by champion desc
 "games": [{"id", "round", "date", "site", "a", "b", "winner",
            "p_a_raw_a_home": p|None, "p_a_raw_b_home": p|None, "p_a": p|None, "market_p_a": p|None}]}
```

  `p_*` fields are filled only when both teams are known (round 1, or after results). Otherwise they are `None`.
- `routes._get_playoffs_live(season: int) -> dict` builds the payload. `GET /playoffs?season=` returns `snap["playoffs"]` in `PUBLIC_MODE` when the season matches, else the live build. It returns 404 when there's no bracket file for the season.

- [ ] **Step 1: Write failing tests** in `tests/test_cfp_odds.py`, using a fake `predict_home` (no model):
  - `test_neutral_averages_orientations`: with `predict_home = lambda h, a, d: 0.6`, a neutral game gives `p_a == 0.5` (0.6 and 1 − 0.6 cancel) and stores both raw values.
  - `test_campus_game_uses_home_orientation_only`: `a_home` gives `p_a == 0.6` and `p_a_raw_b_home is None`.
  - `test_missing_market_is_none`: `market_game` returns None, so `market_p_a is None`; a team missing from `market_title` gets `market_champion is None`.
  - `test_teams_sorted_and_sum_to_one`.
- [ ] **Step 2:** Run `pytest tests/test_cfp_odds.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `build_cfp_odds`.** The `p_win` passed to the engine maps `site`: `a_home` → `predict_home(a, b, date)`; `b_home` → `1 − predict_home(b, a, date)`; `neutral` → the mean of those two. Passing `date` as `gameday` lets the existing rest-day features see byes.
- [ ] **Step 4:** Run the tests. Expected: 4 passed.
- [ ] **Step 5: Add the snapshot step and route.** The snapshot step follows the standings pattern exactly: `try: routes._get_playoffs_live(season)`, and on exception print, then keep `previous["playoffs"]` when the previous snapshot is the same season. Add the tests `test_snapshot_keeps_previous_playoffs_on_failure` (monkeypatch `_get_playoffs_live` to raise) and `test_playoffs_route_serves_snapshot` (in `test_api_routes.py`, PUBLIC_MODE snapshot fixture).
- [ ] **Step 6:** Run `pytest tests/test_cfp_odds.py tests/test_api_routes.py tests/test_bracket.py tests/test_cfp_bracket.py -v`, then the full `pytest -q`. Expected: all pass, with no new failures against `origin/main`.
- [ ] **Step 7: Smoke-run against the real model** without CFBD-heavy steps: `python -c "from cfb_predictor.api import routes; import json; print(json.dumps(routes._get_playoffs_live(2026)['teams'][:5], indent=1))"`. Expected: 5 teams; champion probabilities between 0 and 1 (all 12 sum to 1); no team at exactly 0.5 across all its games (that would be the all-zero-features symptom).
- [ ] **Step 8: Commit** `feat(playoffs): CFP odds in snapshot and /playoffs`.

### Task 4: Kalshi championship prices

**Files:**
- Modify: `src/cfb_predictor/data/kalshi_lines.py`
- Test: `tests/test_kalshi_lines.py`

**Interfaces:**
- Produces: `championship_prices(session=None) -> dict[str, float]`, mapping CFBD team name to mid price for the open CFP-champion series. Returns `{}` on any fetch error (fail-open; logged).
- The game-level CFP markets are already collected by the `KXNCAAFGAME` series. `game_win_probability` covers them, so nothing new is needed there.

- [ ] **Step 1:** Find the CFP champion series ticker with `GET {BASE_URL}/series?category=Sports`, unauthenticated. Record it as `CHAMPION_SERIES` with a comment giving the date checked.
- [ ] **Step 2: Write failing tests** with a recorded fixture market list: `test_championship_prices_maps_names` (Kalshi title → CFBD name via the existing `_norm`, with mid from `_mid`); `test_championship_prices_failopen` (session raises → `{}`).
- [ ] **Step 3:** Run them. Expected: FAIL. **Step 4:** Implement. **Step 5:** Run. Expected: PASS.
- [ ] **Step 6:** Wire it into `_get_playoffs_live`, then commit `feat(playoffs): Kalshi CFP champion prices`.
- [ ] **Step 7: Push and open the CFB PR** (Tasks 1-4). Run the repo's review gate (CodeRabbit via `gm2.sh` where set up). Merge when green per the reviewer-may-self-merge rule, unless flagged.

### Task 5: Playoffs tab (Sports_Predictor)

**Files:**
- Modify: `src/types.ts` (add `PlayoffOdds`, mirroring the Task 3 payload), `src/api/client.ts` (add `playoffs: (season) => getOrNull<PlayoffOdds>(\`/playoffs?season=${season}\`)` near `standings`, line 134, and add it to the `SportApi` type), `src/App.tsx` (add `"playoffs"` to `Tab`, `TABS` and `PANEL`, after Standings)
- Create: `src/pages/PlayoffsPage.tsx`
- Test: `src/pages/PlayoffsPage.test.tsx`

**Interfaces:**
- Consumes: the Task 3 payload; `useSport()` for `api` and `sport`; `TeamLogo`/`TeamName` components.

Layout (spec section 8):

```
Title odds  [as of <generated_at>]      top 5 teams by champion %, logo + %, Kalshi % or "—"   [Show all]
Rounds      4 compact columns (First round · QF · SF · Final), each row: seed, team, P(reach) ▸
            ▸ expands in place: P per round, opponent and game P, market P or "—"
Note        "Playoff samples are small; one season can't show accuracy."
```

- [ ] **Step 1: Write failing tests** (fixture payload):
  - `renders title odds top 5 with Show all` (6th team hidden until clicked);
  - `missing market shows dash`;
  - `null payload shows January note` (api returns null → text "NFL bracket arrives in January" when sport is nfl, "No bracket yet" otherwise);
  - `row expands to per-round odds`.
- [ ] **Step 2:** Run `npm test -- PlayoffsPage`. Expected: FAIL.
- [ ] **Step 3: Implement `PlayoffsPage`.** Percentages are rounded to whole numbers. Below 1% shows "<1%". At 375px the four round columns stack into one.
- [ ] **Step 4:** Run `npm test && npm run build && npm run lint`. Expected: all pass.
- [ ] **Step 5: Check in the browser preview** against the live or deployed CFB API. Take screenshots at 1440×900 (no scroll past one screen) and 375px (no horizontal scroll). Paste the design-rules checklist with the screenshots into the PR body.
- [ ] **Step 6: Commit, push, open the PR** `feat: Playoffs tab (CFP odds)`, and merge when green.

### Task 6: Go live and verify the chain (by Dec 18)

- [ ] **Step 1:** Trigger `refresh-public-snapshot.yml` with workflow_dispatch: `gh workflow run refresh-public-snapshot.yml -R Kevocado/CFB_Predictor`. Wait for it with `gh run watch`.
- [ ] **Step 2:** Confirm the snapshot commit contains `playoffs`: `git show origin/main:data/public_snapshot.json | python -c "import json,sys; p=json.load(sys.stdin)['playoffs']; print(len(p['teams']), p['generated_at'])"`. Expected: `12 <today>`.
- [ ] **Step 3:** Curl the live API's `/playoffs` (production CFB base URL) and get 12 teams back. Open the live Playoffs tab and screenshot it.
- [ ] **Step 4: Results after each round.** Set `winner` in `cfp_2026.json` in a small PR, then rerun Step 1. Document this in the PR body and the README's ops section (one paragraph).
