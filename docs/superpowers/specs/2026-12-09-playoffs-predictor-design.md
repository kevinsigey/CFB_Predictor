# Playoffs predictor (CFP + NFL): design

Date: 2026-12-09. Agreed with Kevin in conversation. Covers CFB_Predictor (CFP) and NFL_Predictor (NFL); NFL_Predictor's specs folder links here.

## Intent

Kevin's request: "begin planning a playoffs predictor and starting with the predicted bracket and then a way to predict winners based on training on that season". Scope (Kevin, 2026-12-09): "start with the NFL and cfb playoffs as they are the soonest".

What success looks like:
1. Before the CFP first round (Dec 19-20), the site shows each CFP team's chance to reach each round and win the title.
2. Before the NFL playoffs (mid-January), the site shows each NFL team's seed probabilities, the most likely bracket, and round/title chances.
3. An honest, preregistered answer to "does a model trained on this season predict playoff games better than the current multi-season model?". It ships only if it passes the gate.

## Goals, non-goals, anti-goals

Goals: the two deliverables above; one bracket engine shared by both sports; a season-only rating candidate evaluated walk-forward; a paper comparison against Kalshi prices.

Non-goals: NBA (April; reuse the engine later); predicting the CFP committee's selection (the 2026 field is already announced); trading on any of this; new playoff-specific features that past data can't test.

Anti-goals (a failure even if it runs):
- A candidate model shipped on in-sample or single-season evidence.
- Claims about how good the playoff odds are drawn from one season's handful of games.
- Raw model output overwritten by a blended/corrected number.
- A long, scrolling bracket page (breaks the hub design rules).

## Constraints (binding)

- **Model-change gate:** walk-forward evaluation; a paired, game-clustered bootstrap CI that excludes zero in the candidate's favour; nothing else worse; raw output stored beside corrected. Otherwise docs only and the flag off.
- **Preregister** the evaluation (section 5) in a committed doc before computing any number.
- **Display-only pieces** (sections 2-4 using the *current* models unchanged) are not model changes and don't need the gate.
- **Small samples:** a season has 13 NFL playoff games (11 before 2020) and 11 CFP games (12-team era) or 3 (4-team era). Evaluation pools past seasons; the UI never presents one season's results as evidence.
- Worktrees in `/Users/sigey/Documents/Projects.nosync/_wt`. Don't touch Kevin-gated PRs (NBA #164/165/168/172).
- Frontend follows the hub design rules (`docs/DESIGN-RULES.md` in algo-trade-hub-prod): fits one 1440×900 screen, lists capped at 5 rows with "Show all", aggregate first, missing values show "—", works at 375px.

## Approaches considered

- **A. Small engine copied into each repo (chosen by Kevin).** One ~80-line module plus identical tests in both repos. No new dependency in two separately deployed services. Cost: two copies.
- B. Shared package in `predictor-hub/packages`. One copy, but packaging and deploy changes in two repos 10 days before the CFP.
- C. Exact enumeration instead of simulation. Clean for the CFP's fixed bracket, but NFL reseeding makes it awkward, so it would mean two engines. Rejected.

## Design

### 1. Bracket engine: `playoffs/bracket.py` (same file in both repos)

```
simulate_bracket(bracket, p_win, *, reseed: bool, n_sims=100_000, seed=0) -> dict[team, dict[round, prob]]
```

- `bracket`: ordered rounds. Each slot is a seeded team or the winner of an earlier slot. Byes are teams entering in a later round.
- `p_win(a, b, site) -> float`: P(a beats b), where `site` is `"a_home"`, `"b_home"` or `"neutral"`. The sport supplies who hosts each round.
- `reseed=True` (NFL): after each round, the highest surviving seed plays the lowest, per conference. `False` (CFP): fixed bracket.
- Returns P(reach round r) for every team and round, plus P(champion). The sims are vectorised with numpy. The fixed seed makes reruns identical.
- Cache `p_win` per (a, b, site) pair. There are at most about 14 teams, so it is a few hundred model calls.
- Tests (identical in both repos): a 2-team bracket returns p exactly; a 4-team fixed bracket matches hand-computed exact probabilities within MC error; reseeding sends the top seed to the lowest survivor; probabilities in each round sum to the number of slots.

### 2. Neutral sites, without changing the models

Neither game model has a neutral-site input. For `site="neutral"`, average both orientations: `p = (P(a home beats b) + 1 − P(b home beats a)) / 2`. This cancels the home edge to first order. It is a call-site convention, not a model change. The CFB and NFL feature builders already accept rest days, so pass the real rest for each playoff game (byes give the top seeds extra rest).

Sites:
- **CFP:** first round on the higher seed's campus; quarterfinals, semifinals and final neutral.
- **NFL:** the higher seed hosts through the conference championships; the Super Bowl is neutral.

### 3. CFP (CFB_Predictor), target live by Dec 18

- The 2026 field and bracket are a small hand-entered data file (`data/cfp_2026_bracket.json`: seeds, teams, first-round hosts, fixed quarterfinal bowl pairings, round dates, sites). My call: the builder transcribes it from the official CFP announcement (collegefootballplayoff.com) and cross-checks it against CFBD's postseason games or rankings. Hand entry beats parsing CFBD, which may not list future CFP games yet. Assume the 2025-26 12-team format (top 4 seeds get byes; seeds 5-12 play on campus) unless the announcement says otherwise.
- `p_win` comes from the current production CFB game model (margin → probability via `margin_to_probabilities`), with features built as of the latest completed week.
- Output is written into the public snapshot pipeline (`public_snapshot.py`) and served at a new `GET /playoffs` route. Refresh it with actual results: completed games are fixed and later rounds are resimulated. My call: no new job. The playoffs step runs inside the existing scheduled `refresh-public-snapshot.yml` workflow, which already commits `data/public_snapshot.json` for the deployment to pick up. Sports_Predictor reads it through the existing API, like the other pages. Deployment follows the repo's normal PR, tests and review path.
- Store per game: raw model P (both orientations), the neutral-averaged P, and the Kalshi price at snapshot time.

### 4. NFL seeding (NFL_Predictor), target live by early January

- **Season simulation:** for each sim, draw every remaining regular-season game from the current NFL model's P(home win). Ties are ignored, because they are under 0.5% of games (my call). Combine with actual results. 20,000 sims (my call: seeding needs fewer sims than the bracket).
- **Seeding per conference:** four division winners are seeds 1-4, ranked by record; the three best remaining teams are wild cards, seeds 5-7.
- **Tiebreakers** (my call: implement through strength of schedule, then a coin flip; skip the point-based steps, which almost never decide):
  - Division ties: head-to-head → division record → common games → conference record → strength of victory → strength of schedule → coin flip.
  - Wild-card ties: apply the division tiebreak first to eliminate all but the top team from each division, then head-to-head (sweep rule for 3+ teams) → conference record → common games (minimum 4) → strength of victory → strength of schedule → coin flip.
  - Multi-team ties restart from the top step after one team is eliminated, per NFL procedure.
  - Tests: reproduce the actual final seeds of at least 3 past seasons (e.g. 2022-2024) from their complete results, including a season with a multi-team tie.
- **Outputs:** P(each seed) per team; P(make playoffs); the most frequent full bracket (modal seeding) and its frequency.
- **Playoff odds:** for each season sim, run the bracket engine on that sim's seeding (`reseed=True`). This integrates over seeding uncertainty, and is better than using only the modal bracket. Use 1 bracket draw per season sim (my call). Once the field is set, same as CFP: fixed seeds, refresh each round.
- Served the same way as CFB: snapshot plus `GET /playoffs`.

### 5. "Training on that season": candidate models (gated)

Candidates, each giving P(a beats b) for a postseason game:
- **Baseline:** the current production game model, as used in 3/4.
- **Season-only Elo:** Elo fit only on that season's regular-season games. Start from the sport's existing Elo code (`features/power_ratings.py` in each repo), seeded from the league mean (no carry-over), with the repo's existing K and home-field values. No tuning on postseason data. CFB (my call): all FCS opponents share one pooled "FCS" rating, updated like any team; FBS teams with few games simply carry wider uncertainty, with no special case.
- **Blend:** 0.5 × baseline + 0.5 × season-only, on probabilities. The weight is fixed in advance, not fitted.

Preregistration (write it as `docs/playoffs-preregistration-2026-12.md` in each repo, committed before any number is computed):
- **Data:**
  - NFL: every playoff game in the window, up to 2002-2025 (about 276 games).
  - CFB: every FBS-vs-FBS bowl and CFP game in the window, up to 2014-2025 (about 450 games).
  - **Window (my call):** the earliest season for which the production pipeline can be rebuilt unchanged: all features available, plus its training window of prior seasons (NFL serves with 8 seasons, `default_completed_seasons(n=8)`). The builder determines this from data availability alone and writes the window and resulting game count into the preregistration before computing any metric. A shorter window is fine; the power note is updated to the real n. The CFB fetcher currently pulls the regular season only, so add a postseason pull (CFBD `season_type="postseason"`) as a data-only change.
  - Each season's postseason is predicted using only data through the end of that season's regular season. The baseline is retrained walk-forward on prior seasons only.
  - Neutral handling as in section 2. Bowls are treated as neutral unless CFBD's `neutral_site` is false.
- **Metric:** log loss per game, primary. Brier score is secondary.
- **Test:** paired bootstrap of (candidate − baseline) log loss, resampling games (each game is its own cluster), 10,000 resamples, 95% CI.
- **Pass (my call; this is how "nothing else worse" is applied here):** the 97.5% CI of (candidate − baseline) log loss lies entirely below zero, AND the 97.5% CI of (candidate − baseline) Brier score does not lie entirely above zero. 97.5% is Bonferroni for two candidates and applies to both checks. Report both candidates either way.
- **Power note** (write it in before the numbers): with roughly 300-450 games, only a log-loss gain of about 0.02 or more is likely to be detectable. A null result means "not shown", not "no effect".
- **Outcome:** a passing candidate goes behind a flag, with raw baseline P stored beside it. My call: the flag switches **postseason probabilities only** (the Playoffs page and the `/playoffs` output), because that is all the evaluation covers. Regular-season predictions and the track record are untouched; using the candidate there would need its own evaluation. A failing one gets a results doc, and the flag stays off.

### 6. Playoff-specific effects

Only what the pooled data can test:
- Home field and neutral sites: section 2.
- Rest and byes: through the existing rest-days features.
- Injuries: only via the NFL model's existing availability features; nothing new for CFB (opt-outs and transfers before bowls are real, but there is no data to test them).

Any new effect would be a model change and would go through the section 5 gate as a further preregistered candidate. None is planned now.

### 7. Markets (paper only)

At each snapshot, record the Kalshi price for each playoff game and each team's championship market next to our probabilities. Reuse each repo's `data/kalshi_lines.py` collector, extended to the playoff and championship series. Report log loss and Brier score of model vs market on the same games once they settle. This season's numbers are descriptive only (n ≤ 13 games per sport); pool across seasons before drawing any conclusion. No orders.

### 8. Bracket view (Sports_Predictor)

A new **Playoffs** tab per sport, built from the existing page and card components.

```
Title odds   Ohio St 24% · Texas 18% · Oregon 15% · …  [Show all]       as of Dec 14
Round 1      #8 X vs #9 Y (campus)  58% ▸   … (max 5 rows, Show all)
QF · SF · F  compact columns; each row: seed, team, P(reach) ▸
             ▸ expands: path by round, opponent odds, Kalshi price
NFL only     Seed odds: team rows with a 1-7 mini bar, + "Most likely bracket (x% of sims)"
```

- Aggregate first: title odds on top.
- Missing market price shows "—".
- Data carries its as-of time.
- At 375px the rounds stack into one column.
- A one-line note: "Playoff samples are small; see track record for pooled accuracy."

## Order of work

1. Bracket engine plus tests (in CFB first, then copy to NFL).
2. CFP data file, `p_win` wiring, snapshot, `/playoffs` route, and the frontend tab. **Live by Dec 18.**
3. Preregistration docs (both repos), then the CFB postseason data pull and NFL playoff-game backfill, then the walk-forward evaluation. A results doc either way.
4. NFL season simulation and tiebreakers plus tests, then NFL `/playoffs` and frontend. **Live by early January.**
5. Kalshi playoff/championship collection, starting with step 2 so prices accumulate.

## Left to the builder

- File layout inside `playoffs/`, the snapshot JSON shape, and the route response schema.
- How to vectorise the sims.
- Frontend component choice within the hub design rules.
- Exact Kalshi series tickers.
