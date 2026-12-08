# Model results

Every result lists sample sizes. "Market" means the no-vig probability from nflverse's
*reported* lines. Their timing isn't documented upstream; see DATA-SOURCES.md.

**Status (2026-10-05): every spread model, in every sport, is DEVELOPMENT.** None beats the
closing market, on validation or on the test seasons, which **were scored once on
2026-10-05** (below) and are no longer sealed. From here, model changes are judged by the
forward tests (docs/MODEL-GOVERNANCE.md, "Forward tests"), on games played after each model
was frozen.

## Sealed test seasons, scored once (2026-10-05)

Each frozen model exactly as it is forward-tested, on seasons it had never touched. The scorer
was first checked on validation seasons, where it reproduced the backtest exactly (CFB: 3,017
games, log loss 0.7305 and 0.6941). Reports: `data/reports/test_scores/`; `ttk score-test`
refuses to score a model twice. "vs market" is the paired spread log-loss difference
(positive = worse than the closing market).

| Model | Test seasons | Spread games | Log loss vs market | z | Margin RMSE vs close | ROI, every game |
|---|---|---|---|---|---|---|
| NFL market-anchored EPA + QB | 2022–2025 | 1,110 | 0.6942 vs 0.6926 | +1.4 | 12.67 (features) | −1.7% |
| CFB in-season, standalone | 2025 | 1,576 | 0.7355 vs 0.6935 | +5.4 | 17.40 vs 15.06 | −2.6% |
| CFB in-season, market-anchored | 2025 | 1,576 | 0.6946 vs 0.6935 | +1.5 | — | −3.0% |
| NBA lineup-prev, standalone | 2025–2026 | 2,644 | 0.7173 vs 0.6926 | +5.7 | 14.35 vs 13.89 | −4.0% |
| NBA lineup-prev, market-anchored | 2025–2026 | 2,644 | 0.6932 vs 0.6926 | +0.7 | — | −4.6% |
| NBA at-tip lineup ("injury"), standalone | 2025–2026 | 2,644 | 0.7098 vs 0.6926 | +4.7 | 14.20 vs 13.89 | −5.5% |
| NBA at-tip lineup ("injury"), market-anchored | 2025–2026 | 2,644 | 0.6932 vs 0.6926 | +0.7 | — | −4.0% |
| NCAAB adjusted efficiency, standalone | 2025–2026 | 11,506 | 0.7260 vs 0.6930 | +13.0 | 12.74 vs 11.23 | −4.4% |
| NCAAB adjusted efficiency, market-anchored | 2025–2026 | 11,506 | 0.6937 vs 0.6930 | +2.0 | — | −3.8% |

What held up and what didn't:

- **The ranking of signals held.** Every feature that cut margin error on validation cut it on
  test by about as much (NBA lineups 14.35 → 14.20; NCAAB efficiency 12.74 against the close's
  11.23), and every standalone model still trails the close.
- **No model beats the market.** The market-anchored models stay within noise of it (z +0.7 to
  +1.5), except college basketball's, which is now measurably worse (z +2.0).
- **The college basketball "large-edge pattern" did not hold.** On validation its rare large
  edges won (+10% on 295 bets at edge ≥ 4%); on test the same thresholds lost: −7.6% on 404
  bets at ≥ 4%, −18.6% on 48 at ≥ 6%. It was noise, as flagged.
- **Betting the opener:** the NBA lineup-prev models' picks were on the side the line moved
  toward (+1.39 points on ~770 games for the anchored one, +0.22 standalone) but still lost at
  the opener price (−3.5% to −9.3%); college basketball efficiency +0.26 points (6,461 games),
  college football standalone +0.35 (1,111). Movement toward the model's side, but not enough
  to beat the price.
- **NBA "injury" models are scored as frozen:** with who actually played (known at tip-off),
  since there is no injury history for those seasons. Their opener numbers would be leakage
  and are excluded (the reports keep them, marked invalid).
- **Data caveat:** every NBA closing line in ESPN's 2024-25 and 2025-26 records is a half point
  (ESPN BET and DraftKings only), so those seasons have no pushes; 2022-23 and 2023-24 had
  whole numbers. Pushes are excluded from the log-loss comparison either way.

## NFL spread (2026-09-26)

- **Code:**
  - `src/ttk/models/` (`elo.py`, `margin.py`, `anchored.py`, `metrics.py`)
  - `src/ttk/research/nfl_elo.py`
- **Command:** `ttk backtest-nfl-elo [--report file.json] [--register]`
- **Protocol:**
  - Splits: burn-in 1999–2001, train 2002–2017, validate 2018–2021, test 2022–2025 (sealed).
  - Everything is fitted on the training seasons only.
  - A single pass through games in date order, so each prediction uses only games already played.
  - Spread models are compared on the same games: those with real prices on both sides (from 2006).

### What was fitted on the training seasons

- **Elo:** K=20, season regression 0.50, margin-of-victory on, home field a constant 50 Elo points.
  - A season-by-season home field (a scale times the average home margin over the previous 3 seasons) was also searched. It did **not** improve training log loss, so tuning kept the constant.
- **Normal margin model:** margin = 0.28 + 0.0463·elo_diff, σ 13.69.
- **Key-number weights:** how often each final margin actually occurs, relative to the normal model.

  | Margin | 0 (tie) | 1 | 3 | 4 | 6 | 7 | 10 | 14 |
  |---|---|---|---|---|---|---|---|---|
  | Weight | 0.20 | 0.73 | **2.72** | 0.99 | 1.21 | **1.86** | 1.32 | 1.34 |

- **Market-anchored model:** logit P(cover) = −0.047 − 0.101·logit(market) + 0.0105·disagreement in points (n=2,987).
  - Each point of Elo disagreement moves the cover probability by only about 0.26 percentage points.
  - The market term is near zero because spread prices barely move away from 50/50, so there's little in them to fit.

### Validation, 2018–2021 (n=1,065 decided spread games)

| Model | Cover log loss | vs market (SE) | z | Pushes predicted (actual 2.11%) |
|---|---|---|---|---|
| Market (no-vig) | **0.6925** | – | – | – |
| `elo_normal` | 0.7132 | +0.0207 (0.0067) | **+3.1, significantly worse** | 1.46% |
| `elo_key_numbers` | 0.7155 | +0.0230 (0.0072) | **+3.2, significantly worse** | **2.19%** |
| `market_anchored` | 0.6922 | −0.0003 (0.0013) | −0.2, no difference | – |

Moneyline, for reference (n=1,083): Elo 0.640, market **0.611**, home-win baseline 0.694.

Spread bets at the reported prices, taking the side with the larger model edge:

| Model | Minimum edge | Bets | W-L-P | ROI |
|---|---|---|---|---|
| `elo_normal` | ≥2% | 886 | 425-442-19 | −4.4% |
| `elo_key_numbers` | ≥2% | 903 | 441-441-21 | −2.8% |
| `market_anchored` | ≥0% | 1,088 | 534-531-23 | −0.3% |
| `market_anchored` | ≥2% | 367 | 182-176-9 | +2.9% (95% bootstrap CI −7.2% to +13.1%) |

### Verdicts

- **Key numbers:** keep this margin model. It fixes push prediction (2.19% predicted vs 2.11% actual, where the normal model said 1.46%). Accurate pushes matter for EV and Kelly sizing on whole-number lines. It doesn't improve cover prediction, because Elo's expected margin is the weak input.
- **Season-by-season home field:** not adopted. It didn't help on the training seasons.
- **Elo-only spread models:** significantly worse than the market (z ≈ +3). They must never produce QUALIFIED bets.
- **Market-anchored:** indistinguishable from the market. The +2.9% ROI is within noise. It's the right *shape* for future models: start from the market and let new information move it. But Elo carries no spread information the market doesn't already have.

### EPA and quarterback features (2026-09-26)

- **Data:** nflverse play-by-play for 1999–2026, aggregated to 15,000 team-games plus per-game quarterback dropback EPA. Starting QBs come from `games.csv`; they're known at kickoff (see MODEL-GOVERNANCE.md).
- **Code:** `src/ttk/models/nfl_features.py`. Features are computed in game order, so each game's features come only from earlier games, the same as Elo. Tests prove a game's features can't see its own stats.
- **Features (home minus away, in points):**
  - `epa_net_diff_pts`: offense EPA/play minus defense EPA/play allowed, weighted toward recent games, × 62 plays.
  - `qb_change_diff_pts`: today's starter's shrunken EPA per dropback, minus the team's recent QB level, × 36 dropbacks.
- **Settings tuned on the training seasons:** team half-life 16 games, season carryover 0.6, QB prior 300 dropbacks, chosen from a 12-setting grid by training margin error.
- **Margin regression (training seasons):** margin = 0.89 + 0.0336·elo_diff + 0.230·epa_net_diff_pts + **1.005·qb_change_diff_pts**, σ 13.57.
  - The QB term moves the margin almost exactly point for point, which is what a well-scaled feature should do.
  - EPA takes over part of Elo's weight (Elo's coefficient drops from 0.046 to 0.034).

Validation, 2018–2021:

| Model | Cover log loss | vs market (SE) | z |
|---|---|---|---|
| Market (no-vig) | **0.6925** | – | – |
| `features_key_numbers` | 0.7117 | +0.0192 (0.0056) | +3.5, significantly worse |
| `market_anchored_features` | 0.6929 | +0.0004 (0.0013) | +0.3, no difference |

Margin error, RMSE in points, on validation games with a reported line:

| | All games (n=1,088) | Games with a QB-change swing of 3+ points (n=114) |
|---|---|---|
| Market line | **13.09** | **12.06** |
| EPA + QB features | 13.37 | 12.45 |
| Elo | 13.53 | 12.99 |

**Verdict:** adopt the features as the best non-market predictor, but they're still DEVELOPMENT.
- They close about a third of the gap between Elo's margin error and the market's, and the most where they should: games with a quarterback change.
- The market prices quarterback changes too, and better. Betting the feature model's disagreements loses (−6.5% at a 2% minimum edge). Anchored to the market, it's back to break-even (+0.7%, n=382, within noise).

### First live card (Sunday 2026-09-27, generated Saturday evening)

- **The slate:** 14 NFL games, all modeled; **NO QUALIFIED BETS**, as intended, because the model is DEVELOPMENT.
- **Using every book, 13 sides came out LEAN.** Most of the EV came from exchange and prediction-market prices (novig, Polymarket, Kalshi at +106 to +115 on spreads). Restricted to DraftKings, FanDuel, BetMGM and Fanatics: 5 LEANs, top EV +5.3%.
- **The remaining "edges" come from the model.** The anchored model's market coefficient is about −0.1, so it largely ignores small price skews. It shows ~51% where the no-vig market is ~48%. Validation found no edge (z −0.2), so these LEANs are informational only.

### Monte Carlo engine (2026-09-26)

- **Code:** `src/ttk/models/simulation.py` (the engine), `src/ttk/research/nfl_simulation.py` (fitting and validation), `src/ttk/services/simulation_service.py`.
- **Command:** `ttk simulate --game-id N [--preset quick|detailed|research] [--seed S]`; also `POST /api/simulations/run` and the UI's Simulator tab.
- **Presets:** 10,000, 50,000 or 100,000 runs. A seed makes a run exactly reproducible (tested).
- **How a game is simulated:**
  - **Margin:** drawn from the key-number margin distribution. With a spread market, it's centered where the validated market-anchored model's cover probability holds at the main line, so the simulation adds shape, key numbers and joint structure, but no unvalidated opinion. For Ravens −3.5, the simulation gives 51.6% against the card's 51.3%.
  - **Total:** the market's main total plus historical residuals (actual total minus the reported line, 2002–2017), centered on their median. A market total is a 50/50 point, so the simulated over at the line is 49.7–49.9%. Uncentered, training-era totals ran +0.8 over.
  - **Linking margin and total:** each run takes one historical game's pair: where the favorite's margin landed in its predicted distribution (by rank, jittered so it's exactly uniform), plus its total residual.
  - **Why the rank jitter:** a test showed that reusing the raw historical values baked that one sample's noise into every simulation, about ±0.4 points on key numbers. Scores are whole numbers, non-negative, and consistent with the margin.
- **Validation, 2018–2021 (n=1,053):** does modeled dependence beat independence for "home covers × over"?
  - Categorical log loss: simulation 1.4051, independence 1.4044; difference +0.0006 (SE 0.0009, z +0.75).
  - **No improvement.** Side and total in one game are nearly independent: the favorite/over association in training is +0.054.
  - Both overestimate "covers and over" (0.26, against 0.24 observed), because those seasons' totals went under more often (47.7% over).
- **Verdict: adopted as the joint-probability and distribution engine.** Its value is where legs share the margin: a moneyline and a spread on the same team are nested, and multiplying them as if independent is badly wrong. It also gives line sensitivity, key-number push rates and the maximum acceptable line. It is not a source of spread-versus-total edge.
- **In the Parlay Lab:** a same-game NFL group gets the simulation's lift, P(all legs) ÷ the product of each leg's probability in the same simulated games. The lift multiplies the displayed leg probabilities, and the result is capped at the weakest leg's probability.


### Monte Carlo for college football, NBA and college basketball (2026-10-05)

- **Code:** `src/ttk/research/espn_simulation.py` (fitting and validation, sharing the NFL's core), `src/ttk/services/frozen_simulator.py`. Same commands and tab as the NFL; the non-NFL models load in the background (about a minute).
- **Margin:** each sport's daily-card model (the market-anchored one; for the NBA, the injury model with the live report). With a spread market, the margin is centered where that model's cover probability holds at the main line, as for the NFL.
- **No ties:** these sports always go to overtime (FBS since 1996), but the frozen key-number weights still give a 0 margin some mass: weight 0.09 (CFB), 0.13 (NBA), 0.02 (NCAAB) of the normal density. The simulation removes it and renormalizes. **The frozen forward-tested models keep it** (they are frozen): their push probability at a pick'em line is small but impossible. It only matters at a line of exactly 0.
- **Pairs and validation** (TRAIN pairs with ESPN's closing total; scored on VALIDATE seasons, 20,000 runs a game, against the product of the simulation's own marginals):

  | Sport | Games | With TRAIN pairing | Pairing shuffled | Adopted |
  |---|---|---|---|---|
  | College football | 3,008 | −0.0063 (z −3.6) | −0.0061 (z −5.8) | pairing kept |
  | NBA | 2,575 | +0.0001 (z +0.4) | +0.0007 (z +1.3) | pairing kept (as the NFL: no difference) |
  | College basketball | 11,333 | +0.0003 (z +1.5) | +0.00003 (z +0.3) | shuffled (spread and total independent) |

  - College football beats independence either way, so its gain comes from the engine's structure (whole scores keep margin and total consistent), not from the pairing itself.
  - A run with 4,000 simulations a game showed college basketball at z +2.8. That was mostly Monte Carlo noise: noisy joint-cell frequencies carry a log-loss penalty of about 0.0004 per game at that size. Validation needs 20,000+ runs a game.
- **Verdict:** adopted as the distribution and joint-probability engine for these sports, on the same terms as the NFL. It adds no spread-versus-total edge; its value is in legs that share a margin (spread and moneyline on one team) and in line sensitivity.

### Moneylines from the spread models (2026-10-05)

`src/ttk/research/moneyline.py`. Each spread model's margin distribution also prices the moneyline: P(home wins | no tie). Three versions, scored against the closing moneyline (multiplicative no-vig) on VALIDATE seasons, paired log loss (negative = better than the market):

| Sport | Games | Model's own margin | Spread-implied (no model opinion) | Market-anchored |
|---|---|---|---|---|
| NFL 2018–21 | 1,083 | +0.0203 (z +4.0) | −0.0008 (z −0.8) | −0.0004 (z −0.3) |
| CFB 2023–24 | 2,031 | +0.0298 (z +5.5) | +0.0033 (z +1.9) | +0.0050 (z +2.7) |
| NBA 2023–24 | 2,635 | +0.0216 (z +6.6) | +0.0004 (z +0.7) | +0.0012 (z +1.4) |
| NCAAB 2023–24 | 11,177 | +0.0171 (z +8.4) | −0.0012 (z −3.6) | −0.0014 (z −3.5) |

- "Spread-implied" centers the distribution where its cover probability matches the closing spread market, so it is the moneyline the spread market implies. Where it matches the moneyline market (NFL, NBA), the two markets agree; no edge.
- **College football:** the spread-implied moneyline is worse than the moneyline market. The moneyline market is sharper than this distribution's translation (a single sigma for every spread size is probably too blunt at college football's large spreads).
- **College basketball:** the spread-implied and anchored moneylines beat the closing moneyline. By price, the gain is everywhere but largest in lopsided games (90%+ favorites: −0.0052 per game, z −2.4), where multiplicative no-vig is known to overstate longshots, so part of it is likely the de-vig method rather than mispricing. Betting the side at the closing price: spread-implied, edge ≥ 2%: 883 bets, +4.4%; anchored, edge ≥ 4%: 256 bets, +10.8%. Both are within noise. Not a demonstrated edge.
- **Verdict:** no moneyline model is adopted. The test seasons are used, so the NCAAB lead is judged by a forward test: `ncaab-ml-spread-implied-eff` and `ncaab-ml-anchored-eff`, registered 2026-10-06 (their validation scores reproduce the table exactly), snapshotted from the 2026-27 season.

## NBA spread (2026-09-27)

Data: ESPN's core API, one line per game per sportsbook, and ESPN box scores
(DATA-SOURCES.md): 11,648 regular-season and playoff games from 2017-18 to 2025-26. Each
game's benchmark is the most common home spread across books, priced by the highest-priority
book with real prices on both sides. Openers are the books' own, and exist from 2023-24 only.
Reproduce with `ttk backtest-nba`.

Splits (ESPN season = the year it ends): burn-in 2018, **train 2019–2022**, **validate
2023–2024**, test 2025–2026 (sealed).

**Numbers changed slightly on 2026-09-27** after 66 wrongly merged games were split and
1,377 malformed ESPN BET lines (2023) were re-fetched (DATA-SOURCES.md). None of the
verdicts changed.

### What was fitted on the training seasons (n=4,955 games)

- **Elo:** K=10 (the grid was extended down to 5 because 10 had sat at its edge; 10 remained
  best), margin-of-victory on, 50% regression between seasons. Home court is rolling: 20 Elo
  per point of the prior three seasons' home margin, which gives 34–52 Elo by season. NBA home
  advantage varied by season (it dipped for 2022–2024), and the rolling value fit TRAIN better
  than every constant.
- **Key-number weights:** 0 gets 0.13 (NBA games can't end tied), 1 gets 0.76, then 2–7 are
  near 1. NBA margins don't cluster the way the NFL's do.
- **Rest:** margin = 0.15 + 0.042 × elo_diff + 0.017 × rest_diff − 2.25 × home back-to-back +
  1.49 × away back-to-back. Rest days are capped at 4. A back-to-back is worth about 2 points.
- **Lineups** (`research/nba_lineups.py`, walk-forward from box scores): each player's value is
  a recency-weighted Game Score; each team's "missing value" sums the value of its regular
  rotation players who didn't play, weighted by how regular they were.
  - **At tip-off** (who actually played; close only): −0.171 points per unit of missing value
    (home minus away). A star worth ~18 missing costs about 3 points.
  - **Previous game** (known before the opener): −0.080 per unit. Absences partly carry over
    to the next game.

### Validation, 2023–2024 (n=2,602 spread games with real prices on both sides)

| Model | Spread log loss | vs market (paired) | z | Margin RMSE |
|---|---|---|---|---|
| Market no-vig (close) | 0.6932 | — | — | 13.15 |
| Elo, key numbers | 0.7181 | +0.0248 | +5.7 (worse) | 13.67 |
| Rest, key numbers | 0.7152 | +0.0219 | +5.2 (worse) | 13.61 |
| Lineups at tip, key numbers | 0.7114 | +0.0181 | +5.4 (worse) | **13.46** |
| Lineups previous game, key numbers | 0.7133 | +0.0200 | +4.9 (worse) | 13.56 |
| Market-anchored (Elo, rest, either lineup) | 0.6939 | +0.0006 to +0.0007 | +1.1 to +1.3 | — |

- **Lineups are the strongest signal so far.** Who played closes about a third of the rest
  model's margin-error gap to the closing line (13.61 → 13.46, market 13.15); the previous
  game's absences close about a tenth.
- **The close already has it.** No model beats the closing line, and anchoring any of them to
  the market adds nothing (z about +1).
- **Betting against the close with lineups loses more** (ROI −7% to −9%, against −5% to −6%
  for rest): where the lineup model disagrees with the close, the close knows something it
  doesn't (minutes limits, late scratches, matchups).
- **Moneyline:** Elo log loss 0.6316 against the market's 0.6050 (n=2,635).
- **Pushes:** actual 1.44%, predicted 1.21% by the key-number model.

### Betting the opener (2023-24, n=1,314 games with openers)

Bets are placed at the opener and settled against results. Lineups at tip-off are **excluded**
here: they aren't known when the opener is posted.
- **Price CLV** is reported only when the close stayed on the opening number. It is the bet's
  price against the close's no-vig probability, so a line that didn't move at −110 scores
  about −4.5% (the vig). Every key-number model: about −4.7% (n≈200), i.e. no movement.
  Market-anchored: about −7.6% (n≈52), i.e. prices moved against it.
- **Points versus the close**, where the line moved (positive = the line moved toward the
  bet's side):

  | Model | Points | n |
  |---|---|---|
  | Elo, key numbers | +0.13 | 849 |
  | Rest, key numbers | +0.22 | 853 |
  | Lineups previous game, key numbers | **+0.31** | 847 |
  | Market-anchored (any) | +0.45 to +0.50 | 169–182 |

  Adding last game's absences moves the key-number model's picks further toward where the line
  goes. This isn't a price and isn't converted into one.
- **ROI at the opener** is still negative: lineups previous game −6.3% on every game (rest
  −8.8%, Elo −9.2%), market-anchored about −4.5%. The small positive results at edge ≥ 4–6%
  (10–57 bets) are noise.

### Verdicts

- No NBA model beats the closing line. Every one stays DEVELOPMENT, and the test seasons stay
  sealed. (Scored once on 2026-10-05: see the top of this file.)
- Rest and lineups are real signal that the market prices by the close.
- The early-line lead to follow: models with more information pick the side the line moves
  toward (+0.13 → +0.22 → +0.31 points). The real test is **injury status at the opener**,
  which exists only from our own polling (started 2026-09-27); the 2026-27 season, from
  October, will be the first with it. The later seasons with openers are sealed test data.

### NBA injury features (built 2026-10-03; awaiting data)

`research/nba_injuries.py`. For a game and a horizon (24 hours and 1 hour before tip-off), each
rotation player listed on the injury report at that moment counts q(status) × rotation weight ×
player value (the box-score values above) toward his team's expected missing value; the
feature is home minus away. Only our own injury history exists (the collector, from
2026-09-27), so:

- q(status), the chance a listed player sits, is learned walk-forward from finished games,
  starting from a weak prior (two pseudo-games: Out 95%, Day-To-Day 50%). ESPN's NBA list
  only says "Out" or "Day-To-Day", so how often a Day-To-Day player sits is the key unknown.
- A player counts only for the team the report lists him with: rotations only learn of
  off-season moves once games are played.
- Games before tracking began get no injury feature (unknown, not healthy).
- `ttk injury-check` shows the learned sit rates with sample sizes.

**Nothing is validated yet.** The first regular-season games are on 2026-10-20; every game
with injury data is in the 2026-27 season, after all the backtest's splits. It is tested
forward (docs/MODEL-GOVERNANCE.md, "Forward tests"): `nba-spread-*-injury` is the validated
at-tip lineup model with who-sits replaced by the injury report's expected missing value at
each snapshot (24 h, 1 h), scored beside the no-injury baseline `nba-spread-*-lineup-prev`.
If injury news at the snapshot is worth something the market hasn't priced, the injury
models will beat the baseline against the market at the same snapshots.

## Men's college basketball spread (2026-09-28)

Data: ESPN (DATA-SOURCES.md), Division I, 2014-15 to 2025-26: 70,991 regular-season and
postseason games, 58,762 with a closing line. The books' own openers exist from 2023-24.
Line check: 102 of 50,076 closing lines of 2+ points favour a different team than the
moneyline (0.2%). Reproduce with `ttk backtest-ncaab`.

Splits (ESPN season = the year it ends): burn-in 2015–2016, **train 2017–2022**, **validate
2023–2024**, test 2025–2026 (sealed).

### What was fitted on the training seasons (n=34,044 games)

- **Elo:** K=30, margin-of-victory on, 50% regression each offseason toward the team's own
  recent level (which beat one global mean: power conferences and low-majors are different
  tiers). Home court is rolling: 15 Elo per point of the prior three seasons' home margin
  (109–128 Elo by season, about 4 points). Both optima are inside their grids.
- **Key-number weights:** close to 1 everywhere except 0 (ties are impossible).
- **Rest:** margin = 1.27 + 0.037 × elo_diff − 1.26 × rest_diff − 4.04 × home back-to-back +
  2.58 × away back-to-back (rest capped at 7 days). Back-to-backs are mostly conference
  tournaments, where the team that played the day before is usually the lower seed, so the
  flags partly measure strength that Elo misses rather than fatigue alone.
- **Efficiency** (added 2026-10-03): points per possession, offense minus defense, from
  earlier games only (ESPN team box totals; possessions = FGA − OREB + TO + 0.475 × FTA, the
  mean of both teams'), through the same walk-forward machinery as NFL EPA.
  **Opponent-adjusted** (each game judged against the opponent's rating going in): +1.30
  points per point of efficiency edge, and Elo's own coefficient falls to about zero, so
  adjusted efficiency carries what Elo knew and more. Raw efficiency: +0.79, and less gain.
  58,340 of 58,398 games 2014-15 to 2023-24 have totals.

### Validation, 2023–2024 (n=11,414 spread games with real prices on both sides)

| Model | Spread log loss | vs market (paired) | z | Margin RMSE |
|---|---|---|---|---|
| Market no-vig (close) | 0.6931 | — | — | 11.36 |
| Elo, key numbers | 0.7249 | +0.0318 | +12.0 (worse) | 14.31 |
| Rest, key numbers | 0.7296 | +0.0365 | +12.9 (worse) | 14.06 |
| Efficiency, raw | 0.7315 | +0.0384 | +13.0 (worse) | 13.17 |
| Efficiency, opponent-adjusted | 0.7174 | +0.0243 | +10.0 (worse) | **12.51** |
| Market-anchored (Elo) | 0.6933 | +0.0002 | +1.2 | — |
| Market-anchored (rest) | 0.6934 | +0.0003 | +1.2 | — |
| Market-anchored (adjusted efficiency) | 0.6927 | −0.0003 | −1.0 | — |

- **Elo is 3 points of margin error behind the close**, the widest gap of any sport here:
  with ~360 teams and few games between most of them, results alone rate teams poorly.
- **Adjusted efficiency closes about 60% of that gap** (14.31 → 12.51; close 11.36), the
  largest gain from any feature in this project. The opponent adjustment is most of it.
  It still trails the close at predicting covers (z +10), and anchored to the market it is
  better by a statistically insignificant margin (z −1.0).
- **Moneyline:** Elo log loss 0.5648 against the market's 0.5401 (n=11,177).
- **Pushes:** actual 0.99%, predicted 0.81%.
- **Betting at the close loses** about the vig at every threshold (−4% to −6%).
- **A pattern to watch, not an edge:** the market-anchored model's rare large edges won
  55–33 at edge ≥ 4% in validation (and 40–19 in training), but that is 88 bets at a
  threshold chosen among many, the same model loses 3.4% on its 693 bets at edge ≥ 2%, and
  its per-game score is worse than the market's. Its large edges come from lopsided prices at
  a spread; whether that is signal or a pricing quirk of the benchmark book is untested.
  With adjusted efficiency the same thing recurs on more bets: +10.0% ROI on 295 at edge
  ≥ 4% (about 1.8 standard errors, at a threshold chosen after the fact), −2.3% on 2,280 at
  edge ≥ 2%.

### Betting the opener (2023-24, n=5,755 games with openers)

- **Price CLV** where the close stayed on the opening number: Elo and rest −4.6% (n≈1,280),
  about the vig. Market-anchored −1.9% (n=123) and −2.7% (n=187): prices moved toward it
  somewhat, on small samples.
- **Points versus the close**, where the line moved: Elo +0.07 (n=3,623), rest +0.06
  (n=3,696), adjusted efficiency **+0.11** (n=3,579), market-anchored −0.16 to +0.05. The
  adjusted-efficiency model leans toward where the line goes, more than any other here.
- **ROI at the opener:** Elo −5.9%, rest −4.4%, adjusted efficiency −3.6% (−0.5% on 3,170
  bets at edge ≥ 6%), market-anchored with efficiency −1.6% (every game).

### Verdicts

- No college basketball model beats the closing line. Every one stays DEVELOPMENT, and
  2025–2026 stay sealed. (Scored once on 2026-10-05: see the top of this file.)
- Opponent-adjusted efficiency is the right rating here and replaces Elo. The next tests are
  forward ones on the 2026-27 season (the market-anchored large-edge pattern, and betting the
  opener), not more historical tuning; the sealed seasons are scored once, at the end.
- **Under forward test from 2026-10-04** (`ncaab-spread-key-eff`, `ncaab-spread-anchored-eff`).
  The sealed 2024-25 and 2025-26 team box totals were imported as *state* (efficiency going
  into 2026-27 is built from them), not scored.

### College basketball totals (2026-10-06)

`src/ttk/research/totals.py`, `ttk backtest-totals`. A walk-forward pace-and-efficiency model from ESPN team box totals. Each team's possessions per game and points per possession, scored and allowed, are exponentially decayed, shrunk toward the league, and opponent-adjusted. A game's predicted total is (home pace + away pace − league pace) × both sides' expected points per possession, linearly calibrated on TRAIN.

- **Tuning:** grid on TRAIN (2017–2022) by error of the calibrated total. Chosen: half-life 16 games, season carryover 0.3, opponent-adjusted (17.32 points; every unadjusted setting was about 0.1 worse). Games count only once both teams have 5 games of history.
- **Validation, 2023–2024** (12,032 games):

  | | Train | Validate |
  |---|---|---|
  | Error of the total (points) vs closing total's | 17.32 vs 16.81 | 17.16 vs 16.48 |
  | Standalone P(over) vs market, paired log loss | +0.0096 (z +9.9) | +0.0104 (z +7.3) |
  | Market-anchored P(over) vs market | −0.0003 (z −2.0) | +0.0002 (z +0.8) |
  | Anchored, edge ≥ 2% | 1,504 bets, +0.4% | 1,089 bets, −0.5% |
  | Anchored, edge ≥ 4% | 95 bets, +6.5% | 112 bets, +12.4% |
  | Anchored, edge ≥ 6% | 27 bets, +28.1% | 25 bets, +36.4% |

- The model trails the closing total by 0.7 points of error, closer than the efficiency spread model trails the closing spread (1.5). The market still prices pace and efficiency better.
- The market-anchored version is level with the market on validation: no edge. Its rare large edges won in both periods, but on 25–112 bets, the same shape as the college basketball spread model's validation pattern that failed on its test seasons.
- **Verdict:** DEVELOPMENT, no edge. Not on the card. A forward test is the only way to judge the large-edge pattern now that the test seasons are used: `ncaab-total-standalone-pace` and `ncaab-total-anchored-pace`, frozen 2026-10-06 (the thawed model reproduces VALIDATE exactly), snapshotted from the 2026-27 season once both teams have 5 games.

### NBA totals (2026-10-06)

The same model (`ttk backtest-totals --sport NBA`), with team totals summed from the NBA player box lines already collected (no team rows there; team turnovers credited to no player are missing, about one a game) and the NBA possession formula (0.44 × FTA).

- **Tuning:** TRAIN 2019–2022 chose half-life 10 games, carryover 0.3, opponent-adjusted.
- **Validation, 2023–2024** (2,639 games): error 18.47 against the closing total's 17.91 (0.56 behind). Standalone P(over) worse than the market (z +4.3); market-anchored level with it (+0.0005, z +1.0). Edge ≥ 2%: 262 bets, −1.2%; almost no larger edges (2 bets at ≥ 4%).
- **The anchored fit fades the model:** its disagreement coefficient is slightly negative (−0.0098 per point). In training, a higher model total made the over slightly *less* likely once the market was known, so the market already knew what the model saw. Its small intercept is the training seasons' over rate.
- **Verdict:** DEVELOPMENT, no edge. Forward-tested from the 2026-27 opener (`nba-total-standalone-pace`, `nba-total-anchored-pace`, frozen 2026-10-06; VALIDATE reproduced exactly).

## College football spread (2026-09-27)

Data: ESPN (DATA-SOURCES.md), FBS and FCS, 2013 to 2025: 20,991 regular-season and postseason
games, 15,370 with a closing line (books rarely list FCS-vs-FCS games). The books' own openers
exist for part of 2023 and all of 2024-2025. Reproduce with `ttk backtest-cfb`.

Splits (ESPN season = the year it starts): burn-in 2013–2014, **train 2015–2022**, **validate
2023–2024**, test 2025 (sealed). 2026 is the live season.

**The first run was wrong and is not reported.** 1,842 college games (mostly 2022–2023) had
malformed ESPN BET lines, a price stored as the spread (DATA-SOURCES.md). It showed up as an
impossible 34–0 record for the market-anchored model at edge ≥ 6%, and a closing-line margin
error of 17.27. After the re-fetch: 2–1, and 15.30.

### What was fitted on the training seasons (n=12,305 games)

- **Elo:** K=40, margin-of-victory on, 50% regression each offseason **toward the team's own
  recent level** (its average of the last three season-end ratings), which beat regression to
  one global mean: FCS teams are a weaker tier. Home field is rolling: 10 Elo per point of the
  prior three seasons' home margin (59–74 Elo by season). The first grid had both optima on an
  edge; it was widened (K 20–80, 4–15 Elo per point) and the same values won inside it.
- **Key-number weights:** 3 gets 2.56 and 7 gets 2.34, as in the NFL.
- **Rest** (days since the last game, capped at 14, for byes and short weeks) adds nothing:
  the fitted coefficient is small and margin error doesn't change.
- **Preseason** (added 2026-10-03; CollegeFootballData, `research/cfb_preseason.py`): each
  fact is used only for games after it became public. Fitted per unit, home minus away:
  - returning production share +20.8 points per unit (a team returning 20 percentage points
    more of last season's production: about +4 points early in the season);
  - four-year recruiting average +1.2 per standard deviation, transfer-portal balance +1.4
    per SD, preseason AP poll +0.9 per 1,000 points, a new head coach −0.8;
  - talent composite and returning passing share ≈ 0 once those are in (talent is built
    from recruiting).
  The "change" features fade with games played (half weight after 4). 11,464 of 12,305
  training games and 3,256 of 3,330 validation games have preseason facts; most of the rest
  are FCS teams, which the source barely covers.
- **In-season efficiency** (added 2026-10-03; CollegeFootballData per-game PPA, the NFL's
  walk-forward EPA features in `models/nfl_features.py`): team offense minus defense per
  play from earlier games, **opponent-adjusted** (each game judged against the opponent's
  rating going in) because college schedules range from the SEC to FCS. Raw efficiency
  adds nothing to Elo; adjusted, +0.15 points per point of efficiency edge. A grid over its
  memory settings on TRAIN only (36 combinations) moved TRAIN margin error by 0.02 points,
  so the NFL settings stay.

### Validation, 2023–2024 (n=3,017 spread games with real prices on both sides)

| Model | Spread log loss | vs market (paired) | z | Margin RMSE |
|---|---|---|---|---|
| Market no-vig (close) | 0.6935 | — | — | 15.30 |
| Elo, key numbers | 0.7431 | +0.0496 | +7.9 (worse) | 17.58 |
| Rest, key numbers | 0.7453 | +0.0518 | +8.1 (worse) | 17.58 |
| Efficiency, raw | 0.7453 | +0.0518 | +8.2 (worse) | 17.57 |
| Efficiency, opponent-adjusted | 0.7422 | +0.0487 | +8.0 (worse) | 17.49 |
| Preseason, key numbers | 0.7310 | +0.0375 | +6.8 (worse) | 17.20 |
| Preseason + adjusted efficiency | 0.7305 | +0.0370 | +6.8 (worse) | **17.18** |
| Market-anchored (Elo, rest or preseason) | 0.6941–0.6942 | +0.0006 to +0.0007 | +1.4 to +1.6 | — |

- **Elo is far from the college market**, much further than in the NFL or NBA: 2.3 points of
  margin error behind the close. Results alone miss what the market knows (roster turnover,
  transfers, quarterback changes, coaching).
- **Preseason information closes about a sixth of that gap** (17.58 → 17.20; close 15.30) and
  cuts the log-loss deficit from +0.050 to +0.038. Real signal, still far from the close.
- **In-season efficiency adds almost nothing on top** (17.20 → 17.18): Elo, updating fast
  (K=40), already learns most of what per-play efficiency shows. Unlike the NFL, where EPA
  closed a third of Elo's gap.
- **Moneyline:** Elo log loss 0.5606 against the market's 0.5169 (n=2,031).
- **Pushes:** actual 1.53%, predicted 0.79%. The key-number weights are fit around Elo's
  means, which are too far off for the push rate to come out right.
- **Betting at the close loses** at every threshold: Elo −2.5% to −4.8% ROI, market-anchored
  −5.7% (3,064 games) and −9.0% on 170 bets at edge ≥ 2%.

### Betting the opener (n=2,313 games with openers, 2023–2024)

- **Price CLV** where the close stayed on the opening number: Elo and rest −5.3% (n≈435),
  which is about the vig, so no movement toward the bet. Market-anchored −7.0% (n=13).
- **Points versus the close**, where the line moved: Elo −0.15 (n=1,581), rest −0.16
  (n=1,578), preseason −0.06 (n=1,563), preseason + efficiency −0.05 (n=1,573). **College lines move away from the Elo side**, the
  opposite of the NBA; preseason information removes most of that. Market-anchored +0.49 to
  +0.73, but on only 34–51 games.
- **ROI at the opener:** Elo −3.5%, rest −4.0%, preseason −4.2%, market-anchored −6.3% to
  −7.2% (every game).

### Verdicts

- No college model comes near the closing line. Every one stays DEVELOPMENT, and 2025 stays
  sealed. (Scored once on 2026-10-05: see the top of this file.)
- Preseason information (returning production, recruiting, transfers, coaching, the
  preseason poll) is real signal, but the market prices it: the preseason model is still
  2 points of margin error behind the close. Team efficiency adds almost nothing beyond Elo.
- Not yet tested: in-season quarterback changes (needs ~220 CollegeFootballData calls, a
  quarter of the monthly quota). There is no historical college injury source.

### What could actually beat the market (next, NFL)

Elo only knows past scores, and the market already knows those. An edge needs information that is timely or better processed:

- quarterback and injury status at the time of the bet;
- EPA and success rate from play-by-play;
- rest, travel and weather;
- **timestamped** odds, so a model can be tested against an earlier line and measured by closing-line value.

These plug into the market-anchored model as extra disagreement terms. Each is judged by the paired z against the market on validation. Only a model that clearly beats the market there gets promoted to PAPER, and only then are the test seasons scored, once.

**The benchmark is probably the hardest one available.** nflverse's reported lines are most likely closing lines, and closing lines already contain nearly all public information. Even a sound model will look no better than the close. The practical edge in betting usually comes from betting *before* the market has moved: early-week lines, beaten by a model that sees what the close will see. Testing that needs **timestamped odds history**: opening and intraday prices, plus the close for measuring closing-line value. That's the most valuable next data source. PropLine exposes odds history and closing lines; The Odds API's historical odds are a paid tier.

### Rest, travel and weather (measured 2026-10-09)

- **Data:** nflverse `games.csv` columns `home_rest`, `away_rest`, `roof`, `temp`, `wind` (wind and temperature are the values **recorded at the game**, outdoor games only), plus each team's home time zone. Neutral-site games get no travel shift.
- **Method:** least squares on the market's miss (final margin minus `spread_line`; final total minus `total_line`), fitted on 2002–2017 regular seasons (n=4,096), checked on 2018–2021 (n=1,040) by paired squared-error z against the line alone. An exploratory script, not a registered model.

| Target | Features | Validation RMSE, line → line + adjustment | z |
|---|---|---|---|
| Spread miss | rest difference, byes, short weeks, time-zone shift, body-clock early/late kickoffs, division game | 13.19 → 13.28 | −2.75, worse |
| Spread miss | body-clock terms only (training t ≈ +2.5 on 316 and 72 games) | 13.19 → 13.26 | −2.27, worse |
| Total miss | wind (mph) | 13.26 → 13.20 | +1.66, not significant |
| Total miss | wind, 15+ mph, freezing, dome | 13.26 → 13.23 | +0.97 |
| Total miss | travel, short weeks, division | 13.26 → 13.28 | −0.69 |

Unders in outdoor games with recorded wind of 10+ mph, at the reported under prices: 2002–2017 403-360-14 (+3.4% ROI), 2018–2021 152-104-2 (+15.6%), and an exploratory look at 2022–2025 110-82-2 (+9.7%).

**Verdict:** rest and travel carry nothing beyond the line; the training-season body-clock effects did not hold up. Wind is the one lead: the line under-reacts to it in every block. But it is **hindsight wind**. At bet time only a forecast exists, and the closing line already reflects the forecast, so part of this effect is forecast error that no bettor could have used. It can only be judged by a forward test that records the forecast wind before each bet.

**Forward test (built 2026-10-09):** `nfl-total-wind 1`, DEVELOPMENT (`ttk forward-freeze-nfl-wind`; `research/nfl_weather.py`, `services/weather.py`).

- Predicted total = market main total + coef × (forecast wind − reference), outdoor stadiums only (nflverse `roof` "outdoors"; domes, retractable roofs and unclassified games get no prediction).
- Fitted on the 3,067 outdoor regular-season games of 2002–2017: **−0.167 points per mph** around 8.4 mph, σ 13.48. The reference centers the adjustment, so the model leans under in wind and over in calm, never one way in general.
- Validation, 2018–2021 (728 outdoor games): margin error 13.241 → 13.195 (z +1.32); over/under log loss against the no-vig market on 718 priced games 0.6930 → 0.6914 (z −0.73). Not significant, which is why it is a forward test and nothing more.
- Live input: Open-Meteo's forecast wind at the kickoff hour, taken once per game and horizon (24 h, 1 h) and stored append-only in `weather_forecasts` before the snapshot uses it. Trained on recorded wind, run on forecast wind: forecast error makes the live effect smaller, if anything.

### College football totals and wind (measured 2026-10-12)

- **Data:** wind at the kickoff hour from Open-Meteo's archive (ERA5 reanalysis, not a stadium reading) for every finished 2015–2024 game with a reported total (`ttk import-cfb-weather`; venue coordinates and dome flags from CollegeFootballData); 566 indoor games set aside. The line is the representative ESPN closing total the college models use. `ttk backtest-cfb-wind`.

| Seasons | Outdoor games | Points per mph (t) | Unders at 10+ mph | 15+ mph | 20+ mph |
|---|---|---|---|---|---|
| Train 2015–2022 | 7,833 | −0.144 (−3.1) | 937-784-24, +4.0% | 200-153-6, +8.1% | 28-18, +16.1% |
| Validate 2023–2024 | 2,887 | −0.045 (−0.6) | 323-287, +0.7% | 40-55, −20.4% | 4-6, −23.6% |

The training fit applied to validation: margin error 16.104 → 16.106 (z −0.24); over/under log loss against the market 0.6927 → 0.6927 (z −0.01, 2,868 priced games).

**Verdict:** not adopted, and no forward test. The effect is there in the older seasons, about the size of the NFL's, but gone in 2023–2024: the college closing total now prices wind (or the archive's wind is too coarse to show it). The NFL test (`nfl-total-wind`) stays the only weather model.

### NFL injury reports (measured 2026-10-12)

- **Data:** nflverse injury reports 2009–2025 (final game status per player; 99.9% of timestamped reports were filed 24–72 h before kickoff, so they are known at the 24 h horizon; 11 filed after kickoff dropped) and snap counts 2012–2025. An exploratory script, not a registered model.
- **Feature:** each listed player's expected missing snap share = P(sits | status) × his share of snaps over his last 8 earlier games (previous season's if none yet), summed per position group, home minus away. P(sits) on 2012–2017 for regulars (20%+ of snaps): Out 0.999, Doubtful 0.994, Questionable 0.337.
- **Target:** the closing spread's miss (final margin minus `spread_line`), fitted on 2012–2017 (n=1,536), checked on 2018–2021 (n=1,040).

| | Validation RMSE, line → line + adjustment | z |
|---|---|---|
| Eight position groups (none significant on training; DL t +1.9, LB −1.7) | 13.189 → 13.265 | −2.11, worse |
| One number (all groups summed; −0.11 points per player-equivalent) | 13.189 → 13.189 | +0.07 |
| One number, exploratory look at 2022–2025 | 12.360 → 12.350 | +1.80 |

On training, a player-equivalent of expected missing snaps moves the final margin by −0.59 points and the market's expected margin by −0.49: **the closing line already prices about 80% of the injury report, and the rest is noise.**

**Verdict:** no injury feature against the close. If injuries carry an edge, it is in timing: betting before the market reacts to a report. That needs our own timestamped odds next to the live ESPN injury feed (both collected since late September 2026), judged by closing-line value once enough NFL weeks exist.

**Timing, first look (2026-10-12; `ttk injury-moves`, `services/injury_moves.py`):** every change in a regular's ESPN status (50%+ of his team's earlier 2026 snaps, nflverse snap counts) within 4 days of his team's next game, as first seen by our hourly poll, against our own consensus main spread then and at kickoff. Changes in the first 48 h after the team's previous kickoff are left out (ESPN rolls every status over to the new week then: dozens of Out → Questionable flips at one poll).

| News (Sept 27 – Oct 12, 30 games) | Events | Points gained by kickoff betting against it when seen (se) | Beat / lost to the close | Move in the 6 h before |
|---|---|---|---|---|
| All | 401 | −0.00 (0.03) | 89 / 92 | −0.00 |
| Bad news, out-type (Out, Doubtful, IR) | 71 | +0.05 (0.06) | 15 / 11 | +0.02 |
| Bad news, questionable | 138 | −0.04 (0.05) | 33 / 43 | −0.01 |
| Good news (upgraded, cleared) | 192 | +0.01 (0.04) | 41 / 38 | −0.01 |
| Quarterbacks | 10 | +0.20 (0.15) | 2 / 0 | +0.00 |

So far the line neither moves after our sighting of the news nor in the 6 h before it: for non-quarterbacks the market barely reacts to status changes at all, which is what the historical result said (the report is priced in, or barely matters). Quarterbacks are too few to read. Rerun weekly; worth a model only if the quarterback row holds a positive gain over a few dozen events.

### NFL early lines: betting the opener (2023–2024, measured 2026-10-13)

- **Data:** ESPN's per-book opening and closing lines (`ttk import-espn-history`'s odds step; the 2023–2024 NFL games were linked to their ESPN events through nflverse's `espn` ids first). 476 games with an opener: 192 of 285 in 2023 (several books), 284 of 285 in 2024 (ESPN BET only). Representative number per game, as for the other sports. `ttk backtest-nfl-opener`; `research/nfl_opener.py`.
- **Models:** fitted on TRAIN (2002–2017), walk-forward state. The quarterback-change term needs kickoff starters, which aren't known at the open, so the opener-time model drops it; the full model is shown only as a reference.
- These seasons were scored once for the frozen model (2026-10-05). This asks a different question (does the line move toward the model?) and selects nothing.

| Model at the opener | Line move toward the model per point of disagreement (t) | Points gained by the close, disagreement 3+ (bets) | Record at the opener, 3+ | ROI at −110 |
|---|---|---|---|---|
| Elo | +0.044 (+1.5) | +0.40 (se 0.17; 130) | 71-55-4 | +7.3% |
| EPA, no QB change | +0.061 (+2.0) | +0.46 (se 0.17; 135) | 72-57-6 | +6.3% |
| EPA + QB change (kickoff starters; not available at the open) | +0.233 (+7.5) | +1.05 (se 0.19; 129) | - | - |

All games, EPA without QB: +0.16 points (se 0.09), 231-229-16 (−4.0%).

**Verdict:** a lead, not an edge. Where the model disagrees with the opener by 3+ points, the line moves its way by about half a point by kickoff (t ≈ 2.7, but the threshold is one of four). The records are within noise of break-even (55.8% on 129 decided bets, ±4.4 percentage points; 2023 27-14, 2024 45-43). Most of what moves NFL lines between open and close is quarterback news: with the kickoff starter the model "predicts" a full point of movement. The way to test it properly is a forward snapshot at the opener, judged by closing-line value.

**Forward test (built 2026-10-13):** `nfl-spread-key-epa-opener 0.1.0`, DEVELOPMENT. The key-number EPA model without the quarterback-change term (`NflSpreadPredictor.opener_spread`), not anchored to the market, snapshot once per game at a 168 h horizon: the first forward pass with a fresh line within 7 days of kickoff, about when NFL lines are posted. Judged by closing-line value of that snapshot (and results). Week 7 (first pass, 2026-10-13) was taken mid-week, after the lines had been up since Sunday. Watch the home side: the model favored the home team in 11 of its first 14 games. Fitted on 2002–2017, its home field may be larger than today's market prices, which would look like disagreement but carry no information.

**Home lean (measured 2026-10-13):** the EPA model without the QB term, against the nflverse closing line, non-neutral games:

| Seasons | Model minus market, home margin (points) | Market home margin | Actual home margin |
|---|---|---|---|
| 2010–2018 | +0.03 to +0.63 | +2.2 to +2.6 | +1.5 to +3.5 |
| 2019–2025 | +0.89 to +1.58 | +1.2 to +2.0 | +0.1 to +3.0 |

The market's home field fell after 2018; the model, fitted on 2002–2017, didn't. In the 2023–2024 opener study, lines also drifted toward home (+0.17 points on average) and the raw model picked home in 106 of its 135 bets at 3+ points, so part of its +0.46 was the lean riding that drift. With the mean disagreement removed: +0.08 points on every game (se 0.09), **+0.36 at 2+ points (se 0.14, 191 bets, 96 home)**, +0.28 at 3+ (se 0.19, 109). Smaller, still a lead.

**`nfl-spread-key-epa-opener 0.2.0`** (2026-10-13) subtracts the lean walk-forward: the model's mean gap from the closing line over the latest 500 finished non-neutral games (`home_lean`; 1.12 points at launch). 0.1.0 (14 Week 7 snapshots) stays in the record and is scored, but takes no new snapshots.

### Home lean in the other frozen models (measured 2026-10-13)

Each frozen key-number model's expected home margin minus the ESPN closing line, non-neutral games (se about 0.1–0.2 per season):

| Model | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 so far |
|---|---|---|---|---|---|---|
| `cfb-spread-key-inseason` (train 2015–2022) | +1.15 | +0.47 | +0.71 | +1.05 | +1.27 | −0.60 |
| `nba-spread-key-lineup-prev` (train 2019–2022) | +0.71 | −0.50 | −0.87 | −0.61 | −0.09 | +0.00 |
| `ncaab-spread-key-eff` (train 2017–2022) | +1.07 | +0.47 | +0.29 | +0.15 | −0.03 | +0.04 |

- **College football** leans about a point toward the home team since 2023, like the NFL model. But college home teams beat the closing line in those seasons (actual minus market home margin: +0.20, +0.93, +0.42), so the lean has not cost it yet. The 2026 figure is pulled by early-season FCS games.
- **NBA** leans slightly toward the away team in its validation seasons, about zero since. **College basketball:** negligible.
- These models are frozen and under forward test; nothing is changed. The NFL opener model is the only one recentered (0.2.0), because its test is about disagreement with the line, which a constant lean inflates.

### NBA opener forward test (built 2026-10-14)

`nba-spread-key-lineup-prev-opener 1`, DEVELOPMENT (`ttk forward-freeze-opener --model nba-spread-key-lineup-prev --hours 48`). The frozen `nba-spread-key-lineup-prev` artifact unchanged (the key-number model whose picks at the 2023–24 openers moved toward the close: +0.31 points, n=847; "Betting the opener" above), snapshot once per game: the first forward pass with a fresh line within 48 h of tip. Its inputs (Elo, rest, the previous game's absences) are all known when the opener is posted. No home-lean correction: this model's lean is about zero since 2025 (table above).

- **Timing:** NBA spreads usually first appear 18–45 h before tip (preseason, 2026-10); opening-week games were posted weeks ahead, so those are snapshot at 48 h.
- **Early season (checked 2026-10-14):** the model starts the season on regressed Elo and last season's absences and can't see summer roster changes, but in 2023–24 its opener picks moved toward the close just as much early on. Disagreement 1+ points, by the fewer games either team had played: 0–4 games +0.26 points (se 0.23, 57 bets), 5–14 +0.33 (0.18, 102), 15+ +0.24 (0.07, 781); disagreements were the same size (about 3 points) throughout.
- `register_opener` refuses anchored models and models with inputs known only near tip-off (the injury substitution).

**College basketball (2026-10-14):** `ncaab-spread-key-eff-opener 1`, the same kind of test for the frozen adjusted-efficiency key model, whose picks at the 2023–24 openers moved toward the close by +0.11 points (n=3,579), more than any other college basketball model; its home lean is about zero since 2024. 48 h horizon; the season starts in early November. **College football gets none:** its lines moved away from every standalone model's side at the opener (−0.05 to −0.16 points).

## NFL player props (2026-10-18)

`nfl-prop-usage 0.1.0`, DEVELOPMENT (`research/prop_model.py`, `services/prop_forward.py`; `ttk prop-model-freeze`, `ttk prop-report`).

- **Model:** each player's expected stat is an exponentially weighted mean of his earlier games (half-life 4 games; last season's games weigh 0.25), from nflverse player stats. No opponent, injuries or game script: a baseline. Around it, a negative binomial for counts (attempts, completions, carries, receptions, rushing + receiving TDs) and, for yards, a gamma with a chance of zero that falls as usage rises. A player needs 3 earlier games.
- **Fitted on 2023–2024** (half-life and carryover from a grid, each stat's distribution by maximum likelihood). **Validation, 2025**, mean log-likelihood per player-game against a season-to-date average with the same distributions (per-game scores capped at −20):

| Stat | Player-games | Model | Season average | z |
|---|---|---|---|---|
| Passing yards | 608 | −5.887 | −5.933 | +3.8 |
| Pass attempts | 598 | −4.101 | −4.164 | +3.9 |
| Completions | 602 | −3.638 | −3.711 | +3.8 |
| Rushing yards | 1,899 | −4.065 | −4.100 | +5.7 |
| Rush attempts | 1,682 | −2.782 | −2.824 | +5.3 |
| Receptions | 4,012 | −1.883 | −1.913 | +7.9 |
| Receiving yards | 3,813 | −4.119 | −4.149 | +7.0 |
| Rush + receiving TDs | 3,874 | −0.682 | −0.704 | +5.6 |

- **Against the market** (props stored 2026-10-07 to 10-18, games final with stats; main lines with 3+ books two-sided; model fitted on 2023–2024 only): 1,104 props, log loss **0.723 vs the market's 0.685 (z +3.6, worse)**, at 24 h and at 1 h alike. When the model was 10+ points below the market it said 31% where the market said 50%: they went over 48%. It leans under: its yardage distributions are too skewed for lines set near the median, and recent usage alone knows less than the books.
- **Verdict:** a baseline, not an edge; forward-tested so every later version is measured against it on the same props. Next: calibrate the over/under split against the stored lines as they accumulate, then opponent and game-script features (v0.2), and the same for the NBA once its season has a few games.
- **Forward test:** the collector records the model on every props pull (24 h and 1 h before kickoff) for each main line with 2+ books on both sides: 457 props from the 24 h pulls and the first 1 h pulls on 2026-10-18. Scored once the players' stats are in (no stat line: left out); a z from 100 decided props; and whether the line moved from 24 h to 1 h toward the model.

### Matchups: v0.2 and v0.3 (2026-10-18)

`nfl-prop-matchup 0.2.0` and `0.3.0`, DEVELOPMENT (`research/prop_matchup.py`; `ttk prop-model-freeze --model matchup` / `--model shrunk`). Both are recorded on every pull beside v0.1, and the Player props page shows the newest one (Model column; "Model" sorts).

- **v0.2 = v0.1 x the opposing defense.** For each defense, an exponentially weighted average of what it allowed each position group (QB, RB/FB, WR, TE) per stat, over its earlier games only (half-life 8 games, last season at 0.5), shrunk toward the league average by 2 pseudo-games and turned into a factor (allowed / league, clamped 0.25 to 4). The player's mean is multiplied by factor^beta; beta per stat from a grid on TRAIN (0.25 to 0.5; passing uses what the defense allowed to QBs). A defense that has allowed 12% more receiving yards to WRs than average raises a WR's mean about 3%.
- **v0.3 = v0.2 with each player's usage shrunk toward his position's average** (TRAIN average per player-game) by k pseudo-games per stat, with beta refitted beside it: k = 1 (rush attempts, receptions), 2 (yards), 4 (pass attempts, completions), 8 (TDs, where TD beta goes to 0). A player with 3 games is mostly his position; one with 17 is mostly himself. It is aimed at the noise: v0.2's biggest leans were low-sample players, e.g. a backup at 65% for an anytime TD the market priced at 9%.
- **Validation, 2025**, mean log-likelihood per player-game, each against the version before:

| Stat | v0.2 vs v0.1 z | v0.3 vs v0.2 z |
|---|---|---|
| Passing yards | +2.8 | −0.2 |
| Pass attempts | +2.6 | −1.6 |
| Completions | +3.9 | +0.1 |
| Rushing yards | +2.5 | +0.7 |
| Rush attempts | +0.8 | +1.8 |
| Receptions | +1.9 | +3.8 |
| Receiving yards | +2.1 | +3.0 |
| Rush + receiving TDs | −0.8 | +7.0 |

- **Against the market** (the same 1,104 October props as v0.1, fitted on 2023–2024 only), log loss:

| Stat | Props | Market | v0.1 | v0.2 | v0.3 | v0.3 vs market z |
|---|---|---|---|---|---|---|
| All | 1,104 | 0.685 | 0.723 | 0.718 | 0.708 | +2.4 (worse) |
| Passing yards | 62 | 0.692 | | 0.803 | 0.793 | +2.2 |
| Pass attempts | 62 | 0.690 | | 0.776 | 0.748 | +1.1 |
| Completions | 62 | 0.687 | | 0.774 | 0.747 | +1.3 |
| Rushing yards | 160 | 0.693 | | 0.702 | 0.698 | +0.2 |
| Rush attempts | 109 | 0.679 | | 0.724 | 0.731 | +1.2 |
| Receptions | 333 | 0.675 | | 0.696 | 0.688 | +0.9 |
| Receiving yards | 316 | 0.693 | | 0.709 | 0.696 | +0.2 |

- Does the matchup add anything the market lacks? A logistic of the outcome on the market's log-odds plus v0.2's disagreement gives the disagreement +0.15 (t +1.5): not significant.
- **Verdict:** each version improves on the one before (v0.2 on v0.1 z −3.9 against the market props; v0.3 on v0.2 by 0.010 log loss), and none beats the market. Receiving and rushing yards are now close (z +0.2); quarterback stats are well behind. The matchups are worth seeing when building a parlay, but a model lean is something to check, not value. The page's model sorts use only props with 2+ books quoting both sides: a lone book's line can be mislabeled (one listed 0.5- and 1.5-yard receiving lines).
- **Next:** the forward test decides; 100 decided props per version for a z. Then game script (team totals and spreads from the stored odds), and quarterback-specific work.

### Full-game starters: `nfl-prop-matchup 0.4.0` (2026-11-01)

- **Why:** v0.3 said about 40% over on every passing prop where 57% went over (forward, 2026-10-18..30). On quarterback games with 15+ attempts (a start he finished, the games books post passing props for) v0.3's mean fell short in every season, TRAIN included: actual over model 1.05-1.08 (2023 to 2026, 420-535 games a season). Its history mixes in the games a quarterback left early or came in late; 2026's slightly higher passing adds a little.
- **Model:** v0.3 unchanged, each passing stat's mean multiplied by a starter factor: total actual over total v0.3 mean on TRAIN (2023-2024) full games: yards **1.061**, attempts **1.071**, completions **1.071** (`prop_matchup.starter_factors`; `ttk prop-model-freeze --model starter`). Other stats untouched.
- **Validation, 2025 full games:** actual over model 1.066 -> 1.004 (yards, 526 games), 1.072 -> 1.001 (attempts), 1.065 -> 0.994 (completions); log-likelihood per game better by z +3.0, +3.8, +3.0.
- **On the forward passing props** (v0.3's test; the factors were not fitted on them, but they are why v0.4 exists, so this is a look, not evidence): P(over) 0.40 -> 0.46 against 0.56 actual; log loss 0.797 -> 0.764 at 24 h, the market 0.689. Better than v0.3, still well behind the market.
- **Test:** forward from Week 9 (2026-11-01); the Player props page shows it (the newest matchup model).

### Market-anchored receiving props: `nfl-prop-anchored 0.1.0` (2026-11-01)

- **Why:** v0.3's forward props (2026-10-18..30, 2,311 decided) by stat: on receptions and receiving yards it was already level with the market (24 h: 0.683 vs 0.687 and 0.690 vs 0.693) and its lean carried information (a fitted weight about 0.5, t about +2.3, at 24 h and 1 h alike). On passing stats it said about 40% over where 57-58% went over; on rushing and touchdowns its lean carried little or nothing. Fitted on every stat, the weight is 0.09 (se 0.07): the quarterback props drown the receiving signal.
- **Model:** the NBA construction (`nba_props.anchored`): logit P(over) = logit(market no-vig) + weight x (logit(v0.3) - logit(market)), with v0.3 frozen as it was, recorded on `player_receptions` and `player_reception_yds` only (`prop_matchup.ANCHORED_MARKETS`). No intercept.
- **Fitted** (`ttk prop-model-freeze --model nfl-anchored`) on the 1,187 decided v0.3 receiving props: weight **0.491** (se 0.115). Time split: 0.470 from the first part; on the last 90 props log loss 0.6632 against v0.3's 0.6642 and the market's 0.6813.
- **Caveat:** the two markets were chosen after looking at v0.3's forward props by stat, so the fitting sample is not evidence. **Test:** forward only, from Week 9 (2026-11-01), on games after the freeze; a z from 100 decided props. v0.3 keeps being recorded beside it.

### Tightened: `nfl-prop-anchored 0.2.0` (2026-12-08)

- **Why:** 0.1.0's weight (0.491) was fitted on 1,187 props from two weeks that had also picked its markets. On the 4,098 receiving props decided after its freeze, the share of v0.3's lean worth keeping was **0.18** (se 0.06): 0.22 on receiving yards, 0.14 on receptions, the same at 24 h and 1 h. 0.1.0 was level with the market, not ahead, and its stated chances overstated the lean about twofold (stated 60-70% on receiving yards hit 51% of 156).
- **Model:** the same construction and markets, v0.3 still frozen as it was; only the weight changes. Fitted on all 5,285 decided v0.3 receiving props, 2026-10-18..12-08: weight **0.252** (se 0.056). Time split: 0.264 from the first part; on the last 1,300 props log loss 0.6846 against v0.3's 0.7014 and the market's 0.6858.
- **Other stats, same sample, for the record:** pass yards -0.52 (se 0.17), rush attempts -0.08 (0.07), rush yards +0.01 (0.09), anytime touchdown +0.11 (0.10), completions +0.08 (0.15), pass attempts +0.22 (0.15). None is anchored: the lean adds nothing measurable there.
- **Caveat:** the fitting sample includes 0.1.0's test props, so it is not evidence for 0.2.0. **Test:** forward only, on games after this freeze. 0.1.0 keeps being recorded beside it.

## NBA player props (2026-10-20)

`nba-prop-usage 0.1.0`, DEVELOPMENT (`research/nba_props.py`; `ttk prop-model-freeze --model nba`, `ttk prop-report`). Recorded on every NBA props pull (24 h and 1 h before tip) from the 2026-27 opener, and shown on the Player props page.

- **Data:** ESPN box scores of regular-season and playoff games a player played (minutes > 0), 2021-22 on (preseason left out: its rotations aren't real). 3-pointers made were back-filled for 2022-23 to 2024-25 on 2026-10-20 (`ttk backfill-threes`, 90,719 rows).
- **Model**, per stat (points, rebounds, assists, threes, steals, blocks, and the four combined markets):
  - usage: an exponentially weighted mean of the player's earlier games (half-life 20 games; at a new season earlier weights x 0.5);
  - shrunk toward a role prior (the league's rate per minute x his weighted minutes) by k pseudo-games: 0 for points and the points combos, 2 for most, 10 for steals;
  - x the opponent's factor^beta: what that team allowed per game in the stat (all its opponents' players, so pace is in it), weighted over its earlier games (half-life 20, shrunk to the league by 5 games, clamped 0.5-2), over the league average; beta 1 for points and combos, 0.75 for rebounds, assists, steals, blocks, 0.5 for threes;
  - a negative binomial with variance = phi x mean (phi 1.1 for steals up to 4.5 for points + rebounds + assists). It fitted better than variance = mean + mean^2/k for every stat, and a model with both put the squared term at zero.
  - It assumes the player plays: props of a player who doesn't are void, and left out when scoring.
- **Fitted on 2022-23 to 2024-25** (ESPN seasons 2023-2025; grids on TRAIN log-likelihood). **Validation, 2025-26**, mean log-likelihood per player-game:

| Stat | Player-games | vs season-to-date average z | Opponent's contribution z |
|---|---|---|---|
| Points | 24,232 | +10.7 | +10.4 |
| Rebounds | 23,838 | +11.4 | +9.4 |
| Assists | 22,380 | +11.9 | +9.8 |
| Threes | 21,802 | +10.9 | +5.4 |
| Steals | 24,084 | +12.5 | +4.7 |
| Blocks | 18,337 | +10.0 | +5.0 |
| Points + rebounds + assists | 24,580 | +12.1 | +12.9 |
| Points + rebounds | 24,809 | +12.0 | +12.0 |
| Points + assists | 23,944 | +11.6 | +11.9 |
| Rebounds + assists | 24,693 | +12.4 | +11.2 |

  ("Opponent's contribution": the model against itself with beta 0, refitted. The matchup matters much more in the NBA than in the NFL, where it was +2 to +4.)
- **Against the market:** not yet. No NBA prop had been pulled on a finished game, so the forward test is the first check (212 props recorded at 24 h for the opener's late games; a z from 100 decided).
- **Known gaps:** it knows nothing about roster changes beyond the games played. A player on a new team carries his old team's usage (on opening night it leaned over on most of the reshuffled 76ers), and teammates' absences don't raise anyone's usage. Injuries, rest and blowouts (minutes) are not modeled. Expect it to trail the market until those are in.
- **Next:** score the first weeks forward; then minutes from the injury report (who is out, and their usage redistributed), and early-season weighting of a new team's games.

### Market-anchored: `nba-prop-anchored 0.1.0` (2026-10-24)

- **Why:** v0.1's first 4,882 decided props (2026-10-20..24) were worse than the market (log loss 0.701 vs 0.684, z +5.2), yet its lean carried information: lines moved toward it from 24 h to 1 h 340 times and away 203, and a logistic of the outcome on the market plus v0.1's disagreement gave the disagreement +0.14 (t +2.4). It was far too confident: 10+ points over the market it said 67%, and 48% went over.
- **Model:** logit P(over) = logit(market no-vig) + weight x (logit(v0.1) - logit(market)), with v0.1 frozen as it was. No intercept: the first week's unders (55% against a market 49%) are not built in.
- **Fitted** on those 4,882 v0.1 forward props: weight **0.174** (se 0.061). Time split inside them: the weight from the first days (0.166), on the last 2,135 props, log loss 0.6830 against the market's 0.6838 and v0.1's 0.6985: level with the market, not better.
- **Test:** forward only, on games after the freeze (those props were v0.1's test; they are this model's training data). v0.1 keeps being recorded beside it.

### One weight per stat: `nba-prop-anchored 0.2.0` (code 2026-12-08, not yet registered)

- **Why:** on the 87,432 props decided after 0.1.0's freeze the share of v0.1's lean worth keeping was 0.126 (se 0.016) overall, a little under the frozen 0.174, but it differs sharply by stat: about 0.05-0.10 on points, threes and the points combos, 0.18 on rebounds, 0.32 on steals, 0.47 on blocks. One pooled weight overstates the first group and understates the last.
- **Model:** the same construction with the weight looked up per stat (`nba_props.FrozenMarketAnchoredNbaPropModel`, kind `nba_prop_anchored_markets`); a negative fitted weight is set to 0 and a stat with fewer than 100 decided props gets none (the market's chance). v0.1 stays frozen as it was.
- **Fit as of 2026-12-08** (`ttk prop-model-freeze --model nba-anchored-stats`, 92,314 decided props; the registered weights are whatever this gives on the day it is run): assists 0.114, blocks 0.474, points 0.094, points + assists 0.060, points + rebounds 0.119, points + rebounds + assists 0.077, rebounds 0.177, rebounds + assists 0.182, steals 0.315, threes 0.075. Time split (weights from the first two thirds of the days, log loss on the last 30,372 props): per stat 0.68225, one pooled weight (0.098) 0.68229, the market 0.68291.
- **Registering it:** the kind is new, so the long-running collector and forward-test loops must be restarted on this code first; a loop on older code would not know the kind.
- **Caveat:** the fitting sample includes 0.1.0's test props, so it is not evidence for 0.2.0. **Test:** forward only, on games after its freeze. 0.1.0 keeps being recorded beside it.

## Forward review of the basketball team models (2026-12-08)

How much of each model's own lean over the market was worth keeping on its forward snapshots (the `nba_props.fit_weight` fit; 1 = as stated, 0 = the market alone). Nothing was refitted or re-registered from this.

- **Anchored models are not overstating.** NCAAB spread 0.12 (se 0.52) at 1 h and 0.75 (0.40) at 24 h; NCAAB total 0.98 (0.80) and 0.72 (0.62); NCAAB moneyline 0.42 (0.52) and 0.86 (0.31); NBA spread 1.4-1.7 (1.3) at 1 h; NBA total 0.65 (2.3). Their leans are small, so the weights are loose, but none is measurably below 1. No tightened version is warranted.
- **Standalone models' leans are worth about a tenth.** NCAAB key spread 0.01 (0.06) at 1 h, 0.14 (0.06) at 24 h; NCAAB standalone total 0.13 (0.11); NBA key spreads -0.12 to +0.16 (0.3); NBA standalone total -0.31 (0.30) at 1 h. Their stated chances should not be quoted as chances.
- **`ncaab-ml-spread-implied-eff`** is still ahead of the market on log loss (z -3.5 at 24 h, -2.2 at 1 h), but in 129 games with a BetMGM moneyline on both sides at the 24-hour snapshot it never beat that book's price by 2 points: the lead is smaller than one book's margin.
- **Sides the public likes lose at the best price:** NCAAB overs -5.1% (1 h) and -8.5% (24 h), home teams against the spread -9.4% (z -3.9); NBA prop overs -6.2% (z -7.6 on 43,491). The other sides were about break-even at the best price (unders -2.4% to +0.2%, road teams +2.3%, NBA prop unders +0.2%), which is a loss at a single book.
