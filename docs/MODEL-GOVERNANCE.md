# Model governance

A model is judged on out-of-sample calibration, EV and closing line value (CLV),
never on win rate alone. A 70% historical win rate created by leakage is worthless.

## Qualification (implemented: `src/ttk/qualification.py`)

Defaults (all configurable via `TTK_*` settings):

| Criterion | Default |
|---|---|
| Model probability | >= 56.0% |
| Edge vs consensus no-vig | >= +2.0 percentage points |
| Expected value | > 0% |
| Data quality | >= ACCEPTABLE |
| Odds age | <= 30 minutes |
| Model lifecycle status | ACTIVE |

Classification:

1. **NO_BET** if any of these holds:
   - the odds are stale, or timestamped in the future;
   - data quality is UNUSABLE;
   - uncertainty is INSUFFICIENT_DATA;
   - the model is RETIRED, or its health is DEGRADED or RETRAIN_REQUIRED.
2. **PASS** if the model does not favor the bet at this price: edge <= 0 or EV <= 0.
3. **QUALIFIED** if every criterion passes.
4. **LEAN** otherwise. The model favors the bet but a criterion fails. For example, it's a PAPER model, the probability is under 56%, the edge is under 2 points, or the data is POOR.

Every result carries the full check list (actual vs required), which is the Why-Not output.

**Stake sizing:** the app recommends a stake (fractional Kelly, capped by the bankroll limits) only for a QUALIFIED bet. For anything else the recommended stake is 0, however large the model's edge looks. Bankroll limits apply to every recorded wager; breaking one needs a stated reason, which is stored with the wager.

**Pushes:** the model probability is P(win | no push), which is on the same footing as a no-vig market price. The probability and edge thresholds compare those two. EV uses win = p × (1 − P(push)), and a push returns the stake.

**Daily card:**
- It uses exactly the validated artifact, fitted on the training seasons. Nothing is refitted on the validation or test seasons, so the test seasons stay sealed (they were scored once on 2026-10-05; see "Test seasons used").
- Ratings and features run through the latest completed game.
- The first saved `ttk card` run registers the model as DEVELOPMENT, so the card can never show QUALIFIED until someone promotes the model in the registry.
- Best price and EV use only `TTK_BETTABLE_BOOKS`. The market probability always uses every book.
Probability, edge and uncertainty are always reported separately. No
composite "confidence" score is ever presented as a probability.

## Lifecycle

`DEVELOPMENT -> (backtest) -> PAPER -> ACTIVE -> WATCH -> RETIRED`

- PAPER models write predictions but can never produce QUALIFIED.
- Drift health (`HEALTHY / WATCH / DEGRADED / RETRAIN_REQUIRED`) is tracked separately.
  DEGRADED or worse blocks recommendations entirely.
- Promotion to ACTIVE requires all of the following:
  - a walk-forward or season-holdout test on data never used for fitting or model selection;
  - Brier score and log loss better than the no-vig market baseline, or matching it while showing positive CLV;
  - a reliability curve within tolerance;
  - a sample size stated alongside every metric.

## No leakage

- A prediction for time T uses only data timestamped before T. `predictions.inputs_as_of` records the latest input time and is auditable.
- The following are never used as features for a pregame prediction:
  - closing lines;
  - season-end statistics;
  - later injury reports;
  - postgame stat revisions.
- Backtests rebuild features from snapshots as they stood at T. They never use current tables.
- **Market inputs:** a model may take a market price as an input only if the simulated bet is placed at that same price or a later one. Using a later line (such as the close) to decide a bet at an earlier price is leakage.
  - nflverse's reported lines have undocumented timing. So a market-anchored backtest bets at exactly the reported line it used as input.
  - They are never treated as closing lines for closing-line value.
- **Starters (known at kickoff):** QB features use the quarterback who actually started. This is known once inactives are announced, about 90 minutes before kickoff. A model using it is valid only for bets placed after starters are known, and the bet tracker must record the bet time to hold it to that.
- **NBA lineups (known at tip-off):** "missing at tip" uses who actually played, from the box score. Lineups are confirmed about 30 minutes before tip-off, so a model using it is scored against the close only, never at the opener. Its early-line counterpart uses the team's *previous* game ("who sat out last time"), which is known before the opener.
- **Preseason facts** (`team_season_features`) carry `known_at`, when each became public: a coach's hire date, a transfer's date, February 15 for recruiting classes, August 1 for the roster composites and August 22 for the preseason AP poll. A fact is used only for games after it; an undated fact is never used. End-of-season ratings (SP+, final polls) are never features for their own season.
- **NBA injury features** use the report as we observed it at a stated horizon before tip-off (24 h, 1 h), and sit rates learned only from earlier finished games. The 1-hour feature assumes the bet is placed an hour before tip (score it against the close); the 24-hour one is an opener-time proxy. A game before injury tracking began has no injury feature.
- **Injury reports:** there is no free source of past injury status as of a given time. ESPN's game summaries show each player's *current* status even for old games (a 2017 game shows 2026 dates), so they are never used. Injury status comes only from our own polling (`injury_reports`, append-only, stamped with `observed_at`), queried with `injuries_at(t)`.
- **Significance:** every model comparison against the market reports the paired per-game log-loss difference, with its standard error. A difference within about 2 standard errors is not an edge.

## Test seasons used (2026-10-05)

The sealed test seasons (NFL 2022–2025, NBA and NCAAB 2025–2026, CFB 2025) were scored once for the frozen models on 2026-10-05 (docs/MODELS.md). They are no longer sealed: any later model change is judged by forward tests, never by re-scoring those seasons. `ttk score-test` refuses to score a model twice.

## Forward tests

A forward test scores a model on games that had not been played when it was frozen.

- **Frozen artifact.** The model's fitted parameters (fitted on TRAIN, exactly as validated) are stored on its `model_versions` row (`artifact`) when it is frozen, and checked: the thawed model must reproduce the backtest's probabilities on validation games. Only *state* moves forward afterwards (Elo ratings, efficiency, injuries) through the latest finished game. A changed model is a new version.
- **Snapshots** (`forward_predictions`, append-only) are taken once per model, game and horizon: 24 hours before kickoff (when the game first comes inside that window) and 1 hour before. Each records the main spread, the all-book consensus no-vig probability and the best bettable prices **as we saw them**, and is refused if those odds are more than 2 hours old.
- **Scoring** uses finished games only: paired log loss against the market at the snapshot, price CLV against our own close at the same number, points versus the closing main line, and results at the snapshot's best price, each with its sample size. A prop model's z is clustered by game (since 2026-11-04), from 100 decided props in 10 games: props in a game move together and a prop can be recorded at several horizons, so counting each row as independent overstates it. No pre-registered rule judges a prop model, so this changed no judged result.
- **Live substitution** (NBA "injury" models). A frozen model may replace a feature known only at tip-off with its best estimate at the snapshot, and only if the artifact says so (`live_substitution`). The NBA at-tip lineup model's `missing_diff` (who actually sat, fitted on TRAIN) becomes the injury report's expected missing value as observed at the snapshot, re-read on every snapshot pass. Its validation scores were earned with the real value, so its forward record is the only evidence for the substituted version; it is always reported next to the no-injury baseline (`lineup-prev`).
- **Moneyline models** (`ttk forward-freeze-ml`) are built from a sport's frozen card spread model as stored, nothing refitted: P(home wins | no tie) from its margin distribution centered at the main spread (spread-implied: on the spread market's no-vig; anchored: on the market-anchored model's cover probability). A snapshot records the moneyline market and best moneyline prices, with the main spread it was centered on; scoring settles at a margin of 0 and measures CLV on the moneyline. First: NCAAB (registered 2026-10-06; validation z −3.6 and −3.5 against the closing moneyline, partly the de-vig method on lopsided games, docs/MODELS.md).
- **Totals models** (`ttk forward-freeze-totals`, college basketball and NBA) are frozen with their TRAIN-fitted parameters, calibration and anchored fit; only team ratings move forward, from finished games' box totals. A snapshot records the main total, the model's P(over | no push), the market's no-vig P(over) and the best over and under prices (in the snapshot's home and away fields). Games are skipped until both teams have 5 games of history, as in validation. Scoring settles against the total and measures CLV on the total.
- **Performance Lab** (`ttk lab`, the Forward tests tab) shows a forward-tested model's results at probability thresholds from 50% to 60%, its calibration and its weekly drift against the market. It never picks a threshold: a threshold chosen on forward rows and judged on the same rows is overfitting. A threshold rule must be fixed before the games it is judged on.
- **Exclusions** (`forward_exclusions`, append-only). A record is never changed or deleted; when one was taken on bad input, a mark with the reason leaves it out of scoring, and the record stays for audit. Only a mechanical, independently checked defect qualifies, never a result: so far, records on a line stored with the teams reversed (a provider event whose home and away flipped after it was linked, fixed 2026-10-24 in `services/identity`), found by `ttk audit-orientation` against ESPN's close (nflverse for the NFL) where both lines are 2+ points from pick'em and the record is the mirror. The 9:00 daily report job imports ESPN's closes for newly finished games and runs it first. First run, 2026-10-24: 29 records (7 college football games for both CFB spread models, one NBA opener-model record); the CFB key model's 1 h record went from 136-102 to 132-99 (57.1% both), log loss 0.679 to 0.673 against the market's 0.692.
- **Reversed exclusions** (`forward_exclusion_reversals`, append-only, 2026-12-17). An exclusion made by mistake is never deleted either: a second mark makes the record count again. First use: ESPN exchanged home and away on neutral-site games after we linked them, and its closes were stored without checking which side was ours, so correct records were judged mirrored. Both are fixed in `services/identity` and `services/espn_history_import`. `ttk audit-orientation` judges each exclusion again against the corrected close (the same mechanical test, never the result) and `--apply` marks the ones it no longer supports.
- **Pre-registered judging rules** (`services/judging_rules.py`, shown in the daily report). A rule names the model, horizon, metric, threshold and sample size, and is written down before the games it judges; it is judged once, on the first `min_decided` decided records in kickoff order, so neither the stopping point nor the threshold can follow the results. Registered 2026-11-01:
  - `nfl-total-wind 1`: 1 h snapshot, paired log-loss z against the market <= -2 on the first 60 decided games (26 decided when registered, z about -1.7).
  - `ncaab-spread-anchored-eff 1`: 1 h snapshot, bets at edge >= 4%, ROI z >= 2 on the first 300 decided bets (the validation pattern that failed on the test seasons; nothing decided when registered).
  Passing makes a model eligible for PAPER; it never makes a record a recommendation.
- **Retired from the daily report** (`daily_report.RETIRED`): a model whose record adds nothing new is left out of the report and its headline, but keeps being recorded and scored (Forward tests page). Since 2026-11-01: `nfl-prop-usage 0.1.0` (anchored weight 0.00, se 0.07, on 2,311 props) and `nfl-spread-key-epa-opener 0.1.0` (replaced by 0.2.0).
- **Early season** (`ttk forward-report --by-games-played`, `services/early_season.py`): each record bucketed by the games the less-experienced team had finished that season before kickoff (0-4, 5-14, 15+). Frozen ratings start the season on last season's, regressed; in college basketball, with the most roster turnover, a November record says more about that carryover than about the model. Descriptive only: it changes no rule or verdict.
- **Odds coverage** (daily report; `services/coverage.py`): per sport, the day's games with a spread before kickoff, and the provider team names linked to no ESPN team. A game without a pregame spread gets no snapshot. On 2026-11-01, 12 of 13 unmatched college basketball names were linked (`ttk link-team`; UConn, Hawai'i, Miami (OH), Saint Peter's, Kansas City and others); "Queen's University" was left unmatched (Queens of Charlotte or the Canadian exhibition opponent: ambiguous).
- **Status.** Forward-tested models stay DEVELOPMENT while they are being tested: their snapshots are records, never bets. Promotion to PAPER needs a forward record that beats the market at the snapshot by the significance standard above.

## Validation protocol

- Splits:
  - Train on seasons N-3 to N-1.
  - Validate on season N.
  - Test on season N+1, touched once.
  - Walk forward week by week within each season.
- Metrics: Brier score, log loss, calibration curve, ROI at the qualification thresholds, average CLV, and maximum drawdown.
- Baselines every model must beat:
  - the no-vig market;
  - home-team only;
  - Elo;
  - simple logistic regression.
- Ensembles only combine individually validated models. Their weights are fitted on validation data.

## Immutability

Predictions and odds snapshots are append-only (database triggers). A re-run writes
a new prediction row; old ones remain for audit and CLV analysis.
