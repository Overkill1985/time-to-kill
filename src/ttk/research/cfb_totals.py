"""College football totals (over/under) from plays, points per play and efficiency.

The football counterpart of ``totals`` (pace and efficiency): walk-forward, from
each team's offensive play-by-play aggregates (team_game_stats, CFBD) and final
scores of earlier games only. Per team, exponentially decayed (``half_life``
games, ``carryover`` at a new season) and shrunk toward the league by
pseudo-counts:

- offense and defense: points scored and allowed per offensive play;
- tempo and plays allowed: its own and its opponents' offensive plays per game;
- EPA and success rate per play, for and against, and its share of dropbacks.

Two predictions for a game:

- ``plays``: each side's plays = league + (its tempo - league) + (the opponent's
  plays allowed - league); its points per play = league + (its offense - league)
  + (the opponent's defense - league); total = both sides' plays x points per
  play. Points include defensive and special-teams scores, credited to the team
  that scored them.
- ``features``: a least-squares fit (TRAIN) of the actual total on that total and
  FEATURES (expected plays, both matchups' EPA and success rate, pass share).

Calibration, the over/under probabilities and the scoring against the closing
total are ``totals``' own (fit on TRAIN, scored on VALIDATE). The variant with
the lower VALIDATE error is the one a held-out season is scored for, once.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ttk.db.models import Game, ReportedLine, TeamGameStat
from ttk.domain import GameStatus
from ttk.models.anchored import MarketAnchoredModel
from ttk.models.elo import EloGame
from ttk.research.totals import (
    Calibration,
    TotalPrediction,
    TotalRow,
    TotalsReport,
    _Sum,
    evaluate,
    fit_anchored,
    fit_calibration,
    rows_for,
)

PROVIDER = "cfbd"
MIN_GAMES = 4
"""Both teams need this many games of history (a season is about twelve)."""


@dataclass(frozen=True)
class TeamPlays:
    game_id: int
    team_id: int
    plays: float
    points: float
    epa: float = 0.0
    successes: float = 0.0
    dropbacks: float = 0.0


def load_team_plays(session: Session, seasons: tuple[int, int]) -> list[TeamPlays]:
    """Each team's offensive plays and final score, for finished games in
    ``seasons`` where both teams have a play-by-play row."""
    rows = session.execute(
        select(
            TeamGameStat.game_id,
            TeamGameStat.team_id,
            TeamGameStat.plays,
            TeamGameStat.epa_total,
            TeamGameStat.successes,
            TeamGameStat.dropbacks,
            Game.home_team_id,
            Game.home_score,
            Game.away_score,
        )
        .join(Game, Game.id == TeamGameStat.game_id)
        .where(
            Game.sport == "CFB",
            Game.status == GameStatus.FINAL,
            Game.season >= seasons[0],
            Game.season <= seasons[1],
            TeamGameStat.provider == PROVIDER,
        )
    ).all()
    by_game: dict[int, list[TeamPlays]] = defaultdict(list)
    for game_id, team_id, plays, epa, successes, dropbacks, home_id, home_score, away_score in rows:
        points = home_score if team_id == home_id else away_score
        if points is None or not plays or plays <= 0:
            continue
        by_game[game_id].append(
            TeamPlays(
                game_id,
                team_id,
                float(plays),
                float(points),
                float(epa or 0.0),
                float(successes or 0),
                float(dropbacks or 0),
            )
        )
    return [tp for both in by_game.values() if len(both) == 2 for tp in both]


@dataclass(frozen=True)
class CfbTotalsParams:
    half_life: float = 6.0
    carryover: float = 0.5
    prior_plays: float = 140.0
    """Pseudo-plays at the league's per-play rates (about two games)."""
    prior_games: float = 2.0
    """Pseudo-games at the league's plays per game."""
    opponent_adjust: bool = True


PER_PLAY = ("points", "epa", "success")
"""Rates per offensive play, kept for and against each team."""
FEATURES = ("plays", "epa", "success", "pass_share")


@dataclass(frozen=True)
class GameFeatures:
    game_id: int
    total: float
    """The ``plays`` prediction: both sides' plays x points per play."""
    plays: float
    """Both sides' expected offensive plays."""
    epa: float
    """Both matchups' expected EPA per play (offense + opposing defense - league)."""
    success: float
    """Both matchups' expected success rate, the same way."""
    pass_share: float
    """Both teams' dropbacks per play."""
    home_games: int
    away_games: int

    def vector(self) -> list[float]:
        return [self.total, self.plays, self.epa, self.success, self.pass_share]


@dataclass
class _Team:
    offense: dict[str, _Sum] = field(default_factory=lambda: {k: _Sum() for k in PER_PLAY})
    defense: dict[str, _Sum] = field(default_factory=lambda: {k: _Sum() for k in PER_PLAY})
    tempo: _Sum = field(default_factory=_Sum)  # own plays / game
    allowed: _Sum = field(default_factory=_Sum)  # opponent plays / game
    passing: _Sum = field(default_factory=_Sum)  # own dropbacks / own play
    season: int | None = None
    games: int = 0

    def sums(self) -> list[_Sum]:
        return [
            *self.offense.values(),
            *self.defense.values(),
            self.tempo,
            self.allowed,
            self.passing,
        ]


@dataclass(frozen=True)
class _Rating:
    offense: dict[str, float]
    defense: dict[str, float]
    tempo: float
    allowed: float
    passing: float


_LEAGUE_PRIOR = {"points": 0.4, "epa": 0.1, "success": 0.42}


def _value(own: TeamPlays, key: str) -> float:
    return {"points": own.points, "epa": own.epa, "success": own.successes}[key]


def game_features(
    games: Sequence[EloGame], team_plays: Iterable[TeamPlays], params: CfbTotalsParams
) -> dict[int, GameFeatures]:
    """Every game's features from the games before it."""
    stats: dict[int, dict[int, TeamPlays]] = defaultdict(dict)
    for tp in team_plays:
        stats[tp.game_id][tp.team_id] = tp
    teams: dict[int, _Team] = {}
    league = {k: _Sum() for k in PER_PLAY}
    league_plays, league_pass = _Sum(), _Sum()
    league_season: int | None = None
    decay = math.pow(0.5, 1.0 / params.half_life)

    def team(tid: int, season: int) -> _Team:
        t = teams.setdefault(tid, _Team())
        if t.season is not None and t.season != season:
            for s in t.sums():
                s.scale(params.carryover)
        t.season = season
        return t

    out: dict[int, GameFeatures] = {}
    for g in sorted(games, key=lambda g: (g.commence_time, g.game_id)):
        if league_season is not None and league_season != g.season:
            for s in (*league.values(), league_plays, league_pass):
                s.scale(params.carryover)
        league_season = g.season
        lg = {k: league[k].mean(1.0, _LEAGUE_PRIOR[k]) for k in PER_PLAY}
        lplays = league_plays.mean(1.0, 68.0)
        lpass = league_pass.mean(1.0, 0.47)

        def rating(
            t: _Team, lg: dict[str, float] = lg, lplays: float = lplays, lpass: float = lpass
        ) -> _Rating:
            return _Rating(
                {k: t.offense[k].mean(params.prior_plays, lg[k]) for k in PER_PLAY},
                {k: t.defense[k].mean(params.prior_plays, lg[k]) for k in PER_PLAY},
                t.tempo.mean(params.prior_games, lplays),
                t.allowed.mean(params.prior_games, lplays),
                t.passing.mean(params.prior_plays, lpass),
            )

        home, away = team(g.home_id, g.season), team(g.away_id, g.season)
        h, a = rating(home), rating(away)
        home_plays = h.tempo + a.allowed - lplays
        away_plays = a.tempo + h.allowed - lplays

        def matchup(k: str, h: _Rating = h, a: _Rating = a, lg: dict[str, float] = lg) -> float:
            """Both sides' expected rate: offense + opposing defense - league."""
            return (h.offense[k] + a.defense[k] - lg[k]) + (a.offense[k] + h.defense[k] - lg[k])

        home_ppp = h.offense["points"] + a.defense["points"] - lg["points"]
        away_ppp = a.offense["points"] + h.defense["points"] - lg["points"]
        out[g.game_id] = GameFeatures(
            g.game_id,
            home_plays * home_ppp + away_plays * away_ppp,
            home_plays + away_plays,
            matchup("epa"),
            matchup("success"),
            h.passing + a.passing,
            home.games,
            away.games,
        )

        game = stats.get(g.game_id, {})
        own_h, own_a = game.get(g.home_id), game.get(g.away_id)
        if own_h is None or own_a is None:
            continue
        adjust = params.opponent_adjust
        for t, own, opp, o in ((home, own_h, own_a, a), (away, own_a, own_h, h)):
            for s in t.sums():
                s.scale(decay)
            for k in PER_PLAY:
                off_adj = (o.defense[k] - lg[k]) * own.plays if adjust else 0.0
                def_adj = (o.offense[k] - lg[k]) * opp.plays if adjust else 0.0
                t.offense[k].total += _value(own, k) - off_adj
                t.offense[k].weight += own.plays
                t.defense[k].total += _value(opp, k) - def_adj
                t.defense[k].weight += opp.plays
            t.tempo.total += own.plays - ((o.allowed - lplays) if adjust else 0.0)
            t.tempo.weight += 1.0
            t.allowed.total += opp.plays - ((o.tempo - lplays) if adjust else 0.0)
            t.allowed.weight += 1.0
            t.passing.total += own.dropbacks
            t.passing.weight += own.plays
            t.games += 1
        for own in (own_h, own_a):
            for k in PER_PLAY:
                league[k].total += _value(own, k)
                league[k].weight += own.plays
            league_plays.total += own.plays
            league_plays.weight += 1.0
            league_pass.total += own.dropbacks
            league_pass.weight += own.plays
    return out


def walk_forward(
    games: Sequence[EloGame], team_plays: Iterable[TeamPlays], params: CfbTotalsParams
) -> dict[int, TotalPrediction]:
    """The ``plays`` prediction for every game. ``possessions`` on the result is
    both sides' expected offensive plays."""
    return {
        gid: TotalPrediction(gid, f.plays, f.total, f.home_games, f.away_games)
        for gid, f in game_features(games, team_plays, params).items()
    }


# --------------------------------------------------------------------------- features


@dataclass(frozen=True)
class FeatureModel:
    """Least squares of the actual total on the ``plays`` total and FEATURES."""

    intercept: float
    coefs: tuple[float, ...]

    def predict(self, f: GameFeatures) -> float:
        return self.intercept + sum(c * x for c, x in zip(self.coefs, f.vector(), strict=True))


def fit_features(
    games: Sequence[EloGame], features: dict[int, GameFeatures], window: tuple[int, int]
) -> FeatureModel:
    """Fit on played games in ``window`` where both teams have MIN_GAMES of history."""
    x, y = [], []
    for g in games:
        f = features.get(g.game_id)
        if f is None or not g.played or not (window[0] <= g.season <= window[1]):
            continue
        if min(f.home_games, f.away_games) < MIN_GAMES:
            continue
        assert g.home_score is not None and g.away_score is not None
        x.append([1.0, *f.vector()])
        y.append(float(g.home_score + g.away_score))
    beta, *_ = np.linalg.lstsq(np.array(x), np.array(y), rcond=None)
    return FeatureModel(float(beta[0]), tuple(float(b) for b in beta[1:]))


def feature_predictions(
    features: dict[int, GameFeatures], model: FeatureModel
) -> dict[int, TotalPrediction]:
    return {
        gid: TotalPrediction(gid, f.plays, model.predict(f), f.home_games, f.away_games)
        for gid, f in features.items()
    }


# --------------------------------------------------------------------------- backtests

HALF_LIVES = (4.0, 6.0, 10.0, 16.0)
CARRYOVERS = (0.3, 0.5, 0.7)
OPPONENT_ADJUST = (True, False)


def _rmse(rows: Sequence[TotalRow], cal: Calibration) -> float:
    errors = [(cal.points(r.predicted) - r.actual) ** 2 for r in rows]
    return math.sqrt(sum(errors) / len(errors))


@dataclass(frozen=True)
class CfbTotalsBacktest:
    params: CfbTotalsParams
    calibration: Calibration
    anchored: MarketAnchoredModel
    train: TotalsReport
    validate: TotalsReport
    grid: list[tuple[CfbTotalsParams, float]]
    """Every candidate with its TRAIN error of the calibrated total."""


def backtest(
    games: Sequence[EloGame],
    team_plays: Sequence[TeamPlays],
    closes: dict[int, ReportedLine],
    train: tuple[int, int],
    validate: tuple[int, int],
) -> CfbTotalsBacktest:
    """The ``plays`` prediction alone: pick the parameters by TRAIN error, fit the
    calibration and the anchored model on TRAIN, score TRAIN and VALIDATE. Only
    ``games`` passed in are read: ratings start cold at the first of them."""
    best = None
    grid = []
    for hl, co, adj in itertools.product(HALF_LIVES, CARRYOVERS, OPPONENT_ADJUST):
        params = CfbTotalsParams(half_life=hl, carryover=co, opponent_adjust=adj)
        preds = walk_forward(games, team_plays, params)
        rows = rows_for(games, preds, closes, train, min_games=MIN_GAMES)
        cal = fit_calibration(rows)
        rmse = _rmse(rows, cal)
        grid.append((params, rmse))
        if best is None or rmse < best[0]:
            best = (rmse, params, preds, cal, rows)
    assert best is not None
    _, params, preds, cal, train_rows = best
    anchored = fit_anchored(train_rows, cal)
    return CfbTotalsBacktest(
        params,
        cal,
        anchored,
        evaluate(train_rows, cal, anchored),
        evaluate(rows_for(games, preds, closes, validate, min_games=MIN_GAMES), cal, anchored),
        grid,
    )


@dataclass(frozen=True)
class VariantResult:
    name: str
    params: CfbTotalsParams
    calibration: Calibration
    anchored: MarketAnchoredModel
    model: FeatureModel | None
    train: TotalsReport
    validate: TotalsReport
    holdout: TotalsReport | None
    """Scored only for the chosen variant, and only when a holdout is asked for."""


@dataclass(frozen=True)
class CfbTotalsStudy:
    variants: dict[str, VariantResult]
    chosen: str
    """The variant with the lower VALIDATE error."""


def study(
    games: Sequence[EloGame],
    team_plays: Sequence[TeamPlays],
    closes: dict[int, ReportedLine],
    train: tuple[int, int],
    validate: tuple[int, int],
    holdout: tuple[int, int] | None = None,
) -> CfbTotalsStudy:
    """Both variants: each picks its parameters by TRAIN error and fits everything
    on TRAIN. VALIDATE chooses between them; ``holdout`` is read for the chosen
    variant only, after that choice."""
    best: dict[str, tuple[float, CfbTotalsParams, dict[int, TotalPrediction], FeatureModel | None]]
    best = {}
    for hl, co, adj in itertools.product(HALF_LIVES, CARRYOVERS, OPPONENT_ADJUST):
        params = CfbTotalsParams(half_life=hl, carryover=co, opponent_adjust=adj)
        features = game_features(games, team_plays, params)
        model = fit_features(games, features, train)
        candidates: dict[str, tuple[dict[int, TotalPrediction], FeatureModel | None]] = {
            "plays": (
                {
                    gid: TotalPrediction(gid, f.plays, f.total, f.home_games, f.away_games)
                    for gid, f in features.items()
                },
                None,
            ),
            "features": (feature_predictions(features, model), model),
        }
        for name, (preds, fitted) in candidates.items():
            rows = rows_for(games, preds, closes, train, min_games=MIN_GAMES)
            rmse = _rmse(rows, fit_calibration(rows))
            if name not in best or rmse < best[name][0]:
                best[name] = (rmse, params, preds, fitted)

    fitted_variants = {}
    for name, (_, params, preds, fitted) in best.items():
        train_rows = rows_for(games, preds, closes, train, min_games=MIN_GAMES)
        cal = fit_calibration(train_rows)
        anchored = fit_anchored(train_rows, cal)
        validate_rows = rows_for(games, preds, closes, validate, min_games=MIN_GAMES)
        fitted_variants[name] = (
            params,
            cal,
            anchored,
            fitted,
            preds,
            evaluate(train_rows, cal, anchored),
            evaluate(validate_rows, cal, anchored),
        )
    chosen = min(fitted_variants, key=lambda n: fitted_variants[n][6].rmse)
    variants = {}
    for name, (params, cal, anchored, fitted, preds, tr, va) in fitted_variants.items():
        held = None
        if holdout is not None and name == chosen:
            rows = rows_for(games, preds, closes, holdout, min_games=MIN_GAMES)
            held = evaluate(rows, cal, anchored)
        variants[name] = VariantResult(name, params, cal, anchored, fitted, tr, va, held)
    return CfbTotalsStudy(variants, chosen)
