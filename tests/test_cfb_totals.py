from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from ttk.models.elo import EloGame
from ttk.research.cfb_totals import CfbTotalsParams, TeamPlays, load_team_plays, walk_forward

T0 = datetime(2024, 9, 7, tzinfo=UTC)
NO_PRIOR = CfbTotalsParams(prior_plays=1e-9, prior_games=1e-9, opponent_adjust=False)


def game(gid: int, home: int, away: int, week: int, season: int = 2024) -> EloGame:
    return EloGame(gid, season, T0 + timedelta(weeks=week), home, away, False, 28, 21)


def test_predictions_use_only_earlier_games() -> None:
    games = [game(1, 1, 2, 0), game(2, 1, 2, 1), game(3, 1, 2, 2)]
    stats = [
        TeamPlays(1, 1, 80, 40),
        TeamPlays(1, 2, 60, 24),
        TeamPlays(2, 1, 70, 21),
        TeamPlays(2, 2, 70, 21),
    ]
    preds = walk_forward(games, stats, NO_PRIOR)
    # Game 2 sees only game 1: team 1 ran 80 plays for 40, team 2 ran 60 for 24.
    lplays = (80 + 60 + 68) / 3  # league plays per team-game, prior one game at 68
    lp = (40 + 24 + 0.4) / (140 + 1)  # league points per play, prior one play at 0.4
    home_plays = 80 + 80 - lplays  # team 1's tempo + team 2's plays allowed
    away_plays = 60 + 60 - lplays
    home_ppp = 40 / 80 + 40 / 80 - lp  # team 1's offense + team 2's defense
    away_ppp = 24 / 60 + 24 / 60 - lp
    assert preds[2].possessions == pytest.approx(home_plays + away_plays)
    assert preds[2].total == pytest.approx(home_plays * home_ppp + away_plays * away_ppp)
    assert preds[1].home_games == 0 and preds[2].home_games == 1 and preds[3].home_games == 2
    # Changing a later game never changes an earlier prediction.
    changed = [*stats[:2], TeamPlays(2, 1, 70, 63), TeamPlays(2, 2, 70, 0)]
    later = walk_forward(games, changed, NO_PRIOR)
    assert later[2] == preds[2] and later[3] != preds[3]


def test_opponent_adjustment_credits_a_soft_defense() -> None:
    # A low-scoring game sets the league; teams 1 and 2 each score 49 on team 3, then meet.
    games = [game(9, 4, 5, 0), game(1, 1, 3, 0), game(2, 2, 3, 1), game(3, 1, 2, 2)]
    stats = [
        TeamPlays(9, 4, 70, 14),
        TeamPlays(9, 5, 70, 14),
        TeamPlays(1, 1, 70, 49),
        TeamPlays(1, 3, 70, 14),
        TeamPlays(2, 2, 70, 49),
        TeamPlays(2, 3, 70, 14),
    ]
    plain = walk_forward(games, stats, CfbTotalsParams(opponent_adjust=False))
    adjusted = walk_forward(games, stats, CfbTotalsParams(opponent_adjust=True))
    assert adjusted[3].total < plain[3].total  # team 2's points came partly from team 3


def test_a_new_season_keeps_part_of_the_rating() -> None:
    games = [game(1, 1, 2, 0), game(2, 1, 2, 1, season=2025)]
    stats = [TeamPlays(1, 1, 80, 56), TeamPlays(1, 2, 60, 7)]
    kept = walk_forward(games, stats, CfbTotalsParams(carryover=0.9))
    dropped = walk_forward(games, stats, CfbTotalsParams(carryover=0.1))
    # More carryover leaves the prediction further from the league average.
    assert kept[2].possessions != pytest.approx(dropped[2].possessions)
    assert kept[2].home_games == 1


def test_load_team_plays_needs_both_teams_and_a_final(session_factory: Any) -> None:
    from ttk.db.models import Game, Team, TeamGameStat

    def stat(game_id: int, team_id: int, plays: int) -> TeamGameStat:
        return TeamGameStat(
            game_id=game_id,
            team_id=team_id,
            provider="cfbd",
            plays=plays,
            epa_total=0.0,
            successes=0,
            dropbacks=0,
            dropback_epa_total=0.0,
            rushes=0,
            rush_epa_total=0.0,
        )

    with session_factory() as s:
        home, away = Team(sport="CFB", name="Home"), Team(sport="CFB", name="Away")
        s.add_all([home, away])
        s.flush()

        def add(season: int, status: str, hs: int | None, aws: int | None) -> Game:
            g = Game(
                sport="CFB",
                season=season,
                home_team_id=home.id,
                away_team_id=away.id,
                commence_time=T0,
                status=status,
                home_score=hs,
                away_score=aws,
            )
            s.add(g)
            s.flush()
            return g

        full = add(2024, "FINAL", 31, 17)
        one_sided = add(2024, "FINAL", 10, 3)
        unplayed = add(2025, "SCHEDULED", None, None)
        old = add(2023, "FINAL", 21, 20)
        s.add_all(
            [
                stat(full.id, home.id, 72),
                stat(full.id, away.id, 61),
                stat(one_sided.id, home.id, 70),
                stat(unplayed.id, home.id, 70),
                stat(unplayed.id, away.id, 70),
                stat(old.id, home.id, 70),
                stat(old.id, away.id, 70),
            ]
        )
        s.commit()
        rows = load_team_plays(s, (2024, 2025))
        by_team = {r.team_id: r for r in rows}
        assert {r.game_id for r in rows} == {full.id}
        assert (by_team[home.id].plays, by_team[home.id].points) == (72.0, 31.0)
        assert (by_team[away.id].plays, by_team[away.id].points) == (61.0, 17.0)


def test_features_use_only_earlier_games() -> None:
    from ttk.research.cfb_totals import FeatureModel, feature_predictions, game_features

    games = [game(1, 1, 2, 0), game(2, 1, 2, 1), game(3, 1, 2, 2)]
    stats = [
        TeamPlays(1, 1, 80, 40, epa=16.0, successes=40, dropbacks=48),
        TeamPlays(1, 2, 60, 24, epa=-6.0, successes=21, dropbacks=18),
        TeamPlays(2, 1, 70, 21, epa=0.0, successes=28, dropbacks=35),
        TeamPlays(2, 2, 70, 21, epa=0.0, successes=28, dropbacks=35),
    ]
    feats = game_features(games, stats, NO_PRIOR)
    # Game 2 sees only game 1. Each offense's EPA per play is also what the other
    # defense allowed: 16/80 and -6/60, each counted twice, less the league twice.
    league_epa = (16.0 - 6.0 + 0.1) / 141  # prior: one play at 0.1
    assert feats[2].epa == pytest.approx(2 * (16 / 80) + 2 * (-6 / 60) - 2 * league_epa)
    assert feats[2].pass_share == pytest.approx(48 / 80 + 18 / 60)
    changed = [*stats[:2], TeamPlays(2, 1, 70, 21, epa=30.0), TeamPlays(2, 2, 70, 21, epa=-30.0)]
    assert game_features(games, changed, NO_PRIOR)[2] == feats[2]

    model = FeatureModel(3.0, (1.0, 0.5, 0.0, 0.0, 0.0))
    assert feature_predictions(feats, model)[2].total == pytest.approx(
        3.0 + feats[2].total + 0.5 * feats[2].plays
    )


def test_fit_features_reads_only_its_window_and_teams_with_history() -> None:
    from ttk.research.cfb_totals import GameFeatures, fit_features

    def played(gid: int, season: int, total: int) -> EloGame:
        return EloGame(gid, season, T0 + timedelta(days=gid), 1, 2, False, total - 20, 20)

    # 2024: the total is 5 + 2 x the plays total + the expected plays.
    games, feats = [], {}
    for i in range(1, 13):
        base, plays = 20 + 2 * i, 120 + (i * 7) % 11
        games.append(played(i, 2024, 5 + 2 * base + plays))
        feats[i] = GameFeatures(i, float(base), float(plays), 0.2, 0.9, 0.9, 5, 5)
    # Ignored: a team short of history, and a later season, both far off that line.
    games += [played(13, 2024, 300), played(14, 2025, 300)]
    feats[13] = GameFeatures(13, 30.0, 125.0, 0.2, 0.9, 0.9, 5, 3)
    feats[14] = GameFeatures(14, 30.0, 125.0, 0.2, 0.9, 0.9, 5, 5)
    model = fit_features(games, feats, (2024, 2024))
    for g in games[:12]:
        assert g.home_score is not None and g.away_score is not None
        assert model.predict(feats[g.game_id]) == pytest.approx(g.home_score + g.away_score)
