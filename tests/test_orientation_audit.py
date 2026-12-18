from datetime import timedelta

import pytest
from sqlalchemy import delete, select
from sqlalchemy.exc import DatabaseError
from sqlalchemy.orm import Session, sessionmaker

from test_forward import KICK, model, odds
from ttk.db.models import ForwardExclusion, ForwardExclusionReversal, Game, ReportedLine
from ttk.domain import GameStatus
from ttk.providers.espn_odds import BookLine
from ttk.services.espn_history_import import orient
from ttk.services.forward_test import scored_rows, snapshot
from ttk.services.orientation_audit import exclude_flipped, is_mirrored, restore_misjudged


def test_is_mirrored() -> None:
    assert is_mirrored(-11.5, 11.0) and is_mirrored(7.0, -7.5)
    assert not is_mirrored(-11.5, -11.0)  # same team favored, the line moved
    assert not is_mirrored(-1.5, 1.0)  # near pick'em: not judged


def _final(sf: sessionmaker[Session], game_id: int, espn_home_spread: float) -> None:
    with sf() as s:
        g = s.get_one(Game, game_id)
        g.status, g.home_score, g.away_score = GameStatus.FINAL, 24, 20
        s.add(
            ReportedLine(game_id=game_id, provider="espn:draftkings", home_spread=espn_home_spread)
        )
        s.commit()


@pytest.mark.parametrize(("espn", "excluded"), [(3.5, True), (-3.0, False)])
def test_records_on_a_reversed_line_are_excluded_from_scoring(
    session_factory: sessionmaker[Session], espn: float, excluded: bool
) -> None:
    # Our record: home -3.5. ESPN's close +3.5 (the mirror) or -3.0 (agrees).
    now = KICK - timedelta(hours=20)
    game_id = odds(session_factory, now - timedelta(minutes=5))
    with session_factory() as s:
        snapshot(s, [model(s)], now=now)
        s.commit()
    _final(session_factory, game_id, espn)
    with session_factory() as s:
        assert len(scored_rows(s)) == 1
        dry = exclude_flipped(s)
        assert len(dry) == int(excluded) and not s.scalars(select(ForwardExclusion)).all()
        exclude_flipped(s, apply=True)
        s.commit()
        assert len(scored_rows(s)) == (0 if excluded else 1)
        assert exclude_flipped(s) == []  # nothing left to exclude
        if excluded:
            with pytest.raises(DatabaseError):  # append-only
                s.execute(delete(ForwardExclusion))
                s.flush()


def test_exclusion_is_reversed_once_the_close_is_corrected(
    session_factory: sessionmaker[Session],
) -> None:
    now = KICK - timedelta(hours=20)
    game_id = odds(session_factory, now - timedelta(minutes=5))
    with session_factory() as s:
        snapshot(s, [model(s)], now=now)
        s.commit()
    _final(session_factory, game_id, 3.5)  # ESPN's close, on the wrong team
    with session_factory() as s:
        exclude_flipped(s, apply=True)
        assert restore_misjudged(s) == []  # the close still says mirrored
        s.scalars(select(ReportedLine)).one().home_spread = -3.5
        s.flush()
        assert len(restore_misjudged(s)) == 1 and scored_rows(s) == []  # dry run
        restore_misjudged(s, apply=True)
        s.commit()
        assert len(scored_rows(s)) == 1
        assert s.scalars(select(ForwardExclusion)).one()  # the mark itself stays
        assert restore_misjudged(s) == [] and exclude_flipped(s) == []
        with pytest.raises(DatabaseError):  # append-only
            s.execute(delete(ForwardExclusionReversal))
            s.flush()


def _line(moment: str, spread: float) -> BookLine:
    return BookLine(
        book="draftkings",
        moment=moment,
        home_spread=spread,
        home_spread_odds=-115,
        away_spread_odds=-105,
        total=140.5,
        over_odds=-110,
        under_odds=-110,
        home_moneyline=-300,
        away_moneyline=240,
    )


def test_espn_lines_are_stored_on_our_home_team() -> None:
    close = _line("close", -7.5)
    assert orient([close], swapped=False) == [close]
    (ours,) = orient([close], swapped=True)
    assert (ours.home_spread, ours.home_spread_odds, ours.home_moneyline) == (7.5, -105, 240)
    assert (ours.away_spread_odds, ours.away_moneyline, ours.total) == (-115, -300, 140.5)
    # An opener from before ESPN reversed the game is already on our home team.
    before, after = _line("open", 5.5), _line("open", -6.5)
    assert [x.home_spread for x in orient([close, before], swapped=True)] == [7.5, 5.5]
    assert [x.home_spread for x in orient([close, after], swapped=True)] == [7.5, 6.5]
