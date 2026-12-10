"""Player props: each prop's market line next to the player's hit rate against it."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime, time, timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query, Request
from sqlalchemy.orm import Session

from ttk.api.common import EASTERN, SessionDep
from ttk.db.models import utcnow
from ttk.domain import Sport
from ttk.research import nba_props as nb
from ttk.research import prop_matchup as mu
from ttk.services.player_props import props_for_games, upcoming_games
from ttk.services.prop_forward import (
    PropModel,
    load_games,
    load_model,
    model_view,
    prop_versions,
    sport_of,
)

router = APIRouter()

ANCHORED_KINDS = (nb.ANCHORED_KIND, nb.MARKET_ANCHORED_KIND, mu.ANCHORED_KIND)


PROP_MODEL_TTL = timedelta(hours=6)


def _prop_model(app: Any, session: Session, sport: Sport) -> tuple[str, PropModel] | None:
    """The sport's newest market-anchored prop model, loaded once and kept
    ``PROP_MODEL_TTL`` (its state - the players' games - moves on). The stand-alone
    models overstate their leans (forward tests: about a tenth to a quarter of a lean
    holds up), so one is shown only while the sport has no anchored model; an anchored
    model gives no chance on a prop it found no lean worth keeping on."""
    cache: dict[Sport, tuple[datetime, tuple[str, PropModel] | None]] = getattr(
        app.state, "prop_models", {}
    )
    app.state.prop_models = cache
    cached = cache.get(sport)
    if cached is not None and utcnow() - cached[0] < PROP_MODEL_TTL:
        return cached[1]
    versions = [v for v in prop_versions(session) if sport_of(v.artifact or {}) == sport]
    if not versions:
        cache[sport] = (utcnow(), None)
        return None
    anchored = [v for v in versions if (v.artifact or {}).get("kind") in ANCHORED_KINDS]
    matchup = [v for v in versions if (v.artifact or {}).get("kind") == "nfl_prop_matchup"]
    version = (anchored or matchup or versions)[-1]
    loaded = (
        f"{version.name} {version.version}",
        load_model(version.artifact or {}, load_games(session, sport)),
    )
    cache[sport] = (utcnow(), loaded)
    return loaded


@router.get("/api/props")
def player_props(
    request: Request,
    session: SessionDep,
    day: Annotated[date | None, Query(alias="date")] = None,
    sport: Annotated[Sport | None, Query()] = None,
    kind: Annotated[Literal["main", "milestones"], Query()] = "main",
) -> dict[str, object]:
    """Props for one US Eastern day's games (default: games in the next 36 hours),
    from each game's latest pre-game pull (24 h and 1 h before kickoff)."""
    if day is not None:
        start = datetime.combine(day, time(0), tzinfo=EASTERN)
        end = start + timedelta(days=1)
    else:
        start = utcnow()
        end = start + timedelta(hours=36)
    games = upcoming_games(session, start, end, str(sport) if sport else None)
    rows = props_for_games(session, games, milestones=kind == "milestones")
    by_id = {g.id: g for g in games}
    names = []
    for model_sport in (Sport.NFL, Sport.NBA):
        if not any(r.sport == model_sport for r in rows):
            continue
        loaded = _prop_model(request.app, session, model_sport)
        if loaded is None:
            continue
        name, model = loaded
        names.append(name)
        for r in rows:
            if r.sport != model_sport or r.player_id is None or r.opponent_id is None:
                continue
            view = model_view(
                model,
                r.player_id,
                r.market,
                r.line,
                by_id[r.game_id],
                r.opponent_id,
                r.over_probability,
            )
            if view is None:
                continue
            r.model_name, r.model_over, r.model_mean = name, view.p_over, view.mean
            r.defense_factor = getattr(view, "defense_factor", None)
    return {
        "date": day.isoformat() if day else None,
        "kind": kind,
        "games": len(games),
        "props": [
            {
                **asdict(r),
                "season_over_share": r.season.over_share if r.season else None,
                "last10_over_share": r.last10.over_share if r.last10 else None,
            }
            for r in rows
        ],
        "model": ", ".join(names) or None,
        "note": (
            "Hit rates describe past games; the prop model is in testing (it has not "
            "beaten the market), so none of these is a recommendation. Its chance is the "
            "market's, moved by the share of the model's lean that has held up."
        ),
    }
