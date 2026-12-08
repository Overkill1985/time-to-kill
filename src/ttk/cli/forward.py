"""Forward tests: freeze, snapshot, run, report; the Performance Lab."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from ttk.cli._common import (
    Handler,
    _alerts,
    _weekly_summary,
)
from ttk.config import Settings
from ttk.domain import Sport


def _forward(args: argparse.Namespace, settings: Settings) -> int:
    import time

    from ttk.db.models import utcnow
    from ttk.db.session import make_engine, make_session_factory
    from ttk.services.forward_models import (
        INJURY_SUBSTITUTION,
        build_forward_models,
        freeze_and_register,
        refresh_inputs,
    )
    from ttk.services.forward_test import (
        forward_counts,
        forward_report,
        score_finished,
        snapshot,
    )

    factory = make_session_factory(make_engine(settings.database_url))
    if args.command == "forward-freeze":
        with factory() as session:
            rows, checked, _ = freeze_and_register(
                session,
                args.sport,
                args.feature_set,
                label=args.label,
                live_substitution=INJURY_SUBSTITUTION if args.injury_substitution else None,
            )
            session.commit()
        for row in rows:
            print(
                f"registered {row.name} {row.version} "
                f"(DEVELOPMENT, validation log loss {row.log_loss or 0:.4f})"
            )
        print(f"verified: the frozen model reproduces the backtest on {checked} validation games")
        return 0
    if args.command == "forward-freeze-totals":
        from ttk.services.forward_models import freeze_totals_and_register

        with factory() as session:
            rows, checked, result = freeze_totals_and_register(session, args.sport)
            session.commit()
        v = result.validate
        for row in rows:
            print(f"registered {row.name} {row.version} (DEVELOPMENT)")
        print(
            f"verified: the frozen model reproduces VALIDATE on {checked} games "
            f"(error {v.rmse:.2f} vs closing total {v.market_rmse:.2f})"
        )
        return 0
    if args.command == "prop-model-freeze":
        from ttk.services.prop_forward import (
            freeze_anchored_and_register,
            freeze_matchup_and_register,
            freeze_nba_and_register,
            freeze_nfl_anchored_and_register,
            freeze_shrunk_and_register,
            freeze_starter_and_register,
            snapshot_pulls,
        )
        from ttk.services.prop_forward import freeze_and_register as freeze_props

        with factory() as session:
            if args.model == "nba-anchored-stats":
                from ttk.services.prop_forward import freeze_nba_market_anchored_and_register

                prop_row, stat_fit = freeze_nba_market_anchored_and_register(session)
                session.commit()
                print(
                    f"registered {prop_row.name} {prop_row.version} (DEVELOPMENT) from "
                    f"{stat_fit.props} decided props {stat_fit.window[0]}..{stat_fit.window[1]}"
                )
                for market, w in stat_fit.weights.items():
                    print(f"  {market}: weight {w:.3f} (se {stat_fit.weight_se[market]:.3f})")
                c = stat_fit.check
                if c:
                    print(
                        f"  time split, last {c['props_last_part']:.0f} props log loss: per stat "
                        f"{c['per_stat']:.5f}, pooled weight {c['pooled_weight']:.3f} "
                        f"{c['pooled']:.5f}, market {c['market']:.5f}"
                    )
                for line in snapshot_pulls(session):
                    print(line)
                session.commit()
                return 0
            if args.model in ("nba-anchored", "nfl-anchored"):
                freeze_anchored = (
                    freeze_anchored_and_register
                    if args.model == "nba-anchored"
                    else freeze_nfl_anchored_and_register
                )
                prop_row, anchored_fit = freeze_anchored(session)
                session.commit()
                print(
                    f"weight {anchored_fit.weight:.3f} (se {anchored_fit.weight_se:.3f}) from "
                    f"{anchored_fit.props} decided props {anchored_fit.window[0]}.."
                    f"{anchored_fit.window[1]}; registered {prop_row.name} {prop_row.version} "
                    "(DEVELOPMENT)"
                )
                c = anchored_fit.check
                if c:
                    print(
                        f"  time split: weight {c['weight_first_part']:.3f} on the first part; "
                        f"last {c['props_last_part']:.0f} props log loss anchored "
                        f"{c['anchored']:.4f}, base {c['base']:.4f}, market {c['market']:.4f}"
                    )
                for line in snapshot_pulls(session):
                    print(line)
                session.commit()
                return 0
            if args.model == "starter":
                prop_row, factors, checks = freeze_starter_and_register(session)
                session.commit()
                print(
                    "starter factors (TRAIN full games): "
                    + ", ".join(f"{m.removeprefix('player_')} {f:.3f}" for m, f in factors.items())
                )
                for check in checks:
                    print(
                        f"  {check.market:26s} VALIDATE n={check.games:4d}: actual/model "
                        f"{check.ratio_before:.3f} -> {check.ratio_after:.3f}; log-lik "
                        f"{check.log_lik_before:.4f} -> {check.log_lik_after:.4f} "
                        f"(z {check.z:+.1f})"
                    )
                print(f"registered {prop_row.name} {prop_row.version} (DEVELOPMENT)")
                for line in snapshot_pulls(session):
                    print(line)
                session.commit()
                return 0
            if args.model == "nba":
                prop_row, nba_fit = freeze_nba_and_register(session)
                session.commit()
                fitted = f"{nba_fit.usage}, {nba_fit.defense}, " + ", ".join(
                    f"{m.removeprefix('player_')} shrink {f.shrink:g} beta {f.beta:g} "
                    f"phi {f.dist.phi:.2f}"
                    for m, f in nba_fit.fits.items()
                )
                for pv in nba_fit.validate_matchup:
                    print(
                        f"  {pv.market:32s} vs no opponent n={pv.games:6d}: "
                        f"{pv.log_lik:.4f} vs {pv.baseline_log_lik:.4f} (z {pv.z:+.1f})"
                    )
                validation, against = nba_fit.validate, "season average"
            elif args.model == "shrunk":
                prop_row, matchup_fit = freeze_shrunk_and_register(session)
                session.commit()
                fitted = f"shrink {matchup_fit.shrink}, beta {matchup_fit.beta}"
                validation, against = matchup_fit.validate, "v0.2"
            elif args.model == "matchup":
                prop_row, matchup_fit = freeze_matchup_and_register(session)
                session.commit()
                fitted = f"{matchup_fit.defense}, beta {matchup_fit.beta}"
                validation, against = matchup_fit.validate, "v0.1"
            else:
                prop_row, usage_fit = freeze_props(session)
                session.commit()
                fitted = str(usage_fit.params)
                validation, against = usage_fit.validate, "season average"
            print(
                f"fitted on {fitted}; registered {prop_row.name} {prop_row.version} (DEVELOPMENT)"
            )
            for pv in validation:
                print(
                    f"  {pv.market:26s} validation n={pv.games:5d}: "
                    f"log-likelihood {pv.log_lik:.4f} "
                    f"vs {against} {pv.baseline_log_lik:.4f} (z {pv.z:+.1f})"
                )
            for line in snapshot_pulls(session):
                print(line)
            session.commit()
        return 0
    if args.command == "prop-report":
        from ttk.services.prop_forward import prop_report, prop_versions

        with factory() as session:
            for version in prop_versions(session):
                r = prop_report(session, version)
                print(f"{r.model}: {r.recorded} props recorded, {r.decided} decided")
                for ps in r.scores:
                    if not ps.decided:
                        continue
                    z = f"z {ps.z:+.1f}" if ps.z is not None else "z needs 100"
                    print(
                        f"  {ps.label:26s} {ps.decided:5d}: model {ps.model_log_loss:.4f} vs "
                        f"market {ps.market_log_loss:.4f} ({ps.paired_diff:+.4f}, {z})"
                    )
                moved = r.moved_toward + r.moved_away
                if moved:
                    print(
                        f"  lines that moved 24 h -> 1 h: {r.moved_toward} toward the model, "
                        f"{r.moved_away} away"
                    )
        return 0
    if args.command == "forward-freeze-opener":
        from ttk.services.forward_models import register_opener

        with factory() as session:
            row = register_opener(session, args.model, args.hours)
            session.commit()
        print(
            f"registered {row.name} {row.version} (DEVELOPMENT): snapshot once per game, the "
            f"first fresh line within {args.hours} h of tip"
        )
        return 0
    if args.command == "forward-freeze-nfl-wind":
        from ttk.providers.nflverse import NflverseProvider
        from ttk.services.forward_models import freeze_nfl_wind_and_register

        csv_rows = NflverseProvider().fetch_rows()
        with factory() as session:
            row, wind = freeze_nfl_wind_and_register(session, csv_rows)
            session.commit()
        m, wv = wind.model, wind.validation
        print(
            f"fitted on {wind.train_games} outdoor training games: "
            f"{m.wind_coef:+.3f} points per mph around {m.wind_ref:.1f} mph, sigma {m.sigma:.2f}"
        )
        print(
            f"validation ({wv.games} games): error {wv.rmse_line:.3f} -> {wv.rmse_model:.3f} "
            f"(z {wv.rmse_z:+.2f}); log loss vs market on {wv.priced} priced games: "
            f"{wv.log_loss_market or 0:.4f} -> {wv.log_loss_model or 0:.4f} "
            f"(z {wv.log_loss_z or 0:+.2f})"
        )
        print(f"registered {row.name} {row.version} (DEVELOPMENT)")
        return 0
    if args.command == "forward-freeze-ml":
        from ttk.services.forward_models import freeze_moneyline

        with factory() as session:
            rows, ml_scores = freeze_moneyline(session, args.sport, label=args.label)
            session.commit()
        for row in rows:
            vs = ml_scores[row.artifact["moneyline_variant"] if row.artifact else ""]
            print(
                f"registered {row.name} {row.version} (DEVELOPMENT; validation {vs.games} games, "
                f"log loss {vs.log_loss:.4f} vs moneyline market {vs.market_log_loss:.4f}, "
                f"z {vs.z:+.2f})"
            )
        return 0
    if args.command == "forward-report" and args.by_games_played:
        from ttk.services.early_season import games_played_split

        with factory() as session:
            buckets = games_played_split(session, args.sport)
        for bucket in buckets:
            z = "n/a" if bucket.z is None else f"{bucket.z:+.1f}"
            diff = "n/a" if bucket.paired_diff is None else f"{bucket.paired_diff:+.4f}"
            pts = (
                ""
                if bucket.points_vs_close is None
                else f", points vs close {bucket.points_vs_close:+.2f} (n={bucket.points_n})"
            )
            print(
                f"{bucket.model:40s} {bucket.horizon_hours:>3} h  {bucket.bucket:11s} "
                f"{bucket.decided:4d} decided, {bucket.wins}-{bucket.losses}, "
                f"log loss vs market {diff} (z {z}){pts}"
            )
        if not buckets:
            print("No finished games with forward snapshots yet.")
        return 0
    if args.command == "forward-report":
        with factory() as session:
            score_finished(session)
            session.commit()
            for name, total, finished in forward_counts(session):
                print(f"{name}: {total} snapshots, {finished} on finished games")
            scores = forward_report(session, args.sport)
        for sc in scores:
            if not sc.decided:
                continue
            z = f"{sc.z:+.1f}" if sc.z is not None else "n/a"
            print(
                f"\n{sc.model}, {sc.horizon_hours} h before kickoff: {sc.decided} decided games\n"
                f"  log loss model {sc.model_log_loss:.4f} vs market {sc.market_log_loss:.4f} "
                f"(diff {sc.paired_diff:+.4f}, z {z})"
            )
            if sc.price_clv:
                avg = sum(sc.price_clv) / len(sc.price_clv)
                print(f"  price CLV at the same number {avg:+.2%} (n={len(sc.price_clv)})")
            if sc.points_vs_close:
                avg = sum(sc.points_vs_close) / len(sc.points_vs_close)
                print(f"  points vs the closing main line {avg:+.2f} (n={len(sc.points_vs_close)})")
            for b in sc.bets:
                roi = "n/a" if b.roi is None else f"{b.roi:+.1%}"
                print(
                    f"    edge >= {b.min_edge:.0%}: bets={b.bets} "
                    f"W-L-P={b.wins}-{b.losses}-{b.pushes} units={b.units:+.1f} ROI={roi}"
                )
        if not any(sc.decided for sc in scores):
            print("No finished games with forward snapshots yet.")
        return 0

    books = settings.bettable_book_keys()
    loop = args.command == "forward-run"
    rebuild_every = 6 * 3600
    log_file = None
    if getattr(args, "log", None) is not None:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        log_file = args.log.open("a", encoding="utf-8")

    def emit(message: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
        if log_file is not None:
            log_file.write(line + "\n")
            log_file.flush()
        if sys.stdout is not None:  # None under pythonw (the scheduled task)
            print(line, flush=True)

    models, built_at = None, 0.0
    try:
        while True:
            started = time.monotonic()
            try:
                with factory() as session:
                    if models is None or time.monotonic() - built_at > rebuild_every:
                        if args.refresh_inputs:
                            key = settings.cfbd_api_key
                            for step in refresh_inputs(
                                factory,
                                now=utcnow(),
                                cfbd_api_key=key.get_secret_value() if key else None,
                            ):
                                emit(step)
                        models = build_forward_models(session)
                        built_at = time.monotonic()
                        session.commit()
                        emit("models: " + ", ".join(m.version.name for m in models))
                    stats = snapshot(session, models, bettable_books=books)
                    session.commit()
                    scored = score_finished(session)
                    session.commit()
                emit(
                    f"forward snapshots: {stats.written} written, skipped {dict(stats.skipped)}; "
                    f"{scored} finished scored"
                )
                if loop:
                    _weekly_summary(settings, factory, emit)
                    _alerts(settings, factory, emit)
            except Exception:
                if not loop:
                    raise
                import traceback

                emit("forward pass failed; retrying next pass:\n" + traceback.format_exc())
            if not loop:
                return 0
            time.sleep(max(args.loop_minutes * 60 - (time.monotonic() - started), 0))
    finally:
        if log_file is not None:
            log_file.close()


def _lab(args: argparse.Namespace, settings: Settings) -> int:
    from ttk.db.session import make_engine, make_session_factory
    from ttk.services.performance_lab import lab_choices, performance_lab

    def num(x: float | None, fmt: str) -> str:
        return "n/a" if x is None else format(x, fmt)

    factory = make_session_factory(make_engine(settings.database_url))
    with factory() as session:
        choices = [
            c
            for c in lab_choices(session)
            if (args.model is None or c["model"] == args.model)
            and (args.horizon is None or c["horizon_hours"] == args.horizon)
        ]
        if not choices:
            print("No finished games with forward snapshots for that model/horizon yet.")
            return 0
        for c in choices:
            lab = performance_lab(session, c["model"], c["horizon_hours"])
            print(
                f"\n{lab['model']}, {lab['horizon_hours']} h before kickoff: {lab['games']} games"
            )
            print("  model P(side) >=   bets  record     ROI (+/- SE)      hit / break-even  CLV")
            for t in lab["thresholds"]:
                flag = "" if t["enough"] else "  (too few)"
                print(
                    f"  {t['min_probability']:>16.0%}  {t['bets']:>5}  "
                    f"{t['wins']}-{t['losses']}-{t['pushes']:<5}  "
                    f"{num(t['roi'], '+.1%'):>7} (+/- {num(t['roi_se'], '.1%')})  "
                    f"{num(t['hit_rate'], '.1%')} / {num(t['break_even'], '.1%')}  "
                    f"{num(t['avg_clv'], '+.2%')}{flag}"
                )
            print("  calibration (home cover, pushes out): bin  n  model predicted -> observed")
            for b in lab["calibration"]["model"]:
                if b["n"]:
                    print(
                        f"    {b['low']:.2f}-{b['high']:.2f}  {b['n']:>4}  "
                        f"{b['mean_predicted']:.3f} -> {b['observed']:.3f}"
                    )
            print("  week of     games  log loss diff (running)   CLV (running)")
            for w in lab["weeks"]:
                print(
                    f"    {w['week']}  {w['games']:>5}  {num(w['diff'], '+.4f')} "
                    f"({num(w['cumulative_diff'], '+.4f')})   {num(w['avg_clv'], '+.2%')} "
                    f"({num(w['cumulative_clv'], '+.2%')})"
                )
        print(f"\n{lab['note']}")
        return 0


def register(sub: Any) -> None:
    fwd_totals = sub.add_parser(
        "forward-freeze-totals", help="Backtest, freeze and register a basketball totals model"
    )
    fwd_totals.add_argument(
        "--sport", type=Sport, choices=[Sport.NCAAB, Sport.NBA], default=Sport.NCAAB
    )
    prop_freeze = sub.add_parser(
        "prop-model-freeze",
        help="Fit, freeze and register an NFL prop model, and record it on today's pulls",
    )
    prop_freeze.add_argument(
        "--model",
        choices=[
            "usage",
            "matchup",
            "shrunk",
            "starter",
            "nba",
            "nba-anchored",
            "nba-anchored-stats",
            "nfl-anchored",
        ],
        default="usage",
        help=(
            "usage = v0.1 (recent usage); matchup = v0.2 (adds the opposing defense); "
            "shrunk = v0.3 (v0.2 with usage shrunk toward the position average); "
            "starter = v0.4 (v0.3, passing stats scaled to a full-game starter); "
            "nba = NBA v0.1 (usage shrunk to role x the opponent); "
            "nba-anchored = the market's chance plus a fitted share of NBA v0.1's lean; "
            "nba-anchored-stats = the same with one share per stat (0.2.0); "
            "nfl-anchored = the same for NFL v0.3, on receptions and receiving yards"
        ),
    )
    sub.add_parser("prop-report", help="Score the prop model's forward test against the market")
    fwd_opener = sub.add_parser(
        "forward-freeze-opener",
        help="Register <model>-opener: a frozen key-number spread model snapshot at the opener",
    )
    fwd_opener.add_argument("--model", required=True, help="e.g. nba-spread-key-lineup-prev")
    fwd_opener.add_argument("--hours", type=int, default=48)
    sub.add_parser(
        "forward-freeze-nfl-wind",
        help="Fit, freeze and register the NFL totals wind model (downloads nflverse games.csv)",
    )
    fwd_ml = sub.add_parser(
        "forward-freeze-ml",
        help="Register moneyline models built from a sport's frozen card spread model",
    )
    fwd_ml.add_argument(
        "--sport", type=Sport, choices=[Sport.CFB, Sport.NBA, Sport.NCAAB], required=True
    )
    fwd_ml.add_argument("--label", required=True, help="Registry label, e.g. eff (NCAAB)")
    fwd_freeze = sub.add_parser(
        "forward-freeze",
        help="Freeze a validated model (fitted on TRAIN) for forward testing; registers it",
    )
    fwd_freeze.add_argument(
        "--sport", type=Sport, choices=[Sport.CFB, Sport.NBA, Sport.NCAAB], required=True
    )
    fwd_freeze.add_argument("--feature-set", required=True, help="e.g. inseason (CFB), eff (NCAAB)")
    fwd_freeze.add_argument("--label", help="Name in the registry (default: the feature set)")
    fwd_freeze.add_argument(
        "--injury-substitution",
        action="store_true",
        help="NBA: replace who sits at tip (missing_diff) by the injury report's expected "
        "missing value at the snapshot",
    )
    fwd_snap = sub.add_parser(
        "forward-snapshot", help="One pass: snapshot forward-tested models for games due"
    )
    fwd_run = sub.add_parser("forward-run", help="Snapshot forward-tested models on a loop")
    fwd_run.add_argument("--loop-minutes", type=float, default=30)
    fwd_run.add_argument("--log", type=Path, help="Append output here (e.g. data/logs/forward.log)")
    for p_ in (fwd_snap, fwd_run):
        p_.add_argument(
            "--refresh-inputs",
            action="store_true",
            help="Before each model build: nflverse NFL games and play-by-play (~15 MB), "
            "CollegeFootballData efficiency (1 call)",
        )
    fwd_report = sub.add_parser("forward-report", help="Score forward snapshots on finished games")
    fwd_report.add_argument("--sport", type=Sport, choices=list(Sport))
    fwd_report.add_argument(
        "--by-games-played",
        action="store_true",
        help="split each model's records by the games the less-experienced team had played "
        "that season (0-4, 5-14, 15+)",
    )
    lab = sub.add_parser(
        "lab", help="Performance Lab: thresholds, calibration and weekly drift (forward tests)"
    )
    lab.add_argument("--model", help='"name version", as `ttk forward-report` prints it')
    lab.add_argument("--horizon", type=int, choices=[168, 24, 1])


HANDLERS: dict[str, Handler] = {
    "forward-freeze": _forward,
    "forward-freeze-ml": _forward,
    "forward-freeze-nfl-wind": _forward,
    "forward-freeze-opener": _forward,
    "prop-model-freeze": _forward,
    "prop-report": _forward,
    "forward-freeze-totals": _forward,
    "forward-snapshot": _forward,
    "forward-run": _forward,
    "forward-report": _forward,
    "lab": _lab,
}
