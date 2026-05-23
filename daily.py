"""Run the agent panel once and cache the result.

Schedule this (Windows Task Scheduler / cron) to regenerate the
Under 4.5 accumulator every morning. The web UI reads latest.json.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import fetcher
import grader
import scout
from agents import (
    CONSENSUS_THRESHOLD,
    MARKET_LABELS,
    TARGET_ACCA,
    AgentSlip,
    build_market_slip,
    build_panel,
    diagnose_filter,
)
from predictor import load_matches

HERE = Path(__file__).parent
CACHE = HERE / "latest.json"
SOURCE = HERE / "sample_matches.json"
HISTORY = HERE / "history"

# (payload_key, market_code, preferred_legs, target_odds)
MARKETS = (
    ("u45", "U4.5", 3, TARGET_ACCA),
)

# Per-market league blocklist (espn_slug). For U4.5 we exclude leagues
# where team-stat coverage is too patchy for the model to read reliably
# (Saudi Pro League: superstar-import talent gaps; A-League: many teams
# default) and Americas leagues that are structurally too high-scoring
# (MLS — see 2026-05-13 SD 5-0 ATX bust; Liga MX ~3.0+ gpg). Eredivisie
# was previously blocked on "high-scoring" priors but unblocked on
# 2026-05-16 — the model's per-game consensus + Guardian filter is the
# right tool to handle individual high-scoring games; blocking the
# whole league was throwing away top-flight European fixtures the panel
# generally reads well.
MARKET_LEAGUE_BLOCKLIST: dict[str, set[str]] = {
    "u45": {
        "usa.1",   # MLS
        "mex.1",   # Liga MX
        "ksa.1",   # Saudi Pro League
        "aus.1",   # A-League
    },
}


def _league_blocked_ids(matches, market_key: str) -> set[str]:
    blocked = MARKET_LEAGUE_BLOCKLIST.get(market_key, set())
    if not blocked:
        return set()
    return {m.match_id for m in matches if m.espn_slug in blocked}


def _resolve_cross_market_overlap(
    slips: dict[str, AgentSlip],
) -> dict[str, set[str]]:
    """Return {market_key: {match_ids_to_exclude}}.

    A fixture that appears on more than one slip is kept on the market where
    its consensus is highest for that leg, and excluded from the others.
    """
    leg_consensus: dict[str, dict[str, float]] = {}
    for key, slip in slips.items():
        for leg in slip.legs:
            mid = leg.analysis.match.match_id
            leg_consensus.setdefault(mid, {})[key] = leg.analysis.consensus_prob

    exclude: dict[str, set[str]] = {key: set() for key in slips}
    for mid, per_market in leg_consensus.items():
        if len(per_market) <= 1:
            continue
        winner = max(per_market, key=per_market.get)
        for key in per_market:
            if key != winner:
                exclude[key].add(mid)
    return exclude


def _migrate_legacy_history() -> None:
    """Rename any history/YYYY-MM-DD.json to YYYY-MM-DD_u45.json (one-time)."""
    if not HISTORY.exists():
        return
    for path in HISTORY.glob("*.json"):
        stem = path.stem
        if stem.endswith(("_u45", "_o15", "_1x")):
            continue
        target = path.with_name(f"{stem}_u45.json")
        if not target.exists():
            print(f"Migrating {path.name} -> {target.name}")
            path.rename(target)


def _team_stats(match) -> dict:
    """Per-team form snapshot for retro analysis."""
    return {
        "home": {
            "name": match.home.name,
            "gs_avg": round(match.home.goals_scored_avg, 2),
            "gc_avg": round(match.home.goals_conceded_avg, 2),
            "last5_pts": match.home.last5_points,
            "rating": match.home.rating,
        },
        "away": {
            "name": match.away.name,
            "gs_avg": round(match.away.goals_scored_avg, 2),
            "gc_avg": round(match.away.goals_conceded_avg, 2),
            "last5_pts": match.away.last5_points,
            "rating": match.away.rating,
        },
    }


def _market_payload(slip: AgentSlip, analyses: list, market_key: str) -> dict:
    slip_label = MARKET_LABELS.get(slip.market, slip.market)
    return {
        "target_odds": TARGET_ACCA,
        "total_odds": round(slip.total_odds, 3),
        "avg_confidence": round(slip.avg_confidence, 1),
        "market": market_key,
        "market_label": slip_label,
        "legs": [
            {
                "fixture": leg.analysis.headline(),
                "league": leg.analysis.match.league,
                "kickoff": leg.analysis.match.kickoff,
                "event_id": leg.analysis.match.event_id,
                "espn_slug": leg.analysis.match.espn_slug,
                "market": MARKET_LABELS.get(leg.analysis.market, leg.analysis.market),
                "odds": leg.odds,
                "consensus": round(leg.analysis.consensus_prob * 100, 1),
                "weakest": round(leg.analysis.weakest_prob * 100, 1),
                "team_stats": _team_stats(leg.analysis.match),
                "verdicts": [
                    {
                        "agent": v.agent,
                        "specialty": v.specialty,
                        "confidence": v.confidence,
                        "reasoning": v.reasoning,
                    }
                    for v in leg.analysis.verdicts
                ],
            }
            for leg in slip.legs
        ],
        "all_matches": [
            {
                "fixture": a.headline(),
                "league": a.match.league,
                "kickoff": a.match.kickoff,
                "market_odds": a.market_odds,
                "consensus": round(a.consensus_prob * 100, 1),
                "weakest": round(a.weakest_prob * 100, 1),
                "team_stats": _team_stats(a.match),
                "verdicts": [
                    {
                        "agent": v.agent,
                        "specialty": v.specialty,
                        "confidence": v.confidence,
                        "reasoning": v.reasoning,
                    }
                    for v in a.verdicts
                ],
            }
            for a in analyses
        ],
    }


def _snapshot_history(market_key: str, market_payload: dict, generated_at: str) -> None:
    if not market_payload["legs"]:
        return
    HISTORY.mkdir(exist_ok=True)
    kickoffs = [leg["kickoff"][:10] for leg in market_payload["legs"] if leg.get("kickoff")]
    slip_date = min(kickoffs) if kickoffs else datetime.now().date().isoformat()
    snap_path = HISTORY / f"{slip_date}_{market_key}.json"
    if snap_path.exists():
        prior = json.loads(snap_path.read_text(encoding="utf-8"))
        if prior.get("slip_result") in ("won", "lost"):
            return  # already settled — don't overwrite
    snapshot = {
        "date": slip_date,
        "market": market_key,
        "generated_at": generated_at,
        "total_odds": market_payload["total_odds"],
        "avg_confidence": market_payload["avg_confidence"],
        "legs": market_payload["legs"],
        "slip_result": "pending",
        "profit": 0.0,
    }
    snap_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")


def run() -> dict:
    _migrate_legacy_history()

    print("== Scouting today's fixtures ==")
    scout.scout()
    print("== Enriching with live odds (if API key set) ==")
    fetcher.fetch_live_matches()
    matches = load_matches(SOURCE)

    u_specialists, u_oracle, u_guardian = build_panel("U4.5")
    generated_at = datetime.now().isoformat(timespec="seconds")

    league_excluded: dict[str, set[str]] = {
        key: _league_blocked_ids(matches, key) for key, *_ in MARKETS
    }

    raw_slips: dict[str, AgentSlip] = {}
    raw_analyses: dict[str, list] = {}
    for key, market, legs, target in MARKETS:
        slip, analyses = build_market_slip(
            matches,
            market=market,
            target=target,
            preferred_legs=legs,
            exclude_match_ids=league_excluded[key] or None,
        )
        raw_slips[key] = slip
        raw_analyses[key] = analyses

    exclude_per_market = _resolve_cross_market_overlap(raw_slips)
    final_slips: dict[str, AgentSlip] = dict(raw_slips)
    final_analyses: dict[str, list] = dict(raw_analyses)
    for key, market, legs, target in MARKETS:
        combined = league_excluded[key] | exclude_per_market.get(key, set())
        if combined != league_excluded[key]:
            slip, analyses = build_market_slip(
                matches,
                market=market,
                target=target,
                preferred_legs=legs,
                exclude_match_ids=combined,
            )
            final_slips[key] = slip
            final_analyses[key] = analyses

    markets: dict[str, dict] = {}
    for key, market, legs, target in MARKETS:
        combined = league_excluded[key] | exclude_per_market.get(key, set())
        markets[key] = _market_payload(final_slips[key], final_analyses[key], key)
        markets[key]["filter_diagnostic"] = diagnose_filter(
            final_analyses[key],
            market=market,
            target=target,
            preferred_legs=legs,
            exclude_match_ids=combined or None,
        )
        _snapshot_history(key, markets[key], generated_at)

    payload = {
        "generated_at": generated_at,
        "consensus_threshold": CONSENSUS_THRESHOLD,
        "panels": {
            "u45": [
                {"name": a.name, "specialty": a.specialty, "emoji": a.emoji}
                for a in u_specialists + [u_oracle, u_guardian]
            ],
        },
        "markets": markets,
    }
    CACHE.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("== Grading past predictions ==")
    grader.grade_all()

    for key, market, *_ in MARKETS:
        m = markets[key]
        diag = m.get("filter_diagnostic", {})
        print(
            f"[{generated_at}] {key.upper()}: {len(m['legs'])} legs @ "
            f"{m['total_odds']} total odds"
        )
        if not m["legs"] and diag:
            print(
                f"  -> 0 legs: passed={diag['n_passed']}/{diag['n_analysed']} "
                f"at threshold {diag['threshold']}%, "
                f"max odds product={diag['max_attainable_odds']} "
                f"(target {diag['target']}, reachable={diag['odds_target_reachable']})"
            )
            rejected = [r for r in diag["rows"] if r["reason"] != "passed"][:3]
            for r in rejected:
                print(f"    - {r['fixture']}: {r['reason']} (odds={r['odds']})")
    return payload


if __name__ == "__main__":
    run()
