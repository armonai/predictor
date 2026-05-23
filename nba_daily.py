"""NBA daily generator — scout + agent panel + grader in one entry point.

Replaces the earlier dry-run shim. The flow:

  1. nba_scout.scout()           — pull today's NBA fixtures from ESPN
  2. nba_panel.analyse_games()   — multi-agent panel grades each game
  3. write nba_history/YYYY-MM-DD.json with the slate (all games + picks)
  4. nba_grader.grade_all()      — settle any pending picks from prior days
  5. write nba_latest.json       — consumed by the GUI

The slate file holds *every* game (so the GUI can show the full slate),
plus a `picks` list for those above NBA_CONSENSUS_THRESHOLD.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import nba_grader
import nba_panel
import nba_scout
from nba_panel import (
    NBAAnalysis, NBA_CONSENSUS_THRESHOLD, NBA_MAX_PICKS_PER_DAY,
    build_nba_panel,
)

HERE = Path(__file__).parent
SCOUT_OUT = HERE / "nba_sample.json"
LATEST = HERE / "nba_latest.json"
HISTORY = HERE / "nba_history"


def _verdict_payload(v) -> dict:
    return {
        "agent": v.agent,
        "specialty": v.specialty,
        "expected_total": v.expected_total,
        "confidence": v.confidence,
        "reasoning": v.reasoning,
    }


def _analysis_payload(a: NBAAnalysis, *, with_verdicts: bool = True) -> dict:
    payload = {
        "fixture": a.game.headline(),
        "kickoff": a.game.kickoff,
        "event_id": a.game.event_id,
        "match_id": a.game.match_id,
        "home": a.game.home.name,
        "away": a.game.away.name,
        "book_line": a.book_line,
        "model_total": a.expected_total,
        "edge_pts": a.edge_pts,
        "side": a.side,
        "confidence": round(a.consensus_prob * 100, 1),
        "raw_confidence": round(a.raw_prob * 100, 1),
        "stats": {
            "home": {
                "ppg": a.game.home.ppg,
                "opp_ppg": a.game.home.opp_ppg,
                "pace": a.game.home.pace,
            },
            "away": {
                "ppg": a.game.away.ppg,
                "opp_ppg": a.game.away.opp_ppg,
                "pace": a.game.away.pace,
            },
        },
        "notes": a.notes,
    }
    if with_verdicts:
        payload["verdicts"] = [_verdict_payload(v) for v in a.verdicts]
    return payload


def _pick_payload(a: NBAAnalysis) -> dict:
    """Pick shape mirrors the snapshot's old contract for compatibility with
    nba_grader (which keys on side/line/event_id/result)."""
    return {
        "fixture": a.game.headline(),
        "kickoff": a.game.kickoff,
        "event_id": a.game.event_id,
        "side": a.side,
        "line": a.book_line,
        "model_total": a.expected_total,
        "edge": a.edge_pts,
        "confidence": round(a.consensus_prob * 100, 1),
        "result": "pending",
        "actual_total": None,
    }


def run() -> dict:
    print("== NBA daily: scouting fixtures ==")
    nba_scout.scout()

    if not SCOUT_OUT.exists():
        print("No nba_sample.json — nothing to do.")
        return {"slate": [], "picks": []}

    rows = json.loads(SCOUT_OUT.read_text(encoding="utf-8"))
    analyses = nba_panel.analyse_games(rows)

    picks_analyses = [a for a in analyses
                      if a.book_line is not None
                      and a.consensus_prob >= NBA_CONSENSUS_THRESHOLD][:NBA_MAX_PICKS_PER_DAY]

    today = datetime.now().astimezone().date().isoformat()
    generated_at = datetime.now().isoformat(timespec="seconds")

    HISTORY.mkdir(exist_ok=True)
    snap_path = HISTORY / f"{today}.json"
    # Preserve any already-settled picks AND slate entries if grader ran earlier today.
    prior_results: dict[str, dict] = {}
    prior_slate_results: dict[str, dict] = {}
    if snap_path.exists():
        prior = json.loads(snap_path.read_text(encoding="utf-8"))
        for p in prior.get("picks", []):
            if p.get("result") in ("won", "lost", "push"):
                prior_results[str(p.get("event_id", ""))] = p
        for s in prior.get("slate", []):
            if s.get("result") in ("won", "lost", "push"):
                prior_slate_results[str(s.get("event_id", ""))] = s

    pick_payloads = []
    for a in picks_analyses:
        payload = _pick_payload(a)
        eid = str(a.game.event_id)
        if eid in prior_results:
            payload.update({
                "result": prior_results[eid].get("result"),
                "actual_total": prior_results[eid].get("actual_total"),
            })
        pick_payloads.append(payload)

    slate_payloads = []
    for a in analyses:
        payload = _analysis_payload(a, with_verdicts=False)
        eid = str(a.game.event_id)
        if eid in prior_slate_results:
            payload.update({
                "result": prior_slate_results[eid].get("result"),
                "actual_total": prior_slate_results[eid].get("actual_total"),
            })
        slate_payloads.append(payload)

    snapshot = {
        "date": today,
        "mode": "live",
        "consensus_threshold": NBA_CONSENSUS_THRESHOLD,
        "generated_at": generated_at,
        "picks": pick_payloads,
        "slate": slate_payloads,
    }
    snap_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    specialists, oracle, guardian = build_nba_panel()
    panel_meta = [
        {"name": a.name, "specialty": a.specialty, "emoji": a.emoji}
        for a in specialists + [oracle, guardian]
    ]

    latest = {
        "date": today,
        "generated_at": generated_at,
        "consensus_threshold": NBA_CONSENSUS_THRESHOLD,
        "panel": panel_meta,
        "picks": pick_payloads,
        "slate": [_analysis_payload(a) for a in analyses],
    }
    LATEST.write_text(json.dumps(latest, indent=2), encoding="utf-8")

    print()
    print(f"== NBA daily summary ({today}) ==")
    print(f"  Slate: {len(analyses)} games")
    print(f"  Picks above {NBA_CONSENSUS_THRESHOLD*100:.0f}% threshold: {len(pick_payloads)}")
    for p in pick_payloads:
        print(f"    {p['side']:5} {p['line']}  conf {p['confidence']:5.1f}%  "
              f"model {p['model_total']:.1f}  edge {p['edge']:+}  {p['fixture']}")

    print()
    print("== NBA grader: settling pending picks ==")
    nba_grader.grade_all()

    return latest


if __name__ == "__main__":
    run()
