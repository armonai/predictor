"""Retroactive grader for WNBA totals picks.

Mirrors nba_grader.py. Walks wnba_history/*.json, finds picks still marked
"pending", queries ESPN's WNBA scoreboard for the final score, and settles
each pick:
  - won  : actual_total ended on the picked side of the line
  - lost : ended the wrong side
  - push : actual == line exactly (rare since most lines are X.5)

Updates the snapshot in place so the GUI's history tab can render results.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).parent
HISTORY = HERE / "wnba_history"
SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba/scoreboard?dates={date}"
TIMEOUT = 15


def _http_get(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (predictor)"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        print(f"  HTTP {e.code}: {e.reason}")
    except Exception as e:
        print(f"  Error: {e}")
    return None


def _scoreboard_for(date_iso: str) -> list[dict]:
    yyyymmdd = date_iso.replace("-", "")
    data = _http_get(SCOREBOARD.format(date=yyyymmdd))
    return (data or {}).get("events", [])


def _final_total(event: dict) -> tuple[float, str] | None:
    """Return (total_points, status_state). None if not yet final."""
    try:
        comp = event["competitions"][0]
        status = (event.get("status", {}).get("type", {}).get("state") or "").lower()
        if status != "post":
            return None
        total = 0.0
        for c in comp.get("competitors", []):
            score = c.get("score")
            if score is None or score == "":
                return None
            total += float(score)
        return total, status
    except (KeyError, ValueError, TypeError, IndexError):
        return None


def _settle(pick: dict, actual: float) -> str:
    line = pick["line"]
    if abs(actual - line) < 1e-6:
        return "push"
    if pick["side"] == "Over":
        return "won" if actual > line else "lost"
    return "won" if actual < line else "lost"


def _slate_pending(slate: list[dict]) -> list[dict]:
    """Slate rows that have a real book-line bet but aren't graded yet."""
    out = []
    for s in slate:
        if s.get("result") in ("won", "lost", "push"):
            continue
        if s.get("book_line") is None:
            continue
        if s.get("side") not in ("Over", "Under"):
            continue
        out.append(s)
    return out


def _settle_picks_in(snapshot_path: Path) -> tuple[int, int, int]:
    """Return (settled, still_pending, errors) for one snapshot file.

    Settles both picks (existing behaviour) and slate entries that have
    a book line + side. Slate grading is purely observational — it writes
    `result` + `actual_total` onto each slate row so we can later analyse
    suppressed-pick outcomes without touching the live pick book.
    """
    data = json.loads(snapshot_path.read_text(encoding="utf-8"))
    picks = data.get("picks", [])
    slate = data.get("slate", [])

    pending_picks = [p for p in picks if p.get("result") == "pending"]
    pending_slate = _slate_pending(slate)
    if not pending_picks and not pending_slate:
        return 0, 0, 0

    snapshot_date = data.get("date") or snapshot_path.stem
    # Game may finish on snapshot_date OR the next calendar day (late tipoffs).
    events_by_id: dict[str, dict] = {}
    for offset in (0, 1):
        try:
            d = (datetime.fromisoformat(snapshot_date).date() + timedelta(days=offset)).isoformat()
        except ValueError:
            continue
        for ev in _scoreboard_for(d):
            eid = str(ev.get("id", ""))
            if eid:
                events_by_id.setdefault(eid, ev)

    settled = 0
    still_pending = 0
    errors = 0
    for pick in picks:
        if pick.get("result") != "pending":
            continue
        eid = str(pick.get("event_id", ""))
        ev = events_by_id.get(eid)
        if ev is None:
            still_pending += 1
            continue
        finalled = _final_total(ev)
        if finalled is None:
            still_pending += 1
            continue
        actual_total, _state = finalled
        try:
            outcome = _settle(pick, actual_total)
        except Exception as e:
            print(f"  settle error on {pick.get('fixture')}: {e}")
            errors += 1
            continue
        pick["result"] = outcome
        pick["actual_total"] = actual_total
        settled += 1

    slate_settled = 0
    for s in pending_slate:
        eid = str(s.get("event_id", ""))
        ev = events_by_id.get(eid)
        if ev is None:
            continue
        finalled = _final_total(ev)
        if finalled is None:
            continue
        actual_total, _state = finalled
        try:
            outcome = _settle({"side": s["side"], "line": s["book_line"]}, actual_total)
        except Exception as e:
            print(f"  slate settle error on {s.get('fixture')}: {e}")
            continue
        s["result"] = outcome
        s["actual_total"] = actual_total
        slate_settled += 1

    if settled or slate_settled:
        if settled:
            wins = sum(1 for p in picks if p.get("result") == "won")
            losses = sum(1 for p in picks if p.get("result") == "lost")
            pushes = sum(1 for p in picks if p.get("result") == "push")
            data["record"] = {"won": wins, "lost": losses, "push": pushes}
        snapshot_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    if slate_settled:
        print(f"  {snapshot_path.name}: slate graded {slate_settled}")

    return settled, still_pending, errors


def grade_all() -> dict:
    """Settle every pending pick across wnba_history/*.json. Returns a summary."""
    if not HISTORY.exists():
        print("No wnba_history/ yet — nothing to grade.")
        return {"files": 0, "settled": 0, "still_pending": 0}

    files = sorted(HISTORY.glob("*.json"))
    total_settled = 0
    total_pending = 0
    total_errors = 0
    for path in files:
        s, p, e = _settle_picks_in(path)
        if s or p:
            print(f"  {path.name}: settled {s}, still pending {p}")
        total_settled += s
        total_pending += p
        total_errors += e
    print(f"WNBA grader: {total_settled} settled, {total_pending} still pending, "
          f"{total_errors} errors across {len(files)} file(s).")
    return {
        "files": len(files),
        "settled": total_settled,
        "still_pending": total_pending,
        "errors": total_errors,
    }


if __name__ == "__main__":
    grade_all()
