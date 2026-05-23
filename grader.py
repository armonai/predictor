"""Grade past predictions by fetching final scores from ESPN.

Daily history snapshots live in history/YYYY-MM-DD_<market>.json (markets:
u45, o15). Each file is produced by daily.py when a slip is built. This
module walks every unresolved file, pulls final scores for each leg from
ESPN's summary endpoint, grades the bet against the relevant rule, and
rewrites the file with results and running P&L.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
HISTORY = HERE / "history"
TIMEOUT = 15

MARKETS = ("u45", "o15", "1x")
MARKET_LABELS = {"u45": "Under 4.5 Goals", "o15": "Over 1.5 Goals"}


def _http_get(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (predictor)"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        print(f"  grader HTTP {e.code}: {e.reason}")
    except Exception as e:
        print(f"  grader error: {e}")
    return None


def _fetch_event_score(slug: str, event_id: str) -> tuple[int, int, str] | None:
    """Return (home_goals, away_goals, state) for a finished event."""
    url = (
        f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/"
        f"scoreboard/{event_id}"
    )
    data = _http_get(url)
    if not data:
        url2 = (
            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/"
            f"summary?event={event_id}"
        )
        data = _http_get(url2)
    if not data:
        return None

    competitions = (
        data.get("competitions")
        or (data.get("header") or {}).get("competitions")
        or []
    )
    if not competitions:
        return None
    comp = competitions[0]
    state = (comp.get("status", {}).get("type", {}).get("state") or "").lower()

    home_goals = away_goals = None
    for c in comp.get("competitors", []):
        try:
            goals = int(c.get("score", 0))
        except (TypeError, ValueError):
            goals = 0
        if c.get("homeAway") == "home":
            home_goals = goals
        elif c.get("homeAway") == "away":
            away_goals = goals
    if home_goals is None or away_goals is None:
        return None
    return home_goals, away_goals, state


def _leg_wins_totals(market: str, total: int, home_goals: int = 0, away_goals: int = 0) -> bool:
    if market == "o15":
        return total >= 2
    if market == "1x":
        return home_goals >= away_goals  # home win or draw
    return total <= 4  # u45



def _grade_leg(leg: dict, market: str) -> dict:
    event_id = leg.get("event_id") or leg.get("match", {}).get("event_id")
    slug = leg.get("espn_slug") or leg.get("match", {}).get("espn_slug")
    if not event_id or not slug:
        leg["result"] = "unknown-id"
        return leg
    score = _fetch_event_score(slug, event_id)
    if not score:
        leg["result"] = "pending"
        return leg
    home_goals, away_goals, state = score
    if state != "post":
        leg["result"] = "pending"
        leg["score"] = f"{home_goals}-{away_goals}"
        return leg
    total = home_goals + away_goals
    leg["final_home"] = home_goals
    leg["final_away"] = away_goals
    leg["total_goals"] = total
    leg["score"] = f"{home_goals}-{away_goals}"
    leg["result"] = "won" if _leg_wins_totals(market, total, home_goals, away_goals) else "lost"
    return leg


def _market_from_path(path: Path) -> str:
    """u45 / o15 / 1x — falls back to u45 for legacy unsuffixed files."""
    stem = path.stem
    if stem.endswith("_o15"):
        return "o15"
    if stem.endswith("_u45"):
        return "u45"
    if stem.endswith("_1x"):
        return "1x"
    return "u45"  # legacy


def grade_snapshot(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    market = data.get("market") or _market_from_path(path)
    changed = False
    for leg in data.get("legs", []):
        prior = leg.get("result")
        if prior in ("won", "lost"):
            continue
        _grade_leg(leg, market)
        if leg.get("result") != prior:
            changed = True

    results = [leg.get("result") for leg in data.get("legs", [])]
    if results and all(r == "won" for r in results):
        data["slip_result"] = "won"
        data["payout"] = round(10 * data.get("total_odds", 0), 2)
        data["profit"] = round(data["payout"] - 10, 2)
    elif any(r == "lost" for r in results):
        data["slip_result"] = "lost"
        data["payout"] = 0.0
        data["profit"] = -10.0
    else:
        data["slip_result"] = "pending"
        data["payout"] = 0.0
        data["profit"] = 0.0

    if changed:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def grade_all() -> list[dict]:
    if not HISTORY.exists():
        return []
    snapshots = sorted(HISTORY.glob("*.json"))
    graded = []
    for path in snapshots:
        print(f"Grading {path.name}...")
        graded.append(grade_snapshot(path))
    return graded


def _market_snapshots(market: str) -> list[Path]:
    if not HISTORY.exists():
        return []
    return sorted(HISTORY.glob(f"*_{market}.json"))


def _summarise(paths: list[Path]) -> dict:
    rows = []
    won = lost = pending = 0
    total_profit = 0.0
    total_stake = 0.0
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        result = data.get("slip_result", "pending")
        if result == "won":
            won += 1
        elif result == "lost":
            lost += 1
        else:
            pending += 1
        if result in ("won", "lost"):
            total_stake += 10.0
            total_profit += data.get("profit", 0.0)
        rows.append({
            "date": data.get("date") or path.stem.rsplit("_", 1)[0],
            "legs": len(data.get("legs", [])),
            "total_odds": data.get("total_odds", 0),
            "result": result,
            "profit": data.get("profit", 0.0),
            "legs_detail": [
                {
                    "fixture": leg.get("fixture"),
                    "league": leg.get("league"),
                    "odds": leg.get("odds"),
                    "consensus": leg.get("consensus"),
                    "score": leg.get("score", ""),
                    "result": leg.get("result", "pending"),
                }
                for leg in data.get("legs", [])
            ],
        })
    settled = won + lost
    return {
        "days": len(rows),
        "settled": settled,
        "won": won,
        "lost": lost,
        "pending": pending,
        "hit_rate": round(won / settled * 100, 1) if settled else 0.0,
        "total_profit": round(total_profit, 2),
        "roi": round(total_profit / total_stake * 100, 1) if total_stake else 0.0,
        "snapshots": list(reversed(rows)),
    }


def performance_summary() -> dict:
    """Per-market performance. Keys: u45, o15, 1x, combined, calibration."""
    u45 = _summarise(_market_snapshots("u45"))
    o15 = _summarise(_market_snapshots("o15"))
    onex = _summarise(_market_snapshots("1x"))
    all_markets = [u45, o15, onex]
    return {
        "u45": u45,
        "o15": o15,
        "1x": onex,
        "combined": {
            "total_profit": round(sum(m["total_profit"] for m in all_markets), 2),
            "won": sum(m["won"] for m in all_markets),
            "lost": sum(m["lost"] for m in all_markets),
            "pending": sum(m["pending"] for m in all_markets),
        },
        "calibration": calibration_report(),
    }


_CALIB_BUCKETS = ((70, 80), (80, 85), (85, 90), (90, 95), (95, 101))


def calibration_report() -> dict:
    """Bucket per-leg consensus bands and report actual win rates.

    Answers "when we say 90%, do we actually hit 90%?" Over-confident agents
    show up as buckets where win_rate << band midpoint. Fit a correction
    once you have >30 settled legs per bucket.
    """
    if not HISTORY.exists():
        return {"per_market": {}, "overall": {}}

    per_market: dict[str, dict] = {}
    overall: dict[str, list[int]] = {f"{lo}-{hi}": [] for lo, hi in _CALIB_BUCKETS}

    for market in MARKETS:
        buckets = {f"{lo}-{hi}": [] for lo, hi in _CALIB_BUCKETS}
        for path in _market_snapshots(market):
            data = json.loads(path.read_text(encoding="utf-8"))
            for leg in data.get("legs", []):
                result = leg.get("result")
                if result not in ("won", "lost"):
                    continue
                try:
                    c = float(leg.get("consensus", 0))
                except (TypeError, ValueError):
                    continue
                for lo, hi in _CALIB_BUCKETS:
                    if lo <= c < hi:
                        outcome = 1 if result == "won" else 0
                        buckets[f"{lo}-{hi}"].append(outcome)
                        overall[f"{lo}-{hi}"].append(outcome)
                        break
        per_market[market] = {
            band: {
                "n": len(outcomes),
                "won": sum(outcomes),
                "win_rate": round(sum(outcomes) / len(outcomes) * 100, 1)
                if outcomes else None,
            }
            for band, outcomes in buckets.items()
        }

    return {
        "per_market": per_market,
        "overall": {
            band: {
                "n": len(outcomes),
                "won": sum(outcomes),
                "win_rate": round(sum(outcomes) / len(outcomes) * 100, 1)
                if outcomes else None,
            }
            for band, outcomes in overall.items()
        },
    }


if __name__ == "__main__":
    grade_all()
    print(json.dumps(performance_summary(), indent=2))
