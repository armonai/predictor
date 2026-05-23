"""NBA fixture scout — pulls today's NBA games from ESPN's public API.

Mirrors scout.py for soccer. Zero API key. We hit ESPN's NBA scoreboard,
combine it with a hardcoded 2025-26 season per-team scoring/conceding
table, and produce a totals-market expectation per game (expected_total
points + the book's listed line when ESPN exposes one).

Dry-run only — output goes to nba_sample.json. nba_dryrun.py turns those
expectations into Over/Under picks for calibration tracking.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).parent
TARGET = HERE / "nba_sample.json"
TIMEOUT = 15
SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date}"

# 2025-26 NBA regular season averages, sourced from basketball-reference.com
# (per_game-team, per_game-opponent, advanced-team tables).
# (points_for_per_game, points_against_per_game, pace)
TEAM_STATS: dict[str, tuple[float, float, float]] = {
    "Atlanta Hawks":          (118.5, 116.0, 101.7),
    "Boston Celtics":         (114.9, 107.2,  94.8),
    "Brooklyn Nets":          (105.9, 115.9,  97.1),
    "Charlotte Hornets":      (116.0, 111.2,  96.8),
    "Chicago Bulls":          (116.3, 121.5, 102.5),
    "Cleveland Cavaliers":    (119.5, 115.4,  99.9),
    "Dallas Mavericks":       (114.1, 119.6, 101.7),
    "Denver Nuggets":         (122.1, 116.9,  98.4),
    "Detroit Pistons":        (117.8, 109.6,  99.3),
    "Golden State Warriors":  (114.6, 115.2,  99.0),
    "Houston Rockets":        (115.2, 110.0,  96.1),
    "Indiana Pacers":         (112.4, 120.4, 101.0),
    "LA Clippers":            (113.8, 112.6,  96.5),
    "Los Angeles Lakers":     (116.3, 114.6,  98.3),
    "Memphis Grizzlies":      (114.7, 120.7, 101.3),
    "Miami Heat":             (120.9, 118.5, 103.4),
    "Milwaukee Bucks":        (110.6, 116.8,  97.6),
    "Minnesota Timberwolves": (118.0, 114.6, 100.5),
    "New Orleans Pelicans":   (115.5, 120.0, 100.3),
    "New York Knicks":        (116.5, 110.1,  96.8),
    "Oklahoma City Thunder":  (119.0, 107.9,  99.3),
    "Orlando Magic":          (115.7, 115.1, 100.0),
    "Philadelphia 76ers":     (115.9, 116.1,  99.4),
    "Phoenix Suns":           (112.6, 111.1,  97.2),
    "Portland Trail Blazers": (115.5, 115.8, 100.5),
    "Sacramento Kings":       (111.0, 121.0,  99.2),
    "San Antonio Spurs":      (119.8, 111.5,  99.9),
    "Toronto Raptors":        (114.6, 111.8,  98.4),
    "Utah Jazz":              (117.6, 126.0, 102.3),
    "Washington Wizards":     (112.9, 124.9, 101.4),
}

# League averages for fallback (franchise renames only — all 30 teams above).
LEAGUE_AVG = (115.5, 115.5, 99.5)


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


def _parse_fixture(event: dict) -> tuple[str, str, str, str, str, datetime] | None:
    try:
        comp = event["competitions"][0]
        home = away = None
        for c in comp.get("competitors", []):
            name = c["team"]["displayName"]
            if c.get("homeAway") == "home":
                home = name
            elif c.get("homeAway") == "away":
                away = name
        if not home or not away:
            return None
        raw = event.get("date", "")
        try:
            ko_utc = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        ko_local = ko_utc.astimezone()
        kickoff = ko_local.strftime("%Y-%m-%d %H:%M")
        status = (event.get("status", {}).get("type", {}).get("state") or "").lower()
        event_id = str(event.get("id", ""))
        return home, away, kickoff, status, event_id, ko_local
    except Exception:
        return None


def _extract_total_line(event: dict) -> float | None:
    """Pull the bookmaker over/under line if ESPN exposes it."""
    try:
        blocks = event["competitions"][0].get("odds") or []
    except (KeyError, IndexError, TypeError):
        return None
    for block in blocks:
        if not isinstance(block, dict):
            continue
        line = block.get("overUnder")
        if line is not None:
            try:
                return float(line)
            except (TypeError, ValueError):
                continue
    return None


def _expected_total(home: str, away: str) -> tuple[float, dict]:
    """Simple totals model: average each team's offense vs the opponent's defense.

    expected_home = (home.ppg + away.papg) / 2
    expected_away = (away.ppg + home.papg) / 2
    expected_total = expected_home + expected_away

    Pace adjustment: scale toward league-average pace (combined / 2*99).
    Returns (expected_total, debug_dict).
    """
    h = TEAM_STATS.get(home, LEAGUE_AVG)
    a = TEAM_STATS.get(away, LEAGUE_AVG)
    h_ppg, h_papg, h_pace = h
    a_ppg, a_papg, a_pace = a

    exp_home = (h_ppg + a_papg) / 2
    exp_away = (a_ppg + h_papg) / 2
    base = exp_home + exp_away

    pace_factor = ((h_pace + a_pace) / 2) / LEAGUE_AVG[2]
    expected = round(base * pace_factor, 1)
    return expected, {
        "home_off": h_ppg, "home_def": h_papg, "home_pace": h_pace,
        "away_off": a_ppg, "away_def": a_papg, "away_pace": a_pace,
        "exp_home_pts": round(exp_home, 1),
        "exp_away_pts": round(exp_away, 1),
        "pace_factor": round(pace_factor, 3),
    }


def _scout_date(target_date) -> list[dict]:
    yyyymmdd = target_date.strftime("%Y%m%d")
    data = _http_get(SCOREBOARD.format(date=yyyymmdd))
    return (data or {}).get("events", [])


def scout() -> list[dict]:
    """Scout ESPN for NBA games tipping today (local time).

    Falls back to tomorrow if today is empty (off-day or All-Star break).
    """
    today = datetime.now().astimezone().date()
    tomorrow = today + timedelta(days=1)

    collected: list[dict] = []
    unknown: set[str] = set()

    def run_pass(target_date) -> int:
        added = 0
        events = _scout_date(target_date)
        for event in events:
            parsed = _parse_fixture(event)
            if not parsed:
                continue
            home, away, kickoff, status, event_id, ko_local = parsed
            if status == "post":
                continue
            # ESPN's `dates` param is anchored to ET game-date, so a game
            # tipping off after midnight UTC still belongs to today's slate.
            # Accept events whose local kickoff date is target_date OR
            # target_date+1 to absorb the UTC wraparound.
            if ko_local.date() not in (target_date, target_date + timedelta(days=1)):
                continue
            if home not in TEAM_STATS:
                unknown.add(home)
            if away not in TEAM_STATS:
                unknown.add(away)
            expected, debug = _expected_total(home, away)
            line = _extract_total_line(event)
            edge = round(line - expected, 1) if line is not None else None
            collected.append({
                "match_id": f"NBA-{len(collected)+1:03d}",
                "event_id": event_id,
                "league": "NBA",
                "kickoff": kickoff,
                "home": home,
                "away": away,
                "expected_total": expected,
                "book_line": line,
                "edge_vs_book": edge,
                "stats": debug,
            })
            added += 1
        if added:
            print(f"  NBA: {added}")
        return added

    print(f"Scouting NBA games for {today.isoformat()}...")
    total = run_pass(today)
    if total == 0:
        print(f"No games today — falling back to tomorrow ({tomorrow.isoformat()})")
        total = run_pass(tomorrow)

    if collected:
        TARGET.write_text(json.dumps(collected, indent=2), encoding="utf-8")
        print(f"Saved {len(collected)} NBA fixtures to {TARGET.name}")
    else:
        print("No NBA fixtures scouted — keeping existing sample file.")

    if unknown:
        print(f"Note: {len(unknown)} team(s) used league-average stats: {sorted(unknown)}")

    return collected


if __name__ == "__main__":
    scout()
