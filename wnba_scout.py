"""WNBA fixture scout — pulls today's WNBA games from ESPN's public API.

Mirrors nba_scout.py. Zero API key. We hit ESPN's WNBA scoreboard,
combine it with a hardcoded per-team scoring/conceding table, and
produce a totals-market expectation per game (expected_total points +
the book's listed line when ESPN exposes one).

Output goes to wnba_sample.json. wnba_daily.py turns those expectations
into Over/Under picks.

Team stats are seeded from the 2025 WNBA regular season (basketball-
reference, per_game-team / per_game-opponent / advanced-team). The 2026
season was 2-3 games old at seed time — too small a sample — so prior
season averages are used. The 2026 expansion sides (Toronto Tempo,
Portland Fire) have no 2025 history and are seeded at LEAGUE_AVG.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).parent
TARGET = HERE / "wnba_sample.json"
TIMEOUT = 15
SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba/scoreboard?dates={date}"

# 2025 WNBA regular season averages, sourced from basketball-reference.com.
# (points_for_per_game, points_against_per_game, pace)
TEAM_STATS: dict[str, tuple[float, float, float]] = {
    "Atlanta Dream":            (84.4, 76.8, 76.2),
    "Chicago Sky":              (75.8, 85.8, 76.7),
    "Connecticut Sun":          (75.8, 86.0, 76.9),
    "Dallas Wings":             (81.7, 88.0, 78.8),
    "Golden State Valkyries":   (77.7, 76.3, 74.6),
    "Indiana Fever":            (84.9, 81.5, 78.0),
    "Las Vegas Aces":           (83.6, 80.7, 77.3),
    "Los Angeles Sparks":       (85.7, 88.2, 79.0),
    "Minnesota Lynx":           (86.1, 76.7, 76.4),
    "New York Liberty":         (84.4, 80.3, 77.9),
    "Phoenix Mercury":          (82.8, 80.1, 78.2),
    "Seattle Storm":            (82.1, 80.1, 78.2),
    "Washington Mystics":       (77.1, 81.6, 76.9),
    # 2026 expansion — no prior-season history, seeded at league average.
    "Toronto Tempo":            (81.7, 81.7, 77.3),
    "Portland Fire":            (81.7, 81.7, 77.3),
}

# League averages for fallback (unknown teams / franchise renames).
LEAGUE_AVG = (81.7, 81.7, 77.3)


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

    Pace adjustment: scale toward league-average pace.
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
    """Scout ESPN for WNBA games tipping today (local time).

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
                "match_id": f"WNBA-{len(collected)+1:03d}",
                "event_id": event_id,
                "league": "WNBA",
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
            print(f"  WNBA: {added}")
        return added

    print(f"Scouting WNBA games for {today.isoformat()}...")
    total = run_pass(today)
    if total == 0:
        print(f"No games today — falling back to tomorrow ({tomorrow.isoformat()})")
        total = run_pass(tomorrow)

    if collected:
        TARGET.write_text(json.dumps(collected, indent=2), encoding="utf-8")
        print(f"Saved {len(collected)} WNBA fixtures to {TARGET.name}")
    else:
        print("No WNBA fixtures scouted — keeping existing sample file.")

    if unknown:
        print(f"Note: {len(unknown)} team(s) used league-average stats: {sorted(unknown)}")

    return collected


if __name__ == "__main__":
    scout()
