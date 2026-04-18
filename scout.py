"""Daily fixture scout — pulls today's soccer games from ESPN's public API.

Zero API key required. ESPN's scoreboard endpoint is the same JSON their
own website consumes. For each major European league we fetch the day's
fixtures, look up team strength from the built-in ratings table (or fall
back to defaults for unknown clubs), and derive fair bookmaker prices via
the Poisson model. The output rewrites sample_matches.json.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from predictor import Match, TeamForm, model_probabilities

HERE = Path(__file__).parent
TARGET = HERE / "sample_matches.json"
TIMEOUT = 15
BOOK_MARGIN = 1.06  # 6% overround to look like real bookmaker prices

LEAGUES = {
    "eng.1": "Premier League",
    "esp.1": "La Liga",
    "ger.1": "Bundesliga",
    "ita.1": "Serie A",
    "fra.1": "Ligue 1",
    "uefa.champions": "Champions League",
    "uefa.europa": "Europa League",
}

# last5_points (0..15), goals_scored_avg, goals_conceded_avg, elo-like rating
TEAM_STATS: dict[str, tuple[int, float, float, int]] = {
    # Premier League
    "Manchester City": (13, 2.6, 0.9, 2050),
    "Arsenal": (12, 2.3, 0.8, 2010),
    "Liverpool": (12, 2.5, 1.0, 1995),
    "Chelsea": (10, 1.9, 1.1, 1950),
    "Tottenham Hotspur": (10, 2.1, 1.3, 1920),
    "Manchester United": (9, 1.8, 1.2, 1930),
    "Newcastle United": (10, 2.0, 1.2, 1920),
    "Aston Villa": (11, 2.1, 1.3, 1910),
    "Brighton & Hove Albion": (8, 1.7, 1.4, 1870),
    "Wolverhampton Wanderers": (7, 1.5, 1.5, 1820),
    "Crystal Palace": (7, 1.3, 1.4, 1810),
    "Brentford": (7, 1.6, 1.5, 1820),
    "Fulham": (7, 1.4, 1.5, 1810),
    "West Ham United": (8, 1.6, 1.5, 1830),
    "Everton": (6, 1.2, 1.5, 1790),
    "AFC Bournemouth": (6, 1.3, 1.6, 1780),
    "Bournemouth": (6, 1.3, 1.6, 1780),
    "Nottingham Forest": (5, 1.2, 1.7, 1770),
    "Burnley": (3, 0.9, 2.0, 1500),
    "Luton Town": (3, 0.9, 2.1, 1480),
    "Sheffield United": (1, 0.7, 2.4, 1410),
    "Sunderland": (5, 1.1, 1.7, 1650),
    "Leeds United": (6, 1.4, 1.5, 1760),
    # La Liga
    "Real Madrid": (12, 2.4, 0.9, 2030),
    "FC Barcelona": (11, 2.2, 1.0, 1990),
    "Barcelona": (11, 2.2, 1.0, 1990),
    "Atletico Madrid": (10, 1.9, 0.9, 1960),
    "Atlético Madrid": (10, 1.9, 0.9, 1960),
    "Atlético de Madrid": (10, 1.9, 0.9, 1960),
    "Club Atletico de Madrid": (10, 1.9, 0.9, 1960),
    "Girona FC": (11, 2.1, 1.2, 1900),
    "Athletic Club": (9, 1.8, 1.2, 1880),
    "Levante": (6, 1.3, 1.5, 1700),
    "Levante UD": (6, 1.3, 1.5, 1700),
    "Real Sociedad": (8, 1.7, 1.2, 1870),
    "Valencia": (7, 1.4, 1.4, 1780),
    "Real Betis": (7, 1.5, 1.4, 1820),
    "Sevilla FC": (7, 1.5, 1.4, 1830),
    "Villarreal": (7, 1.7, 1.5, 1830),
    "UD Almeria": (2, 0.8, 2.0, 1450),
    "Granada CF": (3, 1.0, 2.0, 1470),
    "Cadiz CF": (4, 0.9, 1.7, 1550),
    "Rayo Vallecano": (6, 1.3, 1.5, 1720),
    "Celta Vigo": (6, 1.4, 1.5, 1740),
    "Getafe": (6, 1.2, 1.3, 1740),
    "Osasuna": (6, 1.3, 1.4, 1720),
    "Mallorca": (5, 1.2, 1.4, 1700),
    "Las Palmas": (6, 1.3, 1.5, 1710),
    "Deportivo Alaves": (5, 1.2, 1.5, 1690),
    # Bundesliga
    "Bayern Munich": (13, 3.0, 1.0, 2020),
    "FC Bayern Munich": (13, 3.0, 1.0, 2020),
    "Bayer Leverkusen": (14, 2.7, 0.9, 2010),
    "VfB Stuttgart": (11, 2.3, 1.2, 1920),
    "Borussia Dortmund": (10, 2.1, 1.2, 1960),
    "RB Leipzig": (11, 2.4, 1.2, 1970),
    "Eintracht Frankfurt": (8, 1.7, 1.4, 1840),
    "1899 Hoffenheim": (8, 1.8, 1.5, 1810),
    "FC Augsburg": (7, 1.4, 1.5, 1780),
    "1. FC Union Berlin": (5, 1.1, 1.6, 1770),
    "SV Darmstadt 98": (1, 0.7, 2.6, 1420),
    "SC Freiburg": (7, 1.6, 1.5, 1800),
    "Werder Bremen": (6, 1.4, 1.6, 1760),
    "VfL Wolfsburg": (6, 1.5, 1.6, 1780),
    "Borussia Monchengladbach": (5, 1.5, 1.8, 1750),
    "1. FSV Mainz 05": (4, 1.2, 1.7, 1680),
    "1. FC Koln": (3, 1.0, 1.9, 1620),
    "VfL Bochum 1848": (4, 1.1, 1.9, 1640),
    "FC Heidenheim 1846": (5, 1.2, 1.7, 1650),
    # Serie A
    "Inter Milan": (13, 2.3, 0.7, 1990),
    "Juventus": (11, 1.8, 0.9, 1960),
    "AC Milan": (11, 2.1, 1.1, 1950),
    "AS Roma": (9, 1.9, 1.2, 1900),
    "Napoli": (8, 2.0, 1.3, 1940),
    "Atalanta": (10, 2.2, 1.3, 1930),
    "Lazio": (9, 1.8, 1.2, 1910),
    "Fiorentina": (8, 1.8, 1.3, 1870),
    "Bologna": (11, 1.8, 1.1, 1900),
    "Torino": (6, 1.3, 1.2, 1790),
    "US Salernitana 1919": (2, 0.8, 2.2, 1430),
    "Frosinone Calcio": (4, 1.2, 1.9, 1500),
    "Empoli FC": (5, 1.0, 1.7, 1560),
    "Genoa CFC": (6, 1.3, 1.5, 1720),
    "Cagliari": (4, 1.1, 1.8, 1620),
    "Hellas Verona": (4, 1.0, 1.7, 1640),
    "Lecce": (5, 1.2, 1.7, 1660),
    "Udinese": (5, 1.2, 1.5, 1700),
    "Monza": (6, 1.3, 1.4, 1720),
    "Sassuolo": (4, 1.3, 1.8, 1660),
    # Ligue 1
    "Paris Saint-Germain": (12, 2.7, 0.9, 2000),
    "Monaco": (10, 2.0, 1.2, 1900),
    "AS Monaco": (10, 2.0, 1.2, 1900),
    "Olympique Marseille": (8, 1.7, 1.3, 1880),
    "Marseille": (8, 1.7, 1.3, 1880),
    "Olympique Lyonnais": (7, 1.6, 1.4, 1840),
    "Lyon": (7, 1.6, 1.4, 1840),
    "OGC Nice": (9, 1.4, 1.0, 1880),
    "Lille OSC": (9, 1.7, 1.1, 1870),
    "RC Lens": (8, 1.6, 1.2, 1860),
    "Stade Rennais FC": (8, 1.8, 1.3, 1840),
    "Stade de Reims": (7, 1.5, 1.4, 1790),
    "Racing Club de Strasbourg Alsace": (6, 1.3, 1.5, 1760),
    "Toulouse FC": (6, 1.4, 1.5, 1770),
    "FC Nantes": (5, 1.3, 1.6, 1750),
    "FC Metz": (3, 1.0, 1.9, 1530),
    "Clermont Foot 63": (3, 0.9, 2.1, 1440),
    "FC Lorient": (4, 1.1, 1.9, 1550),
    "Le Havre AC": (5, 1.2, 1.7, 1660),
    "Montpellier HSC": (5, 1.3, 1.6, 1700),
    "Stade Brestois 29": (7, 1.5, 1.3, 1790),
    # Primeira Liga / Europa regulars
    "FC Porto": (11, 2.1, 0.9, 1920),
    "Porto": (11, 2.1, 0.9, 1920),
    "SL Benfica": (11, 2.2, 0.9, 1930),
    "Benfica": (11, 2.2, 0.9, 1930),
    "Sporting CP": (12, 2.3, 0.9, 1940),
    "Braga": (9, 1.8, 1.2, 1810),
    "SC Braga": (9, 1.8, 1.2, 1810),
    # Eredivisie
    "AFC Ajax": (9, 2.0, 1.2, 1850),
    "Ajax": (9, 2.0, 1.2, 1850),
    "PSV Eindhoven": (12, 2.5, 1.0, 1890),
    "Feyenoord": (11, 2.2, 1.1, 1870),
    "AZ Alkmaar": (8, 1.8, 1.3, 1780),
}

DEFAULT_STATS = (7, 1.4, 1.4, 1780)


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


def _parse_fixture(event: dict) -> tuple[str, str, str, str, datetime] | None:
    try:
        comp = event["competitions"][0]
        home, away = None, None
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
        return home, away, kickoff, status, ko_local
    except Exception:
        return None


def _team_form(name: str) -> TeamForm:
    stats = TEAM_STATS.get(name, DEFAULT_STATS)
    return TeamForm(
        name=name,
        last5_points=stats[0],
        goals_scored_avg=stats[1],
        goals_conceded_avg=stats[2],
        rating=stats[3],
    )


def _fair_odds(prob: float) -> float | None:
    if prob <= 0.001:
        return None
    return round(BOOK_MARGIN / prob, 2)


def _build_match(home: str, away: str, kickoff: str, league: str, idx: int, event_id: str = "", slug: str = "") -> dict:
    home_form = _team_form(home)
    away_form = _team_form(away)
    match = Match(
        match_id=f"{league[:3].upper()}-{idx:03d}",
        league=league,
        kickoff=kickoff,
        home=home_form,
        away=away_form,
        odds={},
    )
    probs = model_probabilities(match)

    odds = {}
    for key in ("1", "X", "2", "1X", "X2", "12", "O1.5", "U1.5", "O2.5", "U2.5", "O4.5", "U4.5"):
        val = _fair_odds(probs.get(key, 0))
        if val is not None:
            odds[key] = val

    return {
        "match_id": match.match_id,
        "event_id": event_id,
        "espn_slug": slug,
        "league": league,
        "kickoff": kickoff,
        "home": {
            "name": home,
            "last5_points": home_form.last5_points,
            "goals_scored_avg": home_form.goals_scored_avg,
            "goals_conceded_avg": home_form.goals_conceded_avg,
            "rating": home_form.rating,
        },
        "away": {
            "name": away,
            "last5_points": away_form.last5_points,
            "goals_scored_avg": away_form.goals_scored_avg,
            "goals_conceded_avg": away_form.goals_conceded_avg,
            "rating": away_form.rating,
        },
        "odds": odds,
    }


def _scout_date(slug: str, target_date) -> list[dict]:
    yyyymmdd = target_date.strftime("%Y%m%d")
    url = (
        f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
        f"?dates={yyyymmdd}"
    )
    data = _http_get(url)
    return (data or {}).get("events", [])


def scout() -> list[dict]:
    """Scout ESPN for games kicking off TODAY (local time).

    If today has no fixtures at all, fall back to TOMORROW so the UI is
    never empty on a quiet weekday. Never goes further than 1 day out.
    """
    today = datetime.now().astimezone().date()
    tomorrow = today + timedelta(days=1)

    collected: list[dict] = []
    idx = 1
    unknown: set[str] = set()

    def run_pass(target_date) -> int:
        nonlocal idx
        added_total = 0
        for slug, league in LEAGUES.items():
            events = _scout_date(slug, target_date)
            added = 0
            for event in events:
                parsed = _parse_fixture(event)
                if not parsed:
                    continue
                home, away, kickoff, status, ko_local = parsed
                if status == "post":
                    continue
                if ko_local.date() != target_date:
                    continue  # defensive: ESPN sometimes returns the whole matchday
                if home not in TEAM_STATS:
                    unknown.add(home)
                if away not in TEAM_STATS:
                    unknown.add(away)
                collected.append(_build_match(
                    home, away, kickoff, league, idx,
                    event_id=str(event.get("id", "")),
                    slug=slug,
                ))
                idx += 1
                added += 1
            if added:
                print(f"  {league}: {added}")
            added_total += added
        return added_total

    print(f"Scouting games for {today.isoformat()}...")
    total = run_pass(today)
    if total == 0:
        print(f"No fixtures today — falling back to tomorrow ({tomorrow.isoformat()})")
        total = run_pass(tomorrow)

    if collected:
        TARGET.write_text(json.dumps(collected, indent=2), encoding="utf-8")
        print(f"Saved {len(collected)} fixtures to {TARGET.name}")
    else:
        print("No fixtures scouted — keeping existing sample file.")

    if unknown:
        print(f"Note: {len(unknown)} club(s) used default stats: {sorted(unknown)[:6]}...")

    return collected


if __name__ == "__main__":
    scout()
