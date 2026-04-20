"""Fetch live fixtures and odds from The Odds API (the-odds-api.com).

Free tier: sign up at https://the-odds-api.com → get an API key →
set the ODDS_API_KEY environment variable, or drop it in config.json:
    {"odds_api_key": "YOUR_KEY_HERE"}

This module pulls today's fixtures from the top European leagues, picks
median odds across all available bookmakers, and rewrites
sample_matches.json so the predictor consumes live data.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from statistics import median

HERE = Path(__file__).parent
API_BASE = "https://api.the-odds-api.com/v4"
TIMEOUT = 15
MAX_PER_LEAGUE = 8

LEAGUES = {
    # Europe — top flights
    "soccer_epl": "Premier League",
    "soccer_efl_champ": "Championship",
    "soccer_spain_la_liga": "La Liga",
    "soccer_germany_bundesliga": "Bundesliga",
    "soccer_italy_serie_a": "Serie A",
    "soccer_france_ligue_one": "Ligue 1",
    "soccer_netherlands_eredivisie": "Eredivisie",
    "soccer_portugal_primeira_liga": "Primeira Liga",
    "soccer_spl": "Scottish Premiership",
    "soccer_turkey_super_league": "Super Lig",
    # UEFA
    "soccer_uefa_champs_league": "Champions League",
    "soccer_uefa_europa_league": "Europa League",
    "soccer_uefa_europa_conference_league": "Conference League",
    # Americas
    "soccer_usa_mls": "MLS",
    "soccer_mexico_ligamx": "Liga MX",
    "soccer_brazil_campeonato": "Brasileirao",
    "soccer_argentina_primera_division": "Primera Division",
    "soccer_conmebol_copa_libertadores": "Copa Libertadores",
    # Asia / MENA / Oceania
    "soccer_japan_j_league": "J1 League",
    "soccer_saudi_arabia_pro_league": "Saudi Pro League",
    "soccer_australia_aleague": "A-League",
}


def get_api_key() -> str | None:
    key = os.environ.get("ODDS_API_KEY")
    if key:
        return key.strip()
    cfg = HERE / "config.json"
    if cfg.exists():
        try:
            return json.loads(cfg.read_text(encoding="utf-8")).get("odds_api_key")
        except Exception:
            return None
    return None


def fetch_league(sport_key: str, api_key: str) -> list[dict]:
    url = (
        f"{API_BASE}/sports/{sport_key}/odds/"
        f"?apiKey={api_key}&regions=eu&markets=h2h,totals&oddsFormat=decimal"
    )
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")[:200]
        print(f"  HTTP {e.code} for {sport_key}: {e.reason} — {body}")
    except Exception as e:
        print(f"  Error for {sport_key}: {e}")
    return []


def _med(values: list[float]) -> float | None:
    return round(median(values), 2) if values else None


def median_h2h(bookmakers: list[dict], home: str, away: str) -> dict[str, float | None]:
    h, d, a = [], [], []
    for bm in bookmakers:
        for m in bm.get("markets", []):
            if m["key"] != "h2h":
                continue
            for o in m["outcomes"]:
                if o["name"] == home:
                    h.append(o["price"])
                elif o["name"] == away:
                    a.append(o["price"])
                else:
                    d.append(o["price"])
    return {"1": _med(h), "X": _med(d), "2": _med(a)}


def median_totals(bookmakers: list[dict], point: float) -> tuple[float | None, float | None]:
    over, under = [], []
    for bm in bookmakers:
        for m in bm.get("markets", []):
            if m["key"] != "totals":
                continue
            for o in m["outcomes"]:
                if o.get("point") != point:
                    continue
                if o["name"] == "Over":
                    over.append(o["price"])
                elif o["name"] == "Under":
                    under.append(o["price"])
    return _med(over), _med(under)


def derive_form(odds_home: float, odds_away: float) -> dict[str, dict]:
    """Approximate team form from market prices (no separate form API on free tier)."""
    p1 = 1 / odds_home
    p2 = 1 / odds_away
    return {
        "home": {
            "last5_points": int(round(min(15, max(0, p1 * 18)))),
            "goals_scored_avg": round(1.0 + p1 * 2.4, 2),
            "goals_conceded_avg": round(max(0.4, 2.4 - p1 * 1.9), 2),
            "rating": int(1500 + (p1 - 0.4) * 1200),
        },
        "away": {
            "last5_points": int(round(min(15, max(0, p2 * 18)))),
            "goals_scored_avg": round(1.0 + p2 * 2.0, 2),
            "goals_conceded_avg": round(max(0.4, 2.4 - p2 * 1.7), 2),
            "rating": int(1500 + (p2 - 0.4) * 1200),
        },
    }


def to_match(event: dict, league_name: str) -> dict | None:
    home = event.get("home_team")
    away = event.get("away_team")
    bookmakers = event.get("bookmakers", [])
    if not (home and away and bookmakers):
        return None

    h2h = median_h2h(bookmakers, home, away)
    if not all(h2h.values()):
        return None

    over15, under15 = median_totals(bookmakers, 1.5)
    over25, under25 = median_totals(bookmakers, 2.5)
    over45, under45 = median_totals(bookmakers, 4.5)
    odds: dict[str, float] = {k: v for k, v in h2h.items() if v}
    if over15:
        odds["O1.5"] = over15
    if under15:
        odds["U1.5"] = under15
    if over25:
        odds["O2.5"] = over25
    if under25:
        odds["U2.5"] = under25
    if over45:
        odds["O4.5"] = over45
    if under45:
        odds["U4.5"] = under45

    # Derive double-chance prices from normalised h2h probabilities + small margin.
    p1, pX, p2 = 1 / h2h["1"], 1 / h2h["X"], 1 / h2h["2"]
    norm = p1 + pX + p2
    p1, pX, p2 = p1 / norm, pX / norm, p2 / norm
    margin = 1.04
    odds["1X"] = round(margin / (p1 + pX), 2)
    odds["12"] = round(margin / (p1 + p2), 2)
    odds["X2"] = round(margin / (pX + p2), 2)

    form = derive_form(h2h["1"], h2h["2"])
    return {
        "match_id": event.get("id", "")[:12],
        "league": league_name,
        "kickoff": event.get("commence_time", ""),
        "home": {"name": home, **form["home"]},
        "away": {"name": away, **form["away"]},
        "odds": odds,
    }


def fetch_live_matches() -> list[dict] | None:
    key = get_api_key()
    if not key:
        print("No ODDS_API_KEY found — skipping live fetch (using existing sample_matches.json).")
        return None

    collected: list[dict] = []
    for sport_key, league_name in LEAGUES.items():
        print(f"Fetching {league_name}...")
        events = fetch_league(sport_key, key)
        added = 0
        for ev in events:
            m = to_match(ev, league_name)
            if m:
                collected.append(m)
                added += 1
                if added >= MAX_PER_LEAGUE:
                    break
        print(f"  -> {added} fixtures")

    if not collected:
        print("No live fixtures retrieved.")
        return None

    target = HERE / "sample_matches.json"
    target.write_text(json.dumps(collected, indent=2), encoding="utf-8")
    print(f"Saved {len(collected)} live fixtures to {target.name}")
    return collected


if __name__ == "__main__":
    fetch_live_matches()
