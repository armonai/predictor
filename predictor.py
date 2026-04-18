"""Expert sports predictor that builds an accumulator targeting ~1.5 total odds.

Strategy: pick the highest-confidence selections (lowest odds on the
model-favoured outcome) and combine them until the product of odds reaches
the requested target (default 1.5).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

TARGET_ODDS = 1.5
MARGIN = 0.02  # allow up to 1.5 + margin so we don't undershoot


@dataclass
class TeamForm:
    """Recent-form summary for a team."""

    name: str
    last5_points: int           # 0..15  (3 win, 1 draw, 0 loss)
    goals_scored_avg: float
    goals_conceded_avg: float
    rating: float               # external/elo-style rating

    def attack_strength(self) -> float:
        return self.goals_scored_avg + self.rating / 1000

    def defence_strength(self) -> float:
        return 1 / max(self.goals_conceded_avg + 0.2, 0.2)


@dataclass
class Match:
    match_id: str
    league: str
    home: TeamForm
    away: TeamForm
    odds: dict[str, float]      # keys: "1", "X", "2", optional "BTTS_NO", "O2.5", "U2.5"
    kickoff: str = ""
    event_id: str = ""
    espn_slug: str = ""

    def home_advantage(self) -> float:
        return 0.35


@dataclass
class Pick:
    match_id: str
    league: str
    fixture: str
    market: str
    selection: str
    odds: float
    confidence: float
    rationale: str


@dataclass
class Slip:
    picks: list[Pick] = field(default_factory=list)

    @property
    def total_odds(self) -> float:
        product = 1.0
        for p in self.picks:
            product *= p.odds
        return product

    @property
    def avg_confidence(self) -> float:
        if not self.picks:
            return 0.0
        return sum(p.confidence for p in self.picks) / len(self.picks)


def _poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * lam ** k / math.factorial(k)


def _score_matrix(home_xg: float, away_xg: float, max_goals: int = 6) -> list[list[float]]:
    return [
        [_poisson_pmf(h, home_xg) * _poisson_pmf(a, away_xg) for a in range(max_goals + 1)]
        for h in range(max_goals + 1)
    ]


def model_probabilities(match: Match) -> dict[str, float]:
    """Estimate true probabilities using a simple Poisson + form model."""
    league_avg = 1.35
    home_xg = (
        match.home.attack_strength()
        * (1 / max(match.away.defence_strength(), 0.4))
        * league_avg
        + match.home_advantage()
    )
    away_xg = (
        match.away.attack_strength()
        * (1 / max(match.home.defence_strength(), 0.4))
        * (league_avg - 0.25)
    )
    home_xg = max(home_xg, 0.25)
    away_xg = max(away_xg, 0.20)

    matrix = _score_matrix(home_xg, away_xg)
    p_home = p_draw = p_away = 0.0
    p_btts = p_over15 = p_over25 = p_over45 = 0.0
    for h, row in enumerate(matrix):
        for a, p in enumerate(row):
            if h > a:
                p_home += p
            elif h == a:
                p_draw += p
            else:
                p_away += p
            if h > 0 and a > 0:
                p_btts += p
            if h + a > 1:
                p_over15 += p
            if h + a > 2:
                p_over25 += p
            if h + a > 4:
                p_over45 += p

    form_bias = (match.home.last5_points - match.away.last5_points) / 30
    p_home = min(max(p_home + form_bias, 0.01), 0.99)
    p_away = min(max(p_away - form_bias, 0.01), 0.99)
    total = p_home + p_draw + p_away
    p_home, p_draw, p_away = p_home / total, p_draw / total, p_away / total

    # O1.5/U1.5: use direct team scoring averages (the inflated xG from the
    # matrix model distorts low-total probabilities due to truncation).
    raw_total_xg = match.home.goals_scored_avg + match.away.goals_scored_avg
    ha_boost = 0.15  # slight home uplift
    adj_xg = max(raw_total_xg + ha_boost, 0.5)
    p_zero = math.exp(-adj_xg)
    p_one = adj_xg * math.exp(-adj_xg)
    p_over15_direct = 1.0 - (p_zero + p_one)

    return {
        "1": p_home,
        "X": p_draw,
        "2": p_away,
        "1X": p_home + p_draw,
        "X2": p_draw + p_away,
        "12": p_home + p_away,
        "BTTS_NO": 1 - p_btts,
        "O1.5": p_over15_direct,
        "U1.5": 1 - p_over15_direct,
        "O2.5": p_over25,
        "U2.5": 1 - p_over25,
        "O4.5": p_over45,
        "U4.5": 1 - p_over45,
        "_xg": {"home": home_xg, "away": away_xg, "total": home_xg + away_xg},
    }


def candidate_picks(match: Match) -> list[Pick]:
    probs = model_probabilities(match)
    fixture = f"{match.home.name} vs {match.away.name}"
    candidates: list[Pick] = []

    market_labels = {
        "1": ("Match Result", f"{match.home.name} to win"),
        "X": ("Match Result", "Draw"),
        "2": ("Match Result", f"{match.away.name} to win"),
        "1X": ("Double Chance", f"{match.home.name} or Draw"),
        "X2": ("Double Chance", f"Draw or {match.away.name}"),
        "12": ("Double Chance", "No Draw"),
        "BTTS_NO": ("BTTS", "No"),
        "O2.5": ("Total Goals", "Over 2.5"),
        "U2.5": ("Total Goals", "Under 2.5"),
    }

    for key, (market, selection) in market_labels.items():
        if key not in match.odds:
            continue
        odds = match.odds[key]
        prob = probs[key]
        implied = 1 / odds
        edge = prob - implied
        if prob < 0.78 or odds < 1.04 or odds > 1.30:
            continue
        confidence = round(prob * 100, 1)
        rationale = (
            f"Model prob {prob:.0%} vs market implied {implied:.0%} "
            f"(edge {edge:+.1%}). Form {match.home.last5_points}-{match.away.last5_points}."
        )
        candidates.append(
            Pick(
                match_id=match.match_id,
                league=match.league,
                fixture=fixture,
                market=market,
                selection=selection,
                odds=odds,
                confidence=confidence,
                rationale=rationale,
            )
        )
    return candidates


def build_accumulator(
    matches: Iterable[Match], target: float = TARGET_ODDS, margin: float = MARGIN
) -> Slip:
    """Greedy: best confidence first, one pick per fixture, until target reached."""
    pool: list[Pick] = []
    for m in matches:
        best = sorted(candidate_picks(m), key=lambda p: -p.confidence)
        if best:
            pool.append(best[0])

    pool.sort(key=lambda p: -p.confidence)
    slip = Slip()
    for pick in pool:
        if slip.total_odds >= target:
            break
        slip.picks.append(pick)
    if slip.total_odds < target and pool:
        remaining = [p for p in pool if p not in slip.picks]
        remaining.sort(key=lambda p: -p.odds)
        for pick in remaining:
            slip.picks.append(pick)
            if slip.total_odds >= target:
                break
    while slip.total_odds > target + margin and len(slip.picks) > 1:
        slip.picks.sort(key=lambda p: p.odds, reverse=True)
        dropped = slip.picks.pop(0)
        if slip.total_odds < target:
            slip.picks.append(dropped)
            break
    return slip


def load_matches(path: Path) -> list[Match]:
    data = json.loads(path.read_text(encoding="utf-8"))
    matches: list[Match] = []
    for row in data:
        matches.append(
            Match(
                match_id=row["match_id"],
                league=row["league"],
                kickoff=row.get("kickoff", ""),
                event_id=str(row.get("event_id", "")),
                espn_slug=row.get("espn_slug", ""),
                home=TeamForm(**row["home"]),
                away=TeamForm(**row["away"]),
                odds={k: float(v) for k, v in row["odds"].items()},
            )
        )
    return matches


def format_slip(slip: Slip, target: float = TARGET_ODDS) -> str:
    if not slip.picks:
        return "No qualifying picks found. Try lowering confidence thresholds or adding more fixtures."
    lines = ["=" * 70, "EXPERT ACCUMULATOR  —  target ~{:.2f}".format(target), "=" * 70]
    for i, p in enumerate(slip.picks, 1):
        lines += [
            f"\nLeg {i}: {p.fixture}  ({p.league})",
            f"   Market     : {p.market}",
            f"   Selection  : {p.selection}",
            f"   Odds       : {p.odds:.2f}",
            f"   Confidence : {p.confidence:.1f}%",
            f"   Rationale  : {p.rationale}",
        ]
    lines += [
        "\n" + "-" * 70,
        f"Legs            : {len(slip.picks)}",
        f"Total odds      : {slip.total_odds:.3f}",
        f"Avg confidence  : {slip.avg_confidence:.1f}%",
        f"Stake $10 -> Return ${10 * slip.total_odds:.2f}",
        "=" * 70,
    ]
    return "\n".join(lines)


def main() -> None:
    here = Path(__file__).parent
    matches = load_matches(here / "sample_matches.json")
    slip = build_accumulator(matches, target=TARGET_ODDS)
    print(format_slip(slip))


if __name__ == "__main__":
    main()
