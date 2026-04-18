"""Specialist prediction agents.

Each agent produces a verdict on whether a match will land a given market
(Under 4.5 goals or Over 1.5 goals). The Oracle aggregates every
specialist opinion into a consensus. The slip builder picks the
highest-consensus games until the product of prices clears the target
accumulator odds (default 1.5).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable

from predictor import Match, model_probabilities

CONSENSUS_THRESHOLD = 0.85
TARGET_ACCA = 1.5
PREFERRED_LEGS = 3

MARKET_LABELS = {
    "U4.5": "Under 4.5 Goals",
    "O1.5": "Over 1.5 Goals",
    "1X": "Double Chance — Home or Draw",
    "X2": "Double Chance — Draw or Away",
    "12": "Double Chance — Home or Away",
    "DC": "Double Chance",
}

DC_KEYS = ("1X", "X2", "12")
DC_LABELS = {"1X": "Home or Draw", "X2": "Draw or Away", "12": "Home or Away"}


@dataclass
class Verdict:
    agent: str
    specialty: str
    match_id: str
    probability: float   # agent's estimate of market landing (0..1)
    confidence: float    # 0..100 (how strongly the agent believes it)
    reasoning: str


@dataclass
class MatchAnalysis:
    match: Match
    market: str
    verdicts: list[Verdict]
    consensus_prob: float
    weakest_prob: float
    market_odds: float | None

    def headline(self) -> str:
        return f"{self.match.home.name} vs {self.match.away.name}"


@dataclass
class SlipLeg:
    analysis: MatchAnalysis
    odds: float


@dataclass
class AgentSlip:
    market: str = "U4.5"
    legs: list[SlipLeg] = field(default_factory=list)

    @property
    def total_odds(self) -> float:
        p = 1.0
        for leg in self.legs:
            p *= leg.odds
        return p

    @property
    def avg_confidence(self) -> float:
        if not self.legs:
            return 0.0
        return sum(leg.analysis.consensus_prob * 100 for leg in self.legs) / len(self.legs)


def best_dc_key(match: Match) -> str:
    """Pick the strongest double-chance option for this fixture."""
    probs = model_probabilities(match)
    options = {k: probs.get(k, 0) for k in DC_KEYS if k in match.odds}
    if not options:
        options = {k: probs.get(k, 0) for k in DC_KEYS}
    return max(options, key=options.get)


class Agent(ABC):
    name: str
    specialty: str
    emoji: str = ""

    def __init__(self, market: str = "U4.5"):
        self.market = market

    @abstractmethod
    def analyze(self, match: Match) -> Verdict: ...

    def _verdict(self, match: Match, prob: float, reasoning: str) -> Verdict:
        prob = max(0.0, min(0.99, prob))
        return Verdict(
            agent=self.name,
            specialty=self.specialty,
            match_id=match.match_id,
            probability=round(prob, 4),
            confidence=round(prob * 100, 1),
            reasoning=reasoning,
        )


class DefenceAgent(Agent):
    """Looks at how leaky the two defences are."""

    name = "Sentinel"
    specialty = "Defensive solidity analyst"
    emoji = "🛡"

    def analyze(self, match: Match) -> Verdict:
        h = match.home.goals_conceded_avg
        a = match.away.goals_conceded_avg
        combined = (h + a) / 2
        if self.market == "DC":
            dc = best_dc_key(match)
            if dc == "1X":
                prob = 0.70 + (a - h) * 0.06
            elif dc == "X2":
                prob = 0.70 + (h - a) * 0.06
            else:
                prob = 0.65 + abs(h - a) * 0.08
            reasoning = (
                f"{match.home.name} concede {h:.1f}/g, {match.away.name} concede {a:.1f}/g. "
                f"Defensive edge favors {DC_LABELS[dc]}."
            )
        elif self.market == "O1.5":
            prob = 0.55 + combined * 0.14
            reasoning = (
                f"{match.home.name} concede {h:.1f}/g, {match.away.name} concede {a:.1f}/g "
                f"(combined {combined:.2f}). Higher = more goals expected, safer for O1.5."
            )
        else:
            prob = 1.02 - combined * 0.07
            reasoning = (
                f"{match.home.name} concede {h:.1f}/g, {match.away.name} concede {a:.1f}/g "
                f"(combined {combined:.2f}). Lower = safer for U4.5."
            )
        return self._verdict(match, prob, reasoning)


class GoalsAgent(Agent):
    """Pure Poisson totals specialist."""

    name = "Striker"
    specialty = "Expected goals & totals specialist"
    emoji = "⚽"

    def analyze(self, match: Match) -> Verdict:
        probs = model_probabilities(match)
        xg = probs["_xg"]
        if self.market == "DC":
            dc = best_dc_key(match)
            prob = probs[dc]
            reasoning = (
                f"xG {xg['home']:.2f} vs {xg['away']:.2f}. "
                f"Model gives {DC_LABELS[dc]} {prob:.0%} probability."
            )
        else:
            prob = probs[self.market]
            label = "under 4.5" if self.market == "U4.5" else "over 1.5"
            reasoning = (
                f"Poisson xG {xg['home']:.2f}+{xg['away']:.2f}={xg['total']:.2f}. "
                f"Simulation says {prob:.0%} of games end {label}."
            )
        return self._verdict(match, prob, reasoning)


class FormAgent(Agent):
    """Uses combined attacking form."""

    name = "Trendsetter"
    specialty = "Recent form & attacking output"
    emoji = "📈"

    def analyze(self, match: Match) -> Verdict:
        total_gs = match.home.goals_scored_avg + match.away.goals_scored_avg
        form_gap = abs(match.home.last5_points - match.away.last5_points)
        if self.market == "DC":
            dc = best_dc_key(match)
            home_pts = match.home.last5_points
            away_pts = match.away.last5_points
            if dc == "1X":
                prob = 0.72 + (home_pts - away_pts) * 0.015
            elif dc == "X2":
                prob = 0.72 + (away_pts - home_pts) * 0.015
            else:
                prob = 0.65 + form_gap * 0.012
            reasoning = (
                f"Form {home_pts} vs {away_pts} pts (gap {form_gap}). "
                f"Trending toward {DC_LABELS[dc]}."
            )
            return self._verdict(match, prob, reasoning)
        elif self.market == "O1.5":
            if total_gs < 1.8:
                prob = 0.72
            elif total_gs < 2.5:
                prob = 0.82
            elif total_gs < 3.5:
                prob = 0.90
            else:
                prob = 0.94
            if form_gap >= 10:
                prob += 0.02  # mismatches tend to produce at least 2 goals
        else:
            if total_gs < 3:
                prob = 0.96
            elif total_gs < 4:
                prob = 0.92
            elif total_gs < 5:
                prob = 0.86
            else:
                prob = 0.78
            if form_gap >= 10:
                prob -= 0.03  # blowouts can push totals
        reasoning = (
            f"Combined scoring {total_gs:.1f} gpg, form gap {form_gap} pts — "
            f"mismatch risk adjusted."
        )
        return self._verdict(match, prob, reasoning)


class MarketAgent(Agent):
    """Reads the bookmaker price as crowd wisdom."""

    name = "Oddsmith"
    specialty = "Market consensus & edge detection"
    emoji = "💹"

    def analyze(self, match: Match) -> Verdict:
        if self.market == "DC":
            dc = best_dc_key(match)
            price = match.odds.get(dc)
        else:
            dc = None
            price = match.odds.get(self.market)
        label = DC_LABELS[dc] if dc else self.market
        if not price:
            return self._verdict(match, 0.0, f"No {label} market available.")
        implied = 1 / price
        prob = min(0.98, implied + 0.04)
        reasoning = (
            f"Market price {price:.2f} -> implied {implied:.0%}; "
            f"adjusted for bookmaker margin."
        )
        return self._verdict(match, prob, reasoning)


class TempoAgent(Agent):
    """Looks at pace/rating imbalance."""

    name = "Pacer"
    specialty = "Match tempo & game-state analyst"
    emoji = "⏱"

    def analyze(self, match: Match) -> Verdict:
        rating_gap = abs(match.home.rating - match.away.rating)
        gs_total = match.home.goals_scored_avg + match.away.goals_scored_avg
        if self.market == "DC":
            dc = best_dc_key(match)
            if rating_gap > 300:
                prob = 0.90
            elif rating_gap > 150:
                prob = 0.82
            else:
                prob = 0.72
            reasoning = (
                f"Rating gap {rating_gap}. "
                f"{'Clear favourite — safe DC cover.' if rating_gap > 200 else 'Close match — DC adds insurance.'}"
            )
            return self._verdict(match, prob, reasoning)
        elif self.market == "O1.5":
            if rating_gap > 400:
                prob = 0.91  # mismatch usually yields 2+ goals
            elif gs_total >= 3.5:
                prob = 0.92
            elif gs_total >= 2.5:
                prob = 0.84
            else:
                prob = 0.74
        else:
            if rating_gap > 400 and gs_total < 4.5:
                prob = 0.92  # favourite eases off once ahead
            elif rating_gap > 400:
                prob = 0.85
            elif gs_total < 3.5:
                prob = 0.94
            else:
                prob = 0.88
        reasoning = f"Rating gap {rating_gap}, total scoring {gs_total:.1f} gpg."
        return self._verdict(match, prob, reasoning)


class OracleAgent(Agent):
    """Consensus builder — averages the panel and penalises disagreement."""

    name = "Oracle"
    specialty = "Cross-agent consensus"
    emoji = "🔮"

    def __init__(self, panel: list[Agent], market: str = "U4.5"):
        super().__init__(market)
        self.panel = panel

    def analyze(self, match: Match) -> Verdict:
        verdicts = [a.analyze(match) for a in self.panel]
        probs = [v.probability for v in verdicts if v.probability > 0]
        if not probs:
            return self._verdict(match, 0.0, "Panel produced no opinion.")
        avg = sum(probs) / len(probs)
        weakest = min(probs)
        prob = 0.7 * avg + 0.3 * weakest
        reasoning = (
            f"{len(probs)} specialists avg {avg:.0%}, weakest {weakest:.0%}. "
            f"Consensus {prob:.0%}."
        )
        return self._verdict(match, prob, reasoning)


def build_panel(market: str = "U4.5") -> tuple[list[Agent], OracleAgent]:
    specialists: list[Agent] = [
        DefenceAgent(market),
        GoalsAgent(market),
        FormAgent(market),
        MarketAgent(market),
        TempoAgent(market),
    ]
    return specialists, OracleAgent(specialists, market)


def analyse_fixtures(matches: Iterable[Match], market: str = "U4.5") -> list[MatchAnalysis]:
    specialists, oracle = build_panel(market)
    results: list[MatchAnalysis] = []
    for m in matches:
        if market == "DC":
            dc = best_dc_key(m)
            odds_val = m.odds.get(dc)
            mkt_label = dc
        else:
            odds_val = m.odds.get(market)
            mkt_label = market
        verdicts = [a.analyze(m) for a in specialists]
        consensus = oracle.analyze(m)
        all_verdicts = verdicts + [consensus]
        probs = [v.probability for v in verdicts if v.probability > 0]
        results.append(
            MatchAnalysis(
                match=m,
                market=mkt_label,
                verdicts=all_verdicts,
                consensus_prob=consensus.probability,
                weakest_prob=min(probs) if probs else 0.0,
                market_odds=odds_val,
            )
        )
    results.sort(key=lambda r: -r.consensus_prob)
    return results


def _product(values: Iterable[float]) -> float:
    p = 1.0
    for v in values:
        p *= v
    return p


def _best_combo_for_n(
    pool: list[MatchAnalysis], n: int, target: float
) -> tuple[MatchAnalysis, ...] | None:
    """Among all n-leg combinations clearing target, pick the one with the
    highest average consensus (tiebreak: smallest overshoot)."""
    best: tuple[MatchAnalysis, ...] | None = None
    best_consensus = -1.0
    best_overshoot = float("inf")
    for combo in combinations(pool, n):
        product = _product(a.market_odds for a in combo)
        if product < target:
            continue
        avg_conf = sum(a.consensus_prob for a in combo) / n
        overshoot = product - target
        if (avg_conf > best_consensus + 1e-9
                or (abs(avg_conf - best_consensus) < 1e-9 and overshoot < best_overshoot)):
            best = combo
            best_consensus = avg_conf
            best_overshoot = overshoot
    return best


def build_market_slip(
    matches: Iterable[Match],
    market: str,
    target: float = TARGET_ACCA,
    threshold: float = CONSENSUS_THRESHOLD,
    preferred_legs: int = PREFERRED_LEGS,
) -> tuple[AgentSlip, list[MatchAnalysis]]:
    """Build an accumulator for `market` that clears `target`.

    Strategy: prefer exactly `preferred_legs` legs for comfort. Among all
    combinations of that size, pick the one with the highest average panel
    consensus (tiebreak: smallest overshoot). If no combination of that
    size qualifies, expand the search outward (preferred ± 1, ± 2, ...).
    """
    analyses = analyse_fixtures(matches, market)
    pool = [
        a for a in analyses
        if a.market_odds is not None
        and a.consensus_prob >= threshold
        and a.weakest_prob >= threshold - 0.10
    ]
    if len(pool) < 2:
        pool = [a for a in analyses if a.market_odds is not None]

    max_n = min(len(pool), 6)
    if max_n < 2:
        return AgentSlip(market=market), analyses

    order: list[int] = []
    for delta in range(0, 6):
        for sign in (-1, 1) if delta else (1,):
            n = preferred_legs + sign * delta
            if 2 <= n <= max_n and n not in order:
                order.append(n)

    best: tuple[MatchAnalysis, ...] | None = None
    for n in order:
        best = _best_combo_for_n(pool, n, target)
        if best:
            break

    slip = AgentSlip(market=market)
    if best:
        for a in best:
            slip.legs.append(SlipLeg(analysis=a, odds=a.market_odds))
    return slip, analyses


def build_under45_slip(matches, target=TARGET_ACCA, threshold=CONSENSUS_THRESHOLD,
                       preferred_legs=PREFERRED_LEGS):
    return build_market_slip(matches, "U4.5", target, threshold, preferred_legs)


def build_over15_slip(matches, target=TARGET_ACCA, threshold=CONSENSUS_THRESHOLD,
                      preferred_legs=PREFERRED_LEGS):
    return build_market_slip(matches, "O1.5", target, threshold, preferred_legs)


def build_dc_slip(matches, target=TARGET_ACCA, threshold=CONSENSUS_THRESHOLD,
                  preferred_legs=PREFERRED_LEGS):
    return build_market_slip(matches, "DC", target, threshold, preferred_legs)


def format_slip(slip: AgentSlip, target: float = TARGET_ACCA) -> str:
    if not slip.legs:
        return f"No qualifying {MARKET_LABELS.get(slip.market, slip.market)} picks found."
    label = MARKET_LABELS.get(slip.market, slip.market).upper()
    lines = ["=" * 74, f"AGENT PANEL — {label} ACCUMULATOR (target ~{target:.2f})", "=" * 74]
    for i, leg in enumerate(slip.legs, 1):
        a = leg.analysis
        lines += [
            f"\nLeg {i}: {a.headline()}  ({a.match.league})",
            f"   Market     : {MARKET_LABELS.get(slip.market, slip.market)} @ {leg.odds:.2f}",
            f"   Consensus  : {a.consensus_prob:.1%} (weakest agent {a.weakest_prob:.1%})",
        ]
        for v in a.verdicts:
            lines.append(f"     - {v.agent:<11} {v.confidence:5.1f}%  {v.reasoning}")
    lines += [
        "\n" + "-" * 74,
        f"Legs          : {len(slip.legs)}",
        f"Total odds    : {slip.total_odds:.3f}",
        f"Avg consensus : {slip.avg_confidence:.1f}%",
        f"$10 -> ${10 * slip.total_odds:.2f}",
        "=" * 74,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    from pathlib import Path
    from predictor import load_matches

    matches = load_matches(Path(__file__).parent / "sample_matches.json")
    u_slip, _ = build_under45_slip(matches)
    print(format_slip(u_slip))
    o_slip, _ = build_over15_slip(matches)
    print(format_slip(o_slip))
