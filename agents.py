"""Specialist prediction agents — two independent panels.

Each market has its own dedicated panel of specialists, an Oracle, and a
Guardian veto:

- UnderPanel (U4.5): UnderDefender, UnderGoaler, UnderGrinder, UnderMarket,
  UnderCeiling, UnderOracle, UnderGuardian.
- OverPanel (O1.5): OverAttacker, OverGoaler, OverScorer, OverMarket,
  OverTempo, OverOracle, OverGuardian.

Each agent is single-market (no runtime branching on self.market) so each
panel reads cleanly and can evolve independently.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable

from predictor import Match, model_probabilities

CONSENSUS_THRESHOLD = 0.80  # default fallback for unspecified markets
# Per-market consensus thresholds. U4.5 raised from 0.80 to 0.85 on
# 2026-05-16 after grader showed 85-90 band hits 90.9% (30/33) vs
# 80-85 band hits only 79.6% (43/54) — the 80-85 band is barely
# break-even after vig, while 85+ is clear edge. Accept fewer picks,
# concentrate stake in the proven sweet spot.
CONSENSUS_THRESHOLDS = {"U4.5": 0.85, "O1.5": 0.78, "1X": 0.92}
TARGET_ACCA = 1.5
PREFERRED_LEGS = 3

# Double Chance 1X safety filters — tuned very conservatively after a
# prior 1X iteration burned us. Only the clearest locks should qualify.
ONEX_MIN_RATING_GAP = 400
ONEX_MAX_HOME_ML = 1.50        # home moneyline must be short
ONEX_MIN_HOME_FORM = 7         # home last-5 points out of 15
ONEX_MAX_AWAY_FORM = 10        # penalise if away side in red-hot form
ONEX_MAX_AWAY_GS = 2.0         # penalise goal-threatening away sides
ONEX_MIN_PRICE = 1.05          # below this, market not pricing any edge
ONEX_MAX_PRICE = 1.20          # above this, not the kind of lock we want

# Guardian caps — applied as a final veto after Oracle consensus.
GUARDIAN_CAP = 0.75
GUARDIAN_SOFT_CAP = 0.78
RATING_GAP_BLOWOUT = 300         # >= this → blowout risk on U4.5
STRONG_ATTACKER_GS = 2.5         # max(gs_avg) above this → blowout risk on U4.5
LEAKY_DEFENCE_GC = 1.8           # max(gc_avg) above this → blowout risk on U4.5
PANEL_DISAGREEMENT_STDEV = 6.0   # specialist % stdev above this → cap at soft
SCORELESS_TEAM_GS = 1.0          # both teams below → O1.5 scoreless risk

MARKET_LABELS = {
    "U4.5": "Under 4.5 Goals",
    "O1.5": "Over 1.5 Goals",
    "1X": "Home Win or Draw (1X)",
}

HIGH_VARIANCE_CLUBS = frozenset({
    "Bayern Munich", "Real Madrid", "FC Barcelona", "Barcelona",
    "Paris Saint-Germain", "PSG",
    "Manchester City", "Liverpool", "Arsenal", "Chelsea",
    "Atalanta", "Bayer Leverkusen", "Borussia Dortmund", "RB Leipzig",
    "Napoli", "Internazionale", "Inter Milan", "Inter",
    "Aston Villa",
})
HIGH_VARIANCE_GS_SUM = 5.0
U45_HIGH_VARIANCE_CAP = 0.70


def is_high_variance_pair(match) -> bool:
    """Flag fixtures where the U4.5 market has elevated blowout risk.

    Expanded beyond elite clubs to catch Championship / lower-league
    mismatches where one-sided games regularly end 5-1 / 4-0.
    """
    if match.home.name in HIGH_VARIANCE_CLUBS or match.away.name in HIGH_VARIANCE_CLUBS:
        return True
    if (match.home.goals_scored_avg + match.away.goals_scored_avg) >= HIGH_VARIANCE_GS_SUM:
        return True
    if abs(match.home.rating - match.away.rating) >= RATING_GAP_BLOWOUT:
        return True
    if max(match.home.goals_scored_avg, match.away.goals_scored_avg) >= STRONG_ATTACKER_GS:
        return True
    return False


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


class Agent(ABC):
    name: str
    specialty: str
    emoji: str = ""
    market: str = ""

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


# ---------------------------------------------------------------------------
# UNDER 4.5 PANEL — specialists tuned for low-scoring reads.
# ---------------------------------------------------------------------------


class UnderDefender(Agent):
    """Reads combined defensive solidity — the lower, the safer for U4.5."""

    name = "Sentinel"
    specialty = "Defensive solidity"
    emoji = "🛡"
    market = "U4.5"

    def analyze(self, match: Match) -> Verdict:
        h = match.home.goals_conceded_avg
        a = match.away.goals_conceded_avg
        combined = (h + a) / 2
        prob = 1.02 - combined * 0.07
        reasoning = (
            f"{match.home.name} concede {h:.1f}/g, {match.away.name} concede {a:.1f}/g "
            f"(combined {combined:.2f}). Lower = safer for U4.5."
        )
        return self._verdict(match, prob, reasoning)


class UnderGoaler(Agent):
    """Pure Poisson under-tail read."""

    name = "Limiter"
    specialty = "Poisson under-tail"
    emoji = "🎯"
    market = "U4.5"

    def analyze(self, match: Match) -> Verdict:
        probs = model_probabilities(match)
        prob = probs["U4.5"]
        xg = probs["_xg"]
        reasoning = (
            f"Poisson xG {xg['home']:.2f}+{xg['away']:.2f}={xg['total']:.2f}. "
            f"Simulation says {prob:.0%} of games end under 4.5."
        )
        return self._verdict(match, prob, reasoning)


class UnderGrinder(Agent):
    """Low-scoring form watcher. Penalises wide form gaps (blowout risk)."""

    name = "Anchor"
    specialty = "Grinding-form watcher"
    emoji = "⚓"
    market = "U4.5"

    def analyze(self, match: Match) -> Verdict:
        total_gs = match.home.goals_scored_avg + match.away.goals_scored_avg
        form_gap = abs(match.home.last5_points - match.away.last5_points)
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


class UnderMarket(Agent):
    """Reads the bookmaker U4.5 price as crowd wisdom."""

    name = "Oddsmith"
    specialty = "U4.5 market reader"
    emoji = "💹"
    market = "U4.5"

    def analyze(self, match: Match) -> Verdict:
        price = match.odds.get("U4.5")
        if not price:
            return self._verdict(match, 0.0, "No U4.5 market available.")
        implied = 1 / price
        reasoning = (
            f"Market price {price:.2f} -> implied {implied:.0%} (raw, overround-inclusive)."
        )
        return self._verdict(match, implied, reasoning)


class UnderCeiling(Agent):
    """Blowout ceiling watcher. Wide rating gaps on U4.5 mean pile-on risk,
    not a tidy 1-0 grind."""

    name = "Ceiling"
    specialty = "Blowout / pile-on watcher"
    emoji = "⏱"
    market = "U4.5"

    def analyze(self, match: Match) -> Verdict:
        rating_gap = abs(match.home.rating - match.away.rating)
        gs_total = match.home.goals_scored_avg + match.away.goals_scored_avg
        if rating_gap > 400:
            prob = 0.78  # blowout risk — dominant team may not stop at 2
        elif rating_gap > 250 and gs_total >= 3.0:
            prob = 0.83  # moderate mismatch + some attacking output
        elif gs_total < 3.0:
            prob = 0.94
        elif gs_total < 4.0:
            prob = 0.90
        else:
            prob = 0.85
        reasoning = f"Rating gap {rating_gap}, total scoring {gs_total:.1f} gpg."
        return self._verdict(match, prob, reasoning)


class UnderOracle(Agent):
    """Consensus builder — averages the Under panel and penalises
    disagreement via a weakest-agent veto blend."""

    name = "Under Oracle"
    specialty = "Under-panel consensus"
    emoji = "🔮"
    market = "U4.5"

    def __init__(self, panel: list[Agent]):
        self.panel = panel

    def analyze(self, match: Match) -> Verdict:
        verdicts = [a.analyze(match) for a in self.panel]
        probs = [v.probability for v in verdicts if v.probability > 0]
        if not probs:
            return self._verdict(match, 0.0, "Panel produced no opinion.")
        avg = sum(probs) / len(probs)
        weakest = min(probs)
        prob = 0.5 * avg + 0.5 * weakest
        reasoning = (
            f"{len(probs)} specialists avg {avg:.0%}, weakest {weakest:.0%}. "
            f"Consensus {prob:.0%} (weakest-agent veto)."
        )
        return self._verdict(match, prob, reasoning)


class UnderGuardian(Agent):
    """Final arbiter for U4.5. Applies hard veto caps for blowout risk:

    - Wide rating gaps (>=300) → cap at 0.75.
    - A strong attacker (>=2.5 gs/g) or leaky defence (>=1.8 gc/g) → cap.
    - Panel disagreement (stdev > 6%) → soft cap at 0.78.

    Only caps; never raises. Output is the final U4.5 probability used by
    the slip builder.
    """

    name = "Under Guardian"
    specialty = "U4.5 veto & blowout defender"
    emoji = "⚖️"
    market = "U4.5"

    def __init__(self, panel: list[Agent], oracle: UnderOracle):
        self.panel = panel
        self.oracle = oracle

    def analyze(self, match: Match) -> Verdict:
        specialist_verdicts = [a.analyze(match) for a in self.panel]
        oracle_verdict = self.oracle.analyze(match)
        specialist_probs = [v.probability for v in specialist_verdicts if v.probability > 0]
        if not specialist_probs:
            return self._verdict(match, 0.0, "Panel produced no opinion; Guardian abstains.")

        prob = oracle_verdict.probability
        reasons: list[str] = []

        rating_gap = abs(match.home.rating - match.away.rating)
        max_gs = max(match.home.goals_scored_avg, match.away.goals_scored_avg)
        max_gc = max(match.home.goals_conceded_avg, match.away.goals_conceded_avg)

        # Collect blowout-risk triggers. A single trigger is tolerable; it
        # only hard-caps when two or more stack (the pattern that drove the
        # Coventry 5-1 / Forest 4-1 / Villa 4-3 losses).
        blowout_triggers: list[str] = []
        if rating_gap >= RATING_GAP_BLOWOUT:
            blowout_triggers.append(f"rating gap {rating_gap} >= {RATING_GAP_BLOWOUT}")
        if max_gs >= STRONG_ATTACKER_GS:
            blowout_triggers.append(f"top attacker {max_gs:.2f} gs/g")
        if max_gc >= LEAKY_DEFENCE_GC:
            blowout_triggers.append(f"leakiest defence {max_gc:.2f} gc/g")

        if len(blowout_triggers) >= 2:
            prob = min(prob, GUARDIAN_CAP)
            reasons.append("stacked blowout risk: " + "; ".join(blowout_triggers))
        elif blowout_triggers:
            reasons.append("single risk flag (not capping): " + blowout_triggers[0])

        n = len(specialist_probs)
        mean = sum(specialist_probs) / n
        variance = sum((p - mean) ** 2 for p in specialist_probs) / n
        stdev_pct = (variance ** 0.5) * 100
        if stdev_pct > PANEL_DISAGREEMENT_STDEV:
            prob = min(prob, GUARDIAN_SOFT_CAP)
            reasons.append(f"panel stdev {stdev_pct:.1f}% (disagreement)")

        if reasons:
            reasoning = f"Verdict {prob:.0%}: " + "; ".join(reasons) + "."
        else:
            reasoning = f"No veto triggers. Consensus held at {prob:.0%}."
        return self._verdict(match, prob, reasoning)


# ---------------------------------------------------------------------------
# OVER 1.5 PANEL — specialists tuned for goal-likely reads.
# ---------------------------------------------------------------------------


class OverAttacker(Agent):
    """Reads how leaky the two defences are — higher combined = more goals."""

    name = "Striker"
    specialty = "Offensive output"
    emoji = "🗡"
    market = "O1.5"

    def analyze(self, match: Match) -> Verdict:
        h = match.home.goals_conceded_avg
        a = match.away.goals_conceded_avg
        combined = (h + a) / 2
        prob = 0.55 + combined * 0.14
        reasoning = (
            f"{match.home.name} concede {h:.1f}/g, {match.away.name} concede {a:.1f}/g "
            f"(combined {combined:.2f}). Higher = more goals expected, safer for O1.5."
        )
        return self._verdict(match, prob, reasoning)


class OverGoaler(Agent):
    """Pure Poisson over-tail read."""

    name = "Torrent"
    specialty = "Poisson over-tail"
    emoji = "⚽"
    market = "O1.5"

    def analyze(self, match: Match) -> Verdict:
        probs = model_probabilities(match)
        prob = probs["O1.5"]
        xg = probs["_xg"]
        reasoning = (
            f"Poisson xG {xg['home']:.2f}+{xg['away']:.2f}={xg['total']:.2f}. "
            f"Simulation says {prob:.0%} of games end over 1.5."
        )
        return self._verdict(match, prob, reasoning)


class OverScorer(Agent):
    """Scoring-form watcher. Form mismatches tend to yield 2+ goals."""

    name = "Streak"
    specialty = "Scoring-form watcher"
    emoji = "📈"
    market = "O1.5"

    def analyze(self, match: Match) -> Verdict:
        total_gs = match.home.goals_scored_avg + match.away.goals_scored_avg
        form_gap = abs(match.home.last5_points - match.away.last5_points)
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
        reasoning = (
            f"Combined scoring {total_gs:.1f} gpg, form gap {form_gap} pts — "
            f"mismatch boost applied."
        )
        return self._verdict(match, prob, reasoning)


class OverMarket(Agent):
    """Reads the bookmaker O1.5 price as crowd wisdom."""

    name = "Tipster"
    specialty = "O1.5 market reader"
    emoji = "💹"
    market = "O1.5"

    def analyze(self, match: Match) -> Verdict:
        price = match.odds.get("O1.5")
        if not price:
            return self._verdict(match, 0.0, "No O1.5 market available.")
        implied = 1 / price
        reasoning = (
            f"Market price {price:.2f} -> implied {implied:.0%} (raw, overround-inclusive)."
        )
        return self._verdict(match, implied, reasoning)


class OverTempo(Agent):
    """Pace & game-state reader. Mismatches usually yield 2+ goals."""

    name = "Ignition"
    specialty = "Pace & game-state"
    emoji = "⚡"
    market = "O1.5"

    def analyze(self, match: Match) -> Verdict:
        rating_gap = abs(match.home.rating - match.away.rating)
        gs_total = match.home.goals_scored_avg + match.away.goals_scored_avg
        if rating_gap > 400:
            prob = 0.91  # mismatch usually yields 2+ goals
        elif gs_total >= 3.5:
            prob = 0.92
        elif gs_total >= 2.5:
            prob = 0.84
        else:
            prob = 0.74
        reasoning = f"Rating gap {rating_gap}, total scoring {gs_total:.1f} gpg."
        return self._verdict(match, prob, reasoning)


class OverOracle(Agent):
    """Consensus builder — averages the Over panel and penalises
    disagreement via a weakest-agent veto blend."""

    name = "Over Oracle"
    specialty = "Over-panel consensus"
    emoji = "🔮"
    market = "O1.5"

    def __init__(self, panel: list[Agent]):
        self.panel = panel

    def analyze(self, match: Match) -> Verdict:
        verdicts = [a.analyze(match) for a in self.panel]
        probs = [v.probability for v in verdicts if v.probability > 0]
        if not probs:
            return self._verdict(match, 0.0, "Panel produced no opinion.")
        avg = sum(probs) / len(probs)
        weakest = min(probs)
        prob = 0.5 * avg + 0.5 * weakest
        reasoning = (
            f"{len(probs)} specialists avg {avg:.0%}, weakest {weakest:.0%}. "
            f"Consensus {prob:.0%} (weakest-agent veto)."
        )
        return self._verdict(match, prob, reasoning)


class OverGuardian(Agent):
    """Final arbiter for O1.5. Applies veto caps for scoreless risk:

    - Both teams averaging <1.0 gs/g → cap at 0.75 (scoreless risk).
    - Panel disagreement (stdev > 6%) → soft cap at 0.78.

    Only caps; never raises. Output is the final O1.5 probability used by
    the slip builder.
    """

    name = "Over Guardian"
    specialty = "O1.5 veto arbiter"
    emoji = "⚖️"
    market = "O1.5"

    def __init__(self, panel: list[Agent], oracle: OverOracle):
        self.panel = panel
        self.oracle = oracle

    def analyze(self, match: Match) -> Verdict:
        specialist_verdicts = [a.analyze(match) for a in self.panel]
        oracle_verdict = self.oracle.analyze(match)
        specialist_probs = [v.probability for v in specialist_verdicts if v.probability > 0]
        if not specialist_probs:
            return self._verdict(match, 0.0, "Panel produced no opinion; Guardian abstains.")

        prob = oracle_verdict.probability
        reasons: list[str] = []

        if (match.home.goals_scored_avg < SCORELESS_TEAM_GS
                and match.away.goals_scored_avg < SCORELESS_TEAM_GS):
            prob = min(prob, GUARDIAN_CAP)
            reasons.append("both sides < 1.0 gs/g (scoreless risk)")

        n = len(specialist_probs)
        mean = sum(specialist_probs) / n
        variance = sum((p - mean) ** 2 for p in specialist_probs) / n
        stdev_pct = (variance ** 0.5) * 100
        if stdev_pct > PANEL_DISAGREEMENT_STDEV:
            prob = min(prob, GUARDIAN_SOFT_CAP)
            reasons.append(f"panel stdev {stdev_pct:.1f}% (disagreement)")

        if reasons:
            reasoning = f"Cap {prob:.0%}: " + "; ".join(reasons) + "."
        else:
            reasoning = f"No veto triggers. Consensus held at {prob:.0%}."
        return self._verdict(match, prob, reasoning)


# ---------------------------------------------------------------------------
# DOUBLE CHANCE 1X PANEL — single-leg "lock of the day", conservative filters.
# ---------------------------------------------------------------------------


class OneFavourite(Agent):
    """Only high-confidence when the home side is a decisive favourite."""

    name = "Vanguard"
    specialty = "Favourite strength"
    emoji = "🏰"
    market = "1X"

    def analyze(self, match: Match) -> Verdict:
        gap = match.home.rating - match.away.rating  # signed — home must lead
        if gap >= ONEX_MIN_RATING_GAP:
            prob = 0.95
        elif gap >= 250:
            prob = 0.82
        else:
            prob = 0.55
        reasoning = f"Home rating {match.home.rating} vs away {match.away.rating} (gap {gap:+})."
        return self._verdict(match, prob, reasoning)


class OneForm(Agent):
    """Home team's last-5 points form — a shaky home side is not a lock."""

    name = "Momentum"
    specialty = "Home form"
    emoji = "🔥"
    market = "1X"

    def analyze(self, match: Match) -> Verdict:
        pts = match.home.last5_points
        if pts >= 11:
            prob = 0.94
        elif pts >= ONEX_MIN_HOME_FORM:
            prob = 0.85
        else:
            prob = 0.60
        reasoning = f"Home last-5: {pts} pts."
        return self._verdict(match, prob, reasoning)


class OneShield(Agent):
    """Home defensive solidity — stopping the opposition scoring = no upset."""

    name = "Bulwark"
    specialty = "Home defensive record"
    emoji = "🛡"
    market = "1X"

    def analyze(self, match: Match) -> Verdict:
        gc = match.home.goals_conceded_avg
        if gc <= 0.9:
            prob = 0.93
        elif gc <= 1.3:
            prob = 0.85
        else:
            prob = 0.68
        reasoning = f"Home concede {gc:.1f}/g."
        return self._verdict(match, prob, reasoning)


class OneMarket(Agent):
    """Implied probability from the derived 1X price. Outside the sweet
    spot (1.05–1.20), the market is either scared (too short = not
    pricing correctly) or not confirming the lock (too long)."""

    name = "Pricewatch"
    specialty = "1X market reader"
    emoji = "💹"
    market = "1X"

    def analyze(self, match: Match) -> Verdict:
        price = match.odds.get("1X")
        if not price:
            return self._verdict(match, 0.0, "No 1X market available.")
        implied = 1 / price
        if price < ONEX_MIN_PRICE or price > ONEX_MAX_PRICE:
            reasoning = f"Price {price:.2f} outside sweet spot {ONEX_MIN_PRICE}-{ONEX_MAX_PRICE} — market not confirming."
            return self._verdict(match, 0.55, reasoning)
        reasoning = f"1X price {price:.2f} -> implied {implied:.0%} (raw)."
        return self._verdict(match, implied, reasoning)


class OneUpsetWatch(Agent):
    """Penalises in-form, goal-threatening away sides — the profile that
    turns an apparent lock into a drawn-out scramble."""

    name = "Watchtower"
    specialty = "Upset-risk watcher"
    emoji = "👁"
    market = "1X"

    def analyze(self, match: Match) -> Verdict:
        away_pts = match.away.last5_points
        away_gs = match.away.goals_scored_avg
        if away_pts >= ONEX_MAX_AWAY_FORM or away_gs >= ONEX_MAX_AWAY_GS:
            prob = 0.55  # flagged — away side can punish
        elif away_pts >= 7 or away_gs >= 1.5:
            prob = 0.78
        else:
            prob = 0.93
        reasoning = f"Away last-5: {away_pts} pts, scoring {away_gs:.1f}/g."
        return self._verdict(match, prob, reasoning)


class OneOracle(Agent):
    """Averages the 1X panel with a weakest-agent veto blend."""

    name = "1X Oracle"
    specialty = "1X consensus"
    emoji = "🔮"
    market = "1X"

    def __init__(self, panel: list[Agent]):
        self.panel = panel

    def analyze(self, match: Match) -> Verdict:
        verdicts = [a.analyze(match) for a in self.panel]
        probs = [v.probability for v in verdicts if v.probability > 0]
        if not probs:
            return self._verdict(match, 0.0, "Panel produced no opinion.")
        avg = sum(probs) / len(probs)
        weakest = min(probs)
        prob = 0.5 * avg + 0.5 * weakest
        reasoning = (
            f"{len(probs)} specialists avg {avg:.0%}, weakest {weakest:.0%}. "
            f"Consensus {prob:.0%} (weakest-agent veto)."
        )
        return self._verdict(match, prob, reasoning)


class OneGuardian(Agent):
    """Aggressive veto arbiter. Any single red flag hard-caps well below
    the 0.92 threshold — picks only clear when every safety condition
    is met simultaneously.
    """

    name = "1X Guardian"
    specialty = "Lock-of-the-day arbiter"
    emoji = "⚖️"
    market = "1X"

    HARD_CAP = 0.55   # used for disqualifying red flags
    SOFT_CAP = 0.80   # used for elevated-risk fixtures

    def __init__(self, panel: list[Agent], oracle: OneOracle):
        self.panel = panel
        self.oracle = oracle

    def analyze(self, match: Match) -> Verdict:
        oracle_verdict = self.oracle.analyze(match)
        prob = oracle_verdict.probability
        reasons: list[str] = []

        gap = match.home.rating - match.away.rating  # signed
        home_ml = match.odds.get("1")
        onex_price = match.odds.get("1X")

        # Hard disqualifiers — if any fires, this isn't a lock.
        if gap < ONEX_MIN_RATING_GAP:
            prob = min(prob, self.HARD_CAP)
            reasons.append(f"rating gap {gap:+} < {ONEX_MIN_RATING_GAP}")
        if not home_ml or home_ml > ONEX_MAX_HOME_ML:
            prob = min(prob, self.HARD_CAP)
            reasons.append(f"home ml {home_ml} > {ONEX_MAX_HOME_ML} (market not confirming)")
        if not onex_price or onex_price < ONEX_MIN_PRICE or onex_price > ONEX_MAX_PRICE:
            prob = min(prob, self.HARD_CAP)
            reasons.append(f"1X price {onex_price} outside {ONEX_MIN_PRICE}-{ONEX_MAX_PRICE}")
        if match.home.last5_points < ONEX_MIN_HOME_FORM:
            prob = min(prob, self.HARD_CAP)
            reasons.append(f"home form {match.home.last5_points} < {ONEX_MIN_HOME_FORM} pts")

        # Soft flags — elevated upset risk but not automatic disqualify.
        if match.away.last5_points >= ONEX_MAX_AWAY_FORM:
            prob = min(prob, self.SOFT_CAP)
            reasons.append(f"away form {match.away.last5_points} pts (upset risk)")
        if match.away.goals_scored_avg >= ONEX_MAX_AWAY_GS:
            prob = min(prob, self.SOFT_CAP)
            reasons.append(f"away scoring {match.away.goals_scored_avg:.1f}/g (upset risk)")

        if reasons:
            reasoning = f"Cap {prob:.0%}: " + "; ".join(reasons) + "."
        else:
            reasoning = f"All safety checks passed. Consensus held at {prob:.0%}."
        return self._verdict(match, prob, reasoning)


# ---------------------------------------------------------------------------
# Panel assembly & fixture analysis.
# ---------------------------------------------------------------------------


def build_panel(market: str) -> tuple[list[Agent], Agent, Agent]:
    """Return (specialists, oracle, guardian) for the requested market."""
    if market == "U4.5":
        specialists: list[Agent] = [
            UnderDefender(),
            UnderGoaler(),
            UnderGrinder(),
            UnderMarket(),
            UnderCeiling(),
        ]
        oracle = UnderOracle(specialists)
        guardian = UnderGuardian(specialists, oracle)
        return specialists, oracle, guardian
    if market == "O1.5":
        specialists = [
            OverAttacker(),
            OverGoaler(),
            OverScorer(),
            OverMarket(),
            OverTempo(),
        ]
        oracle = OverOracle(specialists)
        guardian = OverGuardian(specialists, oracle)
        return specialists, oracle, guardian
    if market == "1X":
        specialists = [
            OneFavourite(),
            OneForm(),
            OneShield(),
            OneMarket(),
            OneUpsetWatch(),
        ]
        oracle = OneOracle(specialists)
        guardian = OneGuardian(specialists, oracle)
        return specialists, oracle, guardian
    raise ValueError(f"Unknown market: {market}")


def analyse_fixtures(matches: Iterable[Match], market: str = "U4.5") -> list[MatchAnalysis]:
    specialists, oracle, guardian = build_panel(market)
    results: list[MatchAnalysis] = []
    for m in matches:
        odds_val = m.odds.get(market)
        verdicts = [a.analyze(m) for a in specialists]
        consensus = oracle.analyze(m)
        guard = guardian.analyze(m)
        all_verdicts = verdicts + [consensus, guard]
        probs = [v.probability for v in verdicts if v.probability > 0]
        # Guardian output replaces Oracle as the authoritative consensus_prob.
        consensus_prob = guard.probability
        weakest_prob = min(probs) if probs else 0.0
        if market == "U4.5" and is_high_variance_pair(m):
            consensus_prob = min(consensus_prob, U45_HIGH_VARIANCE_CAP)
            weakest_prob = min(weakest_prob, U45_HIGH_VARIANCE_CAP)
        # Weakest also cannot exceed Guardian — disagreement shouldn't pass filter.
        weakest_prob = min(weakest_prob, consensus_prob)
        results.append(
            MatchAnalysis(
                match=m,
                market=market,
                verdicts=all_verdicts,
                consensus_prob=consensus_prob,
                weakest_prob=weakest_prob,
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


def diagnose_filter(
    analyses: list[MatchAnalysis],
    market: str,
    threshold: float | None = None,
    target: float = TARGET_ACCA,
    preferred_legs: int = PREFERRED_LEGS,
    exclude_match_ids: Iterable[str] | None = None,
) -> dict:
    """Explain why each fixture passed/failed the slip-pool filter.

    Returns structured diagnostics so daily.py can log why a market ended up
    with 0 legs despite strong-looking consensus numbers (e.g. the weakest
    floor tripped, or the odds-target was unreachable even with best combos).
    """
    if threshold is None:
        threshold = CONSENSUS_THRESHOLDS.get(market, CONSENSUS_THRESHOLD)
    min_weakest = threshold - 0.10
    excluded = set(exclude_match_ids or ())
    rows = []
    for a in analyses:
        if a.match.match_id in excluded:
            reason = "excluded (cross-market)"
        elif a.market_odds is None:
            reason = "no-odds"
        elif a.consensus_prob < threshold:
            reason = f"consensus {a.consensus_prob*100:.1f}% < {threshold*100:.0f}%"
        elif a.weakest_prob < min_weakest:
            reason = f"weakest {a.weakest_prob*100:.1f}% < {min_weakest*100:.0f}%"
        else:
            reason = "passed"
        rows.append({
            "fixture": a.headline(),
            "league": a.match.league,
            "consensus": round(a.consensus_prob * 100, 1),
            "weakest": round(a.weakest_prob * 100, 1),
            "odds": a.market_odds,
            "reason": reason,
        })

    passed = [r for r in rows if r["reason"] == "passed"]
    min_legs = 1 if preferred_legs <= 1 else 2
    max_odds_product: float | None = None
    if len(passed) >= min_legs:
        odds_sorted = sorted((r["odds"] for r in passed if r["odds"]), reverse=True)
        take = min(preferred_legs, len(odds_sorted))
        if take >= min_legs:
            p = 1.0
            for v in odds_sorted[:take]:
                p *= v
            max_odds_product = round(p, 3)

    return {
        "threshold": round(threshold * 100, 1),
        "min_weakest": round(min_weakest * 100, 1),
        "target": target,
        "preferred_legs": preferred_legs,
        "n_analysed": len(rows),
        "n_passed": len(passed),
        "max_attainable_odds": max_odds_product,
        "odds_target_reachable": (
            max_odds_product is not None and max_odds_product >= target
        ),
        "rows": rows,
    }


def build_market_slip(
    matches: Iterable[Match],
    market: str,
    target: float = TARGET_ACCA,
    threshold: float | None = None,
    preferred_legs: int = PREFERRED_LEGS,
    exclude_match_ids: Iterable[str] | None = None,
) -> tuple[AgentSlip, list[MatchAnalysis]]:
    """Build an accumulator for `market` that clears `target`.

    Strategy: prefer exactly `preferred_legs` legs for comfort. Among all
    combinations of that size, pick the one with the highest average panel
    consensus (tiebreak: smallest overshoot). If no combination of that
    size qualifies, expand the search outward (preferred ± 1, ± 2, ...).

    No-bet semantics: if fewer than 2 fixtures clear the threshold, an empty
    slip is returned. Skipping a day is preferable to forcing a low-quality
    acca from the unqualified pool.

    `exclude_match_ids` lets the caller drop specific fixtures from
    consideration (used by daily.py to prevent the same fixture appearing
    on both the U4.5 and O1.5 slips of the day).
    """
    if threshold is None:
        threshold = CONSENSUS_THRESHOLDS.get(market, CONSENSUS_THRESHOLD)
    analyses = analyse_fixtures(matches, market)
    excluded = set(exclude_match_ids or ())
    pool = [
        a for a in analyses
        if a.market_odds is not None
        and a.match.match_id not in excluded
        and a.consensus_prob >= threshold
        and a.weakest_prob >= threshold - 0.10
    ]

    max_n = min(len(pool), 6)
    min_legs = 1 if preferred_legs <= 1 else 2
    if max_n < min_legs:
        return AgentSlip(market=market), analyses

    order: list[int] = []
    for delta in range(0, 6):
        for sign in (-1, 1) if delta else (1,):
            n = preferred_legs + sign * delta
            if min_legs <= n <= max_n and n not in order:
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


def build_under45_slip(matches, target=TARGET_ACCA, threshold=None,
                       preferred_legs=PREFERRED_LEGS, exclude_match_ids=None):
    return build_market_slip(matches, "U4.5", target, threshold, preferred_legs,
                             exclude_match_ids)


def build_over15_slip(matches, target=TARGET_ACCA, threshold=None,
                      preferred_legs=PREFERRED_LEGS, exclude_match_ids=None):
    return build_market_slip(matches, "O1.5", target, threshold, preferred_legs,
                             exclude_match_ids)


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
            lines.append(f"     - {v.agent:<15} {v.confidence:5.1f}%  {v.reasoning}")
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
