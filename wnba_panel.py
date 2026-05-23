"""WNBA totals (Over/Under) prediction panel.

Mirrors nba_panel.py but with WNBA-calibrated constants. The WNBA is a
lower-scoring, lower-pace league (~163 total vs the NBA's ~225), so the
total-distribution stdev, points-per-possession, and all point-scaled
edge caps are smaller. Fully isolated from the NBA and soccer pipelines
— no shared types.

  - PaceProphet:    combined possessions per game
  - OffenseAnalyst: combined offensive output
  - DefenseAnalyst: combined defensive resistance
  - MarketReader:   how big is our edge vs the book line
  - RestRadar:      home/away rest days, back-to-back penalty
  - WNBAOracle:     blends specialist totals into a single expected
  - WNBAGuardian:   vetoes when signals conflict or edge is suspiciously huge
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from statistics import pstdev
from typing import Iterable

from wnba_scout import LEAGUE_AVG, TEAM_STATS

# WNBA total points distribute roughly normally around the true mean.
# Stdev is tighter than the NBA's (~13) because the league scores less;
# ~10 is a reasonable WNBA mid-range. Retune after 2 weeks of grading.
TOTAL_STDEV = 10.0

# Strict threshold for a brand-new market with zero calibration history.
# Tighten/loosen after 2 weeks of grading.
WNBA_CONSENSUS_THRESHOLD = 0.65
WNBA_GUARDIAN_CAP = 0.75
WNBA_GUARDIAN_SOFT_CAP = 0.70

# Concentration cap: take at most this many picks per day, ranked by
# consensus_prob desc. If fewer clear the threshold, we take what we have.
WNBA_MAX_PICKS_PER_DAY = 2

# Edge sanity caps — if our model disagrees with the book by more than this,
# the book is almost certainly seeing something we aren't (injury, lineup).
# Scaled down from the NBA caps by the ~0.72 total-magnitude ratio.
SUSPICIOUS_EDGE_PTS = 6.0
HARD_EDGE_PTS = 9.0
PANEL_DISAGREEMENT_PTS = 4.0  # specialist total stdev > this → cap

# Playoff regime: regular-season-trained team stats systematically over-project
# postseason totals (shorter rotations, tighter defense). Subtract a fixed
# shift from the Oracle blend during the WNBA playoff window (Sep–Oct).
PLAYOFF_TOTAL_SHIFT = 4.0
PLAYOFF_WINDOW_START = (9, 14)   # September 14
PLAYOFF_WINDOW_END = (10, 25)    # October 25

# Season-shift: TEAM_STATS is seeded from 2025 averages because the 2026
# season had only 2-3 games per team when seeded. Observed 2026 book totals
# run well above what 2025 averages project (scoring has jumped year-over-
# year), so the panel was producing a structural Under bias on every slate.
# First-pass +3.0 (2026-05-16) was insufficient: 2026-05-15 slate-grading
# showed 2 suppressed Overs both winning, with actuals 7-23 pts above their
# lines (Tempo/Sparks 194 vs 170.5; Sky/Mercury 174 vs 166.5). Bumped to
# +6.0 to bring the model closer to observed 2026 scoring. Retune again
# once we have 2 weeks of actual picks (not just observational) graded.
LEAGUE_BASELINE_SHIFT = 6.0


def _is_playoff_window(today: date | None = None) -> bool:
    today = today or date.today()
    return PLAYOFF_WINDOW_START <= (today.month, today.day) <= PLAYOFF_WINDOW_END


def _norm_cdf(z: float) -> float:
    """Standard-normal CDF via erf (no scipy dep)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _under_prob(expected_total: float, line: float) -> float:
    """P(actual_total < line) given expected_total and TOTAL_STDEV."""
    if line is None:
        return 0.5
    z = (line - expected_total) / TOTAL_STDEV
    return _norm_cdf(z)


@dataclass
class WNBATeamForm:
    name: str
    ppg: float
    opp_ppg: float
    pace: float
    rest_days: int = 1  # populated by scheduler/scout when available


@dataclass
class WNBAGame:
    event_id: str
    league: str
    kickoff: str
    home: WNBATeamForm
    away: WNBATeamForm
    book_line: float | None
    match_id: str = ""

    def headline(self) -> str:
        return f"{self.away.name} @ {self.home.name}"


@dataclass
class WNBAVerdict:
    agent: str
    specialty: str
    expected_total: float          # this agent's point projection
    confidence: float              # 0-100 — how strongly the agent commits
    reasoning: str


@dataclass
class WNBAAnalysis:
    game: WNBAGame
    verdicts: list[WNBAVerdict]
    expected_total: float          # Oracle-blended
    side: str                      # "Over" or "Under"
    consensus_prob: float          # P(side hits) after Guardian
    raw_prob: float                # P(side hits) before Guardian cap
    edge_pts: float | None         # signed: positive → Under lean
    book_line: float | None
    notes: list[str] = field(default_factory=list)


class WNBAAgent(ABC):
    name: str
    specialty: str
    emoji: str = ""

    @abstractmethod
    def analyze(self, game: WNBAGame) -> WNBAVerdict: ...

    def _verdict(self, expected: float, confidence: float, reasoning: str) -> WNBAVerdict:
        return WNBAVerdict(
            agent=self.name,
            specialty=self.specialty,
            expected_total=round(expected, 1),
            confidence=round(min(99.0, max(1.0, confidence)), 1),
            reasoning=reasoning,
        )


class PaceProphet(WNBAAgent):
    """Estimates total via combined pace × league-avg points-per-possession."""

    name = "Tempo"
    specialty = "Pace + possessions"
    emoji = "PCE"

    def analyze(self, game: WNBAGame) -> WNBAVerdict:
        pace = (game.home.pace + game.away.pace) / 2
        # WNBA league-avg points per possession ≈ 1.06 (81.7 ppg / 77.3 pace).
        ppp = 1.06
        # pace IS possessions per team per 40 min; both teams have ~equal
        # possessions, so total points ≈ 2 * pace * ppp.
        expected = 2 * pace * ppp
        return self._verdict(
            expected, 60.0,
            f"Pace {game.home.pace:.1f} + {game.away.pace:.1f} = {2*pace:.1f} possessions × "
            f"{ppp} ppp -> {expected:.1f} pts."
        )


class OffenseAnalyst(WNBAAgent):
    """Pure points-for read — projects totals from offensive output."""

    name = "Striker"
    specialty = "Combined offensive output"
    emoji = "OFF"

    def analyze(self, game: WNBAGame) -> WNBAVerdict:
        # Each team's expected points = average of their offense and opponent's defense.
        h = (game.home.ppg + game.away.opp_ppg) / 2
        a = (game.away.ppg + game.home.opp_ppg) / 2
        expected = h + a
        # Pace adjustment.
        pace_factor = ((game.home.pace + game.away.pace) / 2) / LEAGUE_AVG[2]
        expected *= pace_factor
        # Confidence rises when both teams have similar offensive levels (less variance).
        diff = abs(game.home.ppg - game.away.ppg)
        conf = 70.0 - min(20.0, diff * 1.5)
        return self._verdict(
            expected, conf,
            f"Home expects {h:.1f} ({game.home.ppg:.1f} off vs {game.away.opp_ppg:.1f} def), "
            f"away expects {a:.1f}, pace×{pace_factor:.2f} -> {expected:.1f}."
        )


class DefenseAnalyst(WNBAAgent):
    """Combined defensive solidity — lower opp_ppg → under bias."""

    name = "Sentinel"
    specialty = "Combined defensive resistance"
    emoji = "DEF"

    def analyze(self, game: WNBAGame) -> WNBAVerdict:
        avg_def = (game.home.opp_ppg + game.away.opp_ppg) / 2
        # Treat avg_def as the per-team opponent-points proxy.
        expected = avg_def * 2
        # Pace adjustment.
        pace_factor = ((game.home.pace + game.away.pace) / 2) / LEAGUE_AVG[2]
        expected *= pace_factor
        return self._verdict(
            expected, 60.0,
            f"Combined opp PPG {avg_def:.1f} × 2 × pace {pace_factor:.2f} -> {expected:.1f}. "
            "Lower combined opp_ppg pulls totals down."
        )


class MarketReader(WNBAAgent):
    """Anchors against the book line — sharp money is the wisdom of the crowd.

    Trusts the book heavily when no other signal is screaming. Reduces confidence
    when our model disagrees with the line by an absurd amount (we're probably
    missing news the book has).
    """

    name = "Market"
    specialty = "Book line anchor"
    emoji = "MKT"

    def analyze(self, game: WNBAGame) -> WNBAVerdict:
        if game.book_line is None:
            return self._verdict(
                LEAGUE_AVG[0] * 2, 30.0,
                "No book line exposed — anchoring at league-average total."
            )
        return self._verdict(
            game.book_line, 65.0,
            f"Book line {game.book_line}. Sharp money has reasons; default to it absent stronger signal."
        )


class RestRadar(WNBAAgent):
    """Rest-day differential. Back-to-backs lower scoring.

    Without a schedule fetch, defaults rest_days=1 (yesterday played) which is
    neutral. When the scout populates rest_days from team schedules, this fires.
    """

    name = "Recovery"
    specialty = "Rest-day differential"
    emoji = "RST"

    def analyze(self, game: WNBAGame) -> WNBAVerdict:
        h_rest = game.home.rest_days
        a_rest = game.away.rest_days
        # Both on B2B: -4 pts; one on B2B: -2 pts; 2+ days both: +1 pt.
        adj = 0.0
        flags = []
        if h_rest == 0:
            adj -= 2.0
            flags.append("home B2B")
        if a_rest == 0:
            adj -= 2.0
            flags.append("away B2B")
        if h_rest >= 2 and a_rest >= 2:
            adj += 1.0
            flags.append("both rested")
        baseline = (
            (game.home.ppg + game.away.opp_ppg) / 2
            + (game.away.ppg + game.home.opp_ppg) / 2
        )
        expected = baseline + adj
        msg = f"Rest H={h_rest}d A={a_rest}d -> adj {adj:+.1f}pts ({', '.join(flags) or 'neutral'})."
        return self._verdict(expected, 50.0 if abs(adj) >= 2 else 35.0, msg)


class WNBAOracle(WNBAAgent):
    """Confidence-weighted blend of specialists into a single expected total."""

    name = "Oracle"
    specialty = "Panel synthesis"
    emoji = "ORC"

    def __init__(self, panel: list[WNBAAgent]):
        self.panel = panel

    def analyze(self, game: WNBAGame) -> WNBAVerdict:
        sub_verdicts = [a.analyze(game) for a in self.panel]
        weights = [v.confidence for v in sub_verdicts]
        if sum(weights) == 0:
            expected = sum(v.expected_total for v in sub_verdicts) / len(sub_verdicts)
        else:
            expected = sum(v.expected_total * w for v, w in zip(sub_verdicts, weights)) / sum(weights)
        spread = pstdev([v.expected_total for v in sub_verdicts]) if len(sub_verdicts) > 1 else 0.0
        avg_conf = sum(weights) / len(weights)
        notes = []
        if LEAGUE_BASELINE_SHIFT:
            expected += LEAGUE_BASELINE_SHIFT
            notes.append(f"season shift +{LEAGUE_BASELINE_SHIFT:.1f}pts")
        if _is_playoff_window():
            expected -= PLAYOFF_TOTAL_SHIFT
            notes.append(f"playoff regime -{PLAYOFF_TOTAL_SHIFT:.1f}pts")
        tail = (" " + "; ".join(notes) + ".") if notes else ""
        return self._verdict(
            expected, avg_conf,
            f"Blended {len(sub_verdicts)} specialists -> {expected:.1f} (spread {spread:.1f}pts).{tail}"
        )


class WNBAGuardian(WNBAAgent):
    """Veto layer. Caps confidence when:

    - Edge vs book line exceeds SUSPICIOUS_EDGE_PTS (book sees something we don't)
    - Specialists disagree by > PANEL_DISAGREEMENT_PTS (model is unstable)
    - Edge exceeds HARD_EDGE_PTS (almost certainly missing news; hard cap)
    """

    name = "Guardian"
    specialty = "Risk veto"
    emoji = "GRD"

    def __init__(self, panel: list[WNBAAgent], oracle: WNBAOracle):
        self.panel = panel
        self.oracle = oracle

    def analyze(self, game: WNBAGame) -> WNBAVerdict:
        sub_verdicts = [a.analyze(game) for a in self.panel]
        oracle_v = self.oracle.analyze(game)
        expected = oracle_v.expected_total
        spread = pstdev([v.expected_total for v in sub_verdicts]) if len(sub_verdicts) > 1 else 0.0

        if game.book_line is None:
            return self._verdict(
                expected, 30.0,
                "No book line — Guardian cannot evaluate edge. Skip pick."
            )

        edge_pts = game.book_line - expected  # positive → Under lean
        side = "Under" if edge_pts > 0 else "Over"
        raw_prob = max(_under_prob(expected, game.book_line),
                       1 - _under_prob(expected, game.book_line))

        capped = raw_prob
        notes: list[str] = []

        if abs(edge_pts) >= HARD_EDGE_PTS:
            capped = min(capped, 0.55)
            notes.append(f"edge |{edge_pts:.1f}| >= {HARD_EDGE_PTS} (book has news we don't)")
        elif abs(edge_pts) >= SUSPICIOUS_EDGE_PTS:
            capped = min(capped, WNBA_GUARDIAN_SOFT_CAP)
            notes.append(f"edge |{edge_pts:.1f}| >= {SUSPICIOUS_EDGE_PTS}")

        if spread >= PANEL_DISAGREEMENT_PTS:
            capped = min(capped, WNBA_GUARDIAN_SOFT_CAP)
            notes.append(f"panel spread {spread:.1f}pts (disagreement)")

        if not notes:
            notes.append("All checks passed.")
        reasoning = (
            f"{side} {game.book_line} | model {expected:.1f} | edge {edge_pts:+.1f}pts "
            f"-> raw {raw_prob:.0%} -> capped {capped:.0%}. " + "; ".join(notes)
        )
        return self._verdict(expected, capped * 100, reasoning)


def build_wnba_panel() -> tuple[list[WNBAAgent], WNBAOracle, WNBAGuardian]:
    specialists: list[WNBAAgent] = [
        PaceProphet(),
        OffenseAnalyst(),
        DefenseAnalyst(),
        MarketReader(),
        RestRadar(),
    ]
    oracle = WNBAOracle(specialists)
    guardian = WNBAGuardian(specialists, oracle)
    return specialists, oracle, guardian


def _team_form_from_dict(name: str) -> WNBATeamForm:
    stats = TEAM_STATS.get(name, LEAGUE_AVG)
    return WNBATeamForm(
        name=name,
        ppg=stats[0],
        opp_ppg=stats[1],
        pace=stats[2],
        rest_days=1,
    )


def game_from_scout(row: dict) -> WNBAGame:
    return WNBAGame(
        match_id=row.get("match_id", ""),
        event_id=row.get("event_id", ""),
        league=row.get("league", "WNBA"),
        kickoff=row.get("kickoff", ""),
        home=_team_form_from_dict(row["home"]),
        away=_team_form_from_dict(row["away"]),
        book_line=row.get("book_line"),
    )


def analyse_games(rows: Iterable[dict]) -> list[WNBAAnalysis]:
    specialists, oracle, guardian = build_wnba_panel()
    out: list[WNBAAnalysis] = []
    for row in rows:
        game = game_from_scout(row)
        sub = [a.analyze(game) for a in specialists]
        oracle_v = oracle.analyze(game)
        guard_v = guardian.analyze(game)
        all_verdicts = sub + [oracle_v, guard_v]
        expected = oracle_v.expected_total
        if game.book_line is None:
            side = "—"
            raw = 0.5
            capped = 0.5
            edge_pts = None
            notes = ["No book line — pick suppressed."]
        else:
            edge_pts = round(game.book_line - expected, 2)
            side = "Under" if edge_pts > 0 else "Over"
            raw = max(_under_prob(expected, game.book_line),
                      1 - _under_prob(expected, game.book_line))
            capped = guard_v.confidence / 100.0
            notes = []
        out.append(WNBAAnalysis(
            game=game,
            verdicts=all_verdicts,
            expected_total=round(expected, 1),
            side=side,
            consensus_prob=round(capped, 4),
            raw_prob=round(raw, 4),
            edge_pts=edge_pts,
            book_line=game.book_line,
            notes=notes,
        ))
    out.sort(key=lambda a: -a.consensus_prob)
    return out


def build_wnba_picks(rows: Iterable[dict],
                     threshold: float = WNBA_CONSENSUS_THRESHOLD) -> list[WNBAAnalysis]:
    """Filter analyses down to those above the consensus threshold."""
    return [a for a in analyse_games(rows) if a.consensus_prob >= threshold]
