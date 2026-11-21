from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


class AnalyticsValidationError(ValueError):
    """Raised when match telemetry inputs violate physical or probabilistic bounds."""


@dataclass(frozen=True)
class MatchTelemetry:
    """Validated per-match shot and pressing telemetry."""

    match_id: str
    home_shot_xg: tuple[float, ...]
    away_shot_xg: tuple[float, ...]
    opponent_passes_in_build_up: int
    defensive_actions: int


@dataclass(frozen=True)
class MatchReport:
    """Derived expected-goals, pressing intensity, and expected-points summary."""

    match_id: str
    home_xg: float
    away_xg: float
    xg_diff: float
    ppda: float
    home_win_prob: float
    draw_prob: float
    away_win_prob: float
    home_xpts: float


def _validate_shots(shots: Sequence[float], side: str) -> float:
    total = 0.0
    for idx, xg in enumerate(shots):
        if math.isnan(xg) or math.isinf(xg) or xg < 0.0 or xg > 1.0:
            raise AnalyticsValidationError(
                f"{side}_shot_xg[{idx}]={xg} must be finite and within [0.0, 1.0]"
            )
        total += xg
    return round(total, 4)


def compute_ppda(opponent_passes: int, defensive_actions: int) -> float:
    """Compute Passes Allowed Per Defensive Action (PPDA); lower indicates higher press."""
    if opponent_passes < 0:
        raise AnalyticsValidationError("opponent_passes must be non-negative")
    if defensive_actions <= 0:
        raise AnalyticsValidationError("defensive_actions must be positive to compute PPDA")
    return round(opponent_passes / defensive_actions, 2)


def _poisson_pmf(lam: float, k: int) -> float:
    if lam == 0.0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam**k) / math.factorial(k)


def poisson_expected_points(
    home_xg: float,
    away_xg: float,
    max_goals: int = 10,
) -> tuple[float, float, float, float]:
    """Compute (home_win_p, draw_p, away_win_p, home_xpts) via truncated Poisson matrix."""
    if home_xg < 0.0 or away_xg < 0.0 or math.isnan(home_xg) or math.isnan(away_xg):
        raise AnalyticsValidationError("xG totals must be finite and non-negative")
    if max_goals < 1:
        raise AnalyticsValidationError("max_goals must be >= 1")

    home_dist = [_poisson_pmf(home_xg, g) for g in range(max_goals + 1)]
    away_dist = [_poisson_pmf(away_xg, g) for g in range(max_goals + 1)]

    home_win = 0.0
    draw = 0.0
    away_win = 0.0
    for h_goals, p_h in enumerate(home_dist):
        for a_goals, p_a in enumerate(away_dist):
            joint = p_h * p_a
            if h_goals > a_goals:
                home_win += joint
            elif h_goals == a_goals:
                draw += joint
            else:
                away_win += joint

    norm = home_win + draw + away_win
    if norm <= 0.0:
        raise AnalyticsValidationError("Degenerate Poisson distribution; increase max_goals")

    home_win /= norm
    draw /= norm
    away_win /= norm
    home_xpts = 3.0 * home_win + draw
    return (
        round(home_win, 4),
        round(draw, 4),
        round(away_win, 4),
        round(home_xpts, 4),
    )


def evaluate_match(telemetry: MatchTelemetry) -> MatchReport:
    """Validate match telemetry and produce deterministic analytics metrics."""
    if not telemetry.match_id.strip():
        raise AnalyticsValidationError("match_id must be non-empty")

    home_xg = _validate_shots(telemetry.home_shot_xg, "home")
    away_xg = _validate_shots(telemetry.away_shot_xg, "away")
    ppda = compute_ppda(
        telemetry.opponent_passes_in_build_up,
        telemetry.defensive_actions,
    )
    hw, dr, aw, xpts = poisson_expected_points(home_xg, away_xg)

    return MatchReport(
        match_id=telemetry.match_id,
        home_xg=home_xg,
        away_xg=away_xg,
        xg_diff=round(home_xg - away_xg, 4),
        ppda=ppda,
        home_win_prob=hw,
        draw_prob=dr,
        away_win_prob=aw,
        home_xpts=xpts,
    )


def compute_rolling_xg_diff(reports: Sequence[MatchReport], window: int = 5) -> list[float]:
    """Compute trailing simple-moving-average xG differential across match reports."""
    if window <= 0:
        raise AnalyticsValidationError("window must be >= 1")
    if not reports:
        return []

    diffs = [r.xg_diff for r in reports]
    out: list[float] = []
    for idx in range(len(diffs)):
        start = max(0, idx - window + 1)
        slice_vals = diffs[start : idx + 1]
        out.append(round(sum(slice_vals) / len(slice_vals), 4))
    return out
