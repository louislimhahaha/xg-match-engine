from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xg_engine.metrics import (  # noqa: E402
    AnalyticsValidationError,
    MatchTelemetry,
    compute_ppda,
    compute_rolling_xg_diff,
    evaluate_match,
    poisson_expected_points,
)


class TestMatchMetrics(unittest.TestCase):
    def test_evaluate_match_nominal(self) -> None:
        telemetry = MatchTelemetry(
            match_id="EPL-GW14",
            home_shot_xg=(0.45, 0.20, 0.35),
            away_shot_xg=(0.10, 0.15),
            opponent_passes_in_build_up=180,
            defensive_actions=20,
        )
        report = evaluate_match(telemetry)
        self.assertEqual(report.home_xg, 1.0)
        self.assertEqual(report.away_xg, 0.25)
        self.assertEqual(report.xg_diff, 0.75)
        self.assertEqual(report.ppda, 9.0)
        self.assertAlmostEqual(
            report.home_win_prob + report.draw_prob + report.away_win_prob,
            1.0,
            places=3,
        )
        self.assertGreater(report.home_xpts, 1.8)

    def test_zero_shots_boundary(self) -> None:
        hw, dr, aw, xpts = poisson_expected_points(0.0, 0.0)
        self.assertEqual((hw, dr, aw, xpts), (0.0, 1.0, 0.0, 1.0))

    def test_invalid_inputs_raise_validation_error(self) -> None:
        with self.assertRaises(AnalyticsValidationError):
            compute_ppda(100, 0)
        with self.assertRaises(AnalyticsValidationError):
            compute_ppda(-1, 5)
        with self.assertRaises(AnalyticsValidationError):
            evaluate_match(
                MatchTelemetry(
                    match_id="   ",
                    home_shot_xg=(0.2,),
                    away_shot_xg=(0.1,),
                    opponent_passes_in_build_up=50,
                    defensive_actions=10,
                )
            )
        with self.assertRaises(AnalyticsValidationError):
            evaluate_match(
                MatchTelemetry(
                    match_id="BAD-XG",
                    home_shot_xg=(1.25,),
                    away_shot_xg=(),
                    opponent_passes_in_build_up=50,
                    defensive_actions=10,
                )
            )

    def test_rolling_xg_diff_empty_and_window(self) -> None:
        self.assertEqual(compute_rolling_xg_diff([]), [])
        reports = [
            evaluate_match(MatchTelemetry(f"M{i}", (0.5 * i,), (0.2,), 100, 10))
            for i in range(1, 5)
        ]
        rolling = compute_rolling_xg_diff(reports, window=2)
        self.assertEqual(rolling, [0.3, 0.55, 1.05, 1.55])
        with self.assertRaises(AnalyticsValidationError):
            compute_rolling_xg_diff(reports, window=0)


if __name__ == "__main__":
    unittest.main()
