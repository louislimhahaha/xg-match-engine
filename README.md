# xg-match-engine

Deterministic Python library for football match telemetry: **Expected Goals (xG)** aggregation, **Passes Allowed Per Defensive Action (PPDA)** pressing intensity, and **Poisson expected-points (xPts)** simulation.

## Architecture

```mermaid
flowchart LR
    Shots["Shot & Defensive Event Inputs"] --> Validate["Strict Domain Validation"]
    Validate --> Metrics["xG / PPDA Aggregator"]
    Metrics --> Poisson["Bivariate Goal Matrix (0..10)"]
    Poisson --> Output["Win / Draw / Loss & xPts Report"]
```

## Quick Start

```bash
python -m unittest discover -s tests -v
```

```python
from xg_engine.metrics import MatchTelemetry, evaluate_match

telemetry = MatchTelemetry(
    match_id="EPL-2026-GW14",
    home_shot_xg=(0.34, 0.12, 0.48, 0.09),
    away_shot_xg=(0.18, 0.06, 0.22),
    opponent_passes_in_build_up=195,
    defensive_actions=22,
)
report = evaluate_match(telemetry)
print(report.home_xpts, report.ppda)
```

## PPDA Interpretation
Values below `9.0` typically reflect an aggressive high-block press.

