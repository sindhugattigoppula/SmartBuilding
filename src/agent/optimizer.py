"""
optimizer.py
Multi-Objective Optimization Score Engine.

Computes a comprehensive internal evaluation score balancing:
  - Occupant Thermal Comfort (PMV & PPD) — HIGHEST PRIORITY
  - Facility Energy Draw & Load Ratio
  - Peak Demand Penalty
  - Operating Cost ($)
  - Carbon Emissions (kg CO2)
  - Setpoint Oscillation / Reversal Penalty

Ensures comfort has absolute priority and that invalid actions are heavily penalized.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, List
from src.utils.schemas import SensorSnapshot, ControlAction, ControlTargets


@dataclass
class ScoreComponents:
    comfort_score: float        # 0 - 100
    energy_score: float         # 0 - 100
    peak_demand_score: float    # 0 - 100
    cost_score: float           # 0 - 100
    carbon_score: float         # 0 - 100
    oscillation_penalty: float  # 0 - 50
    violation_penalty: float    # 0 - 500
    total_optimization_score: float  # Composite score


def compute_optimization_score(
    snapshot: SensorSnapshot,
    targets: ControlTargets,
    action: Optional[ControlAction] = None,
    pred_pmv: Optional[float] = None,
    pred_ppd: Optional[float] = None,
    pred_power_w: Optional[float] = None,
    oscillation_count: int = 0,
) -> ScoreComponents:
    """
    Calculates quantitative scalar optimization score S in range [-500.0, 100.0].
    """
    # 1. PMV & PPD Comfort Score (0-100)
    pmvs = list(snapshot.zone_pmv.values()) if snapshot.zone_pmv else [0.0]
    avg_pmv = pred_pmv if pred_pmv is not None else (sum(pmvs) / len(pmvs))

    ppds = list(snapshot.zone_ppd.values()) if snapshot.zone_ppd else [5.0]
    avg_ppd = pred_ppd if pred_ppd is not None else (sum(ppds) / len(ppds))

    pmv_dist = abs(avg_pmv)
    if pmv_dist <= 0.3:
        comfort_score = 100.0 - (pmv_dist / 0.3) * 10.0
    elif pmv_dist <= 0.5:
        comfort_score = 90.0 - ((pmv_dist - 0.3) / 0.2) * 20.0
    else:
        # Steep penalty outside ASHRAE-55 band
        excess = pmv_dist - 0.5
        comfort_score = max(0.0, 70.0 - excess * 80.0)

    ppd_penalty = max(0.0, (avg_ppd - 10.0) * 1.5)
    comfort_score = max(0.0, min(100.0, comfort_score - ppd_penalty))

    # 2. Energy Score (0-100)
    elec_w = pred_power_w if pred_power_w is not None else snapshot.facility_electricity_w
    threshold = max(targets.peak_demand_threshold_w, 1.0)
    load_ratio = elec_w / threshold

    energy_score = max(0.0, min(100.0, 100.0 * (1.0 - load_ratio / 2.0)))

    # 3. Peak Demand Score (0-100)
    if load_ratio <= 0.8:
        peak_demand_score = 100.0
    elif load_ratio <= 1.0:
        peak_demand_score = 100.0 - (load_ratio - 0.8) / 0.2 * 40.0
    else:
        peak_demand_score = max(0.0, 60.0 - (load_ratio - 1.0) * 100.0)

    # 4. Cost & Carbon Scores
    cost_score = max(0.0, min(100.0, 100.0 - (snapshot.operating_cost_usd * 20.0)))
    carbon_score = max(0.0, min(100.0, 100.0 - (snapshot.carbon_emissions_kg * 10.0)))

    # 5. Oscillation Penalty
    oscillation_penalty = min(50.0, oscillation_count * 15.0)

    # 6. Hard Violation Penalty
    violation_penalty = 0.0
    if pmv_dist > 0.5:
        violation_penalty += (pmv_dist - 0.5) * 400.0
    if avg_ppd > targets.max_ppd_threshold:
        violation_penalty += (avg_ppd - targets.max_ppd_threshold) * 10.0
    if load_ratio > 1.2:
        violation_penalty += (load_ratio - 1.2) * 100.0

    # Composite Multi-Objective Utility Formula
    # Comfort is given 60% base weight, energy 20%, peak 10%, cost/carbon 10%
    w_comfort = 0.60
    w_energy = 0.20
    w_peak = 0.10
    w_cost_carbon = 0.10

    raw_utility = (
        w_comfort * comfort_score
        + w_energy * energy_score
        + w_peak * peak_demand_score
        + w_cost_carbon * (0.5 * cost_score + 0.5 * carbon_score)
    )

    total_score = round(raw_utility - oscillation_penalty - violation_penalty, 2)

    return ScoreComponents(
        comfort_score=round(comfort_score, 1),
        energy_score=round(energy_score, 1),
        peak_demand_score=round(peak_demand_score, 1),
        cost_score=round(cost_score, 1),
        carbon_score=round(carbon_score, 1),
        oscillation_penalty=round(oscillation_penalty, 1),
        violation_penalty=round(violation_penalty, 1),
        total_optimization_score=total_score,
    )
