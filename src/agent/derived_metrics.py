"""
derived_metrics.py
Computes derived scores and KPIs in Python BEFORE prompting the LLM agent and for the live dashboard.
"""

from typing import Optional, Dict, Any
import pandas as pd
import numpy as np
from src.utils.schemas import SensorSnapshot, ControlTargets

COMFORT_TEMP_MID_C = 23.0
COMFORT_TEMP_HALF_WIDTH_C = 1.0


def _avg(d: dict) -> Optional[float]:
    values = list(d.values())
    return sum(values) / len(values) if values else None


def compute_scores(snapshot: SensorSnapshot, targets: ControlTargets,
                   previous_snapshot: Optional[SensorSnapshot] = None,
                   action_history: Optional[list] = None) -> Dict[str, Any]:
    zone_temps = list(snapshot.zone_temps.values())
    zone_pmvs = list(snapshot.zone_pmv.values())
    zone_ppds = list(snapshot.zone_ppd.values())

    avg_temp = _avg(snapshot.zone_temps)
    max_temp = max(zone_temps) if zone_temps else None
    min_temp = min(zone_temps) if zone_temps else None
    temp_spread = round(max_temp - min_temp, 2) if (max_temp is not None and min_temp is not None) else None

    avg_pmv = _avg(snapshot.zone_pmv)
    avg_ppd = _avg(snapshot.zone_ppd)
    has_pmv = bool(zone_pmvs)

    # Comfort score (0-100): PMV & PPD multi-variable score when available
    if has_pmv and avg_pmv is not None:
        pmv_dist = abs(avg_pmv)
        if pmv_dist <= 0.5:
            # Within ASHRAE-55 comfort band: 80 to 100
            pmv_penalty = (pmv_dist / 0.5) * 20.0
        else:
            # Outside comfort band: steep penalty for occupant dissatisfaction
            excess = pmv_dist - 0.5
            pmv_penalty = 20.0 + (excess * 60.0)

        ppd_val = avg_ppd if avg_ppd is not None else 10.0
        ppd_penalty = max(0.0, (ppd_val - 10.0) * 1.5)

        comfort_score = round(max(0.0, 100.0 - pmv_penalty - ppd_penalty), 1)
    elif avg_temp is not None:
        comfort_score = round(max(0.0, 100.0 - 100.0 * abs(avg_temp - COMFORT_TEMP_MID_C) / (COMFORT_TEMP_HALF_WIDTH_C * 3.0)), 1)
    else:
        comfort_score = 50.0

    comfort_score = min(100.0, max(0.0, comfort_score))

    # Energy score (0-100)
    threshold = max(targets.peak_demand_threshold_w, 1.0)
    load_ratio = snapshot.facility_electricity_w / threshold
    energy_score = round(max(0.0, min(100.0, 100.0 * (1.0 - load_ratio / 2.0))), 1)
    peak_load_pct = round(100.0 * load_ratio, 1)

    # Health score weighted blend: Comfort is primary constraint.
    # If comfort is violated (< 60), health score cannot be inflated by energy savings.
    raw_health = targets.comfort_weight * comfort_score + targets.energy_weight * energy_score
    if comfort_score < 60.0:
        building_health_score = round(min(raw_health, comfort_score), 1)
    else:
        building_health_score = round(raw_health, 1)

    # Trends
    temp_gradient = None
    pmv_trend = None
    if previous_snapshot is not None:
        dt = snapshot.sim_time_hours - previous_snapshot.sim_time_hours
        if dt > 0:
            prev_avg_temp = _avg(previous_snapshot.zone_temps)
            if prev_avg_temp is not None and avg_temp is not None:
                temp_gradient = round((avg_temp - prev_avg_temp) / dt, 3)
            prev_avg_pmv = _avg(previous_snapshot.zone_pmv)
            if prev_avg_pmv is not None and avg_pmv is not None:
                pmv_trend = round(avg_pmv - prev_avg_pmv, 3)

    hvac_stability_score, oscillation_score, oscillation_count = _stability_from_history(action_history)

    return {
        "avg_zone_temp_c": round(avg_temp, 2) if avg_temp is not None else None,
        "max_zone_temp_c": round(max_temp, 2) if max_temp is not None else None,
        "min_zone_temp_c": round(min_temp, 2) if min_temp is not None else None,
        "temperature_spread_c": temp_spread,
        "avg_pmv": round(avg_pmv, 3) if avg_pmv is not None else None,
        "avg_ppd": round(avg_ppd, 1) if avg_ppd is not None else None,
        "comfort_available": has_pmv,
        "comfort_score": comfort_score,
        "energy_score": energy_score,
        "building_health_score": building_health_score,
        "peak_load_pct": peak_load_pct,
        "electricity_over_threshold_ratio": round(load_ratio, 3),
        "temperature_gradient_c_per_h": temp_gradient,
        "pmv_trend": pmv_trend,
        "hvac_stability_score": hvac_stability_score,
        "oscillation_score": oscillation_score,
        "oscillation_count": oscillation_count,
    }


def _stability_from_history(action_history: Optional[list]):
    if not action_history or len(action_history) < 3:
        return 100.0, 100.0, 0

    cools = [a.cooling_setpoint_c for a in action_history if a and a.cooling_setpoint_c is not None]
    if len(cools) < 3:
        return 100.0, 100.0, 0

    directions = []
    for i in range(1, len(cools)):
        d = cools[i] - cools[i - 1]
        if abs(d) < 1e-6:
            continue
        directions.append("up" if d > 0 else "down")

    reversals = sum(1 for i in range(1, len(directions)) if directions[i] != directions[i - 1])
    oscillation_score = round(max(0.0, 100.0 - reversals * 20.0), 1)
    return oscillation_score, oscillation_score, reversals


def compute_metrics_series(df: pd.DataFrame, targets: ControlTargets) -> pd.DataFrame:
    out = df.copy()
    threshold = max(targets.peak_demand_threshold_w, 1.0)

    load_ratio = out["facility_electricity_w"] / threshold
    out["peak_load_pct"] = (100.0 * load_ratio).round(1)
    out["energy_score"] = (100.0 * (1.0 - load_ratio / 2.0)).clip(lower=0, upper=100).round(1)

    has_pmv = "avg_pmv" in out.columns and out["avg_pmv"].notna().any()
    if has_pmv:
        pmv_low, pmv_high = targets.pmv_comfort_band
        pmv_mid = (pmv_low + pmv_high) / 2.0
        pmv_half_width = max((pmv_high - pmv_low) / 2.0, 0.01)
        out["comfort_score"] = (100.0 - 100.0 * (out["avg_pmv"] - pmv_mid).abs() / (pmv_half_width * 3.0)) \
            .clip(lower=0, upper=100).round(1)
    else:
        out["comfort_score"] = (100.0 - 100.0 * (out["avg_zone_temp_c"] - COMFORT_TEMP_MID_C).abs() /
                                 (COMFORT_TEMP_HALF_WIDTH_C * 3.0)).clip(lower=0, upper=100).round(1)

    out["building_health_score"] = (targets.comfort_weight * out["comfort_score"] + targets.energy_weight * out["energy_score"]).round(1)

    if "cooling_setpoint_c" in out.columns:
        delta = out["cooling_setpoint_c"].diff()
        sign = delta.apply(lambda x: 1 if x > 1e-9 else (-1 if x < -1e-9 else 0))
        sign_nonzero = sign.replace(0, np.nan).ffill()
        out["oscillation_flag"] = (sign_nonzero != sign_nonzero.shift(1)) & sign_nonzero.notna()
        out["oscillation_flag"] = out["oscillation_flag"].fillna(False)
    else:
        out["oscillation_flag"] = False

    return out