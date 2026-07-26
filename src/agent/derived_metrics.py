"""
derived_metrics.py
Computes every score/derived number in Python BEFORE it reaches the LLM
(requirement: "Everything should be computed in Python instead of making
the LLM calculate them" — 7B-class local models are unreliable at
arithmetic, so none of this is left to the model).

Two entry points:
  compute_scores(...)        -> single-snapshot dict, used live by
                                 reasoning.py to build the prompt.
  compute_metrics_series(df) -> vectorized pandas version of the same
                                 scores across an entire run, used by the
                                 dashboard for charts/gauges/pie charts.
Keep the two in sync if you change the scoring formulas — they're
intentionally kept as separate implementations (scalar vs. vectorized)
rather than one calling the other, since the dashboard needs pandas
vectorization for performance over thousands of rows.
"""

from typing import Optional
import pandas as pd
import numpy as np

from src.utils.schemas import SensorSnapshot, ControlTargets

COMFORT_TEMP_MID_C = 23.0     # midpoint of the 22-24C target band
COMFORT_TEMP_HALF_WIDTH_C = 1.0


def _avg(d: dict) -> Optional[float]:
    values = list(d.values())
    return sum(values) / len(values) if values else None


# ---------------------------------------------------------------------- #
# Live, single-snapshot scoring (feeds the LLM prompt)
# ---------------------------------------------------------------------- #
def compute_scores(snapshot: SensorSnapshot, targets: ControlTargets,
                    previous_snapshot: Optional[SensorSnapshot] = None,
                    action_history: Optional[list] = None) -> dict:
    zone_temps = list(snapshot.zone_temps.values())
    zone_pmvs = list(snapshot.zone_pmv.values())

    avg_temp = _avg(snapshot.zone_temps)
    max_temp = max(zone_temps) if zone_temps else None
    min_temp = min(zone_temps) if zone_temps else None
    temp_spread = round(max_temp - min_temp, 2) if (max_temp is not None and min_temp is not None) else None

    avg_pmv = _avg(snapshot.zone_pmv)
    has_pmv = bool(zone_pmvs)

    # Comfort score (0-100): PMV-based when available, else temperature-band-based.
    if has_pmv:
        pmv_low, pmv_high = targets.pmv_comfort_band
        pmv_mid = (pmv_low + pmv_high) / 2
        pmv_half_width = max((pmv_high - pmv_low) / 2, 0.01)
        comfort_score = round(max(0.0, 100.0 - 100.0 * abs(avg_pmv - pmv_mid) / (pmv_half_width * 3)), 1)
    elif avg_temp is not None:
        comfort_score = round(max(0.0, 100.0 - 100.0 * abs(avg_temp - COMFORT_TEMP_MID_C) /
                                   (COMFORT_TEMP_HALF_WIDTH_C * 3)), 1)
    else:
        comfort_score = None
    comfort_score = min(100.0, comfort_score) if comfort_score is not None else None

    # Energy score (0-100): 100 at zero load, 0 at 2x the peak threshold.
    threshold = max(targets.peak_demand_threshold_w, 1.0)
    load_ratio = snapshot.facility_electricity_w / threshold
    energy_score = round(max(0.0, min(100.0, 100.0 * (1 - load_ratio / 2))), 1)
    peak_load_pct = round(100.0 * load_ratio, 1)

    # Building health score: weighted blend, comfort weighted higher by
    # default per the brief's stated priority order (comfort first).
    if comfort_score is not None:
        building_health_score = round(0.6 * comfort_score + 0.4 * energy_score, 1)
    else:
        building_health_score = round(energy_score, 1)

    # Temperature gradient (C/hour) and PMV trend, only computable with a
    # previous snapshot and a real time delta.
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

    # HVAC stability / oscillation score from recent action history.
    hvac_stability_score, oscillation_score, oscillation_count = _stability_from_history(action_history)

    return {
        "avg_zone_temp_c": round(avg_temp, 2) if avg_temp is not None else None,
        "max_zone_temp_c": round(max_temp, 2) if max_temp is not None else None,
        "min_zone_temp_c": round(min_temp, 2) if min_temp is not None else None,
        "temperature_spread_c": temp_spread,
        "avg_pmv": round(avg_pmv, 3) if avg_pmv is not None else None,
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
    """Counts direction reversals in the recent cooling-setpoint history
    as a cheap proxy for oscillation — mirrors what hysteresis.py blocks,
    but this version scores raw LLM proposals if you feed it those, or
    the actually-applied actions if you feed it those instead."""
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
    hvac_stability_score = oscillation_score  # same signal today; kept as two named fields for dashboard clarity
    return hvac_stability_score, oscillation_score, reversals


def hvac_mode_from_action(action) -> str:
    """Best-effort label for the dashboard's 'Current Mode' indicator."""
    if action is None or action.heating_setpoint_c is None or action.cooling_setpoint_c is None:
        return "idle"
    spread = action.cooling_setpoint_c - action.heating_setpoint_c
    if spread <= 1.5:
        return "heating" if action.heating_setpoint_c >= 22 else "cooling"
    return "idle"


# ---------------------------------------------------------------------- #
# Vectorized version for the dashboard (whole-run DataFrame)
# ---------------------------------------------------------------------- #
def compute_metrics_series(df: pd.DataFrame, targets: ControlTargets) -> pd.DataFrame:
    """
    Adds comfort_score, energy_score, building_health_score, peak_load_pct,
    and a rolling oscillation flag as new columns on a COPY of df — used
    by the enterprise dashboard for time series, gauges, and pie charts.
    Works whether or not the run has PMV data.
    """
    out = df.copy()
    threshold = max(targets.peak_demand_threshold_w, 1.0)

    load_ratio = out["facility_electricity_w"] / threshold
    out["peak_load_pct"] = (100.0 * load_ratio).round(1)
    out["energy_score"] = (100.0 * (1 - load_ratio / 2)).clip(lower=0, upper=100).round(1)

    has_pmv = "avg_pmv" in out.columns and out["avg_pmv"].notna().any()
    if has_pmv:
        pmv_low, pmv_high = targets.pmv_comfort_band
        pmv_mid = (pmv_low + pmv_high) / 2
        pmv_half_width = max((pmv_high - pmv_low) / 2, 0.01)
        out["comfort_score"] = (100.0 - 100.0 * (out["avg_pmv"] - pmv_mid).abs() / (pmv_half_width * 3)) \
            .clip(lower=0, upper=100).round(1)
    else:
        out["comfort_score"] = (100.0 - 100.0 * (out["avg_zone_temp_c"] - COMFORT_TEMP_MID_C).abs() /
                                 (COMFORT_TEMP_HALF_WIDTH_C * 3)).clip(lower=0, upper=100).round(1)

    out["building_health_score"] = (0.6 * out["comfort_score"] + 0.4 * out["energy_score"]).round(1)

    # Oscillation: a sign change in the cooling setpoint's first difference.
    if "cooling_setpoint_c" in out.columns:
        delta = out["cooling_setpoint_c"].diff()
        sign = delta.apply(lambda x: 1 if x > 1e-9 else (-1 if x < -1e-9 else 0))
        sign_nonzero = sign.replace(0, np.nan).ffill()
        out["oscillation_flag"] = (sign_nonzero != sign_nonzero.shift(1)) & sign_nonzero.notna()
        out["oscillation_flag"] = out["oscillation_flag"].fillna(False)
    else:
        out["oscillation_flag"] = False

    return out


if __name__ == "__main__":
    # Standalone test — no EnergyPlus, no Ollama needed.
    from src.utils.schemas import ControlAction

    targets = ControlTargets()
    s_prev = SensorSnapshot(sim_time_hours=1.0, zone_temps={"Z1": 25.0, "Z2": 24.0},
                             zone_pmv={"Z1": 0.9, "Z2": 0.7}, outdoor_temp=31.0,
                             facility_electricity_w=22000.0)
    s_now = SensorSnapshot(sim_time_hours=1.25, zone_temps={"Z1": 23.4, "Z2": 23.1},
                            zone_pmv={"Z1": 0.2, "Z2": 0.1}, outdoor_temp=30.5,
                            facility_electricity_w=17000.0)
    history = [ControlAction(21, 24, "a"), ControlAction(21, 26, "b"), ControlAction(21, 24, "c")]

    scores = compute_scores(s_now, targets, previous_snapshot=s_prev, action_history=history)
    import json
    print(json.dumps(scores, indent=2))