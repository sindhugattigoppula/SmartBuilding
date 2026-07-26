"""
predictive_validator.py
Predictive Action Validation Engine.

Estimates expected building thermal response (zone temp, PMV, PPD, HVAC power)
for candidate setpoints BEFORE execution, rejecting actions that worsen thermal
comfort or violate building thermodynamics.
"""

from dataclasses import dataclass
from typing import Tuple, List, Dict, Any, Optional
from src.utils.schemas import SensorSnapshot, ControlTargets
from src.agent.pmv_calculator import calculate_pmv_ppd

# Building lumped-capacitance thermal parameters
THERMAL_TIME_CONSTANT_HOURS = 2.0  # Approx thermal inertia of medium commercial zone
HVAC_COP_COOLING = 3.2
HVAC_COP_HEATING = 2.8


@dataclass
class ActionPrediction:
    candidate_heat_c: float
    candidate_cool_c: float
    predicted_zone_temp_c: float
    predicted_pmv: float
    predicted_ppd: float
    predicted_hvac_power_w: float
    is_comfort_improving: bool
    is_acceptable: bool
    rejection_reasons: List[str]


class BuildingPredictor:
    """
    Physically grounded first-principles thermal predictor.
    """

    def predict_response(
        self,
        snapshot: SensorSnapshot,
        heat_setpoint_c: float,
        cool_setpoint_c: float,
        time_step_hours: float = 0.25,
    ) -> Tuple[float, float, float, float]:
        """
        Returns (pred_temp_c, pred_pmv, pred_ppd, pred_hvac_power_w).
        """
        zone_temps = list(snapshot.zone_temps.values()) if snapshot.zone_temps else [22.0]
        cur_avg_temp = sum(zone_temps) / len(zone_temps)
        outdoor_temp = snapshot.outdoor_temp
        avg_rh = sum(snapshot.zone_rh.values()) / len(snapshot.zone_rh) if snapshot.zone_rh else 50.0

        # Unconditioned thermal drift toward outdoor temperature
        dt_ratio = min(1.0, time_step_hours / THERMAL_TIME_CONSTANT_HOURS)
        drift_temp = cur_avg_temp + (outdoor_temp - cur_avg_temp) * dt_ratio * 0.15

        # Active HVAC thermal response
        estimated_hvac_w = 0.0
        target_temp = cur_avg_temp

        if drift_temp < heat_setpoint_c:
            # Heating required
            heating_needed = (heat_setpoint_c - drift_temp)
            # Power estimate: proportional to heat lift
            estimated_hvac_w = max(1000.0, min(18000.0, heating_needed * 3500.0))
            # Temperature moves upward toward heating setpoint
            target_temp = cur_avg_temp + min(heating_needed, 1.2 * dt_ratio * 4.0)

        elif drift_temp > cool_setpoint_c:
            # Cooling required
            cooling_needed = (drift_temp - cool_setpoint_c)
            estimated_hvac_w = max(1000.0, min(20000.0, cooling_needed * 4000.0))
            # Temperature moves downward toward cooling setpoint
            target_temp = cur_avg_temp - min(cooling_needed, 1.2 * dt_ratio * 4.0)

        else:
            # Inside deadband — passive thermal coasting
            target_temp = drift_temp
            estimated_hvac_w = 300.0  # Base fan/auxiliary power

        # Calculate predicted PMV and PPD
        pred_pmv, pred_ppd = calculate_pmv_ppd(ta=target_temp, tr=target_temp, rh=avg_rh)

        return round(target_temp, 2), round(pred_pmv, 3), round(pred_ppd, 1), round(estimated_hvac_w, 1)


class PredictiveValidator:
    def __init__(self):
        self.predictor = BuildingPredictor()

    def validate_action(
        self,
        snapshot: SensorSnapshot,
        heat_c: float,
        cool_c: float,
        targets: ControlTargets,
    ) -> ActionPrediction:
        """
        Evaluates candidate setpoint action against predictive criteria.
        """
        rejection_reasons = []

        cur_pmvs = list(snapshot.zone_pmv.values()) if snapshot.zone_pmv else [0.0]
        cur_avg_pmv = sum(cur_pmvs) / len(cur_pmvs)
        cur_ppds = list(snapshot.zone_ppd.values()) if snapshot.zone_ppd else [5.0]
        cur_avg_ppd = sum(cur_ppds) / len(cur_ppds)

        pred_temp, pred_pmv, pred_ppd, pred_power = self.predictor.predict_response(
            snapshot, heat_c, cool_c, time_step_hours=0.25
        )

        cur_dist = abs(cur_avg_pmv)
        pred_dist = abs(pred_pmv)

        # Comfort trend check
        pmv_improving = pred_dist < cur_dist - 0.01
        ppd_improving = pred_ppd < cur_avg_ppd - 0.2
        is_comfort_improving = pmv_improving or ppd_improving or pred_dist <= 0.3

        # Rejection Rule 1: Cold PMV, but action lowers heating setpoint further
        if cur_avg_pmv < -0.3 and pred_pmv < cur_avg_pmv - 0.05:
            rejection_reasons.append(
                f"PREDICTIVE REJECTION: Cold PMV ({cur_avg_pmv:.2f}) is predicted to worsen to ({pred_pmv:.2f})"
            )

        # Rejection Rule 2: Hot PMV, but action raises cooling setpoint further
        if cur_avg_pmv > 0.3 and pred_pmv > cur_avg_pmv + 0.05:
            rejection_reasons.append(
                f"PREDICTIVE REJECTION: Hot PMV ({cur_avg_pmv:.2f}) is predicted to worsen to ({pred_pmv:.2f})"
            )

        # Rejection Rule 3: Predicted PPD exceeds threshold when current PMV is non-neutral
        if cur_dist > 0.5 and pred_ppd > targets.max_ppd_threshold and pred_ppd >= cur_avg_ppd:
            rejection_reasons.append(
                f"PREDICTIVE REJECTION: Predicted PPD ({pred_ppd:.1f}%) exceeds max threshold ({targets.max_ppd_threshold:.1f}%)"
            )

        is_acceptable = len(rejection_reasons) == 0

        return ActionPrediction(
            candidate_heat_c=heat_c,
            candidate_cool_c=cool_c,
            predicted_zone_temp_c=pred_temp,
            predicted_pmv=pred_pmv,
            predicted_ppd=pred_ppd,
            predicted_hvac_power_w=pred_power,
            is_comfort_improving=is_comfort_improving,
            is_acceptable=is_acceptable,
            rejection_reasons=rejection_reasons,
        )
