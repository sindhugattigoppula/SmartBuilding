"""
comfort_constraints.py
Hard Comfort Constraint & Emergency Recovery Engine.

Enforces thermal comfort as an un-compromisable hard constraint. If zone PMV,
PPD, or temperatures breach comfort boundaries, energy optimization is
bypassed and the controller enters COMFORT_RECOVERY_MODE until neutral comfort
is restored and stabilized.
"""

from enum import Enum
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional
from src.utils.schemas import SensorSnapshot, ControlTargets

COMFORT_TEMP_MIN_C = 20.0
COMFORT_TEMP_MAX_C = 25.0
OPTIMAL_HEATING_BASELINE_C = 21.5
OPTIMAL_COOLING_BASELINE_C = 23.5


class ComfortState(Enum):
    NORMAL = "NORMAL"         # PMV in [-0.3, +0.3], PPD <= 10%
    WARNING = "WARNING"       # PMV in [-0.5, -0.3) or (+0.3, +0.5], PPD <= 15%
    VIOLATION = "VIOLATION"   # PMV < -0.5 or > +0.5, PPD > 15%, or temp out of bounds


@dataclass
class ComfortEvaluation:
    state: ComfortState
    avg_pmv: float
    min_pmv: float
    max_pmv: float
    avg_ppd: float
    max_ppd: float
    avg_temp_c: float
    min_temp_c: float
    max_temp_c: float
    violations: List[str]
    in_comfort_recovery: bool = False


def _avg(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def evaluate_comfort_state(snapshot: SensorSnapshot, targets: ControlTargets) -> ComfortEvaluation:
    """
    Evaluates current building telemetry against hard ISO 7730 / ASHRAE 55 comfort bounds.
    """
    zone_pmvs = list(snapshot.zone_pmv.values()) if snapshot.zone_pmv else [0.0]
    zone_ppds = list(snapshot.zone_ppd.values()) if snapshot.zone_ppd else [5.0]
    zone_temps = list(snapshot.zone_temps.values()) if snapshot.zone_temps else [22.0]

    avg_pmv = _avg(zone_pmvs)
    min_pmv = min(zone_pmvs)
    max_pmv = max(zone_pmvs)

    avg_ppd = _avg(zone_ppds)
    max_ppd = max(zone_ppds)

    avg_temp = _avg(zone_temps)
    min_temp = min(zone_temps)
    max_temp = max(zone_temps)

    violations = []
    pmv_low, pmv_high = targets.pmv_comfort_band

    if avg_pmv < pmv_low:
        violations.append(f"Average PMV ({avg_pmv:.2f}) is COLD (below limit {pmv_low})")
    elif avg_pmv > pmv_high:
        violations.append(f"Average PMV ({avg_pmv:.2f}) is HOT (above limit {pmv_high})")

    if min_pmv < -1.0:
        violations.append(f"Zone worst-case PMV ({min_pmv:.2f}) is severely COLD")
    if max_pmv > 1.0:
        violations.append(f"Zone worst-case PMV ({max_pmv:.2f}) is severely HOT")

    if avg_ppd > targets.max_ppd_threshold:
        violations.append(f"Average PPD ({avg_ppd:.1f}%) exceeds limit ({targets.max_ppd_threshold:.1f}%)")

    if min_temp < COMFORT_TEMP_MIN_C:
        violations.append(f"Zone min temp ({min_temp:.1f}°C) is below comfort floor ({COMFORT_TEMP_MIN_C}°C)")
    if max_temp > COMFORT_TEMP_MAX_C:
        violations.append(f"Zone max temp ({max_temp:.1f}°C) exceeds comfort ceiling ({COMFORT_TEMP_MAX_C}°C)")

    if violations:
        state = ComfortState.VIOLATION
    elif abs(avg_pmv) > 0.3 or avg_ppd > 10.0:
        state = ComfortState.WARNING
    else:
        state = ComfortState.NORMAL

    return ComfortEvaluation(
        state=state,
        avg_pmv=round(avg_pmv, 3),
        min_pmv=round(min_pmv, 3),
        max_pmv=round(max_pmv, 3),
        avg_ppd=round(avg_ppd, 1),
        max_ppd=round(max_ppd, 1),
        avg_temp_c=round(avg_temp, 2),
        min_temp_c=round(min_temp, 2),
        max_temp_c=round(max_temp, 2),
        violations=violations,
        in_comfort_recovery=(state == ComfortState.VIOLATION),
    )


def compute_comfort_recovery_setpoints(eval_result: ComfortEvaluation, targets: ControlTargets) -> Tuple[float, float, str]:
    """
    Computes PROPORTIONAL comfort-restoring setpoints to drive PMV back to 0.0.
    Scales continuously with how far out of comfort the zone actually is —
    no artificial cap, so severe violations get correspondingly bigger
    corrections instead of the setpoint freezing partway there.
    """
    avg_pmv = eval_result.avg_pmv
    min_temp = eval_result.min_temp_c
    max_temp = eval_result.max_temp_c

    if avg_pmv < -0.3 or min_temp < COMFORT_TEMP_MIN_C:
        pmv_gap = max(0.0, -0.3 - avg_pmv)
        temp_gap = max(0.0, COMFORT_TEMP_MIN_C - min_temp)
        cold_magnitude = max(pmv_gap, temp_gap)

        required_heat = OPTIMAL_HEATING_BASELINE_C + cold_magnitude * 1.3
        required_cool = max(required_heat + 1.5, OPTIMAL_COOLING_BASELINE_C)
        reason = (
            f"COMFORT RECOVERY (COLD PMV={avg_pmv:.2f}, gap={cold_magnitude:.2f}): "
            f"Raising heating setpoint to {required_heat:.1f}°C"
        )
        return round(required_heat, 1), round(required_cool, 1), reason

    elif avg_pmv > 0.3 or max_temp > COMFORT_TEMP_MAX_C:
        pmv_gap = max(0.0, avg_pmv - 0.3)
        temp_gap = max(0.0, max_temp - COMFORT_TEMP_MAX_C)
        hot_magnitude = max(pmv_gap, temp_gap)

        required_cool = OPTIMAL_COOLING_BASELINE_C - hot_magnitude * 1.3
        required_heat = min(required_cool - 1.5, OPTIMAL_HEATING_BASELINE_C)
        reason = (
            f"COMFORT RECOVERY (HOT PMV={avg_pmv:.2f}, gap={hot_magnitude:.2f}): "
            f"Lowering cooling setpoint to {required_cool:.1f}°C"
        )
        return round(required_heat, 1), round(required_cool, 1), reason

    return OPTIMAL_HEATING_BASELINE_C, OPTIMAL_COOLING_BASELINE_C, "Neutral Comfort Baseline"