"""
validation_pipeline.py
5-Stage Autonomous Decision & Validation Pipeline.
"""

from dataclasses import dataclass
from typing import Tuple, List, Dict, Any, Optional
from src.utils.schemas import SensorSnapshot, ControlAction, ControlTargets
from src.agent.comfort_constraints import evaluate_comfort_state, compute_comfort_recovery_setpoints, ComfortState
from src.agent.predictive_validator import PredictiveValidator
from src.agent.optimizer import compute_optimization_score, ScoreComponents
from src.agent.hysteresis import HysteresisFilter, HysteresisResult

MIN_SETPOINT_C = 15.0
MAX_SETPOINT_C = 30.0
MIN_DEADBAND_GAP_C = 1.5


@dataclass
class ValidationPipelineResult:
    action: ControlAction
    passed_all_stages: bool
    rejection_reasons: List[str]
    applied_overrides: List[str]
    score_components: ScoreComponents
    in_emergency_recovery: bool


class ValidationPipeline:
    def __init__(self):
        self.predictive_validator = PredictiveValidator()

    def process_candidate_action(
        self,
        snapshot: SensorSnapshot,
        candidate_heat_c: float,
        candidate_cool_c: float,
        targets: ControlTargets,
        hysteresis_filter: HysteresisFilter,
        last_action: Optional[ControlAction] = None,
        candidate_note: str = "",
        strategy_name: str = "AI Optimal Control",
    ) -> ValidationPipelineResult:
        rejection_reasons = []
        applied_overrides = []

        heat = max(MIN_SETPOINT_C, min(MAX_SETPOINT_C, float(candidate_heat_c)))
        cool = max(MIN_SETPOINT_C, min(MAX_SETPOINT_C, float(candidate_cool_c)))

        if heat >= cool - MIN_DEADBAND_GAP_C:
            cool = max(cool, heat + MIN_DEADBAND_GAP_C)
            applied_overrides.append(
                f"[PHYSICS OVERRIDE] Adjusted deadband gap: heat={heat:.1f}°C, cool={cool:.1f}°C"
            )

        comfort_eval = evaluate_comfort_state(snapshot, targets)
        in_emergency = comfort_eval.in_comfort_recovery

        if in_emergency or comfort_eval.state == ComfortState.VIOLATION:
            rec_heat, rec_cool, rec_reason = compute_comfort_recovery_setpoints(comfort_eval, targets)
            if (comfort_eval.avg_pmv < -0.3 and heat < rec_heat) or (comfort_eval.avg_pmv > 0.3 and cool > rec_cool):
                applied_overrides.append(
                    f"[COMFORT OVERRIDE] Proposed action rejected because comfort is in VIOLATION. "
                    f"Forced recovery setpoints: heat={rec_heat:.1f}°C, cool={rec_cool:.1f}°C ({rec_reason})"
                )
                heat, cool = rec_heat, rec_cool

        pred_res = self.predictive_validator.validate_action(snapshot, heat, cool, targets)
        if not pred_res.is_acceptable:
            for r in pred_res.rejection_reasons:
                rejection_reasons.append(r)
            rec_heat, rec_cool, _ = compute_comfort_recovery_setpoints(comfort_eval, targets)
            if abs(rec_heat - heat) > 1e-6 or abs(rec_cool - cool) > 1e-6:
                applied_overrides.append(
                    f"[PREDICTIVE OVERRIDE] Replaced unacceptable proposal with predictive recovery setpoints: heat={rec_heat:.1f}°C, cool={rec_cool:.1f}°C"
                )
            heat, cool = rec_heat, rec_cool

        if last_action is not None:
            max_delta = targets.max_setpoint_change_c
            if last_action.heating_setpoint_c is not None:
                heat = max(last_action.heating_setpoint_c - max_delta, min(last_action.heating_setpoint_c + max_delta, heat))
            if last_action.cooling_setpoint_c is not None:
                cool = max(last_action.cooling_setpoint_c - max_delta, min(last_action.cooling_setpoint_c + max_delta, cool))

        hyst_res: HysteresisResult = hysteresis_filter.filter(heat, cool, emergency_recovery=in_emergency)
        heat, cool = hyst_res.heating_c, hyst_res.cooling_c

        if hyst_res.bypassed_for_emergency:
            applied_overrides.append("[HYSTERESIS OVERRIDE] Bypassed reversal lock for emergency comfort recovery")

        scores = compute_optimization_score(
            snapshot=snapshot,
            targets=targets,
            pred_pmv=pred_res.predicted_pmv,
            pred_ppd=pred_res.predicted_ppd,
            pred_power_w=pred_res.predicted_hvac_power_w,
            oscillation_count=hysteresis_filter.oscillations_blocked,
        )

        note_parts = [f"BMS ({strategy_name})"]
        if applied_overrides:
            note_parts.insert(0, " | ".join(applied_overrides))
        if candidate_note:
            note_parts.append(candidate_note)

        full_note = " | ".join(note_parts) + f" | Score={scores.total_optimization_score}"

        action = ControlAction(
            heating_setpoint_c=round(heat, 1),
            cooling_setpoint_c=round(cool, 1),
            note=full_note,
            tool_calls=[{"tool": "validation_pipeline", "strategy": strategy_name}],
        )

        passed_all = len(rejection_reasons) == 0 and len(applied_overrides) == 0

        return ValidationPipelineResult(
            action=action,
            passed_all_stages=passed_all,
            rejection_reasons=rejection_reasons,
            applied_overrides=applied_overrides,
            score_components=scores,
            in_emergency_recovery=in_emergency,
        )