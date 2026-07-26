"""
test_feedback_and_guardrails.py
Comprehensive unit test suite for the autonomous BMS engine.

Verifies:
  1. Hard comfort constraints & emergency recovery
  2. Predictive action validation engine
  3. Multi-stage decision validation pipeline
  4. Emergency hysteresis bypass
  5. Agent memory & strategy blacklisting logic
  6. Multi-objective optimization score calculation
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.schemas import SensorSnapshot, ControlAction, ControlTargets
from src.agent.state_manager import StateManager
from src.agent import reasoning
from src.agent import derived_metrics
from src.agent.comfort_constraints import evaluate_comfort_state, ComfortState, compute_comfort_recovery_setpoints
from src.agent.predictive_validator import PredictiveValidator
from src.agent.hysteresis import HysteresisFilter
from src.agent.validation_pipeline import ValidationPipeline
from src.agent.optimizer import compute_optimization_score


def test_state_manager_feedback_detects_comfort_degradation():
    """Verify that when PMV degrades from -0.97 to -1.02, comfort_worsened is True."""
    sm = StateManager()

    snap1 = SensorSnapshot(
        sim_time_hours=1.0,
        zone_temps={"Zone1": 19.8},
        zone_pmv={"Zone1": -0.97},
        zone_ppd={"Zone1": 22.7},
        facility_electricity_w=475.0,
    )
    sm.update(snap1)
    act1 = ControlAction(heating_setpoint_c=19.5, cooling_setpoint_c=25.5, note="Action 1")
    sm.update_action(act1, strategy_name="Night Setback")

    snap2 = SensorSnapshot(
        sim_time_hours=1.25,
        zone_temps={"Zone1": 19.5},
        zone_pmv={"Zone1": -1.02},
        zone_ppd={"Zone1": 27.1},
        facility_electricity_w=475.0,
    )
    sm.update(snap2)

    outcome = sm.get_action_outcome()
    assert outcome["comfort_worsened"] is True, "Degraded PMV (-0.97 -> -1.02) MUST trigger comfort_worsened=True"
    assert outcome["objective_achieved"] is False, "Objective MUST fail when comfort worsens"


def test_guardrail_rejects_lower_heat_when_cold():
    """Verify that proposed heating setpoint lower than 21.0C is rejected when PMV < -0.5."""
    targets = ControlTargets()
    snap = SensorSnapshot(
        sim_time_hours=1.5,
        zone_temps={"Zone1": 19.5},
        zone_pmv={"Zone1": -1.02},
        zone_ppd={"Zone1": 27.1},
    )

    heat, cool, overrides = reasoning.validate_and_guard_action(snap, heat=19.0, cool=25.5, targets=targets)
    assert heat >= 21.0, f"Guardrail MUST force heat >= 21.0C when cold, got {heat}"
    assert len(overrides) > 0, "Guardrail override log message must be recorded"


def test_smart_bms_fallback_recovers_cold_comfort():
    """Verify that BMS fallback increases heating setpoint to recover comfort when cold."""
    targets = ControlTargets()
    snap = SensorSnapshot(
        sim_time_hours=10.0,
        zone_temps={"Zone1": 19.5},
        zone_pmv={"Zone1": -1.05},
        zone_ppd={"Zone1": 28.5},
        zone_occupancy={"Zone1": 5.0},
    )

    action = reasoning._smart_bms_fallback(snap, targets, "Test trigger")
    assert action.heating_setpoint_c >= 21.0, f"Smart fallback must raise heat for cold PMV, got {action.heating_setpoint_c}"
    assert "COMFORT RECOVERY" in action.note or "Heating Recovery" in action.note


def test_hard_comfort_constraints_evaluates_violation():
    """Verify that cold PMV triggers VIOLATION state and comfort recovery setpoints."""
    targets = ControlTargets()
    snap = SensorSnapshot(
        sim_time_hours=2.0,
        zone_temps={"Zone1": 19.0},
        zone_pmv={"Zone1": -1.1},
        zone_ppd={"Zone1": 31.0},
    )

    eval_res = evaluate_comfort_state(snap, targets)
    assert eval_res.state == ComfortState.VIOLATION
    assert eval_res.in_comfort_recovery is True

    heat, cool, reason = compute_comfort_recovery_setpoints(eval_res, targets)
    assert heat >= 21.5, f"Recovery heating setpoint must be elevated when severely cold, got {heat}"


def test_predictive_validator_rejects_worsening_cold_action():
    """Verify predictive validator rejects lowering heat setpoint when PMV is already cold."""
    targets = ControlTargets()
    snap = SensorSnapshot(
        sim_time_hours=3.0,
        zone_temps={"Zone1": 19.5},
        zone_pmv={"Zone1": -0.8},
        zone_ppd={"Zone1": 18.0},
        outdoor_temp=12.0,
    )

    validator = PredictiveValidator()

    # Candidate action lowers heat setpoint to 18.0C
    pred_res = validator.validate_action(snap, heat_c=18.0, cool_c=25.5, targets=targets)
    assert pred_res.is_acceptable is False, "Lowering heat setpoint when cold MUST be predictively rejected"
    assert len(pred_res.rejection_reasons) > 0


def test_emergency_hysteresis_bypass():
    """Verify that emergency_recovery=True bypasses reversal locks."""
    hf = HysteresisFilter(threshold_c=0.5, min_cycles_between_reversal=3)

    # Cycle 0: accept heat = 21.0 (dir="up")
    r0 = hf.filter(21.0, 25.5)
    assert r0.heating_changed is True

    # Cycle 1: try heat = 19.5 (reversal, normally blocked)
    r1_normal = hf.filter(19.5, 25.5, emergency_recovery=False)
    assert r1_normal.heating_changed is False, "Reversal must be blocked under normal conditions"

    # Cycle 1 with emergency_recovery=True: MUST BE ACCEPTED
    r1_emergency = hf.filter(19.5, 25.5, emergency_recovery=True)
    assert r1_emergency.heating_changed is True, "Reversal lock MUST be bypassed during emergency recovery"


def test_validation_pipeline_substitutes_invalid_proposal():
    """Verify 5-stage validation pipeline overrides unsafe LLM setpoint proposal."""
    targets = ControlTargets()
    hf = HysteresisFilter()
    pipeline = ValidationPipeline()

    snap = SensorSnapshot(
        sim_time_hours=5.0,
        zone_temps={"Zone1": 19.0},
        zone_pmv={"Zone1": -1.2},
        zone_ppd={"Zone1": 36.0},
        outdoor_temp=10.0,
    )

    # LLM proposes unsafe low heating setpoint (17.0C) to save energy
    res = pipeline.process_candidate_action(
        snapshot=snap,
        candidate_heat_c=17.0,
        candidate_cool_c=26.0,
        targets=targets,
        hysteresis_filter=hf,
        strategy_name="Unsafe LLM Action",
    )

    assert res.action.heating_setpoint_c >= 21.0, f"Pipeline MUST replace unsafe heat setpoint with >=21.0C, got {res.action.heating_setpoint_c}"
    assert len(res.applied_overrides) > 0


def test_strategy_reputation_blacklists_failed_strategy():
    """Verify StateManager blacklists a strategy after repeated comfort failures."""
    sm = StateManager()

    # Cycle 1: Apply "Aggressive Setback"
    snap1 = SensorSnapshot(sim_time_hours=1.0, zone_temps={"Z1": 21.0}, zone_pmv={"Z1": -0.2}, zone_ppd={"Z1": 6.0})
    sm.update(snap1)
    sm.update_action(ControlAction(heating_setpoint_c=18.0, cooling_setpoint_c=26.0), strategy_name="Aggressive Setback")

    # Cycle 2: Comfort worsens
    snap2 = SensorSnapshot(sim_time_hours=1.25, zone_temps={"Z1": 19.5}, zone_pmv={"Z1": -0.8}, zone_ppd={"Z1": 18.0})
    sm.update(snap2)
    sm.update_action(ControlAction(heating_setpoint_c=18.0, cooling_setpoint_c=26.0), strategy_name="Aggressive Setback")

    # Cycle 3: Comfort worsens further
    snap3 = SensorSnapshot(sim_time_hours=1.50, zone_temps={"Z1": 19.0}, zone_pmv={"Z1": -1.1}, zone_ppd={"Z1": 31.0})
    sm.update(snap3)

    assert sm.is_strategy_blacklisted("Aggressive Setback") is True, "Strategy MUST be blacklisted after 2 consecutive comfort failures"


def test_multi_objective_optimization_score_penalizes_violation():
    """Verify optimization score heavily penalizes comfort violations."""
    targets = ControlTargets()

    # Comfortable snapshot
    snap_good = SensorSnapshot(
        sim_time_hours=1.0,
        zone_temps={"Z1": 22.5},
        zone_pmv={"Z1": 0.0},
        zone_ppd={"Z1": 5.0},
        facility_electricity_w=8000.0,
    )
    score_good = compute_optimization_score(snap_good, targets)

    # Uncomfortable snapshot
    snap_bad = SensorSnapshot(
        sim_time_hours=1.0,
        zone_temps={"Z1": 18.5},
        zone_pmv={"Z1": -1.4},
        zone_ppd={"Z1": 45.0},
        facility_electricity_w=8000.0,
    )
    score_bad = compute_optimization_score(snap_bad, targets)

    assert score_good.total_optimization_score > score_bad.total_optimization_score + 100.0, \
        "Comfort violation MUST result in a significantly lower optimization score"


if __name__ == "__main__":
    test_state_manager_feedback_detects_comfort_degradation()
    test_guardrail_rejects_lower_heat_when_cold()
    test_smart_bms_fallback_recovers_cold_comfort()
    test_hard_comfort_constraints_evaluates_violation()
    test_predictive_validator_rejects_worsening_cold_action()
    test_emergency_hysteresis_bypass()
    test_validation_pipeline_substitutes_invalid_proposal()
    test_strategy_reputation_blacklists_failed_strategy()
    test_multi_objective_optimization_score_penalizes_violation()
    print("\nALL 9 ADVANCED BMS UNIT TESTS PASSED SUCCESSFULLY!")
