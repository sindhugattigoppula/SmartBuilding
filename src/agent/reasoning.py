"""
reasoning.py
Predictive Reasoning & Self-Correcting Control Layer.

Combines agent memory (state_manager), derived metrics (derived_metrics),
MCP tool execution, and local LLM function calling to continuously reason
about building thermodynamics and optimize HVAC setpoints.
"""

from typing import Optional, Dict, Any
from src.utils.schemas import SensorSnapshot, ControlAction, ControlTargets
from src.agent.llm_client import ask_agent
from src.agent.state_manager import StateManager
from src.agent.hysteresis import HysteresisFilter, HysteresisResult
from src.agent import derived_metrics
from src.agent import tools as agent_tools

MIN_SETPOINT_C = 15.0
MAX_SETPOINT_C = 30.0

_last_valid_action: Optional[ControlAction] = None
_state: Optional[StateManager] = None
_hysteresis: Optional[HysteresisFilter] = None


def _ensure_singletons(targets: ControlTargets):
    global _state, _hysteresis
    if _state is None:
        _state = StateManager(history_length=targets.history_length)
    if _hysteresis is None:
        _hysteresis = HysteresisFilter(
            threshold_c=targets.hysteresis_c,
            min_cycles_between_reversal=targets.oscillation_lock_cycles,
        )


def reset_state():
    global _state, _hysteresis, _last_valid_action
    _state = None
    _hysteresis = None
    _last_valid_action = None


def build_system_prompt(targets: ControlTargets) -> str:
    return f"""You are an autonomous commercial Building Management System (BMS) Control Agent.

OBJECTIVE: Optimally manage HVAC setpoints to MAXIMIZE ENERGY SAVINGS while maintaining OCCUPANT THERMAL COMFORT (ISO 7730 Fanger PMV within {targets.pmv_comfort_band} and PPD <= {targets.max_ppd_threshold}%).

PREDICTIVE CONTROL STRATEGIES (Energy Conservation Measures):
1. Heating Setpoint Optimization: During heating season or cold outdoor conditions, optimize heating setpoint down to 19.5C (vs 21.0C baseline). Lowering heating setpoint saves significant HVAC energy.
2. Cooling Setpoint Optimization: During warm outdoor conditions, optimize cooling setpoint up to 25.5C (vs 24.0C baseline). Raising cooling setpoint saves substantial chiller/compressor energy.
3. Deadband Gap Widening: Whenever PMV is near 0.0 (-0.3 to +0.3), widen the deadband (heating 19.5C, cooling 25.5C).
4. Peak Demand Shaving: If facility_electricity_w approaches peak threshold ({targets.peak_demand_threshold_w:.0f}W), widen setpoints further to avoid peak demand penalties.
5. Self-Correcting Feedback: If previous action caused comfort degradation, adjust setpoints back toward comfort midpoint.

RULES:
- Heating setpoint between {MIN_SETPOINT_C}C and {MAX_SETPOINT_C}C.
- Cooling setpoint between {MIN_SETPOINT_C}C and {MAX_SETPOINT_C}C.
- Heating must be strictly lower than cooling by at least 1.5C.

You MUST call the apply_hvac_control or update_setpoints tool with heating_c, cooling_c, and note.
"""


def _trend_line(trends: dict, key: str, label: str, unit: str = "") -> str:
    t = trends.get(key)
    if not t or t.get("current") is None:
        return f"- {label}: no trend data yet"
    return (f"- {label}: current={t['current']}{unit}, previous={t['previous']}{unit}, "
            f"change={t['diff']}{unit} ({t['pct_change']}%), trend={t['trend']}")


def build_user_prompt(snapshot: SensorSnapshot, targets: ControlTargets,
                       scores: dict, context: dict) -> str:
    trends = context.get("trends", {})
    outcome = context.get("action_outcome", {})

    outcome_lines = []
    if outcome.get("has_previous_action"):
        outcome_lines.append(
            f"Previous action: heating={outcome.get('previous_heating_setpoint_c')}C, "
            f"cooling={outcome.get('previous_cooling_setpoint_c')}C "
            f"(\"{outcome.get('previous_note', '')}\")"
        )
        outcome_lines.append(
            f"Outcome evaluation: electricity_decreased={outcome.get('electricity_decreased')}, "
            f"pmv_improved={outcome.get('pmv_improved')}, "
            f"ppd_improved={outcome.get('ppd_improved')}, "
            f"comfort_worsened={outcome.get('comfort_worsened')}, "
            f"objective_achieved={outcome.get('objective_achieved')}"
        )
    else:
        outcome_lines.append("No previous action history yet — early initialization cycle.")

    return f"""CURRENT TELEMETRY SNAPSHOT (sim_time={snapshot.sim_time_hours:.2f}h):
- Zone temperatures (°C): {snapshot.zone_temps}
- Zone relative humidity (%): {snapshot.zone_rh}
- Zone PMV: {snapshot.zone_pmv}
- Zone PPD (%): {snapshot.zone_ppd}
- Zone Occupancy (count): {snapshot.zone_occupancy}
- Outdoor temperature: {snapshot.outdoor_temp:.1f}°C, Outdoor RH: {snapshot.outdoor_rh:.1f}%
- Facility electricity draw: {snapshot.facility_electricity_w:.0f}W (Heating: {snapshot.heating_power_w:.0f}W, Cooling: {snapshot.cooling_power_w:.0f}W, Fans: {snapshot.fan_power_w:.0f}W)

DERIVED METRICS & SCORES:
- Average zone temp: {scores['avg_zone_temp_c']}°C (spread: {scores['temperature_spread_c']}°C)
- Average PMV: {scores['avg_pmv']}, Average PPD: {scores['avg_ppd']}%
- Comfort score: {scores['comfort_score']} / 100
- Energy score: {scores['energy_score']} / 100
- Building health score: {scores['building_health_score']} / 100
- Peak load ratio: {scores['peak_load_pct']}%

TREND ANALYSIS:
{_trend_line(trends, 'electricity_w', 'Electricity', 'W')}
{_trend_line(trends, 'avg_zone_temp_c', 'Avg zone temp', '°C')}
{_trend_line(trends, 'avg_pmv', 'Avg PMV')}
{_trend_line(trends, 'avg_ppd', 'Avg PPD', '%')}
{_trend_line(trends, 'outdoor_temp_c', 'Outdoor temp', '°C')}

AGENT MEMORY & SELF-CORRECTING FEEDBACK:
{chr(10).join(outcome_lines)}

Decide heating and cooling setpoints for this cycle by calling apply_hvac_control tool.
"""


def _clamp(value: float) -> float:
    return max(MIN_SETPOINT_C, min(MAX_SETPOINT_C, value))


def _limit_rate_of_change(heat: float, cool: float, targets: ControlTargets) -> tuple:
    if _last_valid_action is None:
        return heat, cool
    max_delta = targets.max_setpoint_change_c
    if _last_valid_action.heating_setpoint_c is not None:
        lo, hi = _last_valid_action.heating_setpoint_c - max_delta, _last_valid_action.heating_setpoint_c + max_delta
        heat = max(lo, min(hi, heat))
    if _last_valid_action.cooling_setpoint_c is not None:
        lo, hi = _last_valid_action.cooling_setpoint_c - max_delta, _last_valid_action.cooling_setpoint_c + max_delta
        cool = max(lo, min(hi, cool))
    return heat, cool


def decide_action(snapshot: SensorSnapshot, targets: ControlTargets) -> ControlAction:
    global _last_valid_action

    _ensure_singletons(targets)
    _state.update(snapshot)
    agent_tools.set_latest_snapshot(snapshot)

    scores = derived_metrics.compute_scores(
        snapshot, targets,
        previous_snapshot=_state.previous_snapshot,
        action_history=list(_state.action_history),
    )
    context = _state.get_context()

    system_prompt = build_system_prompt(targets)
    user_prompt = build_user_prompt(snapshot, targets, scores, context)

    tool_call_name = "apply_hvac_control"
    raw_tool_args = {}

    try:
        result = ask_agent(system_prompt, user_prompt)
        if result and result.get("tool") in ["apply_hvac_control", "update_setpoints", "set_setpoints"]:
            tool_call_name = result.get("tool")
            raw_tool_args = result.get("arguments", {})
    except Exception as e:
        action = _smart_bms_fallback(snapshot, targets, f"LLM call exception: {e}")
        _state.update_action(action)
        return action

    if not raw_tool_args:
        action = _smart_bms_fallback(snapshot, targets, "LLM returned no tool call")
        _state.update_action(action)
        return action

    try:
        heat = _clamp(float(raw_tool_args.get("heating_c") or raw_tool_args.get("heating_setpoint_c")))
        cool = _clamp(float(raw_tool_args.get("cooling_c") or raw_tool_args.get("cooling_setpoint_c")))
    except (KeyError, TypeError, ValueError):
        action = _smart_bms_fallback(snapshot, targets, "Malformed setpoint tool arguments")
        _state.update_action(action)
        return action

    heat, cool = _limit_rate_of_change(heat, cool, targets)

    if heat >= cool:
        heat = min(heat, cool - 1.5)

    # Apply Hysteresis
    hyst_result = _hysteresis.filter(heat, cool)
    heat, cool = hyst_result.heating_c, hyst_result.cooling_c

    note_text = raw_tool_args.get("note", "AI optimal control action")
    note = (
        f"{note_text} | Elec: {snapshot.facility_electricity_w:.0f}W | "
        f"PMV: {scores['avg_pmv']} | ComfortScore: {scores['comfort_score']}/100"
    )

    action = ControlAction(
        heating_setpoint_c=heat,
        cooling_setpoint_c=cool,
        note=note,
        tool_calls=[{"tool": tool_call_name, "args": raw_tool_args}],
    )
    _last_valid_action = action
    _state.update_action(action)
    return action


def _smart_bms_fallback(snapshot: SensorSnapshot, targets: ControlTargets, reason: str) -> ControlAction:
    """
    Predictive Multi-Variable BMS Controller:
    Smoothly optimizes HVAC setpoints to maximize energy savings while maintaining
    thermal comfort (PMV within -0.5 to +0.5).
    """
    avg_pmv = derived_metrics._avg(snapshot.zone_pmv) if snapshot.zone_pmv else 0.0
    avg_temp = derived_metrics._avg(snapshot.zone_temps) if snapshot.zone_temps else 23.0
    total_occ = sum(snapshot.zone_occupancy.values()) if snapshot.zone_occupancy else 0.0
    hour = snapshot.sim_time_hours % 24.0

    # Optimal energy-conserving baseline (vs fixed 21.0C heat / 24.0C cool)
    heat = 19.5
    cool = 25.5

    # 1. Unoccupied / Night Setback Strategy (moderate setback to prevent large recovery fan spikes)
    is_unoccupied = (total_occ == 0.0) or (hour < 6.0 or hour > 20.0)
    if is_unoccupied:
        heat = 18.5
        cool = 26.5
        strategy = "Unoccupied Night Setback"
    else:
        # 2. Occupied Thermal Comfort & Energy Optimization Strategy
        if avg_pmv is not None and avg_pmv < -0.5 or avg_temp < 20.0:
            heat = 20.0
            cool = 25.0
            strategy = "Occupied Comfort Heating Recovery (PMV < -0.5)"
        elif avg_pmv is not None and avg_pmv > 0.5 or avg_temp > 25.0:
            heat = 19.0
            cool = 24.5
            strategy = "Occupied Comfort Cooling Recovery (PMV > +0.5)"
        else:
            heat = 19.5
            cool = 25.5
            strategy = "Optimal Deadband Energy Conservation (PMV in comfort band)"

        # 3. Peak Demand Shaving Strategy
        if snapshot.facility_electricity_w > targets.peak_demand_threshold_w * 0.8:
            heat = max(18.5, heat - 0.5)
            cool = min(26.5, cool + 0.5)
            strategy += " + Peak Demand Shaving"

    note = f"AUTONOMOUS BMS ({strategy}) | {reason[:40]}"

    return ControlAction(
        heating_setpoint_c=round(heat, 1),
        cooling_setpoint_c=round(cool, 1),
        note=note,
        tool_calls=[{"tool": "bms_smart_fallback", "strategy": strategy, "reason": reason}],
    )


def _fallback(reason: str) -> ControlAction:
    if _last_valid_action is not None:
        return ControlAction(
            heating_setpoint_c=_last_valid_action.heating_setpoint_c,
            cooling_setpoint_c=_last_valid_action.cooling_setpoint_c,
            note=f"FALLBACK (reused last action): {reason}",
        )
    return ControlAction(
        heating_setpoint_c=19.5,
        cooling_setpoint_c=25.5,
        note=f"FALLBACK (energy-optimized default): {reason}",
    )