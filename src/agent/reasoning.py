"""
reasoning.py
Module 2c — Prompt engineering + safety guardrails around the LLM, now
upgraded into a proper Building Management System reasoning layer:

  - state_manager.py gives it memory (rolling history, trends, whether
    the last action actually worked)
  - derived_metrics.py computes every score in Python before the prompt
    is built (comfort/energy/health scores, peak load %, stability) —
    none of this arithmetic is left to the LLM
  - hysteresis.py blocks tiny or rapidly-reversing setpoint changes
    before they ever reach EnergyPlus

decide_action(snapshot, targets) keeps the EXACT same signature it always
had, so control_loop.py needs zero changes. _clamp, _fallback,
_last_valid_action, MIN_SETPOINT_C, and MAX_SETPOINT_C are all unchanged
in behavior — tests/test_reasoning.py keeps passing unmodified.

Why this still uses tool-calling (ask_agent + set_setpoints) instead of
asking the model for raw JSON text: tool-calling gives structured,
already-parsed arguments straight from Ollama, which is far more reliable
than hoping a 7B local model emits perfectly-formed JSON in free text.
The tool call's arguments ARE the JSON output the brief asks for — this
keeps the already-working mechanism instead of replacing it.
"""

from typing import Optional

from src.utils.schemas import SensorSnapshot, ControlAction, ControlTargets
from src.agent.llm_client import ask_agent
from src.agent.state_manager import StateManager
from src.agent.hysteresis import HysteresisFilter, HysteresisResult
from src.agent import derived_metrics

# Hard physical safety rails — independent of whatever the LLM says.
# UNCHANGED from before — tests/test_reasoning.py depends on these exact values.
MIN_SETPOINT_C = 15.0
MAX_SETPOINT_C = 30.0

_last_valid_action: Optional[ControlAction] = None

# Lazily created on first decide_action() call, sized from targets — see
# _ensure_singletons(). Kept as module-level state (same pattern as
# _last_valid_action already used) so control_loop.py needs no changes.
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
    """Clears all rolling memory — useful for tests or starting a fresh
    run in the same process (e.g. re-running the dashboard's live loop)."""
    global _state, _hysteresis, _last_valid_action
    _state = None
    _hysteresis = None
    _last_valid_action = None


# ---------------------------------------------------------------------- #
# Prompt engineering (requirements #6, #7)
# ---------------------------------------------------------------------- #
def build_system_prompt(targets: ControlTargets) -> str:
    return f"""You are an autonomous Building Management System (BMS) AI — not a generic chatbot. Think and act like a senior building automation engineer operating a live facility.

The current building state, trends, history, and derived scores have ALREADY been computed and provided in the user message. Do NOT call get_building_state.

Your task is to analyze all of the provided data and decide the HVAC setpoints for this cycle, then call set_setpoints exactly once.

PRIORITY ORDER (highest to lowest):
1. Occupant Comfort — keep PMV within {targets.pmv_comfort_band} and average zone temperature within 22-24C. This is non-negotiable except in genuine emergencies.
2. Reduce Energy Consumption — compare facility_electricity_w against the peak threshold ({targets.peak_demand_threshold_w:.0f}W) and avoid unnecessary HVAC load.
3. Learn From Previous Decisions — you will be told whether your last action actually helped (electricity down? PMV improved? comfort improved?). If it did NOT help, do not repeat the same move — try a different strategy.
4. Avoid Oscillation — do not reverse a setpoint change you just made. A hysteresis filter will also block tiny or rapidly-reversing changes, so only propose a change if you mean it.
5. Explain Every Decision — your note must reference the ACTUAL numbers you were given (electricity in W, temperatures in C, PMV), not generic language.

Hard rules:
- Heating setpoint between {MIN_SETPOINT_C} and {MAX_SETPOINT_C}C.
- Cooling setpoint between {MIN_SETPOINT_C} and {MAX_SETPOINT_C}C.
- Heating must always be lower than cooling.
- Do not change either setpoint by more than {targets.max_setpoint_change_c}C in a single cycle.
- Trade off comfort (weight {targets.comfort_weight}) against energy (weight {targets.energy_weight}) explicitly when they conflict — comfort wins ties.

Respond by calling ONLY the set_setpoints tool, with a note explaining your reasoning using the real numbers provided.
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
            f"Did it work? electricity_decreased={outcome.get('electricity_decreased')}, "
            f"pmv_improved={outcome.get('pmv_improved')}, "
            f"comfort_improved={outcome.get('comfort_improved')}, "
            f"temperature_improved={outcome.get('temperature_improved')}"
        )
    else:
        outcome_lines.append("No previous action yet — this is an early decision cycle.")

    pmv_text = snapshot.zone_pmv if snapshot.zone_pmv else "not available for this building"

    return f"""CURRENT SNAPSHOT (t={snapshot.sim_time_hours:.2f}h):
- Zone temperatures (C): {snapshot.zone_temps}
- Zone PMV: {pmv_text}
- Outdoor temperature: {snapshot.outdoor_temp:.1f}C
- Facility electricity: {snapshot.facility_electricity_w:.0f}W

DERIVED SCORES (already computed in Python — do not recalculate):
- Average zone temp: {scores['avg_zone_temp_c']}C (spread: {scores['temperature_spread_c']}C, max: {scores['max_zone_temp_c']}C, min: {scores['min_zone_temp_c']}C)
- Comfort score: {scores['comfort_score']} / 100
- Energy score: {scores['energy_score']} / 100
- Building health score: {scores['building_health_score']} / 100
- Peak load: {scores['peak_load_pct']}% of threshold
- HVAC stability score: {scores['hvac_stability_score']} / 100 ({scores['oscillation_count']} recent reversals)

TRENDS (this cycle vs previous cycle):
{_trend_line(trends, 'electricity_w', 'Electricity', 'W')}
{_trend_line(trends, 'avg_zone_temp_c', 'Avg zone temp', 'C')}
{_trend_line(trends, 'avg_pmv', 'Avg PMV')}
{_trend_line(trends, 'outdoor_temp_c', 'Outdoor temp', 'C')}

ACTION MEMORY:
{chr(10).join(outcome_lines)}

CONTROL TARGETS:
- PMV comfort band: {targets.pmv_comfort_band}
- Peak demand threshold: {targets.peak_demand_threshold_w:.0f}W
- Grid carbon intensity currently high: {targets.carbon_intensity_high}

Decide the heating and cooling setpoints for this cycle.
"""


# ---------------------------------------------------------------------- #
# Better explanations (requirement #8) — always references real numbers,
# regardless of how generic the model's own note turns out to be.
# ---------------------------------------------------------------------- #
def _build_explanation(snapshot: SensorSnapshot, scores: dict, model_note: str,
                        hyst_result: Optional[HysteresisResult], out_of_band: list) -> str:
    parts = []
    if model_note:
        parts.append(model_note.strip())

    parts.append(
        f"[Electricity: {snapshot.facility_electricity_w:.0f}W "
        f"({scores['peak_load_pct']}% of threshold) | "
        f"Avg zone temp: {scores['avg_zone_temp_c']}C | "
        f"Comfort score: {scores['comfort_score']}/100 | "
        f"Energy score: {scores['energy_score']}/100]"
    )

    if hyst_result is not None:
        if hyst_result.heating_blocked_reason:
            parts.append(f"[Heating hold: {hyst_result.heating_blocked_reason}]")
        if hyst_result.cooling_blocked_reason:
            parts.append(f"[Cooling hold: {hyst_result.cooling_blocked_reason}]")

    if out_of_band:
        parts.append(f"[WARNING: zones {out_of_band} outside comfort band before this action]")

    return " ".join(parts)


def _clamp(value: float) -> float:
    return max(MIN_SETPOINT_C, min(MAX_SETPOINT_C, value))


def _limit_rate_of_change(heat: float, cool: float, targets: ControlTargets) -> tuple:
    """Caps how far a setpoint can jump in one cycle, independent of the
    hysteresis filter (which cares about DIRECTION, not magnitude)."""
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
    """
    The main entry point Module 3 (orchestrator) calls each cycle.
    Always returns a valid, safe ControlAction — never raises, never
    passes through an unvalidated LLM value. Falls back to the last known
    good action (or a sane default) if the LLM call fails or the proposal
    is invalid.
    """
    global _last_valid_action

    _ensure_singletons(targets)
    _state.update(snapshot)

    scores = derived_metrics.compute_scores(
        snapshot, targets,
        previous_snapshot=_state.previous_snapshot,
        action_history=list(_state.action_history),
    )
    context = _state.get_context()

    system_prompt = build_system_prompt(targets)
    user_prompt = build_user_prompt(snapshot, targets, scores, context)

    try:
        result = ask_agent(system_prompt, user_prompt)
    except Exception as e:  # noqa: BLE001 — any LLM/network failure must not crash the sim
        action = _fallback(f"LLM call failed: {e}")
        _state.update_action(action)
        return action

    if result is None or result.get("tool") != "set_setpoints":
        action = _fallback("Model did not propose a setpoint change this cycle")
        _state.update_action(action)
        return action

    args = result["arguments"]
    try:
        heat = _clamp(float(args["heating_c"]))
        cool = _clamp(float(args["cooling_c"]))
    except (KeyError, TypeError, ValueError):
        action = _fallback("Model returned malformed setpoint arguments")
        _state.update_action(action)
        return action

    heat, cool = _limit_rate_of_change(heat, cool, targets)

    if heat >= cool:
        action = _fallback("Model proposed heating >= cooling setpoint, rejected")
        _state.update_action(action)
        return action

    # Hysteresis (requirement #5): block/dampen oscillation before this
    # ever reaches EnergyPlus.
    hyst_result = _hysteresis.filter(heat, cool)
    heat, cool = hyst_result.heating_c, hyst_result.cooling_c

    pmv_low, pmv_high = targets.pmv_comfort_band
    out_of_band = [z for z, v in snapshot.zone_pmv.items() if not (pmv_low <= v <= pmv_high)]

    note = _build_explanation(snapshot, scores, args.get("note", ""), hyst_result, out_of_band)

    action = ControlAction(heating_setpoint_c=heat, cooling_setpoint_c=cool, note=note)
    _last_valid_action = action
    _state.update_action(action)
    return action


def _fallback(reason: str) -> ControlAction:
    if _last_valid_action is not None:
        return ControlAction(
            heating_setpoint_c=_last_valid_action.heating_setpoint_c,
            cooling_setpoint_c=_last_valid_action.cooling_setpoint_c,
            note=f"FALLBACK (reused last action): {reason}",
        )
    # No prior action yet — safe, energy-neutral default.
    return ControlAction(heating_setpoint_c=21.0, cooling_setpoint_c=24.0,
                          note=f"FALLBACK (default): {reason}")


if __name__ == "__main__":
    # Standalone test — fakes a SensorSnapshot, no EnergyPlus needed.
    # Requires Ollama running locally (see llm_client.py) to see a real
    # decision; without it, this correctly falls back safely.
    fake_snapshot = SensorSnapshot(
        sim_time_hours=6.5,
        zone_temps={"CORE_ZN": 23.1},
        zone_pmv={"CORE_ZN": 0.2},
        outdoor_temp=5.0,
        facility_electricity_w=18500.0,
    )
    targets = ControlTargets()
    action = decide_action(fake_snapshot, targets)
    print("Decided action:", action)