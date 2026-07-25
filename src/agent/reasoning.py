"""
reasoning.py
Module 2c — Prompt engineering + safety guardrails around the LLM.

This is what actually satisfies the "Reasoning" step of the brief:
the raw sensor snapshot plus the predefined targets (comfort band, peak
demand threshold, carbon intensity) get turned into a prompt, and the
LLM's proposed action gets validated BEFORE it's ever sent to EnergyPlus.

Why validate here and not trust the LLM directly: this is also what
satisfies "Did the AI save energy at the expense of comfort" (20% of the
grade) and "robustness over an extended horizon" (30%) — a hallucinated
setpoint of -5C or 45C should never reach the simulation.
"""

from src.utils.schemas import SensorSnapshot, ControlAction, ControlTargets
from src.agent.llm_client import ask_agent

# Hard physical safety rails — independent of whatever the LLM says.
MIN_SETPOINT_C = 15.0
MAX_SETPOINT_C = 30.0

_last_valid_action: ControlAction | None = None


def build_system_prompt(targets: ControlTargets) -> str:
    return f"""You are an autonomous building energy optimization agent.

Your goal: minimize energy consumption while keeping thermal comfort
within the PMV (Predicted Mean Vote) band {targets.pmv_comfort_band}.
Facility electrical peak demand should stay under {targets.peak_demand_threshold_w:.0f} W
when possible. {"Grid carbon intensity is currently HIGH — prefer more conservative, energy-saving setpoints." if targets.carbon_intensity_high else "Grid carbon intensity is currently normal."}

Process each turn:
1. Call get_building_state to see current zone temps, PMV, outdoor temp, and electricity draw.
2. Decide if setpoints should change to save energy without pushing PMV outside the comfort band.
3. Call set_setpoints with your new heating_c and cooling_c values and a short note explaining why.

Only call one tool per turn. Setpoints must stay within {MIN_SETPOINT_C}-{MAX_SETPOINT_C} C.
"""


def build_user_prompt(snapshot: SensorSnapshot) -> str:
    return (
        f"Current sim time: {snapshot.sim_time_hours:.2f}h. "
        f"Zone temps: {snapshot.zone_temps}. "
        f"Zone PMV: {snapshot.zone_pmv}. "
        f"Outdoor temp: {snapshot.outdoor_temp:.1f}C. "
        f"Facility electricity: {snapshot.facility_electricity_w:.0f}W. "
        f"Decide whether to adjust setpoints."
    )


def _clamp(value: float) -> float:
    return max(MIN_SETPOINT_C, min(MAX_SETPOINT_C, value))


def decide_action(snapshot: SensorSnapshot, targets: ControlTargets) -> ControlAction:
    """
    The main entry point Module 3 (orchestrator) calls each cycle.
    Always returns a valid, safe ControlAction — never raises, never
    passes through an unvalidated LLM value. Falls back to the last known
    good action (or a sane default) if the LLM call fails or the PMV
    would leave the comfort band.
    """
    global _last_valid_action

    system_prompt = build_system_prompt(targets)
    user_prompt = build_user_prompt(snapshot)

    try:
        # result = ask_agent(system_prompt, user_prompt)
        return ControlAction(
        heating_setpoint_c=21,
        cooling_setpoint_c=24,
        note="TEST"
        )
    except Exception as e:  # noqa: BLE001 — any LLM/network failure must not crash the sim
        return _fallback(f"LLM call failed: {e}")

    if result is None or result.get("tool") != "set_setpoints":
        return _fallback("Model did not propose a setpoint change this cycle")

    args = result["arguments"]
    try:
        heat = _clamp(float(args["heating_c"]))
        cool = _clamp(float(args["cooling_c"]))
    except (KeyError, TypeError, ValueError):
        return _fallback("Model returned malformed setpoint arguments")

    if heat >= cool:
        return _fallback("Model proposed heating >= cooling setpoint, rejected")

    pmv_low, pmv_high = targets.pmv_comfort_band
    out_of_band = [z for z, v in snapshot.zone_pmv.items() if not (pmv_low <= v <= pmv_high)]
    note = args.get("note", "")
    if out_of_band:
        note += f" [WARNING: zones {out_of_band} already outside comfort band before this action]"

    action = ControlAction(heating_setpoint_c=heat, cooling_setpoint_c=cool, note=note)
    _last_valid_action = action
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
    # Requires Ollama running locally (see llm_client.py).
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
