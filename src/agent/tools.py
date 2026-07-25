"""
tools.py
Module 2a — The tools the LLM is allowed to call.

This is deliberately small: two tools only. The LLM does NOT get direct
access to EnergyPlus. It can only call these two functions, which is what
"agentic tool-calling" means in the brief — the model reasons, then invokes
a tool, it doesn't touch the simulation directly.

_wrapper is set once, at startup, by whatever process owns the running
EnergyPlusWrapper (the orchestrator, in Module 3). Until that's wired up,
these functions raise a clear error rather than silently doing nothing —
that makes it obvious during testing whether Module 2 is wired to Module 1
yet or not.
"""

from src.utils.schemas import ControlAction

_wrapper = None  # bound later by orchestrator.control_loop.bind(wrapper)


def bind_wrapper(wrapper):
    """Called once by the orchestrator once EnergyPlus is running."""
    global _wrapper
    _wrapper = wrapper


def get_building_state() -> dict:
    """
    Tool: get_building_state
    Returns the latest sensor snapshot from EnergyPlus as a plain dict
    (LLM tool outputs must be JSON-serializable, not dataclasses).
    """
    if _wrapper is None:
        raise RuntimeError(
            "tools.py is not bound to a running EnergyPlusWrapper yet. "
            "Call tools.bind_wrapper(wrapper) from the orchestrator first."
        )
    snapshot = _wrapper.get_snapshot(block=True, timeout=10)
    if snapshot is None:
        return {"error": "no data available yet"}
    return {
        "sim_time_hours": snapshot.sim_time_hours,
        "zone_temps_c": snapshot.zone_temps,
        "zone_pmv": snapshot.zone_pmv,
        "outdoor_temp_c": snapshot.outdoor_temp,
        "facility_electricity_w": snapshot.facility_electricity_w,
    }


def set_setpoints(heating_c: float, cooling_c: float, note: str = "") -> dict:
    """
    Tool: set_setpoints
    Sends a new heating/cooling setpoint pair back into EnergyPlus.
    This is the "Forward Injection" step — it does not return simulation
    output, it confirms the action was queued.
    """
    if _wrapper is None:
        raise RuntimeError(
            "tools.py is not bound to a running EnergyPlusWrapper yet."
        )
    action = ControlAction(
        heating_setpoint_c=heating_c,
        cooling_setpoint_c=cooling_c,
        note=note,
    )
    _wrapper.send_action(action)
    return {"status": "queued", "heating_c": heating_c, "cooling_c": cooling_c}


# Tool schemas in the format Ollama / OpenAI-style function calling expects.
# llm_client.py hands this list to the model so it knows what it can call.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_building_state",
            "description": (
                "Get the latest live sensor readings from the building: "
                "zone temperatures, PMV thermal comfort index, outdoor "
                "temperature, and current facility electricity draw."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_setpoints",
            "description": (
                "Set new heating and cooling setpoints for the building. "
                "Call this after reasoning about the current state to push "
                "an energy-saving adjustment while keeping PMV within the "
                "comfort band."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "heating_c": {"type": "number", "description": "Heating setpoint, deg C"},
                    "cooling_c": {"type": "number", "description": "Cooling setpoint, deg C"},
                    "note": {"type": "string", "description": "One-line reason for this action"},
                },
                "required": ["heating_c", "cooling_c"],
            },
        },
    },
]
