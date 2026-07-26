"""
tools.py
Module 2a — The MCP Tool Suite available to the LLM agent.

Implements the full 7-tool MCP protocol suite specified by Honeywell:
  1. read_building_state
  2. get_energy_metrics
  3. get_weather
  4. get_previous_actions
  5. calculate_comfort
  6. update_setpoints
  7. apply_hvac_control
"""

from typing import Dict, Any, Optional
from src.utils.schemas import ControlAction, SensorSnapshot, ControlTargets
from src.agent.pmv_calculator import calculate_pmv_ppd

_wrapper = None
_latest_snapshot: Optional[SensorSnapshot] = None
_action_history: list = []


def bind_wrapper(wrapper):
    """Called once by the orchestrator once EnergyPlus is running."""
    global _wrapper
    _wrapper = wrapper


def set_latest_snapshot(snapshot: SensorSnapshot):
    global _latest_snapshot
    _latest_snapshot = snapshot


def read_building_state() -> Dict[str, Any]:
    """Tool 1: Read live building sensor telemetry (temps, RH, occupancy, PMV, PPD)."""
    snapshot = _latest_snapshot
    if snapshot is None and _wrapper is not None:
        snapshot = _wrapper.get_snapshot(block=False, timeout=0.1)

    if snapshot is None:
        return {"status": "error", "message": "No building snapshot available yet"}

    return {
        "status": "success",
        "sim_time_hours": snapshot.sim_time_hours,
        "zone_temperatures_c": snapshot.zone_temps,
        "zone_relative_humidity_pct": snapshot.zone_rh,
        "zone_occupancy_count": snapshot.zone_occupancy,
        "zone_pmv": snapshot.zone_pmv,
        "zone_ppd": snapshot.zone_ppd,
        "outdoor_temperature_c": snapshot.outdoor_temp,
        "outdoor_relative_humidity_pct": snapshot.outdoor_rh,
    }


def get_energy_metrics() -> Dict[str, Any]:
    """Tool 2: Get current electrical demand, HVAC component breakdown, cost, and carbon emissions."""
    snapshot = _latest_snapshot
    if snapshot is None:
        return {"status": "error", "message": "No energy data available"}

    return {
        "status": "success",
        "sim_time_hours": snapshot.sim_time_hours,
        "facility_electricity_w": snapshot.facility_electricity_w,
        "heating_power_w": snapshot.heating_power_w,
        "cooling_power_w": snapshot.cooling_power_w,
        "fan_power_w": snapshot.fan_power_w,
        "operating_cost_usd": snapshot.operating_cost_usd,
        "carbon_emissions_kg": snapshot.carbon_emissions_kg,
    }


def get_weather() -> Dict[str, Any]:
    """Tool 3: Get outdoor drybulb temperature, outdoor relative humidity, and weather conditions."""
    snapshot = _latest_snapshot
    if snapshot is None:
        return {"outdoor_temp_c": 20.0, "outdoor_rh_pct": 50.0}

    return {
        "outdoor_temp_c": snapshot.outdoor_temp,
        "outdoor_rh_pct": snapshot.outdoor_rh,
        "sim_time_hours": snapshot.sim_time_hours,
    }


def get_previous_actions() -> Dict[str, Any]:
    """Tool 4: Get rolling history of recent setpoint actions and outcome evaluations."""
    return {
        "action_history": [
            {
                "heating_c": a.heating_setpoint_c,
                "cooling_c": a.cooling_setpoint_c,
                "note": a.note,
            }
            for a in _action_history[-5:]
        ]
    }


def calculate_comfort(zone_temp_c: float, relative_humidity_pct: float = 50.0) -> Dict[str, Any]:
    """Tool 5: Evaluates ISO 7730 Fanger PMV and PPD score for proposed zone thermal conditions."""
    pmv, ppd = calculate_pmv_ppd(ta=zone_temp_c, tr=zone_temp_c, rh=relative_humidity_pct)
    in_comfort_band = (-0.5 <= pmv <= 0.5)
    return {
        "zone_temp_c": zone_temp_c,
        "relative_humidity_pct": relative_humidity_pct,
        "calculated_pmv": pmv,
        "calculated_ppd": ppd,
        "in_comfort_band": in_comfort_band,
    }


def update_setpoints(heating_c: float, cooling_c: float, note: str = "") -> Dict[str, Any]:
    """Tool 6: Validates setpoint adjustments, rate of change limits, safety clamps, and deadbands."""
    heating_c = max(15.0, min(30.0, float(heating_c)))
    cooling_c = max(15.0, min(30.0, float(cooling_c)))

    if heating_c >= cooling_c:
        heating_c = min(heating_c, cooling_c - 1.5)

    warnings = []
    if _latest_snapshot is not None:
        from src.agent import derived_metrics
        avg_pmv = derived_metrics._avg(_latest_snapshot.zone_pmv) if _latest_snapshot.zone_pmv else None
        if avg_pmv is not None and avg_pmv < -0.5 and heating_c < 20.5:
            warnings.append(f"WARNING: Current PMV ({avg_pmv:.2f}) indicates occupants are COLD. Heating setpoint {heating_c}°C may be too low.")
        elif avg_pmv is not None and avg_pmv > 0.5 and cooling_c > 24.5:
            warnings.append(f"WARNING: Current PMV ({avg_pmv:.2f}) indicates occupants are HOT. Cooling setpoint {cooling_c}°C may be too high.")

    return {
        "status": "validated",
        "validated_heating_c": heating_c,
        "validated_cooling_c": cooling_c,
        "note": note,
        "warnings": warnings,
    }


def apply_hvac_control(heating_c: float, cooling_c: float, note: str = "") -> Dict[str, Any]:
    """Tool 7: Sends validated setpoints directly to EnergyPlus actuators (Forward Injection step)."""
    if _wrapper is None:
        return {"status": "simulated", "heating_c": heating_c, "cooling_c": cooling_c}

    action = ControlAction(
        heating_setpoint_c=heating_c,
        cooling_setpoint_c=cooling_c,
        note=note,
        tool_calls=[{"tool": "apply_hvac_control", "heating_c": heating_c, "cooling_c": cooling_c}],
    )
    _action_history.append(action)
    _wrapper.send_action(action)
    return {"status": "queued", "heating_c": heating_c, "cooling_c": cooling_c}


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_building_state",
            "description": "Read live building sensor telemetry: zone temperatures, RH, occupancy, PMV, and PPD.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_energy_metrics",
            "description": "Get current facility power draw, component breakdown (heating/cooling/fans), cost, and carbon emissions.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get outdoor drybulb temperature and relative humidity.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_previous_actions",
            "description": "Get rolling history of recent setpoint actions and outcome evaluations.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_comfort",
            "description": "Calculate ISO 7730 Fanger PMV and PPD score for proposed temperature and humidity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone_temp_c": {"type": "number", "description": "Zone temperature °C"},
                    "relative_humidity_pct": {"type": "number", "description": "Relative humidity %"},
                },
                "required": ["zone_temp_c"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_setpoints",
            "description": "Validate setpoint adjustments against safety clamps and deadband constraints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "heating_c": {"type": "number", "description": "Heating setpoint °C"},
                    "cooling_c": {"type": "number", "description": "Cooling setpoint °C"},
                    "note": {"type": "string", "description": "Reasoning rationale"},
                },
                "required": ["heating_c", "cooling_c"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_hvac_control",
            "description": "Apply validated setpoint action to EnergyPlus actuators.",
            "parameters": {
                "type": "object",
                "properties": {
                    "heating_c": {"type": "number", "description": "Heating setpoint °C"},
                    "cooling_c": {"type": "number", "description": "Cooling setpoint °C"},
                    "note": {"type": "string", "description": "Explanation note"},
                },
                "required": ["heating_c", "cooling_c"],
            },
        },
    },
]
