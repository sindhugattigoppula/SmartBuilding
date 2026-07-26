"""
schemas.py
Shared data shapes passed between EnergyPlus, the agent, and the BMS dashboard.

Kept dependency-free (no pyenergyplus import here) so that the agent and
derived metrics can be developed and tested independently.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, List


@dataclass
class SensorSnapshot:
    """One timestep's worth of comprehensive building state, handed to the agent and dashboard."""
    sim_time_hours: float
    zone_temps: Dict[str, float]            # {zone_name: deg C}
    zone_pmv: Dict[str, float]              # {zone_name: PMV index, -3..+3}
    zone_ppd: Dict[str, float] = field(default_factory=dict)         # {zone_name: PPD %, 5..99%}
    zone_rh: Dict[str, float] = field(default_factory=dict)          # {zone_name: Relative Humidity %}
    zone_occupancy: Dict[str, float] = field(default_factory=dict)   # {zone_name: Occupant count}
    outdoor_temp: float = 20.0              # deg C
    outdoor_rh: float = 50.0                # Relative Humidity %
    facility_electricity_w: float = 0.0     # Total electricity demand (W)
    heating_power_w: float = 0.0            # Heating demand (W)
    cooling_power_w: float = 0.0            # Cooling demand (W)
    fan_power_w: float = 0.0                # Fan power demand (W)
    operating_cost_usd: float = 0.0         # Operating cost ($)
    carbon_emissions_kg: float = 0.0        # Carbon emissions (kg CO2)
    warnings: List[str] = field(default_factory=list)


@dataclass
class ControlAction:
    """One decision from the agent, applied on the next timestep."""
    heating_setpoint_c: Optional[float] = None
    cooling_setpoint_c: Optional[float] = None
    note: str = ""
    tool_calls: List[dict] = field(default_factory=list)
    confidence: float = 1.0


@dataclass
class ControlTargets:
    """The goals the LLM is optimizing against."""
    pmv_comfort_band: tuple = (-0.5, 0.5)     # ASHRAE-55 acceptable PMV range
    max_ppd_threshold: float = 10.0            # Max acceptable PPD %
    peak_demand_threshold_w: float = 20000.0   # Peak electrical demand limit (W)
    electricity_cost_per_kwh: float = 0.15     # Cost $/kWh
    carbon_intensity_kg_per_kwh: float = 0.417 # Grid carbon intensity kg CO2/kWh
    carbon_intensity_high: bool = False        # Flip based on grid signal

    comfort_weight: float = 0.6                # Weight of comfort in building_health_score
    energy_weight: float = 0.4                 # Weight of energy in building_health_score
    max_setpoint_change_c: float = 2.0         # Max setpoint jump per cycle
    history_length: int = 20                   # Rolling history size
    hysteresis_c: float = 0.5                  # Min setpoint change before actuation
    oscillation_lock_cycles: int = 3           # Cycles before direction reversal allowed
    prediction_horizon_cycles: int = 3         # Lookahead horizon
