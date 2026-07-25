"""
schemas.py
Shared data shapes passed between EnergyPlus and the agent.

Kept deliberately dependency-free (no pyenergyplus import here) so that
Module 2 (the agent) can be developed and tested on its own, without
EnergyPlus installed or running. ep_wrapper.py imports FROM this file.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SensorSnapshot:
    """One timestep's worth of building state, handed to the agent."""
    sim_time_hours: float
    zone_temps: dict            # {zone_name: deg C}
    zone_pmv: dict               # {zone_name: PMV index, -3..+3}
    outdoor_temp: float          # deg C
    facility_electricity_w: float
    warnings: list = field(default_factory=list)


@dataclass
class ControlAction:
    """One decision from the agent, applied on the next timestep."""
    heating_setpoint_c: Optional[float] = None
    cooling_setpoint_c: Optional[float] = None
    note: str = ""


@dataclass
class ControlTargets:
    """The goals the LLM is optimizing against — 'predefined targets'
    from the Reasoning requirement in the brief."""
    pmv_comfort_band: tuple = (-0.5, 0.5)     # ASHRAE-55 acceptable range
    peak_demand_threshold_w: float = 20000.0
    carbon_intensity_high: bool = False        # flip based on grid signal
