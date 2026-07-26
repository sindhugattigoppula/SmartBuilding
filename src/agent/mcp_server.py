"""
mcp_server.py
Exposes tools.py over the Model Context Protocol (FastMCP).

Exposes all 7 building management agent tools:
  - read_building_state
  - get_energy_metrics
  - get_weather
  - get_previous_actions
  - calculate_comfort
  - update_setpoints
  - apply_hvac_control
"""

from mcp.server.fastmcp import FastMCP
from src.agent import tools as building_tools

mcp = FastMCP("smart-building-agent")


@mcp.tool()
def read_building_state() -> dict:
    """Get the latest live sensor telemetry from the building (temps, RH, occupancy, PMV, PPD)."""
    return building_tools.read_building_state()


@mcp.tool()
def get_energy_metrics() -> dict:
    """Get current facility electrical demand, HVAC component breakdown, cost, and carbon emissions."""
    return building_tools.get_energy_metrics()


@mcp.tool()
def get_weather() -> dict:
    """Get outdoor drybulb temperature and outdoor relative humidity."""
    return building_tools.get_weather()


@mcp.tool()
def get_previous_actions() -> dict:
    """Get rolling history of recent setpoint actions and outcome evaluations."""
    return building_tools.get_previous_actions()


@mcp.tool()
def calculate_comfort(zone_temp_c: float, relative_humidity_pct: float = 50.0) -> dict:
    """Calculate ISO 7730 Fanger PMV and PPD score for proposed temperature and humidity."""
    return building_tools.calculate_comfort(zone_temp_c, relative_humidity_pct)


@mcp.tool()
def update_setpoints(heating_c: float, cooling_c: float, note: str = "") -> dict:
    """Validate setpoint adjustments against safety clamps and deadband constraints."""
    return building_tools.update_setpoints(heating_c, cooling_c, note)


@mcp.tool()
def apply_hvac_control(heating_c: float, cooling_c: float, note: str = "") -> dict:
    """Apply validated setpoint action to EnergyPlus actuators."""
    return building_tools.apply_hvac_control(heating_c, cooling_c, note)


if __name__ == "__main__":
    mcp.run()
