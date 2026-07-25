"""
mcp_server.py
Module 2d — Exposes tools.py over the Model Context Protocol.

This satisfies the brief's explicit requirement: "Implement an MCP Server
or custom agentic tools." tools.py + llm_client.py above already give you
a working custom agentic tool-calling setup (sufficient on its own).
This file additionally wraps the same two tools as a real MCP server, so
you can point any MCP-compatible client at your building (including
Claude Desktop, for a live demo) — this is the more impressive version
for the "Agentic Autonomy" scoring criterion, but it's optional if you're
short on time; reasoning.py works without it.

Run standalone to test:
    python -m src.agent.mcp_server
Then connect an MCP client (or MCP inspector: `npx @modelcontextprotocol/inspector`)
to see the two tools listed and callable.
"""

from mcp.server.fastmcp import FastMCP
from src.agent import tools as building_tools

mcp = FastMCP("eco-loop-building-agent")


@mcp.tool()
def get_building_state() -> dict:
    """Get the latest live sensor readings from the building."""
    return building_tools.get_building_state()


@mcp.tool()
def set_setpoints(heating_c: float, cooling_c: float, note: str = "") -> dict:
    """Set new heating/cooling setpoints for the building."""
    return building_tools.set_setpoints(heating_c, cooling_c, note)


if __name__ == "__main__":
    # NOTE: bind_wrapper() must be called (by the orchestrator, once
    # EnergyPlus is running) before these tools will return real data.
    # Running this file alone lets you confirm the MCP server itself
    # starts and lists tools correctly, independent of EnergyPlus.
    mcp.run()
