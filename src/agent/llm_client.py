"""
llm_client.py
Module 2b — Local LLM MCP Function Calling Interface.

Executes multi-turn tool execution calls with the local Ollama LLM instance.
If the LLM calls an inspection tool (e.g. read_building_state, get_energy_metrics),
the tool is executed locally and the result is fed back into the conversation
until a setpoint control tool (apply_hvac_control) is returned.
"""

import json
try:
    import ollama
    HAS_OLLAMA = True
except ImportError:
    ollama = None
    HAS_OLLAMA = False

from src.agent.tools import TOOL_SCHEMAS
from src.agent import tools as agent_tools

DEFAULT_MODEL = "qwen2.5:7b"


def ask_agent(system_prompt: str, user_prompt: str, model: str = DEFAULT_MODEL) -> dict | None:
    """
    Sends a prompt to the local LLM with MCP tool definitions attached.
    Executes inspection tools in a multi-turn loop until a setpoint decision is made.
    """
    if not HAS_OLLAMA or ollama is None:
        raise RuntimeError("ollama package is not installed in current Python environment.")

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    for turn in range(5):
        try:
            response = ollama.chat(
                model=model,
                messages=messages,
                tools=TOOL_SCHEMAS,
            )
        except Exception as e:
            print(f"Ollama chat error: {e}")
            return None

        message = response.get("message", {})
        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            return None

        call = tool_calls[0]
        fn = call.get("function", {})
        name = fn.get("name")
        raw_args = fn.get("arguments")

        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
        else:
            args = raw_args or {}

        # If model outputs setpoint control tool, return immediately
        if name in ["apply_hvac_control", "update_setpoints", "set_setpoints"]:
            return {"tool": name, "arguments": args}

        # Otherwise execute inspection tool locally and return output to model
        tool_func = getattr(agent_tools, name, None)
        if callable(tool_func):
            try:
                tool_output = tool_func(**args)
            except Exception as e:
                tool_output = {"status": "error", "message": str(e)}
        else:
            tool_output = {"status": "error", "message": f"Unknown tool {name}"}

        messages.append(message)
        messages.append({"role": "tool", "content": json.dumps(tool_output), "name": name})

    return None


if __name__ == "__main__":
    result = ask_agent(
        system_prompt=(
            "You are a building energy control agent. You have two tools: "
            "read_building_state and apply_hvac_control. Call apply_hvac_control with heating_c and cooling_c."
        ),
        user_prompt="Decide optimal setpoints for the building.",
    )
    print("Model response:", result)
