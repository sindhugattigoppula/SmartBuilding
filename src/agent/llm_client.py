"""
llm_client.py
Module 2b — Talks to the local open-source LLM (via Ollama).

Install & run Ollama separately (https://ollama.com), then:
    ollama pull llama3.1        (or mistral, qwen2.5 — any tool-calling model)
    ollama serve                (usually starts automatically)

This file has ONE job: given a prompt and the available tools, return the
model's tool call as a plain dict. It does not know anything about
EnergyPlus or comfort targets — that logic lives in reasoning.py.
"""

import json
try:
    import ollama
    HAS_OLLAMA = True
except ImportError:
    ollama = None
    HAS_OLLAMA = False

from src.agent.tools import TOOL_SCHEMAS

DEFAULT_MODEL = "qwen2.5:7b"


def ask_agent(system_prompt: str, user_prompt: str, model: str = DEFAULT_MODEL) -> dict | None:
    """
    Sends a prompt to the local LLM with tool definitions attached.
    Returns {"tool": <name>, "arguments": {...}} if the model chose to
    call a tool, or None if it didn't (treat that as "no action").
    """
    if not HAS_OLLAMA or ollama is None:
        raise RuntimeError("ollama package is not installed in current Python environment.")

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        tools=TOOL_SCHEMAS,
    )

    print("\n================== RAW RESPONSE ==================")
    print(response)
    print("==================================================\n")

    message = response.get("message", {})
    tool_calls = message.get("tool_calls") or []

    if not tool_calls:
        return None

    # Only the first tool call is used per reasoning cycle — keeps the
    # loop simple and auditable (one decision per timestep window).
    call = tool_calls[0]
    fn = call.get("function", {})
    name = fn.get("name")
    raw_args = fn.get("arguments")

    # Ollama sometimes returns arguments as a dict already, sometimes as
    # a JSON string — normalize both.
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            args = {}
    else:
        args = raw_args or {}

    return {"tool": name, "arguments": args}


if __name__ == "__main__":
    # Standalone smoke test — no EnergyPlus, no orchestrator needed.
    # Just confirms Ollama is running and the model can produce a tool call.
    result = ask_agent(
        system_prompt=(
            "You are a building energy control agent. You have two tools: "
            "get_building_state and set_setpoints. When asked to check the "
            "building, call get_building_state."
        ),
        user_prompt="Check the current state of the building.",
    )
    print("Model response:", result)
