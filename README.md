# Eco-Loop Building Agents

Autonomous, closed-loop smart-building control PoC for the Honeywell hackathon.
EnergyPlus is the physics simulation; an open-source LLM (via Ollama, exposed
through an MCP tool server) is the reasoning "brain"; a control loop wires the
two together so setpoint decisions flow back into the live simulation every
timestep.

## Repo layout

```
eco-loop-building-agents/
├── models/
│   ├── baseline.idf          # unmodified building model
│   ├── modified/             # runtime-generated variants, if any
│   └── weather/*.epw
├── src/
│   ├── energyplus/
│   │   ├── ep_wrapper.py     # MODULE 1 (this drop) — sim engine interface
│   │   ├── sensor_reader.py  # thin convenience layer over ep_wrapper
│   │   └── actuator.py       # setpoint validation/clamping helpers
│   ├── agent/
│   │   ├── llm_client.py     # talks to local Ollama model
│   │   ├── tools.py          # tool schemas the LLM can call
│   │   ├── mcp_server.py     # exposes tools.py over MCP
│   │   └── reasoning.py      # prompt templates, decision logic
│   ├── orchestrator/
│   │   ├── control_loop.py   # the actual closed loop: EP <-> agent
│   │   └── comms_bus.py      # queue/state glue used by both sides
│   ├── dashboard/
│   │   ├── app.py            # Streamlit savings dashboard
│   │   └── data_export.py    # baseline vs AI-run kWh/comfort export
│   └── utils/
│       ├── logger.py
│       └── config.py
├── data/
│   ├── baseline_run/         # EnergyPlus output from a no-AI baseline pass
│   └── ai_run/                # EnergyPlus output from the closed-loop pass
├── docs/
│   └── ARCHITECTURE.md       # system architecture deliverable
├── scripts/
│   ├── run_baseline.py       # runs EnergyPlus with no agent (control group)
│   └── run_ai_loop.py        # runs the full closed loop
├── tests/
└── requirements.txt
```

## How this maps to the evaluation criteria

| Criterion | Weight | Where it lives |
|---|---|---|
| System Integration | 30% | `src/orchestrator/control_loop.py`, `ep_wrapper.py` — must run an extended horizon without crashing |
| Energy Efficiency Realized | 25% | `scripts/run_baseline.py` vs `scripts/run_ai_loop.py`, compared in `dashboard/data_export.py` |
| Thermal Comfort & Constraints | 20% | PMV bounds enforced in `agent/reasoning.py` before any setpoint is sent |
| Agentic Autonomy & Code Elegance | 15% | `agent/tools.py` + `agent/mcp_server.py` — LLM calls tools, not hardcoded rules |
| Presentation & Documentation | 10% | `docs/ARCHITECTURE.md`, dashboard, demo video |

## Build order

1. **`src/energyplus/ep_wrapper.py`** ✅ (this module) — gets live sensor data
   out of EnergyPlus and setpoints back in, via the native Python API's
   timestep callbacks (not eppy — eppy can't do live injection).
2. `src/agent/tools.py` + `mcp_server.py` — wrap the wrapper's
   `get_snapshot()` / `send_action()` as MCP tools the LLM can call.
3. `src/agent/llm_client.py` + `reasoning.py` — prompt the local LLM with
   the snapshot, targets, and PMV comfort band; parse its tool call back
   into a `ControlAction`.
4. `src/orchestrator/control_loop.py` — the actual while-loop tying steps
   2–3 to the wrapper, with error handling so a bad LLM response never
   crashes the sim.
5. `scripts/run_baseline.py` and `run_ai_loop.py` — produce the two runs
   the dashboard compares.
6. `src/dashboard/` — kWh and comfort comparison, exported as the
   "Quantitative Savings Dashboard" deliverable.

## Setup notes

- Install EnergyPlus locally (already done per your message) and add its
  install directory to `PYTHONPATH` so `import pyenergyplus` resolves —
  it ships with EnergyPlus, it isn't a pip package.
- Install [Ollama](https://ollama.com) and pull a model: `ollama pull llama3.1`
  (or `mistral`, `qwen2.5`).
- `pip install -r requirements.txt`
- Your baseline.idf needs two `Schedule:Constant` objects named
  `SETPOINT_HEAT` and `SETPOINT_COOL` wired into your zone thermostat /
  setpoint manager — these are what `ep_wrapper.py` overrides live via EMS
  actuators. See `docs/ARCHITECTURE.md` for the exact object snippet.
