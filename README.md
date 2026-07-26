# Smart Building Agents

Autonomous, closed-loop smart-building control PoC for the Honeywell hackathon.
EnergyPlus is the physics simulation; an open-source LLM (Qwen, via Ollama,
exposed through an MCP tool server) is the reasoning "brain"; a control loop
wires the two together so setpoint decisions flow back into the live
simulation every timestep.

**This project is idf-agnostic.** Point `RunConfig.idf_path` at any building
model and everything else — zone discovery, sensing, actuation, logging,
dashboard — adapts automatically. No idf editing, no hardcoded zone lists.
See "How the idf-agnostic design works" below.

## Repo layout

```
smart-building-agents/
├── models/
│   ├── modified/*.idf        # any building model — swap freely
│   └── weather/*.epw
├── src/
│   ├── energyplus/
│   │   ├── idf_introspect.py # reads any idf, discovers zones + capabilities
│   │   └── ep_wrapper.py     # MODULE 1 — sim engine interface, idf-agnostic
│   ├── agent/
│   │   ├── llm_client.py     # talks to local Ollama model (default: Qwen)
│   │   ├── tools.py          # tool schemas the LLM can call
│   │   ├── mcp_server.py     # exposes tools.py over MCP
│   │   └── reasoning.py      # prompt templates, decision logic, safety clamps
│   ├── orchestrator/
│   │   ├── control_loop.py   # the actual closed loop: EP <-> agent
│   │   └── comms_bus.py      # CSV logging, per-zone JSON columns
│   ├── dashboard/
│   │   ├── app.py            # Smart Building live dashboard (Streamlit)
│   │   └── data_export.py    # baseline vs AI-run kWh/comfort export
│   └── utils/
│       ├── logger.py
│       ├── config.py         # <- change idf_path here to swap buildings
│       └── schemas.py
├── data/
│   ├── baseline_run/         # EnergyPlus output from a no-AI baseline pass
│   └── ai_run/                # EnergyPlus output from the closed-loop pass
├── docs/
│   └── ARCHITECTURE.md       # system architecture deliverable
├── scripts/
│   ├── run_baseline.py       # runs EnergyPlus with no agent (control group)
│   ├── run_ai_loop.py        # runs the full closed loop
│   └── patch_idf.py          # legacy — no longer required (see below)
├── tests/
└── requirements.txt
```

## How the idf-agnostic design works

Earlier versions of this project required a custom `SETPOINT_HEAT` /
`SETPOINT_COOL` schedule hand-added to every building model, plus a
hardcoded zone name list — meaning a new building meant editing the idf.
That's gone now:

1. **`idf_introspect.py`** reads any `.idf` as plain text and discovers
   every zone name, which zones are occupied, and whether the building
   even uses the FANGER thermal comfort model (some don't — PMV is
   skipped gracefully rather than reporting fake zeros).
2. **`ep_wrapper.py`** actuates setpoints using EnergyPlus's built-in
   `Zone Temperature Control` actuator (`Heating Setpoint` / `Cooling
   Setpoint`), which is automatically available on any zone with a normal
   thermostat — no custom schedule objects needed.
3. Sensor variables (zone temperature, PMV) are requested programmatically
   via `request_variable()` before the run starts, so it doesn't matter
   whether the idf's own `Output:Variable` statements happen to include
   them.

**To point this at a different building:** edit two lines in
`src/utils/config.py` (`idf_path`, `epw_path`). Nothing else changes.

## How this maps to the evaluation criteria

| Criterion | Weight | Where it lives |
|---|---|---|
| System Integration | 30% | `orchestrator/control_loop.py`, `ep_wrapper.py` — must run an extended horizon without crashing, on any idf |
| Energy Efficiency Realized | 25% | `scripts/run_baseline.py` vs `run_ai_loop.py`, compared in `dashboard/data_export.py` |
| Thermal Comfort & Constraints | 20% | PMV bounds enforced in `agent/reasoning.py` before any setpoint is sent |
| Agentic Autonomy & Code Elegance | 15% | `agent/tools.py` + `agent/mcp_server.py` — LLM calls tools, not hardcoded rules |
| Presentation & Documentation | 10% | `docs/ARCHITECTURE.md`, live dashboard, demo video |

## Setup

1. Install EnergyPlus locally and add its install directory to `PYTHONPATH`
   so `import pyenergyplus` resolves — it ships with EnergyPlus, it isn't
   a pip package (`ep_wrapper.py` already does this automatically if
   installed at the default Windows path; edit the `sys.path.insert` line
   there if yours differs).
2. Install [Ollama](https://ollama.com) and pull the model:
   ```
   ollama pull qwen2.5
   ```
3. `pip install -r requirements.txt`
4. Point `src/utils/config.py` at your building (`idf_path`, `epw_path`).
   No other configuration needed — zones are auto-discovered.

## Running it

```
set PYTHONPATH=%PYTHONPATH%;.
python scripts/run_baseline.py
python scripts/run_ai_loop.py
streamlit run src/dashboard/app.py
```

Turn on **Live simulation mode** in the dashboard sidebar while
`run_ai_loop.py` is still running to watch the charts grow in real time.
