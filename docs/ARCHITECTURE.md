# System Architecture — Eco-Loop Building Agents

> Living document. Fill in each section as the corresponding module lands.
> This is Deliverable #4 (System Architecture Document) — keep it short,
> concrete, and diagram-first.

## 1. High-level flow

```
 ┌─────────────┐   snapshot (dict)   ┌───────────────┐
 │ EnergyPlus  │ ──────────────────► │  MCP Tool      │
 │ (pyenergyplus │                    │  Server        │
 │  callbacks)  │ ◄────────────────── │ (agent/tools)  │
 └─────────────┘   ControlAction     └───────┬────────┘
                                              │ tool schema
                                              ▼
                                     ┌────────────────┐
                                     │ Local OSS LLM   │
                                     │ (Ollama)        │
                                     │ reasoning.py    │
                                     └────────────────┘
```

- **Feedback (EnergyPlus → AI):** `ep_wrapper.py` reads zone temps, PMV,
  outdoor temp, and facility electricity every zone timestep and pushes a
  `SensorSnapshot` onto a queue.
- **Reasoning:** the orchestrator pulls the snapshot, feeds it plus the
  target comfort band / peak-demand threshold into the LLM through an MCP
  tool call. The LLM returns a structured `ControlAction`.
- **Control Actions / Forward Injection:** the orchestrator hands the
  `ControlAction` back to `ep_wrapper.py`, which writes it to EMS actuators
  (`Schedule:Constant` objects) at `begin_timestep_before_predictor`, so it
  takes effect the very next timestep — no restart, no idf edit-and-rerun.

## 2. Required idf additions

Add these to `models/baseline.idf` (or wherever your zone thermostat
schedules are defined) so the wrapper has something EMS-actuatable to
write to:

```
Schedule:Constant,
    SETPOINT_HEAT,           !- Name
    Temperature,             !- Schedule Type Limits Name
    21.0;                    !- Hourly Value (initial default)

Schedule:Constant,
    SETPOINT_COOL,
    Temperature,
    24.0;
```

Point your `ThermostatSetpoint:DualSetpoint` (or equivalent) heating/
cooling schedule fields at `SETPOINT_HEAT` / `SETPOINT_COOL` instead of a
static `Schedule:Compact`.

## 3. Tool-calling architecture

*(to fill in once `agent/tools.py` lands)*

## 4. Prompt engineering strategy

*(to fill in once `agent/reasoning.py` lands — targets: occupancy comfort,
peak demand thresholds, local grid carbon intensity)*

## 5. Handling latency & long simulation logs

*(to fill in once `orchestrator/control_loop.py` lands — plan: batch
several timesteps per LLM call rather than calling per-timestep, and
truncate/summarize EnergyPlus .err log tails before passing to the LLM)*

## 6. Failure handling

*(plan: if the LLM call times out or returns an unparseable action, the
loop falls back to the last valid `ControlAction` rather than crashing
the simulation — this directly serves the "robustness over extended
horizon" criterion)*
