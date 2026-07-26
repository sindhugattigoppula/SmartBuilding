# Eco-Loop Building Agents — System Architecture Document

> **Project:** Honeywell Eco-Loop ThermoLLM Building Management System (BMS)
> **Reference paper:** arXiv:2606.22911 — *ThermoLLM: Thermodynamics-Aware HVAC Control*
> **Stack:** Python · EnergyPlus Python API · Ollama (Qwen 2.5 7B) · Streamlit · MCP Tool Protocol

---

## 1. High-Level Architecture Overview

The system is a **closed-loop agentic control framework** that continuously reads sensor telemetry from an EnergyPlus building simulation, reasons about HVAC setpoints using a local LLM through the Model Context Protocol (MCP), and writes control actions back to the simulation every timestep.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         Eco-Loop Runtime                                │
│                                                                         │
│   EnergyPlus Sim  ──►  EnergyPlusWrapper  ──►  ClosedLoopController    │
│         ▲                   (ep_wrapper)             (control_loop)     │
│         │                                                 │             │
│         └──── ControlAction (setpoints) ◄──── decide_action()          │
│                                                    (reasoning.py)       │
│                                                         │               │
│                                          ┌──────────────┼────────────┐  │
│                                          │   ThermoLLM  Agent Layer  │  │
│                                          │  KG + History + LLM       │  │
│                                          └───────────────────────────┘  │
│                                                                         │
│   RunLogger ──► log.csv ──► Streamlit Dashboard (app_pro.py)           │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Tool-Calling Architecture

### 2.1 MCP Tool Suite

The agent communicates with the building simulation through **7 MCP tools** (`src/agent/tools.py`). These tools are exposed to the LLM as JSON schemas and called by the model during its reasoning loop.

| # | Tool Name | Category | Returns |
|---|-----------|----------|---------|
| 1 | `read_building_state` | Inspection | Zone temps, RH, occupancy, PMV, PPD |
| 2 | `get_energy_metrics` | Inspection | Electricity draw, HVAC breakdown, cost, carbon |
| 3 | `get_weather` | Inspection | Outdoor dry-bulb temp, outdoor RH |
| 4 | `get_previous_actions` | Memory | Last N setpoint decisions with outcomes |
| 5 | `calculate_comfort` | Computation | PMV / PPD given thermal parameters |
| 6 | `update_setpoints` | **Control** | Applies new heating/cooling setpoints |
| 7 | `apply_hvac_control` | **Control** | Full HVAC control (setpoints + note) |

**Tools 1–5** are *inspection* tools — the LLM calls them to gather information.
**Tools 6–7** are *terminal* tools — calling either one signals the end of the decision cycle.

### 2.2 Multi-Turn Tool Execution Loop

The LLM is allowed up to **5 turns** per decision cycle (hardcoded in `llm_client.py`). On each turn:

1. The model receives the accumulated `messages` list (system + user + prior tool outputs).
2. The model emits a `tool_calls` array.
3. If the call is to a **control tool** (`apply_hvac_control` / `update_setpoints`) → return immediately.
4. If the call is to an **inspection tool** → execute it locally, append the JSON result to `messages`, and continue.
5. If no tool is called by turn 5 → the orchestrator applies a **smart BMS fallback** action.

### UML — Tool-Calling Loop

```plantuml
@startuml Tool-Calling Loop
!theme plain
actor Orchestrator
participant "llm_client\nask_agent()" as LLM
participant "tools.py\n(MCP Suite)" as Tools
participant "EnergyPlus\nWrapper" as EP

Orchestrator -> LLM : ask_agent(system_prompt, user_prompt)
loop up to 5 turns
    LLM -> LLM : ollama.chat(messages, tools=TOOL_SCHEMAS)
    alt Inspection Tool Called
        LLM -> Tools : read_building_state() / get_energy_metrics() / etc.
        Tools -> EP : _latest_snapshot
        EP --> Tools : SensorSnapshot
        Tools --> LLM : JSON result appended to messages
    else Control Tool Called
        LLM --> Orchestrator : {tool: "apply_hvac_control", arguments: {heating_c, cooling_c, note}}
    else No Tool Called
        LLM --> Orchestrator : None → fallback triggered
    end
end
@enduml
```

> Paste the `@startuml … @enduml` block into https://www.plantuml.com/plantuml/uml to render.

---

## 3. Prompt Engineering Strategies

The ThermoLLM agent uses a **two-prompt, two-phase** architecture.

### 3.1 System Prompt (`build_system_prompt`)

The system prompt encodes **physics-first role definition** with explicit thermodynamic causality:

- **Hard comfort constraints first** — ISO 7730 / ASHRAE-55 PMV band `(-0.5, +0.5)` is declared the *uncompromisable primary priority*.
- **Thermodynamic causality injection** — the prompt explicitly warns that *power at timestep t reflects the action taken at t-1*, preventing the model from misattributing thermal inertia effects.
- **Spatial reasoning grounding** — the Brick Knowledge Graph (KG) zone topology is injected as a structured text block, describing perimeter vs. core zone exposure and adjacency relationships.
- **Strategy reputation system** — blacklisted strategies (those previously worsening comfort) are listed by name so the model avoids repeating them.

**Prompt structure:**
```
[Role definition] You are a ThermoLLM BMS Control Agent…
[Hard constraint] PMV band: -0.5 to +0.5. PMV < -0.3 → raise heat. PMV > +0.3 → lower cooling.
[Causality note]  Power at t = result of action at t-1.
[Spatial context] BUILDING ZONE LAYOUT (from Brick KG): …
[Energy strategy] When PMV neutral → widen deadband to 19.5 / 25.5 °C.
[Setpoint bounds] Heating: 15–30°C. Cooling: 15–30°C. Gap ≥ 1.5°C.
[Action mandate]  You MUST call apply_hvac_control or update_setpoints.
```

### 3.2 User Prompt (`build_user_prompt`)

The user prompt is assembled fresh every decision cycle and contains:

| Section | Content |
|---------|---------|
| **Current Observation** | Zone temps, RH, PMV, PPD, occupancy, outdoor weather, power draw |
| **Derived Metrics** | Comfort score, energy score, building health score, peak load ratio |
| **Trend Analysis** | 2-step delta for electricity, avg zone temp, PMV, PPD, outdoor temp |
| **Agent Memory** | Previous action, outcome evaluation (electricity decreased? PMV improved?) |
| **Spatial KG Context** | Per-zone Brick ontology block (thermostat, VAV box, adjacency, orientation) |
| **Thermodynamic History** | 10-step rolling table (see §5 below) |

### 3.3 Two-Phase Decision Strategy

| Phase | Trigger | Context Sent |
|-------|---------|--------------|
| **Warm-up (steps 0–9)** | History buffer not yet full | Current obs + system prompt only |
| **Full ThermoLLM (step 10+)** | `history.is_warmed_up() == True` | Full context: obs + KG + 10-step table |

This prevents the LLM from receiving a *meaningless empty history table* during startup, which would waste tokens and may confuse the model.

---

## 4. Prompt Latency Management

Latency is critical in a closed-loop system operating in near-real-time with EnergyPlus. The following strategies are used:

### 4.1 Singleton Caching

All expensive, one-time artifacts are built once and reused across all timesteps:

| Singleton | Initialization Cost | Reuse Strategy |
|-----------|-------------------|----------------|
| `BuildingKnowledgeGraph` | IDF parsing (~1–2 s) | Global `_knowledge_graph` singleton |
| `ThermoHistory` | Negligible | Global `_thermo_history` singleton, `reset()` between episodes |
| `ValidationPipeline` | Negligible | Global `_validation_pipeline` singleton |
| `HysteresisFilter` | Negligible | Global `_hysteresis` singleton |
| IDF Baseline Cache | File I/O | Written once to `data/cached/`, skipped on subsequent runs |

### 4.2 Hysteresis Filter (Anti-Oscillation Gate)

Before every LLM call, the `HysteresisFilter` checks whether the proposed setpoint change is large enough to be worth acting on. If the change is below the configured `threshold_c`, the previous action is reused — **skipping the LLM call entirely**. This can eliminate the majority of LLM inference calls during steady-state operation.

### 4.3 Capped Turn Budget

The multi-turn tool loop is capped at **5 turns max** (`llm_client.py:38`). This bounds worst-case latency per decision cycle to `5 × (mean LLM inference time)`.

### 4.4 Fast Fallback Path

If Ollama is unavailable, the LLM raises an error and `ClosedLoopController` catches it, immediately invoking `_smart_bms_fallback()` — a pure Python rule engine that issues a safe action in microseconds with zero LLM latency.

### 4.5 Snapshot Timeout

`EnergyPlusWrapper.get_snapshot(block=True, timeout=15)` prevents the control loop from blocking indefinitely if EnergyPlus stalls.

### UML — Latency Management

```plantuml
@startuml Latency Management
!theme plain
participant "ClosedLoopController" as CLR
participant "HysteresisFilter" as HYS
participant "llm_client\nask_agent()" as LLM
participant "SmartBMS\nFallback" as FB

CLR -> HYS : check(proposed_setpoints)
alt Change within hysteresis band
    HYS --> CLR : REUSE previous action (0 ms)
else Change exceeds threshold
    CLR -> LLM : ask_agent() [max 5 turns]
    alt LLM responds
        LLM --> CLR : ControlAction
    else Timeout / error
        CLR -> FB : _smart_bms_fallback()
        FB --> CLR : ControlAction (rule-based, ~0 ms)
    end
end
@enduml
```

> Paste the `@startuml … @enduml` block into https://www.plantuml.com/plantuml/uml to render.

---

## 5. Handling Lengthy Simulation Logs

EnergyPlus annual simulations produce thousands of timestep records. The system addresses this with a multi-layer log management strategy.

### 5.1 Rolling Window Summarization (ThermoHistory)

Rather than feeding the entire simulation log to the LLM, `ThermoHistory` (`src/agent/thermo_history.py`) maintains a **10-step sliding window** in a `collections.deque`. At each timestep, the oldest entry is evicted and the newest is appended. Only these 10 rows are serialized into the prompt.

**Text-table format** (proven superior to JSON for LLM trend analysis per the ThermoLLM paper):
```
| Step | Time(h) | ZoneA°C | ZoneB°C | … | Heat_sp | Cool_sp | Power_W | Action |
|------|---------|---------|---------|---|---------|---------|---------|--------|
|  t-9 | 12.00   |  22.1   |  21.8   | … |  21.5   |  23.5   | 15200   | warm   |
|  t-1 | 12.90   |  21.3   |  22.1   | … |  20.0   |  25.5   | 11400   | save   |
```

### 5.2 CSV Streaming Logger (RunLogger)

Telemetry is written to `data/ai_run/log.csv` incrementally via `RunLogger`. The file is opened in append mode and flushed per row — **no in-memory accumulation** of the full log. The dashboard reads this CSV lazily using `pandas.read_csv()` only on page render.

### 5.3 Dashboard-Side Aggregation

The Streamlit dashboard (`app_pro.py`) processes the CSV at render time:

- `compute_metrics_series()` converts raw sensor columns to derived KPI timeseries.
- Charts use Plotly with efficient rendering for large datasets.
- KPI values use `.iloc[-1]` / `.iloc[-2]` — reading only the tail of the DataFrame.

### 5.4 Trend Summarization in Prompts

Instead of injecting raw CSV rows into the LLM context, `StateManager` computes **2-step trend diffs** (current vs. previous value, percentage change, direction label: `rising/falling/stable`). These compact trend tokens replace potentially thousands of raw data rows with a single structured line per metric:

```
- Electricity: current=15200W, previous=15800W, change=-600W (-3.8%), trend=falling
```

---

## 6. Component Dependency Diagram

```plantuml
@startuml Component Diagram
!theme plain
skinparam componentStyle rectangle

package "Orchestrator" {
  [ClosedLoopController] as CLR
  [ParallelController] as PAR
  [RunLogger] as LOG
}

package "Agent" {
  [reasoning.py\ndecide_action()] as RSN
  [llm_client.py\nask_agent()] as LLM
  [tools.py\nMCP Suite] as TOOLS
  [BuildingKnowledgeGraph] as KG
  [ThermoHistory] as TH
  [StateManager] as SM
  [HysteresisFilter] as HYS
  [ValidationPipeline] as VAL
}

package "EnergyPlus Layer" {
  [EnergyPlusWrapper] as EPW
  [IDF Inspector] as IDF
}

package "Dashboard" {
  [app_pro.py] as DASH
  [data_export.py] as DE
}

package "Config and Utils" {
  [RunConfig / DEFAULT_CONFIG] as CFG
  [Schemas] as SCH
}

CLR --> RSN : decide_action(snapshot)
CLR --> EPW : get_snapshot() / send_action()
CLR --> LOG : log(snapshot, action)
RSN --> LLM : ask_agent(prompts)
RSN --> KG  : get_zone_context()
RSN --> TH  : to_text_table()
RSN --> SM  : update strategy
RSN --> HYS : check threshold
RSN --> VAL : validate action
LLM --> TOOLS : execute tool calls
TOOLS --> EPW : _latest_snapshot
LOG --> DE : log.csv
DE --> DASH : load_run()
PAR --> CLR : AI run
PAR --> CLR : Baseline run
CFG --> CLR
CFG --> EPW
SCH --> TOOLS
SCH --> RSN
@enduml
```

> Paste the `@startuml … @enduml` block into https://www.plantuml.com/plantuml/uml to render.

---

## 7. Data Flow: Single Decision Cycle

```plantuml
@startuml Single Decision Cycle
!theme plain
participant "EnergyPlus" as EP
participant "EnergyPlusWrapper" as EPW
participant "ClosedLoopController" as CLR
participant "decide_action()\nreasoning.py" as RSN
participant "HysteresisFilter" as HYS
participant "build_user_prompt()" as UP
participant "ask_agent()\nllm_client.py" as LLM
participant "MCP Tools" as TOOLS
participant "ValidationPipeline" as VAL
participant "RunLogger" as LOG

EP -> EPW : sensor callback (zone temps, power, PMV)
EPW -> CLR : SensorSnapshot (via Queue)
CLR -> RSN : decide_action(snapshot, targets, idf_path)

RSN -> RSN : _ensure_singletons() [no-op after step 0]
RSN -> RSN : _ensure_thermo_singletons() [no-op after step 0]
RSN -> HYS : check(proposed change)

alt Hysteresis pass
    RSN -> UP  : build_system_prompt() + build_user_prompt()
    UP -> UP   : assemble obs + KG + 10-step table
    RSN -> LLM : ask_agent(system_prompt, user_prompt)
    LLM -> TOOLS : inspection tool calls (up to 5 turns)
    TOOLS --> LLM : JSON results
    LLM --> RSN : {heating_c, cooling_c, note}
else Hysteresis block
    RSN --> CLR : _last_valid_action (reused)
end

RSN -> VAL : validate setpoints (physics guardrails)
VAL --> RSN : guarded {heating_c, cooling_c}
RSN -> RSN : ThermoHistory.push(step)
RSN --> CLR : ControlAction

CLR -> EPW : send_action(ControlAction)
EPW -> EP  : actuator API call
CLR -> LOG : log(snapshot, action)
@enduml
```

> Paste the `@startuml … @enduml` block into https://www.plantuml.com/plantuml/uml to render.

---

## 8. Key Design Decisions Summary

| Decision | Rationale |
|----------|-----------|
| **Local LLM (Ollama, Qwen 2.5 7B)** | Zero cloud latency; no API rate limits; runs on-prem |
| **MCP tool protocol** | Decouples sensor reading from model reasoning; reusable tool layer |
| **Hysteresis gate before LLM** | Eliminates unnecessary inference on stable steady-state periods |
| **10-step rolling history** | Validated window size from ThermoLLM paper (§3.4) |
| **Text table > JSON for history** | LLM trend analysis accuracy per ThermoLLM ablation study |
| **Hard comfort guardrails post-LLM** | LLM output is advisory; physics rules are the final safety layer |
| **Streaming CSV logger** | Prevents OOM on long-horizon (8760-hour annual) simulations |
| **Singleton KG + history** | IDF parse is one-time; singletons persist across all 8760 timesteps |
| **2-step trend summarization** | Compresses thousands of log rows to ~5 compact tokens per metric |
| **Smart BMS fallback** | Guarantees a valid control action even when LLM is unavailable |

---

*Document generated for Honeywell Eco-Loop Hackathon submission.*
