# System Architecture — Smart Building Agents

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
                                     │ (Ollama, Qwen)  │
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
  `ControlAction` back to `ep_wrapper.py`, which writes it to EnergyPlus's
  built-in `Zone Temperature Control` actuator at
  `begin_timestep_before_predictor`, so it takes effect the very next
  timestep — no restart, no idf edit-and-rerun.

## 2. Idf-agnostic design (no building-specific idf edits required)

An earlier version of this project required hand-adding
`SETPOINT_HEAT`/`SETPOINT_COOL` `Schedule:Constant` objects to every
building model — meaning a new idf meant re-editing it. That's gone:

- **Zone discovery:** `idf_introspect.py` reads the `.idf` as plain text
  and extracts every `Zone` name, which zones have `People` objects
  (occupied vs. plenum/attic), and whether `FANGER` comfort model is used
  anywhere in the file — all with zero EnergyPlus runtime dependency, so
  it's cheap to run before the simulation even starts.
- **Actuation:** instead of a custom schedule, `ep_wrapper.py` uses
  EnergyPlus's built-in `Zone Temperature Control` actuator with control
  types `Heating Setpoint` / `Cooling Setpoint`, keyed by zone name. This
  is automatically available on any zone with a normal
  `ZoneControl:Thermostat`, no idf changes needed. Zones with only
  single-setpoint cooling (no heating) simply never get a heating handle
  — that's treated as a valid state, not an error.
- **Sensing:** `request_variable()` is called for zone temperature and
  PMV *before* the simulation starts, so it doesn't matter whether the
  idf's own `Output:Variable` statements happen to request them — the
  wrapper asks for what it needs regardless of the source idf.
- **Result:** swapping `RunConfig.idf_path` to a totally different
  building (verified against both a 6-zone small office and a 6-zone
  5Zone_Transformer model with completely different thermostat/comfort
  setups) requires no other code or idf changes.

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

If the LLM call times out or returns an unparseable action, the loop falls
back to the last valid `ControlAction` rather than crashing the
simulation — this directly serves the "robustness over extended horizon"
criterion.

## 7. Debugging log: why sensor data read as zero (and the actual fixes)

Worth keeping in the write-up — this is exactly the kind of debugging
judges want to see documented, not hidden.

**Symptom:** simulation completed successfully, CSVs had every timestep,
but `facility_electricity_w` and `avg_pmv` were `0` for the entire run.

**Root causes, found by reading `eplusout.err` directly** (it explicitly
logs `Index error in getVariableValue; received handle: -1` — the handle
lookup itself was failing, not just returning a zero reading):

1. **PMV was never requested for output.** FANGER comfort model was
   enabled per-zone, but nothing in the idf told EnergyPlus to actually
   report `Zone Thermal Comfort Fanger Model PMV` — so no handle existed
   to get. Fixed by adding an `Output:Variable` request
   (`scripts/patch_idf.py`).
2. **Actuator name mismatch.** The wrapper looked for `Schedule:Constant`
   objects named `SETPOINT_HEAT`/`SETPOINT_COOL`; the real building used
   `HTGSETP_SCH`/`CLGSETP_SCH` as `Schedule:Compact` (not EMS-actuatable).
   Fixed by converting those two objects to `Schedule:Constant` in place
   (same names, so nothing else in the idf needed to change), and wiring
   `RunConfig.heat_sched_name`/`cool_sched_name` through so the wrapper
   actually uses the real names instead of the wrong hardcoded defaults.
3. **The real bug, in `ep_wrapper.py` itself:** handle lookup ran once,
   on the first timestep, and unconditionally marked itself "ready" even
   if a handle came back `-1`. Once cached, that broken handle was reused
   for the rest of the simulation — explaining why the electricity meter
   failed even though it *was* correctly requested in the idf (its first
   lookup attempt just happened to land before it was fully registered).
   Fixed by retrying unresolved handles every timestep until valid,
   giving up (with a specific logged error) only after 200 attempts.

**Lesson for the write-up:** `pyenergyplus`'s data-exchange API fails
silently from Python's point of view — a bad handle just returns `0.0`,
it doesn't raise. The `.err` file is the actual source of truth; always
grep it for `Severe` before trusting a "successful" run.
