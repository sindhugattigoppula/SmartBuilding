"""
reasoning.py
ThermoLLM — Thermodynamics-Aware HVAC Control with Spatial-Semantic Knowledge Graph.

Implements arXiv:2606.22911 "ThermoLLM" framework adapted to the eco-loop BMS:
  - Physics-informed Brick-style Spatial Knowledge Graph (from knowledge_graph.py)
  - Rolling 10-step Thermodynamic History Buffer as text table (from thermo_history.py)
  - Causality note: power at t reflects action at t-1
  - Two-phase strategy: 10-step warm-up → full ThermoLLM context

Unchanged from original:
  - All guardrails, validation pipeline, hysteresis filter
  - BMS smart fallback controller
  - StateManager strategy reputation system
  - ControlTargets, SensorSnapshot, ControlAction schemas
  - Setpoint bounds and min/max constants
"""

from typing import Optional, Dict, Any, Tuple, List
from src.utils.schemas import SensorSnapshot, ControlAction, ControlTargets
from src.agent.llm_client import ask_agent
from src.agent.state_manager import StateManager
from src.agent.hysteresis import HysteresisFilter, HysteresisResult
from src.agent import derived_metrics
from src.agent import tools as agent_tools
from src.agent.comfort_constraints import (
    evaluate_comfort_state,
    compute_comfort_recovery_setpoints,
    ComfortState,
    OPTIMAL_HEATING_BASELINE_C,
    OPTIMAL_COOLING_BASELINE_C,
)
from src.agent.validation_pipeline import ValidationPipeline, ValidationPipelineResult
from src.agent.optimizer import compute_optimization_score

# ThermoLLM additions
from src.agent.knowledge_graph import BuildingKnowledgeGraph
from src.agent.thermo_history import ThermoHistory
from src.agent.idf_cache import get_cache

from src.utils.logger import get_logger

log = get_logger("reasoning")

MIN_SETPOINT_C = 15.0
MAX_SETPOINT_C = 30.0

_llm_warning_shown: bool = False
_last_valid_action: Optional[ControlAction] = None
_state: Optional[StateManager] = None
_hysteresis: Optional[HysteresisFilter] = None
_validation_pipeline: Optional[ValidationPipeline] = None

# ThermoLLM singletons (initialized on first call, cached for all subsequent steps)
_knowledge_graph: Optional[BuildingKnowledgeGraph] = None
_thermo_history: Optional[ThermoHistory] = None
_idf_path_cached: Optional[str] = None


def _ensure_singletons(targets: ControlTargets):
    global _state, _hysteresis, _validation_pipeline
    if _state is None:
        _state = StateManager(history_length=targets.history_length)
    if _hysteresis is None:
        _hysteresis = HysteresisFilter(
            threshold_c=targets.hysteresis_c,
            min_cycles_between_reversal=targets.oscillation_lock_cycles,
        )
    if _validation_pipeline is None:
        _validation_pipeline = ValidationPipeline()


def _ensure_thermo_singletons(idf_path: str, cache_dir: str = "data/cached"):
    """Initialize ThermoLLM-specific singletons: KG + history + IDF cache."""
    global _knowledge_graph, _thermo_history, _idf_path_cached

    if _knowledge_graph is None:
        log.info("[ThermoLLM] Building Spatial Knowledge Graph from IDF (one-time startup)...")
        _knowledge_graph = BuildingKnowledgeGraph(idf_path)
        log.info(
            f"[ThermoLLM] KG ready: {len(_knowledge_graph)} zones, "
            f"{len(_knowledge_graph.triples)} triples."
        )

    if _thermo_history is None:
        _thermo_history = ThermoHistory(window=10)

    if _idf_path_cached != idf_path:
        # Cache the baseline IDF on first call
        try:
            cache = get_cache(cache_dir)
            cache.save_baseline(idf_path)
            _idf_path_cached = idf_path
        except Exception as e:
            log.warning(f"[ThermoLLM] IDF cache error: {e}")


def reset_state():
    global _state, _hysteresis, _last_valid_action, _validation_pipeline
    global _llm_warning_shown, _knowledge_graph, _thermo_history, _idf_path_cached
    _state = None
    _hysteresis = None
    _last_valid_action = None
    _validation_pipeline = None
    _llm_warning_shown = False
    # ThermoLLM: reset history but keep KG (it's built from IDF, stays valid across episodes)
    if _thermo_history is not None:
        _thermo_history.reset()
    _idf_path_cached = None


# ---------------------------------------------------------------------------
# ThermoLLM System Prompt (§3.4 / §4.2 of paper)
# ---------------------------------------------------------------------------

def build_system_prompt(targets: ControlTargets, kg: Optional[BuildingKnowledgeGraph] = None) -> str:
    zone_summary = ""
    if kg is not None:
        zone_summary = f"\nBUILDING ZONE LAYOUT (from Brick Knowledge Graph):\n{kg.get_zone_list_summary()}\n"

    return f"""You are a ThermoLLM Thermodynamics-Aware Building Management System (BMS) Control Agent.

PRIMARY PRIORITY (UNCOMPROMISABLE HARD CONSTRAINT): OCCUPANT THERMAL COMFORT
- ISO 7730 / ASHRAE-55 PMV Target Band: {targets.pmv_comfort_band[0]} to {targets.pmv_comfort_band[1]} (0.0 is ideal neutral).
- Maximum acceptable PPD: <= {targets.max_ppd_threshold}%.
- THERMODYNAMIC CONTROL LAWS:
  * Negative PMV (PMV < -0.3) means occupants are COLD. You MUST INCREASE the heating setpoint (toward 21.5C - 22.0C).
  * Positive PMV (PMV > +0.3) means occupants are HOT. You MUST DECREASE the cooling setpoint (toward 23.0C - 24.0C).
  * Energy optimization is ALLOWED ONLY when PMV is strictly inside neutral comfort (-0.3 to +0.3) and PPD <= 10%.

SECONDARY PRIORITY: ENERGY & COST OPTIMIZATION (when comfort is satisfied)
- When PMV is comfortably neutral (-0.3 to +0.3):
  * Widen deadband (heating 19.5C, cooling 25.5C) to minimize HVAC energy consumption.
  * Shave peak electrical demand if facility power approaches {targets.peak_demand_threshold_w:.0f}W.

THERMODYNAMIC CAUSALITY (critical for correct reasoning):
- The power consumption and 'previously applied action' you observe at the CURRENT timestep t are the
  DELAYED OUTCOMES of the action taken at the PREVIOUS step (t-1).
- The action you decide RIGHT NOW at step t will be applied immediately, but its power cost will NOT
  be observable until the NEXT timestep (t+1).
- Use this causality to reason about thermal inertia: if a perimeter zone has been warming steadily
  despite recent cooling actions, you need a more aggressive cooling setpoint NOW to offset that inertia.

SPATIAL REASONING (using the Brick Knowledge Graph):
- Each zone has a thermostat, VAV reheat box, temperature sensor, and setpoints.
- Adjacent zones thermally influence each other (heat transfer through shared walls).
- Perimeter zones (N/S/E/W) are more exposed to outdoor conditions than the core zone.
- Use zone orientation and adjacency from the KG context to inform per-zone decisions.
{zone_summary}
STRATEGY REPUTATION & SELF-CORRECTION:
- If a strategy previously worsened thermal comfort, adjust setpoints back toward comfort baseline (Heating 21.5C, Cooling 23.5C).

RULES:
- Heating setpoint between {MIN_SETPOINT_C}C and {MAX_SETPOINT_C}C.
- Cooling setpoint between {MIN_SETPOINT_C}C and {MAX_SETPOINT_C}C.
- Heating setpoint must be strictly lower than cooling by at least 1.5C.

You MUST call apply_hvac_control or update_setpoints tool with heating_c, cooling_c, and note.
"""


# ---------------------------------------------------------------------------
# ThermoLLM User Prompt (§3.4 of paper — full context assembly)
# ---------------------------------------------------------------------------

def build_user_prompt(
    snapshot: SensorSnapshot,
    targets: ControlTargets,
    scores: dict,
    context: dict,
    kg: Optional[BuildingKnowledgeGraph] = None,
    history: Optional[ThermoHistory] = None,
) -> str:
    trends = context.get("trends", {})
    outcome = context.get("action_outcome", {})
    blacklisted = context.get("blacklisted_strategies", [])

    # ---- Previous action outcome block (unchanged from original) ----
    outcome_lines = []
    if outcome.get("has_previous_action"):
        outcome_lines.append(
            f"Previous action: heating={outcome.get('previous_heating_setpoint_c')}C, "
            f"cooling={outcome.get('previous_cooling_setpoint_c')}C "
            f'("{outcome.get("previous_note", "")}")'
        )
        outcome_lines.append(
            f"Outcome evaluation: electricity_decreased={outcome.get('electricity_decreased')}, "
            f"pmv_improved={outcome.get('pmv_improved')}, "
            f"ppd_improved={outcome.get('ppd_improved')}, "
            f"comfort_worsened={outcome.get('comfort_worsened')}, "
            f"objective_achieved={outcome.get('objective_achieved')}"
        )
    else:
        outcome_lines.append("No previous action history yet — early initialization cycle.")

    if blacklisted:
        outcome_lines.append(
            f"WARNING: The following strategies are currently BLACKLISTED due to comfort failures: "
            f"{', '.join(blacklisted)}"
        )

    # ---- Current observation block ----
    current_obs = f"""## CURRENT OBSERVATION (sim_time={snapshot.sim_time_hours:.2f}h):
- Zone temperatures (°C): {snapshot.zone_temps}
- Zone relative humidity (%): {snapshot.zone_rh}
- Zone PMV: {snapshot.zone_pmv}
- Zone PPD (%): {snapshot.zone_ppd}
- Zone Occupancy (count): {snapshot.zone_occupancy}
- Outdoor temperature: {snapshot.outdoor_temp:.1f}°C, Outdoor RH: {snapshot.outdoor_rh:.1f}%
- Facility electricity draw: {snapshot.facility_electricity_w:.0f}W (Heating: {snapshot.heating_power_w:.0f}W, Cooling: {snapshot.cooling_power_w:.0f}W, Fans: {snapshot.fan_power_w:.0f}W)

## DERIVED METRICS & SCORES:
- Average zone temp: {scores['avg_zone_temp_c']}°C (spread: {scores['temperature_spread_c']}°C)
- Average PMV: {scores['avg_pmv']}, Average PPD: {scores['avg_ppd']}%
- Comfort score: {scores['comfort_score']} / 100
- Energy score: {scores['energy_score']} / 100
- Building health score: {scores['building_health_score']} / 100
- Peak load ratio: {scores['peak_load_pct']}%

## TREND ANALYSIS (2-step):
{_trend_line(trends, 'electricity_w', 'Electricity', 'W')}
{_trend_line(trends, 'avg_zone_temp_c', 'Avg zone temp', '°C')}
{_trend_line(trends, 'avg_pmv', 'Avg PMV')}
{_trend_line(trends, 'avg_ppd', 'Avg PPD', '%')}
{_trend_line(trends, 'outdoor_temp_c', 'Outdoor temp', '°C')}

## AGENT MEMORY & STRATEGY REPUTATION:
{chr(10).join(outcome_lines)}
"""

    # ---- ThermoLLM: Spatial Knowledge Graph context (§3.3) ----
    kg_context = ""
    if kg is not None:
        kg_context = "\n## SPATIAL-SEMANTIC KNOWLEDGE GRAPH CONTEXT (Brick Ontology):\n"
        kg_context += kg.get_common_hvac_context() + "\n\n"
        for zname in sorted(kg.get_zone_names()):
            kg_context += kg.get_zone_context(zname) + "\n"

    # ---- ThermoLLM: Thermodynamic history table (§3.4) ----
    history_block = ""
    if history is not None and history.is_warmed_up():
        trend_summary = history.get_thermal_trend_summary()
        history_block = (
            f"\n## THERMODYNAMIC TREND SUMMARY: {trend_summary}\n\n"
            + history.to_text_table()
        )
    elif history is not None:
        remaining = history.warmup_steps_remaining
        history_block = (
            f"\n## WARM-UP PHASE: {history.total_steps}/{10} steps collected. "
            f"{remaining} more steps before full thermodynamic history is available.\n"
        )

    return (
        current_obs
        + kg_context
        + history_block
        + "\nDecide heating and cooling setpoints for this cycle by calling apply_hvac_control tool.\n"
    )


# ---------------------------------------------------------------------------
# Trend helper (unchanged)
# ---------------------------------------------------------------------------

def _trend_line(trends: dict, key: str, label: str, unit: str = "") -> str:
    t = trends.get(key)
    if not t or t.get("current") is None:
        return f"- {label}: no trend data yet"
    return (
        f"- {label}: current={t['current']}{unit}, previous={t['previous']}{unit}, "
        f"change={t['diff']}{unit} ({t['pct_change']}%), trend={t['trend']}"
    )


# ---------------------------------------------------------------------------
# Clamp helper (unchanged)
# ---------------------------------------------------------------------------

def _clamp(value: float) -> float:
    return max(MIN_SETPOINT_C, min(MAX_SETPOINT_C, value))


# ---------------------------------------------------------------------------
# Physics-based guardrail (unchanged)
# ---------------------------------------------------------------------------

def validate_and_guard_action(
    snapshot: SensorSnapshot, heat: float, cool: float, targets: ControlTargets
) -> Tuple[float, float, List[str]]:
    """
    Physics-based Pre-Execution Safety Guardrail Engine.
    Maintained for direct backward compatibility with existing tests.
    """
    eval_res = evaluate_comfort_state(snapshot, targets)
    overrides = []

    if eval_res.avg_pmv < -0.3 or eval_res.min_temp_c < 20.0:
        required_min_heat = 21.0
        if eval_res.avg_pmv < -1.0:
            required_min_heat = 21.5

        if heat < required_min_heat:
            overrides.append(
                f"[GUARDRAIL OVERRIDE] Proposed heat ({heat:.1f}°C) rejected because PMV ({eval_res.avg_pmv:.2f}) is COLD. "
                f"Forced heat to {required_min_heat:.1f}°C."
            )
            heat = required_min_heat

        if cool < 25.0:
            overrides.append(
                f"[GUARDRAIL OVERRIDE] Proposed cool ({cool:.1f}°C) was too low for cold building. Forced cool to 25.5°C."
            )
            cool = 25.5

    elif eval_res.avg_pmv > 0.3 or eval_res.max_temp_c > 25.0:
        required_max_cool = 24.0
        if eval_res.avg_pmv > 1.0:
            required_max_cool = 23.5

        if cool > required_max_cool:
            overrides.append(
                f"[GUARDRAIL OVERRIDE] Proposed cool ({cool:.1f}°C) rejected because PMV ({eval_res.avg_pmv:.2f}) is HOT. "
                f"Forced cool to {required_max_cool:.1f}°C."
            )
            cool = required_max_cool

        if heat > 19.5:
            overrides.append(
                f"[GUARDRAIL OVERRIDE] Proposed heat ({heat:.1f}°C) was too high for hot building. Forced heat to 19.0°C."
            )
            heat = 19.0

    if heat >= cool - 1.5:
        cool = max(cool, heat + 1.5)

    return _clamp(heat), _clamp(cool), overrides


# ---------------------------------------------------------------------------
# Main decision function — ThermoLLM enhanced
# ---------------------------------------------------------------------------

def decide_action(snapshot: SensorSnapshot, targets: ControlTargets, idf_path: str = "models/modified/5Zone_Transformer.idf") -> ControlAction:
    """
    ThermoLLM-enhanced decision cycle.

    Two phases (per arXiv:2606.22911 §4.4):
      Phase 1 (steps 0-9): Warm-up — uses current observation + instructions only.
                           LLM relies on pre-trained prior + comfort rules.
      Phase 2 (step 10+): Full ThermoLLM — KG context + 10-step history table injected.
    """
    global _last_valid_action

    _ensure_singletons(targets)
    _ensure_thermo_singletons(idf_path)

    _state.update(snapshot)
    agent_tools.set_latest_snapshot(snapshot)

    scores = derived_metrics.compute_scores(
        snapshot,
        targets,
        previous_snapshot=_state.previous_snapshot,
        action_history=list(_state.action_history),
    )
    context = _state.get_context()

    tool_call_name = "apply_hvac_control"
    raw_tool_args = {}
    strategy_name = "ThermoLLM Spatial-Semantic Reasoning"

    # ThermoLLM: inject KG and history into prompts
    is_warmed_up = _thermo_history.is_warmed_up()
    step = _thermo_history.total_steps

    if is_warmed_up:
        # Full ThermoLLM: KG + history
        system_prompt = build_system_prompt(targets, kg=_knowledge_graph)
        user_prompt = build_user_prompt(
            snapshot, targets, scores, context,
            kg=_knowledge_graph,
            history=_thermo_history,
        )
        strategy_name = "ThermoLLM [KG+History]"
        log.debug(f"[ThermoLLM] Step {step}: Full context (KG + {_thermo_history.window}-step history).")
    else:
        # Warm-up phase: observation + instructions only (no KG, no history table)
        system_prompt = build_system_prompt(targets, kg=None)
        user_prompt = build_user_prompt(
            snapshot, targets, scores, context,
            kg=None,
            history=_thermo_history,  # shows warm-up status
        )
        strategy_name = f"ThermoLLM [Warmup step {step}/10]"
        log.debug(f"[ThermoLLM] Step {step}: Warm-up phase ({_thermo_history.warmup_steps_remaining} steps remaining).")

    try:
        result = ask_agent(system_prompt, user_prompt)
        if result and result.get("tool") in ["apply_hvac_control", "update_setpoints", "set_setpoints"]:
            tool_call_name = result.get("tool")
            raw_tool_args = result.get("arguments", {})
    except Exception as e:
        global _llm_warning_shown
        if not _llm_warning_shown:
            log.warning(
                f"LLM reasoning unreachable ({e}). Every decision cycle for the "
                f"rest of this run will use the deterministic BMS fallback "
                f"controller, not the LLM. (This warning is shown once.)"
            )
            _llm_warning_shown = True
        # Still update history before falling back
        _thermo_history.add(snapshot, _last_valid_action)
        return _execute_smart_fallback(snapshot, targets, f"LLM Exception: {e}")

    if not raw_tool_args:
        _thermo_history.add(snapshot, _last_valid_action)
        return _execute_smart_fallback(snapshot, targets, "LLM returned no tool call")

    try:
        candidate_heat = _clamp(float(raw_tool_args.get("heating_c") or raw_tool_args.get("heating_setpoint_c")))
        candidate_cool = _clamp(float(raw_tool_args.get("cooling_c") or raw_tool_args.get("cooling_setpoint_c")))
    except (KeyError, TypeError, ValueError):
        _thermo_history.add(snapshot, _last_valid_action)
        return _execute_smart_fallback(snapshot, targets, "Malformed tool arguments")

    candidate_note = raw_tool_args.get("note", "ThermoLLM spatial-semantic decision")

    pipeline_res: ValidationPipelineResult = _validation_pipeline.process_candidate_action(
        snapshot=snapshot,
        candidate_heat_c=candidate_heat,
        candidate_cool_c=candidate_cool,
        targets=targets,
        hysteresis_filter=_hysteresis,
        last_action=_last_valid_action,
        candidate_note=candidate_note,
        strategy_name=strategy_name,
    )

    action = pipeline_res.action
    _last_valid_action = action
    _state.update_action(action, strategy_name=strategy_name)

    # ThermoLLM: record this step into the rolling thermodynamic history
    _thermo_history.add(snapshot, action)

    return action


# ---------------------------------------------------------------------------
# Fallback execution (unchanged from original)
# ---------------------------------------------------------------------------

def _execute_smart_fallback(snapshot: SensorSnapshot, targets: ControlTargets, reason: str) -> ControlAction:
    action = _smart_bms_fallback(snapshot, targets, reason)
    _last_valid_action = action
    _state.update_action(action, strategy_name="BMS Fallback Controller")
    return action


def _smart_bms_fallback(snapshot: SensorSnapshot, targets: ControlTargets, reason: str) -> ControlAction:
    """
    Comfort-First Production BMS Controller — used whenever the LLM can't be
    reached. Scales continuously with comfort headroom/occupancy instead of
    jumping between a couple of fixed setpoint pairs, so real energy savings
    happen whenever comfort allows it, not just at two hardcoded states.
    """
    _ensure_singletons(targets)
    comfort_eval = evaluate_comfort_state(snapshot, targets)
    total_occ = sum(snapshot.zone_occupancy.values()) if snapshot.zone_occupancy else 0.0

    if comfort_eval.state == ComfortState.VIOLATION or comfort_eval.avg_pmv < -0.3 or comfort_eval.avg_pmv > 0.3:
        heat, cool, strat_desc = compute_comfort_recovery_setpoints(comfort_eval, targets)
        strategy = f"COMFORT RECOVERY ({strat_desc})"
    else:
        pmv_headroom = max(0.0, 0.3 - abs(comfort_eval.avg_pmv))
        headroom_frac = pmv_headroom / 0.3

        is_unoccupied = (total_occ == 0.0)
        if is_unoccupied:
            heat = OPTIMAL_HEATING_BASELINE_C - 3.0 - headroom_frac * 2.0   # 18.5 .. 16.5
            cool = OPTIMAL_COOLING_BASELINE_C + 3.0 + headroom_frac * 2.0   # 26.5 .. 28.5
            strategy = f"Unoccupied Setback (occupancy-sensed, headroom={headroom_frac:.2f})"
        else:
            heat = OPTIMAL_HEATING_BASELINE_C - 2.0 - headroom_frac * 1.0   # 19.5 .. 20.5
            cool = OPTIMAL_COOLING_BASELINE_C + 2.0 + headroom_frac * 1.0   # 25.5 .. 26.5
            strategy = f"Deadband Energy Conservation (PMV headroom={headroom_frac:.2f})"

            if snapshot.facility_electricity_w > targets.peak_demand_threshold_w * 0.8 and abs(comfort_eval.avg_pmv) <= 0.3:
                over_ratio = min(1.0, snapshot.facility_electricity_w / max(1.0, targets.peak_demand_threshold_w))
                shave = 0.3 + over_ratio * 1.0
                heat = max(OPTIMAL_HEATING_BASELINE_C - 3.0, heat - shave)
                cool = min(OPTIMAL_COOLING_BASELINE_C + 3.0, cool + shave)
                strategy += f" + Peak Demand Shaving (shave={shave:.1f}C)"

    if reason and "LLM" in reason:
        strategy = f"[NO-LLM FALLBACK: {reason}] {strategy}"

    pipeline_res = _validation_pipeline.process_candidate_action(
        snapshot=snapshot,
        candidate_heat_c=heat,
        candidate_cool_c=cool,
        targets=targets,
        hysteresis_filter=_hysteresis,
        last_action=_last_valid_action,
        candidate_note=reason[:40],
        strategy_name=strategy,
    )

    return pipeline_res.action


def _fallback(reason: str) -> ControlAction:
    if _last_valid_action is not None:
        return ControlAction(
            heating_setpoint_c=_last_valid_action.heating_setpoint_c,
            cooling_setpoint_c=_last_valid_action.cooling_setpoint_c,
            note=f"FALLBACK (reused last action): {reason}",
        )
    return ControlAction(
        heating_setpoint_c=21.0,
        cooling_setpoint_c=25.0,
        note=f"FALLBACK (comfort-first default): {reason}",
    )