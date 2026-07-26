"""
thermo_history.py
ThermoLLM — Thermodynamic Interaction History Buffer.

Implements ThermoLLM (arXiv:2606.22911) §3.4:
  "The second contextual component is a rolling interaction history over the
   previous 10 simulation steps. [...] The rolling history is presented in a
   structured text-table format accompanied by explicit temporal variables,
   allowing the LLM to effectively analyze operational trends and correlate
   sequential patterns with the spatial-semantic graph context."

Key design decisions from the paper:
  - 10-step rolling window (not 5, not 20)
  - TEXT TABLE format (proven superior to JSON for trend analysis)
  - Warm-up period: first 10 steps use no history (model uses current obs only)
  - Includes: timestamps, zone temps per zone, zone occupancy, setpoints,
              outdoor weather (temp + wind + solar), HVAC power
  - Causality tracking: action at t-1 → power at t
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.utils.schemas import SensorSnapshot, ControlAction
from src.utils.logger import get_logger

log = get_logger("thermo_history")

# ThermoLLM uses exactly 10 steps as validated in the paper
HISTORY_WINDOW = 10


@dataclass
class HistoryStep:
    """One timestep entry in the thermodynamic history buffer."""
    step_idx: int
    sim_time_hours: float
    # Per-zone data
    zone_temps: Dict[str, float] = field(default_factory=dict)
    zone_occupancy: Dict[str, float] = field(default_factory=dict)
    # Applied setpoints (from the ACTION taken at this step)
    heating_setpoint_c: Optional[float] = None
    cooling_setpoint_c: Optional[float] = None
    # Outdoor conditions
    outdoor_temp_c: float = 0.0
    # HVAC power (note: this reflects the action taken at the PREVIOUS step)
    facility_electricity_w: float = 0.0
    heating_power_w: float = 0.0
    cooling_power_w: float = 0.0
    # Action note
    action_note: str = ""


class ThermoHistory:
    """
    Rolling 10-step thermodynamic interaction history buffer.

    Tracks building thermal evolution under controller actions.
    Provides a warm-up guard: the first 10 steps have no history,
    so the controller operates on observation+instructions only.

    Usage:
        history = ThermoHistory()
        history.add(snapshot, action)
        if history.is_warmed_up():
            prompt_block = history.to_text_table()
    """

    def __init__(self, window: int = HISTORY_WINDOW):
        self.window = window
        self._steps: deque[HistoryStep] = deque(maxlen=window)
        self._total_steps: int = 0

    def reset(self):
        self._steps.clear()
        self._total_steps = 0

    def add(self, snapshot: SensorSnapshot, action: Optional[ControlAction]):
        """Record one control step into the rolling history buffer."""
        step = HistoryStep(
            step_idx=self._total_steps,
            sim_time_hours=round(snapshot.sim_time_hours, 3),
            zone_temps={k: round(v, 2) for k, v in snapshot.zone_temps.items()},
            zone_occupancy={k: round(v, 1) for k, v in snapshot.zone_occupancy.items()},
            heating_setpoint_c=action.heating_setpoint_c if action else None,
            cooling_setpoint_c=action.cooling_setpoint_c if action else None,
            outdoor_temp_c=round(snapshot.outdoor_temp, 1),
            facility_electricity_w=round(snapshot.facility_electricity_w, 0),
            heating_power_w=round(snapshot.heating_power_w, 0),
            cooling_power_w=round(snapshot.cooling_power_w, 0),
            action_note=(action.note[:60] if action and action.note else ""),
        )
        self._steps.append(step)
        self._total_steps += 1

    def is_warmed_up(self) -> bool:
        """True once 10 steps have been collected (ThermoLLM warm-up phase complete)."""
        return self._total_steps >= self.window

    @property
    def total_steps(self) -> int:
        return self._total_steps

    @property
    def warmup_steps_remaining(self) -> int:
        return max(0, self.window - self._total_steps)

    def to_text_table(self) -> str:
        """
        Format the rolling history as a structured text table.

        Per the paper: "Empirically, structuring this rolling history as a text
        table yielded superior trend analysis and pattern recognition results
        compared to a standard JSON serialization format."

        Returns a human/LLM-readable multi-column text table covering:
          - Simulation time (hours)
          - Zone temperatures (per zone, °C)
          - Zone occupancy (binary: Occ / Unocc per zone)
          - Applied heating & cooling setpoints (°C)
          - Outdoor temp (°C)
          - HVAC power (W: total / heating / cooling)
        """
        if not self._steps:
            return "(No interaction history yet — warm-up phase.)"

        steps = list(self._steps)

        # Collect zone names (consistent ordering)
        all_zones = []
        for s in steps:
            for zn in s.zone_temps.keys():
                if zn not in all_zones:
                    all_zones.append(zn)
        all_zones = sorted(all_zones)

        # Short zone labels (avoid very long zone names in table)
        def _short_zone(z: str) -> str:
            z = z.strip()
            parts = z.split()
            if len(parts) >= 2:
                # e.g. "WEST ZONE" → "WEST", "CORE ZONE" → "CORE"
                return parts[0][:8]
            return z[:8]

        zone_labels = [_short_zone(z) for z in all_zones]

        # Build header
        header_parts = ["Step", "Time(h)", "OutT(°C)"]
        for zl in zone_labels:
            header_parts.append(f"T_{zl}(°C)")
        for zl in zone_labels:
            header_parts.append(f"Occ_{zl}")
        header_parts += ["HeatSP(°C)", "CoolSP(°C)", "TotalW", "HeatW", "CoolW"]
        header = "  ".join(f"{h:<11}" for h in header_parts)

        sep = "-" * len(header)

        rows = []
        for s in steps:
            row_parts = [
                f"{s.step_idx:<11}",
                f"{s.sim_time_hours:<11.3f}",
                f"{s.outdoor_temp_c:<11.1f}",
            ]
            for zn in all_zones:
                t = s.zone_temps.get(zn, "--")
                row_parts.append(f"{t:<11}")
            for zn in all_zones:
                occ = s.zone_occupancy.get(zn, 0.0)
                label = "Occ" if occ > 0 else "Unocc"
                row_parts.append(f"{label:<11}")
            hs = f"{s.heating_setpoint_c:.1f}" if s.heating_setpoint_c is not None else "--"
            cs = f"{s.cooling_setpoint_c:.1f}" if s.cooling_setpoint_c is not None else "--"
            row_parts += [
                f"{hs:<11}",
                f"{cs:<11}",
                f"{s.facility_electricity_w:<11.0f}",
                f"{s.heating_power_w:<11.0f}",
                f"{s.cooling_power_w:<11.0f}",
            ]
            rows.append("".join(row_parts))

        table_lines = [
            "## Thermodynamic Interaction History (last 10 steps)",
            "Note: Power values at each row reflect the DELAYED outcome of the PREVIOUS step's action.",
            header,
            sep,
        ] + rows + [sep]

        return "\n".join(table_lines)

    def get_thermal_trend_summary(self) -> str:
        """
        Compute a brief natural-language summary of thermal trend across the
        history window. Used to prime the LLM with high-level context before
        the full table.
        """
        if len(self._steps) < 2:
            return "Insufficient history for trend analysis."

        steps = list(self._steps)
        first = steps[0]
        last = steps[-1]

        # Average zone temp trend
        def avg_temp(s: HistoryStep) -> Optional[float]:
            vals = list(s.zone_temps.values())
            return sum(vals) / len(vals) if vals else None

        t_first = avg_temp(first)
        t_last = avg_temp(last)
        if t_first and t_last:
            dt = t_last - t_first
            if abs(dt) < 0.1:
                temp_trend = "stable"
            elif dt > 0:
                temp_trend = f"rising (+{dt:.1f}°C over {len(steps)} steps)"
            else:
                temp_trend = f"falling ({dt:.1f}°C over {len(steps)} steps)"
        else:
            temp_trend = "unknown"

        # Power trend
        p_first = first.facility_electricity_w
        p_last = last.facility_electricity_w
        if p_first > 1:
            dp_pct = 100 * (p_last - p_first) / p_first
            if abs(dp_pct) < 2:
                power_trend = "stable"
            elif dp_pct > 0:
                power_trend = f"increasing (+{dp_pct:.0f}%)"
            else:
                power_trend = f"decreasing ({dp_pct:.0f}%)"
        else:
            power_trend = "unknown"

        # Latest setpoints
        last_hs = last.heating_setpoint_c
        last_cs = last.cooling_setpoint_c
        sp_str = ""
        if last_hs is not None and last_cs is not None:
            sp_str = f"Last applied setpoints: Heat={last_hs:.1f}°C, Cool={last_cs:.1f}°C."

        return (
            f"Avg zone temperature trend: {temp_trend}. "
            f"HVAC power trend: {power_trend}. "
            f"{sp_str}"
        )
