"""
state_manager.py
Gives the agent memory across cycles: rolling history of snapshots and
actions, previous-vs-current trends, and whether the last action actually
worked. Without this, reasoning.py only ever sees "now" and has no way to
know if it's fighting itself (oscillating) or whether its last decision
helped.

Kept dependency-free (only needs schemas.py) so it can be unit-tested
without EnergyPlus or Ollama running.
"""

from collections import deque
from typing import Optional

from src.utils.schemas import SensorSnapshot, ControlAction

# How much a metric has to move, in relative terms, before we call it
# "increasing"/"decreasing" instead of "stable". Keeps tiny simulation
# noise from being reported to the LLM as a meaningful trend.
TREND_STABLE_BAND_PCT = 1.5


def _avg(d: dict) -> Optional[float]:
    values = list(d.values())
    return sum(values) / len(values) if values else None


def _pct_change(current: Optional[float], previous: Optional[float]) -> Optional[float]:
    if current is None or previous is None:
        return None
    if previous == 0:
        return None
    return round(100.0 * (current - previous) / abs(previous), 2)


def _trend_label(pct_change: Optional[float]) -> str:
    if pct_change is None:
        return "unknown"
    if pct_change > TREND_STABLE_BAND_PCT:
        return "increasing"
    if pct_change < -TREND_STABLE_BAND_PCT:
        return "decreasing"
    return "stable"


class StateManager:
    """
    One instance tracks one running simulation's history. reasoning.py
    keeps a single module-level instance (mirrors how _last_valid_action
    already works there) so control_loop.py needs no changes at all.
    """

    def __init__(self, history_length: int = 20):
        self.history_length = history_length
        self.snapshot_history: deque = deque(maxlen=history_length)
        self.action_history: deque = deque(maxlen=history_length)
        self.previous_snapshot: Optional[SensorSnapshot] = None
        self.previous_action: Optional[ControlAction] = None

    def reset(self):
        """Useful for tests and for starting a fresh run in the same process."""
        self.snapshot_history.clear()
        self.action_history.clear()
        self.previous_snapshot = None
        self.previous_action = None

    def update(self, snapshot: SensorSnapshot):
        """Call once per cycle, before reasoning about the new snapshot."""
        self.previous_snapshot = self.snapshot_history[-1] if self.snapshot_history else None
        self.snapshot_history.append(snapshot)

    def update_action(self, action: ControlAction):
        """Call once per cycle, after an action has been decided (even a
        fallback action — the memory should reflect what was ACTUALLY sent
        to EnergyPlus, not just what the LLM would have liked to do)."""
        self.previous_action = self.action_history[-1] if self.action_history else None
        self.action_history.append(action)

    # ------------------------------------------------------------------ #
    # Trend analysis (requirement #2)
    # ------------------------------------------------------------------ #
    def get_trends(self) -> dict:
        """
        Returns, for each tracked metric:
          current, previous, diff, pct_change, trend
        Safe to call at any point — returns "unknown"/None fields until
        there are at least two snapshots.
        """
        if len(self.snapshot_history) < 1:
            return {}

        current = self.snapshot_history[-1]
        previous = self.snapshot_history[-2] if len(self.snapshot_history) >= 2 else None

        current_action = self.action_history[-1] if self.action_history else None
        previous_action = self.action_history[-2] if len(self.action_history) >= 2 else None

        def metric_trend(cur_val, prev_val):
            diff = round(cur_val - prev_val, 3) if (cur_val is not None and prev_val is not None) else None
            pct = _pct_change(cur_val, prev_val)
            return {
                "current": round(cur_val, 3) if cur_val is not None else None,
                "previous": round(prev_val, 3) if prev_val is not None else None,
                "diff": diff,
                "pct_change": pct,
                "trend": _trend_label(pct),
            }

        cur_avg_temp = _avg(current.zone_temps)
        prev_avg_temp = _avg(previous.zone_temps) if previous else None
        cur_avg_pmv = _avg(current.zone_pmv)
        prev_avg_pmv = _avg(previous.zone_pmv) if previous else None

        return {
            "electricity_w": metric_trend(current.facility_electricity_w,
                                           previous.facility_electricity_w if previous else None),
            "avg_zone_temp_c": metric_trend(cur_avg_temp, prev_avg_temp),
            "avg_pmv": metric_trend(cur_avg_pmv, prev_avg_pmv),
            "outdoor_temp_c": metric_trend(current.outdoor_temp,
                                            previous.outdoor_temp if previous else None),
            "heating_setpoint_c": metric_trend(
                current_action.heating_setpoint_c if current_action else None,
                previous_action.heating_setpoint_c if previous_action else None,
            ),
            "cooling_setpoint_c": metric_trend(
                current_action.cooling_setpoint_c if current_action else None,
                previous_action.cooling_setpoint_c if previous_action else None,
            ),
        }

    # ------------------------------------------------------------------ #
    # Action memory (requirement #4)
    # ------------------------------------------------------------------ #
    def get_action_outcome(self) -> dict:
        """
        Did the MOST RECENTLY APPLIED action actually help? Compares the
        snapshot from just before that action was taken to the current
        snapshot. Uses action_history[-1] (the last action actually sent
        to EnergyPlus) rather than self.previous_action — at the point
        this is called (after update(), before update_action() for the
        CURRENT cycle), action_history[-1] is exactly "the action whose
        effect we're now observing."
        Returns None fields (not False) when there isn't enough history
        yet to judge — callers should treat None as "unknown", not "no".
        """
        last_action = self.action_history[-1] if self.action_history else None

        if len(self.snapshot_history) < 2 or last_action is None:
            return {
                "has_previous_action": last_action is not None,
                "electricity_decreased": None,
                "pmv_improved": None,
                "comfort_improved": None,
                "temperature_improved": None,
            }

        before = self.snapshot_history[-2]
        after = self.snapshot_history[-1]

        electricity_decreased = after.facility_electricity_w < before.facility_electricity_w

        pmv_improved = None
        avg_pmv_before = _avg(before.zone_pmv)
        avg_pmv_after = _avg(after.zone_pmv)
        if avg_pmv_before is not None and avg_pmv_after is not None:
            pmv_improved = abs(avg_pmv_after) < abs(avg_pmv_before)

        avg_temp_before = _avg(before.zone_temps)
        avg_temp_after = _avg(after.zone_temps)
        # "Improved" here means moved toward the 22-24C comfort midpoint (23C).
        temperature_improved = None
        if avg_temp_before is not None and avg_temp_after is not None:
            temperature_improved = abs(avg_temp_after - 23.0) < abs(avg_temp_before - 23.0)

        comfort_improved = pmv_improved if pmv_improved is not None else temperature_improved

        return {
            "has_previous_action": True,
            "previous_heating_setpoint_c": last_action.heating_setpoint_c,
            "previous_cooling_setpoint_c": last_action.cooling_setpoint_c,
            "previous_note": last_action.note,
            "electricity_decreased": electricity_decreased,
            "pmv_improved": pmv_improved,
            "comfort_improved": comfort_improved,
            "temperature_improved": temperature_improved,
        }

    # ------------------------------------------------------------------ #
    # Compact context bundle for prompt-building
    # ------------------------------------------------------------------ #
    def get_context(self) -> dict:
        return {
            "history_size": len(self.snapshot_history),
            "trends": self.get_trends(),
            "action_outcome": self.get_action_outcome(),
        }


if __name__ == "__main__":
    # Standalone test — no EnergyPlus, no Ollama needed.
    sm = StateManager(history_length=5)

    s1 = SensorSnapshot(sim_time_hours=1.0, zone_temps={"Z1": 25.0}, zone_pmv={"Z1": 0.8},
                         outdoor_temp=30.0, facility_electricity_w=15000.0)
    sm.update(s1)
    sm.update_action(ControlAction(21.0, 24.0, "initial"))

    s2 = SensorSnapshot(sim_time_hours=1.25, zone_temps={"Z1": 23.5}, zone_pmv={"Z1": 0.3},
                         outdoor_temp=29.5, facility_electricity_w=13500.0)
    sm.update(s2)
    sm.update_action(ControlAction(21.0, 25.0, "relaxed cooling"))

    print("Trends:", sm.get_trends())
    print("Action outcome:", sm.get_action_outcome())
    print("Context:", sm.get_context())