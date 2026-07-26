"""
state_manager.py
Agent Memory & Dynamic Feedback Logic Engine.

Tracks rolling history of building snapshots, setpoint decisions, tool execution
traces, multi-cycle trends, and strategy reputation scores. Converts historical
feedback into deterministic strategy blacklisting and adaptive control.
"""

from collections import deque
from typing import Optional, Dict, Any, List
from src.utils.schemas import SensorSnapshot, ControlAction

TREND_STABLE_BAND_PCT = 1.5
MAX_STRATEGY_FAILURES = 2


def _avg(d: dict) -> Optional[float]:
    values = list(d.values())
    return sum(values) / len(values) if values else None


def _pct_change(current: Optional[float], previous: Optional[float]) -> Optional[float]:
    if current is None or previous is None or previous == 0:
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
    Maintains rolling state memory, multi-cycle trend analysis, and deterministic strategy reputation memory.
    """

    def __init__(self, history_length: int = 20):
        self.history_length = history_length
        self.snapshot_history: deque = deque(maxlen=history_length)
        self.action_history: deque = deque(maxlen=history_length)
        self.previous_snapshot: Optional[SensorSnapshot] = None
        self.previous_action: Optional[ControlAction] = None

        self.strategy_history: deque = deque(maxlen=history_length)
        self.strategy_failure_count: Dict[str, int] = {}
        self.strategy_penalties: Dict[str, float] = {}

    def reset(self):
        self.snapshot_history.clear()
        self.action_history.clear()
        self.strategy_history.clear()
        self.previous_snapshot = None
        self.previous_action = None
        self.strategy_failure_count.clear()
        self.strategy_penalties.clear()

    def update(self, snapshot: SensorSnapshot):
        self.previous_snapshot = self.snapshot_history[-1] if self.snapshot_history else None
        self.snapshot_history.append(snapshot)
        self._evaluate_and_update_reputation()

    def update_action(self, action: ControlAction, strategy_name: str = "AI Control"):
        self.previous_action = self.action_history[-1] if self.action_history else None
        self.action_history.append(action)
        self.strategy_history.append(strategy_name)

    def _evaluate_and_update_reputation(self):
        """
        Evaluates the outcome of the most recent action and updates strategy reputation.
        """
        if len(self.snapshot_history) < 2 or not self.strategy_history:
            return

        last_strategy = self.strategy_history[-1]
        outcome = self.get_action_outcome()

        if outcome.get("comfort_worsened"):
            fails = self.strategy_failure_count.get(last_strategy, 0) + 1
            self.strategy_failure_count[last_strategy] = fails
            pen = self.strategy_penalties.get(last_strategy, 0.0) + 25.0
            self.strategy_penalties[last_strategy] = pen
        elif outcome.get("pmv_improved"):
            # Reward successful comfort improvement
            self.strategy_failure_count[last_strategy] = max(0, self.strategy_failure_count.get(last_strategy, 0) - 1)
            pen = max(0.0, self.strategy_penalties.get(last_strategy, 0.0) - 10.0)
            self.strategy_penalties[last_strategy] = pen

    def is_strategy_blacklisted(self, strategy_name: str) -> bool:
        """
        Returns True if a strategy has repeatedly worsened thermal comfort.
        """
        fails = self.strategy_failure_count.get(strategy_name, 0)
        return fails >= MAX_STRATEGY_FAILURES

    def get_trends(self) -> Dict[str, Any]:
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

        cur_avg_ppd = _avg(current.zone_ppd)
        prev_avg_ppd = _avg(previous.zone_ppd) if previous else None

        cur_avg_rh = _avg(current.zone_rh)
        prev_avg_rh = _avg(previous.zone_rh) if previous else None

        return {
            "electricity_w": metric_trend(current.facility_electricity_w, previous.facility_electricity_w if previous else None),
            "avg_zone_temp_c": metric_trend(cur_avg_temp, prev_avg_temp),
            "avg_pmv": metric_trend(cur_avg_pmv, prev_avg_pmv),
            "avg_ppd": metric_trend(cur_avg_ppd, prev_avg_ppd),
            "avg_rh": metric_trend(cur_avg_rh, prev_avg_rh),
            "outdoor_temp_c": metric_trend(current.outdoor_temp, previous.outdoor_temp if previous else None),
            "heating_setpoint_c": metric_trend(
                current_action.heating_setpoint_c if current_action else None,
                previous_action.heating_setpoint_c if previous_action else None,
            ),
            "cooling_setpoint_c": metric_trend(
                current_action.cooling_setpoint_c if current_action else None,
                previous_action.cooling_setpoint_c if previous_action else None,
            ),
        }

    def get_action_outcome(self) -> Dict[str, Any]:
        """
        Evaluates whether the most recently applied setpoint decision succeeded or failed.
        """
        last_action = self.action_history[-1] if self.action_history else None

        if len(self.snapshot_history) < 2 or last_action is None:
            return {
                "has_previous_action": last_action is not None,
                "electricity_decreased": None,
                "pmv_improved": None,
                "ppd_improved": None,
                "comfort_worsened": False,
                "objective_achieved": None,
            }

        before = self.snapshot_history[-2]
        after = self.snapshot_history[-1]

        elec_decreased = after.facility_electricity_w < before.facility_electricity_w

        avg_pmv_before = _avg(before.zone_pmv)
        avg_pmv_after = _avg(after.zone_pmv)
        pmv_improved = None
        comfort_worsened = False
        if avg_pmv_before is not None and avg_pmv_after is not None:
            delta_dist = abs(avg_pmv_after) - abs(avg_pmv_before)
            pmv_improved = delta_dist < -0.01
            if delta_dist > 0.01:
                comfort_worsened = True
            elif abs(avg_pmv_after) > 0.5 and delta_dist >= 0:
                comfort_worsened = True

        avg_ppd_before = _avg(before.zone_ppd)
        avg_ppd_after = _avg(after.zone_ppd)
        ppd_improved = None
        if avg_ppd_before is not None and avg_ppd_after is not None:
            ppd_improved = (avg_ppd_after < avg_ppd_before - 0.2)
            if avg_ppd_after > avg_ppd_before + 0.2 and avg_ppd_after > 10.0:
                comfort_worsened = True

        in_comfort_now = (avg_pmv_after is not None and abs(avg_pmv_after) <= 0.5)
        objective_achieved = (not comfort_worsened) and (in_comfort_now or pmv_improved is True or elec_decreased)

        return {
            "has_previous_action": True,
            "previous_heating_setpoint_c": last_action.heating_setpoint_c,
            "previous_cooling_setpoint_c": last_action.cooling_setpoint_c,
            "previous_note": last_action.note,
            "electricity_decreased": elec_decreased,
            "pmv_improved": pmv_improved,
            "ppd_improved": ppd_improved,
            "comfort_worsened": comfort_worsened,
            "objective_achieved": objective_achieved,
        }

    def get_context(self) -> Dict[str, Any]:
        return {
            "history_size": len(self.snapshot_history),
            "trends": self.get_trends(),
            "action_outcome": self.get_action_outcome(),
            "strategy_penalties": dict(self.strategy_penalties),
            "blacklisted_strategies": [s for s, f in self.strategy_failure_count.items() if f >= MAX_STRATEGY_FAILURES],
        }