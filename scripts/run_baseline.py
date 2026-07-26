"""
run_baseline.py
Baseline run — realistic fixed-schedule setback control.

This models what most commercial buildings actually run TODAY without any
AI/adaptive layer: a programmable thermostat with a static day/night
schedule, per common practice used in ASHRAE 90.1 Appendix G baseline
models. It is intentionally "dumb":

  - It NEVER looks at PMV, PPD, occupancy sensors, or real-time energy draw.
  - It only knows the clock. Setpoints snap to one of two fixed pairs based
    on time-of-day, with no gradual ramping, no hysteresis, and no comfort
    feedback loop.

This is what the AI-controlled run (src/agent/reasoning.py) is actually
being compared against — a non-adaptive, schedule-only baseline — rather
than a single constant setpoint held 24/7 (which is unrealistic and also
made baseline-vs-AI comparisons collapse toward zero, since the AI had no
opportunity to diverge from a single fixed target).
"""

import os
import sys
import time
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.energyplus.ep_wrapper import EnergyPlusWrapper
from src.orchestrator.comms_bus import RunLogger
from src.utils.schemas import ControlAction
from src.utils.config import DEFAULT_CONFIG
from src.utils.logger import get_logger

log = get_logger("baseline_run")

# --- Fixed occupied-hours schedule (typical commercial office) ---
OCCUPIED_START_HOUR = 7.0      # building opens
OCCUPIED_END_HOUR = 19.0       # building closes
OCCUPIED_HEAT_C = 21.0         # standard occupied heating setpoint
OCCUPIED_COOL_C = 24.0         # standard occupied cooling setpoint

# --- Fixed night/unoccupied setback (deep, static — a real programmable
#     thermostat's setback, not tuned per-cycle to conditions) ---
SETBACK_HEAT_C = 17.0
SETBACK_COOL_C = 28.0


def _schedule_action(sim_time_hours: float) -> ControlAction:
    """Pure clock-driven setpoint lookup — no sensing, no feedback."""
    hour_of_day = sim_time_hours % 24.0
    occupied = OCCUPIED_START_HOUR <= hour_of_day < OCCUPIED_END_HOUR
    if occupied:
        return ControlAction(
            OCCUPIED_HEAT_C, OCCUPIED_COOL_C,
            note="baseline fixed schedule (occupied hours, no real-time feedback)",
        )
    return ControlAction(
        SETBACK_HEAT_C, SETBACK_COOL_C,
        note="baseline fixed schedule (night/unoccupied setback, no real-time feedback)",
    )


def main():
    config = DEFAULT_CONFIG
    wrapper = EnergyPlusWrapper(
        idf_path=config.idf_path,
        epw_path=config.epw_path,
        output_dir=config.baseline_out_dir,
        zone_names=list(config.zone_names) if config.zone_names else None,
    )
    run_logger = RunLogger(config.baseline_log_csv)

    log.info("Starting baseline (fixed-schedule, non-adaptive) EnergyPlus run...")
    wrapper.start()

    cycles = 0
    time.sleep(0.5)
    while wrapper.is_running() or not wrapper.sensor_out.empty() or cycles == 0:
        snapshot = wrapper.get_snapshot(block=True, timeout=15)
        if snapshot is None:
            if not wrapper.is_running() and wrapper.sensor_out.empty():
                break
            continue
        action = _schedule_action(snapshot.sim_time_hours)
        wrapper.send_action(action)
        run_logger.log(snapshot, action)
        cycles += 1

    wrapper.wait_until_finished(timeout=30)
    run_logger.close()
    log.info(f"Baseline run finished. {cycles} cycles logged to {config.baseline_log_csv}")


if __name__ == "__main__":
    main()