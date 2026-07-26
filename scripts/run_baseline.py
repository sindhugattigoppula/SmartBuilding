"""
run_baseline.py
Baseline run — fixed setpoints.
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

FIXED_HEAT_C = 21.0
FIXED_COOL_C = 24.0


def main():
    config = DEFAULT_CONFIG
    wrapper = EnergyPlusWrapper(
        idf_path=config.idf_path,
        epw_path=config.epw_path,
        output_dir=config.baseline_out_dir,
        zone_names=list(config.zone_names) if config.zone_names else None,
    )
    run_logger = RunLogger(config.baseline_log_csv)
    fixed_action = ControlAction(FIXED_HEAT_C, FIXED_COOL_C, note="baseline fixed setpoint")

    log.info("Starting baseline (no-AI) EnergyPlus run...")
    wrapper.start()

    cycles = 0
    time.sleep(0.5)
    while wrapper.is_running() or not wrapper.sensor_out.empty() or cycles == 0:
        snapshot = wrapper.get_snapshot(block=True, timeout=15)
        if snapshot is None:
            if not wrapper.is_running() and wrapper.sensor_out.empty():
                break
            continue
        wrapper.send_action(fixed_action)
        run_logger.log(snapshot, fixed_action)
        cycles += 1

    wrapper.wait_until_finished(timeout=30)
    run_logger.close()
    log.info(f"Baseline run finished. {cycles} cycles logged to {config.baseline_log_csv}")


if __name__ == "__main__":
    main()
