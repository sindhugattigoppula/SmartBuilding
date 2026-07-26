"""
run_parallel.py
Main entry point for running parallel baseline vs AI simulations.
"""

import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import time
from src.orchestrator.parallel_controller import ParallelSimulationController
from src.utils.config import DEFAULT_CONFIG
from src.utils.logger import get_logger

log = get_logger("run_parallel")


def main():
    log.info("=" * 60)
    log.info("HONEYWELL SMART BUILDING AGENTS — PARALLEL SIMULATION RUNNER")
    log.info(f"Building Model (IDF): {DEFAULT_CONFIG.idf_path}")
    log.info(f"Weather File (EPW):   {DEFAULT_CONFIG.epw_path}")
    log.info(f"Ollama AI Model:       {DEFAULT_CONFIG.ollama_model}")
    log.info("=" * 60)

    # Clean stale log files before starting fresh run
    for log_path in [DEFAULT_CONFIG.baseline_log_csv, DEFAULT_CONFIG.ai_log_csv]:
        if os.path.exists(log_path):
            try:
                os.remove(log_path)
                log.info(f"Cleaned stale log file: {log_path}")
            except Exception as e:
                log.warning(f"Could not remove stale log {log_path}: {e}")

    controller = ParallelSimulationController(DEFAULT_CONFIG)
    controller.start(decision_every_n_snapshots=4)

    try:
        while controller.is_running():
            time.sleep(1.0)
    except KeyboardInterrupt:
        log.warning("Keyboard interrupt received — stopping parallel simulations...")
        controller.stop()

    controller.wait_until_finished()
    log.info("Parallel execution complete! Launch dashboard with: streamlit run src/dashboard/app_pro.py")


if __name__ == "__main__":
    main()
