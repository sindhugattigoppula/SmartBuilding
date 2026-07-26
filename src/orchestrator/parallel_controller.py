"""
parallel_controller.py
Module 3c — Process-Isolated Parallel Simulation Engine. Coordinates simultaneous execution of
both the Baseline (fixed setpoints) and AI-controlled (agent-optimized)
simulations under identical building model (.idf) and weather (.epw) conditions.

Uses separate OS processes (subprocess) to isolate the C++ EnergyPlus API runtime DLL
memory spaces. This prevents Windows C++ DLL race condition errors (0xe06d7363)
while running both simulations simultaneously for live BMS dashboard monitoring.
"""

import sys
import subprocess
import time
from typing import Optional

from src.utils.config import RunConfig, DEFAULT_CONFIG
from src.utils.logger import get_logger


class ParallelSimulationController:
    """Orchestrates parallel baseline and AI simulation runs in isolated processes."""

    def __init__(self, config: RunConfig = DEFAULT_CONFIG):
        self.config = config
        self.log = get_logger("parallel_controller")
        self._baseline_process: Optional[subprocess.Popen] = None
        self._ai_process: Optional[subprocess.Popen] = None

    def start(self, decision_every_n_snapshots: int = 4, max_cycles: Optional[int] = None):
        """Starts both simulations in isolated parallel processes."""
        self.log.info("Launching parallel simulation processes (Baseline + AI Loop)...")

        cmd_baseline = [sys.executable, "scripts/run_baseline.py"]
        cmd_ai = [sys.executable, "scripts/run_ai_loop.py"]

        env = dict(sys.modules.get("os", {}).environ if "os" in sys.modules else {})
        env["PYTHONPATH"] = "."

        try:
            self._baseline_process = subprocess.Popen(cmd_baseline)
            self.log.info(f"Baseline process started (PID: {self._baseline_process.pid})")
        except Exception as e:
            self.log.error(f"Failed to launch Baseline process: {e}")

        try:
            self._ai_process = subprocess.Popen(cmd_ai)
            self.log.info(f"AI-controlled process started (PID: {self._ai_process.pid})")
        except Exception as e:
            self.log.error(f"Failed to launch AI process: {e}")

    def is_running(self) -> bool:
        """Returns True if either baseline or AI simulation process is active."""
        b_running = self._baseline_process is not None and self._baseline_process.poll() is None
        a_running = self._ai_process is not None and self._ai_process.poll() is None
        return b_running or a_running

    def wait_until_finished(self, timeout: Optional[float] = None):
        """Blocks until both parallel processes complete."""
        if self._baseline_process:
            try:
                self._baseline_process.wait(timeout=timeout)
            except Exception:
                pass
        if self._ai_process:
            try:
                self._ai_process.wait(timeout=timeout)
            except Exception:
                pass
        self.log.info("Both parallel simulation processes have finished.")

    def stop(self):
        """Terminates both parallel simulation processes."""
        if self._baseline_process and self._baseline_process.poll() is None:
            self._baseline_process.terminate()
        if self._ai_process and self._ai_process.poll() is None:
            self._ai_process.terminate()


if __name__ == "__main__":
    controller = ParallelSimulationController()
    controller.start()
    controller.wait_until_finished()
