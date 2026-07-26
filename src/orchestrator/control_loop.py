"""
control_loop.py
Module 3b — Continuous Closed-Loop Execution Framework.

Continuously pulls SensorSnapshot objects from EnergyPlus, invokes the agentic MCP
reasoning layer, executes setpoint control actions, and logs all telemetry.
"""

from src.energyplus.ep_wrapper import EnergyPlusWrapper
from src.agent import tools as agent_tools
from src.agent import reasoning
from src.orchestrator.comms_bus import RunLogger
from src.utils.config import RunConfig
from src.utils.logger import get_logger


class ClosedLoopController:
    def __init__(self, config: RunConfig, run_name: str = "ai_run"):
        self.config = config
        self.log = get_logger(run_name)
        self.wrapper = EnergyPlusWrapper(
            idf_path=config.idf_path,
            epw_path=config.epw_path,
            output_dir=config.ai_out_dir,
            zone_names=list(config.zone_names) if config.zone_names else None,
        )
        agent_tools.bind_wrapper(self.wrapper)
        self.run_logger = RunLogger(config.ai_log_csv)

    def run(self, decision_every_n_snapshots: int = 1, max_cycles: int | None = None):
        self.log.info("Starting EnergyPlus autonomous AI closed-loop control...")
        self.wrapper.start()

        import time
        cycle = 0
        snapshot_count = 0
        last_action = None

        time.sleep(0.5)

        while self.wrapper.is_running() or not self.wrapper.sensor_out.empty() or snapshot_count == 0:
            snapshot = self.wrapper.get_snapshot(block=True, timeout=15)
            if snapshot is None:
                if not self.wrapper.is_running() and self.wrapper.sensor_out.empty():
                    break
                self.log.warning("No snapshot received within timeout — checking if simulation ended.")
                continue

            snapshot_count += 1

            if snapshot_count == 1 or snapshot_count % decision_every_n_snapshots == 0:
                try:
                    action = reasoning.decide_action(
                        snapshot,
                        self.config.control_targets,
                        idf_path=self.config.idf_path,
                    )
                except Exception as e:
                    self.log.error(f"Reasoning cycle failed, applying safe fallback action: {e}")
                    action = reasoning._smart_bms_fallback(snapshot, self.config.control_targets, f"Exception: {e}")

                if action is not None:
                    self.wrapper.send_action(action)
                    last_action = action
                    self.log.info(
                        f"[t={snapshot.sim_time_hours:.2f}h] "
                        f"heat={action.heating_setpoint_c}°C cool={action.cooling_setpoint_c}°C "
                        f"| {action.note}"
                    )

            self.run_logger.log(snapshot, last_action)
            cycle += 1

            if max_cycles and cycle >= max_cycles:
                self.log.info(f"Reached max_cycles={max_cycles}, stopping early.")
                break

        self.wrapper.wait_until_finished(timeout=30)
        self.run_logger.close()
        self.log.info(f"Closed-loop simulation finished. {cycle} cycles logged to {self.config.ai_log_csv}")


if __name__ == "__main__":
    from src.utils.config import DEFAULT_CONFIG
    controller = ClosedLoopController(DEFAULT_CONFIG)
    controller.run()
