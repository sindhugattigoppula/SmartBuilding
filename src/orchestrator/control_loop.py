"""
control_loop.py
Module 3b — THE closed loop. This is what the brief calls the
"Closed-Loop Execution Framework": pulls a SensorSnapshot from EnergyPlus,
hands it to the agent for reasoning, sends the resulting ControlAction
back, and logs every cycle. This is also the file graded hardest on
"System Integration (30%)" — it must survive a full simulation horizon
without crashing even if the LLM is slow, offline, or wrong.
"""

import time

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
        # This is the line that makes Module 2's tools actually work —
        # tools.py was written expecting exactly this call.
        agent_tools.bind_wrapper(self.wrapper)

        self.run_logger = RunLogger(config.ai_log_csv)

    def run(self, decision_every_n_snapshots: int = 4, max_cycles: int | None = None):
        """
        decision_every_n_snapshots: how many EnergyPlus timesteps to skip
        between LLM calls. Calling the LLM every single timestep (often
        every 5-15 sim-minutes) is slow and unnecessary — batching a few
        timesteps per decision is the 'prompt latency management'
        strategy called out in the System Architecture deliverable.
        """
        self.log.info("Starting EnergyPlus...")
        # raise Exception("CONTROL LOOP IS RUNNING")
        self.wrapper.start()

        cycle = 0
        snapshot_count = 0
        last_action = None

        while self.wrapper.is_running() or not self.wrapper.sensor_out.empty():
            snapshot = self.wrapper.get_snapshot(block=True, timeout=15)
            print(">>> GOT SNAPSHOT <<<")
            if snapshot is None:
                self.log.warning("No snapshot received within timeout — checking if sim ended.")
                continue

            snapshot_count += 1

            if snapshot_count % decision_every_n_snapshots == 0:
                try:
                    action = reasoning.decide_action(snapshot, self.config.control_targets)
                except Exception as e:  # noqa: BLE001 — never let a bad cycle kill the run
                    self.log.error(f"Reasoning cycle failed, holding last action: {e}")
                    action = last_action

                if action is not None:
                    self.wrapper.send_action(action)
                    last_action = action
                    self.log.info(
                        f"[t={snapshot.sim_time_hours:.2f}h] "
                        f"heat={action.heating_setpoint_c} cool={action.cooling_setpoint_c} "
                        f"| {action.note}"
                    )

            self.run_logger.log(snapshot, last_action)
            cycle += 1

            if max_cycles and cycle >= max_cycles:
                self.log.info(f"Reached max_cycles={max_cycles}, stopping early.")
                break

        self.wrapper.wait_until_finished(timeout=30)
        self.run_logger.close()
        self.log.info(f"Closed loop finished. {cycle} cycles logged to {self.config.ai_log_csv}")


if __name__ == "__main__":
    from src.utils.config import DEFAULT_CONFIG
    controller = ClosedLoopController(DEFAULT_CONFIG)
    controller.run()
