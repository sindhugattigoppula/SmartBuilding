"""
ep_wrapper.py
Module 1 — The Simulation Engine Interface

This wraps EnergyPlus's native Python API (pyenergyplus), NOT eppy.
Why: eppy only edits the .idf file BEFORE a run. This project needs a
closed loop, so we hook directly into the simulation's timestep callbacks
to read sensor values and write actuator values WHILE the simulation is
running. This is what makes "Forward Injection" (setpoints flowing back
into the live EnergyPlus instance) actually possible.

Responsibilities (maps directly to hackathon requirements):
  - Feedback (EnergyPlus -> AI): read live sensor variables each timestep
    and push a snapshot onto a thread-safe queue for the agent to consume.
  - Control Actions (AI -> EnergyPlus): pull the latest control action off
    a second queue and write it to EnergyPlus actuators before the next
    predictor step runs.
  - Forward Injection: because we write actuators inside the running
    simulation (not by editing the idf and restarting), setpoints take
    effect on the very next timestep.

Design note on actuators:
  Rather than depending on a specific HVAC template setup, this wrapper
  targets EMS-actuatable `Schedule:Constant` objects for heating/cooling
  setpoints (add SETPOINT_HEAT and SETPOINT_COOL Schedule:Constant objects
  to your idf, and point your Zone Thermostat / SetpointManager schedules
  at them). That keeps the wrapper reusable across different building
  models without hardcoding zone equipment types.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from pyenergyplus.api import EnergyPlusAPI


@dataclass
class SensorSnapshot:
    """One timestep's worth of building state, handed to the agent."""
    sim_time_hours: float
    zone_temps: dict          # {zone_name: deg C}
    zone_pmv: dict             # {zone_name: PMV index}
    outdoor_temp: float        # deg C
    facility_electricity_w: float
    warnings: list = field(default_factory=list)


@dataclass
class ControlAction:
    """One decision from the agent, applied on the next timestep."""
    heating_setpoint_c: Optional[float] = None
    cooling_setpoint_c: Optional[float] = None
    note: str = ""


class EnergyPlusWrapper:
    """
    Runs one EnergyPlus simulation on a background thread and exposes
    two thread-safe queues:
      sensor_out  -> agent reads SensorSnapshot objects
      action_in   -> agent writes ControlAction objects
    """

    def __init__(self, idf_path: str, epw_path: str, output_dir: str,
                 zone_names: list[str],
                 heat_sched_name: str = "SETPOINT_HEAT",
                 cool_sched_name: str = "SETPOINT_COOL"):
        self.idf_path = idf_path
        self.epw_path = epw_path
        self.output_dir = output_dir
        self.zone_names = zone_names
        self.heat_sched_name = heat_sched_name
        self.cool_sched_name = cool_sched_name

        self.api = EnergyPlusAPI()
        self.state = self.api.state_manager.new_state()

        self.sensor_out: "queue.Queue[SensorSnapshot]" = queue.Queue(maxsize=50)
        self.action_in: "queue.Queue[ControlAction]" = queue.Queue(maxsize=50)

        self._handles_ready = False
        self._h_zone_temp = {}
        self._h_zone_pmv = {}
        self._h_outdoor_temp = None
        self._h_facility_elec = None
        self._h_act_heat = None
        self._h_act_cool = None

        self._latest_action: Optional[ControlAction] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_flag = threading.Event()

    # ---------------------------------------------------------------- #
    # Handle setup (runs once, right after simulation data is ready)
    # ---------------------------------------------------------------- #
    def _init_handles(self, state):
        api = self.api
        for zname in self.zone_names:
            self._h_zone_temp[zname] = api.exchange.get_variable_handle(
                state, "Zone Mean Air Temperature", zname)
            self._h_zone_pmv[zname] = api.exchange.get_variable_handle(
                state, "Zone Thermal Comfort Fanger Model PMV", zname)

        self._h_outdoor_temp = api.exchange.get_variable_handle(
            state, "Site Outdoor Air Drybulb Temperature", "Environment")
        self._h_facility_elec = api.exchange.get_meter_handle(
            state, "Electricity:Facility")

        self._h_act_heat = api.exchange.get_actuator_handle(
            state, "Schedule:Constant", "Schedule Value", self.heat_sched_name)
        self._h_act_cool = api.exchange.get_actuator_handle(
            state, "Schedule:Constant", "Schedule Value", self.cool_sched_name)

        self._handles_ready = True

    # ---------------------------------------------------------------- #
    # Callback: read sensors, publish snapshot (Feedback step)
    # ---------------------------------------------------------------- #
    def _on_end_zone_timestep(self, state):
        api = self.api
        if not api.exchange.api_data_fully_ready(state):
            return
        if not self._handles_ready:
            self._init_handles(state)

        snapshot = SensorSnapshot(
            sim_time_hours=api.exchange.current_sim_time(state),
            zone_temps={z: api.exchange.get_variable_value(state, h)
                        for z, h in self._h_zone_temp.items()},
            zone_pmv={z: api.exchange.get_variable_value(state, h)
                      for z, h in self._h_zone_pmv.items()},
            outdoor_temp=api.exchange.get_variable_value(state, self._h_outdoor_temp),
            facility_electricity_w=api.exchange.get_meter_value(state, self._h_facility_elec),
        )

        # Non-blocking: drop oldest if the agent is still catching up rather
        # than ever stalling the simulation thread.
        if self.sensor_out.full():
            try:
                self.sensor_out.get_nowait()
            except queue.Empty:
                pass
        self.sensor_out.put_nowait(snapshot)

    # ---------------------------------------------------------------- #
    # Callback: write actuators (Control Action / Forward Injection step)
    # ---------------------------------------------------------------- #
    def _on_begin_timestep_before_predictor(self, state):
        api = self.api
        if not api.exchange.api_data_fully_ready(state) or not self._handles_ready:
            return

        # Drain the queue, keep only the most recent action.
        while not self.action_in.empty():
            try:
                self._latest_action = self.action_in.get_nowait()
            except queue.Empty:
                break

        if self._latest_action is None:
            return

        if self._latest_action.heating_setpoint_c is not None:
            api.exchange.set_actuator_value(
                state, self._h_act_heat, self._latest_action.heating_setpoint_c)
        if self._latest_action.cooling_setpoint_c is not None:
            api.exchange.set_actuator_value(
                state, self._h_act_cool, self._latest_action.cooling_setpoint_c)

    # ---------------------------------------------------------------- #
    # Lifecycle
    # ---------------------------------------------------------------- #
    def _run(self):
        api = self.api
        api.runtime.callback_end_zone_timestep_after_zone_reporting(
            self.state, self._on_end_zone_timestep)
        api.runtime.callback_begin_zone_timestep_before_set_current_weather(
            self.state, self._on_begin_timestep_before_predictor)

        argv = [
            "-w", self.epw_path,
            "-d", self.output_dir,
            "-r",
            self.idf_path,
        ]
        api.runtime.run_energyplus(self.state, argv)

    def start(self):
        """Launch the simulation on a background thread (non-blocking)."""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wait_until_finished(self, timeout: Optional[float] = None):
        if self._thread:
            self._thread.join(timeout=timeout)

    def send_action(self, action: ControlAction):
        """Called by the orchestrator to push the agent's decision in."""
        if self.action_in.full():
            try:
                self.action_in.get_nowait()
            except queue.Empty:
                pass
        self.action_in.put_nowait(action)

    def get_snapshot(self, block: bool = True, timeout: float = 5.0) -> Optional[SensorSnapshot]:
        """Called by the orchestrator to pull the latest sensor reading."""
        try:
            return self.sensor_out.get(block=block, timeout=timeout)
        except queue.Empty:
            return None


if __name__ == "__main__":
    # Smoke test: run a baseline pass with no control actions injected,
    # just to confirm handles resolve and the queue fills up.
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--idf", required=True)
    parser.add_argument("--epw", required=True)
    parser.add_argument("--out", default="./data/baseline_run")
    parser.add_argument("--zones", nargs="+", required=True)
    args = parser.parse_args()

    ep = EnergyPlusWrapper(args.idf, args.epw, args.out, args.zones)
    ep.start()

    seen = 0
    while ep.is_running() and seen < 10:
        snap = ep.get_snapshot(timeout=10)
        if snap:
            seen += 1
            print(f"[t={snap.sim_time_hours:.2f}h] "
                  f"zone_temps={snap.zone_temps} "
                  f"outdoor={snap.outdoor_temp:.1f}C "
                  f"elec={snap.facility_electricity_w:.0f}W")

    ep.wait_until_finished()
    print("Simulation finished.")
