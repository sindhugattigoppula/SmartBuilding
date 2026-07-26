"""
ep_wrapper.py
Module 1 — The Simulation Engine Interface (idf-agnostic)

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

IDF-AGNOSTIC DESIGN (this is the important part):
  Earlier versions required zone names AND custom Schedule:Constant
  objects (SETPOINT_HEAT/SETPOINT_COOL) hand-added to every idf — meaning
  swapping buildings meant re-editing the model. This version instead:

  1. Auto-discovers zone names straight from the idf text via
     idf_introspect.py — no zone list needs to be passed in.
  2. Uses EnergyPlus's built-in "Zone Temperature Control" actuator
     (control types "Heating Setpoint" / "Cooling Setpoint"), which is
     automatically available on ANY zone with a normal thermostat
     (ZoneControl:Thermostat + ThermostatSetpoint:*). No custom schedule
     objects, no idf editing, works the same on a 1-zone or 50-zone model.
  3. Calls request_variable() for PMV and zone temperature BEFORE the run
     starts, so it doesn't matter whether the idf's own Output:Variable
     statements happen to include them — we ask EnergyPlus for them
     ourselves. PMV is skipped gracefully for buildings that never enable
     the FANGER comfort model (idf_introspect detects this up front).
  4. Every handle lookup retries every timestep until valid instead of
     caching a first-attempt failure forever.

  Net effect: point RunConfig at a totally different .idf and everything
  else — sensing, actuation, logging, dashboard — keeps working with zero
  code changes.
"""

from __future__ import annotations
import os

print("=" * 60)
print("EP_WRAPPER LOADED")
print(__file__)
print("=" * 60)

import queue
import threading
from typing import Optional


# Shared dataclasses live in utils/schemas.py so Module 2 (the agent) can
# import them without needing pyenergyplus installed.
import sys
import os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# -----------------------------
# EnergyPlus installation path
# Change this if your EnergyPlus is installed elsewhere
# -----------------------------
ENERGYPLUS_PATH = r"C:\EnergyPlusV26-1-0"

if ENERGYPLUS_PATH not in sys.path:
    sys.path.insert(0, ENERGYPLUS_PATH)
from pyenergyplus.api import EnergyPlusAPI
from src.utils.schemas import SensorSnapshot, ControlAction  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402
from src.energyplus.idf_introspect import introspect  # noqa: E402


class EnergyPlusWrapper:
    """
    Runs one EnergyPlus simulation on a background thread and exposes
    two thread-safe queues:
      sensor_out  -> agent reads SensorSnapshot objects
      action_in   -> agent writes ControlAction objects

    zone_names is now OPTIONAL — leave it None and the wrapper reads the
    idf itself to find every zone. Pass a list only if you want to
    restrict control/sensing to a subset of zones.
    """

    def __init__(self, idf_path: str, epw_path: str, output_dir: str,
                 zone_names: Optional[list] = None):
        self.idf_path = idf_path
        self.epw_path = epw_path
        self.output_dir = output_dir
        self.log = get_logger("ep_wrapper")

        building = introspect(idf_path)
        self.zone_names = zone_names or building.zone_names
        self.has_fanger_comfort = building.has_fanger_comfort
        self.log.info(
            f"Building introspection: {len(self.zone_names)} zones found "
            f"({', '.join(self.zone_names[:6])}{'...' if len(self.zone_names) > 6 else ''}). "
            f"FANGER comfort model {'detected' if self.has_fanger_comfort else 'NOT detected — PMV will be skipped'}."
        )

        self.api = EnergyPlusAPI()
        self.state = self.api.state_manager.new_state()

        self.sensor_out: "queue.Queue[SensorSnapshot]" = queue.Queue(maxsize=50)
        self.action_in: "queue.Queue[ControlAction]" = queue.Queue(maxsize=50)

        self._handles_ready = False
        self._handle_attempts = 0
        self._h_zone_temp = {}
        self._h_zone_pmv = {}
        self._h_outdoor_temp = None
        self._h_facility_elec = None
        # Per-zone actuators now (was one global schedule pair before) —
        # a zone using single-setpoint cooling only (no heating) will
        # simply never get a valid heating handle, and that's fine.
        self._h_act_heat = {}
        self._h_act_cool = {}

        self._latest_action: Optional[ControlAction] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_flag = threading.Event()

    # ---------------------------------------------------------------- #
    # Handle setup — retries every timestep until every handle resolves.
    #
    # Handles are looked up individually and cached only once they're
    # valid (!= -1). A handle that isn't available on THIS building
    # (e.g. no heating setpoint on a cooling-only zone) will just stay
    # -1 forever and get skipped everywhere downstream — it will never
    # block the other handles from becoming ready.
    # ---------------------------------------------------------------- #
    def _init_handles(self, state):
        print(">>>>>>>> ENTERED _init_handles() <<<<<<<<")
        api = self.api
        pending = 0

        for zname in self.zone_names:
            if self._h_zone_temp.get(zname, -1) == -1:
                h = api.exchange.get_variable_handle(state, "Zone Mean Air Temperature", zname)
                self._h_zone_temp[zname] = h
                if h == -1:
                    pending += 1

            if self.has_fanger_comfort and self._h_zone_pmv.get(zname, -1) == -1:
                h = api.exchange.get_variable_handle(state, "Zone Thermal Comfort Fanger Model PMV", zname)
                self._h_zone_pmv[zname] = h
                if h == -1:
                    pending += 1

            if self._h_act_heat.get(zname, -1) == -1:
                h = api.exchange.get_actuator_handle(
                    state, "Zone Temperature Control", "Heating Setpoint", zname)
                self._h_act_heat[zname] = h
                # Not counted toward `pending` — some zones legitimately
                # have no heating control (cooling-only), so -1 here can
                # be a permanent, correct answer, not a failure to retry.

            if self._h_act_cool.get(zname, -1) == -1:
                h = api.exchange.get_actuator_handle(
                    state, "Zone Temperature Control", "Cooling Setpoint", zname)
                self._h_act_cool[zname] = h

        if self._h_outdoor_temp is None or self._h_outdoor_temp == -1:
            self._h_outdoor_temp = api.exchange.get_variable_handle(
                state, "Site Outdoor Air Drybulb Temperature", "Environment")
            if self._h_outdoor_temp == -1:
                pending += 1

        if self._h_facility_elec is None or self._h_facility_elec == -1:

            self._h_facility_elec = api.exchange.get_meter_handle(
                state,
                "Electricity:Building"
            )
            print("=" * 60)
            print("Facility meter handle:", self._h_facility_elec)
            print("=" * 60)
            if self._h_facility_elec == -1:
                pending += 1
        if self._handle_attempts == 0:
            with open("debug_handles.txt", "w") as f:
                f.write("=" * 60 + "\n")
                f.write(f"Zone Temp Handles: {self._h_zone_temp}\n")
                f.write(f"PMV Handles: {self._h_zone_pmv}\n")
                f.write(f"Heat Handles: {self._h_act_heat}\n")
                f.write(f"Cool Handles: {self._h_act_cool}\n")
                f.write(f"Outdoor Handle: {self._h_outdoor_temp}\n")
                f.write(f"Facility Handle: {self._h_facility_elec}\n")
                f.write(f"Pending: {pending}\n")
                f.write("=" * 60 + "\n")
        self._handle_attempts += 1

        if pending == 0:
            self._handles_ready = True
            n_heat = sum(1 for h in self._h_act_heat.values() if h != -1)
            n_cool = sum(1 for h in self._h_act_cool.values() if h != -1)
            self.log.info(
                f"All handles resolved after {self._handle_attempts} attempt(s). "
                f"Actuatable zones: {n_heat} heating, {n_cool} cooling."
            )
        elif self._handle_attempts >= 200:
            self._handles_ready = True  # stop retrying, don't hang forever
            self.log.error(
                f"Gave up after {self._handle_attempts} attempts — {pending} sensor handle(s) "
                f"never resolved and will read as 0 for the rest of this run. Check that this "
                f"idf actually contains the zones/meters/variables being requested."
            )

    # ---------------------------------------------------------------- #
    # Callback: read sensors, publish snapshot (Feedback step)
    # ---------------------------------------------------------------- #
    def _on_end_zone_timestep(self, state):
        api = self.api

        if not api.exchange.api_data_fully_ready(state):
            return

        if not self._handles_ready:
            self._init_handles(state)

        # Read PMV values
        zone_pmv = {}
        if self.has_fanger_comfort:
            for z, h in self._h_zone_pmv.items():
                if h != -1:
                    zone_pmv[z] = api.exchange.get_variable_value(state, h)

        # Read electricity meter
        elec = 0.0
        if self._h_facility_elec != -1:
            elec = api.exchange.get_meter_value(state, self._h_facility_elec)

        print(f"Meter handle = {self._h_facility_elec}, Meter value = {elec}")

        # Create sensor snapshot
        snapshot = SensorSnapshot(
            sim_time_hours=api.exchange.current_sim_time(state),
            zone_temps={
                z: api.exchange.get_variable_value(state, h)
                for z, h in self._h_zone_temp.items()
                if h != -1
            },
            zone_pmv=zone_pmv,
            outdoor_temp=(
                api.exchange.get_variable_value(state, self._h_outdoor_temp)
                if self._h_outdoor_temp != -1
                else 0.0
            ),
            facility_electricity_w=elec,
        )

        # Don't let the queue block the simulation
        if self.sensor_out.full():
            try:
                self.sensor_out.get_nowait()
            except queue.Empty:
                pass

        self.sensor_out.put_nowait(snapshot)
    # def _on_end_zone_timestep(self, state):
    #     api = self.api
    #     if not api.exchange.api_data_fully_ready(state):
    #         return

    #     if not self._handles_ready:
    #         self._init_handles(state)
    #     zone_pmv = {}
    #     if self.has_fanger_comfort:
    #         for z, h in self._h_zone_pmv.items():
    #             if h != -1:
    #                 zone_pmv[z] = api.exchange.get_variable_value(state, h)

    #     snapshot = SensorSnapshot(
    #         sim_time_hours=api.exchange.current_sim_time(state),
    #         zone_temps={z: api.exchange.get_variable_value(state, h)
    #                     for z, h in self._h_zone_temp.items() if h != -1},
    #         zone_pmv=zone_pmv,
    #         outdoor_temp=api.exchange.get_variable_value(state, self._h_outdoor_temp)
    #                      if self._h_outdoor_temp != -1 else 0.0,
    #         facility_electricity_w=api.exchange.get_meter_value(state, self._h_facility_elec)
    #                                 if self._h_facility_elec != -1 else 0.0,
    #     )

    #     # Non-blocking: drop oldest if the agent is still catching up rather
    #     # than ever stalling the simulation thread.
    #     if self.sensor_out.full():
    #         try:
    #             self.sensor_out.get_nowait()
    #         except queue.Empty:
    #             pass
    #     # print(
    #     #     f"Callback fired: t={snapshot.sim_time_hours:.2f}, "
    #     #     f"queue={self.sensor_out.qsize()}"
    #     # )
    #     self.sensor_out.put_nowait(snapshot)

    # ---------------------------------------------------------------- #
    # Callback: write actuators (Control Action / Forward Injection step)
    # Applies the same building-wide setpoint to every zone that has a
    # valid actuator for it — zones without one (e.g. unconditioned
    # plenums, cooling-only spaces) are silently skipped, not an error.
    # ---------------------------------------------------------------- #
    def _on_begin_timestep_before_predictor(self, state):
        api = self.api
        if not api.exchange.api_data_fully_ready(state) or not self._handles_ready:
            return

        while not self.action_in.empty():
            try:
                self._latest_action = self.action_in.get_nowait()
            except queue.Empty:
                break

        if self._latest_action is None:
            return

        if self._latest_action.heating_setpoint_c is not None:
            for zname, h in self._h_act_heat.items():
                if h != -1:
                    api.exchange.set_actuator_value(state, h, self._latest_action.heating_setpoint_c)

        if self._latest_action.cooling_setpoint_c is not None:
            for zname, h in self._h_act_cool.items():
                if h != -1:
                    api.exchange.set_actuator_value(state, h, self._latest_action.cooling_setpoint_c)

    # ---------------------------------------------------------------- #
    # Lifecycle
    # ---------------------------------------------------------------- #
    def _request_variables(self):
        """
        Ask EnergyPlus to make these variables available via the API,
        regardless of whether the idf's own Output:Variable statements
        include them. Must be called before run_energyplus() starts.
        """
        api = self.api
        for zname in self.zone_names:
            api.exchange.request_variable(self.state, "Zone Mean Air Temperature", zname)
            if self.has_fanger_comfort:
                api.exchange.request_variable(self.state, "Zone Thermal Comfort Fanger Model PMV", zname)
        api.exchange.request_variable(self.state, "Site Outdoor Air Drybulb Temperature", "Environment")

    def _run(self):
        api = self.api
        self._request_variables()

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

    # def get_snapshot(self, block: bool = True, timeout: float = 5.0) -> Optional[SensorSnapshot]:
    #     """Called by the orchestrator to pull the latest sensor reading."""
    #     try:
    #         return self.sensor_out.get(block=block, timeout=timeout)
    #     except queue.Empty:
    #         return None
    # def get_snapshot(self, block=True, timeout=5.0):
    #     try:
    #         snap = self.sensor_out.get(block=block, timeout=timeout)
    #         print(
    #             f"Consumed t={snap.sim_time_hours:.2f}, "
    #             f"remaining={self.sensor_out.qsize()}"
    #         )
    #         return snap
    #     except queue.Empty:
    #         return None
    def get_snapshot(self, block=True, timeout=5.0):
        try:
            snap = self.sensor_out.get(block=block, timeout=timeout)

            print("Electricity in snapshot:", snap.facility_electricity_w)

            return snap
        except queue.Empty:
            return None


if __name__ == "__main__":
    # Smoke test: run any idf with zero configuration and confirm zones,
    # handles, and data all resolve correctly.
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--idf", required=True)
    parser.add_argument("--epw", required=True)
    parser.add_argument("--out", default="./data/baseline_run")
    args = parser.parse_args()

    ep = EnergyPlusWrapper(args.idf, args.epw, args.out)
    ep.start()

    seen = 0
    while ep.is_running() and seen < 10:
        snap = ep.get_snapshot(timeout=10)
        if snap:
            seen += 1
            print(f"[t={snap.sim_time_hours:.2f}h] "
                  f"zone_temps={snap.zone_temps} "
                  f"pmv={snap.zone_pmv} "
                  f"outdoor={snap.outdoor_temp:.1f}C "
                  f"elec={snap.facility_electricity_w:.0f}W")

    ep.wait_until_finished()
    print("Simulation finished.")
