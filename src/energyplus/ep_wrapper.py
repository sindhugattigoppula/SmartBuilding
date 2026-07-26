"""
ep_wrapper.py
Module 1 — EnergyPlus Runtime API Interface (idf-agnostic)

Closed-loop timestep callback engine interfacing directly with EnergyPlus C++ API.
Collects real-time building state telemetry (temperatures, relative humidity,
occupancy, PMV, PPD, outdoor weather, electricity demand, heating, cooling, fan power,
operating costs, carbon emissions) and executes setpoint actions dynamically.
"""

from __future__ import annotations
import os
import sys
import queue
import threading
from typing import Optional, Dict, List

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

ENERGYPLUS_PATH = r"C:\EnergyPlusV26-1-0"
if ENERGYPLUS_PATH not in sys.path:
    sys.path.insert(0, ENERGYPLUS_PATH)

from pyenergyplus.api import EnergyPlusAPI
from src.utils.schemas import SensorSnapshot, ControlAction
from src.utils.logger import get_logger
from src.energyplus.idf_introspect import introspect
from src.agent.pmv_calculator import calculate_pmv_ppd


class EnergyPlusWrapper:
    """
    Runs EnergyPlus on a background thread and exposes thread-safe queues:
      sensor_out  -> agent reads SensorSnapshot objects
      action_in   -> agent writes ControlAction objects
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
            f"FANGER comfort model {'detected' if self.has_fanger_comfort else 'NOT detected — will use ISO 7730 fallback'}."
        )

        self.api = EnergyPlusAPI()
        self.state = self.api.state_manager.new_state()

        self.sensor_out: "queue.Queue[SensorSnapshot]" = queue.Queue(maxsize=100)
        self.action_in: "queue.Queue[ControlAction]" = queue.Queue(maxsize=100)

        self._handles_ready = False
        self._handle_attempts = 0

        self._h_zone_temp: Dict[str, int] = {}
        self._h_zone_rh: Dict[str, int] = {}
        self._h_zone_pmv: Dict[str, int] = {}
        self._h_zone_ppd: Dict[str, int] = {}
        self._h_zone_occ: Dict[str, int] = {}

        self._h_outdoor_temp = -1
        self._h_outdoor_rh = -1

        self._h_facility_elec = -1
        self._h_heating_elec = -1
        self._h_cooling_elec = -1
        self._h_fans_elec = -1

        self._h_act_heat: Dict[str, int] = {}
        self._h_act_cool: Dict[str, int] = {}

        self._latest_action: Optional[ControlAction] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_flag = threading.Event()

    def _init_handles(self, state):
        api = self.api
        pending = 0

        for zname in self.zone_names:
            if self._h_zone_temp.get(zname, -1) == -1:
                h = api.exchange.get_variable_handle(state, "Zone Mean Air Temperature", zname)
                self._h_zone_temp[zname] = h
                if h == -1:
                    pending += 1

            if self._h_zone_rh.get(zname, -1) == -1:
                h = api.exchange.get_variable_handle(state, "Zone Air Relative Humidity", zname)
                self._h_zone_rh[zname] = h

            if self.has_fanger_comfort:
                if self._h_zone_pmv.get(zname, -1) == -1:
                    self._h_zone_pmv[zname] = api.exchange.get_variable_handle(
                        state, "Zone Thermal Comfort Fanger Model PMV", zname)
                if self._h_zone_ppd.get(zname, -1) == -1:
                    self._h_zone_ppd[zname] = api.exchange.get_variable_handle(
                        state, "Zone Thermal Comfort Fanger Model PPD", zname)

            if self._h_zone_occ.get(zname, -1) == -1:
                self._h_zone_occ[zname] = api.exchange.get_variable_handle(
                    state, "Zone People Occupant Count", zname)

            if self._h_act_heat.get(zname, -1) == -1:
                self._h_act_heat[zname] = api.exchange.get_actuator_handle(
                    state, "Zone Temperature Control", "Heating Setpoint", zname)

            if self._h_act_cool.get(zname, -1) == -1:
                self._h_act_cool[zname] = api.exchange.get_actuator_handle(
                    state, "Zone Temperature Control", "Cooling Setpoint", zname)

        if self._h_outdoor_temp == -1:
            self._h_outdoor_temp = api.exchange.get_variable_handle(
                state, "Site Outdoor Air Drybulb Temperature", "Environment")
            if self._h_outdoor_temp == -1:
                pending += 1

        if self._h_outdoor_rh == -1:
            self._h_outdoor_rh = api.exchange.get_variable_handle(
                state, "Site Outdoor Air Relative Humidity", "Environment")

        # Meter handle lookups with fallback choices
        if self._h_facility_elec == -1:
            for meter_name in ["Electricity:Facility", "Electricity:Building", "Electricity:HVAC"]:
                h = api.exchange.get_meter_handle(state, meter_name)
                if h != -1:
                    self._h_facility_elec = h
                    break

        if self._h_heating_elec == -1:
            self._h_heating_elec = api.exchange.get_meter_handle(state, "Heating:Electricity")

        if self._h_cooling_elec == -1:
            self._h_cooling_elec = api.exchange.get_meter_handle(state, "Cooling:Electricity")

        if self._h_fans_elec == -1:
            self._h_fans_elec = api.exchange.get_meter_handle(state, "Fans:Electricity")

        self._handle_attempts += 1

        if pending == 0:
            self._handles_ready = True
            n_heat = sum(1 for h in self._h_act_heat.values() if h != -1)
            n_cool = sum(1 for h in self._h_act_cool.values() if h != -1)
            self.log.info(
                f"All primary handles resolved after {self._handle_attempts} attempt(s). "
                f"Actuatable zones: {n_heat} heating, {n_cool} cooling."
            )
        elif self._handle_attempts >= 200:
            self._handles_ready = True
            self.log.error(
                f"Gave up handle retries after {self._handle_attempts} attempts."
            )

    def _on_end_zone_timestep(self, state):
        api = self.api

        if not api.exchange.api_data_fully_ready(state):
            return

        if not self._handles_ready:
            self._init_handles(state)

        # 1. Read zone temperatures
        zone_temps = {}
        for z, h in self._h_zone_temp.items():
            if h != -1:
                zone_temps[z] = api.exchange.get_variable_value(state, h)

        # 2. Read zone relative humidity
        zone_rh = {}
        for z, h in self._h_zone_rh.items():
            if h != -1:
                val = api.exchange.get_variable_value(state, h)
                zone_rh[z] = max(10.0, min(100.0, val)) if val is not None else 50.0

        # 3. Read zone occupancy count
        zone_occ = {}
        for z, h in self._h_zone_occ.items():
            if h != -1:
                val = api.exchange.get_variable_value(state, h)
                zone_occ[z] = max(0.0, val) if val is not None else 0.0

        # 4. Read or calculate PMV & PPD
        zone_pmv = {}
        zone_ppd = {}
        for z, ta in zone_temps.items():
            rh_val = zone_rh.get(z, 50.0)
            pmv_val = None
            ppd_val = None

            if self.has_fanger_comfort:
                h_pmv = self._h_zone_pmv.get(z, -1)
                h_ppd = self._h_zone_ppd.get(z, -1)
                if h_pmv != -1:
                    pmv_val = api.exchange.get_variable_value(state, h_pmv)
                if h_ppd != -1:
                    ppd_val = api.exchange.get_variable_value(state, h_ppd)

            # Fall back to ISO 7730 Fanger calculation engine if native value missing
            if pmv_val is None or abs(pmv_val) < 1e-6 and ppd_val is None:
                calc_pmv, calc_ppd = calculate_pmv_ppd(ta=ta, tr=ta, rh=rh_val, vel=0.1, met=1.1, clo=0.7)
                pmv_val = calc_pmv
                ppd_val = calc_ppd

            zone_pmv[z] = round(pmv_val, 3) if pmv_val is not None else 0.0
            zone_ppd[z] = round(ppd_val, 1) if ppd_val is not None else 5.0

        # 5. Outdoor weather
        outdoor_temp = api.exchange.get_variable_value(state, self._h_outdoor_temp) if self._h_outdoor_temp != -1 else 20.0
        outdoor_rh = api.exchange.get_variable_value(state, self._h_outdoor_rh) if self._h_outdoor_rh != -1 else 50.0

        # 6. Meter readings (EnergyPlus returns cumulative Joules for the timestep)
        try:
            dt_hours = api.exchange.zone_time_step(state)
        except Exception:
            dt_hours = 0.25
        dt_seconds = (dt_hours * 3600.0) if (dt_hours and dt_hours > 0) else 900.0

        def meter_to_watts(h):
            if h == -1:
                return 0.0
            j = api.exchange.get_meter_value(state, h)
            return max(0.0, j / dt_seconds)

        elec_w = meter_to_watts(self._h_facility_elec)
        heat_w = meter_to_watts(self._h_heating_elec)
        cool_w = meter_to_watts(self._h_cooling_elec)
        fan_w = meter_to_watts(self._h_fans_elec)

        operating_cost = (elec_w / 1000.0) * dt_hours * 0.15
        carbon_emissions = (elec_w / 1000.0) * dt_hours * 0.417

        # 7. Create comprehensive sensor snapshot
        snapshot = SensorSnapshot(
            sim_time_hours=api.exchange.current_sim_time(state),
            zone_temps=zone_temps,
            zone_pmv=zone_pmv,
            zone_ppd=zone_ppd,
            zone_rh=zone_rh,
            zone_occupancy=zone_occ,
            outdoor_temp=outdoor_temp,
            outdoor_rh=outdoor_rh,
            facility_electricity_w=elec_w,
            heating_power_w=heat_w,
            cooling_power_w=cool_w,
            fan_power_w=fan_w,
            operating_cost_usd=operating_cost,
            carbon_emissions_kg=carbon_emissions,
        )

        if self.sensor_out.full():
            try:
                self.sensor_out.get_nowait()
            except queue.Empty:
                pass

        self.sensor_out.put_nowait(snapshot)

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

    def _request_variables(self):
        api = self.api
        for zname in self.zone_names:
            api.exchange.request_variable(self.state, "Zone Mean Air Temperature", zname)
            api.exchange.request_variable(self.state, "Zone Air Relative Humidity", zname)
            api.exchange.request_variable(self.state, "Zone People Occupant Count", zname)
            if self.has_fanger_comfort:
                api.exchange.request_variable(self.state, "Zone Thermal Comfort Fanger Model PMV", zname)
                api.exchange.request_variable(self.state, "Zone Thermal Comfort Fanger Model PPD", zname)
        api.exchange.request_variable(self.state, "Site Outdoor Air Drybulb Temperature", "Environment")
        api.exchange.request_variable(self.state, "Site Outdoor Air Relative Humidity", "Environment")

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
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wait_until_finished(self, timeout: Optional[float] = None):
        if self._thread:
            self._thread.join(timeout=timeout)

    def send_action(self, action: ControlAction):
        if self.action_in.full():
            try:
                self.action_in.get_nowait()
            except queue.Empty:
                pass
        self.action_in.put_nowait(action)

    def get_snapshot(self, block: bool = True, timeout: float = 5.0) -> Optional[SensorSnapshot]:
        try:
            return self.sensor_out.get(block=block, timeout=timeout)
        except queue.Empty:
            return None
