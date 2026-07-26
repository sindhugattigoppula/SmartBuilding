"""
comms_bus.py
Module 3a — Logging glue between simulation runs and the enterprise dashboard.

Logs comprehensive per-timestep telemetry (temperatures, RH, PMV, PPD, occupancy,
power draw breakdown, cost, carbon, tool execution traces, and setpoints)
to CSV files for baseline and AI runs.
"""

import csv
import json
import os
from src.utils.schemas import SensorSnapshot, ControlAction

COLUMNS = [
    "sim_time_hours",
    "outdoor_temp_c",
    "outdoor_rh",
    "facility_electricity_w",
    "heating_power_w",
    "cooling_power_w",
    "fan_power_w",
    "avg_zone_temp_c",
    "avg_zone_rh",
    "avg_pmv",
    "avg_ppd",
    "occupancy_count",
    "zone_temps_json",
    "zone_rh_json",
    "zone_pmv_json",
    "zone_ppd_json",
    "zone_occ_json",
    "heating_setpoint_c",
    "cooling_setpoint_c",
    "operating_cost_usd",
    "carbon_emissions_kg",
    "tool_calls_json",
    "note",
]


class RunLogger:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        self._file = open(csv_path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=COLUMNS)
        self._writer.writeheader()
        self._file.flush()

    def log(self, snapshot: SensorSnapshot, action: ControlAction = None):
        zone_temps = list(snapshot.zone_temps.values()) if snapshot.zone_temps else []
        rhs = list(snapshot.zone_rh.values()) if snapshot.zone_rh else []
        pmvs = list(snapshot.zone_pmv.values()) if snapshot.zone_pmv else []
        ppds = list(snapshot.zone_ppd.values()) if snapshot.zone_ppd else []
        occs = list(snapshot.zone_occupancy.values()) if snapshot.zone_occupancy else []

        tool_calls = action.tool_calls if action and action.tool_calls else []

        row = {
            "sim_time_hours": round(snapshot.sim_time_hours, 4),
            "outdoor_temp_c": round(snapshot.outdoor_temp, 2),
            "outdoor_rh": round(snapshot.outdoor_rh, 1),
            "facility_electricity_w": round(snapshot.facility_electricity_w, 1),
            "heating_power_w": round(snapshot.heating_power_w, 1),
            "cooling_power_w": round(snapshot.cooling_power_w, 1),
            "fan_power_w": round(snapshot.fan_power_w, 1),
            "avg_zone_temp_c": round(sum(zone_temps) / len(zone_temps), 2) if zone_temps else None,
            "avg_zone_rh": round(sum(rhs) / len(rhs), 1) if rhs else 50.0,
            "avg_pmv": round(sum(pmvs) / len(pmvs), 3) if pmvs else None,
            "avg_ppd": round(sum(ppds) / len(ppds), 1) if ppds else None,
            "occupancy_count": round(sum(occs), 1) if occs else 0.0,
            "zone_temps_json": json.dumps({k: round(v, 2) for k, v in snapshot.zone_temps.items()}),
            "zone_rh_json": json.dumps({k: round(v, 1) for k, v in snapshot.zone_rh.items()}),
            "zone_pmv_json": json.dumps({k: round(v, 3) for k, v in snapshot.zone_pmv.items()}),
            "zone_ppd_json": json.dumps({k: round(v, 1) for k, v in snapshot.zone_ppd.items()}),
            "zone_occ_json": json.dumps({k: round(v, 1) for k, v in snapshot.zone_occupancy.items()}),
            "heating_setpoint_c": action.heating_setpoint_c if action else None,
            "cooling_setpoint_c": action.cooling_setpoint_c if action else None,
            "operating_cost_usd": round(snapshot.operating_cost_usd, 4),
            "carbon_emissions_kg": round(snapshot.carbon_emissions_kg, 4),
            "tool_calls_json": json.dumps(tool_calls),
            "note": action.note if action else "",
        }
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        self._file.close()
