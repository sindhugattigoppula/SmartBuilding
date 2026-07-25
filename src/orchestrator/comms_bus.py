"""
comms_bus.py
Module 3a — The shared logging glue between the simulation loop and the
dashboard. Every cycle (baseline or AI), one row gets written here. The
dashboard (Module 4) reads these CSVs — this file is the contract between
them, so its column names must never change without updating data_export.py.
"""

import csv
import os
from src.utils.schemas import SensorSnapshot, ControlAction

COLUMNS = [
    "sim_time_hours", "outdoor_temp_c", "facility_electricity_w",
    "avg_zone_temp_c", "avg_pmv", "heating_setpoint_c", "cooling_setpoint_c", "note",
]


class RunLogger:
    """Appends one row per control cycle to a CSV file, flushing as it goes
    so a crash mid-run still leaves usable partial data — important for
    the 'robustness over an extended horizon' grading criterion."""

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        self._file = open(csv_path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=COLUMNS)
        self._writer.writeheader()

    def log(self, snapshot: SensorSnapshot, action: ControlAction = None):
        zone_temps = list(snapshot.zone_temps.values())
        pmvs = list(snapshot.zone_pmv.values())
        row = {
            "sim_time_hours": round(snapshot.sim_time_hours, 4),
            "outdoor_temp_c": round(snapshot.outdoor_temp, 2),
            "facility_electricity_w": round(snapshot.facility_electricity_w, 1),
            "avg_zone_temp_c": round(sum(zone_temps) / len(zone_temps), 2) if zone_temps else None,
            "avg_pmv": round(sum(pmvs) / len(pmvs), 3) if pmvs else None,
            "heating_setpoint_c": action.heating_setpoint_c if action else None,
            "cooling_setpoint_c": action.cooling_setpoint_c if action else None,
            "note": action.note if action else "",
        }
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        self._file.close()
