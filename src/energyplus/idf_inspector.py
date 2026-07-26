"""
idf_inspector.py
Module 1b — Building-agnostic IDF discovery + auto-patch layer.

PROBLEM THIS SOLVES
--------------------
The original PoC hardcoded zone names, schedule names, and a manual
patch_idf.py step tied to one specific building (SmallOffice_CentralDOAS).
That means swapping in a different .idf (a different building, a different
weather file, a different HVAC template) required editing config.py and
re-running a bespoke script by hand.

This module makes the pipeline building-agnostic:
  1. discover(idf_path)      -> reads ANY idf with plain-text parsing
                                 (no IDD file needed) and returns every
                                 Zone name, every thermostat's heating/
                                 cooling setpoint schedule reference, and
                                 whether the PMV output + electricity
                                 meter are already being requested.
  2. auto_patch(idf_path)    -> writes a *_patched.idf next to the
                                 original (never overwrites it) that:
                                   - converts every discovered heating/
                                     cooling Schedule:Compact setpoint
                                     schedule to an EMS-actuatable
                                     Schedule:Constant, keeping the same
                                     name (so ThermostatSetpoint objects
                                     don't need to change)
                                   - if a building has NO recognizable
                                     dual-setpoint thermostat at all, it
                                     synthesizes one generic pair of
                                     actuatable schedules
                                     (ECOLOOP_HEAT_SP / ECOLOOP_COOL_SP)
                                     so the loop still has something to
                                     write to
                                   - adds the PMV output variable and the
                                     Electricity:Facility meter requests
                                     if they aren't already present
  3. build_run_profile(idf)  -> single call used by config.py / the
                                 dashboard: returns everything
                                 EnergyPlusWrapper needs (idf_path,
                                 zone_names, heat_sched_name,
                                 cool_sched_name) for whatever idf file
                                 was handed to it.

Pure regex/text based on purpose: EnergyPlus idf files are a well-defined,
line-oriented, comma/semicolon delimited format, and parsing them this way
avoids requiring eppy's IDD schema file to be present/matched to the exact
EnergyPlus version, which is a common source of breakage across machines.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field


# --------------------------------------------------------------------- #
# Low-level object extraction
# --------------------------------------------------------------------- #
_OBJ_RE_CACHE: dict[str, re.Pattern] = {}


def _strip_comments(text: str) -> str:
    # idf "!" comments run to end of line; strip them but keep line breaks
    # so downstream regexes that anchor on "Schedule:Compact,\s*\r?\n" etc.
    # still work.
    return re.sub(r"!.*", "", text)


def _iter_objects(text: str, obj_type: str):
    """Yield (full_match_text, [field values...]) for every object of
    obj_type in the idf. Field 0 is always the object type itself."""
    pattern = _OBJ_RE_CACHE.get(obj_type)
    if pattern is None:
        # Anchored to start-of-line (idf objects always begin a new line)
        # so "Zone," never accidentally matches inside "Sizing:Zone," or
        # "ZoneList,". Case-insensitive per the idf spec.
        pattern = re.compile(
            r"(?im)^[ \t]*" + re.escape(obj_type) + r"\s*,(.*?);", re.DOTALL
        )
        _OBJ_RE_CACHE[obj_type] = pattern
    for m in pattern.finditer(text):
        raw_fields = m.group(1)
        fields = [f.strip() for f in raw_fields.split(",")]
        yield m.group(0), fields


@dataclass
class ThermostatRef:
    zone_or_control_name: str
    heat_sched: str | None
    cool_sched: str | None


@dataclass
class IdfProfile:
    idf_path: str
    zone_names: list[str] = field(default_factory=list)
    heat_sched_name: str | None = None
    cool_sched_name: str | None = None
    heat_sched_is_actuatable: bool = False
    cool_sched_is_actuatable: bool = False
    has_pmv_output: bool = False
    has_electricity_meter: bool = False
    synthesized_setpoints: bool = False


# --------------------------------------------------------------------- #
# discover()
# --------------------------------------------------------------------- #
def discover(idf_path: str) -> IdfProfile:
    with open(idf_path, "r", errors="ignore") as f:
        raw = f.read()
    text = _strip_comments(raw)

    profile = IdfProfile(idf_path=idf_path)

    # --- Zones -------------------------------------------------------
    for _, fields in _iter_objects(text, "Zone"):
        if fields and fields[0]:
            profile.zone_names.append(fields[0])

    # --- Thermostat setpoint schedules --------------------------------
    # ThermostatSetpoint:DualSetpoint,
    #   Name,
    #   Heating Setpoint Temperature Schedule Name,
    #   Cooling Setpoint Temperature Schedule Name;
    for _, fields in _iter_objects(text, "ThermostatSetpoint:DualSetpoint"):
        if len(fields) >= 3:
            heat, cool = fields[1], fields[2]
            if heat and profile.heat_sched_name is None:
                profile.heat_sched_name = heat
            if cool and profile.cool_sched_name is None:
                profile.cool_sched_name = cool

    # Fallback: single-setpoint thermostats (heating-only or cooling-only
    # zones) — still worth capturing one schedule name to actuate.
    if profile.heat_sched_name is None:
        for _, fields in _iter_objects(text, "ThermostatSetpoint:SingleHeating"):
            if len(fields) >= 2 and fields[1]:
                profile.heat_sched_name = fields[1]
                break
    if profile.cool_sched_name is None:
        for _, fields in _iter_objects(text, "ThermostatSetpoint:SingleCooling"):
            if len(fields) >= 2 and fields[1]:
                profile.cool_sched_name = fields[1]
                break

    # --- Is the referenced schedule already a Schedule:Constant? ------
    def _sched_type(name: str | None) -> str | None:
        if not name:
            return None
        for obj_type in ("Schedule:Constant", "Schedule:Compact", "Schedule:Day:Interval",
                          "Schedule:Year", "Schedule:File"):
            for _, fields in _iter_objects(text, obj_type):
                if fields and fields[0].strip().lower() == name.strip().lower():
                    return obj_type
        return None

    heat_type = _sched_type(profile.heat_sched_name)
    cool_type = _sched_type(profile.cool_sched_name)
    profile.heat_sched_is_actuatable = heat_type == "Schedule:Constant"
    profile.cool_sched_is_actuatable = cool_type == "Schedule:Constant"

    if profile.heat_sched_name is None or profile.cool_sched_name is None:
        profile.synthesized_setpoints = True

    # --- Existing output requests --------------------------------------
    for _, fields in _iter_objects(text, "Output:Variable"):
        joined = ",".join(fields).lower()
        if "zone thermal comfort fanger model pmv" in joined:
            profile.has_pmv_output = True

    for _, fields in _iter_objects(text, "Output:Meter"):
        if fields and fields[0].strip().lower() == "electricity:facility":
            profile.has_electricity_meter = True
    for _, fields in _iter_objects(text, "Output:Meter:MeterFileOnly"):
        if fields and fields[0].strip().lower() == "electricity:facility":
            profile.has_electricity_meter = True

    return profile


# --------------------------------------------------------------------- #
# auto_patch()
# --------------------------------------------------------------------- #
def auto_patch(idf_path: str, out_dir: str | None = None) -> tuple[str, IdfProfile, list[str]]:
    """
    Building-agnostic version of the old scripts/patch_idf.py. Works on
    whatever idf it is handed:
      - converts the DISCOVERED heat/cool setpoint schedules to
        Schedule:Constant (if they aren't already), preserving names
      - if no thermostat schedules were found at all, appends a
        synthetic always-on ThermostatSetpoint won't be touched (we never
        rewire HVAC topology) — instead we just add two free-standing
        actuatable Schedule:Constant objects (ECOLOOP_HEAT_SP /
        ECOLOOP_COOL_SP) so the closed loop still has *something* it can
        write to and the dashboard can show setpoint-tracking, clearly
        labeled as unconnected in that case
      - adds PMV output + Electricity:Facility meter requests if missing

    Returns (patched_idf_path, updated_profile).
    """
    profile = discover(idf_path)

    with open(idf_path, "r", errors="ignore") as f:
        text = f.read()

    changes = []

    def _convert_compact_to_constant(text: str, name: str, default_value: float) -> str:
        pattern = re.compile(
            r"Schedule:Compact,\s*\r?\n\s*" + re.escape(name) + r"\s*,.*?;",
            re.DOTALL | re.IGNORECASE,
        )
        replacement = (
            f"Schedule:Constant,\n"
            f"    {name},                 !- Name\n"
            f"    Temperature,             !- Schedule Type Limits Name\n"
            f"    {default_value};         !- Hourly Value (overridden live by EMS actuator)"
        )
        new_text, n = pattern.subn(replacement, text)
        if n:
            changes.append(f"Converted Schedule:Compact '{name}' -> Schedule:Constant ({default_value}C)")
        return new_text

    if profile.heat_sched_name and not profile.heat_sched_is_actuatable:
        text = _convert_compact_to_constant(text, profile.heat_sched_name, 21.0)
        profile.heat_sched_is_actuatable = True
    if profile.cool_sched_name and not profile.cool_sched_is_actuatable:
        text = _convert_compact_to_constant(text, profile.cool_sched_name, 24.0)
        profile.cool_sched_is_actuatable = True

    if profile.synthesized_setpoints:
        text = text.rstrip() + (
            "\n\n! --- eco-loop auto-added generic actuatable setpoints ---\n"
            "! This idf had no recognizable ThermostatSetpoint:DualSetpoint schedule\n"
            "! pair, so eco-loop added two free-standing Schedule:Constant objects.\n"
            "! Wire your HVAC thermostat objects to these (or accept that this run\n"
            "! only demonstrates the control loop, not zone temperature response).\n"
            "Schedule:Constant,\n    ECOLOOP_HEAT_SP,         !- Name\n"
            "    Temperature,             !- Schedule Type Limits Name\n    21.0;\n\n"
            "Schedule:Constant,\n    ECOLOOP_COOL_SP,         !- Name\n"
            "    Temperature,             !- Schedule Type Limits Name\n    24.0;\n"
        )
        profile.heat_sched_name = profile.heat_sched_name or "ECOLOOP_HEAT_SP"
        profile.cool_sched_name = profile.cool_sched_name or "ECOLOOP_COOL_SP"
        profile.heat_sched_is_actuatable = True
        profile.cool_sched_is_actuatable = True
        changes.append("No dual-setpoint thermostat schedules found — added synthetic ECOLOOP_HEAT_SP/ECOLOOP_COOL_SP")

    additions = ""
    if not profile.has_pmv_output:
        additions += "\n  Output:Variable,*,Zone Thermal Comfort Fanger Model PMV,Timestep;"
        profile.has_pmv_output = True
        changes.append("Added Output:Variable for Zone Thermal Comfort Fanger Model PMV")
    if not profile.has_electricity_meter:
        additions += "\n  Output:Meter,Electricity:Facility,Timestep;"
        profile.has_electricity_meter = True
        changes.append("Added Output:Meter for Electricity:Facility")
    # Also always ensure zone mean air temp is requested for the zones we found.
    if "Zone Mean Air Temperature" not in text:
        additions += "\n  Output:Variable,*,Zone Mean Air Temperature,Timestep;"
        changes.append("Added Output:Variable for Zone Mean Air Temperature")

    if additions:
        text = text.rstrip() + "\n" + additions + "\n"

    base = os.path.splitext(os.path.basename(idf_path))[0]
    target_dir = out_dir or os.path.dirname(idf_path) or "."
    os.makedirs(target_dir, exist_ok=True)
    out_path = os.path.join(target_dir, f"{base}_ecoloop_patched.idf")
    with open(out_path, "w") as f:
        f.write(text)

    profile.idf_path = out_path
    return out_path, profile, changes  # type: ignore[return-value]


# --------------------------------------------------------------------- #
# build_run_profile() — the one call config.py / dashboard needs
# --------------------------------------------------------------------- #
def build_run_profile(idf_path: str, out_dir: str | None = None) -> dict:
    """
    End-to-end: given ANY .idf file, returns a plain dict with everything
    needed to drive EnergyPlusWrapper — no hardcoded building assumptions.
    """
    patched_path, profile, changes = auto_patch(idf_path, out_dir=out_dir)
    return {
        "original_idf_path": idf_path,
        "patched_idf_path": patched_path,
        "zone_names": profile.zone_names,
        "heat_sched_name": profile.heat_sched_name,
        "cool_sched_name": profile.cool_sched_name,
        "synthesized_setpoints": profile.synthesized_setpoints,
        "has_pmv_output": profile.has_pmv_output,
        "has_electricity_meter": profile.has_electricity_meter,
        "changes": changes,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Inspect/auto-patch any EnergyPlus idf file.")
    parser.add_argument("idf", help="Path to the .idf file")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    result = build_run_profile(args.idf, out_dir=args.out_dir)
    print(json.dumps(result, indent=2))
