"""
patch_idf.py
Fixes the three root causes of flat/zero data, confirmed from your actual
eplusout.err file (handle -1 errors on getVariableValue, getMeterValue,
and setActuatorValue):

  1. Requests the PMV output variable that was never being reported.
  2. Requests the Electricity:Facility meter that was never being reported.
  3. Converts HTGSETP_SCH / CLGSETP_SCH from Schedule:Compact (not
     EMS-actuatable) to Schedule:Constant (is actuatable), keeping the
     SAME names so nothing downstream (ThermostatSetpoint:DualSetpoint
     objects) needs to change.

Usage:
    python scripts/patch_idf.py models/modified/SmallOffice_CentralDOAS.idf
Writes a new file alongside it with _patched appended, and never
overwrites your original.
"""

import re
import sys
import os


def patch_idf(input_path: str) -> str:
    with open(input_path, "r", newline="") as f:
        text = f.read()

    original_len = len(text)

    # --- Fix 1 & 3: replace Schedule:Compact CLGSETP_SCH / HTGSETP_SCH
    #     with EMS-actuatable Schedule:Constant, same name, sane default.
    def replace_schedule(text, name, default_value):
        pattern = re.compile(
            r"Schedule:Compact,\s*\r?\n\s*" + re.escape(name) + r",.*?;",
            re.DOTALL,
        )
        replacement = (
            f"Schedule:Constant,\n"
            f"    {name},                 !- Name\n"
            f"    Temperature,             !- Schedule Type Limits Name\n"
            f"    {default_value};         !- Hourly Value (overridden live by EMS actuator)"
        )
        new_text, n = pattern.subn(replacement, text)
        if n == 0:
            print(f"  WARNING: could not find Schedule:Compact block for {name} — no change made.")
        else:
            print(f"  Replaced Schedule:Compact '{name}' -> Schedule:Constant (default {default_value}C)")
        return new_text

    text = replace_schedule(text, "HTGSETP_SCH", 21.0)
    text = replace_schedule(text, "CLGSETP_SCH", 24.0)

    # --- Fix 2: request the PMV variable and the electricity meter.
    # Inserted right after the existing Output:Variable block so it's
    # easy to find on a re-read.
    marker = "Output:Variable,*,Zone Mean Air Temperature,Timestep;"
    additions = (
        "\n  Output:Variable,*,Zone Thermal Comfort Fanger Model PMV,Timestep;\r\n"
        "  Output:Meter,Electricity:Facility,Timestep;\r\n"
    )
    if marker in text:
        text = text.replace(marker, marker + additions, 1)
        print("  Added Output:Variable (PMV) and Output:Meter (Electricity:Facility) requests")
    else:
        # Fall back: append near end of file, before the final line, if
        # the exact marker line isn't found (e.g. different formatting).
        text = text.rstrip() + "\n\n" + additions
        print("  Marker line not found verbatim — appended PMV/meter requests at end of file instead")

    base, ext = os.path.splitext(input_path)
    out_path = f"{base}_patched{ext}"
    with open(out_path, "w", newline="") as f:
        f.write(text)

    print(f"\nOriginal: {original_len} chars -> Patched: {len(text)} chars")
    print(f"Written to: {out_path}")
    return out_path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/patch_idf.py <path_to_idf>")
        sys.exit(1)
    patch_idf(sys.argv[1])
