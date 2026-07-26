"""
idf_introspect.py
Module 1a — Makes the whole system idf-agnostic.

Previously, zone names and setpoint schedule names had to be hardcoded
per building (breaks the moment you swap in a different .idf). This file
reads any .idf as plain text (no EnergyPlus runtime needed) and discovers:
  - every Zone name in the model
  - whether each zone has a People object (occupied vs. plenum/attic)
  - whether the FANGER thermal comfort model is used anywhere (so we know
    whether to even bother asking EnergyPlus for PMV — some buildings,
    like 5Zone_Transformer, never enable it)

ep_wrapper.py uses this at startup instead of requiring the caller to
pass zone_names in — so swapping to a totally different building (a
5-zone school, a small office, anything) needs a config path change and
nothing else.
"""

import re
from dataclasses import dataclass, field


@dataclass
class BuildingInfo:
    zone_names: list = field(default_factory=list)
    occupied_zones: list = field(default_factory=list)   # zones with a People object
    has_fanger_comfort: bool = False


def _read_idf_text(idf_path: str) -> str:
    with open(idf_path, "r", errors="ignore") as f:
        return f.read()


def introspect(idf_path: str) -> BuildingInfo:
    text = _read_idf_text(idf_path)

    # Strip comments (anything after "!" on a line) so they can't
    # accidentally match — keeps the regexes simple and reliable.
    text_no_comments = re.sub(r"!.*", "", text)

    zone_names = []
    for match in re.finditer(r"^\s*Zone\s*,\s*([^,;]+)", text_no_comments, re.IGNORECASE | re.MULTILINE):
        name = match.group(1).strip()
        if name:
            zone_names.append(name)

    occupied_zones = []
    for match in re.finditer(
        r"^\s*People\s*,\s*[^,;]+,\s*([^,;]+)",
        text_no_comments, re.IGNORECASE | re.MULTILINE,
    ):
        zname = match.group(1).strip()
        if zname:
            occupied_zones.append(zname)

    has_fanger = bool(re.search(r"\bFANGER\b", text_no_comments, re.IGNORECASE))

    return BuildingInfo(
        zone_names=sorted(set(zone_names)),
        occupied_zones=sorted(set(occupied_zones)),
        has_fanger_comfort=has_fanger,
    )


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) != 2:
        print("Usage: python -m src.energyplus.idf_introspect <path_to_idf>")
        sys.exit(1)

    info = introspect(sys.argv[1])
    print(json.dumps({
        "zone_count": len(info.zone_names),
        "zone_names": info.zone_names,
        "occupied_zones": info.occupied_zones,
        "has_fanger_comfort": info.has_fanger_comfort,
    }, indent=2))
