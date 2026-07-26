"""
knowledge_graph.py
ThermoLLM — Brick-Style Spatial-Semantic Knowledge Graph Builder.

Implements the core spatial-semantic layer from ThermoLLM (arXiv:2606.22911):
  "The EnergyPlus configuration is automatically converted into a Brick-style
   graph through a Python conversion pipeline, allowing the controller to inherit
   a standardized and portable building representation from the simulation model."

At control startup:
  1. Parses the EnergyPlus IDF / epJSON building config file.
  2. Constructs an in-memory directed Brick-style knowledge graph:
       - Zone entities  → hasPart, isPartOf
       - Thermostat     → controls (zone)
       - VAV unit       → feeds (zone)
       - Sensors        → hasLocation (zone)
       - Setpoints      → hasLocation (zone)
       - Internal loads → isPartOf (zone)
  3. Exposes get_zone_context(zone_name) → compact 1-hop subgraph text.

No external Brick/brickschema dependency is required — the graph is a pure
Python dict of (subject, predicate, object) triples, compatible with any LLM
prompt injection pattern.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.utils.logger import get_logger

log = get_logger("knowledge_graph")


# ---------------------------------------------------------------------------
# Graph primitives
# ---------------------------------------------------------------------------

@dataclass
class KGTriple:
    subject: str
    predicate: str
    obj: str

    def __str__(self) -> str:
        return f"({self.subject}) --[{self.predicate}]--> ({self.obj})"


@dataclass
class ZoneNode:
    name: str
    zone_type: str = "ThermalZone"            # Brick class
    orientation: str = "unknown"              # perimeter_north/south/east/west or core
    thermostat: Optional[str] = None
    heating_setpoint_obj: Optional[str] = None
    cooling_setpoint_obj: None | str = None
    vav_unit: Optional[str] = None
    temp_sensor: Optional[str] = None
    internal_loads: List[str] = field(default_factory=list)
    adjacent_zones: List[str] = field(default_factory=list)

    def brick_class(self) -> str:
        return f"brick:{self.zone_type}"


# ---------------------------------------------------------------------------
# IDF/epJSON parser helpers
# ---------------------------------------------------------------------------

def _is_epjson(path: str) -> bool:
    return path.lower().endswith(".json") or path.lower().endswith(".epjson")


def _load_epjson(path: str) -> dict:
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return json.load(fh)


def _extract_zone_names_from_idf(text: str) -> List[str]:
    """Parse Zone object names from IDF text."""
    zones = []
    pattern = re.compile(
        r"^\s*Zone\s*,\s*\n?\s*([\w\s\-\.]+?)\s*[,;]",
        re.IGNORECASE | re.MULTILINE,
    )
    for m in pattern.finditer(text):
        name = m.group(1).strip()
        if name and len(name) < 80:
            zones.append(name)
    return zones


def _extract_thermostat_zone_pairs(text: str) -> Dict[str, str]:
    """Map thermostat name → zone name from ThermostatSetpoint objects."""
    pairs: Dict[str, str] = {}
    # ZoneControl:Thermostat,
    #   <name>,
    #   <zone>,
    tc_pattern = re.compile(
        r"ZoneControl:Thermostat\s*,\s*\n?\s*([\w\s\-\.]+?)\s*,\s*\n?\s*([\w\s\-\.]+?)\s*[,;]",
        re.IGNORECASE,
    )
    for m in tc_pattern.finditer(text):
        tc_name = m.group(1).strip()
        zone_name = m.group(2).strip()
        pairs[tc_name] = zone_name
    return pairs


def _extract_vav_zone_pairs(text: str) -> Dict[str, str]:
    """Map AirTerminal:SingleDuct:VAV name → zone name (from Zone or ZoneName field)."""
    pairs: Dict[str, str] = {}
    vav_pattern = re.compile(
        r"AirTerminal:SingleDuct:(?:VAV:[^,\n]*|Reheat:[^,\n]*)\s*,\s*\n?\s*([\w\s\-\.]+?)\s*,",
        re.IGNORECASE,
    )
    zone_pattern = re.compile(
        r"ZoneHVAC:EquipmentConnections\s*,\s*\n?\s*([\w\s\-\.]+?)\s*,",
        re.IGNORECASE,
    )
    for m in vav_pattern.finditer(text):
        vav_name = m.group(1).strip()
        # Attempt to find the zone name from nearby context
        start = m.start()
        snippet = text[start:start + 600]
        zm = zone_pattern.search(snippet)
        if zm:
            pairs[vav_name] = zm.group(1).strip()
        else:
            # Heuristic: if VAV name contains zone keywords, parse them
            pairs[vav_name] = "UNKNOWN"
    return pairs


def _infer_orientation(zone_name: str) -> str:
    n = zone_name.lower()
    if "core" in n or "interior" in n:
        return "core"
    if "north" in n or "_n_" in n or n.endswith("_n"):
        return "perimeter_north"
    if "south" in n or "_s_" in n or n.endswith("_s"):
        return "perimeter_south"
    if "east" in n or "_e_" in n or n.endswith("_e"):
        return "perimeter_east"
    if "west" in n or "_w_" in n or n.endswith("_w"):
        return "perimeter_west"
    if "perim" in n:
        return "perimeter"
    return "interior"


# ---------------------------------------------------------------------------
# Main Knowledge Graph class
# ---------------------------------------------------------------------------

class BuildingKnowledgeGraph:
    """
    Physics-informed Spatial Knowledge Graph derived from Brick-style building
    semantics. Built once per simulation run from the IDF/epJSON building file.

    Implements ThermoLLM §3.3: Spatial-Semantic Knowledge Graph Construction.
    """

    def __init__(self, idf_path: str):
        self.idf_path = idf_path
        self.zones: Dict[str, ZoneNode] = {}
        self.triples: List[KGTriple] = []
        self._common_hvac_text: str = ""
        self._zone_context_cache: Dict[str, str] = {}

        self._build(idf_path)
        log.info(
            f"[KG] Built knowledge graph with {len(self.zones)} zones, "
            f"{len(self.triples)} triples from: {os.path.basename(idf_path)}"
        )

    # ------------------------------------------------------------------
    # Build pipeline
    # ------------------------------------------------------------------

    def _build(self, path: str):
        try:
            if _is_epjson(path):
                data = _load_epjson(path)
                self._build_from_epjson(data)
            else:
                with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                    text = fh.read()
                self._build_from_idf_text(text)
        except Exception as e:
            log.warning(f"[KG] Could not fully parse IDF ({e}); using minimal fallback graph.")
            self._build_fallback()

        self._infer_adjacency()
        self._build_common_hvac_text()

    def _build_from_idf_text(self, text: str):
        zone_names = _extract_zone_names_from_idf(text)
        if not zone_names:
            self._build_fallback()
            return

        tc_map = _extract_thermostat_zone_pairs(text)    # thermostat → zone
        vav_map = _extract_vav_zone_pairs(text)          # vav → zone

        for zname in zone_names:
            node = ZoneNode(
                name=zname,
                orientation=_infer_orientation(zname),
                temp_sensor=f"{zname} Air Temperature Sensor",
                heating_setpoint_obj=f"{zname} Heating Setpoint",
                cooling_setpoint_obj=f"{zname} Cooling Setpoint",
            )
            # Match thermostat
            for tc_name, tc_zone in tc_map.items():
                if tc_zone.lower() == zname.lower():
                    node.thermostat = tc_name
                    break
            if node.thermostat is None:
                node.thermostat = f"{zname} Thermostat"

            # Match VAV
            for vav_name, vav_zone in vav_map.items():
                if vav_zone.lower() == zname.lower():
                    node.vav_unit = vav_name
                    break
            if node.vav_unit is None:
                node.vav_unit = f"{zname} VAV Reheat Unit"

            # Internal loads
            node.internal_loads = [
                f"{zname} Lighting",
                f"{zname} Electric Equipment",
                f"{zname} People",
            ]

            self.zones[zname] = node

        self._build_triples()

    def _build_from_epjson(self, data: dict):
        zone_names = list(data.get("Zone", {}).keys())
        if not zone_names:
            self._build_fallback()
            return

        tc_map: Dict[str, str] = {}
        for tc_name, tc_data in data.get("ZoneControl:Thermostat", {}).items():
            zone = tc_data.get("zone_or_zonelist_name", "")
            if zone:
                tc_map[tc_name] = zone

        for zname in zone_names:
            node = ZoneNode(
                name=zname,
                orientation=_infer_orientation(zname),
                temp_sensor=f"{zname} Air Temperature Sensor",
                heating_setpoint_obj=f"{zname} Heating Setpoint",
                cooling_setpoint_obj=f"{zname} Cooling Setpoint",
            )
            for tc_name, tc_zone in tc_map.items():
                if tc_zone.lower() == zname.lower():
                    node.thermostat = tc_name
                    break
            if node.thermostat is None:
                node.thermostat = f"{zname} Thermostat"

            node.vav_unit = f"{zname} VAV Reheat Unit"
            node.internal_loads = [
                f"{zname} Lighting",
                f"{zname} Electric Equipment",
                f"{zname} People",
            ]
            self.zones[zname] = node

        self._build_triples()

    def _build_fallback(self):
        """Minimal fallback when IDF parsing fails — creates synthetic 5-zone graph."""
        names = [
            "WEST ZONE", "EAST ZONE", "NORTH ZONE", "SOUTH ZONE", "CORE ZONE"
        ]
        for zname in names:
            node = ZoneNode(
                name=zname,
                orientation=_infer_orientation(zname),
                thermostat=f"{zname} Thermostat",
                temp_sensor=f"{zname} Air Temperature Sensor",
                heating_setpoint_obj=f"{zname} Heating Setpoint",
                cooling_setpoint_obj=f"{zname} Cooling Setpoint",
                vav_unit=f"{zname} VAV Reheat Unit",
                internal_loads=[f"{zname} Lighting", f"{zname} People"],
            )
            self.zones[zname] = node
        self._build_triples()
        log.warning("[KG] Using 5-zone fallback graph (IDF parse failed).")

    def _build_triples(self):
        """Convert ZoneNode objects into Brick-style RDF triples."""
        self.triples = []

        for zname, node in self.zones.items():
            self._add(zname, "rdf:type", node.brick_class())
            self._add(zname, "brick:hasLabel", f'"{zname}"')
            self._add(zname, "brick:hasOrientation", node.orientation)

            # Sensor hasLocation zone
            self._add(node.temp_sensor, "brick:hasLocation", zname)
            self._add(node.temp_sensor, "rdf:type", "brick:Zone_Air_Temperature_Sensor")

            # Setpoints hasLocation zone
            self._add(node.heating_setpoint_obj, "brick:hasLocation", zname)
            self._add(node.heating_setpoint_obj, "rdf:type", "brick:Heating_Temperature_Setpoint")
            if node.cooling_setpoint_obj:
                self._add(node.cooling_setpoint_obj, "brick:hasLocation", zname)
                self._add(node.cooling_setpoint_obj, "rdf:type", "brick:Cooling_Temperature_Setpoint")

            # Thermostat controls zone
            if node.thermostat:
                self._add(node.thermostat, "brick:controls", zname)
                self._add(node.thermostat, "rdf:type", "brick:Thermostat")
                self._add(zname, "brick:hasPart", node.thermostat)

            # VAV feeds zone
            if node.vav_unit:
                self._add(node.vav_unit, "brick:feeds", zname)
                self._add(node.vav_unit, "rdf:type", "brick:VAV_Box")
                self._add(zname, "brick:isPartOf", node.vav_unit)

            # Internal loads
            for load in node.internal_loads:
                self._add(load, "brick:isPartOf", zname)

    def _add(self, subject: str, predicate: str, obj: str):
        self.triples.append(KGTriple(subject=subject, predicate=predicate, obj=obj))

    def _infer_adjacency(self):
        """
        Infer zone adjacency (thermal coupling) from orientation labels.
        Core zone is adjacent to all perimeter zones. Perimeter zones are
        adjacent to the core and their neighbors (N↔E, E↔S, S↔W, W↔N).
        """
        perimeter = []
        core = []
        for zname, node in self.zones.items():
            if node.orientation == "core":
                core.append(zname)
            elif node.orientation.startswith("perimeter"):
                perimeter.append(zname)

        # Core is thermally coupled to all perimeter zones
        for cz in core:
            for pz in perimeter:
                if pz not in self.zones[cz].adjacent_zones:
                    self.zones[cz].adjacent_zones.append(pz)
                    self._add(cz, "brick:isAdjacentTo", pz)
                if cz not in self.zones[pz].adjacent_zones:
                    self.zones[pz].adjacent_zones.append(cz)
                    self._add(pz, "brick:isAdjacentTo", cz)

        # Perimeter sequential adjacency
        orientation_order = [
            "perimeter_north", "perimeter_east", "perimeter_south", "perimeter_west"
        ]
        for i, ori in enumerate(orientation_order):
            next_ori = orientation_order[(i + 1) % len(orientation_order)]
            z1_list = [z for z, n in self.zones.items() if n.orientation == ori]
            z2_list = [z for z, n in self.zones.items() if n.orientation == next_ori]
            for z1 in z1_list:
                for z2 in z2_list:
                    if z2 not in self.zones[z1].adjacent_zones:
                        self.zones[z1].adjacent_zones.append(z2)
                        self._add(z1, "brick:isAdjacentTo", z2)

    def _build_common_hvac_text(self):
        """Build a static text block describing shared HVAC supply-side structure."""
        lines = [
            "## Shared HVAC Supply Structure",
            "- System Type: VAV (Variable Air Volume) with reheat, single-duct terminals",
            "- Each zone receives conditioned air via its own VAV reheat box",
            "- All VAV boxes share a common AHU (Air Handling Unit) supply plenum",
            "- Control points: per-zone heating setpoint + cooling setpoint (dual-setpoint deadband)",
            "- Setpoint bounds: Heating [12.0°C – 23.25°C], Cooling [23.25°C – 30.0°C]",
            "- HVAC power metered as: Heating:Electricity + Cooling:Electricity + Fans:Electricity",
            "- Causality: Action at step t → power observed at step t+1 (1-step delay)",
        ]
        self._common_hvac_text = "\n".join(lines)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_zone_context(self, zone_name: str) -> str:
        """
        Returns a compact, LLM-readable Brick subgraph for the given zone.
        Covers: zone type, orientation, thermostat, VAV, sensor, setpoints,
        internal loads, and adjacent zones (thermal coupling).

        Implements ThermoLLM §3.3 single-hop neighborhood retrieval.
        """
        if zone_name in self._zone_context_cache:
            return self._zone_context_cache[zone_name]

        node = self.zones.get(zone_name)
        if node is None:
            # Try case-insensitive match
            for k, v in self.zones.items():
                if k.lower() == zone_name.lower():
                    node = v
                    break
        if node is None:
            return f"[KG] Zone '{zone_name}' not found in knowledge graph."

        lines = [
            f"### Zone: {node.name}",
            f"- Brick class: {node.brick_class()}",
            f"- Orientation: {node.orientation}",
            f"- Thermostat: {node.thermostat or 'N/A'} --[controls]--> {node.name}",
            f"- VAV Reheat Unit: {node.vav_unit or 'N/A'} --[feeds]--> {node.name}",
            f"- Temperature Sensor: {node.temp_sensor} --[hasLocation]--> {node.name}",
            f"- Heating Setpoint Object: {node.heating_setpoint_obj}",
            f"- Cooling Setpoint Object: {node.cooling_setpoint_obj or 'N/A'}",
            f"- Internal Loads: {', '.join(node.internal_loads) if node.internal_loads else 'None'}",
            f"- Thermally Adjacent Zones: {', '.join(node.adjacent_zones) if node.adjacent_zones else 'None (isolated)'}",
        ]
        result = "\n".join(lines)
        self._zone_context_cache[zone_name] = result
        return result

    def get_all_zones_context(self) -> str:
        """Returns concatenated KG context for all zones (for full-building prompt)."""
        parts = [self._common_hvac_text, ""]
        for zname in sorted(self.zones.keys()):
            parts.append(self.get_zone_context(zname))
            parts.append("")
        return "\n".join(parts)

    def get_common_hvac_context(self) -> str:
        return self._common_hvac_text

    def get_zone_list_summary(self) -> str:
        """One-line zone summary for the system prompt."""
        summaries = []
        for zname, node in sorted(self.zones.items()):
            adj = ", ".join(node.adjacent_zones[:2]) if node.adjacent_zones else "isolated"
            summaries.append(f"  - {zname} [{node.orientation}] | adjacent: {adj}")
        return "\n".join(summaries)

    def get_zone_names(self) -> List[str]:
        return list(self.zones.keys())

    def __len__(self) -> int:
        return len(self.zones)
