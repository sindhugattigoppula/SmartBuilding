"""
config.py
Single place to change paths and settings. To point at a DIFFERENT
building entirely, change idf_path and epw_path — zones and actuators
are now auto-discovered (see src/energyplus/idf_introspect.py), so
nothing else needs to change.
"""

from dataclasses import dataclass
from typing import Optional
from src.utils.schemas import ControlTargets


@dataclass
class RunConfig:
    # Swap this to any .idf — zones, actuators, and PMV availability are
    # all auto-discovered at runtime. No idf editing required.
    idf_path: str = "models/modified/5Zone_Transformer.idf"
    epw_path: str = "models/weather/USA_CA_San.Francisco.Intl.AP.724940_TMY3.epw"

    # Leave as None for full auto-discovery (recommended). Only set this
    # if you want to restrict control/sensing to a subset of zones.
    zone_names: Optional[tuple] = None

    baseline_out_dir: str = "data/baseline_ep_out"
    ai_out_dir: str = "data/ai_ep_out"
    baseline_log_csv: str = "data/baseline_run/log.csv"
    ai_log_csv: str = "data/ai_run/log.csv"
    cache_dir: str = "data/cached"  # ThermoLLM: baseline + runtime IDF cache directory

    ollama_model: str = "qwen2.5:7b"
    control_targets: ControlTargets = None

    def __post_init__(self):
        if self.control_targets is None:
            self.control_targets = ControlTargets(
                pmv_comfort_band=(-0.5, 0.5),
                peak_demand_threshold_w=20000.0,
                carbon_intensity_high=False,
            )


DEFAULT_CONFIG = RunConfig()
