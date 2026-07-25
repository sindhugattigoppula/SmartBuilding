"""
config.py
Single place to change paths and settings. Edit THIS file to point at
your actual .idf/.epw/zone names — nothing else in the repo should need
hardcoded paths.
"""

from dataclasses import dataclass
from src.utils.schemas import ControlTargets


@dataclass
class RunConfig:
    idf_path: str = "models/modified/SmallOffice_CentralDOAS.idf"
    epw_path: str = "models/weather/USA_CA_San.Francisco.Intl.AP.724940_TMY3.epw"
    zone_names: tuple = ("CORE_ZN",)

    baseline_out_dir: str = "data/baseline_run"
    ai_out_dir: str = "data/ai_run"
    baseline_log_csv: str = "data/baseline_run/log.csv"
    ai_log_csv: str = "data/ai_run/log.csv"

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
