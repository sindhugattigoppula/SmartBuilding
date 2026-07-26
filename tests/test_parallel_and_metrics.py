"""
test_parallel_and_metrics.py
Tests for physics unit conversion, parallel simulation controller setup,
and real-time synchronized compare() calculations.
"""

import sys
import os
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.dashboard.data_export import compute_summary, compare, load_run
from src.orchestrator.parallel_controller import ParallelSimulationController
from src.utils.config import RunConfig


def test_compare_time_horizon_synchronization():
    """Confirms compare() slices dataframes to their shared max time horizon."""
    baseline_data = {
        "sim_time_hours": [0.25, 0.50, 0.75, 1.00, 1.25, 1.50],
        "facility_electricity_w": [10000, 10000, 10000, 10000, 10000, 10000],
        "avg_zone_temp_c": [22.0, 22.1, 22.2, 22.3, 22.4, 22.5],
        "avg_pmv": [0.0, 0.1, 0.1, 0.2, 0.2, 0.3],
    }
    ai_data = {
        "sim_time_hours": [0.25, 0.50, 0.75, 1.00],  # AI run is shorter (e.g. lagging behind baseline)
        "facility_electricity_w": [8000, 8000, 8000, 8000],
        "avg_zone_temp_c": [22.0, 22.0, 22.1, 22.1],
        "avg_pmv": [0.0, 0.0, 0.1, 0.1],
    }

    df_base = pd.DataFrame(baseline_data)
    df_ai = pd.DataFrame(ai_data)

    results = compare(df_base, df_ai)

    # Both should be evaluated up to t=1.00 hours (common max time)
    # Baseline kWh for 0.75h at 10kW = 7.5 kWh
    # AI kWh for 0.75h at 8kW = 6.0 kWh
    # Expected energy reduction = (7.5 - 6.0)/7.5 = 20.0%
    assert results["pct_energy_reduction"] == 20.0
    assert results["energy_saved_kwh"] == 1.5


def test_parallel_controller_initialization():
    """Confirms ParallelSimulationController initializes without errors."""
    config = RunConfig()
    controller = ParallelSimulationController(config)
    assert not controller.is_running()
