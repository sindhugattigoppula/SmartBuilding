"""
data_export.py
Module 4a — Turns raw per-cycle CSV logs into the summary numbers the
brief explicitly demands: "explicitly prove percentage reductions in
total kWh consumed while maintaining thermal comfort boundaries."
"""

import pandas as pd
import numpy as np


def load_run(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df.sort_values("sim_time_hours").reset_index(drop=True)


def compute_summary(df: pd.DataFrame, pmv_band: tuple = (-0.5, 0.5)) -> dict:
    """
    Integrates power (W) over time (h) to get energy (kWh) via the
    trapezoidal rule — correct even with irregular timestep spacing.
    """
    if len(df) < 2:
        return {"total_kwh": 0.0, "peak_w": 0.0, "avg_pmv": 0.0,
                "comfort_compliance_pct": 100.0, "duration_hours": 0.0}

    # np.trapz was renamed to np.trapezoid in NumPy 2.0 — support both.
    trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz
    total_wh = trapezoid_fn(df["facility_electricity_w"], df["sim_time_hours"])
    total_kwh = total_wh / 1000.0

    in_band = df["avg_pmv"].between(pmv_band[0], pmv_band[1])
    comfort_compliance_pct = 100.0 * in_band.sum() / len(df)

    return {
        "total_kwh": round(total_kwh, 2),
        "peak_w": round(df["facility_electricity_w"].max(), 1),
        "avg_pmv": round(df["avg_pmv"].mean(), 3),
        "comfort_compliance_pct": round(comfort_compliance_pct, 1),
        "duration_hours": round(df["sim_time_hours"].max() - df["sim_time_hours"].min(), 2),
    }


def compare(baseline_df: pd.DataFrame, ai_df: pd.DataFrame, pmv_band: tuple = (-0.5, 0.5)) -> dict:
    b = compute_summary(baseline_df, pmv_band)
    a = compute_summary(ai_df, pmv_band)

    pct_energy_reduction = (
        100.0 * (b["total_kwh"] - a["total_kwh"]) / b["total_kwh"]
        if b["total_kwh"] > 0 else 0.0
    )
    pct_peak_reduction = (
        100.0 * (b["peak_w"] - a["peak_w"]) / b["peak_w"]
        if b["peak_w"] > 0 else 0.0
    )

    return {
        "baseline": b,
        "ai": a,
        "pct_energy_reduction": round(pct_energy_reduction, 1),
        "pct_peak_reduction": round(pct_peak_reduction, 1),
        "comfort_delta_pts": round(a["comfort_compliance_pct"] - b["comfort_compliance_pct"], 1),
    }


def export_summary_json(baseline_csv: str, ai_csv: str, out_path: str, pmv_band: tuple = (-0.5, 0.5)):
    import json
    b_df = load_run(baseline_csv)
    a_df = load_run(ai_csv)
    result = compare(b_df, a_df, pmv_band)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    return result
