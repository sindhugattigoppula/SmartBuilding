"""
data_export.py
Module 4a — Turns raw per-cycle CSV logs into the summary numbers the
brief explicitly demands: "explicitly prove percentage reductions in
total kWh consumed while maintaining thermal comfort boundaries."

Also parses the per-zone JSON columns so the dashboard can show
zone-level detail regardless of how many zones the building has.
"""

import json
import pandas as pd
import numpy as np

CARBON_INTENSITY_KG_PER_KWH = 0.417

def load_run(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df.sort_values("sim_time_hours").reset_index(drop=True)


def has_comfort_data(df: pd.DataFrame) -> bool:
    """False for buildings that never enabled the FANGER comfort model
    (e.g. 5Zone_Transformer) — avg_pmv will be entirely empty/NaN."""
    return bool("avg_pmv" in df.columns and df["avg_pmv"].notna().any())


def zone_names_in(df: pd.DataFrame) -> list:
    """Reads the zone list straight out of the logged data — works for
    any building, no matter how many zones or what they're named."""
    for _, row in df.iterrows():
        try:
            zones = json.loads(row.get("zone_temps_json", "{}"))
            if zones:
                return sorted(zones.keys())
        except (TypeError, json.JSONDecodeError):
            continue
    return []


def zone_timeseries(df: pd.DataFrame, column: str = "zone_temps_json") -> pd.DataFrame:
    """
    Expands the JSON column into a wide DataFrame: one column per zone,
    indexed by sim_time_hours. Used for per-zone line charts.
    """
    records = []
    for _, row in df.iterrows():
        try:
            zones = json.loads(row.get(column, "{}") or "{}")
        except (TypeError, json.JSONDecodeError):
            zones = {}
        zones["sim_time_hours"] = row["sim_time_hours"]
        records.append(zones)
    if not records:
        return pd.DataFrame()
    wide = pd.DataFrame(records).set_index("sim_time_hours")
    return wide


def compute_summary(df: pd.DataFrame, pmv_band: tuple = (-0.5, 0.5)) -> dict:
    """
    Integrates power (W) over time (h) to get energy (kWh) via the
    trapezoidal rule — correct even with irregular timestep spacing.
    """
    if len(df) < 2:
        return {"total_kwh": 0.0, "peak_w": 0.0, "avg_pmv": None,
                "comfort_compliance_pct": None, "duration_hours": 0.0,
                "comfort_available": False}

    # np.trapz was renamed to np.trapezoid in NumPy 2.0 — support both.
    trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz
    total_wh = trapezoid_fn(df["facility_electricity_w"], df["sim_time_hours"])
    total_kwh = total_wh / 1000.0

    comfort_available = has_comfort_data(df)
    if comfort_available:
        in_band = df["avg_pmv"].between(pmv_band[0], pmv_band[1])
        comfort_compliance_pct = round(100.0 * in_band.sum() / len(df), 1)
        avg_pmv = round(df["avg_pmv"].mean(), 3)
    else:
        comfort_compliance_pct = None
        avg_pmv = None

    return {
        "total_kwh": round(total_kwh, 2),
        "peak_w": round(df["facility_electricity_w"].max(), 1),
        "avg_pmv": avg_pmv,
        "comfort_compliance_pct": comfort_compliance_pct,
        "comfort_available": comfort_available,
        "duration_hours": round(df["sim_time_hours"].max() - df["sim_time_hours"].min(), 2),
    }


def compare(baseline_df: pd.DataFrame, ai_df: pd.DataFrame, pmv_band: tuple = (-0.5, 0.5),
            carbon_intensity_kg_per_kwh: float = CARBON_INTENSITY_KG_PER_KWH) -> dict:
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
    comfort_delta_pts = (
        round(a["comfort_compliance_pct"] - b["comfort_compliance_pct"], 1)
        if a["comfort_available"] and b["comfort_available"] else None
    )

    energy_saved_kwh = round(b["total_kwh"] - a["total_kwh"], 2)
    carbon_reduction_kg = round(energy_saved_kwh * carbon_intensity_kg_per_kwh, 2)
    runtime_difference_hours = round(a["duration_hours"] - b["duration_hours"], 2)

    return {
        "baseline": b,
        "ai": a,
        "pct_energy_reduction": round(pct_energy_reduction, 1),
        "pct_peak_reduction": round(pct_peak_reduction, 1),
        "comfort_delta_pts": comfort_delta_pts,
        "energy_saved_kwh": energy_saved_kwh,
        "carbon_reduction_kg": carbon_reduction_kg,
        "runtime_difference_hours": runtime_difference_hours,
    }


def export_summary_json(baseline_csv: str, ai_csv: str, out_path: str, pmv_band: tuple = (-0.5, 0.5)):
    b_df = load_run(baseline_csv)
    a_df = load_run(ai_csv)
    result = compare(b_df, a_df, pmv_band)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    return result
