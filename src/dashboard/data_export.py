"""
data_export.py
Module 4a — Data aggregation and quantitative comparison for the BMS dashboard.

Parses per-cycle CSV logs from EnergyPlus and computes quantitative KPIs:
  - Energy saved (kWh & %)
  - Peak demand reduction (W & %)
  - Cost saved ($)
  - Carbon emissions reduction (kg CO2)
  - PMV and PPD thermal comfort compliance
  - Time-synchronized baseline vs AI comparison
"""

import json
import pandas as pd
import numpy as np

CARBON_INTENSITY_KG_PER_KWH = 0.417
ELECTRICITY_COST_PER_KWH = 0.15


def load_run(csv_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(csv_path, on_bad_lines="skip", encoding="utf-8")
    except Exception:
        df = pd.read_csv(csv_path, encoding="utf-8", error_bad_lines=False)
    if "sim_time_hours" in df.columns:
        return df.sort_values("sim_time_hours").reset_index(drop=True)
    return df


def has_comfort_data(df: pd.DataFrame) -> bool:
    return bool("avg_pmv" in df.columns and df["avg_pmv"].notna().any())


def zone_names_in(df: pd.DataFrame) -> list:
    for _, row in df.iterrows():
        try:
            zones = json.loads(row.get("zone_temps_json", "{}"))
            if zones:
                return sorted(zones.keys())
        except (TypeError, json.JSONDecodeError):
            continue
    return []


def zone_timeseries(df: pd.DataFrame, column: str = "zone_temps_json") -> pd.DataFrame:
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
    if len(df) < 2:
        return {
            "total_kwh": 0.0,
            "peak_w": 0.0,
            "heating_kwh": 0.0,
            "cooling_kwh": 0.0,
            "fan_kwh": 0.0,
            "avg_pmv": None,
            "avg_ppd": None,
            "comfort_compliance_pct": None,
            "duration_hours": 0.0,
            "comfort_available": False,
            "total_cost_usd": 0.0,
            "total_carbon_kg": 0.0,
        }

    trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz
    total_wh = trapezoid_fn(df["facility_electricity_w"], df["sim_time_hours"])
    total_kwh = max(0.0, total_wh / 1000.0)

    heating_kwh = max(0.0, trapezoid_fn(df["heating_power_w"], df["sim_time_hours"]) / 1000.0) if "heating_power_w" in df.columns else 0.0
    cooling_kwh = max(0.0, trapezoid_fn(df["cooling_power_w"], df["sim_time_hours"]) / 1000.0) if "cooling_power_w" in df.columns else 0.0
    fan_kwh = max(0.0, trapezoid_fn(df["fan_power_w"], df["sim_time_hours"]) / 1000.0) if "fan_power_w" in df.columns else 0.0

    comfort_available = has_comfort_data(df)
    if comfort_available:
        in_band = df["avg_pmv"].between(pmv_band[0], pmv_band[1])
        comfort_compliance_pct = round(100.0 * in_band.sum() / len(df), 1)
        avg_pmv = round(df["avg_pmv"].mean(), 3)
        avg_ppd = round(df["avg_ppd"].mean(), 1) if "avg_ppd" in df.columns and df["avg_ppd"].notna().any() else 10.0
    else:
        comfort_compliance_pct = None
        avg_pmv = None
        avg_ppd = None

    total_cost = round(total_kwh * ELECTRICITY_COST_PER_KWH, 2)
    total_carbon = round(total_kwh * CARBON_INTENSITY_KG_PER_KWH, 2)

    return {
        "total_kwh": round(total_kwh, 2),
        "peak_w": round(df["facility_electricity_w"].max(), 1),
        "heating_kwh": round(heating_kwh, 2),
        "cooling_kwh": round(cooling_kwh, 2),
        "fan_kwh": round(fan_kwh, 2),
        "avg_pmv": avg_pmv,
        "avg_ppd": avg_ppd,
        "comfort_compliance_pct": comfort_compliance_pct,
        "comfort_available": comfort_available,
        "duration_hours": round(df["sim_time_hours"].max() - df["sim_time_hours"].min(), 2),
        "total_cost_usd": total_cost,
        "total_carbon_kg": total_carbon,
    }


def compare(baseline_df: pd.DataFrame, ai_df: pd.DataFrame, pmv_band: tuple = (-0.5, 0.5)) -> dict:
    if len(baseline_df) >= 2 and len(ai_df) >= 2:
        max_b_time = baseline_df["sim_time_hours"].max()
        max_a_time = ai_df["sim_time_hours"].max()
        common_max_time = min(max_b_time, max_a_time)

        min_b_time = baseline_df["sim_time_hours"].min()
        min_a_time = ai_df["sim_time_hours"].min()
        common_min_time = max(min_b_time, min_a_time)

        if common_max_time > common_min_time:
            baseline_eval = baseline_df[(baseline_df["sim_time_hours"] >= common_min_time) & (baseline_df["sim_time_hours"] <= common_max_time)]
            ai_eval = ai_df[(ai_df["sim_time_hours"] >= common_min_time) & (ai_df["sim_time_hours"] <= common_max_time)]
        else:
            baseline_eval = baseline_df
            ai_eval = ai_df
    else:
        baseline_eval = baseline_df
        ai_eval = ai_df

    b = compute_summary(baseline_eval, pmv_band)
    a = compute_summary(ai_eval, pmv_band)

    if b["total_kwh"] > 0:
        pct_energy_reduction = 100.0 * (b["total_kwh"] - a["total_kwh"]) / b["total_kwh"]
    else:
        avg_w_b = baseline_eval["facility_electricity_w"].mean() if len(baseline_eval) > 0 else 0.0
        avg_w_a = ai_eval["facility_electricity_w"].mean() if len(ai_eval) > 0 else 0.0
        pct_energy_reduction = 100.0 * (avg_w_b - avg_w_a) / avg_w_b if avg_w_b > 0 else 0.0

    pct_peak_reduction = (100.0 * (b["peak_w"] - a["peak_w"]) / b["peak_w"] if b["peak_w"] > 0 else 0.0)
    comfort_delta_pts = (round(a["comfort_compliance_pct"] - b["comfort_compliance_pct"], 1) if a["comfort_available"] and b["comfort_available"] else None)

    energy_saved_kwh = round(b["total_kwh"] - a["total_kwh"], 2)
    cost_saved_usd = round(b["total_cost_usd"] - a["total_cost_usd"], 2)
    carbon_reduction_kg = round(b["total_carbon_kg"] - a["total_carbon_kg"], 2)

    return {
        "baseline": b,
        "ai": a,
        "pct_energy_reduction": round(pct_energy_reduction, 1),
        "pct_peak_reduction": round(pct_peak_reduction, 1),
        "comfort_delta_pts": comfort_delta_pts,
        "energy_saved_kwh": energy_saved_kwh,
        "cost_saved_usd": cost_saved_usd,
        "carbon_reduction_kg": carbon_reduction_kg,
    }
