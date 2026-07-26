"""
app_pro.py
Enterprise-grade Building Management Dashboard — a NEW file, separate
from app.py, so the original working dashboard is untouched and still
runnable exactly as before. This one adds: dark theme, gauge charts, pie
charts, an AI decision timeline, history/comparison panels, baseline vs
AI energy-savings breakdown, and HVAC stability tracking.

Run:
    set PYTHONPATH=%PYTHONPATH%;.
    streamlit run src/dashboard/app_pro.py

Reuses data_export.py and derived_metrics.py rather than recomputing
anything — same source of truth as the rest of the system.
"""

import os
import re
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.dashboard.data_export import (
    load_run, compare, zone_names_in, zone_timeseries, has_comfort_data,
)
from src.agent.derived_metrics import compute_metrics_series
from src.utils.config import DEFAULT_CONFIG

try:
    from streamlit_autorefresh import st_autorefresh
    HAS_AUTOREFRESH = True
except ImportError:
    HAS_AUTOREFRESH = False

# --------------------------------------------------------------------- #
# Page config + dark enterprise theme
# --------------------------------------------------------------------- #
st.set_page_config(page_title="Smart Building Agents — BMS Console",
                    page_icon="🏢", layout="wide", initial_sidebar_state="expanded")

BG = "#0B1220"
PANEL = "#121A2B"
PANEL_BORDER = "#1F2A3F"
INK = "#E6EAF2"
MUTED = "#8B96AC"
ACCENT = "#3B82F6"
ACCENT_2 = "#22D3EE"
GOOD = "#22C55E"
WARN = "#F59E0B"
BAD = "#EF4444"
ZONE_PALETTE = ["#3B82F6", "#EC4899", "#22C55E", "#F59E0B", "#A78BFA", "#22D3EE", "#F43F5E", "#84CC16"]

st.markdown(f"""
<style>
    #MainMenu, footer, header {{ visibility: hidden; }}
    .stApp {{ background-color: {BG}; }}
    .block-container {{ padding-top: 1.4rem; max-width: 1360px; }}
    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; color: {INK};
    }}
    .bms-title {{ font-size: 1.9rem; font-weight: 800; letter-spacing: -0.02em; color: {INK}; margin-bottom: 0; }}
    .bms-subtitle {{ color: {MUTED}; font-size: 0.9rem; margin-top: 0.1rem; margin-bottom: 1.2rem; }}

    .panel {{
        background: {PANEL}; border: 1px solid {PANEL_BORDER}; border-radius: 14px;
        padding: 1.1rem 1.25rem; margin-bottom: 1.1rem;
    }}
    .panel-title {{ font-size: 1.0rem; font-weight: 800; color: {INK}; margin-bottom: 0.15rem; }}
    .panel-subtitle {{ font-size: 0.78rem; color: {MUTED}; margin-bottom: 0.7rem; }}

    .kpi-card {{
        background: linear-gradient(180deg, {PANEL} 0%, #0F1830 100%);
        border: 1px solid {PANEL_BORDER}; border-radius: 14px; padding: 1.0rem 1.15rem;
    }}
    .kpi-label {{ font-size: 0.72rem; font-weight: 700; color: {MUTED}; text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-value {{ font-size: 1.55rem; font-weight: 800; color: {INK}; margin-top: 0.25rem; }}
    .kpi-trend-up {{ color: {BAD}; font-size: 0.82rem; font-weight: 700; }}
    .kpi-trend-down {{ color: {GOOD}; font-size: 0.82rem; font-weight: 700; }}
    .kpi-trend-flat {{ color: {MUTED}; font-size: 0.82rem; font-weight: 700; }}

    .mode-badge {{ display:inline-block; padding: 0.25rem 0.8rem; border-radius: 999px; font-weight: 800; font-size: 0.85rem; }}
    .mode-heating {{ background: #3B1B0F; color: {WARN}; }}
    .mode-cooling {{ background: #0F2A3B; color: {ACCENT_2}; }}
    .mode-idle {{ background: #16231A; color: {GOOD}; }}

    .timeline-row {{ border-left: 3px solid {ACCENT}; padding: 0.5rem 0 0.5rem 0.9rem; margin-bottom: 0.55rem; }}
    .timeline-time {{ color: {MUTED}; font-size: 0.75rem; font-weight: 700; }}
    .timeline-note {{ color: {INK}; font-size: 0.85rem; margin-top: 0.15rem; }}
    .timeline-badge-change {{ color: {GOOD}; font-weight: 700; font-size: 0.72rem; }}
    .timeline-badge-hold {{ color: {WARN}; font-weight: 700; font-size: 0.72rem; }}
    .timeline-badge-fallback {{ color: {BAD}; font-weight: 700; font-size: 0.72rem; }}
</style>
""", unsafe_allow_html=True)

DARK_LAYOUT = dict(
    plot_bgcolor=PANEL, paper_bgcolor=PANEL,
    font=dict(family="Inter, sans-serif", color=INK, size=12),
    margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    xaxis=dict(gridcolor=PANEL_BORDER, zeroline=False, title="Simulation time (hours)"),
    yaxis=dict(gridcolor=PANEL_BORDER, zeroline=False),
)


def panel_start(title: str, subtitle: str = ""):
    st.markdown(f'<div class="panel"><div class="panel-title">{title}</div>'
                f'{f"<div class=panel-subtitle>{subtitle}</div>" if subtitle else ""}',
                unsafe_allow_html=True)


def panel_end():
    st.markdown('</div>', unsafe_allow_html=True)


def trend_arrow(current, previous, higher_is_bad=True):
    if current is None or previous is None:
        return "→", "kpi-trend-flat"
    diff = current - previous
    if abs(diff) < 1e-9:
        return "→", "kpi-trend-flat"
    up = diff > 0
    arrow = "↑" if up else "↓"
    bad = up if higher_is_bad else not up
    return arrow, "kpi-trend-up" if bad else "kpi-trend-down"


def kpi_card(label, value, current=None, previous=None, higher_is_bad=True, suffix=""):
    arrow, cls = trend_arrow(current, previous, higher_is_bad)
    trend_html = f'<span class="{cls}">{arrow}</span>' if current is not None else ""
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}{suffix} {trend_html}</div>
        </div>
    """, unsafe_allow_html=True)


def gauge(title: str, value: float, max_value: float = 100, good_high: bool = True):
    if value is None:
        value = 0
    color = ACCENT_2
    if good_high:
        color = GOOD if value >= 70 else (WARN if value >= 40 else BAD)
    else:
        color = GOOD if value <= 40 else (WARN if value <= 70 else BAD)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": "", "font": {"color": INK, "size": 26}},
        gauge={
            "axis": {"range": [0, max_value], "tickcolor": MUTED, "tickfont": {"color": MUTED, "size": 9}},
            "bar": {"color": color},
            "bgcolor": PANEL,
            "borderwidth": 0,
            "steps": [
                {"range": [0, max_value * 0.4], "color": "#1A1030"},
                {"range": [max_value * 0.4, max_value * 0.7], "color": "#1A2030"},
                {"range": [max_value * 0.7, max_value], "color": "#102018"},
            ],
        },
        title={"text": title, "font": {"color": MUTED, "size": 12}},
    ))
    fig.update_layout(**{**DARK_LAYOUT, "height": 190, "margin": dict(l=10, r=10, t=40, b=10)})
    return fig


def parse_decision_tag(note: str) -> tuple:
    """Classifies a logged note into change / hold / fallback for the
    timeline badges, based on the markers reasoning.py already writes."""
    if not isinstance(note, str):
        return "change", "timeline-badge-change", "Applied"
    if "FALLBACK" in note:
        return "fallback", "timeline-badge-fallback", "Fallback"
    if "hold" in note.lower() or "blocked oscillation" in note.lower():
        return "hold", "timeline-badge-hold", "Held (hysteresis)"
    return "change", "timeline-badge-change", "Applied"


# --------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------- #
st.sidebar.markdown("### ⚙️ Console Controls")
live_mode = st.sidebar.toggle("Live simulation mode", value=False)
refresh_secs = st.sidebar.slider("Refresh interval (s)", 2, 15, 3, disabled=not live_mode)
if live_mode and HAS_AUTOREFRESH:
    st_autorefresh(interval=refresh_secs * 1000, key="pro_live_tick")
elif live_mode:
    st.sidebar.warning("Install `streamlit-autorefresh` for auto-refresh.")

timeline_limit = st.sidebar.slider("Decision timeline entries", 5, 50, 15)

# --------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------- #
live_badge = ' <span style="color:#EF4444;font-size:0.7rem;font-weight:800;">● LIVE</span>' if live_mode else ""
st.markdown(f'<div class="bms-title">🏢 Smart Building Agents — BMS Console{live_badge}</div>', unsafe_allow_html=True)
st.markdown('<div class="bms-subtitle">Enterprise Building Management System view — autonomous AI HVAC control</div>',
            unsafe_allow_html=True)

# --------------------------------------------------------------------- #
# Load data
# --------------------------------------------------------------------- #
baseline_path = DEFAULT_CONFIG.baseline_log_csv
ai_path = DEFAULT_CONFIG.ai_log_csv

if not (os.path.exists(baseline_path) and os.path.exists(ai_path)):
    st.warning(f"No run data found yet. Run `python scripts/run_baseline.py` and "
               f"`python scripts/run_ai_loop.py` first.\n\nExpected:\n- `{baseline_path}`\n- `{ai_path}`")
    st.stop()

try:
    baseline_df = load_run(baseline_path)
    ai_df = load_run(ai_path)
except Exception as e:
    st.error(f"Could not read run data (it may be mid-write): {e}")
    st.stop()

if len(ai_df) < 2 or len(baseline_df) < 2:
    st.info("Waiting for enough simulation data to plot...")
    st.stop()

targets = DEFAULT_CONFIG.control_targets
pmv_band = targets.pmv_comfort_band
results = compare(baseline_df, ai_df, pmv_band)
b, a = results["baseline"], results["ai"]
zones = zone_names_in(ai_df)
metrics_df = compute_metrics_series(ai_df, targets)

latest = metrics_df.iloc[-1]
prev = metrics_df.iloc[-2] if len(metrics_df) >= 2 else latest

# HVAC mode from the latest setpoint spread (heuristic for the badge).
spread = (latest.get("cooling_setpoint_c") or 0) - (latest.get("heating_setpoint_c") or 0)
avg_temp = latest.get("avg_zone_temp_c")
if pd.isna(spread) or spread > 4:
    mode, mode_cls = "Idle", "mode-idle"
elif avg_temp is not None and not pd.isna(avg_temp) and avg_temp >= (latest.get("cooling_setpoint_c") or 999) - 0.5:
    mode, mode_cls = "Cooling", "mode-cooling"
elif avg_temp is not None and not pd.isna(avg_temp) and avg_temp <= (latest.get("heating_setpoint_c") or -999) + 0.5:
    mode, mode_cls = "Heating", "mode-heating"
else:
    mode, mode_cls = "Idle", "mode-idle"

oscillation_count = int(metrics_df["oscillation_flag"].sum()) if "oscillation_flag" in metrics_df else 0
stability_score = round(max(0.0, 100.0 - oscillation_count * 8.0), 1)

# --------------------------------------------------------------------- #
# KPI row
# --------------------------------------------------------------------- #
k1, k2, k3, k4, k5, k6, k7, k8 = st.columns(8)
with k1:
    kpi_card("Electricity", f"{latest['facility_electricity_w']:.0f}", latest['facility_electricity_w'],
              prev['facility_electricity_w'], higher_is_bad=True, suffix="W")
with k2:
    kpi_card("Comfort Score", f"{latest['comfort_score']:.0f}", latest['comfort_score'],
              prev['comfort_score'], higher_is_bad=False)
with k3:
    kpi_card("Health Score", f"{latest['building_health_score']:.0f}", latest['building_health_score'],
              prev['building_health_score'], higher_is_bad=False)
with k4:
    kpi_card("Heating SP", f"{latest.get('heating_setpoint_c', 0):.1f}", suffix="°C")
with k5:
    kpi_card("Cooling SP", f"{latest.get('cooling_setpoint_c', 0):.1f}", suffix="°C")
with k6:
    kpi_card("Outdoor Temp", f"{latest['outdoor_temp_c']:.1f}", suffix="°C")
with k7:
    avg_pmv_val = latest.get("avg_pmv")
    kpi_card("PMV", f"{avg_pmv_val:.2f}" if pd.notna(avg_pmv_val) else "N/A")
with k8:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Mode</div>
        <div style="margin-top:0.4rem;"><span class="mode-badge {mode_cls}">{mode}</span></div></div>""",
        unsafe_allow_html=True)

# --------------------------------------------------------------------- #
# Gauges row
# --------------------------------------------------------------------- #
panel_start("📊 Live Performance Gauges", "Comfort, energy, building health, and peak demand at a glance")
g1, g2, g3, g4 = st.columns(4)
with g1:
    st.plotly_chart(gauge("Comfort Score", latest["comfort_score"], 100, good_high=True), use_container_width=True)
with g2:
    st.plotly_chart(gauge("Energy Score", latest["energy_score"], 100, good_high=True), use_container_width=True)
with g3:
    st.plotly_chart(gauge("Building Health", latest["building_health_score"], 100, good_high=True), use_container_width=True)
with g4:
    st.plotly_chart(gauge("Peak Demand %", min(latest["peak_load_pct"], 150), 150, good_high=False), use_container_width=True)
panel_end()

# --------------------------------------------------------------------- #
# Time-series charts (vertical stack)
# --------------------------------------------------------------------- #
panel_start("⚡ Electricity — Baseline vs AI-Controlled")
fig = go.Figure()
fig.add_trace(go.Scatter(x=baseline_df["sim_time_hours"], y=baseline_df["facility_electricity_w"],
                          name="Baseline", line=dict(color=MUTED, width=2, dash="dot")))
fig.add_trace(go.Scatter(x=ai_df["sim_time_hours"], y=ai_df["facility_electricity_w"],
                          name="AI-controlled", line=dict(color=ACCENT, width=2.5),
                          fill="tonexty", fillcolor="rgba(59,130,246,0.08)"))
fig.update_layout(**DARK_LAYOUT, height=320, yaxis_title="Watts")
st.plotly_chart(fig, use_container_width=True)
panel_end()

panel_start("🌡️ Zone Temperatures", f"{len(zones)} zones — hover for exact values, drag to zoom")
zone_temp_wide = zone_timeseries(ai_df, "zone_temps_json")
if not zone_temp_wide.empty:
    sel = st.multiselect("Zones", zones, default=zones[:5], key="pro_zone_select")
    fig2 = go.Figure()
    for i, z in enumerate(sel):
        if z in zone_temp_wide.columns:
            fig2.add_trace(go.Scatter(x=zone_temp_wide.index, y=zone_temp_wide[z], name=z,
                                       line=dict(color=ZONE_PALETTE[i % len(ZONE_PALETTE)], width=2)))
    fig2.update_layout(**DARK_LAYOUT, height=340, yaxis_title="°C")
    st.plotly_chart(fig2, use_container_width=True)
panel_end()

panel_start("😊 PMV Over Time")
if has_comfort_data(ai_df):
    fig3 = go.Figure()
    fig3.add_hrect(y0=pmv_band[0], y1=pmv_band[1], fillcolor=GOOD, opacity=0.10, line_width=0)
    fig3.add_trace(go.Scatter(x=baseline_df["sim_time_hours"], y=baseline_df["avg_pmv"],
                               name="Baseline", line=dict(color=MUTED, width=2, dash="dot")))
    fig3.add_trace(go.Scatter(x=ai_df["sim_time_hours"], y=ai_df["avg_pmv"],
                               name="AI-controlled", line=dict(color=ACCENT_2, width=2.5)))
    fig3.update_layout(**DARK_LAYOUT, height=300, yaxis_title="PMV")
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("This building doesn't have the FANGER comfort model enabled — PMV isn't available.")
panel_end()

panel_start("🎛️ Setpoints vs Actual Temperature")
fig4 = go.Figure()
fig4.add_trace(go.Scatter(x=ai_df["sim_time_hours"], y=ai_df["heating_setpoint_c"],
                           name="Heating SP", line=dict(color=WARN, width=2, shape="hv")))
fig4.add_trace(go.Scatter(x=ai_df["sim_time_hours"], y=ai_df["cooling_setpoint_c"],
                           name="Cooling SP", line=dict(color=ACCENT_2, width=2, shape="hv")))
fig4.add_trace(go.Scatter(x=ai_df["sim_time_hours"], y=ai_df["avg_zone_temp_c"],
                           name="Actual avg temp", line=dict(color=INK, width=1.5, dash="dot")))
fig4.update_layout(**DARK_LAYOUT, height=300, yaxis_title="°C")
st.plotly_chart(fig4, use_container_width=True)
panel_end()

panel_start("🌤️ Outdoor Temperature")
fig5 = go.Figure()
fig5.add_trace(go.Scatter(x=ai_df["sim_time_hours"], y=ai_df["outdoor_temp_c"],
                           name="Outdoor", line=dict(color=ACCENT_2, width=2)))
fig5.update_layout(**DARK_LAYOUT, height=260, yaxis_title="°C")
st.plotly_chart(fig5, use_container_width=True)
panel_end()

# --------------------------------------------------------------------- #
# Pie charts
# --------------------------------------------------------------------- #
panel_start("🥧 Distribution Breakdown")
p1, p2, p3 = st.columns(3)

with p1:
    st.markdown('<div style="text-align:center;color:#8B96AC;font-size:0.8rem;">Energy Distribution</div>',
                unsafe_allow_html=True)
    fig_p1 = go.Figure(go.Pie(
        labels=["AI-controlled consumption", "Energy saved"],
        values=[max(a["total_kwh"], 0), max(results["energy_saved_kwh"], 0)],
        marker=dict(colors=[ACCENT, GOOD]), hole=0.55,
    ))
    fig_p1.update_layout(**{**DARK_LAYOUT, "height": 260, "showlegend": True,
                             "legend": dict(orientation="h", y=-0.15, font=dict(size=9))})
    st.plotly_chart(fig_p1, use_container_width=True)

with p2:
    st.markdown('<div style="text-align:center;color:#8B96AC;font-size:0.8rem;">Comfort Distribution</div>',
                unsafe_allow_html=True)
    in_band = (metrics_df["comfort_score"] >= 70).sum()
    out_band = len(metrics_df) - in_band
    fig_p2 = go.Figure(go.Pie(
        labels=["Comfortable", "Outside comfort target"], values=[in_band, out_band],
        marker=dict(colors=[GOOD, BAD]), hole=0.55,
    ))
    fig_p2.update_layout(**{**DARK_LAYOUT, "height": 260, "showlegend": True,
                             "legend": dict(orientation="h", y=-0.15, font=dict(size=9))})
    st.plotly_chart(fig_p2, use_container_width=True)

with p3:
    st.markdown('<div style="text-align:center;color:#8B96AC;font-size:0.8rem;">HVAC Runtime</div>',
                unsafe_allow_html=True)
    spreads = ai_df["cooling_setpoint_c"] - ai_df["heating_setpoint_c"]
    heating_pct = int((ai_df["avg_zone_temp_c"] <= ai_df["heating_setpoint_c"] + 0.5).sum())
    cooling_pct = int((ai_df["avg_zone_temp_c"] >= ai_df["cooling_setpoint_c"] - 0.5).sum())
    idle_pct = max(len(ai_df) - heating_pct - cooling_pct, 0)
    fig_p3 = go.Figure(go.Pie(
        labels=["Heating", "Cooling", "Idle"], values=[heating_pct, cooling_pct, idle_pct],
        marker=dict(colors=[WARN, ACCENT_2, GOOD]), hole=0.55,
    ))
    fig_p3.update_layout(**{**DARK_LAYOUT, "height": 260, "showlegend": True,
                             "legend": dict(orientation="h", y=-0.15, font=dict(size=9))})
    st.plotly_chart(fig_p3, use_container_width=True)
panel_end()

# --------------------------------------------------------------------- #
# Energy savings panel (requirement #11)
# --------------------------------------------------------------------- #
panel_start("💰 Energy Savings — Baseline vs AI Run")
s1, s2, s3, s4, s5 = st.columns(5)
with s1:
    kpi_card("AI Consumption", f"{a['total_kwh']:,}", suffix=" kWh")
with s2:
    kpi_card("Baseline Consumption", f"{b['total_kwh']:,}", suffix=" kWh")
with s3:
    kpi_card("Energy Saved", f"{results['energy_saved_kwh']:,}", suffix=" kWh")
with s4:
    kpi_card("% Savings", f"{results['pct_energy_reduction']}", suffix="%")
with s5:
    kpi_card("Est. Carbon Reduction", f"{results['carbon_reduction_kg']:,}", suffix=" kg CO₂")
panel_end()

# --------------------------------------------------------------------- #
# HVAC stability panel
# --------------------------------------------------------------------- #
panel_start("🔧 HVAC Stability")
h1, h2, h3 = st.columns(3)
with h1:
    kpi_card("Oscillation Count", f"{oscillation_count}", higher_is_bad=True)
with h2:
    kpi_card("Stability Score", f"{stability_score}", higher_is_bad=False)
with h3:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Current Mode</div>
        <div style="margin-top:0.4rem;"><span class="mode-badge {mode_cls}">{mode}</span></div></div>""",
        unsafe_allow_html=True)
panel_end()

# --------------------------------------------------------------------- #
# AI decision timeline
# --------------------------------------------------------------------- #
panel_start("🕒 AI Decision Timeline", f"Most recent {timeline_limit} control decisions, newest first")
timeline_rows = ai_df.tail(timeline_limit).iloc[::-1]
prev_row = None
for _, row in timeline_rows.iterrows():
    tag, cls, label = parse_decision_tag(row.get("note", ""))
    note_clean = re.sub(r"\s*\[.*?\]\s*", " ", str(row.get("note", ""))).strip() or "No explanation logged."
    prev_txt = ""
    if prev_row is not None:
        prev_txt = (f"Previous: heat={prev_row.get('heating_setpoint_c')}°C, "
                    f"cool={prev_row.get('cooling_setpoint_c')}°C → ")
    st.markdown(f"""
        <div class="timeline-row">
            <div class="timeline-time">t={row['sim_time_hours']:.2f}h &nbsp;·&nbsp; <span class="{cls}">{label}</span></div>
            <div class="timeline-note">{prev_txt}New: heat={row.get('heating_setpoint_c')}°C, cool={row.get('cooling_setpoint_c')}°C</div>
            <div class="timeline-note" style="color:#8B96AC;">{note_clean}</div>
        </div>
    """, unsafe_allow_html=True)
    prev_row = row
panel_end()

# --------------------------------------------------------------------- #
# Comparison panel: current vs previous cycle
# --------------------------------------------------------------------- #
panel_start("🔀 Comparison — Current vs Previous Cycle")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Current**")
    st.write({
        "Electricity (W)": round(latest["facility_electricity_w"], 1),
        "Avg Temp (°C)": round(latest["avg_zone_temp_c"], 2) if pd.notna(latest.get("avg_zone_temp_c")) else "N/A",
        "PMV": round(latest["avg_pmv"], 3) if pd.notna(latest.get("avg_pmv")) else "N/A",
        "Heating SP": latest.get("heating_setpoint_c"),
        "Cooling SP": latest.get("cooling_setpoint_c"),
    })
with c2:
    st.markdown("**Previous**")
    st.write({
        "Electricity (W)": round(prev["facility_electricity_w"], 1),
        "Avg Temp (°C)": round(prev["avg_zone_temp_c"], 2) if pd.notna(prev.get("avg_zone_temp_c")) else "N/A",
        "PMV": round(prev["avg_pmv"], 3) if pd.notna(prev.get("avg_pmv")) else "N/A",
        "Heating SP": prev.get("heating_setpoint_c"),
        "Cooling SP": prev.get("cooling_setpoint_c"),
    })
panel_end()

# --------------------------------------------------------------------- #
# History panel
# --------------------------------------------------------------------- #
with st.expander("📋 Snapshot History (raw log)"):
    st.dataframe(
        ai_df[["sim_time_hours", "avg_zone_temp_c", "avg_pmv", "facility_electricity_w",
               "heating_setpoint_c", "cooling_setpoint_c", "note"]].tail(100),
        use_container_width=True, height=360,
    )

st.markdown(
    f'<div style="text-align:center; color:{MUTED}; font-size:0.78rem; margin-top:1.5rem;">'
    f'Smart Building Agents · BMS Console · EnergyPlus + Local LLM (Qwen) · Honeywell Hackathon PoC</div>',
    unsafe_allow_html=True,
)