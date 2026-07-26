"""
app.py
Module 4b — The Quantitative Savings Dashboard deliverable, rebuilt as
"Smart Building Agents" with a vertical layout, live-updating charts, and
per-zone detail (works for any number of zones, any building).

Run:
    set PYTHONPATH=%PYTHONPATH%;.
    streamlit run src/dashboard/app.py
"""

import os
import streamlit as st
import plotly.graph_objects as go

from src.dashboard.data_export import (
    load_run, compare, zone_names_in, zone_timeseries,
)
from src.utils.config import DEFAULT_CONFIG

try:
    from streamlit_autorefresh import st_autorefresh
    HAS_AUTOREFRESH = True
except ImportError:
    HAS_AUTOREFRESH = False

# --------------------------------------------------------------------- #
# Page config + design system
# --------------------------------------------------------------------- #
st.set_page_config(
    page_title="Smart Building Agents",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

INK = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"
CARD_BG = "#FFFFFF"
PAGE_BG = "#F8FAFC"
ACCENT = "#2563EB"        # blue — "smart building" tech feel
ACCENT_DARK = "#1D4ED8"
GOOD = "#059669"
BAD = "#DC2626"
BASELINE_COLOR = "#94A3B8"
AI_COLOR = "#2563EB"

ZONE_PALETTE = ["#2563EB", "#DB2777", "#059669", "#D97706",
                 "#7C3AED", "#0891B2", "#DC2626", "#65A30D"]

st.markdown(f"""
<style>
    #MainMenu, footer, header {{ visibility: hidden; }}
    .stApp {{ background-color: {PAGE_BG}; }}
    .block-container {{ padding-top: 1.8rem; max-width: 1180px; }}

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {INK};
    }}

    .sb-title {{
        font-size: 2.1rem; font-weight: 800; letter-spacing: -0.02em;
        margin-bottom: 0; color: {INK};
    }}
    .sb-subtitle {{ color: {MUTED}; font-size: 0.95rem; margin-top: 0.15rem; margin-bottom: 1.6rem; }}

    .kpi-card {{
        background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 14px;
        padding: 1.15rem 1.3rem; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
    }}
    .kpi-label {{
        font-size: 0.75rem; font-weight: 700; color: {MUTED};
        text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.35rem;
    }}
    .kpi-value {{ font-size: 1.75rem; font-weight: 800; color: {INK}; line-height: 1.1; }}
    .kpi-delta-good {{ color: {GOOD}; font-size: 0.85rem; font-weight: 700; margin-top: 0.3rem; }}
    .kpi-delta-bad {{ color: {BAD}; font-size: 0.85rem; font-weight: 700; margin-top: 0.3rem; }}
    .kpi-na {{ color: {MUTED}; font-size: 0.85rem; margin-top: 0.3rem; }}

    .chart-card {{
        background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 16px;
        padding: 1.3rem 1.4rem 0.6rem 1.4rem; margin-top: 1.3rem;
        box-shadow: 0 1px 3px rgba(15,23,42,0.05);
    }}
    .chart-title {{ font-size: 1.05rem; font-weight: 800; color: {INK}; margin-bottom: 0.1rem; }}
    .chart-subtitle {{ font-size: 0.82rem; color: {MUTED}; margin-bottom: 0.6rem; }}

    .live-badge {{
        display: inline-block; padding: 0.2rem 0.65rem; border-radius: 999px;
        font-size: 0.72rem; font-weight: 700; background: #FEF2F2; color: {BAD};
        margin-left: 0.6rem; animation: pulse 1.6s infinite;
    }}
    @keyframes pulse {{ 0%,100% {{ opacity: 1; }} 50% {{ opacity: 0.45; }} }}
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    plot_bgcolor=CARD_BG, paper_bgcolor=CARD_BG,
    font=dict(family="Inter, sans-serif", color=INK, size=12),
    margin=dict(l=10, r=10, t=10, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    xaxis=dict(gridcolor=BORDER, zeroline=False, title="Simulation time (hours)"),
    yaxis=dict(gridcolor=BORDER, zeroline=False),
)


def chart_header(title: str, subtitle: str = ""):
    st.markdown(f'<div class="chart-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="chart-subtitle">{subtitle}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------- #
st.sidebar.markdown("### ⚙️ Controls")
live_mode = st.sidebar.toggle("Live simulation mode", value=True,
                               help="Auto-refresh while a run is in progress so charts grow as new data arrives.")
refresh_secs = st.sidebar.slider("Refresh interval (seconds)", 1, 10, 2, disabled=not live_mode)

if live_mode:
    if HAS_AUTOREFRESH:
        st_autorefresh(interval=refresh_secs * 1000, key="live_refresh_tick")
    else:
        st.sidebar.warning("Install `streamlit-autorefresh` for auto-refresh: `pip install streamlit-autorefresh`")

# --------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------- #
title_col, badge_col = st.columns([5, 1])
with title_col:
    live_html = ' <span class="live-badge">● LIVE BMS</span>' if live_mode else ""
    st.markdown(f'<div class="sb-title">🏢 Smart Building Agents{live_html}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sb-subtitle">Closed-loop AI energy optimization — baseline vs autonomous agent</div>',
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------- #
# Load data
# --------------------------------------------------------------------- #
baseline_path = DEFAULT_CONFIG.baseline_log_csv
ai_path = DEFAULT_CONFIG.ai_log_csv

if not (os.path.exists(baseline_path) and os.path.exists(ai_path)):
    st.warning(
        f"No run data found yet. Launch parallel simulations first:\n\n"
        f"```powershell\npython scripts/run_parallel.py\n```\n\n"
        f"Expected files:\n- `{baseline_path}`\n- `{ai_path}`"
    )
    st.stop()

try:
    baseline_df = load_run(baseline_path)
    ai_df = load_run(ai_path)
except Exception as e:
    st.error(f"Could not read run data (it may be mid-write): {e}")
    st.stop()

if len(ai_df) < 2 or len(baseline_df) < 2:
    st.info("Waiting for enough simulation data to plot... (this updates automatically in live mode)")
    st.stop()

pmv_band = DEFAULT_CONFIG.control_targets.pmv_comfort_band
results = compare(baseline_df, ai_df, pmv_band)
b, a = results["baseline"], results["ai"]
zones = zone_names_in(ai_df)

# --------------------------------------------------------------------- #
# KPI row
# --------------------------------------------------------------------- #
def kpi(label, value, delta=None, good=True, na=False):
    if na:
        body = f'<div class="kpi-na">Not available for this building</div>'
    elif delta is not None:
        cls = "kpi-delta-good" if good else "kpi-delta-bad"
        arrow = "↓" if good else "↑"
        body = f'<div class="{cls}">{arrow} {delta}</div>'
    else:
        body = ""
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {body}
        </div>
    """, unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
with col1:
    kpi("Energy Consumed (AI)", f"{a['total_kwh']:,} kWh",
        f"{results['pct_energy_reduction']}% vs baseline", good=results['pct_energy_reduction'] >= 0)
with col2:
    kpi("Peak Demand (AI)", f"{a['peak_w']:,.0f} W",
        f"{results['pct_peak_reduction']}% vs baseline", good=results['pct_peak_reduction'] >= 0)
with col3:
    if a["comfort_available"]:
        kpi("Comfort Compliance", f"{a['comfort_compliance_pct']}%",
            f"{results['comfort_delta_pts']:+.1f} pts vs baseline", good=results['comfort_delta_pts'] >= 0)
    else:
        kpi("Comfort Compliance", "—", na=True)
with col4:
    kpi("Zones Monitored", f"{len(zones)}",
        f"live" if live_mode else f"{a['duration_hours']:.1f}h simulated", good=True)

# --------------------------------------------------------------------- #
# Chart 1 — Electricity comparison (vertical stack starts here)
# --------------------------------------------------------------------- #
st.markdown('<div class="chart-card">', unsafe_allow_html=True)
chart_header("⚡ Electricity Draw — Baseline vs AI-Controlled",
             "Facility-wide power consumption over the simulation horizon")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=baseline_df["sim_time_hours"], y=baseline_df["facility_electricity_w"],
    name="Baseline (fixed setpoints)", line=dict(color=BASELINE_COLOR, width=2, dash="dot"),
))
fig.add_trace(go.Scatter(
    x=ai_df["sim_time_hours"], y=ai_df["facility_electricity_w"],
    name="AI closed-loop", line=dict(color=AI_COLOR, width=2.5),
    fill="tonexty", fillcolor="rgba(37,99,235,0.08)",
))
# Highlight the latest point so live growth is obvious at a glance.
fig.add_trace(go.Scatter(
    x=[ai_df["sim_time_hours"].iloc[-1]], y=[ai_df["facility_electricity_w"].iloc[-1]],
    mode="markers", marker=dict(color=AI_COLOR, size=10, line=dict(color="white", width=2)),
    name="Latest reading", showlegend=False,
))
fig.update_layout(**PLOTLY_LAYOUT, height=340, yaxis_title="Facility Electricity (W)")
st.plotly_chart(fig, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------- #
# Chart 2 — Per-zone temperature (vertical, below chart 1)
# --------------------------------------------------------------------- #
st.markdown('<div class="chart-card">', unsafe_allow_html=True)
chart_header("🌡️ Per-Zone Temperature — AI-Controlled Run",
             f"Individual reading for each of the {len(zones)} zones so comfort changes are visible per room, not just averaged away")

zone_temp_df = zone_timeseries(ai_df, "zone_temps_json")
if not zone_temp_df.empty:
    default_zones = zones[:5]
    selected_zones = st.multiselect("Zones to show", zones, default=default_zones, key="zone_temp_select")
    fig2 = go.Figure()
    for i, z in enumerate(selected_zones):
        if z in zone_temp_df.columns:
            fig2.add_trace(go.Scatter(
                x=zone_temp_df.index, y=zone_temp_df[z],
                name=z, line=dict(color=ZONE_PALETTE[i % len(ZONE_PALETTE)], width=2),
            ))
    fig2.update_layout(**PLOTLY_LAYOUT, height=360, yaxis_title="Zone Temperature (°C)")
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No per-zone temperature data logged yet.")
st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------- #
# Chart 3 — Comfort (PMV), only if this building has it
# --------------------------------------------------------------------- #
st.markdown('<div class="chart-card">', unsafe_allow_html=True)
chart_header("😊 Thermal Comfort — PMV vs Acceptable Band",
             "Predicted Mean Vote, shaded band shows the ASHRAE-55 comfort target")

if a["comfort_available"]:
    fig3 = go.Figure()
    fig3.add_hrect(y0=pmv_band[0], y1=pmv_band[1], fillcolor=GOOD, opacity=0.08, line_width=0,
                   annotation_text="Comfort band", annotation_position="top left")
    fig3.add_trace(go.Scatter(
        x=baseline_df["sim_time_hours"], y=baseline_df["avg_pmv"],
        name="Baseline PMV", line=dict(color=BASELINE_COLOR, width=2, dash="dot"),
    ))
    fig3.add_trace(go.Scatter(
        x=ai_df["sim_time_hours"], y=ai_df["avg_pmv"],
        name="AI-controlled PMV", line=dict(color=AI_COLOR, width=2.5),
    ))
    fig3.update_layout(**PLOTLY_LAYOUT, height=320, yaxis_title="PMV")
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info(
        "This building model doesn't enable the FANGER thermal comfort model "
        "(no `People` objects with a comfort model, or PMV was never requested), "
        "so PMV isn't available. Zone temperature above is the best comfort proxy for this building."
    )
st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------- #
# Chart 4 — Setpoint decisions
# --------------------------------------------------------------------- #
st.markdown('<div class="chart-card">', unsafe_allow_html=True)
chart_header("🎛️ AI Agent Setpoint Decisions",
             "Heating/cooling setpoints the agent chose, against actual average zone temperature")

fig4 = go.Figure()
fig4.add_trace(go.Scatter(
    x=ai_df["sim_time_hours"], y=ai_df["heating_setpoint_c"],
    name="Heating setpoint", line=dict(color="#D97706", width=2, shape="hv"),
))
fig4.add_trace(go.Scatter(
    x=ai_df["sim_time_hours"], y=ai_df["cooling_setpoint_c"],
    name="Cooling setpoint", line=dict(color="#0891B2", width=2, shape="hv"),
))
fig4.add_trace(go.Scatter(
    x=ai_df["sim_time_hours"], y=ai_df["avg_zone_temp_c"],
    name="Actual avg. zone temp", line=dict(color=INK, width=1.5, dash="dot"),
))
fig4.update_layout(**PLOTLY_LAYOUT, height=320, yaxis_title="Temperature (°C)")
st.plotly_chart(fig4, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------- #
# Raw data (collapsible)
# --------------------------------------------------------------------- #
with st.expander("📋 Raw AI decision log"):
    st.dataframe(
        ai_df[["sim_time_hours", "avg_zone_temp_c", "avg_pmv", "facility_electricity_w",
               "heating_setpoint_c", "cooling_setpoint_c", "note"]],
        use_container_width=True, height=320,
    )

st.markdown(
    f'<div style="text-align:center; color:{MUTED}; font-size:0.8rem; margin-top:2rem;">'
    f'Smart Building Agents · EnergyPlus + Local LLM · Honeywell Hackathon PoC</div>',
    unsafe_allow_html=True,
)
