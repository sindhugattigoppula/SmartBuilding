"""
app.py
Module 4b — The Quantitative Savings Dashboard deliverable.

Run:
    set PYTHONPATH=%PYTHONPATH%;.
    streamlit run src/dashboard/app.py
"""

import os
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.dashboard.data_export import load_run, compute_summary, compare
from src.utils.config import DEFAULT_CONFIG

# --------------------------------------------------------------------- #
# Page config + design system
# --------------------------------------------------------------------- #
st.set_page_config(
    page_title="Eco-Loop Building Agents",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

INK = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"
CARD_BG = "#FFFFFF"
PAGE_BG = "#F8FAFC"
ACCENT = "#10B981"        # emerald — "eco" without being cliché green
ACCENT_DARK = "#059669"
WARN = "#F59E0B"
BASELINE_COLOR = "#94A3B8"
AI_COLOR = "#10B981"

st.markdown(f"""
<style>
    #MainMenu, footer, header {{ visibility: hidden; }}
    .stApp {{ background-color: {PAGE_BG}; }}
    .block-container {{ padding-top: 2.2rem; max-width: 1280px; }}

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {INK};
    }}

    .eco-title {{
        font-size: 2rem; font-weight: 700; letter-spacing: -0.02em;
        margin-bottom: 0; color: {INK};
    }}
    .eco-subtitle {{
        color: {MUTED}; font-size: 0.95rem; margin-top: 0.15rem; margin-bottom: 1.8rem;
    }}

    .kpi-card {{
        background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 14px;
        padding: 1.25rem 1.4rem; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
    }}
    .kpi-label {{
        font-size: 0.78rem; font-weight: 600; color: {MUTED};
        text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.4rem;
    }}
    .kpi-value {{ font-size: 1.9rem; font-weight: 700; color: {INK}; line-height: 1.1; }}
    .kpi-delta-good {{ color: {ACCENT_DARK}; font-size: 0.9rem; font-weight: 600; margin-top: 0.3rem; }}
    .kpi-delta-bad {{ color: #DC2626; font-size: 0.9rem; font-weight: 600; margin-top: 0.3rem; }}

    .section-header {{
        font-size: 1.1rem; font-weight: 700; margin-top: 2.2rem; margin-bottom: 0.8rem; color: {INK};
    }}

    .status-pill {{
        display: inline-block; padding: 0.2rem 0.7rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; margin-left: 0.6rem;
    }}
    .pill-good {{ background: #ECFDF5; color: {ACCENT_DARK}; }}
    .pill-warn {{ background: #FFFBEB; color: #B45309; }}
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    plot_bgcolor=CARD_BG, paper_bgcolor=CARD_BG,
    font=dict(family="Inter, sans-serif", color=INK, size=12),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    xaxis=dict(gridcolor=BORDER, zeroline=False, title="Simulation time (hours)"),
    yaxis=dict(gridcolor=BORDER, zeroline=False),
)

# --------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------- #
st.markdown('<div class="eco-title">🌿 Eco-Loop Building Agents</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="eco-subtitle">Closed-loop AI energy optimization — baseline vs autonomous agent</div>',
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------- #
# Load data
# --------------------------------------------------------------------- #
baseline_path = DEFAULT_CONFIG.baseline_log_csv
ai_path = DEFAULT_CONFIG.ai_log_csv

if not (os.path.exists(baseline_path) and os.path.exists(ai_path)):
    st.warning(
        f"No run data found yet. Run these first:\n\n"
        f"```\npython scripts/run_baseline.py\npython scripts/run_ai_loop.py\n```\n\n"
        f"Expected files:\n- `{baseline_path}`\n- `{ai_path}`"
    )
    st.stop()

baseline_df = load_run(baseline_path)
ai_df = load_run(ai_path)
pmv_band = DEFAULT_CONFIG.control_targets.pmv_comfort_band
results = compare(baseline_df, ai_df, pmv_band)
b, a = results["baseline"], results["ai"]

# --------------------------------------------------------------------- #
# KPI row
# --------------------------------------------------------------------- #
def kpi(label, value, delta=None, good=True):
    delta_html = ""
    if delta is not None:
        cls = "kpi-delta-good" if good else "kpi-delta-bad"
        arrow = "↓" if good else "↑"
        delta_html = f'<div class="{cls}">{arrow} {delta}</div>'
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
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
    kpi("Comfort Compliance", f"{a['comfort_compliance_pct']}%",
        f"{results['comfort_delta_pts']:+.1f} pts vs baseline", good=results['comfort_delta_pts'] >= 0)
with col4:
    kpi("Avg PMV (AI)", f"{a['avg_pmv']:+.2f}",
        f"target band {pmv_band[0]} to {pmv_band[1]}", good=abs(a['avg_pmv']) <= 0.5)

# --------------------------------------------------------------------- #
# Energy comparison chart
# --------------------------------------------------------------------- #
st.markdown('<div class="section-header">Electricity Draw — Baseline vs AI-Controlled</div>', unsafe_allow_html=True)

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=baseline_df["sim_time_hours"], y=baseline_df["facility_electricity_w"],
    name="Baseline (fixed setpoints)", line=dict(color=BASELINE_COLOR, width=2, dash="dot"),
))
fig.add_trace(go.Scatter(
    x=ai_df["sim_time_hours"], y=ai_df["facility_electricity_w"],
    name="AI closed-loop", line=dict(color=AI_COLOR, width=2.5),
    fill="tonexty", fillcolor="rgba(16,185,129,0.08)",
))
fig.update_layout(**PLOTLY_LAYOUT, height=380, yaxis_title="Facility Electricity (W)")
st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------- #
# Comfort (PMV) chart with shaded acceptable band
# --------------------------------------------------------------------- #
st.markdown('<div class="section-header">Thermal Comfort — PMV vs Acceptable Band</div>', unsafe_allow_html=True)

fig2 = go.Figure()
fig2.add_hrect(y0=pmv_band[0], y1=pmv_band[1], fillcolor=ACCENT, opacity=0.08, line_width=0,
               annotation_text="Comfort band", annotation_position="top left")
fig2.add_trace(go.Scatter(
    x=baseline_df["sim_time_hours"], y=baseline_df["avg_pmv"],
    name="Baseline PMV", line=dict(color=BASELINE_COLOR, width=2, dash="dot"),
))
fig2.add_trace(go.Scatter(
    x=ai_df["sim_time_hours"], y=ai_df["avg_pmv"],
    name="AI-controlled PMV", line=dict(color=AI_COLOR, width=2.5),
))
fig2.update_layout(**PLOTLY_LAYOUT, height=340, yaxis_title="PMV")
st.plotly_chart(fig2, use_container_width=True)

# --------------------------------------------------------------------- #
# Setpoints over time (AI decisions)
# --------------------------------------------------------------------- #
st.markdown('<div class="section-header">AI Agent Setpoint Decisions</div>', unsafe_allow_html=True)

fig3 = make_subplots(specs=[[{"secondary_y": False}]])
fig3.add_trace(go.Scatter(
    x=ai_df["sim_time_hours"], y=ai_df["heating_setpoint_c"],
    name="Heating setpoint", line=dict(color="#F59E0B", width=2, shape="hv"),
))
fig3.add_trace(go.Scatter(
    x=ai_df["sim_time_hours"], y=ai_df["cooling_setpoint_c"],
    name="Cooling setpoint", line=dict(color="#3B82F6", width=2, shape="hv"),
))
fig3.add_trace(go.Scatter(
    x=ai_df["sim_time_hours"], y=ai_df["avg_zone_temp_c"],
    name="Actual zone temp", line=dict(color=INK, width=1.5, dash="dot"),
))
fig3.update_layout(**PLOTLY_LAYOUT, height=340, yaxis_title="Temperature (°C)")
st.plotly_chart(fig3, use_container_width=True)

# --------------------------------------------------------------------- #
# Raw data + decision notes (collapsible, for judges who want to dig in)
# --------------------------------------------------------------------- #
with st.expander("Raw AI decision log"):
    st.dataframe(
        ai_df[["sim_time_hours", "avg_zone_temp_c", "avg_pmv", "facility_electricity_w",
               "heating_setpoint_c", "cooling_setpoint_c", "note"]],
        use_container_width=True, height=320,
    )

st.markdown(
    f'<div style="text-align:center; color:{MUTED}; font-size:0.8rem; margin-top:2rem;">'
    f'Eco-Loop Building Agents · EnergyPlus + Local LLM · Honeywell Hackathon PoC</div>',
    unsafe_allow_html=True,
)
