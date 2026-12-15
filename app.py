import numpy as np
import pandas as pd
import streamlit as st
from simulator import DEFAULT_TASKS, run_monte_carlo

st.set_page_config(
    page_title="Monte Carlo PMO Simulator",
    page_icon="🎲",
    layout="wide",
)

st.title("🎲 Monte Carlo Program Cost & Schedule Simulator")
st.caption("Quantify cost-overrun and schedule-slip risk using 3-point estimates (Optimistic / Most Likely / Pessimistic).")

with st.sidebar:
    st.header("Simulation Parameters")
    n_sims = st.slider("Simulations", min_value=1000, max_value=50000, value=10000, step=1000)
    target_budget = st.number_input("Target Budget (₹ Cr / $M)", min_value=1.0, value=9.5, step=0.5)
    target_weeks = st.number_input("Target Deadline (Weeks)", min_value=1.0, value=24.0, step=1.0)

st.subheader("1. Work Packages (3-Point Estimates)")
tasks_df = st.data_editor(DEFAULT_TASKS, num_rows="dynamic", use_container_width=True)

costs, weeks = run_monte_carlo(tasks_df, n_sims=n_sims)

p50_cost, p80_cost, p90_cost = np.percentile(costs, [50, 80, 90])
p50_wks, p80_wks, p90_wks = np.percentile(weeks, [50, 80, 90])
prob_budget = float(np.mean(costs <= target_budget) * 100)
prob_schedule = float(np.mean(weeks <= target_weeks) * 100)

st.divider()
st.subheader("2. Risk & Confidence Forecast")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Chance Within Budget", f"{prob_budget:.1f}%", f"Target: {target_budget}")
c2.metric("P80 Recommended Budget", f"{p80_cost:.2f}", f"P50: {p50_cost:.2f} | P90: {p90_cost:.2f}")
c3.metric("Chance On-Time", f"{prob_schedule:.1f}%", f"Target: {target_weeks} wks")
c4.metric("P80 Schedule (Weeks)", f"{p80_wks:.1f} wks", f"P50: {p50_wks:.1f} | P90: {p90_wks:.1f}")

col_a, col_b = st.columns(2)
with col_a:
    st.markdown("**Cost Distribution (Histogram)**")
    hist_c, edges_c = np.histogram(costs, bins=25)
    df_c = pd.DataFrame({"Cost": np.round(edges_c[:-1], 2), "Frequency": hist_c}).set_index("Cost")
    st.bar_chart(df_c)

with col_b:
    st.markdown("**Schedule Distribution (Weeks)**")
    hist_w, edges_w = np.histogram(weeks, bins=25)
    df_w = pd.DataFrame({"Weeks": np.round(edges_w[:-1], 1), "Frequency": hist_w}).set_index("Weeks")
    st.bar_chart(df_w)
