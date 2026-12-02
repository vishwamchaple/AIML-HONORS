from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
OUTPUT = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from supplychain.pipeline import run_pipeline  # noqa: E402

# ----------------------------- Page configuration -----------------------------
st.set_page_config(
    page_title="SupplyChain IQ | Control Tower",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling -----------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --ink:#e8eef9; --muted:#91a0b8; --panel:#111c30; --panel2:#15233a; --line:rgba(148,163,184,.16); --cyan:#45d6d0; --blue:#6ea8fe; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background: radial-gradient(ellipse at 15% 0%, #172b49 0%, #0a1221 42%, #080f1b 100%); color:var(--ink); }
    [data-testid="stHeader"] { background:rgba(8,15,27,.65); }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#101c30 0%,#0b1424 100%); border-right:1px solid var(--line); }
    [data-testid="stSidebar"] * { color:var(--ink); }
    h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.03em; color:#f3f7ff; }
    h1 { font-size:2.35rem !important; }
    p, label, .stCaption { color:#aab8cc; }
    .hero { padding:1.55rem 1.7rem; border:1px solid rgba(110,168,254,.24); border-radius:22px; background:linear-gradient(115deg,rgba(31,58,91,.94),rgba(17,32,54,.88) 58%,rgba(18,48,61,.86)); box-shadow:0 18px 55px rgba(0,0,0,.18); margin-bottom:1.2rem; }
    .eyebrow { color:#73e2dc; font-size:.72rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
    .hero-title { font-family:'Space Grotesk',sans-serif; font-size:2rem; font-weight:700; color:#f5f8ff; margin:.35rem 0 .4rem; }
    .hero-copy { color:#b8c7dc; max-width:780px; font-size:.96rem; }
    .metric-card { background:linear-gradient(145deg,rgba(22,37,60,.96),rgba(14,26,44,.96)); border:1px solid var(--line); border-radius:17px; padding:1rem 1.1rem; min-height:112px; }
    .metric-label { color:#91a4bf; font-size:.78rem; font-weight:600; letter-spacing:.04em; text-transform:uppercase; }
    .metric-value { color:#f4f7ff; font-family:'Space Grotesk',sans-serif; font-size:1.8rem; font-weight:700; margin-top:.35rem; }
    .metric-note { color:#6fdfd5; font-size:.76rem; margin-top:.12rem; }
    .section-kicker { color:#6fe0d7; text-transform:uppercase; letter-spacing:.13em; font-size:.7rem; font-weight:700; margin-bottom:.25rem; }
    .panel { background:rgba(17,28,48,.78); border:1px solid var(--line); border-radius:18px; padding:1rem 1.15rem; }
    .pill { display:inline-block; padding:.28rem .62rem; border-radius:999px; background:rgba(69,214,208,.1); color:#76e5dc; border:1px solid rgba(69,214,208,.2); font-size:.72rem; font-weight:700; }
    div.stButton > button { border:0; border-radius:11px; background:linear-gradient(100deg,#35c9c4,#5799f6); color:#061522; font-weight:700; min-height:2.8rem; }
    div.stButton > button:hover { color:#061522; border:0; filter:brightness(1.08); }
    .stDownloadButton button { border-radius:10px; }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    [data-baseweb="tab-list"] { gap:.45rem; }
    [data-baseweb="tab"] { background:rgba(17,28,48,.8); border-radius:10px 10px 0 0; padding:.55rem 1rem; }
    [data-baseweb="tab-highlight"] { background:#45d6d0; }
    hr { border-color:var(--line); }
    .small-muted { color:#8495ae; font-size:.82rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Helpers ------------------------------------------
@st.cache_data(show_spinner=False)
def read_csv_cached(path_string: str, modified: float) -> Optional[pd.DataFrame]:
    path = Path(path_string)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return None


def load_csv(filename: str) -> Optional[pd.DataFrame]:
    path = OUTPUT / filename
    return read_csv_cached(str(path), path.stat().st_mtime if path.exists() else 0.0)


def money_or_number(value: float, suffix: str = "") -> str:
    if pd.isna(value):
        return "—"
    return f"{value:,.2f}{suffix}"


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def style_plot(fig, height: int = 360):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#b8c7dc", family="DM Sans"),
        margin=dict(l=12, r=12, t=38, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.12)"),
        yaxis=dict(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.12)"),
    )
    return fig


def has_results() -> bool:
    return (OUTPUT / "bullwhip_summary.csv").exists() and (OUTPUT / "daily_movements.csv").exists()

# ----------------------------- Sidebar ------------------------------------------
with st.sidebar:
    st.markdown("<div class='eyebrow'>ADVANCED PYTHON · ML ENGINE</div>", unsafe_allow_html=True)
    st.markdown("## 📦 SupplyChain IQ")
    st.caption("Multi-echelon control tower")
    st.markdown("---")
    page = st.radio(
        "WORKSPACE",
        ["Executive Overview", "Bullwhip Analysis", "Demand Forecasting", "Inventory Optimization", "Data Explorer"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Simulation controls**")
    sim_days = st.slider("Simulation horizon (days)", 60, 365, 180, 15)
    sim_seed = st.number_input("Random seed", min_value=1, max_value=999999, value=42, step=1)
    run_clicked = st.button("▶  Run simulation", use_container_width=True)
    st.markdown("<div class='small-muted'>Spark audit is disabled by default. The core Python + ML pipeline runs without Hadoop.</div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<span class='pill'>4 supply-chain tiers</span> &nbsp; <span class='pill'>3 sample SKUs</span>", unsafe_allow_html=True)
    st.caption("Assignment 14 · Inventory & Bullwhip Engine")

# ----------------------------- Run pipeline -------------------------------------
if run_clicked:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    progress = st.progress(0, text="Preparing simulation...")
    try:
        progress.progress(12, text="Simulating four-echelon supply chain...")
        # The core pipeline defaults to with_spark=False and with_deep_learning=False.
        result = run_pipeline(
            output_dir=str(OUTPUT),
            days=int(sim_days),
            seed=int(sim_seed),
            with_spark=False,
            with_deep_learning=False,
        )
        progress.progress(100, text="Simulation completed.")
        st.session_state["last_run"] = {
            "days": int(sim_days), "seed": int(sim_seed),
            "completed": pd.Timestamp.now().strftime("%d %b %Y, %I:%M %p"),
        }
        read_csv_cached.clear()
        st.success("Simulation completed. Dashboard data has been refreshed.")
    except Exception as exc:
        progress.empty()
        st.error(f"The core simulation could not finish: {exc}")
        st.info("Check the terminal traceback. This run does not invoke PySpark; the optional Spark audit remains disabled.")

# ----------------------------- Load data ----------------------------------------
bullwhip = load_csv("bullwhip_summary.csv")
forecast_metrics = load_csv("forecast_metrics.csv")
forecast_predictions = load_csv("forecast_predictions.csv")
policy = load_csv("inventory_policy.csv")
movements = load_csv("daily_movements.csv")
optimized = load_csv("inventory_optimized.csv")
demand = load_csv("customer_demand.csv")

# ----------------------------- Header --------------------------------------------
st.markdown(
    "<div class='hero'><div class='eyebrow'>SUPPLY CHAIN INTELLIGENCE PLATFORM</div>"
    "<div class='hero-title'>See the ripple. Control the chain.</div>"
    "<div class='hero-copy'>A decision-support dashboard for demand amplification, machine-learning forecasts, "
    "and inventory policy optimization across Retailer → Wholesaler → Distributor → Factory.</div></div>",
    unsafe_allow_html=True,
)

if not has_results():
    st.markdown("### Your control tower is ready")
    st.write("Run the first simulation from the left panel to generate the reports and interactive analytics.")
    a, b, c = st.columns(3)
    with a:
        metric_card("Supply chain tiers", "04", "Retailer to Factory")
    with b:
        metric_card("Analytics modules", "03", "Bullwhip · Forecast · Inventory")
    with c:
        metric_card("Execution mode", "LOCAL", "Python pipeline · Spark optional")
    st.stop()

if movements is None or bullwhip is None:
    st.error("Some required output files are missing or unreadable. Run a fresh simulation.")
    st.stop()

# Common selectors and summary metrics
skus = sorted(movements["sku"].dropna().unique().tolist()) if "sku" in movements else []
echelons = ["Retailer", "Wholesaler", "Distributor", "Factory"]
selected_sku = st.selectbox("Product / SKU", skus, key="global_sku") if skus else None
avg_bullwhip = float(bullwhip["bullwhip_ratio"].mean()) if "bullwhip_ratio" in bullwhip else float("nan")
stockouts = float(optimized["optimized_stockout"].sum()) if optimized is not None and "optimized_stockout" in optimized else 0.0
avg_mae = float(forecast_metrics["mae"].mean()) if forecast_metrics is not None and "mae" in forecast_metrics else float("nan")

if page == "Executive Overview":
    st.markdown("<div class='section-kicker'>LIVE PERFORMANCE SNAPSHOT</div><h2>Executive overview</h2>", unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    with k1: metric_card("Average bullwhip ratio", money_or_number(avg_bullwhip), "Across all SKUs and tiers")
    with k2: metric_card("Forecast MAE", money_or_number(avg_mae), "Lower is better")
    with k3: metric_card("Optimized stockouts", money_or_number(stockouts), "Units unmet in policy simulation")
    with k4: metric_card("Movement records", f"{len(movements):,}", f"{movements['day'].nunique()} simulated days")

    left, right = st.columns([1.5, 1])
    with left:
        st.markdown("#### Demand and echelon orders")
        sku_mov = movements[movements["sku"] == selected_sku]
        series = sku_mov.groupby(["day", "echelon"], as_index=False).agg(order=("order", "sum"), demand=("demand", "sum"))
        fig = px.line(series, x="day", y="order", color="echelon", color_discrete_sequence=["#45d6d0", "#6ea8fe", "#b69cff", "#ffbd69"])
        st.plotly_chart(style_plot(fig, 390), use_container_width=True)
    with right:
        st.markdown("#### Bullwhip by tier")
        bw_sku = bullwhip[bullwhip["sku"] == selected_sku]
        fig = px.bar(bw_sku, x="echelon", y="bullwhip_ratio", color="echelon", color_discrete_sequence=["#45d6d0", "#6ea8fe", "#b69cff", "#ffbd69"])
        fig.add_hline(y=1, line_dash="dash", line_color="#f6bd60", annotation_text="No amplification")
        st.plotly_chart(style_plot(fig, 390), use_container_width=True)

    st.markdown("#### Inventory position across the network")
    inv = movements[movements["sku"] == selected_sku].groupby(["day", "echelon"], as_index=False)["inventory"].mean()
    fig = px.area(inv, x="day", y="inventory", color="echelon", color_discrete_sequence=["#45d6d0", "#6ea8fe", "#b69cff", "#ffbd69"])
    st.plotly_chart(style_plot(fig, 330), use_container_width=True)

    if "last_run" in st.session_state:
        meta = st.session_state["last_run"]
        st.caption(f"Last run: {meta['completed']} · {meta['days']} days · seed {meta['seed']}")
    else:
        st.caption("Showing the latest available output files in the outputs/ folder.")

elif page == "Bullwhip Analysis":
    st.markdown("<div class='section-kicker'>ORDER VARIANCE AMPLIFICATION</div><h2>Bullwhip analysis</h2>", unsafe_allow_html=True)
    st.markdown("**Bullwhip Ratio** = Variance of echelon orders ÷ Variance of customer demand")
    bw = bullwhip.copy()
    c1, c2 = st.columns([1.25, 1])
    with c1:
        fig = px.bar(bw, x="echelon", y="bullwhip_ratio", color="sku", barmode="group", color_discrete_sequence=["#45d6d0", "#6ea8fe", "#b69cff"])
        fig.add_hline(y=1, line_dash="dash", line_color="#ffbd69", annotation_text="Ratio = 1")
        st.plotly_chart(style_plot(fig, 390), use_container_width=True)
    with c2:
        heat = bw.pivot(index="sku", columns="echelon", values="bullwhip_ratio").reindex(columns=echelons)
        fig = px.imshow(heat, text_auto=".2f", aspect="auto", color_continuous_scale="Tealgrn", labels=dict(color="Ratio"))
        st.plotly_chart(style_plot(fig, 390), use_container_width=True)
    st.markdown("#### Detailed variance breakdown")
    st.dataframe(bw.style.format({"demand_variance": "{:.2f}", "order_variance": "{:.2f}", "bullwhip_ratio": "{:.3f}"}), use_container_width=True, hide_index=True)
    st.download_button("Download bullwhip report", bw.to_csv(index=False), "bullwhip_summary.csv", "text/csv")

elif page == "Demand Forecasting":
    st.markdown("<div class='section-kicker'>MACHINE LEARNING PERFORMANCE</div><h2>Demand forecasting</h2>", unsafe_allow_html=True)
    if forecast_metrics is None or forecast_predictions is None:
        st.warning("Forecast output files are missing. Run a fresh simulation.")
    else:
        selected_pred = forecast_predictions[forecast_predictions["sku"] == selected_sku]
        selected_metric = forecast_metrics[forecast_metrics["sku"] == selected_sku]
        if not selected_metric.empty:
            m1, m2, m3 = st.columns(3)
            with m1: metric_card("Mean absolute error", money_or_number(float(selected_metric.iloc[0]["mae"])), "Average absolute forecast error")
            with m2: metric_card("Root mean squared error", money_or_number(float(selected_metric.iloc[0]["rmse"])), "Penalizes larger errors")
            with m3: metric_card("R² score", money_or_number(float(selected_metric.iloc[0]["r2"])), "Explained variance on holdout")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=selected_pred["day"], y=selected_pred["actual"], mode="lines", name="Actual demand", line=dict(color="#45d6d0", width=2.5)))
        fig.add_trace(go.Scatter(x=selected_pred["day"], y=selected_pred["forecast"], mode="lines", name="ML forecast", line=dict(color="#ffbd69", width=2.5, dash="dot")))
        st.plotly_chart(style_plot(fig, 420), use_container_width=True)
        st.markdown("#### Model comparison across SKUs")
        st.dataframe(forecast_metrics, use_container_width=True, hide_index=True)
        st.download_button("Download forecast metrics", forecast_metrics.to_csv(index=False), "forecast_metrics.csv", "text/csv")

elif page == "Inventory Optimization":
    st.markdown("<div class='section-kicker'>REPLENISHMENT POLICY & SERVICE LEVEL</div><h2>Inventory optimization</h2>", unsafe_allow_html=True)
    if policy is not None:
        sku_policy = policy[policy["sku"] == selected_sku]
        st.markdown("#### Recommended (s, S) policy")
        st.caption("s = reorder point · S = order-up-to level · Safety stock protects against demand and lead-time uncertainty.")
        st.dataframe(sku_policy.style.format({"reorder_point_s": "{:.1f}", "order_up_to_S": "{:.1f}", "safety_stock": "{:.1f}", "lead_time": "{:.0f}"}), use_container_width=True, hide_index=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=sku_policy["echelon"], y=sku_policy["reorder_point_s"], name="Reorder point (s)", marker_color="#6ea8fe"))
        fig.add_trace(go.Bar(x=sku_policy["echelon"], y=sku_policy["order_up_to_S"], name="Order-up-to (S)", marker_color="#45d6d0"))
        fig.update_layout(barmode="group")
        st.plotly_chart(style_plot(fig, 360), use_container_width=True)
    if optimized is not None:
        opt = optimized[optimized["sku"] == selected_sku]
        st.markdown("#### Optimized inventory trajectory")
        fig = px.line(opt, x="day", y="optimized_inventory", color="echelon", color_discrete_sequence=["#45d6d0", "#6ea8fe", "#b69cff", "#ffbd69"])
        st.plotly_chart(style_plot(fig, 370), use_container_width=True)
        st.markdown("#### Stockout summary")
        stock_summary = opt.groupby("echelon", as_index=False).agg(stockout_units=("optimized_stockout", "sum"), average_inventory=("optimized_inventory", "mean"))
        st.dataframe(stock_summary, use_container_width=True, hide_index=True)
        st.download_button("Download optimized inventory data", opt.to_csv(index=False), "inventory_optimized.csv", "text/csv")

elif page == "Data Explorer":
    st.markdown("<div class='section-kicker'>GENERATED DATASETS</div><h2>Data explorer</h2>", unsafe_allow_html=True)
    datasets = {
        "Daily movements": movements,
        "Customer demand": demand,
        "Bullwhip summary": bullwhip,
        "Forecast metrics": forecast_metrics,
        "Forecast predictions": forecast_predictions,
        "Inventory policy": policy,
        "Optimized inventory": optimized,
    }
    available = [name for name, frame in datasets.items() if frame is not None]
    choice = st.selectbox("Choose dataset", available)
    frame = datasets[choice]
    st.caption(f"{len(frame):,} rows · {len(frame.columns)} columns")
    st.dataframe(frame, use_container_width=True, hide_index=True, height=480)
    st.download_button("Export selected dataset as CSV", frame.to_csv(index=False), f"{choice.lower().replace(' ', '_')}.csv", "text/csv")

st.markdown("---")
st.markdown("<div class='small-muted'>SUPPLYCHAIN IQ · Educational decision-support simulation · Synthetic reproducible data · Local execution</div>", unsafe_allow_html=True)
