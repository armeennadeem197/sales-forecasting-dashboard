import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Sales Forecasting | Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "random_forest_sales_model.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "feature_columns.pkl")
INFO_PATH = os.path.join(BASE_DIR, "model_info.pkl")
DATA_PATH = os.path.join(BASE_DIR, "sales_forecasting_cleaned.csv.gz")

# =========================================================
# PROFESSIONAL DARK ANALYTICS THEME
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, .stApp, button, input { font-family: 'Plus Jakarta Sans', sans-serif; }
.stApp { background: #F6F7FB; color: #1F2440; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 1400px; padding: 5rem 2.2rem 3rem !important; }
h1,h2,h3,h4 { color: #1F2440 !important; }
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #ECEEF5; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] summary { color: #5B6080; }
.sidebar-brand { font-size: 1.2rem; font-weight: 800; color: #1F2440; }
.sidebar-sub, .nav-caption { font-size: .72rem; color: #9A9EB8; margin-bottom: 6px; }
[data-testid="stSidebar"] .stButton button { width: 100%; justify-content: flex-start; min-height: 42px;
    background: transparent; border: 0; border-radius: 11px; box-shadow: none; }
[data-testid="stSidebar"] .stButton button > div { justify-content: flex-start; width: 100%; }
[data-testid="stSidebar"] .stButton button:hover { background: #F3F4FB; }
[data-testid="stSidebar"] .stButton button[kind="primary"] { background: rgba(255,255,255,.12); }
[data-testid="stSidebar"] .stButton button[kind="primary"] p { color: #FFFFFF; font-weight: 700; }
[data-testid="stMain"] .stButton button, .stDownloadButton button { background: #8B5CF6; border: 0; border-radius: 10px; }
[data-testid="stMain"] .stButton button p, .stDownloadButton button p { color: #FFF; font-weight: 600; }
.side-card { background: #F6F7FB; border-radius: 14px; padding: 14px; font-size: .76rem; line-height: 1.8; color: #5B6080; }
.side-card .track { height: 6px; border-radius: 9px; background: #E3E5F2; margin: 6px 0; }
.side-card .fill { height: 6px; border-radius: 9px; background: #8B5CF6; }
.page-heading { font-size: 1.75rem; font-weight: 800; line-height: 1.5; }
.page-subtitle { color: #7D819C; font-size: .9rem; margin-bottom: 1.2rem; }
[class*="st-key-card"], div[data-testid="stMetric"] { background: #FFF; border: 1px solid #ECEEF5 !important;
    border-radius: 18px !important; padding: 18px 20px; box-shadow: 0 6px 20px rgba(31,36,64,.04); }
.panel-title { font-size: 1rem; font-weight: 700; }
.panel-note { font-size: .76rem; color: #9A9EB8; }
.section-label, .action-label { color: #7D819C; font-size: .8rem; font-weight: 600; }
.form-divider { height: 1px; background: #ECEEF5; margin: 10px 0; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px,1fr)); gap: 16px; margin-bottom: 6px; }
.kpi { background: #FFF; border: 1px solid #ECEEF5; border-radius: 18px; padding: 20px;
    box-shadow: 0 6px 20px rgba(31,36,64,.04); transition: transform .25s, box-shadow .25s; }
.kpi:hover { transform: translateY(-4px); box-shadow: 0 12px 26px rgba(31,36,64,.09); }
.kpi .ico { width: 40px; height: 40px; border-radius: 12px; display: flex; align-items: center;
    justify-content: center; font-weight: 800; margin-bottom: 14px; }
.kpi .lab { font-size: .8rem; color: #7D819C; }
.kpi .val { font-size: 1.75rem; font-weight: 800; color: #1F2440; }
.kpi .chg { font-size: .72rem; }
.up { color: #148A5B; } .down { color: #C8425A; }
.tbl-wrap { overflow-x: auto; }
.tbl { width: 100%; border-collapse: collapse; font-size: .84rem; color: #33385A; }
.tbl th, .tbl td { text-align: left; padding: 12px 10px; border: 0; border-bottom: 1px solid #F0F1F7; }
.tbl th { color: #9A9EB8; font-weight: 600; }
.pill { padding: 3px 10px; border-radius: 20px; font-size: .72rem; font-weight: 700; }
.pill.up { background: #E5F6EE; } .pill.down { background: #FCEAEE; }
@media (prefers-reduced-motion: no-preference) {
    .kpi { animation: rise .6s ease-out backwards; }
    .kpi:nth-child(2) { animation-delay: .1s; } .kpi:nth-child(3) { animation-delay: .2s; }
    .kpi:nth-child(4) { animation-delay: .3s; }
    .js-plotly-plot .barlayer, .js-plotly-plot .scatterlayer { animation: wipe 1.2s ease-out backwards; }
    @keyframes rise { from { opacity: 0; transform: translateY(16px); } }
    @keyframes wipe { from { clip-path: inset(0 100% 0 0); } to { clip-path: inset(0); } }
}
/* Reference theme: dark rail, purple glow */
[data-testid="stSidebar"] { background: radial-gradient(circle at 0% 90%, rgba(139,92,246,.55), transparent 45%), #121019; border-right: 0; }
[data-testid="stSidebar"] .sidebar-brand { color: #FFF; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] summary, [data-testid="stSidebar"] label { color: #CFCBE0; }
[data-testid="stSidebar"] .stButton button:hover { background: rgba(255,255,255,.08); }
[data-testid="stSidebar"] [data-testid="stExpander"] { background: rgba(255,255,255,.06); border-color: rgba(255,255,255,.12); }
[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover p { color: #FFF; }
.side-card { background: rgba(255,255,255,.08); color: #DDD9EE; }
.side-card .track { background: rgba(255,255,255,.16); }
.side-card .fill { background: #A78BFA; }
[class*="st-key-card"], div[data-testid="stMetric"] { transition: transform .3s, box-shadow .3s; }
[class*="st-key-card"]:hover, div[data-testid="stMetric"]:hover { transform: translateY(-4px); box-shadow: 0 14px 30px rgba(109,70,210,.14); }
[data-testid="stSidebar"] .stButton button { transition: transform .25s, background .25s; }
[data-testid="stSidebar"] .stButton button:hover { transform: translateX(5px); }

@media (prefers-reduced-motion: no-preference) {
    .page-heading, .page-subtitle { animation: drop .6s ease-out backwards !important; }
    [class*="st-key-card"], div[data-testid="stMetric"] { animation: rise .8s ease-out .25s backwards; }
    .kpi .ico { animation: float 3s ease-in-out infinite; }
    .side-card .fill { animation: grow 1.5s ease-out backwards; }
    .tbl tr { animation: rise .6s ease-out backwards; }
    .tbl tr:nth-child(2) { animation-delay: .1s; } .tbl tr:nth-child(3) { animation-delay: .2s; }
    .tbl tr:nth-child(4) { animation-delay: .3s; } .tbl tr:nth-child(5) { animation-delay: .4s; }
    .tbl tr:nth-child(n+6) { animation-delay: .5s; }
    @keyframes drop { from { opacity: 0; transform: translateY(-14px); } }
    @keyframes float { 50% { transform: translateY(-5px); } }
    @keyframes grow { from { width: 0; } }
}

/* Refined navigation and page components */
[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background: linear-gradient(100deg, #7044D5, #8B5CF6) !important;
    border: 1px solid rgba(255,255,255,.12) !important;
    box-shadow: 0 7px 18px rgba(139,92,246,.24) !important;
}
[data-testid="stSidebar"] .stButton button[kind="primary"] p {
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] .stButton button p {
    font-size: .88rem;
    font-weight: 600;
}
.stButton button, .stDownloadButton button {
    transition: transform .22s ease, box-shadow .22s ease, background .22s ease !important;
}
.stButton button:hover, .stDownloadButton button:hover {
    transform: translateY(-2px);
    box-shadow: 0 9px 20px rgba(112,68,213,.22) !important;
}
.metric-strip {
    display:grid;
    grid-template-columns:repeat(3,minmax(0,1fr));
    gap:16px;
    margin: 8px 0 18px;
}
.metric-tile {
    background:#FFFFFF;
    border:1px solid #ECEEF5;
    border-radius:18px;
    padding:18px 20px;
    box-shadow:0 6px 20px rgba(31,36,64,.045);
    min-height:112px;
    transition:transform .25s ease, box-shadow .25s ease;
}
.metric-tile:hover { transform:translateY(-4px); box-shadow:0 14px 28px rgba(31,36,64,.09); }
.metric-tile .eyebrow {font-size:.76rem;color:#8589A2;font-weight:600;margin-bottom:8px;}
.metric-tile .big {font-size:1.75rem;line-height:1.2;color:#242641;font-weight:800;letter-spacing:-.03em;}
.metric-tile .small {font-size:.75rem;color:#9699AD;margin-top:7px;}
.winner-banner {
    display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;
    background:linear-gradient(110deg,#211936,#443078 62%,#6D4BC2);
    color:white;border-radius:18px;padding:18px 22px;margin:8px 0 18px;
    box-shadow:0 12px 28px rgba(69,48,120,.16);
}
.winner-banner .winner-label {font-size:.72rem;letter-spacing:.09em;font-weight:700;color:#D8C9FF;}
.winner-banner .winner-name {font-size:1.35rem;font-weight:800;margin-top:3px;}
.winner-banner .winner-note {font-size:.82rem;color:#E5DDF8;}
.workflow-grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:10px 0 20px;}
.workflow-card {
    display:flex;gap:14px;align-items:flex-start;background:#FFFFFF;border:1px solid #ECEEF5;
    border-radius:16px;padding:17px;box-shadow:0 5px 16px rgba(31,36,64,.035);
    transition:transform .22s ease,box-shadow .22s ease;
}
.workflow-card:hover {transform:translateY(-3px);box-shadow:0 12px 24px rgba(31,36,64,.08);}
.workflow-number {
    flex:0 0 38px;height:38px;border-radius:12px;display:flex;align-items:center;justify-content:center;
    background:#F0EAFE;color:#7448D2;font-size:.82rem;font-weight:800;
}
.workflow-title {font-size:.91rem;color:#252743;font-weight:800;margin:1px 0 5px;}
.workflow-detail {font-size:.78rem;color:#8589A0;line-height:1.55;}
.section-intro {color:#8589A0;font-size:.84rem;margin-top:-5px;margin-bottom:14px;}
.table-toolbar {background:#F8F8FC;border:1px solid #ECEEF5;border-radius:13px;padding:12px 14px;margin:8px 0 12px;}
.status-chip {display:inline-block;border-radius:30px;padding:5px 10px;background:#EEE9FC;color:#7044D5;font-size:.72rem;font-weight:700;}
@media(max-width:800px) {
 .metric-strip {grid-template-columns:1fr;}
 .workflow-grid {grid-template-columns:1fr;}
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HELPERS
# =========================================================
def money(value):
    return f"{value:,.0f}"

def heading(title, subtitle):
    st.markdown(
        f'<div class="page-heading">{title}</div>'
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )

def panel_title(title, note=None):
    st.markdown(f'<div class="panel-title">{title}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="panel-note">{note}</div>', unsafe_allow_html=True)

PLOT_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFFFF",
    font=dict(family="Inter, sans-serif", color="#77788C", size=11),
    margin=dict(l=12, r=12, t=25, b=12),
    hoverlabel=dict(bgcolor="#29243E", font_color="white"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
)

# =========================================================
# LOAD MODEL
# =========================================================
@st.cache_resource
def load_model_assets():
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_PATH)
    model_info = joblib.load(INFO_PATH)
    return model, feature_columns, model_info

try:
    model, feature_columns, model_info = load_model_assets()
except Exception as exc:
    st.error(f"Model files could not be loaded: {exc}")
    st.info("Keep random_forest_sales_model.pkl, feature_columns.pkl and model_info.pkl in the same folder as app.py.")
    st.stop()

if not os.path.exists(DATA_PATH):
    st.error("sales_forecasting_cleaned.csv is missing from the app folder.")
    st.stop()

# =========================================================
# AGGREGATE LARGE CSV IN CHUNKS (LOWER MEMORY USE)
# =========================================================
@st.cache_data(show_spinner="Reading and summarizing the 3-million-row sales dataset...")
def load_analytics():
    family_cols = [c for c in feature_columns if c.startswith("family_")]
    usecols = ["store_nbr", "onpromotion", "year", "month", "day", "sales"] + family_cols

    monthly_parts = []
    store_parts = []
    family_parts = []
    total_rows = 0
    last_key = 0
    total_sales = 0.0
    total_promotions = 0
    min_year, max_year = 9999, 0

    for chunk in pd.read_csv(
        DATA_PATH,
        usecols=usecols,
        chunksize=200_000,
        dtype={"store_nbr": "int16", "onpromotion": "int32",
               "year": "int16", "month": "int8", "sales": "float32"}
    ):
        total_rows += len(chunk)
        keys = chunk["year"].astype("int32") * 10000 + chunk["month"].astype("int32") * 100 + chunk["day"]
        last_key = max(last_key, int(keys.max()))
        total_sales += float(chunk["sales"].sum())
        total_promotions += int(chunk["onpromotion"].sum())
        min_year = min(min_year, int(chunk["year"].min()))
        max_year = max(max_year, int(chunk["year"].max()))

        monthly_parts.append(
            chunk.groupby(["year", "month"], as_index=False)["sales"].sum()
        )
        store_parts.append(
            chunk.groupby(["year", "month", "store_nbr"], as_index=False)["sales"].sum()
        )

        # Each record belongs to exactly one product-family column.
        for col in family_cols:
            selected = chunk.loc[chunk[col].eq(1), ["year", "month", "sales"]]
            if not selected.empty:
                family_parts.append(
                    selected.groupby(["year", "month"], as_index=False)["sales"]
                    .sum()
                    .assign(family=col.replace("family_", "", 1))
                )

    monthly = (
        pd.concat(monthly_parts)
        .groupby(["year", "month"], as_index=False)["sales"].sum()
    )
    monthly["period"] = pd.to_datetime(
        monthly[["year", "month"]].assign(day=1)
    )
    store = (
        pd.concat(store_parts)
        .groupby(["year", "month", "store_nbr"], as_index=False)["sales"].sum()
    )
    family = (
        pd.concat(family_parts)
        .groupby(["year", "month", "family"], as_index=False)["sales"].sum()
    )

    summary = {
        "rows": total_rows,
        "last_date": pd.to_datetime(str(last_key), format="%Y%m%d"),
        "total_sales": total_sales,
        "promotions": total_promotions,
        "stores": int(store["store_nbr"].nunique()),
        "families": len(family_cols),
        "min_year": min_year,
        "max_year": max_year
    }
    return monthly, store, family, summary

try:
    monthly_all, store_all, family_all, summary = load_analytics()
except Exception as exc:
    st.error(f"Dataset could not be processed: {exc}")
    st.stop()

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown('<div class="sidebar-brand">✶ Sales Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">FORECASTING WORKSPACE</div>', unsafe_allow_html=True)
    st.divider()

    pages = [
        ("Executive Overview", "⌂", "overview"),
        ("Sales Prediction", "↗", "prediction"),
        ("Model Comparison", "▥", "comparison"),
        ("Data Explorer", "⌕", "explorer"),
        ("About Project", "ⓘ", "about"),
    ]
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Executive Overview"

    st.markdown('<div class="nav-caption">WORKSPACE</div>', unsafe_allow_html=True)
    for page_name, page_icon, page_key in pages:
        if st.button(
            f"{page_icon}   {page_name}",
            key=f"nav_{page_key}",
            type="primary" if st.session_state.active_page == page_name else "secondary",
            use_container_width=True
        ):
            st.session_state.active_page = page_name
            st.rerun()

    page = st.session_state.active_page

    st.divider()
    r2 = model_info["R2_Score"]
    st.markdown(
        f'<div class="side-card"><b>Model accuracy (R²)</b>'
        f'<div class="track"><div class="fill" style="width:{max(0, r2) * 100:.0f}%"></div></div>'
        f'{r2 * 100:.2f}% · Random Forest<br>'
        f'{summary["rows"]:,} records · {summary["stores"]} stores<br>'
        f'{summary["min_year"]} – {summary["max_year"]}</div>',
        unsafe_allow_html=True
    )

# =========================================================
# COMMON FILTERS FOR ANALYTICS PAGES
# =========================================================
if page in ["Executive Overview", "Data Explorer"]:
    filters = st.sidebar.expander("Report filters")
    years = sorted(monthly_all["year"].unique().tolist())
    selected_years = filters.multiselect("Year", years, default=years)
    months = list(range(1, 13))
    selected_months = filters.multiselect(
        "Month",
        months,
        default=months,
        format_func=lambda m: pd.Timestamp(2000, m, 1).strftime("%B")
    )
    if not selected_years:
        selected_years = years
    if not selected_months:
        selected_months = months

    monthly_view = monthly_all[
        monthly_all["year"].isin(selected_years)
        & monthly_all["month"].isin(selected_months)
    ].copy()
    store_view = store_all[
        store_all["year"].isin(selected_years)
        & store_all["month"].isin(selected_months)
    ].copy()
    family_view = family_all[
        family_all["year"].isin(selected_years)
        & family_all["month"].isin(selected_months)
    ].copy()

# =========================================================
# EXECUTIVE OVERVIEW
# =========================================================
if page == "Executive Overview":
    heading("Sales dashboard", "Store sales and forecasting performance for the selected period.")
    if monthly_view.empty:
        st.info("No records match these filters. Choose another year or month in the sidebar.")
        st.stop()

    last_date = summary["last_date"]
    partial = None if last_date.is_month_end else last_date.replace(day=1)
    complete = monthly_view[monthly_view["period"] != partial] if partial is not None else monthly_view

    # Latest selected year vs the same complete months one year earlier
    change = None
    if not complete.empty:
        last_year = int(complete["year"].max())
        current = complete[complete["year"] == last_year]
        previous = monthly_all[
            (monthly_all["year"] == last_year - 1) & monthly_all["month"].isin(current["month"])
        ]
        if len(previous) == len(current) and previous["sales"].sum():
            change = (current["sales"].sum() / previous["sales"].sum() - 1) * 100

    def compact(v):
        for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if v >= size:
                return f"{v / size:,.2f}{unit}"
        return f"{v:,.0f}"

    def card(icon, tint, color, value, label, note, cls="up"):
        return (f'<div class="kpi"><div class="ico" style="background:{tint};color:{color}">{icon}</div>'
                f'<div class="val">{value}</div><div class="lab">{label}</div>'
                f'<div class="chg {cls}">{note}</div></div>')

    note, cls = "No full prior-year match", ""
    if change is not None:
        note = f'{"▲" if change >= 0 else "▼"} {abs(change):.1f}% (complete months, {last_year} vs {last_year - 1})'
        cls = "up" if change >= 0 else "down"

    st.markdown(
            '<div class="kpis">'
            + card("↗", "#F1EAFE", "#7C4DDB", compact(monthly_view["sales"].sum()), "Total sales", note, cls)
            + card("∿", "#E2F5FA", "#1689A8", compact(complete["sales"].mean() if not complete.empty else 0),
                   "Average monthly sales", f"{len(complete)} complete months")
            + card("%", "#FFF2DC", "#B87400", compact(summary["promotions"]), "Items on promotion", "Full dataset")
            + card("✦", "#FDEAEF", "#D9485F", money(model_info["RMSE"]), "Model RMSE",
                   f'R² {model_info["R2_Score"] * 100:.2f}%')
            + '</div>', unsafe_allow_html=True
        )
    wide, side = st.columns([1.7, 1], gap="medium")
    with wide:
        with st.container(border=True, key="card_2"):
            panel_title("Sales trend", f"Monthly totals · data ends {last_date:%d %B %Y}, partial month left out")
            trend = complete.sort_values("period")
            fig = go.Figure(go.Scatter(
                x=trend["period"], y=trend["sales"], mode="lines", fill="tozeroy",
                line=dict(color="#8B5CF6", width=2.5), fillcolor="rgba(139,92,246,.14)",
                hovertemplate="%{x|%b %Y}: %{y:,.0f}<extra></extra>"
            ))
            fig.update_layout(**PLOT_LAYOUT, height=300)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with side:
        with st.container(border=True, key="card_1"):
            panel_title("Sales insight", "Average per calendar month · complete months only")
            by_month = complete.groupby("month", as_index=False)["sales"].mean()
            peak = by_month["sales"].max()
            fig = go.Figure(go.Bar(
                x=[pd.Timestamp(2000, int(m), 1).strftime("%b") for m in by_month["month"]],
                y=by_month["sales"],
                marker_color=["#8B5CF6" if v == peak else "#DDD0FC" for v in by_month["sales"]],
                hovertemplate="%{x}: %{y:,.0f}<extra></extra>"
            ))
            fig.add_hline(y=by_month["sales"].mean(), line_dash="dot", line_color="#9290A8",
                          annotation_text="Avg")
            fig.update_layout(**PLOT_LAYOUT, height=300, bargap=.35)
            fig.update_yaxes(gridcolor="#ECECF3")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    left, right = st.columns(2, gap="medium")
    for column, title, data, field, prefix in [
        (left, "Top product families", family_view, "family", ""),
        (right, "Top stores", store_view, "store_nbr", "Store "),
    ]:
        with column:
            with st.container(border=True, key=f"card_3_{field}"):
                panel_title(title, "Top 8 by sales")
                top = data.groupby(field, as_index=False)["sales"].sum().nlargest(8, "sales")
                top = top.sort_values("sales")
                fig = go.Figure(go.Bar(
                    x=top["sales"], y=[prefix + str(v) for v in top[field]],
                    orientation="h", marker_color="#8B5CF6"
                ))
                fig.update_layout(**PLOT_LAYOUT, height=290)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Recent months table
    history = monthly_all.sort_values("period").copy()
    history["change"] = history["sales"].pct_change() * 100
    recent = history[history["period"].isin(monthly_view["period"])].tail(8).iloc[::-1]
    rows = ""
    for r in recent.itertuples():
        if partial is not None and r.period == partial:
            pill = f"Partial (till {last_date:%d %b})"
        elif pd.isna(r.change):
            pill = "—"
        else:
            kind, word = ("up", "Up") if r.change >= 0 else ("down", "Down")
            pill = f'<span class="pill {kind}">{word} {abs(r.change):.1f}%</span>'
        rows += f'<tr><td>{r.period:%B %Y}</td><td>{r.sales:,.0f}</td><td>{pill}</td></tr>'
    with st.container(border=True, key="card_4"):
        panel_title("Sales data table", "Latest months · change vs previous month (a month may be partial)")
        st.markdown(
            '<div class="tbl-wrap"><table class="tbl"><tr><th>Month</th><th>Sales</th><th>Status</th></tr>'
            f'{rows}</table></div>', unsafe_allow_html=True
        )
    st.caption(f'{summary["families"]} product families · {summary["stores"]} stores')

# =========================================================
# SALES PREDICTION
# =========================================================
elif page == "Sales Prediction":
    heading("Sales Prediction", "Enter store, product, promotion and date details to estimate sales with the saved Random Forest model.")

    family_options = [c.replace("family_", "", 1) for c in feature_columns if c.startswith("family_")]
    with st.container(border=True, key="card_5"):
        st.markdown("#### Prediction inputs")
        st.caption("The trained model is loaded from disk. This page does not retrain the model.")
        c1, c2, c3 = st.columns(3)
        with c1:
            store_nbr = st.selectbox("Store number", list(range(1, 55)), index=0)
        with c2:
            family = st.selectbox("Product family", family_options)
        with c3:
            onpromotion = st.number_input("Items on promotion", min_value=0, max_value=10000, value=0, step=1)

        st.markdown('<div class="form-divider"></div>', unsafe_allow_html=True)
        date_col, action_col = st.columns([1, 1], gap="large")
        with date_col:
            selected_date = st.date_input(
                "Prediction date",
                value=pd.Timestamp("2017-08-16").date(),
                min_value=pd.Timestamp("2013-01-01").date(),
                max_value=pd.Timestamp("2030-12-31").date()
            )
        with action_col:
            st.markdown('<div class="action-label">READY TO FORECAST?</div>', unsafe_allow_html=True)
            run_prediction = st.button(
                "✦  Generate Sales Prediction",
                type="primary",
                use_container_width=True
            )

    if run_prediction:
        row = {col: 0 for col in feature_columns}
        row["store_nbr"] = int(store_nbr)
        row["onpromotion"] = int(onpromotion)
        row["year"] = selected_date.year
        row["month"] = selected_date.month
        row["day"] = selected_date.day
        row["day_of_week"] = selected_date.weekday()
        row["is_weekend"] = int(selected_date.weekday() >= 5)
        family_col = "family_" + family
        if family_col in row:
            row[family_col] = 1

        input_df = pd.DataFrame([row], columns=feature_columns)
        try:
            prediction = float(model.predict(input_df)[0])
            st.markdown("")
            a, b = st.columns([1.3, 1])
            with a:
                st.markdown('<div class="section-label">PREDICTED SALES</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div style="background:linear-gradient(135deg,#F4F0FF,#FFFFFF);border:1px solid #E3DDF8;'
                    f'border-radius:14px;padding:24px 26px;">'
                    f'<div style="font-size:2.4rem;font-weight:800;color:#5E45C2;">{prediction:,.2f}</div>'
                    f'<div style="color:#85869A;font-size:.85rem;">Estimated sales · model output</div></div>',
                    unsafe_allow_html=True
                )
            with b:
                with st.container(border=True, key="card_6"):
                    panel_title("Input summary")
                    st.write(f"**Store:** {store_nbr}")
                    st.write(f"**Product family:** {family}")
                    st.write(f"**Date:** {selected_date.strftime('%d %B %Y')}")
                    st.write(f"**Items on promotion:** {onpromotion}")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

# =========================================================
# MODEL COMPARISON
# =========================================================
elif page == "Model Comparison":
    heading("Model Comparison", "Compare all four regression algorithms using the same evaluation sample.")

    results = pd.DataFrame({
        "Model": ["Linear Regression", "KNN", "Decision Tree", "Random Forest"],
        "MAE": [329.9663, 235.1169, 183.5900, 160.4936],
        "MSE": [684797.7746, 585856.8400, 342662.0785, 254634.0187],
        "RMSE": [827.5251, 765.4129, 585.3735, 504.6127],
        "R²": [0.5846, 0.6446, 0.7921, 0.8455]
    })

    st.markdown(
        '<div class="winner-banner">'
        '<div><div class="winner-label">BEST PERFORMING MODEL</div>'
        '<div class="winner-name">✦ Random Forest Regressor</div>'
        '<div class="winner-note">Selected based on the strongest R² score and lowest prediction error.</div></div>'
        '<div style="text-align:right"><div class="winner-label">MODEL ACCURACY</div>'
        '<div style="font-size:2rem;font-weight:800">84.55%</div></div></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="metric-strip">'
        '<div class="metric-tile"><div class="eyebrow">SELECTED ALGORITHM</div>'
        '<div class="big">Random Forest</div><div class="small">Best overall performance</div></div>'
        '<div class="metric-tile"><div class="eyebrow">R² SCORE</div>'
        '<div class="big">84.55%</div><div class="small">Explains variation in sales</div></div>'
        '<div class="metric-tile"><div class="eyebrow">RMSE</div>'
        '<div class="big">504.61</div><div class="small">Lowest error among tested models</div></div>'
        '</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True, key="card_7"):
            panel_title("R² score by algorithm", "Higher is better · percentage of variation explained")
            fig = px.bar(
                results, x="Model", y="R²", color="Model",
                color_discrete_map={
                    "Linear Regression": "#C5C0D2", "KNN": "#48B8A8",
                    "Decision Tree": "#A18BEA", "Random Forest": "#8052E5"
                }
            )
            fig.update_layout(**PLOT_LAYOUT, height=340, showlegend=False, yaxis_range=[0, 1],
                              xaxis_title=None, yaxis_title="R² score")
            fig.update_yaxes(tickformat=".0%", gridcolor="#ECECF3")
            fig.update_xaxes(showgrid=False, tickangle=-12)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with right:
        with st.container(border=True, key="card_8"):
            panel_title("Prediction error comparison", "Lower is better · MAE and RMSE")
            error_data = results.melt(
                id_vars="Model", value_vars=["MAE", "RMSE"],
                var_name="Metric", value_name="Error"
            )
            fig = px.bar(
                error_data, x="Model", y="Error", color="Metric", barmode="group",
                color_discrete_map={"MAE": "#36B8A5", "RMSE": "#8052E5"},
                text_auto=".0f"
            )
            fig.update_layout(**PLOT_LAYOUT, height=340, xaxis_title=None, yaxis_title="Error")
            fig.update_xaxes(showgrid=False, tickangle=-12)
            fig.update_yaxes(gridcolor="#ECECF3")
            fig.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with st.container(border=True, key="card_9"):
        panel_title("Detailed evaluation results", "All models evaluated on the same 10,000 testing rows.")
        display_results = results.copy()
        for col in ["MAE", "MSE", "RMSE"]:
            display_results[col] = display_results[col].map(lambda v: f"{v:,.4f}")
        display_results["R²"] = display_results["R²"].map(lambda v: f"{v:.4f}")
        st.dataframe(display_results, use_container_width=True, hide_index=True)
    st.caption("Evaluation metrics are retained from the original model comparison; no models are retrained on this page.")

# =========================================================
# DATA EXPLORER
# =========================================================
elif page == "Data Explorer":
    heading("Data Explorer", "Explore aggregated sales records with the report filters in the sidebar.")

    filtered_sales = float(monthly_view["sales"].sum()) if not monthly_view.empty else 0
    represented_stores = int(store_view["store_nbr"].nunique()) if not store_view.empty else 0
    represented_families = int(family_view["family"].nunique()) if not family_view.empty else 0

    st.markdown(
        '<div class="metric-strip">'
        f'<div class="metric-tile"><div class="eyebrow">FILTERED SALES</div><div class="big">{money(filtered_sales)}</div>'
        '<div class="small">Based on selected year and month filters</div></div>'
        f'<div class="metric-tile"><div class="eyebrow">STORES REPRESENTED</div><div class="big">{represented_stores}</div>'
        '<div class="small">Stores included in current selection</div></div>'
        f'<div class="metric-tile"><div class="eyebrow">PRODUCT FAMILIES</div><div class="big">{represented_families}</div>'
        '<div class="small">Product families included in current selection</div></div>'
        '</div>',
        unsafe_allow_html=True
    )

    monthly_table = monthly_view.sort_values("period", ascending=False).copy()
    monthly_table["period"] = monthly_table["period"].dt.strftime("%b %Y")
    store_table = store_view.groupby("store_nbr", as_index=False)["sales"].sum().sort_values("sales", ascending=False)
    family_table = family_view.groupby("family", as_index=False)["sales"].sum().sort_values("sales", ascending=False)

    st.markdown('<div class="section-intro">Use the search box to find a value, choose how many rows to display, and download the filtered data.</div>', unsafe_allow_html=True)

    def explorer_table(title, dataframe, key, download_name, height=340):
        with st.container(border=True, key=f"explorer_{key}"):
            panel_title(title, f"{len(dataframe):,} records available")
            qcol, ncol, dcol = st.columns([2.2, 1, 1.2], vertical_alignment="bottom")
            with qcol:
                query = st.text_input("Search this table", key=f"search_{key}", placeholder="Type to filter rows...")
            with ncol:
                page_size = st.selectbox("Rows per page", [5, 10, 20, 50], index=1, key=f"size_{key}")
            filtered = dataframe.copy()
            if query.strip():
                mask = filtered.astype(str).apply(
                    lambda column: column.str.contains(query.strip(), case=False, na=False)
                ).any(axis=1)
                filtered = filtered.loc[mask]
            with dcol:
                st.download_button(
                    "Download CSV", data=filtered.to_csv(index=False).encode("utf-8"),
                    file_name=download_name, mime="text/csv", key=f"download_{key}",
                    use_container_width=True
                )
            total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
            page_key = f"page_{key}"
            if page_key not in st.session_state:
                st.session_state[page_key] = 1
            st.session_state[page_key] = min(st.session_state[page_key], total_pages)
            nav_left, nav_mid, nav_right = st.columns([1, 2, 1])
            with nav_left:
                if st.button("← Previous", key=f"prev_{key}", disabled=st.session_state[page_key] <= 1):
                    st.session_state[page_key] -= 1
                    st.rerun()
            with nav_mid:
                st.markdown(
                    f'<div style="text-align:center;padding-top:8px;color:#8589A0;font-size:.8rem">'
                    f'Page <b>{st.session_state[page_key]}</b> of <b>{total_pages}</b> · {len(filtered):,} matching rows</div>',
                    unsafe_allow_html=True
                )
            with nav_right:
                if st.button("Next →", key=f"next_{key}", disabled=st.session_state[page_key] >= total_pages):
                    st.session_state[page_key] += 1
                    st.rerun()
            start_row = (st.session_state[page_key] - 1) * page_size
            st.dataframe(
                filtered.iloc[start_row:start_row + page_size],
                use_container_width=True, hide_index=True, height=height
            )

    explorer_table("Monthly sales summary", monthly_table, "monthly", "sales_monthly_summary.csv", 360)

    left, right = st.columns(2, gap="large")
    with left:
        explorer_table("Store sales summary", store_table, "store", "sales_by_store.csv", 390)
    with right:
        explorer_table("Product-family sales summary", family_table, "family", "sales_by_family.csv", 390)

# =========================================================
# ABOUT PROJECT
# =========================================================
elif page == "About Project":
    heading("About the Project", "Project scope, dataset, methodology and final model selection.")

    with st.container(border=True, key="card_13"):
        st.markdown(
            '<div style="display:flex;align-items:center;gap:12px;margin-bottom:8px">'
            '<div style="width:44px;height:44px;border-radius:14px;background:#F0EAFE;color:#7448D2;'
            'display:flex;align-items:center;justify-content:center;font-size:1.25rem">✦</div>'
            '<div><div style="font-size:1.2rem;font-weight:800;color:#252743">Store Sales Forecasting</div>'
            '<div style="font-size:.76rem;color:#9295AA">Machine learning · Regression · Interactive analytics</div></div></div>',
            unsafe_allow_html=True
        )
        st.write(
            "This project uses historical store-level sales records to build and compare "
            "regression models. The selected Random Forest model is integrated into this "
            "interactive application for user-driven predictions."
        )

    st.markdown("#### Dataset at a glance")
    st.markdown(
        '<div class="metric-strip">'
        f'<div class="metric-tile"><div class="eyebrow">TOTAL RECORDS</div><div class="big">{summary["rows"]:,}</div>'
        '<div class="small">Historical sales observations</div></div>'
        f'<div class="metric-tile"><div class="eyebrow">STORES</div><div class="big">{summary["stores"]}</div>'
        '<div class="small">Retail locations represented</div></div>'
        f'<div class="metric-tile"><div class="eyebrow">PRODUCT FAMILIES</div><div class="big">{summary["families"]}</div>'
        '<div class="small">One-hot encoded categories</div></div>'
        f'<div class="metric-tile"><div class="eyebrow">MODEL FEATURES</div><div class="big">{len(feature_columns)}</div>'
        '<div class="small">Input variables used for prediction</div></div>'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("#### Project workflow")
    st.markdown('<div class="section-intro">From understanding the data to deploying the selected model.</div>', unsafe_allow_html=True)
    workflow = [
        ("01", "Data understanding", "Reviewed sales records, columns and data quality."),
        ("02", "Feature engineering", "Created date-based variables and one-hot encoded product family."),
        ("03", "Train and validation split", "Used chronological 80/20 split and a 50,000-row training sample."),
        ("04", "Model comparison", "Compared Linear Regression, KNN, Decision Tree and Random Forest."),
        ("05", "Deployment", "Saved the best model and integrated it into Streamlit.")
    ]
    workflow_html = '<div class="workflow-grid">'
    for number, title, detail in workflow:
        workflow_html += (
            f'<div class="workflow-card"><div class="workflow-number">{number}</div>'
            f'<div><div class="workflow-title">{title}</div>'
            f'<div class="workflow-detail">{detail}</div></div></div>'
        )
    workflow_html += '</div>'
    st.markdown(workflow_html, unsafe_allow_html=True)

    st.markdown("#### Final model performance")
    a, b, c, d = st.columns(4)
    a.metric("MAE", f'{model_info["MAE"]:,.2f}')
    b.metric("MSE", f'{model_info["MSE"]:,.2f}')
    c.metric("RMSE", f'{model_info["RMSE"]:,.2f}')
    d.metric("R² score", f'{model_info["R2_Score"] * 100:.2f}%')

    st.markdown(
        '<div class="winner-banner">'
        '<div><div class="winner-label">FINAL MODEL SELECTED</div>'
        '<div class="winner-name">✦ Random Forest Regressor</div>'
        '<div class="winner-note">Best result among the four evaluated regression algorithms.</div></div>'
        '<div style="text-align:right"><div class="winner-label">R² SCORE</div>'
        '<div style="font-size:2rem;font-weight:800">84.55%</div></div></div>',
        unsafe_allow_html=True
    )
    st.caption("Built with Python · Pandas · NumPy · Scikit-learn · Streamlit · Plotly")

