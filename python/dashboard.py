from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Project 41 | Telecom CDR Intelligence", page_icon="📡", layout="wide", initial_sidebar_state="expanded")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/telecom_cdr_clean.csv"
OUT = ROOT / "outputs"

if not DATA.exists():
    st.error("Cleaned dataset not found. Run: python python/data_preprocessing.py")
    st.stop()

@st.cache_data
def load_cdr(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["call_timestamp"])

@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

df = load_cdr(DATA)
st.title("📡 Project 41: Telecom CDR Intelligence")
st.caption("Interactive call-detail analytics & subscriber graph feature explorer.")

with st.sidebar:
    st.header("Filters")
    min_d, max_d = df["call_timestamp"].dt.date.min(), df["call_timestamp"].dt.date.max()
    date_range = st.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    regions = sorted(df["caller_region"].dropna().unique().tolist())
    sel_regions = st.multiselect("Caller regions", options=regions, default=regions)
    types = sorted(df["call_type"].dropna().unique().tolist())
    sel_types = st.multiselect("Call type", options=types, default=types)
    statuses = sorted(df["status"].dropna().unique().tolist())
    sel_status = st.multiselect("Call status", options=statuses, default=statuses)

filtered = df.copy()
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    filtered = filtered[(filtered["call_timestamp"].dt.date >= date_range[0]) & (filtered["call_timestamp"].dt.date <= date_range[1])]
if sel_regions:
    filtered = filtered[filtered["caller_region"].isin(sel_regions)]
if sel_types:
    filtered = filtered[filtered["call_type"].isin(sel_types)]
if sel_status:
    filtered = filtered[filtered["status"].isin(sel_status)]

if filtered.empty:
    st.warning("No records match your current filters.")
    st.stop()

completed = filtered[filtered["status"] == "completed"]
rate = (len(completed) / len(filtered) * 100) if len(filtered) else 0.0
avg_dur = completed["duration_seconds"].mean() if len(completed) else 0.0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total CDR Records", f"{len(filtered):,}")
c2.metric("Completed Calls", f"{len(completed):,}", f"{rate:.1f}% rate")
c3.metric("Unique Callers", f"{filtered['caller_id'].nunique():,}")
c4.metric("Total Talk Time", f"{completed['duration_seconds'].sum() / 3600:,.1f} hrs")
c5.metric("Avg Duration", f"{avg_dur:.1f} s")

tab1, tab2, tab3, tab4 = st.tabs(["Overview & Trends", "Regions & Duration", "Graph & Subscribers", "Data Explorer"])

with tab1:
    by_day = filtered.assign(day=filtered["call_timestamp"].dt.date).groupby("day", as_index=False).size().rename(columns={"size": "records"})
    fig_trend = go.Figure(go.Scatter(x=by_day["day"], y=by_day["records"], mode="lines", fill="tozeroy", name="CDR Volume"))
    fig_trend.update_layout(title="Daily CDR Volume", height=340)
    st.plotly_chart(fig_trend, use_container_width=True)

    left, right = st.columns(2)
    with left:
        status_df = filtered["status"].value_counts().reset_index()
        status_df.columns = ["status", "count"]
        st.plotly_chart(px.pie(status_df, names="status", values="count", hole=0.5, title="Call Status Breakdown"), use_container_width=True)
    with right:
        type_df = filtered.groupby(["call_type", "status"], as_index=False).size().rename(columns={"size": "count"})
        st.plotly_chart(px.bar(type_df, x="call_type", y="count", color="status", barmode="group", title="Voice vs VoIP by Status"), use_container_width=True)

with tab2:
    r_left, r_right = st.columns(2)
    with r_left:
        reg_df = filtered.groupby("caller_region", as_index=False).size().rename(columns={"size": "records"}).sort_values("records", ascending=True)
        st.plotly_chart(px.bar(reg_df, x="records", y="caller_region", orientation="h", title="Records by Caller Region"), use_container_width=True)
    with r_right:
        st.plotly_chart(px.histogram(completed, x="duration_seconds", nbins=40, title="Completed Call Duration (s)"), use_container_width=True)
    st.plotly_chart(px.imshow(pd.crosstab(filtered["caller_region"], filtered["receiver_region"]), title="Inter-Region Call Flow Matrix", aspect="auto"), use_container_width=True)

with tab3:
    vf_path = OUT / "vertex_features.csv"
    if vf_path.exists():
        vf = load_csv(vf_path).sort_values("total_calls", ascending=False)
        g_left, g_right = st.columns([1.15, 1])
        with g_left:
            st.plotly_chart(px.bar(vf.head(15).iloc[::-1], x="total_calls", y="subscriber_id", orientation="h", color="unique_contacts", title="Top 15 Communicating Subscribers"), use_container_width=True)
        with g_right:
            st.dataframe(vf.head(20), use_container_width=True, height=370)
    else:
        st.info("Run `python python/feature_engineering.py` to create `outputs/vertex_features.csv`.")
    pregel_path = OUT / "pregel_vertex_scores.csv"
    if pregel_path.exists():
        st.dataframe(load_csv(pregel_path).head(30), use_container_width=True)

with tab4:
    q = st.text_input("Search Caller ID, Receiver ID, or Call ID").strip().lower()
    view = filtered[filtered["caller_id"].str.lower().str.contains(q, na=False) | filtered["receiver_id"].str.lower().str.contains(q, na=False) | filtered["call_id"].str.lower().str.contains(q, na=False)] if q else filtered
    st.dataframe(view.head(500), use_container_width=True, height=390)
    st.download_button("Download Filtered CSV", view.to_csv(index=False).encode("utf-8"), "filtered_cdr.csv", "text/csv")
