import pandas as pd
import streamlit as st
import plotly.express as px
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="Customer Review Dashboard", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv(BASE_DIR / "dataset" / "topic_results.csv")
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["rating"] = df["rating"].round().astype(int)
    return df


df = load_data()

st.title("Customer Review Sentiment Dashboard")
st.caption("AI-powered sentiment analysis and topic detection on real Amazon product reviews")

# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")

products = st.sidebar.multiselect(
    "Product", sorted(df["product"].unique()), default=sorted(df["product"].unique())
)
sentiments = st.sidebar.multiselect(
    "Sentiment", sorted(df["sentiment"].unique()), default=sorted(df["sentiment"].unique())
)
topics = st.sidebar.multiselect(
    "Topic", sorted(df["topic"].unique()), default=sorted(df["topic"].unique())
)

min_date, max_date = df["date"].min().date(), df["date"].max().date()
date_range = st.sidebar.date_input(
    "Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date
)

filtered = df[
    df["product"].isin(products)
    & df["sentiment"].isin(sentiments)
    & df["topic"].isin(topics)
]

if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = date_range
    filtered = filtered[
        (filtered["date"].dt.date >= start) & (filtered["date"].dt.date <= end)
    ]

if filtered.empty:
    st.warning("In filters ke saath koi data nahi mila. Filters change karo.")
    st.stop()

# ---------------- KPI cards ----------------
total = len(filtered)
avg_rating = filtered["rating"].mean()
pos_pct = (filtered["sentiment"] == "Positive").mean() * 100
neu_pct = (filtered["sentiment"] == "Neutral").mean() * 100
neg_pct = (filtered["sentiment"] == "Negative").mean() * 100

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Reviews", f"{total:,}")
c2.metric("Average Rating", f"{avg_rating:.2f} / 5")
c3.metric("Positive %", f"{pos_pct:.1f}%")
c4.metric("Neutral %", f"{neu_pct:.1f}%")
c5.metric("Negative %", f"{neg_pct:.1f}%")

st.divider()

color_map = {"Positive": "#2e9e5b", "Negative": "#d64545", "Neutral": "#8a8a8a"}

# ---------------- Row 1 ----------------
left, right = st.columns(2)

with left:
    st.subheader("Sentiment Distribution")
    counts = filtered["sentiment"].value_counts().reset_index()
    counts.columns = ["sentiment", "count"]
    fig = px.pie(
        counts, names="sentiment", values="count", hole=0.45,
        color="sentiment", color_discrete_map=color_map,
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Sentiment by Product")
    ps = filtered.groupby(["product", "sentiment"]).size().reset_index(name="count")
    fig = px.bar(
        ps, y="product", x="count", color="sentiment",
        color_discrete_map=color_map, orientation="h", barmode="stack",
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Row 2 ----------------
left, right = st.columns(2)

with left:
    st.subheader("Sentiment by Topic")
    ts = filtered.groupby(["topic", "sentiment"]).size().reset_index(name="count")
    fig = px.bar(
        ts, y="topic", x="count", color="sentiment",
        color_discrete_map=color_map, orientation="h", barmode="stack",
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Monthly Average Rating")
    monthly = filtered.groupby("month")["rating"].mean().reset_index()
    fig = px.line(monthly, x="month", y="rating", markers=True)
    fig.update_yaxes(range=[1, 5])
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Row 3 ----------------
left, right = st.columns(2)

with left:
    st.subheader("Rating Distribution")
    rd = filtered["rating"].value_counts().sort_index().reset_index()
    rd.columns = ["rating", "count"]
    rd["rating"] = rd["rating"].astype(str) + " star"
    fig = px.bar(rd, x="rating", y="count")
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Average Rating by Product")
    pr = filtered.groupby("product")["rating"].mean().sort_values().reset_index()
    fig = px.bar(pr, x="rating", y="product", orientation="h")
    fig.update_xaxes(range=[1, 5])
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Raw data ----------------
with st.expander("Raw data dekho"):
    st.dataframe(
        filtered[["date", "product", "rating", "review", "sentiment", "confidence", "topic"]],
        use_container_width=True,
    )
    st.download_button(
        "Filtered data download karo (CSV)",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_reviews.csv",
        mime="text/csv",
    )