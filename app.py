# app.py
# Sentiment Analysis Dashboard (Single-file, Python/Streamlit)
# — Copy, paste, run: streamlit run app.py
# Data format expected (CSV): date, text, category(optional), platform(optional), product(optional)
# Example headers: date,text,category,platform,product

import io
import re
import math
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

# Try to import NLTK VADER; if not present, install/download on the fly (still Python-only).
# This keeps everything in ONE language/file.
try:
    from nltk.sentiment import SentimentIntensityAnalyzer
    import nltk
    _NLTK_OK = True
except Exception:
    _NLTK_OK = False

def ensure_vader():
    global _NLTK_OK
    if not _NLTK_OK:
        st.info("Setting up sentiment engine (first run only)…")
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "pip", "install", "nltk", "-q"], check=True)
        import nltk  # noqa
        from nltk.sentiment import SentimentIntensityAnalyzer  # noqa
        _NLTK_OK = True
    import nltk  # type: ignore
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon")
    from nltk.sentiment import SentimentIntensityAnalyzer  # type: ignore
    return SentimentIntensityAnalyzer()

# ---------- UI LAYOUT ----------
st.set_page_config(page_title="Sentiment Analysis Dashboard", page_icon="📊", layout="wide")
st.title("📊 Sentiment Analysis Dashboard")
st.caption("Single-file Streamlit app — upload CSV or use sample data. VADER sentiment, filters, KPIs, charts, and insights.")

# ---------- SIDEBAR: DATA INPUT ----------
with st.sidebar:
    st.header("📥 Data")
    uploaded = st.file_uploader("Upload CSV (date,text,category,platform,product)", type=["csv"])
    use_sample = st.toggle("Use sample data (if no file)", value=True)

# ---------- DATA PREP ----------
def make_sample_data(n=500, start_days=120):
    rng = np.random.default_rng(42)
    start = datetime.today() - timedelta(days=start_days)
    dates = [start + timedelta(days=int(x)) for x in rng.integers(0, start_days, size=n)]

    products = ["Spring-X1", "Spring-Pro", "Helix-200", "FlexCoil", "LeafLite"]
    platforms = ["Google Reviews", "Instagram", "Twitter/X", "Support Email", "On-site Form"]
    cats = ["Delivery", "Quality", "Support", "Pricing", "Website"]

    pos_phrases = ["great", "fast", "excellent", "love", "amazing", "reliable", "smooth", "helpful"]
    neg_phrases = ["late", "broken", "bad", "hate", "terrible", "unreliable", "slow", "rude"]
    neu_phrases = ["okay", "fine", "average", "as expected", "normal"]

    texts = []
    for _ in range(n):
        roll = rng.random()
        if roll < 0.6:
            t = f"{rng.choice(pos_phrases)} service and {rng.choice(pos_phrases)} quality"
        elif roll < 0.8:
            t = f"{rng.choice(neu_phrases)} experience, nothing special"
        else:
            t = f"{rng.choice(neg_phrases)} delivery and {rng.choice(neg_phrases)} support"
        # sprinkle some domain words
        t += f". The {rng.choice(['spring','coil','leaf spring','helix'])} was {rng.choice(['packed well','a bit noisy','performing great','out of spec'])}."
        texts.append(t)

    df = pd.DataFrame({
        "date": pd.to_datetime(dates).date.astype(str),
        "text": texts,
        "category": rng.choice(cats, size=n),
        "platform": rng.choice(platforms, size=n),
        "product": rng.choice(products, size=n),
    })
    return df

if uploaded is not None:
    df = pd.read_csv(uploaded)
elif use_sample:
    df = make_sample_data()
else:
    st.warning("Upload a CSV or toggle sample data in the sidebar.")
    st.stop()

# Clean/standardize schema
required_cols = {"date", "text"}
missing = required_cols - set(map(str.lower, df.columns))
# Try case-insensitive rename for common headers
rename_map = {}
for col in df.columns:
    lc = col.lower()
    if lc == "date": rename_map[col] = "date"
    if lc == "text": rename_map[col] = "text"
    if lc == "category": rename_map[col] = "category"
    if lc == "platform": rename_map[col] = "platform"
    if lc == "product": rename_map[col] = "product"
if rename_map:
    df = df.rename(columns=rename_map)

if not required_cols.issubset(set(df.columns)):
    st.error("CSV must include at least 'date' and 'text' columns.")
    st.stop()

# Parse date
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date", "text"]).copy()

# Optional columns
for opt in ["category", "platform", "product"]:
    if opt not in df.columns:
        df[opt] = "Unspecified"

# ---------- SENTIMENT ----------
sia = ensure_vader()

def score_row(text):
    if not isinstance(text, str):
        text = str(text)
    s = sia.polarity_scores(text)
    return pd.Series({"neg": s["neg"], "neu": s["neu"], "pos": s["pos"], "compound": s["compound"]})

scores = df["text"].apply(score_row)
df = pd.concat([df.reset_index(drop=True), scores.reset_index(drop=True)], axis=1)

def label_from_compound(c):
    if c >= 0.05:
        return "Positive"
    elif c <= -0.05:
        return "Negative"
    return "Neutral"

df["sentiment"] = df["compound"].apply(label_from_compound)
df["date"] = df["date"].dt.floor("D")

# ---------- FILTERS ----------
with st.sidebar:
    st.header("🔎 Filters")
    min_date, max_date = df["date"].min(), df["date"].max()
    date_range = st.date_input("Date range", [min_date, max_date], min_value=min_date, max_value=max_date)
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    else:
        start_date, end_date = min_date, max_date

    platforms = sorted(df["platform"].dropna().unique().tolist())
    categories = sorted(df["category"].dropna().unique().tolist())
    products = sorted(df["product"].dropna().unique().tolist())

    sel_platforms = st.multiselect("Platform", platforms, default=platforms)
    sel_categories = st.multiselect("Category", categories, default=categories)
    sel_products = st.multiselect("Product", products, default=products)
    agg_grain = st.selectbox("Time grain", ["Day", "Week", "Month"], index=1)

mask = (
    (df["date"] >= pd.to_datetime(start_date)) &
    (df["date"] <= pd.to_datetime(end_date)) &
    (df["platform"].isin(sel_platforms)) &
    (df["category"].isin(sel_categories)) &
    (df["product"].isin(sel_products))
)
fdf = df.loc[mask].copy()

if fdf.empty:
    st.warning("No data after filters. Adjust your selections.")
    st.stop()

# ---------- KPIs ----------
total = len(fdf)
pos = (fdf["sentiment"] == "Positive").sum()
neg = (fdf["sentiment"] == "Negative").sum()
neu = (fdf["sentiment"] == "Neutral").sum()

pos_pct = round((pos / total) * 100, 1)
neg_pct = round((neg / total) * 100, 1)
neu_pct = round((neu / total) * 100, 1)
avg_compound = fdf["compound"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Feedback", f"{total:,}")
c2.metric("Positive %", f"{pos_pct}%", delta=None)
c3.metric("Neutral %", f"{neu_pct}%", delta=None)
c4.metric("Negative %", f"{neg_pct}%", delta=None)
st.caption(f"Average sentiment (compound): **{avg_compound:.3f}**  | Range: -1 (neg) to +1 (pos)")

st.divider()

# ---------- CHARTS ----------
import altair as alt

# Donut (Sentiment Distribution)
sent_counts = fdf.groupby("sentiment", as_index=False).size().rename(columns={"size": "count"})
sent_counts["percent"] = (sent_counts["count"] / sent_counts["count"].sum()) * 100

donut = alt.Chart(sent_counts).mark_arc(innerRadius=60).encode(
    theta=alt.Theta("count:Q"),
    color=alt.Color("sentiment:N", legend=alt.Legend(title="Sentiment")),
    tooltip=["sentiment:N", alt.Tooltip("count:Q", format=".0f"), alt.Tooltip("percent:Q", format=".1f")]
).properties(width=320, height=300, title="Sentiment Distribution")

# Trend over time
if agg_grain == "Day":
    fdf["_bucket"] = fdf["date"]
elif agg_grain == "Week":
    fdf["_bucket"] = fdf["date"] - pd.to_timedelta(fdf["date"].dt.weekday, unit="D")
else:  # Month
    fdf["_bucket"] = fdf["date"].values.astype("datetime64[M]")

trend = fdf.groupby("_bucket", as_index=False).agg(avg_compound=("compound", "mean"), count=("text", "size"))
trend_chart = alt.Chart(trend).mark_line(point=True).encode(
    x=alt.X("_bucket:T", title="Date"),
    y=alt.Y("avg_compound:Q", title="Avg Sentiment (compound)"),
    tooltip=[alt.Tooltip("_bucket:T", title="Date"), alt.Tooltip("avg_compound:Q", format=".3f"), alt.Tooltip("count:Q", format=".0f")]
).properties(height=300, title=f"Sentiment Trend ({agg_grain})")

# Sentiment by Category/Product
by_cat = fdf.groupby(["category", "sentiment"], as_index=False).size()
cat_chart = alt.Chart(by_cat).mark_bar().encode(
    x=alt.X("size:Q", title="Count"),
    y=alt.Y("category:N", sort="-x", title="Category"),
    color="sentiment:N",
    tooltip=["category:N", "sentiment:N", alt.Tooltip("size:Q", format=".0f")]
).properties(height=280, title="Sentiment by Category")

by_prod = fdf.groupby(["product", "sentiment"], as_index=False).size()
prod_chart = alt.Chart(by_prod).mark_bar().encode(
    x=alt.X("size:Q", title="Count"),
    y=alt.Y("product:N", sort="-x", title="Product"),
    color="sentiment:N",
    tooltip=["product:N", "sentiment:N", alt.Tooltip("size:Q", format=".0f")]
).properties(height=280, title="Sentiment by Product")

# Layout charts
cA, cB = st.columns([1, 2])
with cA:
    st.altair_chart(donut, use_container_width=True)
with cB:
    st.altair_chart(trend_chart, use_container_width=True)

cC, cD = st.columns(2)
with cC:
    st.altair_chart(cat_chart, use_container_width=True)
with cD:
    st.altair_chart(prod_chart, use_container_width=True)

st.divider()

# ---------- KEYWORDS / INSIGHTS ----------
st.subheader("🔍 Top Keywords")

def simple_tokens(text):
    # Lowercase, remove urls, punctuation, numbers; split on spaces
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    toks = [t for t in text.split() if len(t) > 2]
    return toks

STOP = set("""
a an the and or for you your with from into over under this that those these very more most much
about above after again against all am are as at be because been before being below between both but by
could did do does doing down during each few had has have having he her here hers herself him himself his
how i if in into is it its itself just me more my myself no nor not of off on once only other our ours
ourselves out own same she should so some such than their theirs them themselves then there these they this
through to too until up very was we were what when where which while who whom why will would
""".split())

def top_keywords(subdf, topn=20):
    all_tokens = []
    for t in subdf["text"].dropna().astype(str).tolist():
        all_tokens.extend([w for w in simple_tokens(t) if w not in STOP])
    if not all_tokens:
        return pd.DataFrame(columns=["keyword", "count"])
    ser = pd.Series(all_tokens).value_counts().head(topn)
    return ser.rename_axis("keyword").reset_index(name="count")

k1, k2, k3 = st.columns(3)
for label, subset, col in [
    ("Overall", fdf, k1),
    ("Positive only", fdf[fdf["sentiment"] == "Positive"], k2),
    ("Negative only", fdf[fdf["sentiment"] == "Negative"], k3),
]:
    with col:
        st.markdown(f"**{label}**")
        st.dataframe(top_keywords(subset), use_container_width=True, hide_index=True)

st.divider()

# ---------- RECENT FEEDBACK ----------
st.subheader("📝 Recent Feedback")
show_cols = ["date", "platform", "product", "category", "sentiment", "compound", "text"]
recent = fdf.sort_values("date", ascending=False).head(100)[show_cols]
st.dataframe(recent, use_container_width=True, hide_index=True)

# ---------- DOWNLOAD ----------
st.download_button(
    "⬇️ Download filtered data (CSV)",
    data=fdf.to_csv(index=False).encode("utf-8"),
    file_name="filtered_sentiment.csv",
    mime="text/csv",
)

# ---------- NOTES ----------
with st.expander("ℹ️ Tips & Notes"):
    st.markdown("""
- **Sentiment model:** VADER (lexicon & rule-based), good for social/short text.  
- **Thresholds:** `compound ≥ 0.05 → Positive`, `≤ -0.05 → Negative`, else Neutral.  
- **Improve accuracy:** Clean data, handle sarcasm, and consider domain-tuned models if needed.  
- **Time grain:** Use Week/Month to smooth noisy daily fluctuations.  
- **CSV schema:** at least `date,text`. Optional: `category,platform,product`.  
""")
