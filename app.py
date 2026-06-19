"""Streamlit dashboard: sentiment trends, complaint topics, live classifier."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Review Sentiment Intelligence", layout="wide")
st.title("Product Review Sentiment Intelligence")


@st.cache_data
def load():
    df = pd.read_csv(ROOT / "data" / "reviews.csv", parse_dates=["date"])
    results = json.loads((ROOT / "reports" / "results.json").read_text())
    return df, results


df, results = load()
tab_trends, tab_topics, tab_live = st.tabs(
    ["Sentiment trends", "Complaint topics", "Classify a review"])

with tab_trends:
    product = st.selectbox("Product", ["All"] + sorted(df["product"].unique()))
    d = df if product == "All" else df[df["product"] == product]
    c1, c2, c3 = st.columns(3)
    c1.metric("Reviews", f"{len(d):,}")
    c2.metric("Avg rating", f"{d.rating.mean():.2f} / 5")
    c3.metric("Negative share", f"{(d.label == 'negative').mean():.1%}")
    monthly = (d.set_index("date").groupby([pd.Grouper(freq="ME"), "label"])
               .size().unstack(fill_value=0))
    st.subheader("Monthly review volume by sentiment")
    st.area_chart(monthly)
    st.subheader("Rating distribution")
    st.bar_chart(d.rating.value_counts().sort_index())

with tab_topics:
    st.caption("NMF topics extracted from negative reviews — what customers "
               "complain about most.")
    topics = results["complaint_topics"]
    tdf = pd.DataFrame([
        {"share of complaints": v["share"], "top words": ", ".join(v["top_words"])}
        for v in topics.values()],
        index=topics.keys()).sort_values("share of complaints", ascending=False)
    st.dataframe(tdf, use_container_width=True)
    st.subheader("Aspect-level sentiment accuracy (vs. ground truth)")
    st.bar_chart(pd.Series(results["aspect_eval"]["per_aspect"]))

with tab_live:
    model = joblib.load(ROOT / "models" / "sentiment.joblib")
    text = st.text_area("Paste a review", "The battery dies within two hours "
                        "but shipping was incredibly fast.")
    if text.strip():
        pred = model.predict([text])[0]
        st.metric("Predicted sentiment", pred)
        st.caption(f"Best model: {results['sentiment']['best_model']} "
                   f"(macro-F1 {results['sentiment'][results['sentiment']['best_model']]['macro_f1']})")
