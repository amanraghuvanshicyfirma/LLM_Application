"""Module 14 Lab 3: a cost and latency dashboard from requests.jsonl.  Run: streamlit run dashboard.py"""
import os

import pandas as pd
import streamlit as st

LOG_FILE = os.getenv("REQUEST_LOG", "requests.jsonl")
st.set_page_config(page_title="Kaveri RAG: Operations", page_icon="📈", layout="wide")
st.title("Kaveri policy assistant: operations dashboard")

if not os.path.exists(LOG_FILE):
    st.info(f"No {LOG_FILE} yet. Send some requests to the API, or run make_sample_logs.py for demo data.")
    st.stop()

df = pd.read_json(LOG_FILE, lines=True)
df["timestamp"] = pd.to_datetime(df["timestamp"])
ok = df[df.status == "ok"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Requests", f"{len(df):,}")
c2.metric("Error rate", f"{(df.status != 'ok').mean():.1%}")
c3.metric("p50 latency", f"{ok.latency_ms.quantile(0.5):,.0f} ms" if len(ok) else "n/a")
c4.metric("p95 latency", f"{ok.latency_ms.quantile(0.95):,.0f} ms" if len(ok) else "n/a")
c5.metric("Total cost", f"${ok.cost_usd.sum():,.4f}")

st.caption(f"Cost per 1,000 answered requests: ${ok.cost_usd.mean() * 1000:,.3f}  |  "
           f"Answers without citations: {(ok.cited == 0).mean():.0%}")

hourly = df.set_index("timestamp").resample("h").agg(requests=("status", "size"),
                                                     errors=("status", lambda s: (s != "ok").sum()))
left, right = st.columns(2)
left.subheader("Requests and errors per hour")
left.line_chart(hourly)
right.subheader("Latency (ms) per hour: p50 and p95")
lat = ok.set_index("timestamp").latency_ms.resample("h")
right.line_chart(pd.DataFrame({"p50": lat.quantile(0.5), "p95": lat.quantile(0.95)}))

st.subheader("Cost per day (US$)")
st.bar_chart(ok.set_index("timestamp").cost_usd.resample("D").sum())

st.subheader("Slowest requests")
st.dataframe(ok.sort_values("latency_ms", ascending=False).head(10)[
    ["timestamp", "request_id", "latency_ms", "input_tokens", "output_tokens", "cost_usd", "cited"]],
    hide_index=True)
