"""Portfolio Comparison page."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stock_dashboard.data.fetcher import fetch_multiple
from stock_dashboard.data.processor import (
    compute_correlation,
    compute_portfolio_metrics,
)
from stock_dashboard.viz.charts import correlation_heatmap, portfolio_chart

st.set_page_config(page_title="Portfolio Compare", page_icon="📊", layout="wide")
st.markdown(
    """
<style>
  [data-testid="stAppViewContainer"] { background: #0d1117; }
  [data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #30363d; }
</style>""",
    unsafe_allow_html=True,
)

DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "NVDA"]

with st.sidebar:
    st.markdown("## 📊 Portfolio Compare")
    raw = st.text_area("Tickers (one per line)", value="\n".join(DEFAULT_TICKERS))
    tickers = [t.strip().upper() for t in raw.splitlines() if t.strip()]
    if len(tickers) > 8:
        tickers = tickers[:8]
        st.warning("Max 8 tickers")
    period = st.selectbox("Period", ["3mo", "6mo", "1y", "2y", "5y"], index=2)

st.title("📊 Portfolio Comparison")
st.caption(f"Comparing {len(tickers)} assets over {period}")

if len(tickers) < 2:
    st.warning("Enter at least 2 tickers.")
    st.stop()

with st.spinner("Fetching data…"):
    data = fetch_multiple(tickers, period=period)

valid = {t: df for t, df in data.items() if not df.empty}
if len(valid) < 2:
    st.error("Could not fetch data for enough tickers.")
    st.stop()

prices = pd.DataFrame({t: df["Close"] for t, df in valid.items()}).dropna()

# ── Normalized Returns ──────────────────────────────────────────────────────
st.subheader("📈 Normalized Performance (Base = 100)")
normalized = compute_portfolio_metrics(prices)
st.plotly_chart(portfolio_chart(normalized), use_container_width=True)

# ── Summary Table ──────────────────────────────────────────────────────────
st.subheader("📋 Summary Statistics")
stats_rows = []
for t, df in valid.items():
    close = df["Close"]
    rets = close.pct_change().dropna()
    total_ret = (close.iloc[-1] / close.iloc[0] - 1) * 100
    ann_vol = float(rets.std()) * (252**0.5) * 100
    sharpe = (
        (float(rets.mean()) * 252) / (float(rets.std()) * (252**0.5))
        if rets.std() > 0
        else 0
    )
    max_dd_ser = (close / close.cummax() - 1) * 100
    stats_rows.append(
        {
            "Ticker": t,
            "Current Price": f"${close.iloc[-1]:.2f}",
            "Total Return": f"{total_ret:+.1f}%",
            "Annual Volatility": f"{ann_vol:.1f}%",
            "Sharpe Ratio": f"{sharpe:.2f}",
            "Max Drawdown": f"{max_dd_ser.min():.1f}%",
        }
    )

st.dataframe(pd.DataFrame(stats_rows), hide_index=True, use_container_width=True)

# ── Correlation Heatmap ──────────────────────────────────────────────────────
st.subheader("🔗 Return Correlation Matrix")
corr = compute_correlation(prices)
st.plotly_chart(correlation_heatmap(corr), use_container_width=True)
st.caption(
    "Correlation ranges from -1 (perfectly inverse) to +1 (perfectly correlated). "
    "A diversified portfolio benefits from low or negative correlations."
)

# ── Individual Returns ──────────────────────────────────────────────────────
st.subheader("📅 Rolling 20-Day Volatility")
fig = go.Figure()
palette = [
    "#58a6ff",
    "#3fb950",
    "#ffa657",
    "#d2a8ff",
    "#e3b341",
    "#f85149",
    "#79c0ff",
    "#a5d6ff",
]
for i, (t, df) in enumerate(valid.items()):
    rolling_vol = df["Close"].pct_change().rolling(20).std() * (252**0.5) * 100
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=rolling_vol,
            name=t,
            line=dict(color=palette[i % len(palette)], width=1.5),
        )
    )

fig.update_layout(
    paper_bgcolor="#0d1117",
    plot_bgcolor="#0d1117",
    font=dict(color="#e6edf3"),
    xaxis=dict(gridcolor="#21262d"),
    yaxis=dict(gridcolor="#21262d", title="Annualized Volatility (%)"),
    height=350,
    legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1),
    margin=dict(l=40, r=20, t=40, b=40),
)
st.plotly_chart(fig, use_container_width=True)
