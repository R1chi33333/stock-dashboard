"""Technical Analysis page."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st

from stock_dashboard.data.fetcher import fetch_ohlcv
from stock_dashboard.data.processor import add_technical_indicators
from stock_dashboard.viz.charts import (
    candlestick_chart,
    macd_chart,
    returns_distribution,
)

st.set_page_config(page_title="Technical Analysis", page_icon="🔍", layout="wide")
st.markdown(
    """
<style>
  [data-testid="stAppViewContainer"] { background: #0d1117; }
  [data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #30363d; }
</style>""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🔍 Technical Analysis")
    ticker = st.text_input("Ticker", value="AAPL").upper().strip()
    period = st.selectbox("Period", ["3mo", "6mo", "1y", "2y", "5y"], index=2)
    indicators = st.multiselect(
        "Overlay Indicators",
        ["MA_20", "MA_50", "MA_200", "Bollinger Bands"],
        default=["MA_20", "MA_50", "Bollinger Bands"],
    )

st.title("🔍 Technical Analysis")

with st.spinner(f"Loading {ticker}…"):
    df = fetch_ohlcv(ticker, period=period)

if df.empty:
    st.error(f"No data for **{ticker}**")
    st.stop()

df = add_technical_indicators(df)

tab1, tab2, tab3 = st.tabs(
    ["📊 Price & Indicators", "📉 MACD", "📈 Returns Distribution"]
)

with tab1:
    st.plotly_chart(
        candlestick_chart(df, ticker, show_volume=True), use_container_width=True
    )

    col1, col2, col3, col4 = st.columns(4)
    if "RSI" in df.columns and df["RSI"].notna().any():
        rsi_val = float(df["RSI"].dropna().iloc[-1])
        rsi_label = (
            "Overbought" if rsi_val > 70 else "Oversold" if rsi_val < 30 else "Neutral"
        )
        col1.metric("RSI (14)", f"{rsi_val:.1f}", rsi_label)
    if "MACD" in df.columns and df["MACD"].notna().any():
        macd_val = float(df["MACD"].dropna().iloc[-1])
        sig_val = float(df["MACD_signal"].dropna().iloc[-1])
        col2.metric(
            "MACD", f"{macd_val:.3f}", "Bullish" if macd_val > sig_val else "Bearish"
        )
    if "BB_width" in df.columns and df["BB_width"].notna().any():
        bb_w = float(df["BB_width"].dropna().iloc[-1])
        col3.metric("BB Width", f"{bb_w:.3f}")
    if "ATR" in df.columns and df["ATR"].notna().any():
        atr_val = float(df["ATR"].dropna().iloc[-1])
        col4.metric("ATR (14)", f"${atr_val:.2f}")

with tab2:
    st.plotly_chart(macd_chart(df, ticker), use_container_width=True)
    st.info(
        "**MACD interpretation:** When the MACD line (blue) crosses above the signal line (orange), "
        "it's a potential buy signal. Positive histogram bars indicate bullish momentum."
    )

with tab3:
    st.plotly_chart(returns_distribution(df, ticker), use_container_width=True)

    returns = df["Close"].pct_change().dropna() * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean Daily Return", f"{returns.mean():.3f}%")
    c2.metric("Daily Volatility (σ)", f"{returns.std():.3f}%")
    c3.metric("Annual Volatility", f"{returns.std() * (252**0.5):.1f}%")
    c4.metric(
        "Sharpe (est.)", f"{(returns.mean() * 252) / (returns.std() * (252**0.5)):.2f}"
    )
