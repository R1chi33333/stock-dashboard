"""Stock Market Analytics Dashboard — entry point."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st

from stock_dashboard.core.config import get_settings
from stock_dashboard.data.fetcher import POPULAR_TICKERS, fetch_ohlcv, fetch_stock_info
from stock_dashboard.data.processor import add_technical_indicators
from stock_dashboard.viz.charts import candlestick_chart

st.set_page_config(
    page_title="Stock Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
  [data-testid="stAppViewContainer"] { background: #0d1117; }
  [data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #30363d; }
  .metric-card {
      background: #161b22; border: 1px solid #30363d; border-radius: 8px;
      padding: 1rem; text-align: center;
  }
  .metric-card .val { font-size: 1.6rem; font-weight: 700; }
  .metric-card .lbl { font-size: 0.75rem; color: #7d8590; margin-top: 4px; }
  .pos { color: #3fb950; } .neg { color: #f85149; }
  h1, h2, h3 { color: #e6edf3 !important; }
  [data-testid="metric-container"] { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 0.75rem; }
</style>
""",
    unsafe_allow_html=True,
)

settings = get_settings()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Stock Analytics")
    st.markdown("---")

    ticker = st.text_input("Ticker Symbol", value="AAPL", max_chars=10).upper().strip()

    st.markdown("**Quick select:**")
    cols = st.columns(2)
    quick_picks = ["AAPL", "MSFT", "GOOGL", "NVDA", "TSLA", "META"]
    for i, pick in enumerate(quick_picks):
        if cols[i % 2].button(pick, use_container_width=True, key=f"qp_{pick}"):
            ticker = pick

    st.markdown("---")
    period = st.selectbox("Period", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)
    interval = st.selectbox("Interval", ["1d", "1wk", "1mo"], index=0)

    st.markdown("---")
    st.markdown("**Pages**")
    st.page_link("app.py", label="🏠 Overview", icon="📈")
    st.page_link("pages/1_Analysis.py", label="🔍 Technical Analysis")
    st.page_link("pages/2_Prediction.py", label="🤖 ML Prediction")
    st.page_link("pages/3_Portfolio.py", label="📊 Portfolio Compare")

# ── Main ──────────────────────────────────────────────────────────────────────
st.title("📈 Stock Market Analytics")
st.caption(
    "Real-time data powered by Yahoo Finance · ML predictions via scikit-learn & XGBoost"
)

with st.spinner(f"Loading {ticker}…"):
    df = fetch_ohlcv(ticker, period=period, interval=interval)
    info = fetch_stock_info(ticker)

if df.empty:
    st.error(f"No data found for **{ticker}**. Check the ticker symbol.")
    st.stop()

df = add_technical_indicators(df)

# ── KPI Row ────────────────────────────────────────────────────────────────
current = float(df["Close"].iloc[-1])
prev = float(df["Close"].iloc[-2]) if len(df) > 1 else current
change = current - prev
pct = change / prev * 100 if prev else 0
week_ago = float(df["Close"].iloc[-5]) if len(df) >= 5 else current
month_ago = float(df["Close"].iloc[-21]) if len(df) >= 21 else current

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Current Price", f"${current:,.2f}", f"{change:+.2f} ({pct:+.2f}%)")
c2.metric("1W Return", "", f"{(current/week_ago - 1)*100:+.2f}%")
c3.metric("1M Return", "", f"{(current/month_ago - 1)*100:+.2f}%")
c4.metric(
    "52W High", f"${info.fifty_two_week_high:,.2f}" if info.fifty_two_week_high else "—"
)
c5.metric(
    "52W Low", f"${info.fifty_two_week_low:,.2f}" if info.fifty_two_week_low else "—"
)

st.markdown("---")

col_left, col_right = st.columns([3, 1])

with col_left:
    show_vol = st.checkbox("Show Volume", value=True)
    st.plotly_chart(
        candlestick_chart(df, ticker, show_volume=show_vol), use_container_width=True
    )

with col_right:
    st.markdown("### Company Info")
    st.markdown(f"**{info.name}**")
    rows = [
        ("Sector", info.sector),
        ("Industry", info.industry),
        ("Market Cap", f"${info.market_cap/1e9:.1f}B" if info.market_cap else "—"),
        ("P/E Ratio", f"{info.pe_ratio:.1f}" if info.pe_ratio else "—"),
        (
            "Div. Yield",
            f"{info.dividend_yield*100:.2f}%" if info.dividend_yield else "—",
        ),
        ("Currency", info.currency),
    ]
    for label, val in rows:
        c1, c2 = st.columns([1, 1])
        c1.caption(label)
        c2.markdown(f"**{val}**")

    st.markdown("---")
    st.markdown("### Popular Stocks")
    for sector, tickers in list(POPULAR_TICKERS.items())[:3]:
        with st.expander(sector):
            for t in tickers:
                st.code(t, language=None)
