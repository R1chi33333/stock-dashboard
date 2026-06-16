from __future__ import annotations

import logging

import pandas as pd
import streamlit as st
import yfinance as yf

from ..models.schemas import StockInfo

logger = logging.getLogger(__name__)

POPULAR_TICKERS = {
    "Tech": ["AAPL", "MSFT", "GOOGL", "NVDA", "META", "TSLA", "AMD", "AMZN"],
    "Finance": ["JPM", "BAC", "GS", "MS", "V", "MA"],
    "Healthcare": ["JNJ", "PFE", "UNH", "ABBV", "MRK"],
    "Energy": ["XOM", "CVX", "COP", "SLB"],
    "Index ETF": ["SPY", "QQQ", "DIA", "IWM", "VTI"],
}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlcv(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    try:
        tk = yf.Ticker(ticker)
        df = tk.history(period=period, interval=interval, auto_adjust=True)
        if df.empty:
            return pd.DataFrame()
        df.index = pd.to_datetime(df.index)
        df.index = df.index.tz_localize(None)
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", ticker, exc)
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock_info(ticker: str) -> StockInfo:
    try:
        tk = yf.Ticker(ticker)
        info = tk.info
        return StockInfo(
            ticker=ticker.upper(),
            name=info.get("longName") or info.get("shortName") or ticker,
            sector=info.get("sector") or "Unknown",
            industry=info.get("industry") or "Unknown",
            market_cap=info.get("marketCap"),
            pe_ratio=info.get("trailingPE"),
            dividend_yield=info.get("dividendYield"),
            fifty_two_week_high=info.get("fiftyTwoWeekHigh"),
            fifty_two_week_low=info.get("fiftyTwoWeekLow"),
            current_price=info.get("currentPrice") or info.get("regularMarketPrice"),
            currency=info.get("currency") or "USD",
        )
    except Exception as exc:
        logger.warning("Failed to fetch info for %s: %s", ticker, exc)
        return StockInfo(ticker=ticker.upper(), name=ticker.upper())


@st.cache_data(ttl=300, show_spinner=False)
def fetch_multiple(tickers: list[str], period: str = "1y") -> dict[str, pd.DataFrame]:
    return {t: fetch_ohlcv(t, period=period) for t in tickers}
