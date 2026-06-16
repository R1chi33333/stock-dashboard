from __future__ import annotations

import numpy as np
import pandas as pd
import ta


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add a comprehensive set of technical indicators to OHLCV data."""
    if df.empty or len(df) < 20:
        return df

    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    volume = out["Volume"]

    # Moving averages
    out["MA_20"] = close.rolling(20).mean()
    out["MA_50"] = close.rolling(50).mean()
    out["MA_200"] = close.rolling(200).mean()
    out["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    out["EMA_26"] = close.ewm(span=26, adjust=False).mean()

    # MACD
    out["MACD"] = out["EMA_12"] - out["EMA_26"]
    out["MACD_signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_hist"] = out["MACD"] - out["MACD_signal"]

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI"] = 100 - (100 / (1 + rs))

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    out["BB_upper"] = bb.bollinger_hband()
    out["BB_mid"] = bb.bollinger_mavg()
    out["BB_lower"] = bb.bollinger_lband()
    out["BB_width"] = (out["BB_upper"] - out["BB_lower"]) / out["BB_mid"]

    # Volume
    out["Volume_MA_20"] = volume.rolling(20).mean()
    out["Volume_ratio"] = volume / out["Volume_MA_20"]

    # ATR
    atr = ta.volatility.AverageTrueRange(high, low, close, window=14)
    out["ATR"] = atr.average_true_range()

    # Returns
    out["Return_1d"] = close.pct_change(1)
    out["Return_5d"] = close.pct_change(5)
    out["Return_20d"] = close.pct_change(20)

    return out


def build_features(
    df: pd.DataFrame, target_days: int = 1
) -> tuple[pd.DataFrame, pd.Series]:
    """Build ML feature matrix and target (future close price)."""
    df = add_technical_indicators(df)

    feature_cols = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "MA_20",
        "MA_50",
        "EMA_12",
        "EMA_26",
        "MACD",
        "MACD_signal",
        "MACD_hist",
        "RSI",
        "BB_upper",
        "BB_lower",
        "BB_width",
        "Volume_ratio",
        "ATR",
        "Return_1d",
        "Return_5d",
        "Return_20d",
    ]
    existing = [c for c in feature_cols if c in df.columns]
    X = df[existing].copy()

    # Target: close price N days ahead
    y = df["Close"].shift(-target_days)

    mask = X.notna().all(axis=1) & y.notna()
    return X[mask], y[mask]


def compute_portfolio_metrics(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute normalized returns for multi-stock comparison."""
    returns = prices.pct_change().dropna()
    cumulative = (1 + returns).cumprod()
    normalized = cumulative / cumulative.iloc[0] * 100
    return normalized


def compute_correlation(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna().corr()
