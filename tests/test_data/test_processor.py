from __future__ import annotations

import pandas as pd

from stock_dashboard.data.processor import (
    add_technical_indicators,
    build_features,
    compute_correlation,
    compute_portfolio_metrics,
)


def test_add_indicators_adds_expected_columns(sample_df: pd.DataFrame) -> None:
    df = add_technical_indicators(sample_df)
    expected = ["MA_20", "MA_50", "RSI", "MACD", "BB_upper", "BB_lower", "ATR"]
    for col in expected:
        assert col in df.columns, f"Missing column: {col}"


def test_indicators_length_preserved(sample_df: pd.DataFrame) -> None:
    df = add_technical_indicators(sample_df)
    assert len(df) == len(sample_df)


def test_short_df_returns_unchanged(small_df: pd.DataFrame) -> None:
    result = add_technical_indicators(small_df)
    assert len(result) == len(small_df)


def test_build_features_returns_aligned_shapes(sample_df: pd.DataFrame) -> None:
    X, y = build_features(sample_df)
    assert len(X) == len(y)
    assert len(X) > 0


def test_build_features_no_nans(sample_df: pd.DataFrame) -> None:
    X, y = build_features(sample_df)
    assert not X.isna().any().any()
    assert not y.isna().any()


def test_portfolio_metrics_base_100(sample_df: pd.DataFrame) -> None:
    prices = sample_df[["Close"]].rename(columns={"Close": "AAPL"})
    normalized = compute_portfolio_metrics(prices)
    assert abs(float(normalized.iloc[0]["AAPL"]) - 100.0) < 1e-6


def test_correlation_shape(sample_df: pd.DataFrame) -> None:
    prices = pd.DataFrame(
        {
            "A": sample_df["Close"],
            "B": sample_df["Close"] * 1.01,
        }
    )
    corr = compute_correlation(prices)
    assert corr.shape == (2, 2)
    assert abs(float(corr.loc["A", "A"]) - 1.0) < 1e-6


def test_rsi_range(sample_df: pd.DataFrame) -> None:
    df = add_technical_indicators(sample_df)
    rsi = df["RSI"].dropna()
    assert (rsi >= 0).all() and (rsi <= 100).all()
