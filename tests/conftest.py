from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _make_ohlcv(n: int = 300, start_price: float = 150.0) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    prices = start_price * np.cumprod(1 + rng.normal(0.0005, 0.015, n))
    high = prices * (1 + rng.uniform(0.001, 0.02, n))
    low = prices * (1 - rng.uniform(0.001, 0.02, n))
    open_ = prices * (1 + rng.normal(0, 0.005, n))
    volume = rng.integers(10_000_000, 100_000_000, n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": prices, "Volume": volume},
        index=dates,
    )


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return _make_ohlcv(300)


@pytest.fixture
def small_df() -> pd.DataFrame:
    return _make_ohlcv(30)
