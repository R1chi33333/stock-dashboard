from __future__ import annotations

from pydantic import BaseModel, Field


class StockInfo(BaseModel):
    ticker: str
    name: str
    sector: str = "Unknown"
    industry: str = "Unknown"
    market_cap: float | None = None
    pe_ratio: float | None = None
    dividend_yield: float | None = None
    fifty_two_week_high: float | None = None
    fifty_two_week_low: float | None = None
    current_price: float | None = None
    currency: str = "USD"


class PredictionResult(BaseModel):
    ticker: str
    model_name: str
    predictions: list[float]
    dates: list[str]
    mae: float = Field(..., description="Mean Absolute Error")
    rmse: float = Field(..., description="Root Mean Square Error")
    mape: float = Field(..., description="Mean Absolute Percentage Error")
    r2: float = Field(..., description="R-squared score")
    confidence_upper: list[float]
    confidence_lower: list[float]


class ModelComparison(BaseModel):
    ticker: str
    results: list[PredictionResult]
