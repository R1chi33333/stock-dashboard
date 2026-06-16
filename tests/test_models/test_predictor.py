from __future__ import annotations

import pandas as pd

from stock_dashboard.models.predictor import train_and_predict
from stock_dashboard.models.schemas import PredictionResult


def test_train_and_predict_returns_result(sample_df: pd.DataFrame) -> None:
    result = train_and_predict(sample_df, "TEST", "Ridge", prediction_days=10)
    assert result is not None
    assert isinstance(result, PredictionResult)


def test_prediction_length_matches_days(sample_df: pd.DataFrame) -> None:
    result = train_and_predict(sample_df, "TEST", "Ridge", prediction_days=15)
    assert result is not None
    assert len(result.predictions) == 15
    assert len(result.dates) == 15


def test_prediction_metrics_in_range(sample_df: pd.DataFrame) -> None:
    result = train_and_predict(sample_df, "TEST", "XGBoost", prediction_days=7)
    assert result is not None
    assert result.mae >= 0
    assert result.rmse >= result.mae
    assert result.mape >= 0


def test_confidence_intervals_correct_direction(sample_df: pd.DataFrame) -> None:
    result = train_and_predict(sample_df, "TEST", "Random Forest", prediction_days=5)
    assert result is not None
    for upper, lower in zip(result.confidence_upper, result.confidence_lower):
        assert upper >= lower


def test_short_df_returns_none(small_df: pd.DataFrame) -> None:
    result = train_and_predict(small_df, "TEST", "Ridge", prediction_days=5)
    assert result is None


def test_xgboost_model(sample_df: pd.DataFrame) -> None:
    result = train_and_predict(sample_df, "TEST", "XGBoost", prediction_days=10)
    assert result is not None
    assert result.model_name == "XGBoost"
    assert result.ticker == "TEST"
