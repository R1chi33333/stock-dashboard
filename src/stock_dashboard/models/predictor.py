from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from ..data.processor import build_features
from ..models.schemas import PredictionResult

logger = logging.getLogger(__name__)

MODELS: dict[str, RegressorMixin] = {
    "XGBoost": XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        random_state=42,
    ),
    "Ridge": Ridge(alpha=1.0),
}


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def train_and_predict(
    df: pd.DataFrame,
    ticker: str,
    model_name: str,
    prediction_days: int = 30,
) -> PredictionResult | None:
    X, y = build_features(df, target_days=1)
    if len(X) < 60:
        logger.warning("Not enough data for %s", ticker)
        return None

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    tscv = TimeSeriesSplit(n_splits=5)
    val_preds: list[float] = []
    val_true: list[float] = []

    model = MODELS[model_name]
    for train_idx, val_idx in tscv.split(X_scaled):
        X_tr, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        model.fit(X_tr, y_tr)
        val_preds.extend(model.predict(X_val).tolist())
        val_true.extend(y_val.tolist())

    y_true_arr = np.array(val_true)
    y_pred_arr = np.array(val_preds)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    mape = _mape(y_true_arr, y_pred_arr)
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    # Retrain on all data, then predict future
    model.fit(X_scaled, y)

    last_features = X_scaled[-1].reshape(1, -1)
    future_preds: list[float] = []
    current = last_features.copy()
    for _ in range(prediction_days):
        pred = float(model.predict(current)[0])
        future_preds.append(pred)

    last_date = df.index[-1]
    future_dates = pd.date_range(
        start=last_date, periods=prediction_days + 1, freq="B"
    )[1:]
    date_strs = [d.strftime("%Y-%m-%d") for d in future_dates]

    std_dev = float(np.std(df["Close"].pct_change().dropna()) * df["Close"].iloc[-1])
    ci_upper = [p + 1.96 * std_dev * (i + 1) ** 0.5 for i, p in enumerate(future_preds)]
    ci_lower = [p - 1.96 * std_dev * (i + 1) ** 0.5 for i, p in enumerate(future_preds)]

    return PredictionResult(
        ticker=ticker,
        model_name=model_name,
        predictions=future_preds,
        dates=date_strs,
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        mape=round(mape, 4),
        r2=round(r2, 4),
        confidence_upper=ci_upper,
        confidence_lower=ci_lower,
    )


def compare_models(
    df: pd.DataFrame,
    ticker: str,
    prediction_days: int = 30,
) -> list[PredictionResult]:
    results = []
    for name in MODELS:
        res = train_and_predict(df, ticker, name, prediction_days)
        if res:
            results.append(res)
    return results
