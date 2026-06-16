"""ML Prediction page."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import streamlit as st

from stock_dashboard.data.fetcher import fetch_ohlcv
from stock_dashboard.models.predictor import MODELS, compare_models, train_and_predict
from stock_dashboard.viz.charts import model_comparison_bar, prediction_chart

st.set_page_config(page_title="ML Prediction", page_icon="🤖", layout="wide")
st.markdown(
    """
<style>
  [data-testid="stAppViewContainer"] { background: #0d1117; }
  [data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #30363d; }
</style>""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🤖 ML Prediction")
    ticker = st.text_input("Ticker", value="AAPL").upper().strip()
    period = st.selectbox("Training Data", ["1y", "2y", "5y"], index=1)
    pred_days = st.slider("Forecast Days", 7, 60, 30)
    model_choice = st.selectbox("Model", list(MODELS.keys()) + ["Compare All"])
    run_btn = st.button("🚀 Run Prediction", use_container_width=True, type="primary")

st.title("🤖 ML Price Prediction")
st.caption("Models trained with time-series cross-validation to prevent data leakage.")

st.info(
    "**Disclaimer:** Predictions are for educational/portfolio demonstration purposes only. "
    "Stock prices are inherently unpredictable — do not use this for real investment decisions."
)

if run_btn:
    with st.spinner(f"Fetching {ticker} data…"):
        df = fetch_ohlcv(ticker, period=period)

    if df.empty or len(df) < 60:
        st.error("Not enough data. Try a longer period or a different ticker.")
        st.stop()

    if model_choice == "Compare All":
        with st.spinner("Training 4 models with time-series cross-validation…"):
            results = compare_models(df, ticker, pred_days)

        if not results:
            st.error("Could not train models. Try a different ticker.")
            st.stop()

        st.success(f"Trained {len(results)} models on {len(df)} trading days of data.")

        st.subheader("📊 Model Comparison")
        st.plotly_chart(model_comparison_bar(results), use_container_width=True)

        cols = st.columns(len(results))
        for col, res in zip(cols, results):
            with col:
                st.markdown(f"**{res.model_name}**")
                st.metric("MAE", f"${res.mae:.2f}")
                st.metric("RMSE", f"${res.rmse:.2f}")
                st.metric("MAPE", f"{res.mape:.2f}%")
                st.metric("R²", f"{res.r2:.4f}")

        best = min(results, key=lambda r: r.mae)
        st.markdown(f"#### Best model by MAE: **{best.model_name}**")
        st.plotly_chart(prediction_chart(df, best), use_container_width=True)

        st.subheader("All Forecasts")
        for res in results:
            with st.expander(f"{res.model_name} — {pred_days}-day forecast"):
                st.plotly_chart(prediction_chart(df, res), use_container_width=True)
                pred_df = pd.DataFrame(
                    {
                        "Date": res.dates,
                        "Forecast": [f"${p:.2f}" for p in res.predictions],
                        "Upper 95%": [f"${p:.2f}" for p in res.confidence_upper],
                        "Lower 95%": [f"${p:.2f}" for p in res.confidence_lower],
                    }
                )
                st.dataframe(pred_df, hide_index=True, use_container_width=True)

    else:
        with st.spinner(f"Training {model_choice}…"):
            result = train_and_predict(df, ticker, model_choice, pred_days)

        if result is None:
            st.error("Insufficient data for this ticker. Try a 2y or 5y period.")
            st.stop()

        st.success(f"Trained on {len(df)} trading days.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE", f"${result.mae:.2f}")
        c2.metric("RMSE", f"${result.rmse:.2f}")
        c3.metric("MAPE", f"{result.mape:.2f}%")
        c4.metric("R²", f"{result.r2:.4f}")

        st.plotly_chart(prediction_chart(df, result), use_container_width=True)

        st.subheader("Forecast Table")
        pred_df = pd.DataFrame(
            {
                "Date": result.dates,
                "Predicted Price": [f"${p:.2f}" for p in result.predictions],
                "Upper 95%": [f"${p:.2f}" for p in result.confidence_upper],
                "Lower 95%": [f"${p:.2f}" for p in result.confidence_lower],
            }
        )
        st.dataframe(pred_df, hide_index=True, use_container_width=True)

else:
    st.markdown("""
    ### How it works

    1. **Data** — Historical OHLCV prices + 20+ technical indicators (RSI, MACD, Bollinger Bands, ATR…)
    2. **Feature Engineering** — Rolling returns, volume ratios, moving average crossovers
    3. **Validation** — Time-series cross-validation (no look-ahead bias)
    4. **Models** — XGBoost, Random Forest, Gradient Boosting, Ridge Regression
    5. **Output** — N-day price forecast with 95% confidence interval

    Select a ticker and click **Run Prediction** to start.
    """)
