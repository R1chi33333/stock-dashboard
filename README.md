# Stock Market Analytics Dashboard

An interactive financial data science platform built with **Streamlit**, **Plotly**, and **scikit-learn** — featuring real-time stock data, technical indicators, multi-model ML price prediction, and portfolio analysis.

[![CI](https://github.com/R1chi33333/stock-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/R1chi33333/stock-dashboard/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue?logo=python)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Demo

![Dashboard Demo](assets/demo.gif)

---

## Features

### 📈 Overview
- Live OHLCV candlestick chart (Yahoo Finance data, 5-minute cache)
- KPI cards: current price, 1W/1M return, 52-week high/low
- Company info: sector, market cap, P/E ratio, dividend yield
- Bollinger Bands, MA-20/50/200 overlays

### 🔍 Technical Analysis
- RSI (14), MACD with signal line and histogram
- Bollinger Bands with dynamic width indicator
- ATR (Average True Range) for volatility
- Daily returns distribution with normal-fit overlay
- Sharpe Ratio, annualized volatility

### 🤖 ML Price Prediction
- **4 models**: XGBoost, Random Forest, Gradient Boosting, Ridge Regression
- **20+ features**: technical indicators, rolling returns, volume ratios
- **Time-series cross-validation** (5 folds, no data leakage)
- 95% confidence interval bands on forecast
- Side-by-side model comparison: MAE, RMSE, MAPE, R²
- Downloadable forecast table

### 📊 Portfolio Comparison
- Normalized return chart (multi-ticker, base = 100)
- Summary table: total return, annual volatility, Sharpe, max drawdown
- Correlation heatmap for diversification analysis
- Rolling 20-day volatility by ticker

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/R1chi33333/stock-dashboard
cd stock-dashboard

# 2. Setup
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 3. Run
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Architecture

```
src/stock_dashboard/
├── core/
│   ├── config.py      — Pydantic-settings configuration
│   └── logging.py     — Structured logging
├── data/
│   ├── fetcher.py     — yfinance wrapper with @st.cache_data (TTL=5min)
│   └── processor.py   — Technical indicators, feature engineering
├── models/
│   ├── predictor.py   — ML training pipeline (time-series CV)
│   └── schemas.py     — Pydantic schemas (StockInfo, PredictionResult)
└── viz/
    └── charts.py      — Plotly chart builders (dark theme)

app.py            — Overview page
pages/
├── 1_Analysis.py  — Technical Analysis
├── 2_Prediction.py — ML Prediction
└── 3_Portfolio.py — Portfolio Comparison
```

---

## Development

```bash
# Tests
pytest

# Lint + format
black src/ tests/ app.py pages/
ruff check src/ tests/ app.py pages/ --fix

# Type check
mypy src/
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| UI | Streamlit 1.35 |
| Charts | Plotly 5 |
| Data | Yahoo Finance (yfinance) |
| ML | scikit-learn, XGBoost |
| Indicators | ta (Technical Analysis library) |
| Validation | Pydantic v2 |
| CI | GitHub Actions |

---

> **Disclaimer:** This dashboard is for educational and portfolio demonstration purposes only. Not financial advice.

MIT © 2025 R1chi33333
