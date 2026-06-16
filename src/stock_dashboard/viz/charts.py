from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..models.schemas import PredictionResult

THEME = dict(
    paper_bgcolor="#0d1117",
    plot_bgcolor="#0d1117",
    font_color="#e6edf3",
    gridcolor="#21262d",
)


def _base_layout(**kwargs: object) -> dict:
    return dict(
        paper_bgcolor=THEME["paper_bgcolor"],
        plot_bgcolor=THEME["plot_bgcolor"],
        font=dict(color=THEME["font_color"], family="Inter, sans-serif"),
        xaxis=dict(gridcolor=THEME["gridcolor"], showgrid=True, zeroline=False),
        yaxis=dict(gridcolor=THEME["gridcolor"], showgrid=True, zeroline=False),
        margin=dict(l=40, r=20, t=50, b=40),
        **kwargs,
    )


def candlestick_chart(
    df: pd.DataFrame, ticker: str, show_volume: bool = True
) -> go.Figure:
    rows = 3 if show_volume else 2
    row_heights = [0.55, 0.25, 0.20] if show_volume else [0.7, 0.3]
    subplot_titles = (
        [f"{ticker} Price", "RSI (14)", "Volume"]
        if show_volume
        else [f"{ticker} Price", "RSI (14)"]
    )

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
        vertical_spacing=0.04,
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="OHLC",
            increasing_line_color="#3fb950",
            decreasing_line_color="#f85149",
        ),
        row=1,
        col=1,
    )

    # Moving averages
    for col, color, dash in [
        ("MA_20", "#58a6ff", "solid"),
        ("MA_50", "#d2a8ff", "dash"),
        ("MA_200", "#ffa657", "dot"),
    ]:
        if col in df.columns and df[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[col],
                    name=col,
                    line=dict(color=color, width=1.2, dash=dash),
                    opacity=0.9,
                ),
                row=1,
                col=1,
            )

    # Bollinger Bands
    if "BB_upper" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB_upper"],
                name="BB Upper",
                line=dict(color="#8b949e", width=0.8, dash="dot"),
                opacity=0.5,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB_lower"],
                name="BB Lower",
                line=dict(color="#8b949e", width=0.8, dash="dot"),
                opacity=0.5,
                fill="tonexty",
                fillcolor="rgba(139,148,158,0.07)",
            ),
            row=1,
            col=1,
        )

    # RSI
    if "RSI" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["RSI"],
                name="RSI",
                line=dict(color="#e3b341", width=1.5),
            ),
            row=2,
            col=1,
        )
        for level, color in [(70, "#f85149"), (30, "#3fb950")]:
            fig.add_hline(
                y=level, line_dash="dash", line_color=color, opacity=0.5, row=2, col=1
            )

    # Volume
    if show_volume and "Volume" in df.columns:
        colors = [
            "#3fb950" if c >= o else "#f85149" for c, o in zip(df["Close"], df["Open"])
        ]
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["Volume"],
                name="Volume",
                marker_color=colors,
                opacity=0.7,
            ),
            row=3,
            col=1,
        )

    layout = _base_layout(
        height=700,
        showlegend=True,
        legend=dict(
            bgcolor="#161b22", bordercolor="#30363d", borderwidth=1, font_size=11
        ),
    )
    for key, val in layout.items():
        fig.update_layout(**{key: val})

    fig.update_xaxes(rangeslider_visible=False)
    return fig


def macd_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    if not all(c in df.columns for c in ["MACD", "MACD_signal", "MACD_hist"]):
        return go.Figure()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.4, 0.6],
        vertical_spacing=0.05,
        subplot_titles=["Price", "MACD"],
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Close"],
            name="Close",
            line=dict(color="#58a6ff", width=1.5),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["MACD"],
            name="MACD",
            line=dict(color="#58a6ff", width=1.5),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["MACD_signal"],
            name="Signal",
            line=dict(color="#ffa657", width=1.5),
        ),
        row=2,
        col=1,
    )
    colors = ["#3fb950" if v >= 0 else "#f85149" for v in df["MACD_hist"]]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["MACD_hist"],
            name="Histogram",
            marker_color=colors,
            opacity=0.7,
        ),
        row=2,
        col=1,
    )

    layout = _base_layout(height=500, title=f"{ticker} — MACD Indicator")
    for key, val in layout.items():
        fig.update_layout(**{key: val})
    return fig


def prediction_chart(
    hist_df: pd.DataFrame,
    result: PredictionResult,
) -> go.Figure:
    fig = go.Figure()

    lookback = hist_df["Close"].tail(60)
    fig.add_trace(
        go.Scatter(
            x=lookback.index,
            y=lookback.values,
            name="Historical",
            line=dict(color="#58a6ff", width=2),
        )
    )

    future_x = pd.to_datetime(result.dates)
    fig.add_trace(
        go.Scatter(
            x=future_x,
            y=result.confidence_upper,
            name="95% CI",
            line=dict(width=0),
            showlegend=False,
            mode="lines",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_x,
            y=result.confidence_lower,
            name="95% CI",
            fill="tonexty",
            fillcolor="rgba(88,166,255,0.12)",
            line=dict(width=0),
            mode="lines",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_x,
            y=result.predictions,
            name=f"{result.model_name} Forecast",
            line=dict(color="#ffa657", width=2, dash="dash"),
        )
    )

    layout = _base_layout(
        height=450,
        title=f"{result.ticker} — {result.model_name} {len(result.predictions)}-Day Forecast",
        legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1),
    )
    for key, val in layout.items():
        fig.update_layout(**{key: val})
    return fig


def model_comparison_bar(results: list[PredictionResult]) -> go.Figure:
    names = [r.model_name for r in results]
    maes = [r.mae for r in results]
    rmses = [r.rmse for r in results]
    r2s = [r.r2 for r in results]

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=["MAE (lower ✓)", "RMSE (lower ✓)", "R² (higher ✓)"],
    )

    colors = ["#58a6ff", "#3fb950", "#ffa657", "#d2a8ff"]
    for i, (values, row_col) in enumerate([(maes, 1), (rmses, 2), (r2s, 3)]):
        fig.add_trace(
            go.Bar(
                x=names,
                y=values,
                marker_color=colors[: len(names)],
                showlegend=False,
            ),
            row=1,
            col=row_col,
        )

    layout = _base_layout(height=350, title="Model Comparison")
    for key, val in layout.items():
        fig.update_layout(**{key: val})
    return fig


def portfolio_chart(normalized: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    palette = px.colors.qualitative.Set2
    for i, col in enumerate(normalized.columns):
        fig.add_trace(
            go.Scatter(
                x=normalized.index,
                y=normalized[col],
                name=col,
                line=dict(color=palette[i % len(palette)], width=2),
            )
        )
    fig.add_hline(y=100, line_dash="dash", line_color="#8b949e", opacity=0.5)
    layout = _base_layout(
        height=420,
        title="Normalized Returns (base = 100)",
        legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1),
    )
    for key, val in layout.items():
        fig.update_layout(**{key: val})
    return fig


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=corr.values.tolist(),
            x=list(corr.columns),
            y=list(corr.index),
            colorscale="RdBu",
            zmid=0,
            text=[[f"{v:.2f}" for v in row] for row in corr.values.tolist()],
            texttemplate="%{text}",
            hoverongaps=False,
            colorbar=dict(tickfont=dict(color="#e6edf3")),
        )
    )
    layout = _base_layout(height=400, title="Return Correlation Matrix")
    for key, val in layout.items():
        fig.update_layout(**{key: val})
    return fig


def returns_distribution(df: pd.DataFrame, ticker: str) -> go.Figure:
    returns = df["Close"].pct_change().dropna() * 100
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=returns,
            nbinsx=60,
            name="Daily Returns",
            marker_color="#58a6ff",
            opacity=0.75,
            histnorm="probability density",
        )
    )

    import numpy as np
    from scipy import stats as scipy_stats

    mu, sigma = float(returns.mean()), float(returns.std())
    x_range = np.linspace(float(returns.min()), float(returns.max()), 200)
    fig.add_trace(
        go.Scatter(
            x=x_range.tolist(),
            y=scipy_stats.norm.pdf(x_range, mu, sigma).tolist(),
            name="Normal fit",
            line=dict(color="#ffa657", width=2),
        )
    )

    layout = _base_layout(
        height=350,
        title=f"{ticker} — Daily Returns Distribution (μ={mu:.2f}%, σ={sigma:.2f}%)",
    )
    for key, val in layout.items():
        fig.update_layout(**{key: val})
    return fig
