# src/charts.py
# All Plotly chart builders for Momentum Lab
# Each function takes data and returns a plotly Figure object
# The UI (app.py) just calls these and passes to st.plotly_chart()

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import ETF_LABELS

# ==================================================
# SHARED STYLE
# ==================================================

COLORS = {
    "strategy":    "#2563EB",   # Blue
    "spy":         "#6B7280",   # Gray
    "60_40":       "#9CA3AF",   # Light gray
    "equal_wt":    "#D1D5DB",   # Very light gray
    "drawdown":    "#EF4444",   # Red
    "alert":       "#F59E0B",   # Amber
    "positive":    "#10B981",   # Green
    "negative":    "#EF4444",   # Red
    "equal_wt_cmp":"#7C3AED",   # Purple (weighting comparison)
    "invol_cmp":   "#2563EB",   # Blue (weighting comparison)
    "background":  "#FFFFFF",
    "grid":        "#F3F4F6",
    "text":        "#111827",
    "subtext":     "#6B7280",
}

ETF_COLORS = [
    "#2563EB", "#10B981", "#F59E0B", "#EF4444",
    "#7C3AED", "#EC4899", "#06B6D4", "#84CC16",
    "#F97316", "#6366F1", "#14B8A6", "#A855F7",
]

LAYOUT_DEFAULTS = dict(
    paper_bgcolor=COLORS["background"],
    plot_bgcolor=COLORS["background"],
    font=dict(family="Inter, sans-serif", color=COLORS["text"], size=12),
    margin=dict(l=50, r=30, t=50, b=50),
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor=COLORS["grid"],
        borderwidth=1,
    ),
)


def _get_etf_label(ticker: str) -> str:
    """Return display label for a ticker."""
    label = ETF_LABELS.get(ticker, "")
    return f"{ticker} — {label}" if label else ticker


def _format_pct(val: float) -> str:
    """Format a float as a percentage string."""
    return f"{val:.2%}" if not pd.isna(val) else "N/A"


# ==================================================
# 1. EQUITY CURVE
# ==================================================

def plot_equity_curve(
    equity_curve: pd.Series,
    benchmark_results: dict,
    real_curve: pd.Series = None,
    initial_capital: float = 10000.0,
    show_real: bool = False,
) -> go.Figure:
    """
    Plot strategy equity curve vs benchmarks.
    Optionally overlay inflation-adjusted curve.
    """
    fig = go.Figure()

    # Strategy nominal curve
    fig.add_trace(go.Scatter(
        x=equity_curve.index,
        y=equity_curve.values,
        name="Strategy (Nominal)",
        line=dict(color=COLORS["strategy"], width=2.5),
        hovertemplate="%{x|%b %Y}<br>$%{y:,.0f}<extra>Strategy</extra>",
    ))

    # Strategy real curve (inflation adjusted)
    if show_real and real_curve is not None:
        fig.add_trace(go.Scatter(
            x=real_curve.index,
            y=real_curve.values,
            name="Strategy (Real)",
            line=dict(
                color=COLORS["strategy"],
                width=1.5,
                dash="dash"
            ),
            hovertemplate=(
                "%{x|%b %Y}<br>$%{y:,.0f}<extra>Strategy (Real)</extra>"
            ),
        ))

    # Benchmarks
    bm_colors = [COLORS["spy"], COLORS["60_40"], COLORS["equal_wt"]]
    for i, (bm_name, bm_data) in enumerate(benchmark_results.items()):
        color = bm_colors[i % len(bm_colors)]
        fig.add_trace(go.Scatter(
            x=bm_data["equity_curve"].index,
            y=bm_data["equity_curve"].values,
            name=bm_name,
            line=dict(color=color, width=1.5),
            hovertemplate=(
                f"%{{x|%b %Y}}<br>${{y:,.0f}}<extra>{bm_name}</extra>"
            ),
        ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(
            text="Portfolio Equity Curve",
            font=dict(size=16, color=COLORS["text"]),
        ),
        yaxis_title="Portfolio Value ($)",
        xaxis_title="",
        height=450,
    )

    return fig


# ==================================================
# 2. DRAWDOWN CHART
# ==================================================

def plot_drawdown(
    drawdown_series: pd.Series,
    benchmark_results: dict = None,
) -> go.Figure:
    """
    Plot drawdown chart for strategy and optionally benchmarks.
    """
    fig = go.Figure()

    # Strategy drawdown — filled area
    fig.add_trace(go.Scatter(
        x=drawdown_series.index,
        y=(drawdown_series * 100).values,
        name="Strategy Drawdown",
        fill="tozeroy",
        fillcolor="rgba(239, 68, 68, 0.15)",
        line=dict(color=COLORS["drawdown"], width=1.5),
        hovertemplate=(
            "%{x|%b %Y}<br>%{y:.1f}%<extra>Strategy</extra>"
        ),
    ))

    # Benchmark drawdowns
    if benchmark_results:
        bm_colors = [COLORS["spy"], COLORS["60_40"]]
        for i, (bm_name, bm_data) in enumerate(benchmark_results.items()):
            if "equity_curve" not in bm_data:
                continue
            from src.backtest import compute_drawdown
            bm_dd = compute_drawdown(bm_data["equity_curve"]) * 100
            color = bm_colors[i % len(bm_colors)]
            fig.add_trace(go.Scatter(
                x=bm_dd.index,
                y=bm_dd.values,
                name=f"{bm_name} DD",
                line=dict(color=color, width=1.2, dash="dot"),
                hovertemplate=(
                    f"%{{x|%b %Y}}<br>%{{y:.1f}}%"
                    f"<extra>{bm_name}</extra>"
                ),
            ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(
            text="Drawdown",
            font=dict(size=16, color=COLORS["text"]),
        ),
        yaxis_title="Drawdown (%)",
        xaxis_title="",
        yaxis=dict(
            tickformat=".0f",
            ticksuffix="%",
            showgrid=True,
            gridcolor=COLORS["grid"],
        ),
        height=350,
    )

    return fig


# ==================================================
# 3. ALLOCATION HISTORY
# ==================================================

def plot_allocation_history(
    alloc_history: pd.DataFrame,
) -> go.Figure:
    """
    Plot stacked area chart of monthly portfolio allocation.
    """
    fig = go.Figure()

    tickers = [
        col for col in alloc_history.columns
        if alloc_history[col].sum() > 0
    ]

    for i, ticker in enumerate(tickers):
        color = ETF_COLORS[i % len(ETF_COLORS)]
        label = _get_etf_label(ticker)

        fig.add_trace(go.Scatter(
            x=alloc_history.index,
            y=(alloc_history[ticker] * 100).values,
            name=label,
            stackgroup="one",
            line=dict(color=color, width=0.5),
            hovertemplate=(
                f"%{{x|%b %Y}}<br>%{{y:.1f}}%<extra>{label}</extra>"
            ),
        ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(
            text="Allocation History",
            font=dict(size=16, color=COLORS["text"]),
        ),
        yaxis_title="Allocation (%)",
        xaxis_title="",
        yaxis=dict(
            tickformat=".0f",
            ticksuffix="%",
            range=[0, 100],
            showgrid=True,
            gridcolor=COLORS["grid"],
        ),
        height=400,
    )

    return fig

# ==================================================
# 4. ROLLING 12-MONTH RETURNS
# ==================================================

def plot_rolling_returns(
    rolling_strategy: pd.Series,
    benchmark_results: dict = None,
    returns_monthly: pd.DataFrame = None,
    window: int = 12,
) -> go.Figure:
    """
    Plot rolling N-month returns for strategy and benchmarks.
    """
    fig = go.Figure()

    # Zero line
    fig.add_hline(
        y=0,
        line_dash="solid",
        line_color=COLORS["grid"],
        line_width=1,
    )

    # Strategy rolling returns — colored by positive/negative
    pos = rolling_strategy.copy()
    neg = rolling_strategy.copy()
    pos[pos < 0] = 0
    neg[neg > 0] = 0

    fig.add_trace(go.Bar(
        x=rolling_strategy.index,
        y=(pos * 100).values,
        name="Strategy (Positive)",
        marker_color=COLORS["positive"],
        hovertemplate=(
            "%{x|%b %Y}<br>%{y:.1f}%<extra>Rolling Return</extra>"
        ),
    ))

    fig.add_trace(go.Bar(
        x=rolling_strategy.index,
        y=(neg * 100).values,
        name="Strategy (Negative)",
        marker_color=COLORS["negative"],
        showlegend=False,
        hovertemplate=(
            "%{x|%b %Y}<br>%{y:.1f}%<extra>Rolling Return</extra>"
        ),
    ))

    # Benchmark rolling returns
    if benchmark_results and returns_monthly is not None:
        from src.backtest import compute_rolling_returns
        bm_colors = [COLORS["spy"], COLORS["60_40"]]
        for i, (bm_name, bm_data) in enumerate(benchmark_results.items()):
            if "returns" not in bm_data:
                continue
            bm_rolling = compute_rolling_returns(
                bm_data["returns"], window
            ) * 100
            color = bm_colors[i % len(bm_colors)]
            fig.add_trace(go.Scatter(
                x=bm_rolling.index,
                y=bm_rolling.values,
                name=bm_name,
                line=dict(color=color, width=1.5),
                hovertemplate=(
                    f"%{{x|%b %Y}}<br>%{{y:.1f}}%"
                    f"<extra>{bm_name}</extra>"
                ),
            ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(
            text=f"Rolling {window}-Month Returns",
            font=dict(size=16, color=COLORS["text"]),
        ),
        yaxis_title="Return (%)",
        xaxis_title="",
        yaxis=dict(
            tickformat=".0f",
            ticksuffix="%",
            showgrid=True,
            gridcolor=COLORS["grid"],
        ),
        barmode="relative",
        height=400,
    )

    return fig


# ==================================================
# 5. WEIGHTING COMPARISON
# ==================================================

def plot_weighting_comparison(
    equal_wt_curve: pd.Series,
    invol_curve: pd.Series,
) -> go.Figure:
    """
    Overlay equity curves for equal weight vs inverse volatility.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=equal_wt_curve.index,
        y=equal_wt_curve.values,
        name="Equal Weight",
        line=dict(color=COLORS["equal_wt_cmp"], width=2),
        hovertemplate=(
            "%{x|%b %Y}<br>$%{y:,.0f}<extra>Equal Weight</extra>"
        ),
    ))

    fig.add_trace(go.Scatter(
        x=invol_curve.index,
        y=invol_curve.values,
        name="Inverse Volatility",
        line=dict(color=COLORS["invol_cmp"], width=2),
        hovertemplate=(
            "%{x|%b %Y}<br>$%{y:,.0f}<extra>Inverse Volatility</extra>"
        ),
    ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(
            text="Equal Weight vs Inverse Volatility",
            font=dict(size=16, color=COLORS["text"]),
        ),
        yaxis_title="Portfolio Value ($)",
        xaxis_title="",
        height=400,
    )

    return fig


# ==================================================
# 6. MOMENTUM SCORES BAR CHART
# ==================================================

def plot_momentum_scores(
    scores: dict,
    selected: list,
    safe_asset: str,
    cash_proxy: str,
) -> go.Figure:
    """
    Bar chart of current momentum scores for all ETFs.
    Highlights selected (held) ETFs in blue,
    others in gray, safe/cash in amber.
    """
    if not scores:
        return go.Figure()

    tickers = list(scores.keys())
    values = [scores[t] * 100 if not pd.isna(scores[t]) else 0
              for t in tickers]
    labels = [_get_etf_label(t) for t in tickers]

    colors_list = []
    for t in tickers:
        if t in selected:
            colors_list.append(COLORS["strategy"])
        elif t in [safe_asset, cash_proxy]:
            colors_list.append(COLORS["alert"])
        elif scores.get(t, 0) < 0:
            colors_list.append(COLORS["negative"])
        else:
            colors_list.append("#D1D5DB")

    fig = go.Figure(go.Bar(
        x=labels,
        y=values,
        marker_color=colors_list,
        hovertemplate="%{x}<br>Score: %{y:.2f}%<extra></extra>",
    ))

    fig.add_hline(
        y=0,
        line_dash="solid",
        line_color=COLORS["subtext"],
        line_width=1,
    )

    fig.update_layout(
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["background"],
        font=dict(family="Inter, sans-serif", color=COLORS["text"], size=12),
        margin=dict(l=50, r=30, t=50, b=50),
        hovermode="x unified",
        title=dict(
            text="Current Momentum Scores",
            font=dict(size=16, color=COLORS["text"]),
        ),
        yaxis_title="Momentum Score (%)",
        xaxis_title="",
        yaxis=dict(
            tickformat=".1f",
            ticksuffix="%",
            showgrid=True,
            gridcolor=COLORS["grid"],
        ),
        showlegend=False,
        height=350,
    )

    return fig


# ==================================================
# 7. METRICS COMPARISON TABLE CHART
# ==================================================

def plot_metrics_comparison(
    strategy_metrics: dict,
    benchmark_results: dict,
    comparison_results: dict = None,
) -> go.Figure:
    """
    Side-by-side metrics table as a styled Plotly table.
    Includes strategy, benchmarks, and optionally
    equal weight vs inverse vol comparison.
    """
    # Build columns
    columns = ["Metric", "Strategy"]
    for bm_name in benchmark_results:
        columns.append(bm_name)
    if comparison_results:
        columns.append("Equal Weight")
        columns.append("Inverse Volatility")

    # Metric rows
    metric_keys = [
        ("CAGR", "CAGR", "{:.2%}"),
        ("Ann. Volatility", "Annualized Volatility", "{:.2%}"),
        ("Sharpe Ratio", "Sharpe Ratio", "{:.2f}"),
        ("Sortino Ratio", "Sortino Ratio", "{:.2f}"),
        ("Max Drawdown", "Max Drawdown", "{:.2%}"),
        ("Calmar Ratio", "Calmar Ratio", "{:.2f}"),
        ("Win Rate", "Monthly Win Rate", "{:.1%}"),
        ("# Trades", "Number of Trades", "{:.0f}"),
    ]

    rows = {col: [] for col in columns}

    for display_name, key, fmt in metric_keys:
        rows["Metric"].append(display_name)

        # Strategy
        val = strategy_metrics.get(key, float("nan"))
        rows["Strategy"].append(
            fmt.format(val) if not pd.isna(val) else "N/A"
        )

        # Benchmarks
        for bm_name in benchmark_results:
            bm_val = benchmark_results[bm_name].get(
                "metrics", {}
            ).get(key, float("nan"))
            rows[bm_name].append(
                fmt.format(bm_val) if not pd.isna(bm_val) else "N/A"
            )

        # Weighting comparison
        if comparison_results:
            for wt_label in ["Equal Weight", "Inverse Volatility"]:
                wt_val = comparison_results.get(
                    wt_label, {}
                ).get("metrics", {}).get(key, float("nan"))
                rows[wt_label].append(
                    fmt.format(wt_val) if not pd.isna(wt_val) else "N/A"
                )

    # Build header and cell colors
    header_colors = ["#F3F4F6"] * len(columns)
    cell_colors = []
    for col in columns:
        if col == "Metric":
            cell_colors.append(["#F9FAFB"] * len(metric_keys))
        elif col == "Strategy":
            cell_colors.append(["#EFF6FF"] * len(metric_keys))
        else:
            cell_colors.append(["#FFFFFF"] * len(metric_keys))

    fig = go.Figure(go.Table(
        header=dict(
            values=[f"<b>{c}</b>" for c in columns],
            fill_color="#1E40AF",
            font=dict(color="white", size=12),
            align="center",
            height=32,
        ),
        cells=dict(
            values=[rows[col] for col in columns],
            fill_color=cell_colors,
            font=dict(color=COLORS["text"], size=12),
            align=["left"] + ["center"] * (len(columns) - 1),
            height=28,
        ),
    ))

    fig.update_layout(
        paper_bgcolor=COLORS["background"],
        margin=dict(l=0, r=0, t=10, b=0),
        height=320,
    )

    return fig


# ==================================================
# 8. REGIME INDICATOR
# ==================================================

def plot_regime_indicator(
    regime_on: bool,
    sma_ticker: str = "SPY",
    sma_window: int = 10,
) -> go.Figure:
    """
    Simple regime indicator using a colored box.
    Green = risk-on, Red = risk-off.
    """
    color = COLORS["positive"] if regime_on else COLORS["negative"]
    label = "🟢 RISK ON" if regime_on else "🔴 RISK OFF"
    subtitle = (
        f"{sma_ticker} is {'above' if regime_on else 'below'} "
        f"its {sma_window}-month SMA"
    )

    fig = go.Figure()

    fig.add_annotation(
        text=f"<b style='font-size:28px;color:{color}'>{label}</b>"
             f"<br><span style='font-size:13px;"
             f"color:{COLORS['subtext']}'>{subtitle}</span>",
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=14),
        align="center",
    )

    fig.update_layout(
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["background"],
        margin=dict(l=20, r=20, t=20, b=20),
        height=120,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )

    return fig