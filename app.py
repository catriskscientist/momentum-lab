# app.py
# Momentum Lab — Main Streamlit Application
# Sidebar controls + main area charts
# Auto-loads with default settings on startup

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, date
import sys
from pathlib import Path

# Local imports
sys.path.append(str(Path(__file__).parent))
from config import (
    DEFAULTS, ETF_UNIVERSES, ETF_LABELS, APP, METRICS
)
from src.data_loader import load_data, adjust_for_inflation
from src.signals import generate_monthly_signals
from src.backtest import (
    run_backtest,
    compare_weighting_methods,
    compute_portfolio_returns,
    build_equity_curve,
    compute_metrics,
)
from src.charts import (
    plot_equity_curve,
    plot_drawdown,
    plot_allocation_history,
    plot_rolling_returns,
    plot_weighting_comparison,
    plot_momentum_scores,
    plot_metrics_comparison,
    plot_regime_indicator,
)
from src.portfolio import (
    Portfolio,
    compute_position_sizes,
    get_next_rebalance_date,
    get_last_rebalance_date,
)

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title=APP["title"],
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>
    /* Main font */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .app-header {
        padding: 0.5rem 0 1rem 0;
        border-bottom: 2px solid #E5E7EB;
        margin-bottom: 1.5rem;
    }
    .app-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #111827;
        margin: 0;
    }
    .app-subtitle {
        font-size: 0.9rem;
        color: #6B7280;
        margin: 0;
    }

    /* KPI cards */
    .kpi-card {
        background: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .kpi-label {
        font-size: 0.75rem;
        color: #6B7280;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #111827;
    }
    .kpi-positive { color: #10B981; }
    .kpi-negative { color: #EF4444; }
    .kpi-neutral  { color: #2563EB; }

    /* Alert boxes */
    .alert-exit {
        background: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 4px solid #EF4444;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        color: #7F1D1D;
        font-size: 0.875rem;
    }
    .alert-warning {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #F59E0B;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        color: #78350F;
        font-size: 0.875rem;
    }
    .alert-info {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-left: 4px solid #2563EB;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        color: #1E40AF;
        font-size: 0.875rem;
    }

    /* Signal box */
    .signal-box {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 4px solid #10B981;
        border-radius: 6px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .signal-box-cash {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #F59E0B;
        border-radius: 6px;
        padding: 1rem;
        margin: 0.5rem 0;
    }

    /* Disclaimer */
    .disclaimer {
        font-size: 0.75rem;
        color: #9CA3AF;
        border-top: 1px solid #E5E7EB;
        padding-top: 1rem;
        margin-top: 2rem;
    }

    /* Sidebar section headers */
    .sidebar-section {
        font-size: 0.7rem;
        font-weight: 600;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 1rem;
        margin-bottom: 0.25rem;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ==================================================
# SESSION STATE INITIALIZATION
# ==================================================

def init_session_state():
    """Initialize all session state variables."""
    if "results" not in st.session_state:
        st.session_state.results = None
    if "comparison_results" not in st.session_state:
        st.session_state.comparison_results = None
    if "prices_monthly" not in st.session_state:
        st.session_state.prices_monthly = None
    if "returns_monthly" not in st.session_state:
        st.session_state.returns_monthly = None
    if "returns_daily" not in st.session_state:
        st.session_state.returns_daily = None
    if "signals_df" not in st.session_state:
        st.session_state.signals_df = None
    if "portfolio" not in st.session_state:
        st.session_state.portfolio = None
    if "config" not in st.session_state:
        st.session_state.config = DEFAULTS.copy()
    if "data_loaded" not in st.session_state:
        st.session_state.data_loaded = False
    if "auto_loaded" not in st.session_state:
        st.session_state.auto_loaded = False


init_session_state()

# ==================================================
# SIDEBAR — CONTROLS
# ==================================================

with st.sidebar:
    st.markdown(
        "<div class='app-title'>📈 Momentum Lab</div>"
        "<div class='app-subtitle'>ETF Momentum Strategy</div>",
        unsafe_allow_html=True
    )
    st.markdown("---")

    # --- PRESET BUTTONS ---
    st.markdown(
        "<div class='sidebar-section'>Quick Presets</div>",
        unsafe_allow_html=True
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("GEM", use_container_width=True, help="Gary Antonacci's Global Equity Momentum"):
            st.session_state.config.update({
                "strategy_mode": "GEM / Research",
                "top_n": 1,
                "signal_method": "12M",
                "weighting_method": "Equal Weight",
            })
            st.session_state.auto_loaded = False
    with col2:
        if st.button("Broad", use_container_width=True, help="Broad ETF Rotation"):
            st.session_state.config.update({
                "strategy_mode": "Broad Rotation",
                "top_n": 3,
                "signal_method": "12M",
                "weighting_method": "Equal Weight",
            })
            st.session_state.auto_loaded = False
    with col3:
        if st.button("Sector", use_container_width=True, help="Sector ETF Rotation"):
            st.session_state.config.update({
                "strategy_mode": "Broad Rotation",
                "top_n": 3,
                "signal_method": "12M",
                "weighting_method": "Equal Weight",
            })
            st.session_state.auto_loaded = False

    st.markdown("---")

    # --- STRATEGY MODE ---
    st.markdown(
        "<div class='sidebar-section'>Strategy</div>",
        unsafe_allow_html=True
    )
    strategy_mode = st.selectbox(
        "Mode",
        options=list(ETF_UNIVERSES.keys()),
        index=list(ETF_UNIVERSES.keys()).index(
            st.session_state.config["strategy_mode"]
        ),
        help="GEM: classic 2-asset dual momentum. Broad/Sector: multi-ETF rotation."
    )
    st.session_state.config["strategy_mode"] = strategy_mode

    signal_method = st.selectbox(
        "Signal Method",
        options=["12M", "12-1", "Blended 6M+12M"],
        index=["12M", "12-1", "Blended 6M+12M"].index(
            st.session_state.config["signal_method"]
        ),
        help="12M: trailing 12-month return. 12-1: skips most recent month. Blended: average of 6-1 and 12-1."
    )
    st.session_state.config["signal_method"] = signal_method

    # --- UNIVERSE ---
    universe_config = ETF_UNIVERSES[strategy_mode]
    risk_assets = universe_config["risk_assets"]
    safe_asset = st.selectbox(
        "Safe Asset",
        options=["SHY", "BIL", "AGG", "TIPS", "IEF"],
        index=["SHY", "BIL", "AGG", "TIPS", "IEF"].index(
            universe_config.get("safe_asset", "SHY")
        ),
        help="Asset to hold when momentum is negative or regime is off."
    )
    st.session_state.config["safe_asset"] = safe_asset

    cash_proxy = st.selectbox(
        "Cash Proxy",
        options=["BIL", "SHY"],
        index=0,
        help="Used as the benchmark for the absolute momentum filter."
    )
    st.session_state.config["cash_proxy"] = cash_proxy

    # --- HOLDINGS ---
    st.markdown(
        "<div class='sidebar-section'>Holdings</div>",
        unsafe_allow_html=True
    )

    if strategy_mode != "GEM / Research":
        top_n = st.selectbox(
            "Top N Holdings",
            options=[1, 2, 3, 4],
            index=[1, 2, 3, 4].index(
                min(st.session_state.config["top_n"], 4)
            ),
            help="Number of ETFs to hold simultaneously."
        )
        st.session_state.config["top_n"] = top_n

        weighting_method = st.selectbox(
            "Weighting Method",
            options=["Equal Weight", "Inverse Volatility"],
            index=["Equal Weight", "Inverse Volatility"].index(
                st.session_state.config["weighting_method"]
            ),
            help="Equal Weight: equal allocation. Inverse Vol: more weight to less volatile ETFs."
        )
        st.session_state.config["weighting_method"] = weighting_method
    else:
        st.session_state.config["top_n"] = 1
        st.session_state.config["weighting_method"] = "Equal Weight"
        st.caption("GEM mode: always holds top 1 asset.")

    # --- ABSOLUTE FILTER ---
    abs_filter = st.selectbox(
        "Absolute Momentum Filter",
        options=["Score > Cash Proxy", "Score > 0", "Off"],
        index=["Score > Cash Proxy", "Score > 0", "Off"].index(
            st.session_state.config["abs_filter"]
        ),
        help="Filter that prevents holding assets with negative absolute momentum."
    )
    st.session_state.config["abs_filter"] = abs_filter

    # --- BACKTEST SETTINGS ---
    st.markdown(
        "<div class='sidebar-section'>Backtest</div>",
        unsafe_allow_html=True
    )
    start_date = st.date_input(
        "Start Date",
        value=pd.to_datetime(st.session_state.config["start_date"]),
        min_value=date(2000, 1, 1),
        max_value=date.today(),
    )
    end_date = st.date_input(
        "End Date",
        value=pd.to_datetime(st.session_state.config["end_date"]),
        min_value=date(2000, 1, 1),
        max_value=date.today(),
    )
    st.session_state.config["start_date"] = str(start_date)
    st.session_state.config["end_date"] = str(end_date)

    initial_capital = st.number_input(
        "Initial Capital ($)",
        min_value=1000,
        max_value=10_000_000,
        value=25000,
        step=1000,
        help="Starting portfolio value for backtest."
    )
    st.session_state.config["initial_capital"] = initial_capital

    transaction_cost = st.number_input(
        "Transaction Cost (%)",
        min_value=0.0,
        max_value=1.0,
        value=0.10,
        step=0.01,
        format="%.2f",
        help="One-way cost per trade as a percentage."
    ) / 100
    st.session_state.config["transaction_cost"] = transaction_cost

    # --- BENCHMARKS ---
    st.markdown(
        "<div class='sidebar-section'>Benchmarks</div>",
        unsafe_allow_html=True
    )
    benchmarks = st.multiselect(
        "Compare Against",
        options=["SPY Buy & Hold", "60/40 SPY-AGG", "Equal Weight Universe"],
        default=["SPY Buy & Hold", "60/40 SPY-AGG"],
    )
    st.session_state.config["benchmarks"] = benchmarks

    # --- ADVANCED OPTIONS ---
    st.markdown(
        "<div class='sidebar-section'>Advanced</div>",
        unsafe_allow_html=True
    )
    with st.expander("Advanced Options"):
        show_real = st.toggle(
            "Show Real Returns (Inflation Adjusted)",
            value=st.session_state.config["show_real_returns"],
            help="Adjust equity curve for CPI inflation."
        )
        st.session_state.config["show_real_returns"] = show_real

        vol_window = st.slider(
            "Volatility Window (days)",
            min_value=10,
            max_value=63,
            value=st.session_state.config["vol_window"],
            help="Lookback window for inverse volatility weighting."
        )
        st.session_state.config["vol_window"] = vol_window

        guardrail_enabled = st.toggle(
            "Enable Drawdown Guardrail",
            value=st.session_state.config["guardrail_enabled"],
            help="Pause strategy and move to safe asset if drawdown exceeds threshold."
        )
        st.session_state.config["guardrail_enabled"] = guardrail_enabled

        if guardrail_enabled:
            guardrail_threshold = st.slider(
                "Guardrail Threshold (%)",
                min_value=5,
                max_value=30,
                value=int(
                    st.session_state.config["guardrail_threshold"] * 100
                ),
                help="Portfolio drawdown % that triggers full move to safe asset."
            ) / 100
            st.session_state.config["guardrail_threshold"] = guardrail_threshold

        run_comparison = st.toggle(
            "Run Weighting Comparison",
            value=False,
            help="Run backtest under both Equal Weight and Inverse Vol and compare."
        )

        uploaded_file = st.file_uploader(
            "Upload Custom Price Data (CSV)",
            type=["csv"],
            help="Format: Date, Ticker, Adj_Close"
        )

    st.markdown("---")

    # --- RUN BUTTON ---
    run_clicked = st.button(
        "▶ Run Backtest",
        use_container_width=True,
        type="primary",
    )

# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class='app-header'>
    <div class='app-title'>📈 Momentum Lab</div>
    <div class='app-subtitle'>
        Rules-Based ETF Momentum Strategy · Backtest & Monitor
    </div>
</div>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown(
    f"<div class='alert-info'>"
    f"⚠️ {APP['disclaimer']}"
    f"</div>",
    unsafe_allow_html=True
)

# ==================================================
# DATA LOADING & BACKTEST RUNNER
# ==================================================

def run_full_backtest(config: dict, uploaded_file=None):
    """
    Load data and run backtest with current config.
    Stores results in session state.
    """
    universe_config = ETF_UNIVERSES[config["strategy_mode"]]
    risk_assets = universe_config["risk_assets"]
    safe_asset = config["safe_asset"]
    cash_proxy = config["cash_proxy"]

    # All tickers needed
    all_tickers = list(set(
        risk_assets + [safe_asset, cash_proxy, "SPY", "AGG"]
    ))

    with st.spinner("Fetching price data..."):
        try:
            prices_monthly, returns_monthly, report = load_data(
                tickers=all_tickers,
                start=config["start_date"],
                end=config["end_date"],
                uploaded_file=uploaded_file,
                use_cache=True,
            )
        except Exception as e:
            st.error(f"Data loading failed: {e}")
            return

    # Show data warnings
    for warning in report.get("warnings", []):
        st.warning(f"⚠️ {warning}")
    for error in report.get("errors", []):
        st.error(f"❌ {error}")
    if not report.get("valid", True):
        st.error("Data validation failed. Please check tickers and date range.")
        return

    # Fetch daily returns for inverse vol weighting
    with st.spinner("Computing signals..."):
        try:
            import yfinance as yf
            daily_raw = yf.download(
                tickers=all_tickers,
                start=config["start_date"],
                end=config["end_date"],
                auto_adjust=True,
                progress=False,
            )
            if len(all_tickers) == 1:
                returns_daily = daily_raw[["Close"]].pct_change()
                returns_daily.columns = all_tickers
            else:
                returns_daily = daily_raw["Close"].pct_change()
            returns_daily.index = pd.to_datetime(
                returns_daily.index
            ).tz_localize(None)
        except Exception:
            # Fallback: use monthly returns as proxy
            returns_daily = returns_monthly.copy()

        # Generate signals
        signals_df = generate_monthly_signals(
            prices_monthly=prices_monthly,
            returns_daily=returns_daily,
            risk_assets=risk_assets,
            safe_asset=safe_asset,
            cash_proxy=cash_proxy,
            signal_method=config["signal_method"],
            abs_filter_mode=config["abs_filter"],
            top_n=config["top_n"],
            weighting_method=config["weighting_method"],
            vol_window=config["vol_window"],
            sma_ticker="SPY" if "SPY" in prices_monthly.columns else risk_assets[0],
            sma_window=10,
            strategy_mode=config["strategy_mode"],
        )

    # Run backtest
    with st.spinner("Running backtest..."):
        results = run_backtest(
            prices_monthly=prices_monthly,
            returns_monthly=returns_monthly,
            returns_daily=returns_daily,
            signals_df=signals_df,
            config=config,
        )

        # Weighting comparison
        comparison_results = None
        if run_comparison and config["strategy_mode"] != "GEM / Research":
            signals_equal = generate_monthly_signals(
                prices_monthly=prices_monthly,
                returns_daily=returns_daily,
                risk_assets=risk_assets,
                safe_asset=safe_asset,
                cash_proxy=cash_proxy,
                signal_method=config["signal_method"],
                abs_filter_mode=config["abs_filter"],
                top_n=config["top_n"],
                weighting_method="Equal Weight",
                vol_window=config["vol_window"],
                strategy_mode=config["strategy_mode"],
            )
            signals_invol = generate_monthly_signals(
                prices_monthly=prices_monthly,
                returns_daily=returns_daily,
                risk_assets=risk_assets,
                safe_asset=safe_asset,
                cash_proxy=cash_proxy,
                signal_method=config["signal_method"],
                abs_filter_mode=config["abs_filter"],
                top_n=config["top_n"],
                weighting_method="Inverse Volatility",
                vol_window=config["vol_window"],
                strategy_mode=config["strategy_mode"],
            )
            comparison_results = compare_weighting_methods(
                signals_equal=signals_equal,
                signals_invol=signals_invol,
                returns_monthly=returns_monthly,
                transaction_cost=config["transaction_cost"],
                initial_capital=config["initial_capital"],
                safe_asset=safe_asset,
            )

    # Store in session state
    st.session_state.results = results
    st.session_state.comparison_results = comparison_results
    st.session_state.prices_monthly = prices_monthly
    st.session_state.returns_monthly = returns_monthly
    st.session_state.returns_daily = returns_daily
    st.session_state.signals_df = signals_df
    st.session_state.data_loaded = True


# Auto-load on first visit
if not st.session_state.auto_loaded:
    run_full_backtest(st.session_state.config)
    st.session_state.auto_loaded = True

# Manual run
if run_clicked:
    run_full_backtest(
        st.session_state.config,
        uploaded_file=uploaded_file if uploaded_file else None
    )

# ==================================================
# MAIN CONTENT — only render if data loaded
# ==================================================

if st.session_state.data_loaded and st.session_state.results:
    results = st.session_state.results
    config = st.session_state.config
    signals_df = st.session_state.signals_df
    prices_monthly = st.session_state.prices_monthly
    returns_monthly = st.session_state.returns_monthly
    universe_config = ETF_UNIVERSES[config["strategy_mode"]]
    risk_assets = universe_config["risk_assets"]
    safe_asset = config["safe_asset"]

    # ------------------------------------------------
    # TABS
    # ------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Dashboard",
        "📈 Backtest",
        "🏦 Portfolio Tracker",
        "📋 Signal Table",
        "📥 Export",
    ])

    # ================================================
    # TAB 1 — DASHBOARD
    # ================================================
    with tab1:

        # Current signal
        latest_signal = signals_df.iloc[-1]
        latest_weights = latest_signal["weights"]
        latest_scores = latest_signal["scores"]
        regime_on = latest_signal["regime"]

        col_regime, col_rebal = st.columns([1, 1])
        with col_regime:
            st.plotly_chart(
                plot_regime_indicator(regime_on),
                use_container_width=True,
            )
        with col_rebal:
            st.markdown(
                f"<div class='kpi-card'>"
                f"<div class='kpi-label'>Last Rebalance</div>"
                f"<div class='kpi-value'>{get_last_rebalance_date()}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                f"<div class='kpi-card'>"
                f"<div class='kpi-label'>Next Rebalance</div>"
                f"<div class='kpi-value'>{get_next_rebalance_date()}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # Current signal box
        holdings = latest_signal["holdings"]
        if isinstance(holdings, list):
            is_cash = all(h == safe_asset for h in holdings)
        else:
            is_cash = True

        box_class = "signal-box-cash" if is_cash else "signal-box"
        if isinstance(latest_weights, dict):
            holdings_str = ", ".join([
                f"{t} ({w:.0%})"
                for t, w in latest_weights.items()
            ])
        else:
            holdings_str = safe_asset

        st.markdown(
            f"<div class='{box_class}'>"
            f"<strong>📌 Next Month Signal:</strong> {holdings_str}<br>"
            f"<small>{latest_signal['notes']}</small>"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("---")

        # Momentum scores chart
        st.plotly_chart(
            plot_momentum_scores(
                scores=latest_scores if isinstance(latest_scores, dict) else {},
                selected=holdings if isinstance(holdings, list) else [],
                safe_asset=safe_asset,
                cash_proxy=config["cash_proxy"],
            ),
            use_container_width=True,
        )

        st.markdown("---")

        # KPI summary row
        metrics = results.get("metrics", {})
        kpi_cols = st.columns(4)
        kpi_items = [
            ("CAGR", metrics.get("CAGR"), "{:.2%}", "neutral"),
            ("Sharpe Ratio", metrics.get("Sharpe Ratio"), "{:.2f}", "neutral"),
            ("Max Drawdown", metrics.get("Max Drawdown"), "{:.2%}", "negative"),
            ("Win Rate", metrics.get("Monthly Win Rate"), "{:.1%}", "neutral"),
        ]

        for i, (label, val, fmt, color) in enumerate(kpi_items):
            with kpi_cols[i]:
                formatted = fmt.format(val) if val is not None and not pd.isna(val) else "N/A"
                st.markdown(
                    f"<div class='kpi-card'>"
                    f"<div class='kpi-label'>{label}</div>"
                    f"<div class='kpi-value kpi-{color}'>{formatted}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # ================================================
    # TAB 2 — BACKTEST
    # ================================================
    with tab2:

        # Equity curve
        real_curve = None
        if config.get("show_real_returns"):
            try:
                real_curve = adjust_for_inflation(results["equity_curve"])
            except Exception:
                real_curve = None

        chart_tabs = st.tabs([
            "Equity Curve",
            "Drawdown",
            "Allocation",
            "Rolling Returns",
            "Weighting Comparison",
        ])

        with chart_tabs[0]:
            st.plotly_chart(
                plot_equity_curve(
                    equity_curve=results["equity_curve"],
                    benchmark_results=results.get("benchmark_results", {}),
                    real_curve=real_curve,
                    initial_capital=config["initial_capital"],
                    show_real=config.get("show_real_returns", False),
                ),
                use_container_width=True,
            )

        with chart_tabs[1]:
            st.plotly_chart(
                plot_drawdown(
                    drawdown_series=results["drawdown_series"],
                    benchmark_results=results.get("benchmark_results", {}),
                ),
                use_container_width=True,
            )

        with chart_tabs[2]:
            st.plotly_chart(
                plot_allocation_history(
                    alloc_history=results["alloc_history"],
                ),
                use_container_width=True,
            )

        with chart_tabs[3]:
            st.plotly_chart(
                plot_rolling_returns(
                    rolling_strategy=results["rolling_12m"],
                    benchmark_results=results.get("benchmark_results", {}),
                    returns_monthly=returns_monthly,
                ),
                use_container_width=True,
            )

        with chart_tabs[4]:
            if st.session_state.comparison_results:
                comp = st.session_state.comparison_results
                st.plotly_chart(
                    plot_weighting_comparison(
                        equal_wt_curve=comp["Equal Weight"]["equity_curve"],
                        invol_curve=comp["Inverse Volatility"]["equity_curve"],
                    ),
                    use_container_width=True,
                )
                st.plotly_chart(
                    plot_metrics_comparison(
                        strategy_metrics=results.get("metrics", {}),
                        benchmark_results=results.get("benchmark_results", {}),
                        comparison_results=comp,
                    ),
                    use_container_width=True,
                )
            else:
                st.info(
                    "Enable 'Run Weighting Comparison' in Advanced Options "
                    "and re-run the backtest to see this chart."
                )

        # Full metrics table
        st.markdown("### Performance Metrics")
        st.plotly_chart(
            plot_metrics_comparison(
                strategy_metrics=results.get("metrics", {}),
                benchmark_results=results.get("benchmark_results", {}),
            ),
            use_container_width=True,
        )

    # ================================================
    # TAB 3 — PORTFOLIO TRACKER
    # ================================================
    with tab3:
        st.markdown("### Portfolio Tracker")
        st.caption(
            "Log your actual positions and track P&L vs strategy signals."
        )

        # Initialize portfolio if not exists
        if st.session_state.portfolio is None:
            st.session_state.portfolio = Portfolio(
                initial_capital=config["initial_capital"],
                alert_threshold=DEFAULTS["alert_threshold"],
                exit_threshold=DEFAULTS["exit_threshold"],
                safe_asset=safe_asset,
            )

        portfolio = st.session_state.portfolio

        # Position sizer
        st.markdown("#### Recommended Position Sizes")
        st.caption(
            "Based on current strategy signal and your initial capital."
        )

        if isinstance(latest_weights, dict):
            # Get current prices
            try:
                import yfinance as yf
                tickers_needed = list(latest_weights.keys())
                price_data = yf.download(
                    tickers_needed,
                    period="5d",
                    auto_adjust=True,
                    progress=False,
                )
                if len(tickers_needed) == 1:
                    current_prices = {
                        tickers_needed[0]: float(
                            price_data["Close"].iloc[-1]
                        )
                    }
                else:
                    current_prices = {
                        t: float(price_data["Close"][t].iloc[-1])
                        for t in tickers_needed
                        if t in price_data["Close"].columns
                    }
            except Exception:
                current_prices = {}

            position_sizes = compute_position_sizes(
                total_capital=config["initial_capital"],
                weights=latest_weights,
                current_prices=current_prices,
            )

            if not position_sizes.empty:
                st.dataframe(
                    position_sizes,
                    use_container_width=True,
                    hide_index=True,
                )

        st.markdown("---")

        # Manual position entry
        st.markdown("#### Log a Position")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            pos_ticker = st.text_input(
                "Ticker", value="SPY"
            ).upper()
        with col2:
            pos_entry_date = st.date_input(
                "Entry Date", value=date.today()
            )
        with col3:
            pos_entry_price = st.number_input(
                "Entry Price ($)", min_value=0.01, value=100.0
            )
        with col4:
            pos_weight = st.number_input(
                "Weight (%)", min_value=0.0, max_value=100.0, value=33.0
            ) / 100

        if st.button("Add Position"):
            try:
                portfolio.add_position(
                    ticker=pos_ticker,
                    entry_date=str(pos_entry_date),
                    entry_price=pos_entry_price,
                    weight=pos_weight,
                )
                st.success(f"Position added: {pos_ticker}")
            except Exception as e:
                st.error(f"Failed to add position: {e}")

        st.markdown("---")

        # Open positions
        if portfolio.open_positions:
            st.markdown("#### Open Positions")

            # Get current prices for open positions
            try:
                open_tickers = [p.ticker for p in portfolio.open_positions]
                price_data = yf.download(
                    open_tickers, period="5d",
                    auto_adjust=True, progress=False
                )
                if len(open_tickers) == 1:
                    current_prices = {
                        open_tickers[0]: float(
                            price_data["Close"].iloc[-1]
                        )
                    }
                else:
                    current_prices = {
                        t: float(price_data["Close"][t].iloc[-1])
                        for t in open_tickers
                        if t in price_data["Close"].columns
                    }
            except Exception:
                current_prices = {
                    p.ticker: p.entry_price
                    for p in portfolio.open_positions
                }

            # Alerts
            alerts = portfolio.check_alerts(current_prices)
            for alert in alerts:
                box_class = (
                    "alert-exit" if alert["level"] == "exit"
                    else "alert-warning"
                )
                icon = "🔴" if alert["level"] == "exit" else "🟡"
                st.markdown(
                    f"<div class='{box_class}'>"
                    f"{icon} {alert['message']}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            # Signal alignment
            if isinstance(latest_weights, dict):
                issues = portfolio.check_signal_alignment(latest_weights)
                for issue in issues:
                    st.markdown(
                        f"<div class='alert-warning'>"
                        f"⚠️ {issue['message']}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            # Positions table
            positions_df = portfolio.get_positions_df(current_prices)
            if not positions_df.empty:
                st.dataframe(
                    positions_df,
                    use_container_width=True,
                    hide_index=True,
                )

            # Close position
            st.markdown("#### Close a Position")
            col1, col2, col3 = st.columns(3)
            with col1:
                close_ticker = st.selectbox(
                    "Ticker to Close",
                    options=[p.ticker for p in portfolio.open_positions],
                )
            with col2:
                close_price = st.number_input(
                    "Exit Price ($)",
                    min_value=0.01,
                    value=current_prices.get(close_ticker, 100.0),
                )
            with col3:
                close_date = st.date_input(
                    "Exit Date", value=date.today()
                )

            if st.button("Close Position"):
                try:
                    portfolio.close_position(
                        ticker=close_ticker,
                        exit_date=str(close_date),
                        exit_price=close_price,
                    )
                    st.success(f"Position closed: {close_ticker}")
                except Exception as e:
                    st.error(f"Failed to close position: {e}")

        else:
            st.info(
                "No open positions. Use the form above to log your holdings."
            )

        # Closed positions
        if portfolio.closed_positions:
            st.markdown("#### Closed Positions")
            closed_df = portfolio.get_closed_positions_df()
            st.dataframe(
                closed_df,
                use_container_width=True,
                hide_index=True,
            )

    # ================================================
    # TAB 4 — SIGNAL TABLE
    # ================================================
    with tab4:
        st.markdown("### Monthly Signal Table")

        # Flatten signals for display
        signal_records = []
        for date_idx, row in signals_df.iterrows():
            scores = row.get("scores", {})
            weights = row.get("weights", {})
            passed = row.get("passed_filter", {})
            holdings = row.get("holdings", [])

            if isinstance(scores, dict):
                for ticker, score in scores.items():
                    signal_records.append({
                        "Date": date_idx.strftime("%Y-%m"),
                        "Ticker": ticker,
                        "Label": ETF_LABELS.get(ticker, ""),
                        "Momentum Score": (
                            f"{score:.2%}"
                            if not pd.isna(score) else "N/A"
                        ),
                        "Passed Filter": (
                            "✅" if passed.get(ticker, False) else "❌"
                        ),
                        "Final Weight": (
                            f"{weights.get(ticker, 0):.1%}"
                            if ticker in (holdings or []) else "—"
                        ),
                        "Regime": "🟢 On" if row.get("regime") else "🔴 Off",
                        "Traded": "✅" if row.get("traded", False) else "",
                    })

        signal_table = pd.DataFrame(signal_records)
        if not signal_table.empty:
            st.dataframe(
                signal_table.sort_values(
                    "Date", ascending=False
                ),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("---")
        st.markdown("### Trade Log")
        trade_log = results.get("trade_log", pd.DataFrame())
        if not trade_log.empty:
            st.dataframe(
                trade_log,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No trades recorded in this backtest period.")

    # ================================================
    # TAB 5 — EXPORT
    # ================================================
    with tab5:
        st.markdown("### Export Data")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Monthly Signals")
            if not signal_table.empty:
                csv_signals = signal_table.to_csv(index=False)
                st.download_button(
                    label="📥 Download Signal Table (CSV)",
                    data=csv_signals,
                    file_name="momentum_lab_signals.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            st.markdown("#### Trade Log")
            trade_log = results.get("trade_log", pd.DataFrame())
            if not trade_log.empty:
                csv_trades = trade_log.to_csv(index=False)
                st.download_button(
                    label="📥 Download Trade Log (CSV)",
                    data=csv_trades,
                    file_name="momentum_lab_trades.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        with col2:
            st.markdown("#### Equity Curve")
            equity_df = pd.DataFrame({
                "Date": results["equity_curve"].index,
                "Portfolio Value": results["equity_curve"].values,
                "Drawdown": results["drawdown_series"].values,
                "Monthly Return": results["portfolio_df"]["net_return"].values
                if "portfolio_df" in results else [],
            })
            csv_equity = equity_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Equity Curve (CSV)",
                data=csv_equity,
                file_name="momentum_lab_equity.csv",
                mime="text/csv",
                use_container_width=True,
            )

            st.markdown("#### Performance Metrics")
            metrics_df = pd.DataFrame([
                {"Metric": k, "Value": v}
                for k, v in results.get("metrics", {}).items()
            ])
            if not metrics_df.empty:
                csv_metrics = metrics_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Metrics (CSV)",
                    data=csv_metrics,
                    file_name="momentum_lab_metrics.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

# ==================================================
# FOOTER
# ==================================================

st.markdown(
    f"<div class='disclaimer'>"
    f"{APP['disclaimer']}"
    f"</div>",
    unsafe_allow_html=True,
)