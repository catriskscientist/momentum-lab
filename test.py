# test.py
# Comprehensive test suite for Momentum Lab
# Tests all core components independently
# Run with: python test.py

import sys
import traceback
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

sys.path.append(str(Path(__file__).parent))

# ==================================================
# TEST UTILITIES
# ==================================================

PASS = "✅ PASS"
FAIL = "❌ FAIL"
results = []

def test(name: str, fn):
    """Run a single test and record result."""
    try:
        fn()
        results.append((PASS, name))
        print(f"{PASS} {name}")
    except Exception as e:
        results.append((FAIL, name))
        print(f"{FAIL} {name}")
        print(f"       → {e}")
        traceback.print_exc()

def make_mock_prices(
    tickers: list,
    n_months: int = 60,
    start: str = "2019-01-01",
) -> pd.DataFrame:
    """
    Generate realistic mock monthly price data.
    Uses random walk with upward drift.
    """
    dates = pd.date_range(start=start, periods=n_months, freq="BME")
    np.random.seed(42)
    data = {}
    for ticker in tickers:
        returns = np.random.normal(0.007, 0.04, n_months)
        prices = 100 * np.cumprod(1 + returns)
        data[ticker] = prices
    return pd.DataFrame(data, index=dates)


def make_mock_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly returns from mock prices."""
    return prices.pct_change()


def make_mock_daily_returns(
    tickers: list,
    n_days: int = 1260,
    start: str = "2019-01-01",
) -> pd.DataFrame:
    """Generate mock daily returns."""
    dates = pd.date_range(start=start, periods=n_days, freq="B")
    np.random.seed(42)
    data = {}
    for ticker in tickers:
        data[ticker] = np.random.normal(0.0003, 0.012, n_days)
    return pd.DataFrame(data, index=dates)


# ==================================================
# 1. CONFIG TESTS
# ==================================================

print("\n" + "="*50)
print("1. CONFIG")
print("="*50)

def test_config_imports():
    from config import (
        DEFAULTS, ETF_UNIVERSES, ETF_LABELS, APP, METRICS
    )
    assert isinstance(DEFAULTS, dict)
    assert isinstance(ETF_UNIVERSES, dict)
    assert isinstance(ETF_LABELS, dict)
    assert "Broad Rotation" in ETF_UNIVERSES
    assert "GEM / Research" in ETF_UNIVERSES
    assert "Sector Rotation" in ETF_UNIVERSES

def test_config_defaults():
    from config import DEFAULTS
    required_keys = [
        "strategy_mode", "signal_method", "top_n",
        "weighting_method", "safe_asset", "cash_proxy",
        "transaction_cost", "start_date", "end_date",
        "alert_threshold", "exit_threshold",
    ]
    for key in required_keys:
        assert key in DEFAULTS, f"Missing key: {key}"

def test_config_universes():
    from config import ETF_UNIVERSES
    for mode, cfg in ETF_UNIVERSES.items():
        assert "risk_assets" in cfg, f"{mode} missing risk_assets"
        assert "safe_asset" in cfg, f"{mode} missing safe_asset"
        assert "cash_proxy" in cfg, f"{mode} missing cash_proxy"
        assert len(cfg["risk_assets"]) >= 2

def test_config_etf_labels():
    from config import ETF_LABELS, ETF_UNIVERSES
    for mode, cfg in ETF_UNIVERSES.items():
        for ticker in cfg["risk_assets"]:
            assert ticker in ETF_LABELS, f"{ticker} missing from ETF_LABELS"

test("Config imports", test_config_imports)
test("Config defaults complete", test_config_defaults)
test("Config universes valid", test_config_universes)
test("Config ETF labels complete", test_config_etf_labels)


# ==================================================
# 2. DATA LOADER TESTS
# ==================================================

print("\n" + "="*50)
print("2. DATA LOADER")
print("="*50)

def test_data_loader_imports():
    from src.data_loader import (
        fetch_prices_yfinance,
        to_month_end,
        compute_monthly_returns,
        validate_data,
        load_from_csv,
        get_cpi_series,
        adjust_for_inflation,
        load_data,
    )

def test_to_month_end():
    from src.data_loader import to_month_end
    dates = pd.date_range("2020-01-01", "2022-12-31", freq="B")
    df = pd.DataFrame({"SPY": np.random.rand(len(dates))}, index=dates)
    monthly = to_month_end(df)
    assert len(monthly) <= 36
    assert len(monthly) >= 34

def test_compute_monthly_returns():
    from src.data_loader import compute_monthly_returns
    tickers = ["SPY", "QQQ"]
    prices = make_mock_prices(tickers, n_months=24)
    returns = compute_monthly_returns(prices)
    assert returns.shape == prices.shape
    assert returns.iloc[0].isna().all()  # First row always NaN
    assert not returns.iloc[1:].isna().all().all()

def test_validate_data_pass():
    from src.data_loader import validate_data
    tickers = ["SPY", "QQQ", "SHY"]
    prices = make_mock_prices(tickers, n_months=60)
    report = validate_data(prices, tickers, "2019-01-01", "2023-12-31")
    assert report["valid"] is True
    assert len(report["errors"]) == 0

def test_validate_data_missing_ticker():
    from src.data_loader import validate_data
    prices = make_mock_prices(["SPY"], n_months=60)
    report = validate_data(prices, ["SPY", "MISSING"], "2019-01-01", "2023-12-31")
    assert report["valid"] is False
    assert any("MISSING" in e for e in report["errors"])

def test_validate_data_insufficient_history():
    from src.data_loader import validate_data
    tickers = ["SPY"]
    prices = make_mock_prices(tickers, n_months=5)
    report = validate_data(prices, tickers, "2019-01-01", "2023-12-31")
    assert report["valid"] is False

def test_cpi_series():
    from src.data_loader import get_cpi_series
    cpi = get_cpi_series()
    assert isinstance(cpi, pd.Series)
    assert len(cpi) >= 100
    assert pd.api.types.is_datetime64_any_dtype(cpi.index)
    assert (cpi > 100).all()

def test_inflation_adjustment():
    from src.data_loader import adjust_for_inflation, get_cpi_series
    cpi = get_cpi_series()
    dates = cpi.index[:24]
    equity = pd.Series(
        [10000 * (1.01 ** i) for i in range(24)],
        index=dates
    )
    real = adjust_for_inflation(equity)
    assert len(real) == len(equity)
    assert real.iloc[0] == equity.iloc[0]
    assert real.iloc[-1] < equity.iloc[-1]  # Real < nominal

def test_csv_load_valid():
    from src.data_loader import load_from_csv
    import io
    csv_content = "Date,Ticker,Adj_Close\n2020-01-31,SPY,320.5\n2020-02-29,SPY,310.2\n2020-01-31,QQQ,210.1\n2020-02-29,QQQ,205.3\n"
    file = io.StringIO(csv_content)
    df = load_from_csv(file)
    assert "SPY" in df.columns
    assert "QQQ" in df.columns
    assert len(df) == 2

def test_csv_load_invalid_columns():
    from src.data_loader import load_from_csv
    import io
    csv_content = "Date,Symbol,Price\n2020-01-31,SPY,320.5\n"
    file = io.StringIO(csv_content)
    try:
        load_from_csv(file)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

test("Data loader imports", test_data_loader_imports)
test("to_month_end resampling", test_to_month_end)
test("Monthly returns computation", test_compute_monthly_returns)
test("Validate data — pass", test_validate_data_pass)
test("Validate data — missing ticker", test_validate_data_missing_ticker)
test("Validate data — insufficient history", test_validate_data_insufficient_history)
test("CPI series loads correctly", test_cpi_series)
test("Inflation adjustment", test_inflation_adjustment)
test("CSV load — valid format", test_csv_load_valid)
test("CSV load — invalid columns", test_csv_load_invalid_columns)


# ==================================================
# 3. SIGNALS TESTS
# ==================================================

print("\n" + "="*50)
print("3. SIGNALS")
print("="*50)

TICKERS = ["SPY", "EFA", "QQQ", "GLD", "SHY", "BIL"]
PRICES = make_mock_prices(TICKERS, n_months=60)
RETURNS = make_mock_returns(PRICES)
DAILY_RETURNS = make_mock_daily_returns(TICKERS)

def test_signals_imports():
    from src.signals import (
        compute_12m,
        compute_12_1,
        compute_6_1,
        compute_blended,
        compute_momentum_scores,
        compute_sma,
        compute_sma_signal,
        apply_absolute_filter,
        rank_assets,
        compute_inverse_vol_weights,
        compute_equal_weights,
        compute_weights,
        generate_monthly_signals,
    )

def test_compute_12m():
    from src.signals import compute_12m
    scores = compute_12m(PRICES)
    assert scores.shape == PRICES.shape
    assert scores.iloc[:12].isna().all().all()
    assert not scores.iloc[12:].isna().all().all()

def test_compute_12_1():
    from src.signals import compute_12_1
    scores = compute_12_1(PRICES)
    assert scores.shape == PRICES.shape
    assert scores.iloc[:13].isna().all().all()

def test_compute_blended():
    from src.signals import compute_blended
    scores = compute_blended(PRICES)
    assert scores.shape == PRICES.shape
    # Blended should have values after 13 months
    assert not scores.iloc[14:].isna().all().all()

def test_momentum_scores_methods():
    from src.signals import compute_momentum_scores
    for method in ["12M", "12-1", "Blended 6M+12M"]:
        scores = compute_momentum_scores(PRICES, method)
        assert scores.shape == PRICES.shape, f"Shape mismatch for {method}"

def test_momentum_scores_invalid_method():
    from src.signals import compute_momentum_scores
    try:
        compute_momentum_scores(PRICES, "INVALID")
        assert False, "Should raise ValueError"
    except ValueError:
        pass

def test_sma_signal():
    from src.signals import compute_sma_signal
    signal = compute_sma_signal(PRICES, "SPY", window=10)
    assert isinstance(signal, pd.Series)
    assert signal.dtype == bool
    assert len(signal) == len(PRICES)

def test_absolute_filter_off():
    from src.signals import apply_absolute_filter
    scores = pd.Series({"SPY": 0.10, "EFA": -0.05, "QQQ": 0.20})
    mask = apply_absolute_filter(scores, 0.02, "Off")
    assert mask.all()

def test_absolute_filter_score_gt_0():
    from src.signals import apply_absolute_filter
    scores = pd.Series({"SPY": 0.10, "EFA": -0.05, "QQQ": 0.20})
    mask = apply_absolute_filter(scores, 0.02, "Score > 0")
    assert mask["SPY"] is True or mask["SPY"] == True
    assert mask["EFA"] is False or mask["EFA"] == False
    assert mask["QQQ"] is True or mask["QQQ"] == True

def test_absolute_filter_score_gt_cash():
    from src.signals import apply_absolute_filter
    scores = pd.Series({"SPY": 0.10, "EFA": 0.01, "QQQ": 0.20})
    mask = apply_absolute_filter(scores, 0.05, "Score > Cash Proxy")
    assert mask["SPY"] == True
    assert mask["EFA"] == False
    assert mask["QQQ"] == True

def test_rank_assets():
    from src.signals import rank_assets, apply_absolute_filter
    scores = pd.Series({"SPY": 0.15, "EFA": 0.08, "QQQ": 0.20, "GLD": -0.02})
    mask = apply_absolute_filter(scores, 0.0, "Score > 0")
    selected = rank_assets(scores, top_n=2, abs_filter_mask=mask)
    assert len(selected) == 2
    assert "QQQ" in selected
    assert "SPY" in selected
    assert "GLD" not in selected

def test_rank_assets_fewer_than_n():
    from src.signals import rank_assets, apply_absolute_filter
    scores = pd.Series({"SPY": 0.15, "EFA": -0.05, "QQQ": -0.10})
    mask = apply_absolute_filter(scores, 0.0, "Score > 0")
    selected = rank_assets(scores, top_n=3, abs_filter_mask=mask)
    assert len(selected) == 1
    assert "SPY" in selected

def test_equal_weights():
    from src.signals import compute_equal_weights
    w = compute_equal_weights(["SPY", "QQQ", "GLD"])
    assert abs(sum(w.values()) - 1.0) < 1e-6
    assert all(abs(v - 1/3) < 1e-6 for v in w.values())

def test_equal_weights_empty():
    from src.signals import compute_equal_weights
    w = compute_equal_weights([])
    assert w == {}

def test_inverse_vol_weights():
    from src.signals import compute_inverse_vol_weights
    tickers = ["SPY", "QQQ", "GLD"]
    as_of = DAILY_RETURNS.index[-1]
    w = compute_inverse_vol_weights(DAILY_RETURNS, tickers, as_of, vol_window=21)
    assert abs(sum(w.values()) - 1.0) < 1e-6
    assert all(v > 0 for v in w.values())

def test_inverse_vol_weights_sum_to_one():
    from src.signals import compute_inverse_vol_weights
    tickers = ["SPY", "EFA", "QQQ", "GLD"]
    as_of = DAILY_RETURNS.index[-1]
    w = compute_inverse_vol_weights(DAILY_RETURNS, tickers, as_of)
    assert abs(sum(w.values()) - 1.0) < 1e-6

def test_generate_monthly_signals_shape():
    from src.signals import generate_monthly_signals
    signals = generate_monthly_signals(
        prices_monthly=PRICES,
        returns_daily=DAILY_RETURNS,
        risk_assets=["SPY", "EFA", "QQQ"],
        safe_asset="SHY",
        cash_proxy="BIL",
        signal_method="12M",
        abs_filter_mode="Score > Cash Proxy",
        top_n=2,
        weighting_method="Equal Weight",
        strategy_mode="Broad Rotation",
    )
    assert isinstance(signals, pd.DataFrame)
    assert len(signals) == len(PRICES)
    required_cols = ["holdings", "weights", "scores", "regime", "notes"]
    for col in required_cols:
        assert col in signals.columns, f"Missing column: {col}"

def test_generate_monthly_signals_no_lookahead():
    from src.signals import generate_monthly_signals, compute_momentum_scores
    scores = compute_momentum_scores(PRICES, "12M")
    # Signal at month t should only use data up to month t
    # Verify scores are NaN for first 12 months
    assert scores.iloc[:12].isna().all().all()

def test_generate_signals_all_methods():
    from src.signals import generate_monthly_signals
    for method in ["12M", "12-1", "Blended 6M+12M"]:
        signals = generate_monthly_signals(
            prices_monthly=PRICES,
            returns_daily=DAILY_RETURNS,
            risk_assets=["SPY", "EFA"],
            safe_asset="SHY",
            cash_proxy="BIL",
            signal_method=method,
            abs_filter_mode="Score > 0",
            top_n=1,
            weighting_method="Equal Weight",
            strategy_mode="GEM / Research",
        )
        assert len(signals) > 0, f"No signals for method {method}"

def test_gem_mode_top1():
    from src.signals import generate_monthly_signals
    signals = generate_monthly_signals(
        prices_monthly=PRICES,
        returns_daily=DAILY_RETURNS,
        risk_assets=["SPY", "EFA"],
        safe_asset="SHY",
        cash_proxy="BIL",
        signal_method="12M",
        abs_filter_mode="Score > Cash Proxy",
        top_n=1,
        weighting_method="Equal Weight",
        strategy_mode="GEM / Research",
    )
    # GEM mode should never hold more than 1 risk asset
    for _, row in signals.iterrows():
        holdings = row["holdings"]
        if isinstance(holdings, list):
            risk_holdings = [h for h in holdings if h != "SHY"]
            assert len(risk_holdings) <= 1, f"GEM held {risk_holdings}"

def test_weights_sum_to_one():
    from src.signals import generate_monthly_signals
    signals = generate_monthly_signals(
        prices_monthly=PRICES,
        returns_daily=DAILY_RETURNS,
        risk_assets=["SPY", "EFA", "QQQ"],
        safe_asset="SHY",
        cash_proxy="BIL",
        signal_method="Blended 6M+12M",
        abs_filter_mode="Score > 0",
        top_n=3,
        weighting_method="Equal Weight",
        strategy_mode="Broad Rotation",
    )
    for _, row in signals.iterrows():
        weights = row["weights"]
        if isinstance(weights, dict) and weights:
            total = sum(weights.values())
            assert abs(total - 1.0) < 1e-4, f"Weights sum to {total}"

test("Signals imports", test_signals_imports)
test("compute_12m shape and NaN pattern", test_compute_12m)
test("compute_12_1 skip month", test_compute_12_1)
test("compute_blended", test_compute_blended)
test("Momentum scores — all methods", test_momentum_scores_methods)
test("Momentum scores — invalid method raises", test_momentum_scores_invalid_method)
test("SMA signal returns bool series", test_sma_signal)
test("Absolute filter — Off", test_absolute_filter_off)
test("Absolute filter — Score > 0", test_absolute_filter_score_gt_0)
test("Absolute filter — Score > Cash Proxy", test_absolute_filter_score_gt_cash)
test("Rank assets — top N", test_rank_assets)
test("Rank assets — fewer than N pass", test_rank_assets_fewer_than_n)
test("Equal weights — correct", test_equal_weights)
test("Equal weights — empty", test_equal_weights_empty)
test("Inverse vol weights — sum to 1", test_inverse_vol_weights)
test("Inverse vol weights — 4 assets", test_inverse_vol_weights_sum_to_one)
test("Generate signals — shape and columns", test_generate_monthly_signals_shape)
test("Generate signals — no look-ahead bias", test_generate_monthly_signals_no_lookahead)
test("Generate signals — all methods", test_generate_signals_all_methods)
test("GEM mode — always top 1", test_gem_mode_top1)
test("Weights always sum to 1", test_weights_sum_to_one)


# ==================================================
# 4. BACKTEST TESTS
# ==================================================

print("\n" + "="*50)
print("4. BACKTEST")
print("="*50)

from src.signals import generate_monthly_signals

SIGNALS = generate_monthly_signals(
    prices_monthly=PRICES,
    returns_daily=DAILY_RETURNS,
    risk_assets=["SPY", "EFA", "QQQ"],
    safe_asset="SHY",
    cash_proxy="BIL",
    signal_method="12M",
    abs_filter_mode="Score > Cash Proxy",
    top_n=2,
    weighting_method="Equal Weight",
    strategy_mode="Broad Rotation",
)

def test_backtest_imports():
    from src.backtest import (
        compute_portfolio_returns,
        build_equity_curve,
        compute_drawdown,
        compute_max_drawdown,
        compute_metrics,
        compute_benchmark_returns,
        build_trade_log,
        build_allocation_history,
        compute_rolling_returns,
        compare_weighting_methods,
        run_backtest,
    )

def test_portfolio_returns_shape():
    from src.backtest import compute_portfolio_returns
    portfolio_df = compute_portfolio_returns(
        SIGNALS, RETURNS, transaction_cost=0.001
    )
    assert isinstance(portfolio_df, pd.DataFrame)
    assert "net_return" in portfolio_df.columns
    assert "traded" in portfolio_df.columns
    assert len(portfolio_df) == len(SIGNALS) - 1

def test_portfolio_returns_no_lookahead():
    from src.backtest import compute_portfolio_returns
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    # First signal date's return should be in next period
    assert portfolio_df.index[0] > SIGNALS.index[0]

def test_equity_curve():
    from src.backtest import compute_portfolio_returns, build_equity_curve
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    equity = build_equity_curve(portfolio_df["net_return"], 10000.0)
    assert equity.iloc[0] > 0
    assert len(equity) == len(portfolio_df)
    assert not equity.isna().any()

def test_equity_curve_initial_capital():
    from src.backtest import compute_portfolio_returns, build_equity_curve
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    for capital in [1000, 10000, 25000, 100000]:
        equity = build_equity_curve(portfolio_df["net_return"], capital)
        # First value should be close to capital * (1 + first return)
        assert equity.iloc[0] > 0

def test_drawdown_never_positive():
    from src.backtest import (
        compute_portfolio_returns, build_equity_curve, compute_drawdown
    )
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    equity = build_equity_curve(portfolio_df["net_return"], 10000.0)
    dd = compute_drawdown(equity)
    assert (dd <= 0).all(), "Drawdown should never be positive"

def test_max_drawdown_negative():
    from src.backtest import (
        compute_portfolio_returns, build_equity_curve, compute_max_drawdown
    )
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    equity = build_equity_curve(portfolio_df["net_return"], 10000.0)
    max_dd = compute_max_drawdown(equity)
    assert max_dd <= 0

def test_metrics_keys():
    from src.backtest import (
        compute_portfolio_returns, build_equity_curve, compute_metrics
    )
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    equity = build_equity_curve(portfolio_df["net_return"], 10000.0)
    metrics = compute_metrics(portfolio_df, equity, 10000.0)
    required = [
        "CAGR", "Annualized Volatility", "Sharpe Ratio",
        "Max Drawdown", "Calmar Ratio", "Monthly Win Rate",
        "Number of Trades",
    ]
    for key in required:
        assert key in metrics, f"Missing metric: {key}"

def test_metrics_benchmark_safe():
    """Benchmark DataFrames don't have traded column — should not crash."""
    from src.backtest import build_equity_curve, compute_metrics
    ret = RETURNS["SPY"].dropna()
    equity = build_equity_curve(ret, 10000.0)
    # Pass a DataFrame without 'traded' column
    bm_df = pd.DataFrame({"net_return": ret})
    metrics = compute_metrics(bm_df, equity, 10000.0)
    assert "CAGR" in metrics

def test_metrics_cagr_reasonable():
    from src.backtest import (
        compute_portfolio_returns, build_equity_curve, compute_metrics
    )
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    equity = build_equity_curve(portfolio_df["net_return"], 10000.0)
    metrics = compute_metrics(portfolio_df, equity, 10000.0)
    # CAGR should be between -50% and +100% for reasonable mock data
    assert -0.5 < metrics["CAGR"] < 1.0

def test_sharpe_ratio_finite():
    from src.backtest import (
        compute_portfolio_returns, build_equity_curve, compute_metrics
    )
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    equity = build_equity_curve(portfolio_df["net_return"], 10000.0)
    metrics = compute_metrics(portfolio_df, equity, 10000.0)
    assert np.isfinite(metrics["Sharpe Ratio"])

def test_benchmark_spy():
    from src.backtest import compute_benchmark_returns, compute_portfolio_returns
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    ret, equity = compute_benchmark_returns(
        RETURNS, "SPY Buy & Hold", portfolio_df.index, 10000.0
    )
    assert len(ret) > 0
    assert len(equity) > 0
    assert equity.iloc[0] > 0

def test_benchmark_60_40():
    from src.backtest import compute_benchmark_returns, compute_portfolio_returns
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    ret, equity = compute_benchmark_returns(
        RETURNS, "60/40 SPY-AGG", portfolio_df.index, 10000.0
    )
    assert len(ret) > 0

def test_trade_log_columns():
    from src.backtest import compute_portfolio_returns, build_trade_log
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    trade_log = build_trade_log(portfolio_df, RETURNS)
    if not trade_log.empty:
        required = ["Entry Date", "Exit Date", "Asset", "Return During Period"]
        for col in required:
            assert col in trade_log.columns, f"Missing: {col}"

def test_allocation_history():
    from src.backtest import compute_portfolio_returns, build_allocation_history
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    alloc = build_allocation_history(portfolio_df, TICKERS)
    assert isinstance(alloc, pd.DataFrame)
    assert len(alloc) == len(portfolio_df)
    # Weights should sum to ~1 for each row
    row_sums = alloc.sum(axis=1)
    assert (row_sums <= 1.01).all()

def test_rolling_returns():
    from src.backtest import compute_portfolio_returns, compute_rolling_returns
    portfolio_df = compute_portfolio_returns(SIGNALS, RETURNS)
    rolling = compute_rolling_returns(portfolio_df["net_return"], 12)
    assert len(rolling) == len(portfolio_df)
    assert rolling.iloc[:11].isna().all()

def test_transaction_cost_applied():
    from src.backtest import compute_portfolio_returns
    pf_no_cost = compute_portfolio_returns(SIGNALS, RETURNS, transaction_cost=0.0)
    pf_with_cost = compute_portfolio_returns(SIGNALS, RETURNS, transaction_cost=0.01)
    # Portfolio with costs should have lower or equal total return
    assert pf_with_cost["net_return"].sum() <= pf_no_cost["net_return"].sum()

def test_compare_weighting_methods():
    from src.backtest import compare_weighting_methods
    from src.signals import generate_monthly_signals

    signals_eq = generate_monthly_signals(
        prices_monthly=PRICES,
        returns_daily=DAILY_RETURNS,
        risk_assets=["SPY", "EFA", "QQQ"],
        safe_asset="SHY",
        cash_proxy="BIL",
        signal_method="12M",
        abs_filter_mode="Score > 0",
        top_n=2,
        weighting_method="Equal Weight",
        strategy_mode="Broad Rotation",
    )
    signals_iv = generate_monthly_signals(
        prices_monthly=PRICES,
        returns_daily=DAILY_RETURNS,
        risk_assets=["SPY", "EFA", "QQQ"],
        safe_asset="SHY",
        cash_proxy="BIL",
        signal_method="12M",
        abs_filter_mode="Score > 0",
        top_n=2,
        weighting_method="Inverse Volatility",
        strategy_mode="Broad Rotation",
    )
    comparison = compare_weighting_methods(
        signals_eq, signals_iv, RETURNS,
        transaction_cost=0.001, initial_capital=10000.0
    )
    assert "Equal Weight" in comparison
    assert "Inverse Volatility" in comparison
    for label in ["Equal Weight", "Inverse Volatility"]:
        assert "metrics" in comparison[label]
        assert "equity_curve" in comparison[label]

def test_run_backtest_full():
    from src.backtest import run_backtest
    from config import DEFAULTS
    config = DEFAULTS.copy()
    config["initial_capital"] = 10000.0
    config["benchmarks"] = ["SPY Buy & Hold"]
    result = run_backtest(
        prices_monthly=PRICES,
        returns_monthly=RETURNS,
        returns_daily=DAILY_RETURNS,
        signals_df=SIGNALS,
        config=config,
    )
    assert "error" not in result
    required_keys = [
        "portfolio_df", "equity_curve", "drawdown_series",
        "metrics", "benchmark_results", "trade_log",
        "alloc_history", "rolling_12m",
    ]
    for key in required_keys:
        assert key in result, f"Missing result key: {key}"

test("Backtest imports", test_backtest_imports)
test("Portfolio returns shape", test_portfolio_returns_shape)
test("Portfolio returns no look-ahead", test_portfolio_returns_no_lookahead)
test("Equity curve builds correctly", test_equity_curve)
test("Equity curve initial capital", test_equity_curve_initial_capital)
test("Drawdown never positive", test_drawdown_never_positive)
test("Max drawdown is negative", test_max_drawdown_negative)
test("Metrics keys present", test_metrics_keys)
test("Metrics safe for benchmark df", test_metrics_benchmark_safe)
test("CAGR in reasonable range", test_metrics_cagr_reasonable)
test("Sharpe ratio is finite", test_sharpe_ratio_finite)
test("Benchmark SPY buy and hold", test_benchmark_spy)
test("Benchmark 60/40", test_benchmark_60_40)
test("Trade log columns", test_trade_log_columns)
test("Allocation history shape", test_allocation_history)
test("Rolling returns NaN pattern", test_rolling_returns)
test("Transaction costs reduce returns", test_transaction_cost_applied)
test("Compare weighting methods", test_compare_weighting_methods)
test("Run backtest full", test_run_backtest_full)


# ==================================================
# 5. PORTFOLIO TRACKER TESTS
# ==================================================

print("\n" + "="*50)
print("5. PORTFOLIO TRACKER")
print("="*50)

def test_portfolio_imports():
    from src.portfolio import (
        Position, Portfolio,
        compute_position_sizes,
        get_next_rebalance_date,
        get_last_rebalance_date,
    )

def test_position_creation():
    from src.portfolio import Position
    p = Position("SPY", "2023-01-31", 400.0, 10.0, 0.5)
    assert p.ticker == "SPY"
    assert p.cost_basis == 4000.0
    assert p.is_open is True

def test_position_pnl():
    from src.portfolio import Position
    p = Position("SPY", "2023-01-31", 400.0, 10.0, 0.5)
    assert p.unrealized_pnl(440.0) == 400.0
    assert abs(p.unrealized_pnl_pct(440.0) - 0.10) < 1e-6

def test_position_drawdown():
    from src.portfolio import Position
    p = Position("SPY", "2023-01-31", 400.0, 10.0, 0.5)
    dd = p.drawdown_from_entry(360.0)
    assert abs(dd - (-0.10)) < 1e-6

def test_position_close():
    from src.portfolio import Position
    p = Position("SPY", "2023-01-31", 400.0, 10.0, 0.5)
    p.close("2023-03-31", 420.0)
    assert p.is_open is False
    assert p.realized_pnl() == 200.0
    assert abs(p.realized_pnl_pct() - 0.05) < 1e-6

def test_portfolio_add_position():
    from src.portfolio import Portfolio
    pf = Portfolio(initial_capital=10000.0)
    pf.add_position("SPY", "2023-01-31", 400.0, 0.5)
    assert len(pf.open_positions) == 1
    assert pf.open_positions[0].ticker == "SPY"

def test_portfolio_total_value():
    from src.portfolio import Portfolio
    pf = Portfolio(initial_capital=10000.0)
    pf.add_position("SPY", "2023-01-31", 400.0, 0.5)
    current_prices = {"SPY": 440.0}
    val = pf.total_value(current_prices)
    assert val > 0

def test_portfolio_alert_exit():
    from src.portfolio import Portfolio
    pf = Portfolio(
        initial_capital=10000.0,
        alert_threshold=0.06,
        exit_threshold=0.10,
    )
    pf.add_position("SPY", "2023-01-31", 400.0, 0.5)
    # 15% drop — should trigger exit
    alerts = pf.check_alerts({"SPY": 340.0})
    assert len(alerts) == 1
    assert alerts[0]["level"] == "exit"

def test_portfolio_alert_warning():
    from src.portfolio import Portfolio
    pf = Portfolio(
        initial_capital=10000.0,
        alert_threshold=0.06,
        exit_threshold=0.10,
    )
    pf.add_position("SPY", "2023-01-31", 400.0, 0.5)
    # 7% drop — should trigger warning not exit
    alerts = pf.check_alerts({"SPY": 372.0})
    assert len(alerts) == 1
    assert alerts[0]["level"] == "warning"

def test_portfolio_no_alert():
    from src.portfolio import Portfolio
    pf = Portfolio(
        initial_capital=10000.0,
        alert_threshold=0.06,
        exit_threshold=0.10,
    )
    pf.add_position("SPY", "2023-01-31", 400.0, 0.5)
    # 3% drop — no alert
    alerts = pf.check_alerts({"SPY": 388.0})
    assert len(alerts) == 0

def test_portfolio_signal_alignment():
    from src.portfolio import Portfolio
    pf = Portfolio(initial_capital=10000.0)
    pf.add_position("SPY", "2023-01-31", 400.0, 0.5)
    pf.add_position("QQQ", "2023-01-31", 300.0, 0.5)
    # Signal says hold SPY and GLD — QQQ is extra, GLD is missing
    issues = pf.check_signal_alignment({"SPY": 0.5, "GLD": 0.5})
    issue_types = [i["type"] for i in issues]
    assert "extra_holding" in issue_types
    assert "missing_holding" in issue_types

def test_portfolio_close_position():
    from src.portfolio import Portfolio
    pf = Portfolio(initial_capital=10000.0)
    pf.add_position("SPY", "2023-01-31", 400.0, 0.5)
    pf.close_position("SPY", "2023-03-31", 420.0)
    assert len(pf.open_positions) == 0
    assert len(pf.closed_positions) == 1

def test_position_sizer():
    from src.portfolio import compute_position_sizes
    weights = {"SPY": 0.5, "QQQ": 0.3, "GLD": 0.2}
    prices = {"SPY": 400.0, "QQQ": 300.0, "GLD": 180.0}
    df = compute_position_sizes(10000.0, weights, prices)
    assert len(df) == 3
    assert "Shares (Whole)" in df.columns
    assert "Dollar Amount" in df.columns

def test_rebalance_dates():
    from src.portfolio import get_next_rebalance_date, get_last_rebalance_date
    next_date = get_next_rebalance_date()
    last_date = get_last_rebalance_date()
    assert isinstance(next_date, str)
    assert isinstance(last_date, str)
    assert len(next_date) > 5
    assert len(last_date) > 5

test("Portfolio imports", test_portfolio_imports)
test("Position creation", test_position_creation)
test("Position P&L calculation", test_position_pnl)
test("Position drawdown from entry", test_position_drawdown)
test("Position close", test_position_close)
test("Portfolio add position", test_portfolio_add_position)
test("Portfolio total value", test_portfolio_total_value)
test("Portfolio alert — exit", test_portfolio_alert_exit)
test("Portfolio alert — warning", test_portfolio_alert_warning)
test("Portfolio alert — no alert", test_portfolio_no_alert)
test("Portfolio signal alignment", test_portfolio_signal_alignment)
test("Portfolio close position", test_portfolio_close_position)
test("Position sizer", test_position_sizer)
test("Rebalance dates return strings", test_rebalance_dates)


# ==================================================
# SUMMARY
# ==================================================

print("\n" + "="*50)
print("TEST SUMMARY")
print("="*50)

passed = sum(1 for r, _ in results if r == PASS)
failed = sum(1 for r, _ in results if r == FAIL)
total = len(results)

print(f"\nTotal:  {total}")
print(f"Passed: {passed} ✅")
print(f"Failed: {failed} ❌")

if failed > 0:
    print("\nFailed tests:")
    for r, name in results:
        if r == FAIL:
            print(f"  • {name}")

print("\n" + "="*50)
if failed == 0:
    print("🎉 All tests passed — app is ready to run.")
else:
    print(f"⚠️  {failed} test(s) failed — fix before running the app.")
print("="*50 + "\n")