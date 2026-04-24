# src/backtest.py
# Backtest engine for Momentum Lab
# Takes monthly signals and computes portfolio performance
# Handles:
#   - Portfolio returns calculation
#   - Transaction cost application
#   - Performance metrics
#   - Benchmark comparison
#   - Trade log generation
#   - Drawdown analysis

import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import DEFAULTS

# ==================================================
# PORTFOLIO RETURNS ENGINE
# ==================================================

def compute_portfolio_returns(
    signals_df: pd.DataFrame,
    returns_monthly: pd.DataFrame,
    transaction_cost: float = 0.001,
    safe_asset: str = "SHY",
) -> pd.DataFrame:
    """
    Compute monthly portfolio returns from signal table.
    Signal at month t → portfolio held during month t+1.
    """
    records = []
    prev_holdings = {}

    signal_dates = signals_df.index.tolist()

    for i, signal_date in enumerate(signal_dates):
        if i + 1 >= len(signal_dates):
            break

        hold_date = signal_dates[i + 1]

        weights = signals_df.loc[signal_date, "weights"]
        if not isinstance(weights, dict):
            weights = {safe_asset: 1.0}

        # Gross portfolio return
        gross_return = 0.0
        for ticker, weight in weights.items():
            if ticker in returns_monthly.columns:
                ret = returns_monthly.loc[hold_date, ticker]
                if pd.isna(ret):
                    ret = 0.0
                gross_return += weight * ret

        # Transaction costs — only when holdings change
        current_tickers = set(weights.keys())
        prev_tickers = set(prev_holdings.keys())
        traded = current_tickers != prev_tickers

        cost = 0.0
        if traded:
            changed = current_tickers.symmetric_difference(prev_tickers)
            for ticker in changed:
                new_w = weights.get(ticker, 0.0)
                old_w = prev_holdings.get(ticker, 0.0)
                turnover = abs(new_w - old_w)
                cost += turnover * transaction_cost

        net_return = gross_return - cost

        records.append({
            "date": hold_date,
            "portfolio_return": gross_return,
            "transaction_cost": cost,
            "net_return": net_return,
            "holdings": list(weights.keys()),
            "weights": weights,
            "traded": traded,
            "notes": signals_df.loc[signal_date, "notes"],
            "regime": signals_df.loc[signal_date, "regime"],
        })

        prev_holdings = weights.copy()

    portfolio_df = pd.DataFrame(records).set_index("date")
    return portfolio_df


# ==================================================
# EQUITY CURVE BUILDER
# ==================================================

def build_equity_curve(
    returns_series: pd.Series,
    initial_capital: float = 10000.0
) -> pd.Series:
    """
    Build cumulative equity curve from returns series.
    """
    cumulative = (1 + returns_series).cumprod()
    return initial_capital * cumulative


# ==================================================
# DRAWDOWN CALCULATOR
# ==================================================

def compute_drawdown(equity_curve: pd.Series) -> pd.Series:
    """
    Compute drawdown series from equity curve.
    Drawdown = (current value - peak value) / peak value
    """
    rolling_max = equity_curve.cummax()
    drawdown = (equity_curve - rolling_max) / rolling_max
    return drawdown


def compute_max_drawdown(equity_curve: pd.Series) -> float:
    """Return the maximum drawdown (most negative value)."""
    return compute_drawdown(equity_curve).min()

def compute_metrics(
    portfolio_df: pd.DataFrame,
    equity_curve: pd.Series,
    initial_capital: float = 10000.0,
    risk_free_rate: float = 0.02,
) -> dict:
    """
    Compute full set of performance metrics.
    """
    returns = portfolio_df["net_return"].dropna()

    if len(returns) < 2:
        return {}

    # CAGR
    n_years = len(returns) / 12
    final_value = equity_curve.iloc[-1]
    cagr = (final_value / initial_capital) ** (1 / n_years) - 1

    # Annualized volatility
    ann_vol = returns.std() * np.sqrt(12)

    # Sharpe ratio
    monthly_rf = (1 + risk_free_rate) ** (1 / 12) - 1
    excess_returns = returns - monthly_rf
    sharpe = (excess_returns.mean() / returns.std()) * np.sqrt(12)

    # Max drawdown
    max_dd = compute_max_drawdown(equity_curve)

    # Calmar ratio
    calmar = cagr / abs(max_dd) if max_dd != 0 else np.nan

    # Monthly win rate
    win_rate = (returns > 0).mean()

    # Number of trades — safe for benchmark DataFrames without traded column
    n_trades = (
        int(portfolio_df["traded"].sum())
        if "traded" in portfolio_df.columns
        else 0
    )

    # Sortino ratio
    downside = returns[returns < monthly_rf]
    downside_std = downside.std() * np.sqrt(12)
    sortino = (
        (returns.mean() - monthly_rf) * 12 / downside_std
        if downside_std > 0 else np.nan
    )

    # Best / worst months
    best_month = returns.max()
    worst_month = returns.min()

    # Longest drawdown duration
    dd_series = compute_drawdown(equity_curve)
    in_drawdown = dd_series < 0
    max_dd_duration = 0
    current_duration = 0
    for val in in_drawdown:
        if val:
            current_duration += 1
            max_dd_duration = max(max_dd_duration, current_duration)
        else:
            current_duration = 0

    return {
        "CAGR": cagr,
        "Annualized Volatility": ann_vol,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Max Drawdown": max_dd,
        "Calmar Ratio": calmar,
        "Monthly Win Rate": win_rate,
        "Number of Trades": n_trades,
        "Best Month": best_month,
        "Worst Month": worst_month,
        "Max Drawdown Duration (months)": max_dd_duration,
    }

# ==================================================
# BENCHMARK ENGINE
# ==================================================

def compute_benchmark_returns(
    returns_monthly: pd.DataFrame,
    benchmark: str,
    dates: pd.DatetimeIndex,
    initial_capital: float = 10000.0,
) -> tuple[pd.Series, pd.Series]:
    """
    Compute benchmark equity curve and returns.
    """
    returns_in_range = returns_monthly.loc[
        returns_monthly.index.isin(dates)
    ]

    if benchmark == "SPY Buy & Hold":
        if "SPY" not in returns_in_range.columns:
            return pd.Series(dtype=float), pd.Series(dtype=float)
        ret = returns_in_range["SPY"].dropna()

    elif benchmark == "60/40 SPY-AGG":
        if "SPY" not in returns_in_range.columns:
            return pd.Series(dtype=float), pd.Series(dtype=float)
        spy = returns_in_range["SPY"].fillna(0)
        agg = returns_in_range.get(
            "AGG", pd.Series(0, index=returns_in_range.index)
        ).fillna(0)
        ret = 0.6 * spy + 0.4 * agg

    elif benchmark == "Equal Weight Universe":
        risk_cols = [
            c for c in returns_in_range.columns
            if c not in ["SHY", "BIL", "AGG", "TLT"]
        ]
        if not risk_cols:
            return pd.Series(dtype=float), pd.Series(dtype=float)
        ret = returns_in_range[risk_cols].mean(axis=1).fillna(0)

    else:
        if benchmark not in returns_in_range.columns:
            return pd.Series(dtype=float), pd.Series(dtype=float)
        ret = returns_in_range[benchmark].dropna()

    equity = build_equity_curve(ret, initial_capital)
    return ret, equity


# ==================================================
# TRADE LOG BUILDER
# ==================================================

def build_trade_log(
    portfolio_df: pd.DataFrame,
    returns_monthly: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a detailed trade log from portfolio returns.
    """
    records = []
    dates = portfolio_df.index.tolist()

    entry_dates = {}
    holding_returns = {}

    for i, date in enumerate(dates):
        row = portfolio_df.loc[date]
        weights = row["weights"] if isinstance(row["weights"], dict) else {}
        traded = row["traded"]

        if traded and i > 0:
            prev_date = dates[i - 1]
            prev_weights = portfolio_df.loc[prev_date, "weights"]
            if not isinstance(prev_weights, dict):
                prev_weights = {}

            for ticker, old_weight in prev_weights.items():
                if ticker not in weights or weights.get(ticker, 0) < old_weight - 0.01:
                    entry_date = entry_dates.get(ticker, prev_date)
                    period_ret = holding_returns.get(ticker, 0.0)

                    if not row["regime"]:
                        reason = "Regime filter: market below SMA"
                    elif ticker not in weights:
                        reason = "Dropped out of top N rankings"
                    else:
                        reason = "Weight reduced"

                    records.append({
                        "Entry Date": entry_date,
                        "Exit Date": date,
                        "Asset": ticker,
                        "Entry Weight": old_weight,
                        "Return During Period": period_ret,
                        "Reason for Exit": reason,
                    })

            for ticker in weights:
                if ticker not in prev_weights:
                    entry_dates[ticker] = date
                    holding_returns[ticker] = 0.0

        for ticker, weight in weights.items():
            if ticker in returns_monthly.columns and date in returns_monthly.index:
                monthly_ret = returns_monthly.loc[date, ticker]
                if not pd.isna(monthly_ret):
                    holding_returns[ticker] = (
                        holding_returns.get(ticker, 0.0) + monthly_ret * weight
                    )

    trade_log = pd.DataFrame(records)
    if not trade_log.empty:
        trade_log = trade_log.sort_values("Entry Date", ascending=False)

    return trade_log


# ==================================================
# ALLOCATION HISTORY
# ==================================================

def build_allocation_history(
    portfolio_df: pd.DataFrame,
    all_tickers: list,
) -> pd.DataFrame:
    """
    Build wide-format allocation history DataFrame.
    """
    records = []
    for date, row in portfolio_df.iterrows():
        weights = row["weights"] if isinstance(row["weights"], dict) else {}
        rec = {"date": date}
        for ticker in all_tickers:
            rec[ticker] = weights.get(ticker, 0.0)
        records.append(rec)

    alloc_df = pd.DataFrame(records).set_index("date")
    return alloc_df


# ==================================================
# ROLLING RETURNS
# ==================================================

def compute_rolling_returns(
    returns_series: pd.Series,
    window: int = 12,
) -> pd.Series:
    """
    Compute rolling N-month returns from monthly returns series.
    """
    return (1 + returns_series).rolling(window=window).apply(
        lambda x: x.prod() - 1, raw=True
    )


# ==================================================
# WEIGHTING COMPARISON
# ==================================================

def compare_weighting_methods(
    signals_equal: pd.DataFrame,
    signals_invol: pd.DataFrame,
    returns_monthly: pd.DataFrame,
    transaction_cost: float = 0.001,
    initial_capital: float = 10000.0,
    safe_asset: str = "SHY",
) -> dict:
    """
    Run backtest under both weighting methods and return
    a comparison dict of metrics and equity curves.
    """
    results = {}

    for label, signals in [
        ("Equal Weight", signals_equal),
        ("Inverse Volatility", signals_invol),
    ]:
        portfolio_df = compute_portfolio_returns(
            signals, returns_monthly, transaction_cost, safe_asset
        )
        equity_curve = build_equity_curve(
            portfolio_df["net_return"], initial_capital
        )
        metrics = compute_metrics(portfolio_df, equity_curve, initial_capital)

        results[label] = {
            "portfolio_df": portfolio_df,
            "equity_curve": equity_curve,
            "metrics": metrics,
        }

    return results


# ==================================================
# MASTER BACKTEST RUNNER
# ==================================================

def run_backtest(
    prices_monthly: pd.DataFrame,
    returns_monthly: pd.DataFrame,
    returns_daily: pd.DataFrame,
    signals_df: pd.DataFrame,
    config: dict,
) -> dict:
    """
    Master backtest orchestrator.
    Runs everything and returns a results bundle.
    """
    initial_capital = config.get("initial_capital", 10000.0)
    transaction_cost = config.get("transaction_cost", DEFAULTS["transaction_cost"])
    safe_asset = config.get("safe_asset", DEFAULTS["safe_asset"])
    benchmarks = config.get("benchmarks", DEFAULTS["benchmarks"])
    all_tickers = list(prices_monthly.columns)

    # Portfolio returns
    portfolio_df = compute_portfolio_returns(
        signals_df,
        returns_monthly,
        transaction_cost,
        safe_asset,
    )

    if portfolio_df.empty:
        return {"error": "No portfolio returns generated. Check data range."}

    # Equity curve
    equity_curve = build_equity_curve(
        portfolio_df["net_return"], initial_capital
    )

    # Drawdown
    drawdown_series = compute_drawdown(equity_curve)

    # Metrics
    metrics = compute_metrics(portfolio_df, equity_curve, initial_capital)

    # Benchmarks
    benchmark_results = {}
    for bm in benchmarks:
        bm_ret, bm_equity = compute_benchmark_returns(
            returns_monthly, bm, portfolio_df.index, initial_capital
        )
        if not bm_ret.empty:
            bm_metrics = compute_metrics(
                pd.DataFrame({"net_return": bm_ret}),
                bm_equity,
                initial_capital,
            )
            benchmark_results[bm] = {
                "returns": bm_ret,
                "equity_curve": bm_equity,
                "metrics": bm_metrics,
            }

    # Trade log
    trade_log = build_trade_log(portfolio_df, returns_monthly)

    # Allocation history
    alloc_history = build_allocation_history(portfolio_df, all_tickers)

    # Rolling returns
    rolling_12m = compute_rolling_returns(portfolio_df["net_return"], 12)

    return {
        "portfolio_df": portfolio_df,
        "equity_curve": equity_curve,
        "drawdown_series": drawdown_series,
        "metrics": metrics,
        "benchmark_results": benchmark_results,
        "trade_log": trade_log,
        "alloc_history": alloc_history,
        "rolling_12m": rolling_12m,
        "signals_df": signals_df,
    }