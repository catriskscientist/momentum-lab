# src/signals.py
# Momentum signal calculations for Momentum Lab
# Handles all three signal methods:
#   - 12M: trailing 12-month return
#   - 12-1: 12-month return skipping most recent month
#   - Blended 6M+12M: average of 6-1 and 12-1 skip-month returns
# Also handles:
#   - Absolute momentum filter
#   - Asset ranking
#   - Inverse volatility weighting
#   - SMA regime filter

import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import DEFAULTS

# ==================================================
# MOMENTUM SCORE CALCULATORS
# ==================================================

def compute_12m(prices_monthly: pd.DataFrame) -> pd.DataFrame:
    """
    Trailing 12-month total return.
    At month t, return = (price[t] / price[t-12]) - 1
    """
    return prices_monthly.pct_change(periods=12)


def compute_12_1(prices_monthly: pd.DataFrame) -> pd.DataFrame:
    """
    12-1 skip-month momentum.
    At month t, return = (price[t-1] / price[t-13]) - 1
    Skips the most recent month to avoid short-term reversal noise.
    """
    # Shift by 1 to skip most recent month
    shifted = prices_monthly.shift(1)
    return shifted.pct_change(periods=12)


def compute_6_1(prices_monthly: pd.DataFrame) -> pd.DataFrame:
    """
    6-1 skip-month momentum.
    At month t, return = (price[t-1] / price[t-7]) - 1
    """
    shifted = prices_monthly.shift(1)
    return shifted.pct_change(periods=6)


def compute_blended(prices_monthly: pd.DataFrame) -> pd.DataFrame:
    """
    Blended momentum score: average of 6-1 and 12-1 skip-month returns.
    This is the most robust method per the academic literature.
    """
    score_12_1 = compute_12_1(prices_monthly)
    score_6_1 = compute_6_1(prices_monthly)
    return (score_12_1 + score_6_1) / 2


def compute_momentum_scores(
    prices_monthly: pd.DataFrame,
    method: str
) -> pd.DataFrame:
    """
    Master dispatcher for momentum score calculation.

    Args:
        prices_monthly: DataFrame of month-end adjusted close prices
        method: one of "12M", "12-1", "Blended 6M+12M"

    Returns:
        DataFrame of momentum scores, same shape as input
    """
    method = method.strip()

    if method == "12M":
        return compute_12m(prices_monthly)
    elif method == "12-1":
        return compute_12_1(prices_monthly)
    elif method == "Blended 6M+12M":
        return compute_blended(prices_monthly)
    else:
        raise ValueError(
            f"Unknown signal method: '{method}'. "
            f"Must be one of: '12M', '12-1', 'Blended 6M+12M'"
        )


# ==================================================
# SMA REGIME FILTER
# ==================================================

def compute_sma(
    prices_monthly: pd.DataFrame,
    ticker: str,
    window: int = 10
) -> pd.Series:
    """
    Compute simple moving average for a single ticker.
    Default window: 10 months (equivalent to ~200-day SMA).

    Returns a Series of SMA values.
    """
    if ticker not in prices_monthly.columns:
        raise ValueError(f"Ticker '{ticker}' not found in price data.")
    return prices_monthly[ticker].rolling(window=window).mean()


def compute_sma_signal(
    prices_monthly: pd.DataFrame,
    ticker: str = "SPY",
    window: int = 10
) -> pd.Series:
    """
    Compute binary SMA regime signal for a ticker.
    Returns True (risk-on) when price > SMA, False (risk-off) otherwise.

    Used as market-wide regime gate:
    - True  → proceed with momentum ranking
    - False → move entire portfolio to safe asset
    """
    price = prices_monthly[ticker]
    sma = compute_sma(prices_monthly, ticker, window)
    return price > sma


# ==================================================
# ABSOLUTE MOMENTUM FILTER
# ==================================================

def apply_absolute_filter(
    scores: pd.Series,
    cash_proxy_score: float,
    filter_mode: str
) -> pd.Series:
    """
    Apply absolute momentum filter to a Series of scores at a single month.

    Filter modes:
    - "Off"               : all assets pass
    - "Score > 0"         : asset must have positive momentum
    - "Score > Cash Proxy": asset must beat cash proxy momentum

    Returns a boolean Series — True means asset passes the filter.
    """
    filter_mode = filter_mode.strip()

    if filter_mode == "Off":
        return pd.Series(True, index=scores.index)
    elif filter_mode == "Score > 0":
        return scores > 0
    elif filter_mode == "Score > Cash Proxy":
        return scores > cash_proxy_score
    else:
        raise ValueError(
            f"Unknown filter mode: '{filter_mode}'. "
            f"Must be one of: 'Off', 'Score > 0', 'Score > Cash Proxy'"
        )


# ==================================================
# ASSET RANKING
# ==================================================

def rank_assets(
    scores: pd.Series,
    top_n: int,
    abs_filter_mask: pd.Series
) -> list:
    """
    Rank assets by momentum score and select top N that pass the filter.

    Args:
        scores         : Series of momentum scores for all risk assets
        top_n          : number of assets to select
        abs_filter_mask: boolean Series — True means asset passed filter

    Returns:
        List of selected ticker strings (may be fewer than top_n
        if not enough assets pass the filter)
    """
    # Apply filter — only consider assets that passed
    eligible = scores[abs_filter_mask].dropna()

    if eligible.empty:
        return []

    # Sort descending by score
    ranked = eligible.sort_values(ascending=False)

    # Take top N
    selected = ranked.head(top_n).index.tolist()

    return selected


# ==================================================
# INVERSE VOLATILITY WEIGHTING
# ==================================================

def compute_inverse_vol_weights(
    returns_daily: pd.DataFrame,
    selected_tickers: list,
    as_of_date: pd.Timestamp,
    vol_window: int = 21
) -> dict:
    """
    Compute inverse volatility weights for selected tickers.

    Uses trailing realized volatility from daily returns.
    Weight_i = (1 / vol_i) / sum(1 / vol_j for all j)

    Args:
        returns_daily  : DataFrame of daily returns (all tickers)
        selected_tickers: list of tickers to weight
        as_of_date     : date to compute vol as of (end of signal month)
        vol_window     : number of trading days for vol estimation

    Returns:
        dict of {ticker: weight} normalized to sum to 1.0
    """
    if not selected_tickers:
        return {}

    weights = {}
    inv_vols = {}

    for ticker in selected_tickers:
        if ticker not in returns_daily.columns:
            inv_vols[ticker] = np.nan
            continue

        # Get trailing daily returns up to as_of_date
        mask = returns_daily.index <= as_of_date
        trail = returns_daily.loc[mask, ticker].dropna().tail(vol_window)

        if len(trail) < 5:
            # Not enough data — fall back to equal weight placeholder
            inv_vols[ticker] = np.nan
        else:
            vol = trail.std() * np.sqrt(252)  # Annualized
            inv_vols[ticker] = 1.0 / vol if vol > 0 else np.nan

    # Handle NaN — replace with mean inv_vol
    valid_inv_vols = {k: v for k, v in inv_vols.items() if not np.isnan(v)}

    if not valid_inv_vols:
        # All NaN — fall back to equal weight
        n = len(selected_tickers)
        return {t: 1.0 / n for t in selected_tickers}

    mean_inv_vol = np.mean(list(valid_inv_vols.values()))
    for ticker in selected_tickers:
        if np.isnan(inv_vols[ticker]):
            inv_vols[ticker] = mean_inv_vol

    # Normalize
    total = sum(inv_vols.values())
    weights = {t: v / total for t, v in inv_vols.items()}

    return weights


def compute_equal_weights(selected_tickers: list) -> dict:
    """
    Compute equal weights for selected tickers.
    Returns dict of {ticker: weight} summing to 1.0
    """
    if not selected_tickers:
        return {}
    n = len(selected_tickers)
    return {t: 1.0 / n for t in selected_tickers}


def compute_weights(
    selected_tickers: list,
    weighting_method: str,
    returns_daily: pd.DataFrame = None,
    as_of_date: pd.Timestamp = None,
    vol_window: int = 21
) -> dict:
    """
    Master dispatcher for weight calculation.

    Args:
        selected_tickers: list of tickers that passed ranking + filter
        weighting_method: "Equal Weight" or "Inverse Volatility"
        returns_daily   : required for inverse vol weighting
        as_of_date      : required for inverse vol weighting
        vol_window      : lookback window for vol estimation

    Returns:
        dict of {ticker: weight}
    """
    if not selected_tickers:
        return {}

    if weighting_method == "Equal Weight":
        return compute_equal_weights(selected_tickers)

    elif weighting_method == "Inverse Volatility":
        if returns_daily is None or as_of_date is None:
            raise ValueError(
                "returns_daily and as_of_date are required "
                "for Inverse Volatility weighting."
            )
        return compute_inverse_vol_weights(
            returns_daily, selected_tickers, as_of_date, vol_window
        )
    else:
        raise ValueError(
            f"Unknown weighting method: '{weighting_method}'. "
            f"Must be 'Equal Weight' or 'Inverse Volatility'."
        )


# ==================================================
# MONTHLY SIGNAL GENERATOR
# ==================================================

def generate_monthly_signals(
    prices_monthly: pd.DataFrame,
    returns_daily: pd.DataFrame,
    risk_assets: list,
    safe_asset: str,
    cash_proxy: str,
    signal_method: str,
    abs_filter_mode: str,
    top_n: int,
    weighting_method: str,
    vol_window: int = 21,
    sma_ticker: str = "SPY",
    sma_window: int = 10,
    strategy_mode: str = "Broad Rotation",
) -> pd.DataFrame:
    """
    Core signal generation engine.
    Produces a monthly signal table with no look-ahead bias.

    Signal at end of month t → portfolio held during month t+1

    Returns a DataFrame with columns:
        date, holdings (dict), weights (dict),
        scores (dict), passed_filter (dict),
        regime (bool), signal_method, notes
    """

    # Compute momentum scores for all assets
    all_tickers = risk_assets + [safe_asset, cash_proxy]
    available = [t for t in all_tickers if t in prices_monthly.columns]
    scores_df = compute_momentum_scores(prices_monthly[available], signal_method)

    # Compute SMA regime signal
    if sma_ticker in prices_monthly.columns:
        regime_signal = compute_sma_signal(
            prices_monthly, sma_ticker, sma_window
        )
    else:
        # Default to risk-on if SPY not available
        regime_signal = pd.Series(True, index=prices_monthly.index)

    records = []

    for date in scores_df.index:
        row = {"date": date}

        # Get scores at this date
        scores_at_date = scores_df.loc[date]
        regime_on = regime_signal.loc[date] if date in regime_signal.index else True

        row["regime"] = regime_on
        row["signal_method"] = signal_method

        # Get cash proxy score for absolute filter
        cash_score = scores_at_date.get(cash_proxy, 0.0)
        try:
            cash_score = float(cash_score)
        except (TypeError, ValueError):
            cash_score = 0.0
        if np.isnan(cash_score):
            cash_score = 0.0
        # Risk asset scores only
        risk_scores = scores_at_date[
            [t for t in risk_assets if t in scores_at_date.index]
        ]

        # --- REGIME OFF → go to safe asset ---
        if not regime_on:
            row["holdings"] = [safe_asset]
            row["weights"] = {safe_asset: 1.0}
            row["scores"] = risk_scores.to_dict()
            row["passed_filter"] = {t: False for t in risk_assets}
            row["notes"] = (
                f"{sma_ticker} is below its {sma_window}-month SMA. "
                f"Regime is risk-off. Portfolio moves to {safe_asset}."
            )
            records.append(row)
            continue

        # --- ABSOLUTE FILTER ---
        filter_mask = apply_absolute_filter(
            risk_scores.dropna(),
            cash_score,
            abs_filter_mode
        )

        passed = {t: bool(filter_mask.get(t, False)) for t in risk_assets}
        row["passed_filter"] = passed

        # --- GEM MODE: top 1 only ---
        if strategy_mode == "GEM / Research":
            top_n_actual = 1
        else:
            top_n_actual = top_n

        # --- RANK AND SELECT ---
        selected = rank_assets(
            risk_scores.dropna(),
            top_n_actual,
            filter_mask
        )

        # --- WEIGHTS ---
        if selected:
            weights = compute_weights(
                selected,
                weighting_method,
                returns_daily,
                date,
                vol_window
            )

            # Remainder to safe asset if fewer than top_n selected
            remainder = 1.0 - sum(weights.values())
            if remainder > 0.001:
                weights[safe_asset] = remainder

            row["holdings"] = selected
            row["weights"] = weights

            # Build explanation
            if len(selected) == 1:
                note = (
                    f"{selected[0]} ranked highest with momentum score "
                    f"{risk_scores.get(selected[0], float('nan')):.2%} "
                    f"and passed the absolute filter. "
                    f"Portfolio holds {selected[0]} next month."
                )
            else:
                tickers_str = ", ".join(selected)
                note = (
                    f"{tickers_str} ranked in the top {top_n_actual} "
                    f"and passed the absolute momentum filter. "
                    f"Portfolio holds these ETFs next month."
                )

            if remainder > 0.001:
                note += (
                    f" Only {len(selected)} of {top_n_actual} slots filled — "
                    f"{remainder:.0%} allocated to {safe_asset}."
                )

        else:
            # No assets passed filter → go to safe asset
            row["holdings"] = [safe_asset]
            row["weights"] = {safe_asset: 1.0}
            note = (
                f"No ETFs passed the absolute momentum filter "
                f"({abs_filter_mode}). "
                f"Portfolio moves entirely to {safe_asset}."
            )

        row["scores"] = risk_scores.to_dict()
        row["notes"] = note
        records.append(row)

    signals_df = pd.DataFrame(records).set_index("date")
    return signals_df