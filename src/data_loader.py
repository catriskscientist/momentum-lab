# src/data_loader.py
# Handles all price data fetching, caching, and validation
# Primary source: yfinance
# Fallback: CSV upload
# CPI data: embedded static table for inflation adjustment

import os
import json
import hashlib
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import DATA, ETF_LABELS

# ==================================================
# CACHE UTILITIES
# ==================================================

def _get_cache_path(tickers: list, start: str, end: str) -> Path:
    """Generate a unique cache file path based on request parameters."""
    cache_dir = Path(DATA["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"{sorted(tickers)}{start}{end}".encode()).hexdigest()
    return cache_dir / f"{key}.parquet"


def _is_cache_valid(cache_path: Path) -> bool:
    """Check if cache file exists and is within expiry window."""
    if not cache_path.exists():
        return False
    age_hours = (datetime.now() - datetime.fromtimestamp(
        cache_path.stat().st_mtime)).total_seconds() / 3600
    return age_hours < DATA["cache_expiry_hours"]


def _save_cache(df: pd.DataFrame, cache_path: Path):
    """Save dataframe to parquet cache."""
    try:
        df.to_parquet(cache_path)
    except Exception as e:
        print(f"Cache save failed: {e}")


def _load_cache(cache_path: Path) -> pd.DataFrame:
    """Load dataframe from parquet cache."""
    return pd.read_parquet(cache_path)


# ==================================================
# YFINANCE FETCHER
# ==================================================

def fetch_prices_yfinance(
    tickers: list,
    start: str,
    end: str,
    use_cache: bool = True
) -> pd.DataFrame:
    """
    Fetch daily adjusted close prices from yfinance.
    Returns a DataFrame with dates as index and tickers as columns.
    Uses local parquet cache to avoid redundant downloads.
    """
    cache_path = _get_cache_path(tickers, start, end)

    if use_cache and _is_cache_valid(cache_path):
        print(f"Loading from cache: {cache_path}")
        return _load_cache(cache_path)

    print(f"Fetching from yfinance: {tickers}")
    try:
        raw = yf.download(
            tickers=tickers,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=True,
        )

        # Handle single vs multiple tickers
        if len(tickers) == 1:
            df = raw[["Close"]].copy()
            df.columns = tickers
        else:
            df = raw["Close"].copy()

        # Drop timezone info from index if present
        df.index = pd.to_datetime(df.index).tz_localize(None)

        # Forward fill missing values (holidays, non-trading days)
        df = df.ffill()

        if use_cache:
            _save_cache(df, cache_path)

        return df

    except Exception as e:
        raise RuntimeError(f"yfinance fetch failed: {e}")


# ==================================================
# MONTH-END RESAMPLER
# ==================================================

def to_month_end(df: pd.DataFrame) -> pd.DataFrame:
    """
    Resample daily price data to month-end.
    Uses last trading day of each month.
    This is critical for avoiding look-ahead bias.
    """
    return df.resample("BME").last()


# ==================================================
# MONTHLY RETURNS
# ==================================================

def compute_monthly_returns(prices_monthly: pd.DataFrame) -> pd.DataFrame:
    """
    Compute simple monthly returns from month-end prices.
    Returns a DataFrame of the same shape with monthly return values.
    """
    return prices_monthly.pct_change()


# ==================================================
# DATA VALIDATION
# ==================================================

def validate_data(
    df: pd.DataFrame,
    tickers: list,
    start: str,
    end: str
) -> dict:
    """
    Validate fetched data and return a report of issues.
    Checks for:
    - Missing tickers
    - Insufficient history
    - Excessive missing values
    """
    report = {
        "valid": True,
        "warnings": [],
        "errors": [],
    }

    min_months = DATA["min_history_months"]
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)
    expected_months = (
        (end_dt.year - start_dt.year) * 12 +
        (end_dt.month - start_dt.month)
    )

    for ticker in tickers:
        if ticker not in df.columns:
            report["errors"].append(f"{ticker}: not found in data")
            report["valid"] = False
            continue

        series = df[ticker].dropna()

        # Check minimum history
        if len(series) < min_months:
            report["errors"].append(
                f"{ticker}: only {len(series)} months of data "
                f"(minimum required: {min_months})"
            )
            report["valid"] = False

        # Check missing values
        missing_pct = df[ticker].isna().mean() * 100
        if missing_pct > 5:
            report["warnings"].append(
                f"{ticker}: {missing_pct:.1f}% missing values — "
                f"results may be unreliable"
            )

        # Check if ticker started after backtest start
        first_date = series.index[0]
        if first_date > start_dt + timedelta(days=90):
            report["warnings"].append(
                f"{ticker}: data starts {first_date.strftime('%Y-%m')} "
                f"(backtest starts {start}) — "
                f"ticker excluded from early periods"
            )

    return report


# ==================================================
# CSV UPLOAD FALLBACK
# ==================================================

def load_from_csv(file) -> pd.DataFrame:
    """
    Load price data from a user-uploaded CSV file.
    Expected format: Date, Ticker, Adj_Close
    Returns a wide-format DataFrame with dates as index
    and tickers as columns.
    """
    try:
        df_long = pd.read_csv(file, parse_dates=["Date"])

        # Validate required columns
        required_cols = {"Date", "Ticker", "Adj_Close"}
        if not required_cols.issubset(df_long.columns):
            raise ValueError(
                f"CSV must contain columns: {required_cols}. "
                f"Found: {set(df_long.columns)}"
            )

        # Pivot to wide format
        df_wide = df_long.pivot(
            index="Date",
            columns="Ticker",
            values="Adj_Close"
        )
        df_wide.index = pd.to_datetime(df_wide.index).tz_localize(None)
        df_wide = df_wide.sort_index()
        df_wide = df_wide.ffill()

        return df_wide

    except Exception as e:
        raise ValueError(f"CSV load failed: {e}")


# ==================================================
# CPI DATA (EMBEDDED STATIC TABLE)
# ==================================================

# Monthly CPI-U index values (FRED CPIAUCSL)
# Base period: 1982-84 = 100
# Source: U.S. Bureau of Labor Statistics via FRED
# Last updated: December 2024

CPI_DATA = {
    "2005-01": 190.7, "2005-02": 191.8, "2005-03": 193.3, "2005-04": 194.6,
    "2005-05": 194.4, "2005-06": 194.5, "2005-07": 195.4, "2005-08": 196.4,
    "2005-09": 198.8, "2005-10": 199.2, "2005-11": 197.6, "2005-12": 196.8,
    "2006-01": 198.3, "2006-02": 198.7, "2006-03": 199.8, "2006-04": 201.5,
    "2006-05": 202.5, "2006-06": 202.9, "2006-07": 203.5, "2006-08": 203.1,
    "2006-09": 202.9, "2006-10": 201.8, "2006-11": 201.5, "2006-12": 201.8,
    "2007-01": 202.4, "2007-02": 203.5, "2007-03": 205.4, "2007-04": 206.7,
    "2007-05": 207.9, "2007-06": 208.4, "2007-07": 208.3, "2007-08": 207.9,
    "2007-09": 208.5, "2007-10": 209.2, "2007-11": 210.2, "2007-12": 210.0,
    "2008-01": 211.1, "2008-02": 211.7, "2008-03": 213.5, "2008-04": 214.8,
    "2008-05": 216.6, "2008-06": 218.8, "2008-07": 220.0, "2008-08": 219.1,
    "2008-09": 218.8, "2008-10": 216.6, "2008-11": 212.4, "2008-12": 210.2,
    "2009-01": 211.1, "2009-02": 212.2, "2009-03": 212.7, "2009-04": 213.2,
    "2009-05": 213.0, "2009-06": 215.7, "2009-07": 215.4, "2009-08": 215.8,
    "2009-09": 215.9, "2009-10": 216.2, "2009-11": 216.3, "2009-12": 215.9,
    "2010-01": 216.7, "2010-02": 216.7, "2010-03": 217.6, "2010-04": 218.0,
    "2010-05": 218.2, "2010-06": 217.3, "2010-07": 218.0, "2010-08": 218.3,
    "2010-09": 218.4, "2010-10": 218.7, "2010-11": 218.8, "2010-12": 219.2,
    "2011-01": 220.2, "2011-02": 221.3, "2011-03": 223.5, "2011-04": 224.9,
    "2011-05": 225.4, "2011-06": 225.7, "2011-07": 225.9, "2011-08": 226.5,
    "2011-09": 226.9, "2011-10": 226.4, "2011-11": 226.2, "2011-12": 225.7,
    "2012-01": 226.7, "2012-02": 227.7, "2012-03": 229.4, "2012-04": 230.1,
    "2012-05": 229.8, "2012-06": 229.5, "2012-07": 229.1, "2012-08": 230.1,
    "2012-09": 231.4, "2012-10": 231.3, "2012-11": 230.2, "2012-12": 229.6,
    "2013-01": 230.3, "2013-02": 232.2, "2013-03": 232.8, "2013-04": 232.5,
    "2013-05": 232.9, "2013-06": 233.7, "2013-07": 233.6, "2013-08": 233.9,
    "2013-09": 234.1, "2013-10": 233.8, "2013-11": 233.7, "2013-12": 233.9,
    "2014-01": 234.0, "2014-02": 234.8, "2014-03": 236.3, "2014-04": 237.1,
    "2014-05": 237.9, "2014-06": 238.3, "2014-07": 238.3, "2014-08": 237.9,
    "2014-09": 238.0, "2014-10": 237.4, "2014-11": 236.2, "2014-12": 234.8,
    "2015-01": 233.7, "2015-02": 234.7, "2015-03": 236.1, "2015-04": 236.6,
    "2015-05": 237.8, "2015-06": 238.6, "2015-07": 238.7, "2015-08": 238.3,
    "2015-09": 237.9, "2015-10": 237.8, "2015-11": 237.3, "2015-12": 236.5,
    "2016-01": 236.9, "2016-02": 237.1, "2016-03": 238.1, "2016-04": 239.3,
    "2016-05": 240.2, "2016-06": 241.0, "2016-07": 240.6, "2016-08": 240.8,
    "2016-09": 241.4, "2016-10": 241.7, "2016-11": 241.4, "2016-12": 241.4,
    "2017-01": 242.8, "2017-02": 243.6, "2017-03": 243.8, "2017-04": 244.5,
    "2017-05": 244.7, "2017-06": 244.9, "2017-07": 244.8, "2017-08": 245.5,
    "2017-09": 246.8, "2017-10": 246.7, "2017-11": 246.7, "2017-12": 247.0,
    "2018-01": 248.0, "2018-02": 248.5, "2018-03": 249.6, "2018-04": 250.5,
    "2018-05": 251.6, "2018-06": 252.0, "2018-07": 252.0, "2018-08": 252.1,
    "2018-09": 252.4, "2018-10": 252.9, "2018-11": 252.0, "2018-12": 251.2,
    "2019-01": 251.7, "2019-02": 252.8, "2019-03": 254.2, "2019-04": 255.5,
    "2019-05": 256.1, "2019-06": 256.1, "2019-07": 256.6, "2019-08": 256.6,
    "2019-09": 256.8, "2019-10": 257.3, "2019-11": 257.2, "2019-12": 256.9,
    "2020-01": 257.9, "2020-02": 258.7, "2020-03": 258.1, "2020-04": 256.4,
    "2020-05": 256.4, "2020-06": 257.8, "2020-07": 259.1, "2020-08": 259.9,
    "2020-09": 260.3, "2020-10": 260.4, "2020-11": 260.2, "2020-12": 260.5,
    "2021-01": 261.6, "2021-02": 263.0, "2021-03": 264.9, "2021-04": 267.1,
    "2021-05": 269.2, "2021-06": 271.7, "2021-07": 273.0, "2021-08": 273.6,
    "2021-09": 274.3, "2021-10": 276.6, "2021-11": 278.8, "2021-12": 280.1,
    "2022-01": 281.9, "2022-02": 283.7, "2022-03": 287.5, "2022-04": 289.1,
    "2022-05": 292.3, "2022-06": 296.3, "2022-07": 296.3, "2022-08": 296.2,
    "2022-09": 296.8, "2022-10": 298.0, "2022-11": 297.7, "2022-12": 296.8,
    "2023-01": 299.2, "2023-02": 300.8, "2023-03": 301.8, "2023-04": 303.4,
    "2023-05": 304.1, "2023-06": 305.1, "2023-07": 305.7, "2023-08": 307.0,
    "2023-09": 307.8, "2023-10": 307.7, "2023-11": 307.1, "2023-12": 306.7,
    "2024-01": 308.4, "2024-02": 310.3, "2024-03": 312.2, "2024-04": 313.5,
    "2024-05": 314.1, "2024-06": 314.2, "2024-07": 314.5, "2024-08": 315.0,
    "2024-09": 315.3, "2024-10": 315.7, "2024-11": 315.5, "2024-12": 315.6,
}


def get_cpi_series() -> pd.Series:
    """
    Return CPI data as a pandas Series with monthly DatetimeIndex.
    Used for inflation adjustment of equity curves.
    """
    cpi = pd.Series(CPI_DATA)
    cpi.index = pd.to_datetime(
        [f"{k}-01" for k in cpi.index]
    )
    cpi.index = cpi.index + pd.offsets.MonthEnd(0)
    return cpi


def adjust_for_inflation(
    equity_curve: pd.Series,
    base_date: str = None
) -> pd.Series:
    """
    Adjust a nominal equity curve for inflation using CPI data.
    Rebases CPI to the equity curve start date.
    Returns real (inflation-adjusted) equity curve.
    """
    cpi = get_cpi_series()

    # Align CPI to equity curve dates
    cpi_aligned = cpi.reindex(equity_curve.index, method="ffill")

    if cpi_aligned.isna().all():
        raise ValueError("CPI data does not overlap with equity curve dates.")

    # Rebase CPI to start of equity curve
    base_cpi = cpi_aligned.iloc[0]
    cpi_rebased = cpi_aligned / base_cpi

    # Deflate equity curve
    real_curve = equity_curve / cpi_rebased

    return real_curve


# ==================================================
# MASTER LOADER
# ==================================================

def load_data(
    tickers: list,
    start: str,
    end: str,
    uploaded_file=None,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Master data loading function.
    1. If uploaded_file is provided, load from CSV
    2. Otherwise fetch from yfinance with caching
    3. Resample to month-end
    4. Compute monthly returns
    5. Validate and return report

    Returns:
        prices_monthly  : pd.DataFrame (month-end adjusted close)
        returns_monthly : pd.DataFrame (monthly returns)
        report          : dict (validation report)
    """
    # Step 1 — Load raw daily prices
    if uploaded_file is not None:
        prices_daily = load_from_csv(uploaded_file)
    else:
        prices_daily = fetch_prices_yfinance(tickers, start, end, use_cache)

    # Step 2 — Resample to month-end
    prices_monthly = to_month_end(prices_daily)

    # Step 3 — Compute monthly returns
    returns_monthly = compute_monthly_returns(prices_monthly)

    # Step 4 — Validate
    report = validate_data(prices_monthly, tickers, start, end)

    return prices_monthly, returns_monthly, report