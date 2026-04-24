# src/portfolio.py
# Portfolio tracker for Momentum Lab
# Tracks real positions, P&L, drawdown alerts
# and compares actual holdings vs strategy signals

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import DEFAULTS, ETF_LABELS

# ==================================================
# POSITION TRACKER
# ==================================================

class Position:
    """
    Represents a single open or closed position.
    """
    def __init__(
        self,
        ticker: str,
        entry_date: str,
        entry_price: float,
        shares: float,
        weight: float,
    ):
        self.ticker = ticker
        self.entry_date = pd.to_datetime(entry_date)
        self.entry_price = entry_price
        self.shares = shares
        self.weight = weight
        self.exit_date = None
        self.exit_price = None
        self.is_open = True

    @property
    def cost_basis(self) -> float:
        return self.entry_price * self.shares

    def current_value(self, current_price: float) -> float:
        return current_price * self.shares

    def unrealized_pnl(self, current_price: float) -> float:
        return self.current_value(current_price) - self.cost_basis

    def unrealized_pnl_pct(self, current_price: float) -> float:
        if self.entry_price == 0:
            return 0.0
        return (current_price - self.entry_price) / self.entry_price

    def drawdown_from_entry(self, current_price: float) -> float:
        """
        Drawdown from entry price.
        Negative means loss from entry.
        """
        return self.unrealized_pnl_pct(current_price)

    def close(self, exit_date: str, exit_price: float):
        self.exit_date = pd.to_datetime(exit_date)
        self.exit_price = exit_price
        self.is_open = False

    def realized_pnl(self) -> float:
        if not self.exit_price:
            return 0.0
        return (self.exit_price - self.entry_price) * self.shares

    def realized_pnl_pct(self) -> float:
        if not self.exit_price or self.entry_price == 0:
            return 0.0
        return (self.exit_price - self.entry_price) / self.entry_price

    def to_dict(self, current_price: float = None) -> dict:
        d = {
            "Ticker": self.ticker,
            "Label": ETF_LABELS.get(self.ticker, ""),
            "Entry Date": self.entry_date.strftime("%Y-%m-%d"),
            "Entry Price": self.entry_price,
            "Shares": round(self.shares, 4),
            "Cost Basis": round(self.cost_basis, 2),
            "Weight": f"{self.weight:.1%}",
            "Status": "Open" if self.is_open else "Closed",
        }
        if current_price is not None and self.is_open:
            pnl_pct = self.unrealized_pnl_pct(current_price)
            d["Current Price"] = current_price
            d["Current Value"] = round(
                self.current_value(current_price), 2
            )
            d["Unrealized P&L"] = round(
                self.unrealized_pnl(current_price), 2
            )
            d["Unrealized P&L %"] = f"{pnl_pct:.2%}"
            d["Drawdown from Entry"] = f"{pnl_pct:.2%}"
        if not self.is_open:
            d["Exit Date"] = self.exit_date.strftime("%Y-%m-%d")
            d["Exit Price"] = self.exit_price
            d["Realized P&L"] = round(self.realized_pnl(), 2)
            d["Realized P&L %"] = f"{self.realized_pnl_pct():.2%}"
        return d


# ==================================================
# PORTFOLIO STATE
# ==================================================

class Portfolio:
    """
    Tracks a collection of positions and overall
    portfolio metrics against strategy signals.
    """

    def __init__(
        self,
        initial_capital: float = 25000.0,
        alert_threshold: float = 0.06,
        exit_threshold: float = 0.10,
        safe_asset: str = "SHY",
    ):
        self.initial_capital = initial_capital
        self.alert_threshold = alert_threshold
        self.exit_threshold = exit_threshold
        self.safe_asset = safe_asset
        self.positions: list[Position] = []
        self.cash = initial_capital
        self.history: list[dict] = []

    @property
    def open_positions(self) -> list[Position]:
        return [p for p in self.positions if p.is_open]

    @property
    def closed_positions(self) -> list[Position]:
        return [p for p in self.positions if not p.is_open]

    def total_invested(self, current_prices: dict) -> float:
        return sum(
            p.current_value(current_prices.get(p.ticker, p.entry_price))
            for p in self.open_positions
        )

    def total_value(self, current_prices: dict) -> float:
        return self.total_invested(current_prices) + self.cash

    def total_pnl(self, current_prices: dict) -> float:
        return self.total_value(current_prices) - self.initial_capital

    def total_pnl_pct(self, current_prices: dict) -> float:
        if self.initial_capital == 0:
            return 0.0
        return self.total_pnl(current_prices) / self.initial_capital

    def add_position(
        self,
        ticker: str,
        entry_date: str,
        entry_price: float,
        weight: float,
    ) -> Position:
        """
        Open a new position based on portfolio weight.
        Allocates capital proportionally.
        """
        capital_to_deploy = self.initial_capital * weight
        shares = capital_to_deploy / entry_price if entry_price > 0 else 0

        position = Position(
            ticker=ticker,
            entry_date=entry_date,
            entry_price=entry_price,
            shares=shares,
            weight=weight,
        )
        self.positions.append(position)
        self.cash -= capital_to_deploy
        return position

    def close_position(
        self,
        ticker: str,
        exit_date: str,
        exit_price: float,
    ) -> Position:
        """Close an open position by ticker."""
        for p in self.open_positions:
            if p.ticker == ticker:
                p.close(exit_date, exit_price)
                self.cash += p.current_value(exit_price)
                return p
        raise ValueError(f"No open position found for {ticker}")

    def get_position(self, ticker: str) -> Position:
        """Get open position for a ticker."""
        for p in self.open_positions:
            if p.ticker == ticker:
                return p
        return None

    # ==================================================
    # ALERT SYSTEM
    # ==================================================

    def check_alerts(
        self,
        current_prices: dict,
    ) -> list[dict]:
        """
        Check all open positions for drawdown alerts.

        Returns list of alert dicts with:
            ticker, level ("warning" or "exit"),
            drawdown_pct, message
        """
        alerts = []

        for position in self.open_positions:
            current_price = current_prices.get(position.ticker)
            if current_price is None:
                continue

            dd = position.drawdown_from_entry(current_price)

            if dd <= -self.exit_threshold:
                alerts.append({
                    "ticker": position.ticker,
                    "level": "exit",
                    "drawdown_pct": dd,
                    "message": (
                        f"{position.ticker}: down {abs(dd):.1%} from entry "
                        f"(${position.entry_price:.2f} → "
                        f"${current_price:.2f}). "
                        f"EXIT SIGNAL — move to {self.safe_asset}."
                    ),
                })
            elif dd <= -self.alert_threshold:
                alerts.append({
                    "ticker": position.ticker,
                    "level": "warning",
                    "drawdown_pct": dd,
                    "message": (
                        f"{position.ticker}: down {abs(dd):.1%} from entry "
                        f"(${position.entry_price:.2f} → "
                        f"${current_price:.2f}). "
                        f"Approaching exit threshold."
                    ),
                })

        return alerts

    # ==================================================
    # SIGNAL ALIGNMENT CHECK
    # ==================================================

    def check_signal_alignment(
        self,
        current_signal: dict,
    ) -> list[dict]:
        """
        Compare current holdings vs strategy signal.
        Flags mismatches between what you hold
        and what the strategy recommends.

        Args:
            current_signal: dict of {ticker: weight}
                from latest strategy signal

        Returns:
            list of alignment issues
        """
        issues = []
        held_tickers = {p.ticker for p in self.open_positions}
        signal_tickers = set(current_signal.keys())

        # Positions held but not in signal
        for ticker in held_tickers - signal_tickers:
            issues.append({
                "type": "extra_holding",
                "ticker": ticker,
                "message": (
                    f"You hold {ticker} but the strategy "
                    f"no longer recommends it."
                ),
            })

        # Signal recommends but not held
        for ticker in signal_tickers - held_tickers:
            issues.append({
                "type": "missing_holding",
                "ticker": ticker,
                "message": (
                    f"Strategy recommends {ticker} "
                    f"but you do not currently hold it."
                ),
            })

        # Weight mismatches
        for ticker in held_tickers & signal_tickers:
            position = self.get_position(ticker)
            signal_weight = current_signal[ticker]
            if abs(position.weight - signal_weight) > 0.05:
                issues.append({
                    "type": "weight_mismatch",
                    "ticker": ticker,
                    "message": (
                        f"{ticker}: you hold {position.weight:.1%} "
                        f"but strategy recommends {signal_weight:.1%}."
                    ),
                })

        return issues

    # ==================================================
    # SUMMARY
    # ==================================================

    def get_summary(self, current_prices: dict) -> dict:
        """
        Return a summary dict of current portfolio state.
        """
        total_val = self.total_value(current_prices)
        total_pnl = self.total_pnl(current_prices)
        total_pnl_pct = self.total_pnl_pct(current_prices)

        return {
            "Initial Capital": self.initial_capital,
            "Total Value": round(total_val, 2),
            "Cash": round(self.cash, 2),
            "Total P&L": round(total_pnl, 2),
            "Total P&L %": f"{total_pnl_pct:.2%}",
            "Open Positions": len(self.open_positions),
            "Closed Positions": len(self.closed_positions),
            "Alert Threshold": f"{self.alert_threshold:.0%}",
            "Exit Threshold": f"{self.exit_threshold:.0%}",
        }

    def get_positions_df(self, current_prices: dict) -> pd.DataFrame:
        """
        Return open positions as a DataFrame.
        """
        if not self.open_positions:
            return pd.DataFrame()

        rows = [
            p.to_dict(current_prices.get(p.ticker))
            for p in self.open_positions
        ]
        return pd.DataFrame(rows)

    def get_closed_positions_df(self) -> pd.DataFrame:
        """
        Return closed positions as a DataFrame.
        """
        if not self.closed_positions:
            return pd.DataFrame()
        rows = [p.to_dict() for p in self.closed_positions]
        return pd.DataFrame(rows)


# ==================================================
# POSITION SIZER
# ==================================================

def compute_position_sizes(
    total_capital: float,
    weights: dict,
    current_prices: dict,
) -> pd.DataFrame:
    """
    Given total capital, target weights, and current prices,
    compute recommended shares and dollar amounts per ticker.

    Args:
        total_capital : total portfolio value to deploy
        weights       : dict of {ticker: weight}
        current_prices: dict of {ticker: price}

    Returns:
        DataFrame with ticker, weight, dollar amount,
        shares (whole), shares (fractional), leftover cash
    """
    records = []

    for ticker, weight in weights.items():
        price = current_prices.get(ticker)
        if price is None or price <= 0:
            continue

        dollar_amount = total_capital * weight
        shares_fractional = dollar_amount / price
        shares_whole = int(shares_fractional)
        actual_cost = shares_whole * price
        leftover = dollar_amount - actual_cost

        records.append({
            "Ticker": ticker,
            "Label": ETF_LABELS.get(ticker, ""),
            "Target Weight": f"{weight:.1%}",
            "Dollar Amount": f"${dollar_amount:,.2f}",
            "Current Price": f"${price:,.2f}",
            "Shares (Fractional)": round(shares_fractional, 3),
            "Shares (Whole)": shares_whole,
            "Actual Cost": f"${actual_cost:,.2f}",
            "Leftover Cash": f"${leftover:,.2f}",
        })

    return pd.DataFrame(records)


# ==================================================
# NEXT REBALANCE DATE
# ==================================================

def get_next_rebalance_date() -> str:
    """
    Return the last trading day of the current month
    as the next rebalance date.
    Uses pandas_market_calendars for accuracy.
    """
    try:
        import pandas_market_calendars as mcal
        nyse = mcal.get_calendar("NYSE")
        today = pd.Timestamp.today()

        # Get trading days for this month
        start = today.replace(day=1)
        end = (today + pd.offsets.MonthEnd(1))
        schedule = nyse.schedule(
            start_date=start.strftime("%Y-%m-%d"),
            end_date=end.strftime("%Y-%m-%d"),
        )
        trading_days = mcal.date_range(schedule, frequency="1D")

        # Last trading day of the month
        last_day = trading_days[-1]
        return last_day.strftime("%B %d, %Y")

    except Exception:
        # Fallback: last calendar day of month
        end_of_month = (
            pd.Timestamp.today() + pd.offsets.MonthEnd(1)
        )
        return end_of_month.strftime("%B %d, %Y")


def get_last_rebalance_date() -> str:
    """
    Return the last trading day of the previous month.
    """
    try:
        import pandas_market_calendars as mcal
        nyse = mcal.get_calendar("NYSE")
        today = pd.Timestamp.today()

        # Get trading days for last month
        start = (today - pd.offsets.MonthBegin(1)).replace(day=1)
        end = today.replace(day=1) - pd.Timedelta(days=1)
        schedule = nyse.schedule(
            start_date=start.strftime("%Y-%m-%d"),
            end_date=end.strftime("%Y-%m-%d"),
        )
        trading_days = mcal.date_range(schedule, frequency="1D")
        last_day = trading_days[-1]
        return last_day.strftime("%B %d, %Y")

    except Exception:
        last_month_end = (
            pd.Timestamp.today().replace(day=1) - pd.Timedelta(days=1)
        )
        return last_month_end.strftime("%B %d, %Y")