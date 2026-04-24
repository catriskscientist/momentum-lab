# config.py
# Central configuration for Momentum Lab
# All strategy defaults, ticker universes, and app settings live here

# ==================================================
# ETF UNIVERSES
# ==================================================

ETF_UNIVERSES = {
    "GEM / Research": {
        "risk_assets": ["SPY", "EFA"],   # U.S. vs Developed ex-US
        "safe_asset": "AGG",
        "cash_proxy": "BIL",
    },
    "Broad Rotation": {
        # Core U.S., Nasdaq/AI growth, small cap, ex-US, duration, gold, energy, health
        "risk_assets": ["SPY", "QQQ", "IWM", "VXUS", "GLD", "TLT", "XLE", "XLV", "SOXX"],
        "safe_asset": "SHY",
        "cash_proxy": "BIL",
    },
    "Sector Rotation": {
        # 11 GICS sectors + dedicated semis sleeve
        "risk_assets": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLC", "XLRE", "SOXX"],
        "safe_asset": "SHY",
        "cash_proxy": "BIL",
    },
    "Global Macro": {
        # Global equity (dev + EM), duration, commodities, REITs, dollar
        "risk_assets": ["SPY", "VXUS", "EEM", "GLD", "TLT", "DBC", "VNQ", "UUP"],
        "safe_asset": "SHY",
        "cash_proxy": "BIL",
    },
    "Thematic / Innovation": {
        # Semis/AI, robotics & AI, cybersecurity, clean energy, fintech, broad innovation
        "risk_assets": ["SOXX", "SMH", "BOTZ", "CIBR", "ICLN", "FINX", "ARKK"],
        "safe_asset": "SHY",
        "cash_proxy": "BIL",
    },
    "Commodities": {
        # Precious, energy, ag, industrial metals, diversified baskets
        "risk_assets": ["GLD", "SLV", "USO", "UNG", "DBA", "DBC", "PDBC", "CPER"],
        "safe_asset": "BIL",
        "cash_proxy": "BIL",
    },
    "Dividend & Income": {
        # Quality dividends + prefs + HY/IG credit + REITs
        "risk_assets": ["VYM", "DVY", "SCHD", "PFF", "HYG", "LQD", "VNQ"],
        "safe_asset": "SHY",
        "cash_proxy": "BIL",
    },
}

# ==================================================
# ETF LABELS
# ==================================================

ETF_LABELS = {
    # Core equity
    "SPY":  "U.S. Equity",
    "QQQ":  "Nasdaq / AI-heavy Growth",
    "IWM":  "U.S. Small Cap",
    "EFA":  "International Developed",
    "EEM":  "Emerging Markets",
    "VXUS": "Global ex-U.S. Equity",

    # Sectors (GICS)
    "XLB":  "Materials",
    "XLE":  "Energy",
    "XLF":  "Financials",
    "XLI":  "Industrials",
    "XLK":  "Information Technology",
    "XLP":  "Consumer Staples",
    "XLU":  "Utilities",
    "XLV":  "Health Care",
    "XLY":  "Consumer Discretionary",
    "XLC":  "Communication Services",
    "XLRE": "Real Estate",

    # Semiconductors
    "SOXX": "Semiconductors (Core)",
    "SMH":  "Semiconductors (Core Alt)",

    # Bonds & fixed income
    "AGG":  "U.S. Aggregate Bonds",
    "SHY":  "Short-Term Treasuries",
    "IEF":  "Intermediate Treasuries",
    "TLT":  "Long Treasuries",
    "TIP":  "Inflation-Protected Treasuries",
    "TIPS": "Inflation Protected (Alt)",
    "HYG":  "High Yield Corporate",
    "LQD":  "Investment Grade Corporate",
    "EMB":  "Emerging Market Bonds",
    "PFF":  "Preferred Stock",
    "BIL":  "T-Bills (Cash Proxy)",
    "BND":  "Total U.S. Bond Market",

    # Commodities
    "GLD":  "Gold",
    "SLV":  "Silver",
    "USO":  "Oil",
    "UNG":  "Natural Gas",
    "DBA":  "Agriculture",
    "DBC":  "Diversified Commodities",
    "PDBC": "Commodities (Tax Efficient)",
    "CPER": "Copper",

    # Real assets
    "VNQ":  "U.S. Real Estate",

    # Currency
    "UUP":  "U.S. Dollar Index",

    # Dividend & income
    "VYM":  "High Dividend",
    "DVY":  "Dividend Select",
    "SCHD": "Dividend Growth",

    # Thematic / innovation
    "ARKK": "Disruptive Innovation",
    "HACK": "Cybersecurity (Legacy)",
    "CIBR": "Cybersecurity",
    "BOTZ": "Robotics & AI",
    "ICLN": "Clean Energy",
    "FINX": "Fintech",
    "HERO": "Video Games & Esports",
}

# ==================================================
# STRATEGY DEFAULTS
# ==================================================

DEFAULTS = {
    # Mode
    "strategy_mode": "Broad Rotation",

    # Signal
    "signal_method": "12M",

    # Holdings
    "top_n": 3,

    # Weighting
    "weighting_method": "Equal Weight",
    "vol_window": 21,

    # Absolute momentum filter
    "abs_filter": "Score > Cash Proxy",

    # Safe harbor
    "safe_asset": "SHY",
    "cash_proxy": "BIL",

    # Transaction costs (0.1%)
    "transaction_cost": 0.001,

    # Backtest window
    "start_date": "2006-01-01",
    "end_date":   "2025-12-31",

    # Benchmarks
    "benchmarks": ["SPY Buy & Hold", "60/40 SPY-AGG"],

    # Drawdown guardrail
    "guardrail_enabled": False,
    "guardrail_threshold": 0.10,

    # Inflation toggle
    "show_real_returns": False,

    # Alert thresholds (for UX, not trading rules)
    "alert_threshold": 0.06,
    "exit_threshold":  0.10,
}

# ==================================================
# PERFORMANCE METRICS TO DISPLAY
# ==================================================

METRICS = [
    "CAGR",
    "Annualized Volatility",
    "Sharpe Ratio",
    "Sortino Ratio",
    "Max Drawdown",
    "Calmar Ratio",
    "Monthly Win Rate",
    "Number of Trades",
]

# ==================================================
# CHART TABS
# ==================================================

CHART_TABS = [
    "Equity Curve",
    "Drawdown",
    "Allocation History",
    "Rolling 12M Returns",
    "Weighting Comparison",
]

# ==================================================
# DATA SETTINGS
# ==================================================

DATA = {
    "cache_dir": "data/cache/",
    "cache_expiry_hours": 24,
    "min_history_months": 15,
    "fred_cpi_series": "CPIAUCSL",
}

# ==================================================
# UNIVERSE DESCRIPTIONS
# ==================================================

UNIVERSE_DESCRIPTIONS = {
    "GEM / Research": (
        "Gary Antonacci-style Global Equity Momentum — "
        "U.S. vs international developed plus bonds as a safe harbor."
    ),
    "Broad Rotation": (
        "Multi-asset rotation across U.S. large, Nasdaq/AI, small cap, "
        "global ex-U.S., long duration, gold, energy, health care, and semiconductors."
    ),
    "Sector Rotation": (
        "Rotates across all 11 U.S. equity sectors plus a dedicated semiconductors sleeve. "
        "Always stays within equities."
    ),
    "Global Macro": (
        "Global diversification across U.S. and ex-U.S. equities, emerging markets, "
        "duration, diversified commodities, REITs, and the U.S. dollar."
    ),
    "Thematic / Innovation": (
        "High-conviction thematic ETFs tied to semiconductors, AI, robotics, cybersecurity, "
        "clean energy, fintech, and disruptive innovation."
    ),
    "Commodities": (
        "Pure commodity rotation across precious metals, energy, agriculture, "
        "diversified baskets, and industrial metals like copper."
    ),
    "Dividend & Income": (
        "Income-focused rotation across dividend ETFs, preferreds, high yield, "
        "investment-grade credit, and REITs."
    ),
}

# ==================================================
# APP SETTINGS
# ==================================================

APP = {
    "title": "Momentum Lab",
    "subtitle": "Rules-Based ETF Momentum Strategy | Backtest & Monitor",
    "theme": "light",
    "disclaimer": (
        "This app is for educational and informational purposes only. "
        "It does not constitute personalized investment advice. "
        "Past performance does not guarantee future results. "
        "Consult a qualified financial professional before making "
        "investment decisions."
    ),
}
