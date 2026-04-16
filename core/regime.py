"""
core/regime.py — XU100 market regime detection.

Regime is determined from the LAST bar of a DataFrame that already
contains EMA20 and EMA50 columns (produced by core.indicators.calculate_all).

  BULL   : close > EMA50  AND  EMA20 > EMA50  (uptrend, momentum)
  BEAR   : close < EMA50  AND  EMA20 < EMA50  (downtrend, momentum)
  NEUTRAL: neither

Usage:
    from core.indicators import calculate_all
    from core.regime import detect_regime

    df_xu100 = calculate_all(ohlcv.df)
    regime   = detect_regime(df_xu100)   # "BULL" | "NEUTRAL" | "BEAR"
"""
from __future__ import annotations

import pandas as pd


def detect_regime(df: pd.DataFrame) -> str:
    """
    Return the market regime at the last bar of df.

    Expects EMA20 and EMA50 columns.  Column 'close' or 'Close' for price.
    Falls back to 'NEUTRAL' on any missing data.
    """
    if df is None or df.empty:
        return "NEUTRAL"
    if "EMA20" not in df.columns or "EMA50" not in df.columns:
        return "NEUTRAL"

    last  = df.iloc[-1]
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])

    # Support both lower-case and Title-case column names
    if "close" in df.columns:
        close = float(last["close"])
    elif "Close" in df.columns:
        close = float(last["Close"])
    else:
        return "NEUTRAL"

    if close > ema50 and ema20 > ema50:
        return "BULL"
    if close < ema50 and ema20 < ema50:
        return "BEAR"
    return "NEUTRAL"


def detect_regime_series(df: pd.DataFrame) -> "pd.Series":
    """
    Return a date-indexed Series of regime strings for every bar in df.

    Used by the backtester to assign a regime to each historical signal date.
    Requires EMA20 and EMA50 columns.
    """
    if df is None or df.empty or "EMA20" not in df.columns or "EMA50" not in df.columns:
        return pd.Series(dtype=str)

    close_col = "close" if "close" in df.columns else "Close"
    if close_col not in df.columns:
        return pd.Series(dtype=str)

    close = df[close_col]
    ema20 = df["EMA20"]
    ema50 = df["EMA50"]

    bull = (close > ema50) & (ema20 > ema50)
    bear = (close < ema50) & (ema20 < ema50)

    regime = pd.Series("NEUTRAL", index=df.index)
    regime[bull] = "BULL"
    regime[bear] = "BEAR"
    return regime
