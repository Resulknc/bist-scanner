"""
strategies/intraday/indicators.py — Intraday-specific technical indicators.

Builds on top of core.indicators.calculate_all() and adds:
  VWAP, EMA9, EMA21, Stochastic K/D
"""
from __future__ import annotations

import logging

import pandas as pd
import pandas_ta as ta

from core.indicators import calculate_all

logger = logging.getLogger(__name__)


def calculate_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Volume Weighted Average Price — resets per trading day.

    VWAP = cumsum(typical_price × volume) / cumsum(volume)
    typical_price = (High + Low + Close) / 3

    Falls back to a 20-bar rolling VWAP when the index has no date component.
    """
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    tp_vol = typical_price * df["volume"]
    vwap = pd.Series(index=df.index, dtype=float, name="VWAP")

    try:
        date_idx = df.index.date
        for date in pd.unique(date_idx):
            mask   = date_idx == date
            cum_tv = tp_vol[mask].cumsum()
            cum_v  = df["volume"][mask].cumsum().replace(0, float("nan"))
            vwap[mask] = (cum_tv / cum_v).values
    except Exception:
        window = min(20, len(df))
        vwap   = tp_vol.rolling(window).sum() / df["volume"].rolling(window).sum()

    return vwap.ffill()


def calculate_ema9(df: pd.DataFrame) -> pd.Series:
    """EMA9 — short-term momentum indicator."""
    return ta.ema(df["close"], length=9)


def calculate_ema21(df: pd.DataFrame) -> pd.Series:
    """EMA21 — medium-term trend indicator."""
    return ta.ema(df["close"], length=21)


def calculate_stochastic(
    df: pd.DataFrame,
    k_period: int = 14,
    d_period: int = 3,
) -> pd.DataFrame:
    """
    Stochastic Oscillator (faster than RSI for intraday).
    Returns a DataFrame with columns K and D.
    """
    result = pd.DataFrame(index=df.index)
    try:
        stoch = ta.stoch(df["high"], df["low"], df["close"], k=k_period, d=d_period)
        if stoch is not None and not stoch.empty:
            k_col       = [c for c in stoch.columns if c.startswith("STOCHk")][0]
            d_col       = [c for c in stoch.columns if c.startswith("STOCHd")][0]
            result["K"] = stoch[k_col]
            result["D"] = stoch[d_col]
        else:
            result["K"] = float("nan")
            result["D"] = float("nan")
    except Exception as exc:
        logger.warning("Stochastic calculation failed: %s", exc)
        result["K"] = float("nan")
        result["D"] = float("nan")
    return result


def calculate_intraday_all(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all intraday indicators and return an enriched DataFrame.

    Starts from core.indicators.calculate_all() (RSI, MACD, EMA20/50/200,
    BB, ATR, Volume_Ratio), then appends intraday-specific columns:
    VWAP, EMA9, EMA21, STOCH_K, STOCH_D.
    """
    if df.empty:
        return df

    df = calculate_all(df)

    df["VWAP"]    = calculate_vwap(df)
    df["EMA9"]    = calculate_ema9(df)
    df["EMA21"]   = calculate_ema21(df)
    stoch         = calculate_stochastic(df)
    df["STOCH_K"] = stoch["K"]
    df["STOCH_D"] = stoch["D"]

    return df
