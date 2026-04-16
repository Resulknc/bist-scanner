"""
core/indicators.py — Pure technical indicator calculations.

No project imports — only pandas and pandas-ta.
All functions take a DataFrame and return the same DataFrame
with additional columns appended (in-place copy).
"""
from __future__ import annotations

import logging

import pandas as pd
import pandas_ta as ta

logger = logging.getLogger(__name__)


def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Append RSI column."""
    df["RSI"] = ta.rsi(df["close"], length=period)
    return df


def calculate_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """Append MACD, MACD_Signal, MACD_Hist columns."""
    macd = ta.macd(df["close"], fast=fast, slow=slow, signal=signal)
    df["MACD"]        = macd[f"MACD_{fast}_{slow}_{signal}"]
    df["MACD_Signal"] = macd[f"MACDs_{fast}_{slow}_{signal}"]
    df["MACD_Hist"]   = macd[f"MACDh_{fast}_{slow}_{signal}"]
    return df


def calculate_ema(
    df: pd.DataFrame,
    periods: list[int] | None = None,
) -> pd.DataFrame:
    """Append EMA{period} columns (default: 20, 50, 200)."""
    for p in (periods or [20, 50, 200]):
        df[f"EMA{p}"] = ta.ema(df["close"], length=p)
    return df


def calculate_bollinger(
    df: pd.DataFrame,
    period: int = 20,
    std: float = 2.0,
) -> pd.DataFrame:
    """Append BB_Upper, BB_Lower, BB_Width columns."""
    bb     = ta.bbands(df["close"], length=period, std=std)
    prefix = f"_{period}_{std}_{std}"
    df["BB_Upper"] = bb[f"BBU{prefix}"]
    df["BB_Lower"] = bb[f"BBL{prefix}"]
    df["BB_Width"] = bb[f"BBB{prefix}"]
    return df


def calculate_volume_metrics(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    """Append Volume_MA20, Volume_Ratio, Volume_ZScore columns."""
    vol_mean            = df["volume"].rolling(window=length).mean()
    vol_std             = df["volume"].rolling(window=length).std()
    df["Volume_MA20"]   = vol_mean
    df["Volume_Ratio"]  = df["volume"] / vol_mean
    df["Volume_ZScore"] = (df["volume"] - vol_mean) / vol_std
    return df


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Append ATR column."""
    df["ATR"] = ta.atr(df["high"], df["low"], df["close"], length=period)
    return df


def calculate_all(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all indicators and return an enriched copy of the OHLCV DataFrame.

    Args:
        df: Raw OHLCV DataFrame (Open, High, Low, Close, Volume).

    Returns:
        Copy of df with 14 additional indicator columns.
    """
    if df.empty:
        logger.warning("calculate_all: empty DataFrame — skipping.")
        return df

    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]

    df = calculate_rsi(df)
    df = calculate_macd(df)
    df = calculate_ema(df)
    df = calculate_bollinger(df)
    df = calculate_volume_metrics(df)
    df = calculate_atr(df)

    logger.info("Indicators calculated. Shape: %s", df.shape)
    return df
