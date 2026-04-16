"""
strategies/intraday/signals.py — Intraday signal pattern detectors.

Each detector returns a dict:
  detected  : bool
  direction : "bullish" | "bearish" | "neutral"
  strength  : float  (0.0 – 1.0)
  reason    : str    (human-readable)
"""
from __future__ import annotations

import pandas as pd

# ── Signal type labels ────────────────────────────────────────────────────────

INTRADAY_SIGNAL_TYPES = [
    "VWAP_BOUNCE",    # Price touched VWAP and bounced — most reliable
    "EMA9_CROSS",     # EMA9 crossed above EMA21
    "INTRADAY_BREAK", # Key level break with volume surge
    "MOMENTUM_SURGE", # Strong price + volume move in short time
    "STOCH_OVERSOLD", # Stochastic bouncing from oversold zone
]


# ─────────────────────────────────────────────────────────────────────────────


def detect_vwap_bounce(df: pd.DataFrame, config) -> dict:
    """
    Bullish: Price dipped below VWAP on the last 3 bars and recovered above.
    Bearish: Price pushed above VWAP and rejected back below.
    """
    _none = {"detected": False, "direction": "neutral", "strength": 0.0, "reason": ""}

    required = {"VWAP", "close", "low", "high"}
    if not required.issubset(df.columns) or len(df) < 3:
        return _none

    last  = df.iloc[-1]
    prev  = df.iloc[-2]
    prev2 = df.iloc[-3]

    close = float(last["close"])
    vwap  = float(last["VWAP"])

    if pd.isna(vwap):
        return _none

    # Bullish bounce: one of the last 3 bars touched below VWAP, current is above
    touched_below = (
        float(prev["low"])  < float(prev["VWAP"])  or
        float(prev2["low"]) < float(prev2["VWAP"])
    )
    if close > vwap and touched_below:
        vwap_dist = (close - vwap) / vwap
        strength  = min(1.0, 0.5 + vwap_dist * 20)
        return {
            "detected":  True,
            "direction": "bullish",
            "strength":  round(strength, 2),
            "reason":    f"VWAP bounce (close={close:.2f} > vwap={vwap:.2f})",
        }

    # Bearish rejection: touched above VWAP and fell back below
    touched_above = (
        float(prev["high"])  > float(prev["VWAP"])  or
        float(prev2["high"]) > float(prev2["VWAP"])
    )
    if close < vwap and touched_above:
        return {
            "detected":  True,
            "direction": "bearish",
            "strength":  0.6,
            "reason":    f"VWAP rejection (close={close:.2f} < vwap={vwap:.2f})",
        }

    return _none


def detect_ema9_cross(df: pd.DataFrame) -> dict:
    """
    Bullish: EMA9 crossed above EMA21 in the last 2 bars.
    'fresh' = happened on the very last bar.
    """
    _none = {"detected": False, "direction": "neutral", "strength": 0.0,
             "reason": "", "fresh": False}

    required = {"EMA9", "EMA21"}
    if not required.issubset(df.columns) or len(df) < 3:
        return _none

    last = df.iloc[-1]
    prev = df.iloc[-2]

    e9_now, e21_now = float(last["EMA9"]), float(last["EMA21"])
    e9_prev, e21_prev = float(prev["EMA9"]), float(prev["EMA21"])

    if any(pd.isna(v) for v in [e9_now, e21_now, e9_prev, e21_prev]):
        return _none

    # Bullish cross: EMA9 was below EMA21 and crossed above
    if e9_prev <= e21_prev and e9_now > e21_now:
        return {
            "detected":  True,
            "direction": "bullish",
            "strength":  1.0,
            "reason":    "EMA9 crossed above EMA21 (fresh)",
            "fresh":     True,
        }

    # Already above — still bullish but not fresh
    if e9_now > e21_now:
        gap_pct = (e9_now - e21_now) / e21_now if e21_now != 0 else 0
        strength = min(1.0, 0.4 + gap_pct * 10)
        return {
            "detected":  True,
            "direction": "bullish",
            "strength":  round(strength, 2),
            "reason":    f"EMA9 above EMA21 (gap={gap_pct*100:.2f}%)",
            "fresh":     False,
        }

    return _none


def detect_intraday_break(df: pd.DataFrame, config) -> dict:
    """
    Bullish: Close broke above the highest high of the last 20 bars with volume surge.
    """
    _none = {"detected": False, "direction": "neutral", "strength": 0.0, "reason": ""}

    if len(df) < 21:
        return _none

    required = {"high", "low", "close", "Volume_Ratio"}
    if not required.issubset(df.columns):
        return _none

    last    = df.iloc[-1]
    history = df.iloc[-21:-1]

    close        = float(last["close"])
    vol_ratio    = float(last["Volume_Ratio"]) if not pd.isna(last["Volume_Ratio"]) else 0.0
    recent_high  = float(history["high"].max())
    recent_low   = float(history["low"].min())

    # Upside breakout with volume confirmation
    if close > recent_high and vol_ratio > 1.5:
        strength = min(1.0, 0.6 + (vol_ratio - 1.5) * 0.2)
        return {
            "detected":  True,
            "direction": "bullish",
            "strength":  round(strength, 2),
            "reason":    f"Break above 20-bar high ({recent_high:.2f}) vol={vol_ratio:.2f}x",
        }

    return _none


def detect_momentum_surge(df: pd.DataFrame) -> dict:
    """
    Bullish: In the last 3 bars:
      - Price moved +1.5% or more
      - Volume > 2× average
      - RSI > 50
    """
    _none = {"detected": False, "direction": "neutral", "strength": 0.0, "reason": ""}

    required = {"close", "Volume_Ratio", "RSI"}
    if not required.issubset(df.columns) or len(df) < 4:
        return _none

    last      = df.iloc[-1]
    base      = df.iloc[-4]

    close_now  = float(last["close"])
    close_base = float(base["close"])
    vol_ratio  = float(last["Volume_Ratio"]) if not pd.isna(last["Volume_Ratio"]) else 0.0
    rsi        = float(last["RSI"])          if not pd.isna(last["RSI"])          else 0.0

    if close_base <= 0:
        return _none

    pct_move = (close_now - close_base) / close_base * 100

    if pct_move >= 1.5 and vol_ratio >= 2.0 and rsi > 50:
        strength = min(1.0, 0.5 + pct_move / 10 + (vol_ratio - 2.0) * 0.1)
        return {
            "detected":  True,
            "direction": "bullish",
            "strength":  round(strength, 2),
            "reason":    f"Momentum surge: +{pct_move:.1f}% vol={vol_ratio:.1f}x RSI={rsi:.0f}",
        }

    return _none


def detect_stoch_oversold(df: pd.DataFrame) -> dict:
    """
    Bullish: Stochastic K was below 20 and just crossed above D (bullish reversal).
    """
    _none = {"detected": False, "direction": "neutral", "strength": 0.0, "reason": ""}

    required = {"STOCH_K", "STOCH_D"}
    if not required.issubset(df.columns) or len(df) < 3:
        return _none

    last = df.iloc[-1]
    prev = df.iloc[-2]

    k_now  = float(last["STOCH_K"]) if not pd.isna(last["STOCH_K"]) else float("nan")
    d_now  = float(last["STOCH_D"]) if not pd.isna(last["STOCH_D"]) else float("nan")
    k_prev = float(prev["STOCH_K"]) if not pd.isna(prev["STOCH_K"]) else float("nan")
    d_prev = float(prev["STOCH_D"]) if not pd.isna(prev["STOCH_D"]) else float("nan")

    if any(pd.isna(v) for v in [k_now, d_now, k_prev, d_prev]):
        return _none

    # Cross from oversold: K was below D and below 20, now K > D
    if k_prev < d_prev and k_prev < 25 and k_now > d_now:
        strength = min(1.0, 0.5 + (25 - min(k_prev, 20)) / 25)
        return {
            "detected":  True,
            "direction": "bullish",
            "strength":  round(strength, 2),
            "reason":    f"Stoch oversold cross: K={k_now:.1f} > D={d_now:.1f} (K was {k_prev:.1f})",
        }

    return _none
