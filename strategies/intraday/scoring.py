"""
strategies/intraday/scoring.py — Scoring engine for IntradayStrategy.

Weights are tuned for 1H timeframe signals. Score components:
  VWAP position   : 0 – 2.0
  EMA9/21         : 0 – 2.0
  Momentum        : 0 – 2.0
  Volume          : 0 – 2.0
  Signal type     : 0 – 2.0 (bonus from detected pattern)
  ─────────────────────────
  Max raw score   : 10.0
"""
from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from core.models import SignalResult
from strategies.intraday.config import IntradayConfig
from strategies.intraday.signals import (
    detect_ema9_cross,
    detect_intraday_break,
    detect_momentum_surge,
    detect_stoch_oversold,
    detect_vwap_bounce,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Session quality
# ─────────────────────────────────────────────────────────────────────────────

def session_quality_multiplier(hour: int, minute: int = 0) -> float:
    """
    Return session quality factor for BIST market hours (Istanbul time).

    Return values:
      0.0 — block signal entirely (first 15 minutes after open)
      1.0 — full quality (prime session)
      0.5 — reduced quality; caller applies: effective_score = score - 0.5

    Windows (all times Istanbul / Europe/Istanbul):
      10:00–10:15 → 0.0  (opening: wide spreads, order imbalance)
      10:15–12:00 → 1.0  (prime morning session)
      12:00–13:30 → 0.5  (lunch dip — reduced liquidity)
      13:30–16:00 → 1.0  (prime afternoon session)
      16:00–18:10 → 0.5  (closing: stop-hunting, spread widening)
      outside above → 1.0 (market-hours gate in strategy handles this)
    """
    t = hour * 60 + minute

    OPEN_BLOCK_START = 10 * 60       # 10:00
    OPEN_BLOCK_END   = 10 * 60 + 15  # 10:15
    PRIME1_END       = 12 * 60       # 12:00
    LUNCH_END        = 13 * 60 + 30  # 13:30
    PRIME2_END       = 16 * 60       # 16:00
    CLOSE_END        = 18 * 60 + 10  # 18:10

    if OPEN_BLOCK_START <= t < OPEN_BLOCK_END:
        return 0.0   # hard block
    if OPEN_BLOCK_END <= t < PRIME1_END:
        return 1.0   # prime morning
    if PRIME1_END <= t < LUNCH_END:
        return 0.5   # lunch reduction
    if LUNCH_END <= t < PRIME2_END:
        return 1.0   # prime afternoon
    if PRIME2_END <= t <= CLOSE_END:
        return 0.5   # closing reduction
    return 1.0       # default (market-hours check handles outside-hours)


# ─────────────────────────────────────────────────────────────────────────────
# Score sub-components
# ─────────────────────────────────────────────────────────────────────────────

def _vwap_score(df: pd.DataFrame) -> tuple[float, list[str]]:
    """Price position relative to VWAP. (0–2)"""
    if "VWAP" not in df.columns or len(df) < 2:
        return 0.0, []

    last = df.iloc[-1]
    close = float(last["close"])
    vwap  = float(last["VWAP"]) if not pd.isna(last["VWAP"]) else float("nan")

    if pd.isna(vwap) or vwap == 0:
        return 0.0, []

    pct_above = (close - vwap) / vwap

    if pct_above > 0.01:               # > 1% above VWAP — strong bull
        return 2.0, [f"Price {pct_above*100:.1f}% above VWAP (strong)"]
    if pct_above > 0:                  # just above VWAP
        return 1.0, ["Price above VWAP"]
    if pct_above > -0.005:             # within 0.5% below — near support
        return 0.5, ["Price near VWAP support (within 0.5%)"]
    return 0.0, [f"Price below VWAP ({pct_above*100:.1f}%)"]


def _ema9_21_score(df: pd.DataFrame) -> tuple[float, list[str]]:
    """EMA9 vs EMA21 trend score. (0–2)"""
    required = {"EMA9", "EMA21", "close"}
    if not required.issubset(df.columns) or len(df) < 3:
        return 0.0, []

    last = df.iloc[-1]
    prev = df.iloc[-2]

    e9  = float(last["EMA9"])  if not pd.isna(last["EMA9"])  else float("nan")
    e21 = float(last["EMA21"]) if not pd.isna(last["EMA21"]) else float("nan")
    e9p = float(prev["EMA9"])  if not pd.isna(prev["EMA9"])  else float("nan")
    e21p= float(prev["EMA21"]) if not pd.isna(prev["EMA21"]) else float("nan")
    close = float(last["close"])

    if any(pd.isna(v) for v in [e9, e21, e9p, e21p]):
        return 0.0, []

    fresh_cross = e9p <= e21p and e9 > e21
    if fresh_cross:
        return 2.0, ["EMA9 crossed above EMA21 (fresh bullish cross)"]
    if e9 > e21 and close > e9:
        return 2.0, [f"Price > EMA9 > EMA21 (intraday uptrend)"]
    if e9 > e21:
        return 1.0, ["EMA9 above EMA21 (bullish alignment)"]
    if e9p > e21p and e9 <= e21:     # just crossed bearish
        return 0.0, ["EMA9 bearish cross — penalty"]
    return 0.0, []


def _momentum_score(df: pd.DataFrame) -> tuple[float, list[str]]:
    """RSI + Stochastic combined momentum score. (0–2)"""
    if len(df) < 2:
        return 0.0, []

    last = df.iloc[-1]
    prev = df.iloc[-2]

    rsi    = float(last["RSI"])     if "RSI"     in df.columns and not pd.isna(last["RSI"])     else float("nan")
    stoch_k = float(last["STOCH_K"]) if "STOCH_K" in df.columns and not pd.isna(last["STOCH_K"]) else float("nan")
    stoch_d = float(last["STOCH_D"]) if "STOCH_D" in df.columns and not pd.isna(last["STOCH_D"]) else float("nan")

    score      = 0.0
    conditions = []

    # RSI component (0–1)
    if not pd.isna(rsi):
        if 50 <= rsi <= 65:          # ideal momentum zone
            score += 1.0
            conditions.append(f"RSI in momentum zone ({rsi:.0f})")
        elif 40 <= rsi < 50:         # building momentum
            score += 0.5
            conditions.append(f"RSI building momentum ({rsi:.0f})")
        elif rsi > 65:               # overbought risk
            score += 0.0
            conditions.append(f"RSI overbought risk ({rsi:.0f})")

    # Stochastic component (0–1)
    if not pd.isna(stoch_k) and not pd.isna(stoch_d):
        stoch_k_prev = float(prev["STOCH_K"]) if not pd.isna(prev["STOCH_K"]) else float("nan")
        stoch_d_prev = float(prev["STOCH_D"]) if not pd.isna(prev["STOCH_D"]) else float("nan")

        if not pd.isna(stoch_k_prev) and not pd.isna(stoch_d_prev):
            cross_up = stoch_k_prev < stoch_d_prev and stoch_k > stoch_d
            if cross_up and stoch_k < 80:
                score += 1.0
                conditions.append(f"Stoch bullish cross K={stoch_k:.0f}")
            elif stoch_k > 50 and stoch_k > stoch_d:
                score += 0.5
                conditions.append(f"Stoch bullish K={stoch_k:.0f}>D={stoch_d:.0f}")

    return min(2.0, score), conditions


def _volume_score(df: pd.DataFrame) -> tuple[float, list[str]]:
    """Volume ratio score — same scale as swing. (0–2)"""
    if "Volume_Ratio" not in df.columns or len(df) < 1:
        return 0.0, []

    last  = df.iloc[-1]
    ratio = float(last["Volume_Ratio"]) if not pd.isna(last["Volume_Ratio"]) else 0.0

    if ratio > 2.5:
        return 2.0, [f"Volume surge (ratio={ratio:.2f} >2.5)"]
    if ratio > 2.0:
        return 1.5, [f"High volume (ratio={ratio:.2f} >2.0)"]
    if ratio > 1.5:
        return 1.0, [f"Above-avg volume (ratio={ratio:.2f} >1.5)"]
    if ratio > 1.0:
        return 0.5, [f"Slightly above-avg volume (ratio={ratio:.2f} >1.0)"]
    return 0.0, []


def _signal_type_score(
    df: pd.DataFrame,
    config: IntradayConfig,
) -> tuple[float, str, list[str]]:
    """
    Run all signal detectors; return (bonus_score, signal_type_label, conditions).
    Only the highest-priority detected signal is used.
    """
    checks = [
        ("VWAP_BOUNCE",    detect_vwap_bounce(df, config),    2.0),
        ("EMA9_CROSS",     detect_ema9_cross(df),             2.0),
        ("INTRADAY_BREAK", detect_intraday_break(df, config), 1.5),
        ("MOMENTUM_SURGE", detect_momentum_surge(df),         1.5),
        ("STOCH_OVERSOLD", detect_stoch_oversold(df),         1.0),
    ]

    for stype, result, max_bonus in checks:
        if result["detected"] and result["direction"] == "bullish":
            bonus = round(max_bonus * result["strength"], 2)
            return bonus, stype, [f"{stype}: {result['reason']} (+{bonus:.2f})"]

    return 0.0, "WEAK", []


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def calculate_intraday_score(
    df:     pd.DataFrame,
    ticker: str,
    config: IntradayConfig,
) -> SignalResult:
    """
    Score an intraday-enriched DataFrame and return a SignalResult.
    Expects df to have been processed by calculate_intraday_all().
    """
    blacklist_set = set(t + ".IS" for t in config.blacklist) | set(config.blacklist)
    if ticker in blacklist_set:
        return _empty_result(ticker, signal_type="BLACKLISTED")

    # Need minimum rows for meaningful intraday analysis
    required_cols = ["RSI", "MACD", "ATR", "Volume_Ratio"]
    df_clean = df.dropna(subset=[c for c in required_cols if c in df.columns])
    if df_clean.empty or len(df_clean) < 5:
        return _empty_result(ticker, signal_type="NONE")

    # Hacim güvenilirlik kontrolü — 0 veya çok düşükse sinyal üretme
    last_vol = df_clean["volume"].iloc[-1] if "volume" in df_clean.columns else 0
    last_vr  = df_clean["Volume_Ratio"].iloc[-1] if "Volume_Ratio" in df_clean.columns else 0.0
    if last_vol == 0 or (not pd.isna(last_vr) and float(last_vr) < 0.01):
        logger.warning("Hacim verisi güvenilmez, sinyal üretilmiyor: %s", ticker)
        return _empty_result(ticker, signal_type="NO_VOLUME")

    # RSI aşırı alım filtresi — canlı veriden doğrulandı (%16 başarı RSI>70)
    if "RSI" in df_clean.columns:
        rsi_now = float(df_clean["RSI"].iloc[-1])
        if pd.notna(rsi_now) and rsi_now > config.rsi_overbought_filter:
            logger.info(
                "%s RSI aşırı alım (%.1f > %.1f) — sinyal reddedildi",
                ticker, rsi_now, config.rsi_overbought_filter,
            )
            return _empty_result(ticker, signal_type="RSI_OVERBOUGHT")

    vwap_sc,   vwap_cond   = _vwap_score(df_clean)
    ema_sc,    ema_cond    = _ema9_21_score(df_clean)
    mom_sc,    mom_cond    = _momentum_score(df_clean)
    vol_sc,    vol_cond    = _volume_score(df_clean)
    sig_sc,    signal_type, sig_cond = _signal_type_score(df_clean, config)

    raw_score = vwap_sc + ema_sc + mom_sc + vol_sc + sig_sc
    score     = round(max(0.0, min(10.0, raw_score)), 2)

    all_conditions = vwap_cond + ema_cond + mom_cond + vol_cond + sig_cond

    last   = df_clean.iloc[-1]
    close  = round(float(last["close"]), 2)
    atr    = round(float(last["ATR"]), 4) if "ATR" in last and not pd.isna(last["ATR"]) else 0.0

    if atr > 0:
        stop_loss   = round(close - config.atr_stop_multiplier    * atr, 2)
        target_1    = round(close + config.atr_target1_multiplier * atr, 2)
        target_2    = round(close + config.atr_target2_multiplier * atr, 2)
        risk        = close - stop_loss
        risk_reward = round((target_1 - close) / risk, 2) if risk > 0 else 0.0
    else:
        stop_loss   = round(close * 0.98, 2)
        target_1    = round(close * 1.02, 2)
        target_2    = round(close * 1.04, 2)
        risk_reward = 1.0

    rsi    = round(float(last["RSI"]),  2) if "RSI"  in last and not pd.isna(last["RSI"])  else 0.0
    macd   = round(float(last["MACD"]), 4) if "MACD" in last and not pd.isna(last["MACD"]) else 0.0
    vr     = round(float(last["Volume_Ratio"]), 4) if "Volume_Ratio" in last and not pd.isna(last["Volume_Ratio"]) else 0.0
    ema20  = round(float(last["EMA20"]), 2) if "EMA20" in last and not pd.isna(last["EMA20"]) else 0.0
    ema50  = round(float(last["EMA50"]), 2) if "EMA50" in last and not pd.isna(last["EMA50"]) else 0.0

    signal_date = last.name.strftime("%Y-%m-%d %H:%M") if hasattr(last.name, "strftime") else str(last.name)

    logger.info(
        "Intraday signal %s: score=%.2f type=%s",
        ticker, score, signal_type,
    )

    return SignalResult(
        ticker=ticker,
        score=score,
        signal_type=signal_type,
        rsi=rsi,
        macd=macd,
        close=close,
        volume_ratio=vr,
        atr=atr,
        stop_loss=stop_loss,
        target_1=target_1,
        target_2=target_2,
        risk_reward=risk_reward,
        ema20=ema20,
        ema50=ema50,
        triggered_conditions=all_conditions,
        timestamp=datetime.now(),
        signal_date=signal_date,
    )


def _empty_result(ticker: str, signal_type: str = "NONE") -> SignalResult:
    return SignalResult(
        ticker=ticker,
        score=0.0,
        signal_type=signal_type,
        rsi=0.0, macd=0.0, close=0.0, volume_ratio=0.0, atr=0.0,
        stop_loss=0.0, target_1=0.0, target_2=0.0, risk_reward=0.0,
        ema20=0.0, ema50=0.0,
        triggered_conditions=[],
        timestamp=datetime.now(),
        signal_date="",
    )
