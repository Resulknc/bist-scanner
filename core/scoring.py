"""
core/scoring.py — Signal scoring engine for BIST Scanner.

Migration of signal_engine.py into the new core architecture.
All configuration is injected via function parameters — no imports from the
project config module.

Public API:
    calculate_score(...) -> SignalResult
"""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from core.models import PatternResult, SignalResult

# ---------------------------------------------------------------------------
# Pattern bonus table (backtest-calibrated, 2026-03)
# ---------------------------------------------------------------------------
# CHANNEL / ENGULFING are resolved to directional keys before lookup.
# Keys: display names used in backtest.ALL_PATTERNS.

PATTERN_BONUSES: dict[str, float] = {
    "CUP_AND_HANDLE":              2.0,   # %67 başarı — en yüksek
    "SYMMETRICAL_TRIANGLE":        1.8,   # %62 başarı
    "DESCENDING_CHANNEL":          1.5,   # %54 başarı
    "INVERSE_HEAD_AND_SHOULDERS":  1.5,   # %46 ama yüksek getiri
    "HEAD_AND_SHOULDERS":          1.3,   # %52 başarı
    "DOUBLE_TOP":                  1.2,   # %51 başarı
    "DOUBLE_BOTTOM":               1.0,   # %46 başarı
    "ASCENDING_CHANNEL":           1.0,   # %47 başarı
    "BULLISH_ENGULFING":           2.5,   # %50 başarı — bonus artırıldı
    "BEARISH_ENGULFING":           0.5,
}


def _pattern_display_key(p: PatternResult) -> str:
    """Map PatternResult to a display key matching PATTERN_BONUSES."""
    if p.pattern == "CHANNEL":
        return "ASCENDING_CHANNEL" if p.signal == "bullish" else "DESCENDING_CHANNEL"
    if p.pattern == "ENGULFING":
        return "BULLISH_ENGULFING" if p.signal == "bullish" else "BEARISH_ENGULFING"
    return p.pattern


def _confidence_multiplier(confidence: float) -> float:
    if confidence >= 0.8:
        return 1.5
    if confidence >= 0.6:
        return 1.0
    return 0.5

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Score components
# ---------------------------------------------------------------------------

def _small_cap_stop_adjustment(
    df: pd.DataFrame,
    small_cap_atr_adjustment: float,
    small_cap_range_threshold: float,
) -> tuple[float, str]:
    """
    Returns (extra_stop_multiplier, condition_message) when the ticker looks like
    a wide-spread small cap.

    Condition: avg_daily_range_pct < small_cap_range_threshold × ATR_pct
      avg_daily_range_pct = mean((High − Low) / Close) over last 30 bars
      ATR_pct             = ATR / Close at last bar

    When triggered, the caller widens the stop-loss by adding extra_stop_multiplier
    to atr_stop_multiplier, making the stop less likely to be hit by noise.
    """
    if small_cap_atr_adjustment <= 0 or len(df) < 30:
        return 0.0, ""

    close_col = "close" if "close" in df.columns else "Close"
    high_col  = "high"  if "high"  in df.columns else "High"
    low_col   = "low"   if "low"   in df.columns else "Low"

    if not all(c in df.columns for c in [close_col, high_col, low_col, "ATR"]):
        return 0.0, ""

    tail  = df.tail(30)
    last  = df.iloc[-1]
    close = float(last[close_col])
    atr   = float(last["ATR"]) if pd.notna(last["ATR"]) else 0.0

    if close <= 0 or atr <= 0:
        return 0.0, ""

    avg_range_pct = float(((tail[high_col] - tail[low_col]) / tail[close_col]).mean())
    atr_pct       = atr / close

    if avg_range_pct < small_cap_range_threshold * atr_pct:
        msg = (
            f"Small cap spread protection: "
            f"avg_range {avg_range_pct:.3f} < "
            f"{small_cap_range_threshold}×ATR_pct {atr_pct:.3f} "
            f"→ stop_mult +{small_cap_atr_adjustment}"
        )
        return small_cap_atr_adjustment, msg

    return 0.0, ""


def _score_rsi(row: pd.Series) -> tuple[float, list[str]]:
    rsi = row["RSI"]
    conditions = []
    score = 0.0

    if rsi < 30:
        score = 2.0
        conditions.append("RSI oversold (<30)")
    elif rsi < 40:
        score = 1.0
        conditions.append("RSI near oversold (30-40)")
    elif rsi < 50:
        score = 0.5
        conditions.append("RSI below midline (40-50)")

    return score, conditions


def _score_macd(df: pd.DataFrame) -> tuple[float, list[str]]:
    if len(df) < 3:
        return 0.0, []

    last  = df.iloc[-1]
    prev  = df.iloc[-2]
    prev2 = df.iloc[-3]
    conditions = []
    score = 0.0

    # Bullish crossover: MACD crossed above Signal on last candle
    macd_cross  = (prev["MACD"] < prev["MACD_Signal"]) and (last["MACD"] >= last["MACD_Signal"])
    hist_turn   = prev["MACD_Hist"] < 0 and last["MACD_Hist"] >= 0
    hist_rising = last["MACD_Hist"] > prev["MACD_Hist"] > prev2["MACD_Hist"]

    if macd_cross:
        score = 2.0
        conditions.append("MACD bullish crossover")
    elif hist_turn:
        score = 1.5
        conditions.append("MACD histogram turned positive")
    elif hist_rising:
        score = 1.0
        conditions.append("MACD histogram rising (2 bars)")
    elif last["MACD"] > 0:
        score = 0.5
        conditions.append("MACD above zero")

    return score, conditions


def _score_ema(
    df: pd.DataFrame,
    xu100_20d_return: float | None = None,
) -> tuple[float, list[str]]:
    if len(df) < 3:
        return 0.0, []

    last  = df.iloc[-1]
    prev  = df.iloc[-2]
    prev2 = df.iloc[-3]
    conditions = []
    score = 0.0

    price = last["close"]
    ema20 = last["EMA20"]
    ema50 = last["EMA50"]

    # EMA20 approaching EMA50 from below (gap shrinking over last 3 bars)
    gap0 = prev2["EMA50"] - prev2["EMA20"]
    gap1 = prev["EMA50"]  - prev["EMA20"]
    gap2 = ema50 - ema20
    ema_converging = gap0 > gap1 > gap2 > 0

    # Outperformance check: stock's 20-day return vs XU100 index drift.
    # If xu100_20d_return is provided and the stock does NOT beat the index,
    # the uptrend bonus is halved (1.0 instead of 2.0) — index-driven move.
    outperforms_xu100 = True   # default: no filter when xu100 data absent
    if xu100_20d_return is not None and len(df) >= 21:
        p_old = float(df["close"].iloc[-21])
        p_now = float(last["close"])
        if p_old > 0:
            stock_20d_ret = (p_now / p_old - 1.0) * 100.0
            outperforms_xu100 = stock_20d_ret > xu100_20d_return

    if price > ema20 and ema20 > ema50:
        if outperforms_xu100:
            score = 2.0
            conditions.append("Price > EMA20 > EMA50 (uptrend, XU100 outperformance)")
        else:
            score = 1.0
            conditions.append("Price > EMA20 > EMA50 (index-driven — no outperformance bonus)")
    elif price > ema20 and ema20 <= ema50:
        if ema_converging:
            score = 1.5
            conditions.append("Price > EMA20, EMA20 converging to EMA50")
        else:
            score = 1.0
            conditions.append("Price > EMA20 but EMA20 < EMA50")
    elif ema_converging:
        score = 0.5
        conditions.append("EMA20 converging toward EMA50")

    return score, conditions


def _score_volume(df: pd.DataFrame) -> tuple[float, list[str]]:
    """
    Volume scoring — original thresholds, with isolated-spike trap filter.

    The isolated-spike filter zeros out a single-bar volume surge (>2.5×) when
    the prior 2 bars were both below average (<1.0×). This is the retail FOMO
    pattern: a solitary spike at an extended price, with no preceding accumulation.
    All other cases use the original ratio-based thresholds unchanged.
    """
    last = df.iloc[-1]
    ratio = float(last["Volume_Ratio"])
    conditions = []

    # Isolated-spike trap filter (only when we have enough history)
    if len(df) >= 3:
        r1 = float(df.iloc[-2]["Volume_Ratio"])
        r2 = float(df.iloc[-3]["Volume_Ratio"])
        if ratio > 2.5 and r1 < 1.0 and r2 < 1.0:
            conditions.append(
                f"Volume isolated spike (ratio={ratio:.2f}×, prev bars below avg) — trap filter"
            )
            return 0.0, conditions

    if ratio > 2.5:
        conditions.append(f"Volume surge (ratio={ratio:.2f} >2.5)")
        return 2.0, conditions
    if ratio > 2.0:
        conditions.append(f"High volume (ratio={ratio:.2f} >2.0)")
        return 1.5, conditions
    if ratio > 1.5:
        conditions.append(f"Above-avg volume (ratio={ratio:.2f} >1.5)")
        return 1.0, conditions
    if ratio > 1.0:
        conditions.append(f"Slightly above-avg volume (ratio={ratio:.2f} >1.0)")
        return 0.5, conditions
    return 0.0, conditions


def _score_bollinger(df: pd.DataFrame) -> tuple[float, list[str], bool, bool]:
    """Returns (score, conditions, is_breakout, is_squeeze)."""
    if len(df) < 10:
        return 0.0, [], False, False

    last = df.iloc[-1]
    conditions = []
    score = 0.0
    is_breakout = False
    is_squeeze  = False

    price = last["close"]
    bb_u  = last["BB_Upper"]
    bb_l  = last["BB_Lower"]
    bb_w  = last["BB_Width"]
    ratio = last["Volume_Ratio"]

    near_lower_pct = (price - bb_l) / bb_l if bb_l != 0 else 1.0
    min_width = df["BB_Width"].iloc[-10:].min()
    at_squeeze = bb_w <= min_width

    if price > bb_u and ratio > 1.8:          # stricter volume filter for BREAKOUT
        score = 2.0
        conditions.append("Price broke BB Upper with volume (breakout)")
        is_breakout = True
    elif price > bb_u and ratio > 1.5:        # volume too weak for true breakout
        score = 1.0
        conditions.append("Price broke BB Upper but volume weak (ratio<1.8)")
    elif price < bb_l:
        score = 2.0
        conditions.append("Price below BB Lower (extreme oversold)")
    elif near_lower_pct <= 0.02:
        score = 1.5
        conditions.append("Price within 2% of BB Lower")
    elif at_squeeze:
        score = 1.0
        conditions.append("BB squeeze (narrowest in 10 bars)")
        is_squeeze = True

    return score, conditions, is_breakout, is_squeeze


def _penalties(df: pd.DataFrame) -> tuple[float, list[str]]:
    if len(df) < 3:
        return 0.0, []

    last  = df.iloc[-1]
    prev  = df.iloc[-2]
    prev2 = df.iloc[-3]
    penalties = 0.0
    conditions = []

    # RSI overbought on a buy signal
    if last["RSI"] > 70:
        penalties -= 0.5
        conditions.append("Penalty: RSI overbought (>70)")

    # Bearish EMA alignment
    if last["close"] < last["EMA20"] < last["EMA50"]:
        penalties -= 0.5
        conditions.append("Penalty: Price < EMA20 < EMA50 (downtrend)")

    # Volume declining while price rising (divergence)
    price_rising   = last["close"] > prev["close"] > prev2["close"]
    volume_falling = last["volume"] < prev["volume"] < prev2["volume"]
    if price_rising and volume_falling:
        penalties -= 0.5
        conditions.append("Penalty: Price rising on declining volume")

    return penalties, conditions


# ---------------------------------------------------------------------------
# Signal type resolver
# ---------------------------------------------------------------------------

def _resolve_signal_type(
    score: float,
    rsi_score: float,
    bb_score: float,
    ema_score: float,
    is_breakout: bool,
    is_squeeze: bool,
    rsi: float,
    disabled_types: set[str],
) -> str:
    if score < 3.0:
        return "NONE"
    if score < 5.0:
        return "WEAK"

    if is_breakout and bb_score >= 2.0:
        return "BREAKOUT"
    if is_squeeze and bb_score >= 1.0:
        return "SQUEEZE"
    if "OVERSOLD_BOUNCE" not in disabled_types and rsi < 40 and rsi_score >= 1.0:
        return "OVERSOLD_BOUNCE"
    if ema_score >= 2.0:
        return "TREND_CONTINUATION"

    return "WEAK"


# ---------------------------------------------------------------------------
# EMA50/EMA200 Golden Cross / Death Cross
# ---------------------------------------------------------------------------

def _calculate_cross_signal(df: pd.DataFrame) -> dict:
    """
    Golden Cross: EMA50 crosses above EMA200.
    Death Cross:  EMA50 crosses below EMA200.
    Scans last 50 bars for the most recent cross.

    Returns:
        golden_cross: bool
        death_cross:  bool
        cross_age:    int   — bars since the cross (-1 = not found)
        cross_type:   str   — "fresh" (<3), "recent" (<20), "old" (>=20), "none"
    """
    _none = {"golden_cross": False, "death_cross": False, "cross_age": -1, "cross_type": "none"}

    if "EMA50" not in df.columns or "EMA200" not in df.columns:
        return _none

    lookback = min(51, len(df) - 1)
    for i in range(1, lookback + 1):
        cur  = df.iloc[-i]
        prev = df.iloc[-(i + 1)]
        if any(pd.isna(v) for v in [cur["EMA50"], cur["EMA200"], prev["EMA50"], prev["EMA200"]]):
            continue

        age = i - 1  # 0 = current bar, 1 = one bar ago, …

        # Golden Cross
        if prev["EMA50"] <= prev["EMA200"] and cur["EMA50"] > cur["EMA200"]:
            ctype = "fresh" if age < 3 else ("recent" if age < 20 else "old")
            return {"golden_cross": True, "death_cross": False, "cross_age": age, "cross_type": ctype}

        # Death Cross
        if prev["EMA50"] >= prev["EMA200"] and cur["EMA50"] < cur["EMA200"]:
            ctype = "fresh" if age < 3 else ("recent" if age < 20 else "old")
            return {"golden_cross": False, "death_cross": True, "cross_age": age, "cross_type": ctype}

    return _none


def _score_cross(cross: dict) -> tuple[float, list[str], bool]:
    """
    Returns (score_delta, conditions, is_golden_fresh).
    is_golden_fresh triggers signal_type override to "GOLDEN_CROSS".
    """
    score      = 0.0
    conditions = []
    is_golden_fresh = False

    age   = cross["cross_age"]
    ctype = cross["cross_type"]
    age_str = f"{age} mum önce" if age >= 0 else ""

    if cross["golden_cross"]:
        if ctype == "fresh":
            score = 2.0
            conditions.append(f"Golden Cross fresh (EMA50>EMA200, {age_str})")
            is_golden_fresh = True
        elif ctype == "recent":
            score = 1.0
            conditions.append(f"Golden Cross recent (EMA50>EMA200, {age_str})")
        else:
            score = 0.3
            conditions.append(f"Golden Cross (EMA50>EMA200, {age_str}, trend desteği)")

    elif cross["death_cross"]:
        if ctype == "fresh":
            score = -2.0
            conditions.append(f"⚠️ Death Cross fresh (EMA50<EMA200, {age_str})")
        elif ctype == "recent":
            score = -1.0
            conditions.append(f"⚠️ Death Cross recent (EMA50<EMA200, {age_str})")
        else:
            score = -0.3
            conditions.append(f"⚠️ Death Cross (EMA50<EMA200, {age_str})")

    return score, conditions, is_golden_fresh


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------

def calculate_score(
    df: pd.DataFrame,
    ticker: str,
    patterns: list,                         # list[PatternResult]
    blacklist: list[str],
    whitelist: list[str],
    disabled_signal_types: list[str],
    high_confidence_patterns: list[str],
    atr_stop_multiplier: float = 1.5,
    atr_target1_multiplier: float = 2.5,
    atr_target2_multiplier: float = 4.0,
    rsi_overbought_filter: float = 70.0,
    xu100_20d_return: float | None = None,  # rolling 20-day mean daily return of XU100 index
    small_cap_atr_adjustment: float = 0.0,  # 0.0 = disabled; >0 widens stop for small caps
    small_cap_range_threshold: float = 2.0,
) -> SignalResult:
    """
    Analyse a fully-enriched OHLCV+indicators DataFrame and return a SignalResult.

    Args:
        df:                       Output of indicator_engine.calculate_all().
        ticker:                   Ticker symbol, e.g. "THYAO.IS".
        patterns:                 Pre-computed list of PatternResult instances.
        blacklist:                Tickers to skip — returns score=0, type=BLACKLISTED.
        whitelist:                Tickers that receive a +0.5 score bonus.
        disabled_signal_types:    Signal type labels that must not be returned.
        high_confidence_patterns: Pattern names that earn the maximum pattern bonus.
        atr_stop_multiplier:      Multiplier for ATR-based stop loss.
        atr_target1_multiplier:   Multiplier for ATR-based target 1.
        atr_target2_multiplier:   Multiplier for ATR-based target 2.

    Returns:
        SignalResult dataclass instance.
    """
    # Build O(1) lookup sets
    blacklist_set   = set(t + ".IS" for t in blacklist) | set(blacklist)
    whitelist_set   = set(t + ".IS" for t in whitelist) | set(whitelist)
    disabled_types  = set(disabled_signal_types)

    # ------------------------------------------------------------------
    # Blacklist check — return minimal result immediately
    # ------------------------------------------------------------------
    if ticker in blacklist_set:
        logger.info("Blacklisted ticker skipped: %s", ticker)
        return SignalResult(
            ticker=ticker,
            score=0.0,
            signal_type="BLACKLISTED",
            rsi=0.0,
            macd=0.0,
            close=0.0,
            volume_ratio=0.0,
            atr=0.0,
            stop_loss=0.0,
            target_1=0.0,
            target_2=0.0,
            risk_reward=0.0,
            ema20=0.0,
            ema50=0.0,
            patterns=[],
            golden_cross=False,
            death_cross=False,
            cross_age=-1,
            cross_type="none",
            triggered_conditions=["Ticker is on the blacklist"],
            timestamp=datetime.now(),
            signal_date="",
        )

    df = df.dropna(subset=["RSI", "MACD", "EMA20", "EMA50", "BB_Upper", "BB_Lower", "Volume_Ratio"])

    if df.empty:
        logger.warning("calculate_score: no valid rows after dropna for %s", ticker)
        return SignalResult(
            ticker=ticker,
            score=0.0,
            signal_type="NONE",
            rsi=0.0,
            macd=0.0,
            close=0.0,
            volume_ratio=0.0,
            atr=0.0,
            stop_loss=0.0,
            target_1=0.0,
            target_2=0.0,
            risk_reward=0.0,
            ema20=0.0,
            ema50=0.0,
            patterns=[],
            golden_cross=False,
            death_cross=False,
            cross_age=-1,
            cross_type="none",
            triggered_conditions=[],
            timestamp=datetime.now(),
            signal_date="",
        )

    last = df.iloc[-1]

    # RSI aşırı alım filtresi — canlı veriden doğrulandı (%16 başarı RSI>70)
    rsi_now = float(last["RSI"]) if pd.notna(last["RSI"]) else 0.0
    if rsi_overbought_filter > 0 and rsi_now > rsi_overbought_filter:
        logger.info(
            "%s RSI aşırı alım (%.1f > %.1f) — sinyal reddedildi",
            ticker, rsi_now, rsi_overbought_filter,
        )
        return SignalResult(
            ticker=ticker,
            score=0.0,
            signal_type="RSI_OVERBOUGHT",
            rsi=round(rsi_now, 2),
            macd=0.0,
            close=round(float(last["close"]), 2),
            volume_ratio=0.0,
            atr=0.0,
            stop_loss=0.0,
            target_1=0.0,
            target_2=0.0,
            risk_reward=0.0,
            ema20=0.0,
            ema50=0.0,
            patterns=[],
            golden_cross=False,
            death_cross=False,
            cross_age=-1,
            cross_type="none",
            triggered_conditions=[f"RSI overbought ({rsi_now:.1f} > {rsi_overbought_filter:.0f})"],
            timestamp=datetime.now(),
            signal_date=last.name.strftime("%Y-%m-%d") if hasattr(last.name, "strftime") else str(last.name),
        )

    rsi_score,  rsi_cond  = _score_rsi(last)
    macd_score, macd_cond = _score_macd(df)
    ema_score,  ema_cond  = _score_ema(df, xu100_20d_return=xu100_20d_return)
    vol_score,  vol_cond  = _score_volume(df)
    bb_score, bb_cond, is_breakout, is_squeeze = _score_bollinger(df)
    penalty, pen_cond = _penalties(df)

    whitelist_bonus = 0.5 if ticker in whitelist_set else 0.0
    whitelist_cond  = [f"Whitelist bonus: +0.5 ({ticker})"] if whitelist_bonus else []

    # ------------------------------------------------------------------
    # Golden Cross / Death Cross (EMA50 / EMA200)
    # ------------------------------------------------------------------
    cross_info  = _calculate_cross_signal(df)
    cross_score, cross_cond, is_golden_fresh = _score_cross(cross_info)

    # ------------------------------------------------------------------
    # Pattern bonus (only when pre-pattern score >= 5.0)
    # ------------------------------------------------------------------
    pattern_bonus = 0.0
    pattern_cond  = []
    pre_score = (rsi_score + macd_score + ema_score + vol_score + bb_score
                 + penalty + whitelist_bonus + cross_score)
    if pre_score >= 5.0 and patterns:
        # Long-only scanner: exclude bearish patterns from the bonus pool.
        bullish_patterns = [p for p in patterns if p.signal != "bearish"]
        if not bullish_patterns:
            bullish_patterns = patterns   # all bearish (e.g. H&S on bullish signal) — use as-is, low bonus
        best_p  = max(bullish_patterns, key=lambda p: p.confidence)
        dkey    = _pattern_display_key(best_p)
        base    = PATTERN_BONUSES.get(dkey, 0.5)
        conf_m  = _confidence_multiplier(best_p.confidence)
        pattern_bonus = round(base * conf_m, 2)
        pattern_cond  = [
            f"Pattern: {dkey} ({best_p.signal}, "
            f"conf={best_p.confidence:.2f}, "
            f"base={base}×{conf_m}=+{pattern_bonus})"
        ]

    raw_score = pre_score + pattern_bonus
    score = round(max(0.0, min(10.0, raw_score)), 2)

    # Small cap spread protection — widens stop multiplier for low-liquidity tickers
    sc_adj, sc_cond = _small_cap_stop_adjustment(df, small_cap_atr_adjustment, small_cap_range_threshold)
    effective_stop_mult = atr_stop_multiplier + sc_adj

    all_conditions = (
        rsi_cond + macd_cond + ema_cond + vol_cond
        + bb_cond + pen_cond + whitelist_cond + cross_cond + pattern_cond
        + ([sc_cond] if sc_cond else [])
    )

    signal_type = _resolve_signal_type(
        score, rsi_score, bb_score, ema_score,
        is_breakout, is_squeeze, float(last["RSI"]),
        disabled_types,
    )

    # Golden Cross fresh overrides signal type
    if is_golden_fresh:
        signal_type = "GOLDEN_CROSS"

    # ------------------------------------------------------------------
    # ATR-based price levels
    # ------------------------------------------------------------------
    signal_date = last.name.strftime("%Y-%m-%d") if hasattr(last.name, "strftime") else str(last.name)
    close = round(float(last["close"]), 2)
    atr   = round(float(last["ATR"]), 4) if "ATR" in last and pd.notna(last["ATR"]) else 0.0

    if atr > 0:
        stop_loss  = round(close - effective_stop_mult     * atr, 2)
        target_1   = round(close + atr_target1_multiplier * atr, 2)
        target_2   = round(close + atr_target2_multiplier * atr, 2)
        risk       = close - stop_loss
        reward     = target_1 - close
        risk_reward = round(reward / risk, 2) if risk > 0 else 0.0
    else:
        stop_loss   = round(close * 0.96, 2)
        target_1    = round(close * 1.05, 2)
        target_2    = round(close * 1.10, 2)
        risk_reward = round((target_1 - close) / (close - stop_loss), 2) if close > stop_loss else 0.0

    logger.info(
        "Signal for %s: score=%.2f type=%s conditions=%s",
        ticker, score, signal_type, all_conditions,
    )

    return SignalResult(
        ticker=ticker,
        score=score,
        signal_type=signal_type,
        rsi=round(float(last["RSI"]), 2),
        macd=round(float(last["MACD"]), 4),
        close=close,
        volume_ratio=round(float(last["Volume_Ratio"]), 4),
        atr=atr,
        stop_loss=stop_loss,
        target_1=target_1,
        target_2=target_2,
        risk_reward=risk_reward,
        ema20=round(float(last["EMA20"]), 2),
        ema50=round(float(last["EMA50"]), 2),
        patterns=list(patterns),
        golden_cross=cross_info["golden_cross"],
        death_cross=cross_info["death_cross"],
        cross_age=cross_info["cross_age"],
        cross_type=cross_info["cross_type"],
        triggered_conditions=all_conditions,
        timestamp=datetime.now(),
        signal_date=signal_date,
    )
