"""
core/patterns.py — Candlestick & chart pattern detection for BIST Scanner.

Migration of pattern_detector.py into the new core architecture.
Config is injected via constructor — no imports from the project config module.

Patterns detected:
  1. Inside Bar
  2. Double Bottom
  3. Double Top
  4. Symmetrical Triangle
  5. Doji

Each detector returns a PatternResult dataclass instance.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

from core.models import PatternResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_local_minima(series: pd.Series, order: int = 3) -> pd.Index:
    """Return index labels of local minima within *order* bars on each side."""
    arr = series.values
    idx = argrelextrema(arr, np.less_equal, order=order)[0]
    # filter out duplicates caused by less_equal (flat bottoms)
    if len(idx) > 1:
        idx = idx[np.diff(idx, prepend=idx[0] - 1) > 0]
    return series.index[idx]


def find_local_maxima(series: pd.Series, order: int = 3) -> pd.Index:
    """Return index labels of local maxima within *order* bars on each side."""
    arr = series.values
    idx = argrelextrema(arr, np.greater_equal, order=order)[0]
    if len(idx) > 1:
        idx = idx[np.diff(idx, prepend=idx[0] - 1) > 0]
    return series.index[idx]


def calculate_trendline(points: list[tuple[int, float]]) -> tuple[float, float]:
    """
    Fit a line through (x, y) points.
    Returns (slope, intercept).
    """
    if len(points) < 2:
        return 0.0, 0.0
    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    slope, intercept = np.polyfit(xs, ys, 1)
    return float(slope), float(intercept)


def detect_breakout(df: pd.DataFrame, level: float, direction: str, lookback: int = 3) -> bool:
    """
    Return True if price broke *level* in the last *lookback* bars.
    direction: "up" or "down"
    """
    recent = df["close"].iloc[-lookback:]
    if direction == "up":
        return bool((recent > level).any())
    return bool((recent < level).any())


def volume_confirmation(df: pd.DataFrame, lookback: int = 5) -> bool:
    """
    Return True if latest volume is above the average of the prior *lookback* bars.
    """
    if len(df) < lookback + 1:
        return False
    avg_vol = df["volume"].iloc[-(lookback + 1):-1].mean()
    return float(df["volume"].iloc[-1]) > avg_vol


# ---------------------------------------------------------------------------
# PatternDetector
# ---------------------------------------------------------------------------

class PatternDetector:
    """Detect chart patterns from an enriched OHLCV DataFrame."""

    # Minimum bars required to run detection
    MIN_BARS = 20

    def __init__(
        self,
        disabled_patterns: list[str] | set[str] | None = None,
        high_confidence_patterns: list[str] | set[str] | None = None,
        min_confidence: float = 0.5,
    ) -> None:
        """
        Args:
            disabled_patterns:        Pattern names to skip entirely (e.g. ["DOJI"]).
            high_confidence_patterns: Pattern names treated as high-confidence
                                      (used by the caller for bonus scoring).
            min_confidence:           Minimum confidence threshold; patterns below
                                      this value are filtered out of results.
        """
        self.disabled: set[str] = set(disabled_patterns) if disabled_patterns else set()
        self.high_confidence_patterns: set[str] = (
            set(high_confidence_patterns) if high_confidence_patterns else set()
        )
        self.min_confidence: float = min_confidence

    def detect_all(
        self,
        df: pd.DataFrame,
        ema20: float | None = None,
        ema50: float | None = None,
    ) -> list[PatternResult]:
        """
        Run all pattern detectors and return patterns with confidence >= min_confidence.

        Args:
            df:    Fully enriched OHLCV DataFrame (output of calculate_all).
            ema20: Latest EMA20 value (optional, improves confidence scoring).
            ema50: Latest EMA50 value (optional).

        Returns:
            List of PatternResult instances whose confidence >= self.min_confidence.
        """
        if len(df) < self.MIN_BARS:
            return []

        results: list[PatternResult] = []

        detectors = [
            self._detect_inside_bar,
            self._detect_double_bottom,
            self._detect_double_top,
            self._detect_symmetrical_triangle,
            self._detect_doji,
            self._detect_head_and_shoulders,
            self._detect_inverse_head_and_shoulders,
            self._detect_engulfing,
            self._detect_cup_and_handle,
            self._detect_channel,
        ]

        for detector in detectors:
            try:
                pattern = detector(df, ema20, ema50)
                if pattern is None:
                    continue
                if pattern.pattern in self.disabled:
                    logger.debug("Pattern disabled, skipping: %s", pattern.pattern)
                    continue
                if pattern.confidence >= self.min_confidence:
                    results.append(pattern)
            except Exception as exc:
                logger.debug("Pattern detection error (%s): %s", detector.__name__, exc)

        return results

    # ------------------------------------------------------------------
    # 1. Inside Bar
    # ------------------------------------------------------------------

    def _detect_inside_bar(
        self,
        df: pd.DataFrame,
        ema20: float | None,
        ema50: float | None,
    ) -> PatternResult | None:
        """
        Inside Bar: current bar's High < previous bar's High
                    and current bar's Low  > previous bar's Low.
        Bullish when price is above EMA20.
        """
        if len(df) < 2:
            return None

        last = df.iloc[-1]
        prev = df.iloc[-2]

        is_inside = (
            float(last["high"]) < float(prev["high"])
            and float(last["low"]) > float(prev["low"])
        )
        if not is_inside:
            return None

        close = float(last["close"])
        breakout_level = float(prev["high"])

        # Pattern quality: how tight is the inside bar relative to mother bar?
        mother_range = float(prev["high"]) - float(prev["low"])
        inside_range = float(last["high"]) - float(last["low"])
        tightness = 1.0 - (inside_range / mother_range) if mother_range > 0 else 0.0
        quality = min(0.5, 0.25 + tightness * 0.25)

        confidence = quality
        if volume_confirmation(df):
            confidence += 0.2
        if ema20 and close > ema20:
            confidence += 0.2
            if ema50 and ema20 > ema50:
                confidence += 0.1  # full uptrend

        signal = "bullish" if (ema20 is None or close > ema20) else "bearish"
        stop_loss = round(float(last["low"]) * 0.995, 2)

        return PatternResult(
            pattern="INSIDE_BAR",
            signal=signal,
            confidence=round(min(1.0, confidence), 3),
            breakout_level=round(breakout_level, 2),
            stop_loss=stop_loss,
            metadata={
                "mother_high": round(float(prev["high"]), 2),
                "mother_low":  round(float(prev["low"]),  2),
                "inside_high": round(float(last["high"]), 2),
                "inside_low":  round(float(last["low"]),  2),
                "tightness":   round(tightness, 3),
            },
        )

    # ------------------------------------------------------------------
    # 2. Double Bottom
    # ------------------------------------------------------------------

    def _detect_double_bottom(
        self,
        df: pd.DataFrame,
        ema20: float | None,
        ema50: float | None,
    ) -> PatternResult | None:
        """
        Double Bottom (W pattern):
        - Two local minima within 3% of each other
        - Second bottom forms within the last 20 bars
        - Neckline (peak between bottoms) is the breakout level
        """
        window = df.iloc[-40:]   # look at last 40 bars
        lows   = find_local_minima(window["low"], order=3)

        if len(lows) < 2:
            return None

        # Take the two most recent minima
        b1_label, b2_label = lows[-2], lows[-1]
        b1 = float(window.loc[b1_label, "low"])
        b2 = float(window.loc[b2_label, "low"])

        # Bottoms must be within 3% of each other
        diff_pct = abs(b1 - b2) / b1
        if diff_pct > 0.03:
            return None

        # Find neckline: highest Close between the two bottoms
        idx1 = window.index.get_loc(b1_label)
        idx2 = window.index.get_loc(b2_label)
        between = window.iloc[idx1:idx2 + 1]
        neckline = float(between["high"].max())

        close = float(df.iloc[-1]["close"])
        breakout_confirmed = close > neckline

        # Pattern quality: symmetric bottoms score higher
        quality = 0.5 - diff_pct * 5   # 0.5 at 0% diff → 0.25 at 5% diff
        quality = max(0.2, quality)

        confidence = quality
        if volume_confirmation(df):
            confidence += 0.2
        if ema20 and close > ema20:
            confidence += 0.2
        if breakout_confirmed:
            confidence += 0.1

        if confidence < 0.5:
            return None

        stop_loss = round(min(b1, b2) * 0.99, 2)

        return PatternResult(
            pattern="DOUBLE_BOTTOM",
            signal="bullish",
            confidence=round(min(1.0, confidence), 3),
            breakout_level=round(neckline, 2),
            stop_loss=stop_loss,
            metadata={
                "bottom_1":           round(b1, 2),
                "bottom_2":           round(b2, 2),
                "neckline":           round(neckline, 2),
                "diff_pct":           round(diff_pct * 100, 2),
                "breakout_confirmed": breakout_confirmed,
            },
        )

    # ------------------------------------------------------------------
    # 3. Double Top
    # ------------------------------------------------------------------

    def _detect_double_top(
        self,
        df: pd.DataFrame,
        ema20: float | None,
        ema50: float | None,
    ) -> PatternResult | None:
        """
        Double Top (M pattern):
        - Two local maxima within 3% of each other
        - Second top forms within the last 20 bars
        - Neckline (trough between tops) is the breakdown level
        """
        window = df.iloc[-40:]
        highs  = find_local_maxima(window["high"], order=3)

        if len(highs) < 2:
            return None

        t1_label, t2_label = highs[-2], highs[-1]
        t1 = float(window.loc[t1_label, "high"])
        t2 = float(window.loc[t2_label, "high"])

        diff_pct = abs(t1 - t2) / t1
        if diff_pct > 0.03:
            return None

        idx1 = window.index.get_loc(t1_label)
        idx2 = window.index.get_loc(t2_label)
        between  = window.iloc[idx1:idx2 + 1]
        neckline = float(between["low"].min())

        close = float(df.iloc[-1]["close"])
        breakdown_confirmed = close < neckline

        quality = 0.5 - diff_pct * 5
        quality = max(0.2, quality)

        confidence = quality
        if volume_confirmation(df):
            confidence += 0.2
        if ema20 and close < ema20:
            confidence += 0.2
        if breakdown_confirmed:
            confidence += 0.1

        if confidence < 0.5:
            return None

        stop_loss = round(max(t1, t2) * 1.01, 2)

        return PatternResult(
            pattern="DOUBLE_TOP",
            signal="bearish",
            confidence=round(min(1.0, confidence), 3),
            breakout_level=round(neckline, 2),
            stop_loss=stop_loss,
            metadata={
                "top_1":               round(t1, 2),
                "top_2":               round(t2, 2),
                "neckline":            round(neckline, 2),
                "diff_pct":            round(diff_pct * 100, 2),
                "breakdown_confirmed": breakdown_confirmed,
            },
        )

    # ------------------------------------------------------------------
    # 4. Symmetrical Triangle
    # ------------------------------------------------------------------

    def _detect_symmetrical_triangle(
        self,
        df: pd.DataFrame,
        ema20: float | None,
        ema50: float | None,
    ) -> PatternResult | None:
        """
        Symmetrical Triangle:
        - Descending highs trendline converging with ascending lows trendline
        - At least 2 touches on each side within last 30 bars
        - Breakout level = current value of the upper trendline
        """
        window = df.iloc[-30:]
        highs  = find_local_maxima(window["high"], order=3)
        lows   = find_local_minima(window["low"],  order=3)

        if len(highs) < 2 or len(lows) < 2:
            return None

        # Use integer positions for trendline fitting
        high_points = [(window.index.get_loc(h), float(window.loc[h, "high"])) for h in highs[-3:]]
        low_points  = [(window.index.get_loc(l), float(window.loc[l, "low"]))  for l in lows[-3:]]

        h_slope, h_int = calculate_trendline(high_points)
        l_slope, l_int = calculate_trendline(low_points)

        # Highs must be descending, lows must be ascending
        if h_slope >= 0 or l_slope <= 0:
            return None

        # Slopes should be roughly converging (opposite signs, similar magnitude)
        slope_ratio = abs(h_slope / l_slope) if l_slope != 0 else 99
        if not (0.3 < slope_ratio < 3.0):
            return None

        # Breakout level = upper trendline at the last bar
        n = len(window) - 1
        upper_level = h_slope * n + h_int
        lower_level = l_slope * n + l_int

        close = float(df.iloc[-1]["close"])
        breakout_up    = close > upper_level
        breakdown_down = close < lower_level

        quality = 0.4  # base quality for a valid triangle

        confidence = quality
        if volume_confirmation(df):
            confidence += 0.2
        if ema20 and close > ema20:
            confidence += 0.2
        if breakout_up or breakdown_down:
            confidence += 0.1

        if confidence < 0.5:
            return None

        signal = "bullish" if breakout_up else ("bearish" if breakdown_down else "neutral")
        stop_loss = round(lower_level * 0.99, 2) if signal in ("bullish", "neutral") else round(upper_level * 1.01, 2)

        return PatternResult(
            pattern="SYMMETRICAL_TRIANGLE",
            signal=signal,
            confidence=round(min(1.0, confidence), 3),
            breakout_level=round(upper_level, 2),
            stop_loss=round(stop_loss, 2),
            metadata={
                "upper_trendline": round(upper_level, 2),
                "lower_trendline": round(lower_level, 2),
                "h_slope":         round(h_slope, 4),
                "l_slope":         round(l_slope, 4),
                "breakout_up":     breakout_up,
                "breakdown_down":  breakdown_down,
            },
        )

    # ------------------------------------------------------------------
    # 5. Doji
    # ------------------------------------------------------------------

    def _detect_doji(
        self,
        df: pd.DataFrame,
        ema20: float | None,
        ema50: float | None,
    ) -> PatternResult | None:
        """
        Doji: body is <= 10% of the full candle range.
        Significance increases near support (EMA / BB_Lower) or resistance.
        """
        last = df.iloc[-1]

        open_  = float(last["open"])
        close  = float(last["close"])
        high   = float(last["high"])
        low    = float(last["low"])

        candle_range = high - low
        if candle_range == 0:
            return None

        body_size  = abs(close - open_)
        body_ratio = body_size / candle_range

        if body_ratio > 0.10:
            return None

        # Quality: perfect doji (ratio=0) → 0.5, borderline (ratio=0.1) → 0.25
        quality = 0.5 - body_ratio * 2.5

        confidence = quality

        # Near BB_Lower → potential reversal
        if "BB_Lower" in last and pd.notna(last["BB_Lower"]):
            bb_l = float(last["BB_Lower"])
            if close <= bb_l * 1.01:
                confidence += 0.2

        if volume_confirmation(df):
            confidence += 0.2

        if ema20 and close > ema20:
            confidence += 0.2
            if ema50 and ema20 > ema50:
                confidence += 0.1

        if confidence < 0.5:
            return None

        signal = "bullish" if (ema20 is None or close > ema20) else "neutral"
        stop_loss = round(low * 0.995, 2)

        return PatternResult(
            pattern="DOJI",
            signal=signal,
            confidence=round(min(1.0, confidence), 3),
            breakout_level=round(high, 2),
            stop_loss=stop_loss,
            metadata={
                "body_ratio": round(body_ratio, 4),
                "open":       round(open_,  2),
                "close":      round(close,  2),
                "high":       round(high,   2),
                "low":        round(low,    2),
            },
        )

    # ------------------------------------------------------------------
    # 6. Head and Shoulders (Bearish)
    # ------------------------------------------------------------------

    def _detect_head_and_shoulders(
        self,
        df: pd.DataFrame,
        ema20: float | None,
        ema50: float | None,
    ) -> Optional[PatternResult]:
        """
        Head and Shoulders — bearish reversal.
        Finds 3 peaks: left shoulder, head (highest), right shoulder.
        Shoulders roughly equal height (<=5%).
        Signal when close breaks neckline.
        """
        window = df.iloc[-60:]
        if len(window) < 20:
            return None

        peaks = find_local_maxima(window["high"], order=5)
        if len(peaks) < 3:
            return None

        # Find the highest peak (head)
        peak_vals = {p: float(window.loc[p, "high"]) for p in peaks}
        head_label = max(peak_vals, key=peak_vals.get)
        head_price = peak_vals[head_label]
        head_pos   = window.index.get_loc(head_label)

        # Left shoulder: nearest peak to the left of head
        left_peaks  = [p for p in peaks if window.index.get_loc(p) < head_pos]
        right_peaks = [p for p in peaks if window.index.get_loc(p) > head_pos]
        if not left_peaks or not right_peaks:
            return None

        ls_label = left_peaks[-1]   # closest to head on the left
        rs_label = right_peaks[0]   # closest to head on the right
        ls_price = peak_vals[ls_label]
        rs_price = peak_vals[rs_label]

        # Shoulders must be lower than head
        if ls_price >= head_price or rs_price >= head_price:
            return None

        # Shoulder height difference <= 5%
        shoulder_diff_pct = abs(ls_price - rs_price) / ls_price
        if shoulder_diff_pct > 0.05:
            return None

        # Neckline: lowest Low between left-shoulder and right-shoulder
        ls_pos = window.index.get_loc(ls_label)
        rs_pos = window.index.get_loc(rs_label)
        between = window.iloc[ls_pos: rs_pos + 1]
        neckline = float(between["low"].min())

        close = float(df.iloc[-1]["close"])
        neckline_broken = close < neckline

        # Confidence scoring
        confidence = 0.3
        if shoulder_diff_pct < 0.03:
            confidence += 0.2
        # Declining volume: left shoulder vol > head vol > right shoulder vol
        ls_vol   = float(window.loc[ls_label, "volume"])
        head_vol = float(window.loc[head_label, "volume"])
        rs_vol   = float(window.loc[rs_label,  "volume"])
        if ls_vol > head_vol > rs_vol:
            confidence += 0.15
        if neckline_broken:
            confidence += 0.2
        if ema20 and close < ema20:
            confidence += 0.1
        # Symmetrical timing: right shoulder index distance from head ≈ left shoulder distance
        left_dist  = head_pos - ls_pos
        right_dist = rs_pos - head_pos
        if left_dist > 0 and abs(left_dist - right_dist) / left_dist <= 0.4:
            confidence += 0.05

        if confidence < self.min_confidence:
            return None

        return PatternResult(
            pattern="HEAD_AND_SHOULDERS",
            signal="bearish",
            confidence=round(min(1.0, confidence), 3),
            breakout_level=round(neckline, 2),
            stop_loss=round(head_price * 1.02, 2),
            metadata={
                "left_shoulder":    round(ls_price, 2),
                "head":             round(head_price, 2),
                "right_shoulder":   round(rs_price, 2),
                "neckline":         round(neckline, 2),
                "shoulder_diff_pct": round(shoulder_diff_pct * 100, 2),
            },
        )

    # ------------------------------------------------------------------
    # 7. Inverse Head and Shoulders (Bullish)
    # ------------------------------------------------------------------

    def _detect_inverse_head_and_shoulders(
        self,
        df: pd.DataFrame,
        ema20: float | None,
        ema50: float | None,
    ) -> Optional[PatternResult]:
        """
        Inverse Head and Shoulders — bullish reversal.
        Finds 3 troughs: left shoulder, head (lowest), right shoulder.
        Shoulders roughly equal depth (<=5%).
        Signal when close breaks neckline upward.
        """
        window = df.iloc[-60:]
        if len(window) < 20:
            return None

        troughs = find_local_minima(window["low"], order=5)
        if len(troughs) < 3:
            return None

        # Find the lowest trough (head)
        trough_vals = {t: float(window.loc[t, "low"]) for t in troughs}
        head_label = min(trough_vals, key=trough_vals.get)
        head_price = trough_vals[head_label]
        head_pos   = window.index.get_loc(head_label)

        # Left shoulder: nearest trough left of head; right shoulder: nearest right
        left_troughs  = [t for t in troughs if window.index.get_loc(t) < head_pos]
        right_troughs = [t for t in troughs if window.index.get_loc(t) > head_pos]
        if not left_troughs or not right_troughs:
            return None

        ls_label = left_troughs[-1]
        rs_label = right_troughs[0]
        ls_price = trough_vals[ls_label]
        rs_price = trough_vals[rs_label]

        # Shoulders must be higher (less negative) than head
        if ls_price <= head_price or rs_price <= head_price:
            return None

        # Shoulder depth difference <= 5%
        shoulder_diff_pct = abs(ls_price - rs_price) / ls_price
        if shoulder_diff_pct > 0.05:
            return None

        # Neckline: highest High between left-shoulder and right-shoulder
        ls_pos = window.index.get_loc(ls_label)
        rs_pos = window.index.get_loc(rs_label)
        between  = window.iloc[ls_pos: rs_pos + 1]
        neckline = float(between["high"].max())

        close = float(df.iloc[-1]["close"])
        neckline_broken = close > neckline

        # Confidence scoring
        confidence = 0.3
        if shoulder_diff_pct < 0.03:
            confidence += 0.2
        if volume_confirmation(df):
            confidence += 0.15
        if neckline_broken:
            confidence += 0.2
        if ema20 and close > ema20:
            confidence += 0.1
        # Symmetrical timing
        left_dist  = head_pos - ls_pos
        right_dist = rs_pos - head_pos
        if left_dist > 0 and abs(left_dist - right_dist) / left_dist <= 0.4:
            confidence += 0.05

        if confidence < self.min_confidence:
            return None

        return PatternResult(
            pattern="INVERSE_HEAD_AND_SHOULDERS",
            signal="bullish",
            confidence=round(min(1.0, confidence), 3),
            breakout_level=round(neckline, 2),
            stop_loss=round(head_price * 0.98, 2),
            metadata={
                "left_shoulder":    round(ls_price, 2),
                "head":             round(head_price, 2),
                "right_shoulder":   round(rs_price, 2),
                "neckline":         round(neckline, 2),
                "shoulder_diff_pct": round(shoulder_diff_pct * 100, 2),
            },
        )

    # ------------------------------------------------------------------

    def _detect_engulfing(
        self,
        df: pd.DataFrame,
        ema20: float | None,
        ema50: float | None,
    ) -> Optional[PatternResult]:
        """
        Bullish / Bearish Engulfing — 2-candle reversal pattern.
        Bullish: prior red candle fully engulfed by current green candle in downtrend.
        Bearish: prior green candle fully engulfed by current red candle in uptrend.
        """
        if len(df) < 10:
            return None

        prev = df.iloc[-2]
        curr = df.iloc[-1]

        prev_open  = float(prev["open"])
        prev_close = float(prev["close"])
        curr_open  = float(curr["open"])
        curr_close = float(curr["close"])
        close      = curr_close

        prev_bearish = prev_close < prev_open
        prev_bullish = prev_close > prev_open
        curr_bullish = curr_close > curr_open
        curr_bearish = curr_close < curr_open

        # Require meaningful candle bodies (> 0.1% of price)
        min_body = close * 0.001
        prev_body = abs(prev_close - prev_open)
        curr_body = abs(curr_close - curr_open)
        if prev_body < min_body or curr_body < min_body:
            return None

        trend_bars = df.iloc[-10:-2]
        recent_trend = float(trend_bars["close"].iloc[-1]) - float(trend_bars["close"].iloc[0])

        bullish_engulf = (
            prev_bearish and curr_bullish
            and curr_open <= prev_close
            and curr_close >= prev_open
            and recent_trend < 0   # downtrend
        )
        bearish_engulf = (
            prev_bullish and curr_bearish
            and curr_open >= prev_close
            and curr_close <= prev_open
            and recent_trend > 0   # uptrend
        )

        if not bullish_engulf and not bearish_engulf:
            return None

        signal = "bullish" if bullish_engulf else "bearish"

        # Confidence
        confidence = 0.4
        engulf_ratio = curr_body / prev_body if prev_body > 0 else 1.0
        if engulf_ratio >= 1.5:
            confidence += 0.15
        if volume_confirmation(df):
            confidence += 0.15
        if ema20:
            if bullish_engulf and close > ema20:
                confidence += 0.1
            elif bearish_engulf and close < ema20:
                confidence += 0.1
        if abs(recent_trend) / close >= 0.03:
            confidence += 0.1  # stronger prior trend

        if confidence < self.min_confidence:
            return None

        if bullish_engulf:
            breakout = round(curr_close, 2)
            stop     = round(min(float(curr["low"]), float(prev["low"])) * 0.99, 2)
        else:
            breakout = round(curr_close, 2)
            stop     = round(max(float(curr["high"]), float(prev["high"])) * 1.01, 2)

        return PatternResult(
            pattern="ENGULFING",
            signal=signal,
            confidence=round(min(1.0, confidence), 3),
            breakout_level=breakout,
            stop_loss=stop,
            metadata={
                "engulf_ratio":  round(engulf_ratio, 2),
                "prior_trend":   round(recent_trend, 2),
                "prev_body":     round(prev_body, 2),
                "curr_body":     round(curr_body, 2),
            },
        )

    # ------------------------------------------------------------------

    def _detect_cup_and_handle(
        self,
        df: pd.DataFrame,
        ema20: float | None,
        ema50: float | None,
    ) -> Optional[PatternResult]:
        """
        Cup and Handle — bullish continuation.
        Looks for a U-shaped cup (30-60 bars) followed by a shallow handle (5-15 bars).
        Cup depth 10-40%. Handle retracement <= 50% of cup depth.
        """
        if len(df) < 50:
            return None

        window = df.iloc[-60:]
        n = len(window)

        # Cup rim: left high (first ~10 bars) and right high (last ~10 bars before handle)
        left_rim_high  = float(window.iloc[:10]["high"].max())
        # Handle region: last 10 bars
        handle_window  = window.iloc[-10:]
        cup_window     = window.iloc[:-10]

        if len(cup_window) < 20:
            return None

        cup_bottom     = float(cup_window["low"].min())
        right_rim_high = float(cup_window.iloc[-5:]["high"].max())

        # Rims should be roughly equal (within 5%)
        rim_diff_pct = abs(left_rim_high - right_rim_high) / left_rim_high
        if rim_diff_pct > 0.05:
            return None

        rim_level  = (left_rim_high + right_rim_high) / 2
        cup_depth  = rim_level - cup_bottom
        cup_depth_pct = cup_depth / rim_level

        if not (0.10 <= cup_depth_pct <= 0.40):
            return None

        # Handle: consolidation, low retracement
        handle_low  = float(handle_window["low"].min())
        handle_high = float(handle_window["high"].max())
        handle_retrace = (rim_level - handle_low) / cup_depth if cup_depth > 0 else 1.0

        if handle_retrace > 0.50:
            return None

        # Breakout: close above rim
        close = float(df.iloc[-1]["close"])
        breakout = close >= rim_level * 0.99

        # Confidence
        confidence = 0.35
        if rim_diff_pct < 0.02:
            confidence += 0.15
        if 0.15 <= cup_depth_pct <= 0.30:
            confidence += 0.1
        if handle_retrace <= 0.33:
            confidence += 0.1
        if volume_confirmation(df):
            confidence += 0.1
        if breakout:
            confidence += 0.2
        if ema50 and close > ema50:
            confidence += 0.1

        if confidence < self.min_confidence:
            return None

        return PatternResult(
            pattern="CUP_AND_HANDLE",
            signal="bullish",
            confidence=round(min(1.0, confidence), 3),
            breakout_level=round(rim_level, 2),
            stop_loss=round(handle_low * 0.99, 2),
            metadata={
                "rim_level":       round(rim_level, 2),
                "cup_bottom":      round(cup_bottom, 2),
                "cup_depth_pct":   round(cup_depth_pct * 100, 2),
                "handle_retrace":  round(handle_retrace * 100, 2),
                "rim_diff_pct":    round(rim_diff_pct * 100, 2),
            },
        )

    # ------------------------------------------------------------------

    def _detect_channel(
        self,
        df: pd.DataFrame,
        ema20: float | None,
        ema50: float | None,
    ) -> Optional[PatternResult]:
        """
        Ascending / Descending Channel — parallel trendlines.
        Fits linear regression on highs and lows over last 40 bars.
        Channel valid when both slopes have same sign and channel width is consistent.
        """
        if len(df) < 30:
            return None

        window = df.iloc[-40:]
        n      = len(window)
        x      = np.arange(n, dtype=float)

        highs  = window["high"].values.astype(float)
        lows   = window["low"].values.astype(float)

        # Linear regression for highs and lows
        def linreg(y: np.ndarray):
            slope, intercept = np.polyfit(x, y, 1)
            fitted = slope * x + intercept
            residuals = y - fitted
            return slope, intercept, fitted, residuals

        high_slope, high_intercept, high_fit, high_res = linreg(highs)
        low_slope,  low_intercept,  low_fit,  low_res  = linreg(lows)

        # Same direction required
        if high_slope * low_slope <= 0:
            return None

        # Channel width: average distance between upper and lower trendlines
        channel_widths = high_fit - low_fit
        if channel_widths.mean() <= 0:
            return None

        # Width consistency: std/mean < 0.3
        width_cv = channel_widths.std() / channel_widths.mean()
        if width_cv > 0.30:
            return None

        # Slope magnitude: at least 0.02% per bar (non-trivial trend)
        close_avg = float(window["close"].mean())
        slope_pct = abs(high_slope) / close_avg
        if slope_pct < 0.0002:
            return None

        ascending = high_slope > 0
        signal    = "bullish" if ascending else "bearish"

        close           = float(df.iloc[-1]["close"])
        upper_now       = float(high_slope * (n - 1) + high_intercept)
        lower_now       = float(low_slope  * (n - 1) + low_intercept)
        channel_width   = upper_now - lower_now

        # Position within channel (0 = lower line, 1 = upper line)
        pos_in_channel  = (close - lower_now) / channel_width if channel_width > 0 else 0.5

        # Confidence
        confidence = 0.35
        if width_cv < 0.15:
            confidence += 0.2
        if slope_pct >= 0.001:
            confidence += 0.1
        # Close near support (ascending) or resistance (descending) adds confidence
        if ascending and pos_in_channel <= 0.35:
            confidence += 0.15   # buying near lower support
        elif not ascending and pos_in_channel >= 0.65:
            confidence += 0.15   # selling near upper resistance
        if ema20 and ascending and close > ema20:
            confidence += 0.1
        if volume_confirmation(df):
            confidence += 0.1

        if confidence < self.min_confidence:
            return None

        if ascending:
            breakout = round(upper_now, 2)
            stop     = round(lower_now * 0.99, 2)
        else:
            breakout = round(lower_now, 2)
            stop     = round(upper_now * 1.01, 2)

        return PatternResult(
            pattern="CHANNEL",
            signal=signal,
            confidence=round(min(1.0, confidence), 3),
            breakout_level=breakout,
            stop_loss=stop,
            metadata={
                "direction":      "ascending" if ascending else "descending",
                "upper_trendline": round(upper_now, 2),
                "lower_trendline": round(lower_now, 2),
                "channel_width":   round(channel_width, 2),
                "width_cv":        round(width_cv, 3),
                "slope_pct":       round(slope_pct * 100, 4),
            },
        )
