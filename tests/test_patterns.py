"""Unit tests for core/patterns.py"""
import numpy as np
import pandas as pd
import pytest

from core.models import PatternResult
from core.patterns import PatternDetector


def _make_df(n: int = 80, trend: str = "flat") -> pd.DataFrame:
    rng = pd.date_range("2024-01-01", periods=n, freq="B")
    if trend == "up":
        close = 100 + np.linspace(0, 20, n) + np.random.randn(n) * 0.3
    elif trend == "down":
        close = 120 - np.linspace(0, 20, n) + np.random.randn(n) * 0.3
    else:
        close = 100 + np.random.randn(n) * 2
    return pd.DataFrame({
        "open":   close * 0.99,
        "high":   close * 1.015,
        "low":    close * 0.985,
        "close":  close,
        "volume": np.full(n, 1_000_000.0),
    }, index=rng)


def _ema(df: pd.DataFrame, period: int) -> float:
    return float(df["close"].ewm(span=period).mean().iloc[-1])


def test_detector_returns_list():
    df  = _make_df()
    det = PatternDetector()
    result = det.detect_all(df, _ema(df, 20), _ema(df, 50))
    assert isinstance(result, list)


def test_detector_returns_pattern_result_instances():
    df  = _make_df()
    det = PatternDetector()
    for r in det.detect_all(df, _ema(df, 20), _ema(df, 50)):
        assert isinstance(r, PatternResult)
        assert 0.0 <= r.confidence <= 1.0
        assert r.signal in ("bullish", "bearish", "neutral")


def test_all_patterns_disabled_returns_empty():
    df  = _make_df()
    det = PatternDetector(disabled_patterns=[
        "INSIDE_BAR", "DOJI", "DOUBLE_BOTTOM", "DOUBLE_TOP", "SYMMETRICAL_TRIANGLE",
        "HEAD_AND_SHOULDERS", "INVERSE_HEAD_AND_SHOULDERS",
        "ENGULFING", "CUP_AND_HANDLE", "CHANNEL",
    ])
    assert det.detect_all(df, _ema(df, 20), _ema(df, 50)) == []


def test_min_bars_guard():
    """Too few bars should return empty list."""
    df  = _make_df(n=10)
    det = PatternDetector()
    assert det.detect_all(df, 100.0, 100.0) == []


def test_confidence_in_range():
    df  = _make_df(n=100)
    det = PatternDetector()
    for p in det.detect_all(df, _ema(df, 20), _ema(df, 50)):
        assert 0.0 <= p.confidence <= 1.0


def test_min_confidence_filter():
    """Patterns below min_confidence are excluded."""
    df  = _make_df()
    # Setting min_confidence=1.0 should exclude everything
    det = PatternDetector(min_confidence=1.0)
    result = det.detect_all(df, _ema(df, 20), _ema(df, 50))
    for r in result:
        assert r.confidence >= 1.0


# ---------------------------------------------------------------------------
# Head and Shoulders tests
# ---------------------------------------------------------------------------

def _make_hs_df(inverse: bool = False) -> pd.DataFrame:
    """
    Build a DataFrame with a synthetic Head and Shoulders (or inverse) pattern.
    Prices are crafted so three peaks/troughs are clearly visible.
    """
    n   = 80
    rng = pd.date_range("2024-01-01", periods=n, freq="B")
    # Base flat price
    close = np.full(n, 100.0)

    if not inverse:
        # H&S: left shoulder ~105, head ~112, right shoulder ~105, then drop
        close[10] = 105.0; close[11] = 104.0
        close[25] = 112.0; close[26] = 111.0
        close[40] = 105.0; close[41] = 104.0
        # Neckline break: drop below ~100
        close[50:] = 97.0
    else:
        # Inverse H&S: left shoulder ~95, head ~88, right shoulder ~95, then rise
        close[10] = 95.0; close[11] = 96.0
        close[25] = 88.0; close[26] = 89.0
        close[40] = 95.0; close[41] = 96.0
        # Neckline break: rise above ~100
        close[50:] = 103.0

    return pd.DataFrame({
        "open":   close * 0.99,
        "high":   close * 1.015,
        "low":    close * 0.985,
        "close":  close,
        "volume": np.full(n, 1_000_000.0),
    }, index=rng)


def test_head_and_shoulders_returns_pattern_or_none():
    """detect_all on a wide flat df should return a list (pattern or none, no crash)."""
    df  = _make_df(n=80)
    det = PatternDetector()
    result = det.detect_all(df, _ema(df, 20), _ema(df, 50))
    # All returned items must be PatternResult instances
    for r in result:
        assert isinstance(r, PatternResult)
    hs_results = [r for r in result if r.pattern == "HEAD_AND_SHOULDERS"]
    # Either found or not — must not raise
    assert isinstance(hs_results, list)


def test_inverse_head_and_shoulders_returns_pattern_or_none():
    """Same contract for INVERSE_HEAD_AND_SHOULDERS."""
    df  = _make_df(n=80)
    det = PatternDetector()
    result = det.detect_all(df, _ema(df, 20), _ema(df, 50))
    for r in result:
        assert isinstance(r, PatternResult)
    ihs_results = [r for r in result if r.pattern == "INVERSE_HEAD_AND_SHOULDERS"]
    assert isinstance(ihs_results, list)


def test_head_and_shoulders_confidence_in_range():
    """Any H&S or IH&S pattern found must have confidence in [0, 1]."""
    df  = _make_df(n=100)
    det = PatternDetector(min_confidence=0.0)   # allow all confidences through
    result = det.detect_all(df, _ema(df, 20), _ema(df, 50))
    for r in result:
        if r.pattern in ("HEAD_AND_SHOULDERS", "INVERSE_HEAD_AND_SHOULDERS"):
            assert 0.0 <= r.confidence <= 1.0
            assert r.signal in ("bullish", "bearish")
            assert r.breakout_level is not None
            assert r.stop_loss is not None


# ---------------------------------------------------------------------------
# Engulfing tests
# ---------------------------------------------------------------------------

def test_engulfing_returns_pattern_or_none():
    """detect_all must not raise and any ENGULFING result is a PatternResult."""
    df  = _make_df(n=80)
    det = PatternDetector()
    result = det.detect_all(df, _ema(df, 20), _ema(df, 50))
    for r in result:
        assert isinstance(r, PatternResult)
    eng = [r for r in result if r.pattern == "ENGULFING"]
    assert isinstance(eng, list)


def test_engulfing_confidence_in_range():
    """Any ENGULFING pattern must have confidence in [0, 1] and valid signal."""
    df  = _make_df(n=100)
    det = PatternDetector(min_confidence=0.0)
    for r in det.detect_all(df, _ema(df, 20), _ema(df, 50)):
        if r.pattern == "ENGULFING":
            assert 0.0 <= r.confidence <= 1.0
            assert r.signal in ("bullish", "bearish")
            assert r.breakout_level is not None
            assert r.stop_loss is not None
            assert "engulf_ratio" in r.metadata


# ---------------------------------------------------------------------------
# Cup and Handle tests
# ---------------------------------------------------------------------------

def test_cup_and_handle_returns_pattern_or_none():
    """detect_all must not raise and any CUP_AND_HANDLE result is a PatternResult."""
    df  = _make_df(n=80)
    det = PatternDetector()
    result = det.detect_all(df, _ema(df, 20), _ema(df, 50))
    for r in result:
        assert isinstance(r, PatternResult)
    cup = [r for r in result if r.pattern == "CUP_AND_HANDLE"]
    assert isinstance(cup, list)


# ---------------------------------------------------------------------------
# Channel tests
# ---------------------------------------------------------------------------

def test_channel_returns_pattern_or_none():
    """detect_all must not raise and any CHANNEL result is a PatternResult."""
    df  = _make_df(n=80, trend="up")
    det = PatternDetector()
    result = det.detect_all(df, _ema(df, 20), _ema(df, 50))
    for r in result:
        assert isinstance(r, PatternResult)
    ch = [r for r in result if r.pattern == "CHANNEL"]
    assert isinstance(ch, list)


def test_channel_metadata_has_required_keys():
    """Any CHANNEL pattern must carry all expected metadata keys."""
    df  = _make_df(n=80, trend="up")
    det = PatternDetector(min_confidence=0.0)
    for r in det.detect_all(df, _ema(df, 20), _ema(df, 50)):
        if r.pattern == "CHANNEL":
            for key in ("direction", "upper_trendline", "lower_trendline",
                        "channel_width", "width_cv", "slope_pct"):
                assert key in r.metadata
            assert r.metadata["direction"] in ("ascending", "descending")
