"""Unit tests for core/mtf_analyzer.py"""
import pytest

from core.models import MTFSignalResult, SignalResult
from core.mtf_analyzer import MTFAnalyzer


def _make_signal(
    ticker: str = "TEST.IS",
    score: float = 6.0,
    signal_type: str = "TREND_CONTINUATION",
    golden_cross: bool = False,
    death_cross: bool = False,
) -> SignalResult:
    return SignalResult(
        ticker=ticker,
        score=score,
        signal_type=signal_type,
        rsi=50.0,
        macd=0.1,
        close=100.0,
        volume_ratio=1.0,
        atr=2.0,
        stop_loss=97.0,
        target_1=105.0,
        target_2=108.0,
        risk_reward=1.67,
        ema20=99.0,
        ema50=98.0,
        golden_cross=golden_cross,
        death_cross=death_cross,
    )


def _empty_signal(ticker: str = "TEST.IS") -> SignalResult:
    """Signal representing unavailable 4H data."""
    return SignalResult(
        ticker=ticker,
        score=0.0,
        signal_type="NONE",
        rsi=0.0, macd=0.0, close=0.0, volume_ratio=0.0, atr=0.0,
        stop_loss=0.0, target_1=0.0, target_2=0.0, risk_reward=0.0,
        ema20=0.0, ema50=0.0,
    )


# ---------------------------------------------------------------------------
# Basic contract
# ---------------------------------------------------------------------------

def test_mtf_result_has_required_fields():
    """MTFSignalResult must carry all required fields."""
    ana = MTFAnalyzer()
    daily = _make_signal(score=7.0)
    h4    = _make_signal(score=7.0)
    result = ana.analyze(daily, h4)

    assert isinstance(result, MTFSignalResult)
    assert result.ticker == "TEST.IS"
    assert isinstance(result.daily, SignalResult)
    assert isinstance(result.h4, SignalResult)
    assert isinstance(result.mtf_score, float)
    assert result.mtf_confirmation in ("CONFIRMED", "CONFLICT", "PARTIAL", "SINGLE")
    assert isinstance(result.mtf_bonus, float)
    assert isinstance(result.final_score, float)
    assert isinstance(result.dominant_signal, str)


# ---------------------------------------------------------------------------
# CONFIRMED
# ---------------------------------------------------------------------------

def test_confirmed_gives_bonus():
    """Both TFs >= 7.0 → CONFIRMED with +2.0 bonus."""
    ana   = MTFAnalyzer()
    daily = _make_signal(score=7.5, signal_type="TREND_CONTINUATION")
    h4    = _make_signal(score=7.2, signal_type="TREND_CONTINUATION")
    result = ana.analyze(daily, h4)

    assert result.mtf_confirmation == "CONFIRMED"
    assert result.mtf_bonus == 2.0
    assert result.final_score == round(min(10.0, daily.score + 2.0), 2)


def test_confirmed_moderate_gives_15_bonus():
    """Both TFs in [6.0, 7.0) → CONFIRMED with +1.5 bonus."""
    ana   = MTFAnalyzer()
    daily = _make_signal(score=6.5, signal_type="BREAKOUT")
    h4    = _make_signal(score=6.2, signal_type="BREAKOUT")
    result = ana.analyze(daily, h4)

    assert result.mtf_confirmation == "CONFIRMED"
    assert result.mtf_bonus == 1.5


# ---------------------------------------------------------------------------
# CONFLICT
# ---------------------------------------------------------------------------

def test_conflict_reduces_score():
    """1D bullish + 4H death cross → CONFLICT with -1.5 penalty."""
    ana   = MTFAnalyzer()
    daily = _make_signal(score=7.0, signal_type="TREND_CONTINUATION")
    h4    = _make_signal(score=3.0, signal_type="WEAK", death_cross=True)
    result = ana.analyze(daily, h4)

    assert result.mtf_confirmation == "CONFLICT"
    assert result.mtf_bonus < 0
    assert result.final_score < daily.score


# ---------------------------------------------------------------------------
# PARTIAL
# ---------------------------------------------------------------------------

def test_partial_gives_small_bonus():
    """1D >= 6.0, 4H in [4.0, 6.0) → PARTIAL with +0.5 bonus."""
    ana   = MTFAnalyzer()
    daily = _make_signal(score=6.5, signal_type="TREND_CONTINUATION")
    h4    = _make_signal(score=5.0, signal_type="SQUEEZE")
    result = ana.analyze(daily, h4)

    assert result.mtf_confirmation == "PARTIAL"
    assert result.mtf_bonus == 0.5
    assert result.final_score == round(daily.score + 0.5, 2)


# ---------------------------------------------------------------------------
# SINGLE
# ---------------------------------------------------------------------------

def test_single_no_change():
    """No 4H data → SINGLE, no bonus, final_score == daily.score."""
    ana   = MTFAnalyzer()
    daily = _make_signal(score=6.0, signal_type="TREND_CONTINUATION")
    h4    = _empty_signal()
    result = ana.analyze(daily, h4)

    assert result.mtf_confirmation == "SINGLE"
    assert result.mtf_bonus == 0.0
    assert result.final_score == daily.score


# ---------------------------------------------------------------------------
# final_score arithmetic
# ---------------------------------------------------------------------------

def test_final_score_is_daily_plus_bonus():
    """final_score must always equal min(10, daily.score + mtf_bonus)."""
    ana = MTFAnalyzer()
    cases = [
        (_make_signal(score=7.5), _make_signal(score=7.2)),  # CONFIRMED +2.0
        (_make_signal(score=6.5), _make_signal(score=5.0)),  # PARTIAL   +0.5
        (_make_signal(score=5.0), _empty_signal()),           # SINGLE    0.0
    ]
    for daily, h4 in cases:
        result = ana.analyze(daily, h4)
        expected = round(min(10.0, daily.score + result.mtf_bonus), 2)
        assert result.final_score == expected, (
            f"daily={daily.score} bonus={result.mtf_bonus} "
            f"expected={expected} got={result.final_score}"
        )
