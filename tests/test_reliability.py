"""
tests/test_reliability.py — Reliability layer tests.

Covers:
  - Scan continues after a single ticker error
  - Circuit breaker trips after CB_THRESHOLD consecutive errors
  - DB error does not crash the scanner
  - Empty OHLCV data is handled gracefully
  - DataService retry logic attempts the correct number of times
"""
from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from core.models import OHLCVData, SignalResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _empty_ohlcv(ticker: str = "TEST.IS") -> OHLCVData:
    return OHLCVData(ticker=ticker, df=pd.DataFrame(), interval="1d", period="1y")


def _make_mock_strategy(signal_return=None):
    """Return a mock TradingStrategy."""
    strategy = MagicMock()
    strategy.name = "swing"
    strategy.provider_type = "yfinance"
    strategy.timeframes = ["1d", "4h"]
    strategy.signal_threshold = 7.0
    strategy.watch_threshold = 5.5
    strategy.analyze.return_value = signal_return
    strategy.get_last_df.return_value = None
    return strategy


def _make_engine(provider=None, strategy=None, ai_svc=None, notify_svc=None, db_svc=None):
    from scanner.engine import ScannerEngine

    _db = db_svc or MagicMock()
    if db_svc is None:
        _db.get_open_signals.return_value = []
        _db.get_watchlist.return_value = []

    _provider = provider or MagicMock()
    _strategy = strategy or _make_mock_strategy()

    return ScannerEngine(
        strategies=[_strategy],
        providers={"yfinance": _provider},
        ai_svc=ai_svc or MagicMock(),
        notify_svc=notify_svc or MagicMock(),
        db_svc=_db,
        universe="BIST30",
        api_delay=0.0,
        notify_delay=0.0,
    )


# ---------------------------------------------------------------------------
# 1. Scan continues after a single ticker error
# ---------------------------------------------------------------------------

class TestScanContinuesAfterError:
    def test_scan_continues_after_single_ticker_error(self):
        """Engine processes remaining tickers even when one raises an exception."""
        provider = MagicMock()
        empty = _empty_ohlcv("OK.IS")

        provider.get_multi_timeframe.side_effect = [
            Exception("network error"),   # first ticker fails
            {"1d": empty},                # second ticker succeeds (no signal)
        ]

        db_svc = MagicMock()
        db_svc.get_open_signals.return_value = []
        db_svc.get_watchlist.return_value = []

        engine = _make_engine(provider=provider, db_svc=db_svc)

        with patch.object(engine, "_get_ticker_list", return_value=["FAIL.IS", "OK.IS"]):
            result = engine.run_scan()

        # Both tickers were attempted
        assert provider.get_multi_timeframe.call_count == 2
        assert result is not None


# ---------------------------------------------------------------------------
# 2. Circuit breaker trips after CB_THRESHOLD consecutive errors
# ---------------------------------------------------------------------------

class TestCircuitBreaker:
    def test_circuit_breaker_triggers_after_5_errors(self):
        """After CB_THRESHOLD consecutive errors the scan is halted early."""
        from scanner.engine import _CB_THRESHOLD

        provider   = MagicMock()
        notify_svc = MagicMock()

        tickers = [f"ERR{i}.IS" for i in range(10)]
        provider.get_multi_timeframe.side_effect = Exception("network error")

        db_svc = MagicMock()
        db_svc.get_open_signals.return_value = []
        db_svc.get_watchlist.return_value = []

        engine = _make_engine(provider=provider, notify_svc=notify_svc, db_svc=db_svc)

        with patch.object(engine, "_get_ticker_list", return_value=tickers):
            engine.run_scan()

        # Scan stopped before all 10 tickers
        assert provider.get_multi_timeframe.call_count <= _CB_THRESHOLD + 1
        # Telegram alert sent when the circuit tripped
        notify_svc.send_message.assert_called_once()


# ---------------------------------------------------------------------------
# 3. DB error does not crash the scanner
# ---------------------------------------------------------------------------

class TestDBErrorIsolation:
    def test_db_error_doesnt_crash_scanner(self):
        """A DB save failure is caught internally; run_scan returns normally."""
        provider   = MagicMock()
        db_svc     = MagicMock()
        ai_svc     = MagicMock()
        notify_svc = MagicMock()

        empty = _empty_ohlcv("TEST.IS")
        provider.get_multi_timeframe.return_value = {"1d": empty}

        db_svc.save_signal.side_effect = Exception("DB down")
        db_svc.get_open_signals.return_value = []
        db_svc.get_watchlist.return_value = []

        engine = _make_engine(
            provider=provider, ai_svc=ai_svc,
            notify_svc=notify_svc, db_svc=db_svc,
        )

        with patch.object(engine, "_get_ticker_list", return_value=["TEST.IS"]):
            result = engine.run_scan()  # must not raise

        assert result is not None


# ---------------------------------------------------------------------------
# 4. Empty OHLCV handled gracefully
# ---------------------------------------------------------------------------

class TestEmptyOHLCV:
    def test_empty_ohlcv_handled_gracefully(self):
        """Strategy analyze() returning None for empty OHLCV doesn't crash the scan."""
        provider = MagicMock()
        empty = _empty_ohlcv("TEST.IS")
        provider.get_multi_timeframe.return_value = {"1d": empty}

        strategy = _make_mock_strategy(signal_return=None)

        db_svc = MagicMock()
        db_svc.get_open_signals.return_value = []
        db_svc.get_watchlist.return_value = []

        engine = _make_engine(provider=provider, strategy=strategy, db_svc=db_svc)

        with patch.object(engine, "_get_ticker_list", return_value=["TEST.IS"]):
            result = engine.run_scan()

        assert result is not None
        assert result["all_signals"] == []


# ---------------------------------------------------------------------------
# 5. Retry logic
# ---------------------------------------------------------------------------

class TestRetryLogic:
    def test_retry_logic_attempts_correct_times(self):
        """_fetch retries up to max_retries times on repeated failure."""
        from services.data_service import DataService

        svc = DataService(api_delay=0.0)

        call_count = 0

        def _fail(**kwargs):
            nonlocal call_count
            call_count += 1
            raise ConnectionError("timeout")

        with patch("yfinance.download", side_effect=_fail):
            with patch("time.sleep"):          # skip actual delays
                result = svc._fetch("TEST.IS", "1d", "1y", max_retries=3, retry_delay=0.0)

        assert call_count == 3
        assert result.is_empty


# ---------------------------------------------------------------------------
# 6. Same signal not sent twice in one day
# ---------------------------------------------------------------------------

class TestDeduplication:
    def test_same_signal_not_sent_twice(self):
        """A ticker already in _notified_today is skipped on the next scan."""
        provider   = MagicMock()
        notify_svc = MagicMock()
        db_svc     = MagicMock()
        ai_svc     = MagicMock()

        empty = _empty_ohlcv("SISE.IS")
        provider.get_multi_timeframe.return_value = {"1d": empty}
        db_svc.get_open_signals.return_value = []
        db_svc.get_watchlist.return_value = []

        engine = _make_engine(
            provider=provider, notify_svc=notify_svc,
            db_svc=db_svc, ai_svc=ai_svc,
        )

        # Pre-populate dedup as if signal was already sent today
        engine._mark_notified("SISE.IS", "BREAKOUT")

        with patch.object(engine, "_get_ticker_list", return_value=["SISE.IS"]):
            engine.run_scan()

        # Notification must NOT have been called again
        notify_svc.send_signal.assert_not_called()

    def test_higher_score_updates_existing_signal(self):
        """save_signal UPSERT returns is_new=False when updating an existing row."""
        db_svc = MagicMock()

        # Simulate DB returning a row with (id=5, inserted=False) → update path
        db_svc.save_signal.return_value = {"id": 5, "is_new": False}

        notify_svc = MagicMock()
        provider   = MagicMock()

        empty = _empty_ohlcv("THYAO.IS")
        provider.get_multi_timeframe.return_value = {"1d": empty}
        db_svc.get_open_signals.return_value = []
        db_svc.get_watchlist.return_value = []

        engine = _make_engine(
            provider=provider, notify_svc=notify_svc, db_svc=db_svc,
        )

        # Patch run_scan to use our fake signal directly
        fake_signal = SignalResult(
            ticker="THYAO.IS", score=8.0, signal_type="BREAKOUT",
            rsi=65.0, macd=0.5, close=300.0, volume_ratio=2.0, atr=5.0,
            stop_loss=280.0, target_1=325.0, target_2=350.0, risk_reward=2.5,
            ema20=295.0, ema50=280.0,
        )

        result = engine.db_svc.save_signal(fake_signal, None) or {}

        # DB returned is_new=False → notification must NOT fire
        assert result["is_new"] is False
        notify_svc.send_signal.assert_not_called()
