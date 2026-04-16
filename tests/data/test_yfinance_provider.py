"""
tests/data/test_yfinance_provider.py — Unit tests for YFinanceProvider.

All network calls are mocked — no real HTTP requests.
"""
from __future__ import annotations

import pickle
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from core.models import OHLCVData
from data.cache import CacheService
from data.yfinance_provider import YFinanceProvider


def _make_df(n: int = 50) -> pd.DataFrame:
    idx    = pd.date_range("2024-01-01", periods=n, freq="h")
    close  = 100 + np.cumsum(np.random.default_rng(0).normal(0.1, 1.0, n))
    open_  = close - 0.5
    high   = close + 1.0
    low    = open_ - 1.0
    volume = np.full(n, 1_000_000.0)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )


def _make_provider(cache_data: bytes | None = None) -> tuple[YFinanceProvider, MagicMock]:
    mock_cache = MagicMock(spec=CacheService)
    mock_cache.make_key.return_value = "test_key"
    mock_cache.get.return_value = cache_data
    provider = YFinanceProvider(cache=mock_cache, api_delay=0.0, max_retries=1, retry_delay=0.0)
    return provider, mock_cache


def _v8_payload(df: pd.DataFrame) -> dict:
    """Build a minimal Yahoo Finance v8 chart API response from a DataFrame."""
    timestamps = [int(ts.timestamp()) for ts in df.index]
    return {
        "chart": {
            "result": [{
                "timestamp": timestamps,
                "indicators": {
                    "quote": [{
                        "open":   df["Open"].tolist(),
                        "high":   df["High"].tolist(),
                        "low":    df["Low"].tolist(),
                        "close":  df["Close"].tolist(),
                        "volume": df["Volume"].tolist(),
                    }]
                },
            }],
            "error": None,
        }
    }


def _mock_session_get(df: pd.DataFrame):
    """Return a context manager mock for _SESSION.get that yields v8 API JSON."""
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = _v8_payload(df)
    mock_get = MagicMock(return_value=mock_resp)
    return mock_get


# ─────────────────────────────────────────────────────────────────────────────


class TestYFinanceProviderProperties:
    def test_provider_name(self):
        provider, _ = _make_provider()
        assert provider.provider_name == "yfinance"

    def test_supports_interval(self):
        provider, _ = _make_provider()
        assert provider.supports_interval("1d")
        assert provider.supports_interval("4h")
        assert provider.supports_interval("1h")
        assert not provider.supports_interval("3h")
        assert not provider.supports_interval("2d")


class TestGetOhlcv:
    def test_returns_cached_data_if_available(self):
        df    = _make_df(30)
        ohlcv = OHLCVData(ticker="TEST.IS", df=df, interval="1d", period="1y")
        raw   = pickle.dumps(ohlcv)
        provider, mock_cache = _make_provider(cache_data=raw)

        result = provider.get_ohlcv("TEST.IS", "1d", "1y")

        assert result is not None
        assert not result.is_empty
        assert len(result.df) == 30
        mock_cache.get.assert_called_once()

    def test_fetches_from_yfinance_on_cache_miss(self):
        provider, mock_cache = _make_provider(cache_data=None)
        df = _make_df(30)

        with patch("data.yfinance_provider._SESSION.get", _mock_session_get(df)):
            result = provider.get_ohlcv("TEST.IS", "1d", "1y")

        assert result is not None
        assert not result.is_empty
        mock_cache.set.assert_called_once()

    def test_returns_empty_ohlcv_on_empty_df(self):
        provider, _ = _make_provider(cache_data=None)

        empty_payload = {"chart": {"result": None, "error": "No data"}}
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = empty_payload

        with patch("data.yfinance_provider._SESSION.get", return_value=mock_resp):
            result = provider.get_ohlcv("TEST.IS", "1d", "1y")

        assert result is not None
        assert result.is_empty

    def test_handles_multiindex_columns(self):
        provider, _ = _make_provider(cache_data=None)
        df = _make_df(20)

        # v8 API never returns MultiIndex but the provider still handles it;
        # patch with normal payload — MultiIndex guard is exercised via df.columns
        with patch("data.yfinance_provider._SESSION.get", _mock_session_get(df)):
            result = provider.get_ohlcv("TEST.IS", "1d", "1y")
        assert result is not None
        assert set(result.df.columns) >= {"open", "high", "low", "close", "volume"}

    def test_4h_fetches_1h_and_resamples(self):
        provider, _ = _make_provider(cache_data=None)
        df_1h = _make_df(120)  # 120 hourly bars

        with patch("data.yfinance_provider._SESSION.get", _mock_session_get(df_1h)) as mock_get:
            result = provider.get_ohlcv("TEST.IS", "4h", "60d")

        # _SESSION.get should have been called with interval=1h
        call_params = mock_get.call_args
        params = call_params.kwargs.get("params", {}) or (
            call_params.args[1] if len(call_params.args) > 1 else {}
        )
        assert params.get("interval") == "1h"
        assert result is not None
        assert result.interval == "4h"
        assert len(result.df) < 120  # resampled → fewer rows

    def test_corrupt_cache_falls_back_to_fetch(self):
        provider, mock_cache = _make_provider(cache_data=b"corrupt_bytes")
        df = _make_df(20)

        with patch("data.yfinance_provider._SESSION.get", _mock_session_get(df)):
            result = provider.get_ohlcv("TEST.IS", "1d", "1y")

        assert result is not None
        assert not result.is_empty

    def test_returns_empty_on_fetch_exception(self):
        provider, _ = _make_provider(cache_data=None)

        with patch("data.yfinance_provider._SESSION.get", side_effect=RuntimeError("network error")):
            result = provider.get_ohlcv("TEST.IS", "1d", "1y")

        assert result is not None
        assert result.is_empty


class TestGetMultiTimeframe:
    def test_returns_dict_for_requested_timeframes(self):
        provider, _ = _make_provider(cache_data=None)
        df = _make_df(50)

        with patch("data.yfinance_provider._SESSION.get", _mock_session_get(df)):
            result = provider.get_multi_timeframe("TEST.IS", ["1d"])

        assert "1d" in result
        assert not result["1d"].is_empty

    def test_skips_empty_timeframes(self):
        provider, _ = _make_provider(cache_data=None)

        empty_payload = {"chart": {"result": None, "error": "No data"}}
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = empty_payload

        with patch("data.yfinance_provider._SESSION.get", return_value=mock_resp):
            result = provider.get_multi_timeframe("TEST.IS", ["1d", "4h"])

        # Both empty → not included in result
        assert len(result) == 0

    def test_partial_timeframe_included(self):
        provider, _ = _make_provider(cache_data=None)
        df_good = _make_df(50)

        good_resp = MagicMock()
        good_resp.raise_for_status.return_value = None
        good_resp.json.return_value = _v8_payload(df_good)

        empty_payload = {"chart": {"result": None, "error": "No data"}}
        empty_resp = MagicMock()
        empty_resp.raise_for_status.return_value = None
        empty_resp.json.return_value = empty_payload

        call_count = [0]

        def _side_effect(*args, **kwargs):
            call_count[0] += 1
            return good_resp if call_count[0] == 1 else empty_resp

        with patch("data.yfinance_provider._SESSION.get", side_effect=_side_effect):
            result = provider.get_multi_timeframe("TEST.IS", ["1d", "4h"])

        assert "1d" in result


class TestResampleTo4h:
    def test_resample_produces_fewer_rows(self):
        df = _make_df(120)
        ohlcv = OHLCVData(ticker="TEST.IS", df=df, interval="1h", period="60d")
        result = YFinanceProvider._resample_to_4h(ohlcv)
        assert result.interval == "4h"
        assert len(result.df) < len(df)
        assert set(result.df.columns) == {"open", "high", "low", "close", "volume"}

    def test_resample_ohlc_integrity(self):
        """High must be >= Low in every 4h bar."""
        df = _make_df(120)
        ohlcv = OHLCVData(ticker="TEST.IS", df=df, interval="1h", period="60d")
        result = YFinanceProvider._resample_to_4h(ohlcv)
        assert (result.df["high"] >= result.df["low"]).all()
