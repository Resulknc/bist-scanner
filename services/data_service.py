"""
services/data_service.py — Data access service for BIST OHLCV data.

Wraps yfinance with a two-level TTL cache:
  1. In-memory dict  — always used, zero overhead
  2. Redis           — optional, used when redis_url is provided and reachable
     Falls back silently to memory-only if Redis is unavailable.
Only imports from core/ and stdlib (Redis import is lazy/optional).
"""
from __future__ import annotations

import logging
import pickle
import time
from dataclasses import dataclass

import pandas as pd
import yfinance as yf

from core.models import OHLCVData

logger = logging.getLogger(__name__)

# Cache TTL constants (seconds)
_TTL_1D = 3600   # 1 hour  — daily bars change slowly
_TTL_4H = 900    # 15 min  — 4H bars refresh more frequently


@dataclass
class _CacheEntry:
    data:       OHLCVData
    fetched_at: float   # time.time() at insertion
    ttl:        float   # seconds until stale


class DataService:
    """Fetches OHLCV data and ticker lists from Yahoo Finance."""

    def __init__(self, api_delay: float = 0.5, redis_url: str | None = None) -> None:
        self.api_delay = api_delay
        self._cache: dict[tuple, _CacheEntry] = {}

        # Redis — optional, silently disabled on failure
        self.redis = None
        if redis_url:
            try:
                import redis as redis_client
                client = redis_client.from_url(
                    redis_url,
                    decode_responses=False,
                    socket_connect_timeout=2,
                )
                client.ping()
                self.redis = client
                logger.info("Redis bağlantısı kuruldu: %s", redis_url)
            except Exception as exc:
                logger.warning("Redis bağlanamadı, cache devre dışı: %s", exc)

    # ------------------------------------------------------------------ public

    def get_ohlcv(
        self,
        ticker: str,
        interval: str = "1d",
        period: str   = "1y",
    ) -> OHLCVData:
        """
        Fetch OHLCV data for a ticker (TTL-cached).

        Returns OHLCVData with an empty DataFrame on failure.
        """
        ttl = _TTL_1D if interval in ("1d", "1wk", "1mo") else _TTL_4H
        cached = self._get_cached(ticker, interval, period)
        if cached is not None:
            return cached

        result = self._fetch(ticker, interval, period)
        self._set_cache(ticker, interval, period, result, ttl)
        return result

    def get_multi_timeframe(self, ticker: str) -> dict[str, OHLCVData]:
        """
        Fetch daily (1D) and 4H data in a single call.

        Returns:
            {"1d": OHLCVData, "4h": OHLCVData}

        Cache TTLs:
            1D → 3600 s (1 hour)
            4H →  900 s (15 minutes)
        """
        ohlcv_1d = self._get_cached(ticker, "1d", "6mo")
        if ohlcv_1d is None:
            ohlcv_1d = self._fetch(ticker, "1d", "6mo")
            self._set_cache(ticker, "1d", "6mo", ohlcv_1d, _TTL_1D)

        ohlcv_4h = self._get_cached(ticker, "60m", "60d")
        if ohlcv_4h is None:
            ohlcv_4h = self._fetch(ticker, "60m", "60d")
            self._set_cache(ticker, "60m", "60d", ohlcv_4h, _TTL_4H)
            # Resample 60m → 4H if we got data
            if not ohlcv_4h.is_empty:
                ohlcv_4h = self._resample_to_4h(ohlcv_4h)

        return {"1d": ohlcv_1d, "4h": ohlcv_4h}

    def get_ticker_list(self, universe: str = "BIST30") -> list[str]:
        """Return Yahoo Finance-formatted ticker list for the given universe."""
        from config import get_tickers
        return get_tickers(universe)

    # ------------------------------------------------------------------ cache

    def _cache_key(self, ticker: str, interval: str, period: str) -> tuple:
        return (ticker, interval, period)

    def _redis_key(self, ticker: str, interval: str, period: str) -> str:
        return f"bist:ohlcv:{ticker}:{interval}:{period}"

    def _get_from_redis(self, ticker: str, interval: str, period: str) -> OHLCVData | None:
        if self.redis is None:
            return None
        try:
            raw = self.redis.get(self._redis_key(ticker, interval, period))
            if raw is None:
                return None
            return pickle.loads(raw)  # noqa: S301
        except Exception:
            return None

    def _save_to_redis(
        self, ticker: str, interval: str, period: str,
        data: OHLCVData, ttl: int,
    ) -> None:
        if self.redis is None:
            return
        try:
            self.redis.setex(
                self._redis_key(ticker, interval, period),
                ttl,
                pickle.dumps(data),
            )
        except Exception:
            pass

    def _get_cached(self, ticker: str, interval: str, period: str) -> OHLCVData | None:
        # 1. Memory
        key   = self._cache_key(ticker, interval, period)
        entry = self._cache.get(key)
        if entry is not None:
            if time.time() - entry.fetched_at <= entry.ttl:
                logger.debug("Memory cache hit: %s %s %s", ticker, interval, period)
                return entry.data
            del self._cache[key]

        # 2. Redis
        data = self._get_from_redis(ticker, interval, period)
        if data is not None:
            logger.debug("Redis cache hit: %s %s %s", ticker, interval, period)
            # Warm memory cache (use remaining TTL approximation)
            ttl = _TTL_1D if interval in ("1d", "1wk", "1mo") else _TTL_4H
            self._cache[key] = _CacheEntry(data=data, fetched_at=time.time(), ttl=ttl)
            return data

        return None

    def _set_cache(
        self, ticker: str, interval: str, period: str,
        data: OHLCVData, ttl: float,
    ) -> None:
        key = self._cache_key(ticker, interval, period)
        self._cache[key] = _CacheEntry(data=data, fetched_at=time.time(), ttl=ttl)
        self._save_to_redis(ticker, interval, period, data, int(ttl))

    # ------------------------------------------------------------------ fetch

    def _fetch(
        self,
        ticker: str,
        interval: str,
        period: str,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> OHLCVData:
        _empty = OHLCVData(ticker=ticker, df=pd.DataFrame(),
                           interval=interval, period=period)
        for attempt in range(1, max_retries + 1):
            try:
                df = yf.download(
                    tickers=ticker,
                    interval=interval,
                    period=period,
                    progress=False,
                )
                if df.empty:
                    logger.warning("No data returned for %s [%s]", ticker, interval)
                    return _empty

                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)

                df = df[["Open", "High", "Low", "Close", "Volume"]]
                logger.info("Fetched %d rows for %s [%s]", len(df), ticker, interval)
                return OHLCVData(ticker=ticker, df=df, interval=interval, period=period)

            except Exception as exc:
                if attempt < max_retries:
                    wait = retry_delay * attempt
                    logger.warning(
                        "Fetch failed for %s [%s], attempt %d/%d, %.1fs içinde tekrar denenecek: %s",
                        ticker, interval, attempt, max_retries, wait, exc,
                    )
                    time.sleep(wait)
                else:
                    logger.error(
                        "Failed to fetch %s [%s] after %d attempts: %s",
                        ticker, interval, max_retries, exc,
                    )
        return _empty

    @staticmethod
    def _resample_to_4h(ohlcv: OHLCVData) -> OHLCVData:
        """Resample 60m OHLCV to 4H bars."""
        try:
            df = ohlcv.df.copy()
            df4 = df.resample("4h").agg({
                "Open":   "first",
                "High":   "max",
                "Low":    "min",
                "Close":  "last",
                "Volume": "sum",
            }).dropna()
            return OHLCVData(
                ticker=ohlcv.ticker, df=df4, interval="4h", period=ohlcv.period,
            )
        except Exception as exc:
            logger.error("Resample to 4H failed for %s: %s", ohlcv.ticker, exc)
            return ohlcv   # return 60m data as fallback
