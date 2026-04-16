"""
data/yfinance_provider.py — Yahoo Finance implementation of DataProvider.

Uses the v8 chart API directly (query2.finance.yahoo.com/v8/finance/chart)
instead of yf.download() / yf.Ticker.history() to avoid crumb/cookie issues
that arise in containerised (Docker) environments.
"""
from __future__ import annotations

import logging
import pickle
import time
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import requests

from core.models import OHLCVData
from data.base import DataProvider
from data.cache import CacheService

logger = logging.getLogger(__name__)

# Cache TTL constants (seconds)
_TTL_DAY   = 3600  # 1 hour  — daily bars change slowly
_TTL_INTRA =  900  # 15 min  — intraday bars refresh more frequently

_YF_API = "https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"

# Shared session with browser-like headers to bypass bot detection
_SESSION = requests.Session()
_SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept":          "application/json",
    "Accept-Language": "en-US,en;q=0.9",
})

# period string → days (for building period1/period2 timestamps)
_PERIOD_DAYS: dict[str, int] = {
    "1d":   1,   "5d":   5,   "7d":   7,
    "1mo":  30,  "3mo":  90,  "6mo": 180,
    "1y":  365,  "2y":  730,  "5y": 1825,
    "10y": 3650, "60d":  60,  "730d": 730,
}


def _period_to_timestamps(period: str) -> tuple[int, int]:
    """Convert a period string to (period1, period2) Unix timestamps."""
    days = _PERIOD_DAYS.get(period)
    if days is None:
        # Try parsing "Nd" or "Ny" patterns
        if period.endswith("d"):
            days = int(period[:-1])
        elif period.endswith("y"):
            days = int(period[:-1]) * 365
        else:
            days = 365  # fallback
    now   = datetime.now()
    start = now - timedelta(days=days)
    return int(start.timestamp()), int(now.timestamp())


class YFinanceProvider(DataProvider):
    """Fetches OHLCV data via Yahoo Finance v8 chart API with Redis caching."""

    provider_name = "yfinance"

    SUPPORTED_INTERVALS = ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1wk"]

    # Maximum lookback period per interval
    INTERVAL_MAX_PERIOD: dict[str, str] = {
        "1m":  "7d",
        "5m":  "60d",
        "15m": "7d",
        "30m": "60d",
        "1h":  "60d",
        "4h":  "60d",   # fetched as 1h then resampled
        "1d":  "2y",
        "1wk": "5y",
    }

    def __init__(
        self,
        cache:        CacheService,
        api_delay:    float = 0.5,
        max_retries:  int   = 3,
        retry_delay:  float = 2.0,
    ) -> None:
        self._cache       = cache
        self._api_delay   = api_delay
        self._max_retries = max_retries
        self._retry_delay = retry_delay

    # ------------------------------------------------------------------ public

    def supports_interval(self, interval: str) -> bool:
        return interval in self.SUPPORTED_INTERVALS

    def get_ohlcv(
        self,
        ticker:   str,
        interval: str,
        period:   str,
    ) -> Optional[OHLCVData]:
        """
        Fetch OHLCV data with two-level caching:
        1. Redis (if available)
        2. Yahoo Finance v8 chart API

        4h is not natively supported — fetches 1h and resamples.
        """
        fetch_interval = "1h" if interval == "4h" else interval

        cache_key = self._cache.make_key(self.provider_name, ticker, interval)
        raw = self._cache.get(cache_key)
        if raw:
            try:
                cached = pickle.loads(raw)  # noqa: S301
                logger.debug("Cache hit: %s [%s]", ticker, interval)
                return cached
            except Exception:
                pass

        data = self._fetch(ticker, fetch_interval, period)
        if data is None:
            return None

        if interval == "4h" and not data.is_empty:
            data = self._resample_to_4h(data)

        ttl = _TTL_DAY if interval in ("1d", "1wk") else _TTL_INTRA
        try:
            self._cache.set(cache_key, pickle.dumps(data), ttl)
        except Exception:
            pass

        return data

    def get_multi_timeframe(
        self,
        ticker:     str,
        timeframes: list[str],
    ) -> dict[str, OHLCVData]:
        result: dict[str, OHLCVData] = {}
        for tf in timeframes:
            period = self.INTERVAL_MAX_PERIOD.get(tf, "1y")
            data   = self.get_ohlcv(ticker, tf, period)
            if data and not data.is_empty:
                result[tf] = data
            if tf != timeframes[-1]:
                time.sleep(self._api_delay)
        return result

    # ------------------------------------------------------------------ fetch

    def _fetch(
        self,
        ticker:   str,
        interval: str,
        period:   str,
    ) -> Optional[OHLCVData]:
        empty = OHLCVData(ticker=ticker, df=pd.DataFrame(),
                          interval=interval, period=period)
        url = _YF_API.format(ticker=ticker)
        p1, p2 = _period_to_timestamps(period)

        for attempt in range(1, self._max_retries + 1):
            try:
                resp = _SESSION.get(
                    url,
                    params={"interval": interval, "period1": p1, "period2": p2},
                    timeout=30,
                )
                resp.raise_for_status()
                payload = resp.json()

                result = (payload.get("chart") or {}).get("result")
                if not result:
                    error = (payload.get("chart") or {}).get("error")
                    logger.warning("No data for %s [%s]: %s", ticker, interval, error)
                    return empty

                chart   = result[0]
                timestamps = chart.get("timestamp", [])
                quote   = chart["indicators"]["quote"][0]

                if not timestamps:
                    logger.warning("Empty timestamp list for %s [%s]", ticker, interval)
                    return empty

                df = pd.DataFrame(
                    {
                        "open":   quote.get("open"),
                        "high":   quote.get("high"),
                        "low":    quote.get("low"),
                        "close":  quote.get("close"),
                        "volume": quote.get("volume"),
                    },
                    index=pd.to_datetime(timestamps, unit="s"),
                )
                # Savunma: MultiIndex oluşursa ilk seviyeyi tut
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.droplevel(1)

                df = df.dropna(subset=["close"])

                if df.empty:
                    logger.warning("No data returned for %s [%s]", ticker, interval)
                    return empty

                # Drop incomplete (still-forming) bar: volume=0 on the last candle
                if len(df) > 1 and df["volume"].iloc[-1] == 0:
                    logger.debug("Incomplete bar atlandı: %s %s", ticker, df.index[-1])
                    df = df.iloc[:-1]

                logger.info("Fetched %d rows for %s [%s]", len(df), ticker, interval)
                return OHLCVData(ticker=ticker, df=df, interval=interval, period=period)

            except Exception as exc:
                if attempt < self._max_retries:
                    wait = self._retry_delay * attempt
                    logger.warning(
                        "Fetch failed %s [%s] attempt %d/%d, retry in %.1fs: %s",
                        ticker, interval, attempt, self._max_retries, wait, exc,
                    )
                    time.sleep(wait)
                else:
                    logger.error(
                        "Failed %s [%s] after %d attempts: %s",
                        ticker, interval, self._max_retries, exc,
                    )
        return empty

    @staticmethod
    def _resample_to_4h(ohlcv: OHLCVData) -> OHLCVData:
        try:
            df = ohlcv.df.copy()
            df.columns = [c.lower() for c in df.columns]
            df4 = df.resample("4h").agg({
                "open":   "first",
                "high":   "max",
                "low":    "min",
                "close":  "last",
                "volume": "sum",
            }).dropna()
            return OHLCVData(
                ticker=ohlcv.ticker, df=df4, interval="4h", period=ohlcv.period,
            )
        except Exception as exc:
            logger.error("Resample to 4H failed for %s: %s", ohlcv.ticker, exc)
            return ohlcv
