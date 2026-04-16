"""
data/cache.py — Provider-agnostic Redis cache service.

Any DataProvider can use this without depending on a specific provider.
Falls back silently when Redis is unavailable.
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class CacheService:
    """Thin Redis wrapper used by data providers."""

    def __init__(self, redis_url: str | None = None) -> None:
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
                logger.info("CacheService: Redis bağlantısı kuruldu: %s", redis_url)
            except Exception as exc:
                logger.warning("CacheService: Redis bağlanamadı, devre dışı: %s", exc)

    @property
    def available(self) -> bool:
        return self.redis is not None

    def get(self, key: str) -> Optional[bytes]:
        if self.redis is None:
            return None
        try:
            return self.redis.get(key)
        except Exception:
            return None

    def set(self, key: str, value: bytes, ttl: int) -> None:
        if self.redis is None:
            return
        try:
            self.redis.setex(key, ttl, value)
        except Exception:
            pass

    def delete(self, key: str) -> None:
        if self.redis is None:
            return
        try:
            self.redis.delete(key)
        except Exception:
            pass

    def make_key(self, provider: str, ticker: str, interval: str) -> str:
        return f"ohlcv:{provider}:{ticker}:{interval}"
