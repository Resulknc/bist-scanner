"""
data/base.py — Abstract interface for all data providers.

Engine only knows DataProvider; it never depends on a specific implementation.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from core.models import OHLCVData


class DataProvider(ABC):
    """All data sources implement this interface."""

    @abstractmethod
    def get_ohlcv(
        self,
        ticker:   str,
        interval: str,
        period:   str,
    ) -> Optional[OHLCVData]:
        """Return OHLCV data, or None on failure."""
        ...

    @abstractmethod
    def get_multi_timeframe(
        self,
        ticker:     str,
        timeframes: list[str],
    ) -> dict[str, OHLCVData]:
        """
        Return data for multiple timeframes.
        Example return: {"1d": OHLCVData, "4h": OHLCVData}
        Missing timeframes are simply absent from the dict.
        """
        ...

    @abstractmethod
    def supports_interval(self, interval: str) -> bool:
        """Does this provider support the given interval?"""
        ...

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Unique provider name: 'yfinance', 'twelvedata', etc."""
        ...
