"""
strategies/base.py — Abstract base class for all trading strategies.

The engine executes strategies without knowing their internals.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from core.models import OHLCVData, SignalResult


class TradingStrategy(ABC):
    """Every trading strategy implements this interface."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Strategy identifier: 'swing', 'intraday'"""
        ...

    @property
    @abstractmethod
    def label(self) -> str:
        """Telegram label prefix: '[SWING]', '[GÜN İÇİ]'"""
        ...

    @property
    @abstractmethod
    def timeframes(self) -> list[str]:
        """Required timeframes: ['1d', '4h'] or ['1h', '15m']"""
        ...

    @property
    @abstractmethod
    def scan_interval_minutes(self) -> int:
        """How often to scan in minutes: 240 or 60"""
        ...

    @property
    @abstractmethod
    def signal_threshold(self) -> float:
        """Minimum score for a strong signal: 7.0"""
        ...

    @property
    @abstractmethod
    def watch_threshold(self) -> float:
        """Minimum score for watchlist: 5.5"""
        ...

    @property
    @abstractmethod
    def provider_type(self) -> str:
        """Which provider to use: 'yfinance', 'twelvedata'"""
        ...

    @abstractmethod
    def analyze(
        self,
        ticker:   str,
        data:     dict[str, OHLCVData],
        raw_mode: bool = False,
    ) -> Optional[SignalResult]:
        """
        Run full analysis and return a SignalResult, or None if no signal.
        Implementations may cache the last computed DataFrame via get_last_df().
        """
        ...

    def get_last_df(self) -> Any:
        """
        Return the last computed indicator DataFrame.
        Override in subclasses; used by the engine to pass df to AI service.
        """
        return None

    def format_signal_message(self, signal: SignalResult) -> str:
        """
        Override to customize Telegram message format per strategy.
        Default delegates to the notification service format.
        """
        return f"{self.label} {signal.ticker} | {signal.score:.1f}/10"
