"""
strategies/intraday/config.py — Configuration for the Intraday trading strategy.

All tuneable defaults come from config/settings.py (single source of truth).
Instantiate via IntradayConfig() or IntradayConfig.from_settings(settings).
"""
from __future__ import annotations

from dataclasses import dataclass, field


def _s():
    """Lazy accessor for the settings singleton (avoids circular-import issues)."""
    from config.settings import settings
    return settings


@dataclass
class IntradayConfig:
    # ── Thresholds ────────────────────────────────────────────────────────────
    signal_threshold: float = field(default_factory=lambda: _s().intraday_signal_threshold)
    watch_threshold:  float = field(default_factory=lambda: _s().intraday_watch_threshold)

    # ── ATR multipliers (tighter stops for intraday) ──────────────────────────
    atr_stop_multiplier:    float = field(default_factory=lambda: _s().intraday_atr_stop_multiplier)
    atr_target1_multiplier: float = field(default_factory=lambda: _s().intraday_atr_target1_multiplier)
    atr_target2_multiplier: float = field(default_factory=lambda: _s().intraday_atr_target2_multiplier)
    min_risk_reward:        float = field(default_factory=lambda: _s().intraday_min_risk_reward)

    # ── Timeframes ────────────────────────────────────────────────────────────
    primary_tf:   str = "1h"
    secondary_tf: str = "15m"

    # ── Market hours (Istanbul / BIST) ────────────────────────────────────────
    market_open:  str = "09:45"
    market_close: str = "18:10"

    # ── RSI filter ────────────────────────────────────────────────────────────
    rsi_overbought_filter: float = field(default_factory=lambda: _s().rsi_overbought_filter)

    # ── Lists ─────────────────────────────────────────────────────────────────
    blacklist: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.blacklist:
            self.blacklist = list(_s().blacklist)

    @classmethod
    def from_settings(cls, settings) -> "IntradayConfig":
        """Build an IntradayConfig explicitly from a settings object."""
        return cls(
            signal_threshold          = settings.intraday_signal_threshold,
            watch_threshold           = settings.intraday_watch_threshold,
            atr_stop_multiplier       = settings.intraday_atr_stop_multiplier,
            atr_target1_multiplier    = settings.intraday_atr_target1_multiplier,
            atr_target2_multiplier    = settings.intraday_atr_target2_multiplier,
            min_risk_reward           = settings.intraday_min_risk_reward,
            rsi_overbought_filter     = settings.rsi_overbought_filter,
            blacklist                 = list(settings.blacklist),
        )
