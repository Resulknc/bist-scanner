"""
strategies/swing/config.py — Configuration for the Swing trading strategy.

All tuneable defaults come from config/settings.py (single source of truth).
Instantiate via SwingConfig() or SwingConfig.from_settings(settings).
"""
from __future__ import annotations

from dataclasses import dataclass, field


def _s():
    """Lazy accessor for the settings singleton (avoids circular-import issues)."""
    from config.settings import settings
    return settings


@dataclass
class SwingConfig:
    # ── Thresholds ────────────────────────────────────────────────────────────
    signal_threshold: float = field(default_factory=lambda: _s().strong_signal_threshold)
    watch_threshold:  float = field(default_factory=lambda: _s().watch_threshold)

    # ── MTF CONFLICT filtering ────────────────────────────────────────────────
    filter_mtf_conflict: bool = True

    # ── ATR multipliers ───────────────────────────────────────────────────────
    atr_stop_multiplier:    float = field(default_factory=lambda: _s().atr_stop_multiplier)
    atr_target1_multiplier: float = field(default_factory=lambda: _s().atr_target1_multiplier)
    atr_target2_multiplier: float = field(default_factory=lambda: _s().atr_target2_multiplier)
    min_risk_reward:        float = field(default_factory=lambda: _s().sim_min_rr)

    # ── RSI filter ────────────────────────────────────────────────────────────
    rsi_overbought_filter: float = field(default_factory=lambda: _s().rsi_overbought_filter)

    # ── Small cap spread protection ───────────────────────────────────────────
    small_cap_atr_adjustment:  float = field(default_factory=lambda: _s().small_cap_atr_adjustment)
    small_cap_range_threshold: float = field(default_factory=lambda: _s().small_cap_range_threshold)

    # ── Pre-signal filter ─────────────────────────────────────────────────────
    pre_signal_min_score: float = field(default_factory=lambda: _s().min_score)

    # ── Lists (populated in __post_init__ from settings if empty) ─────────────
    blacklist:                list[str] = field(default_factory=list)
    whitelist:                list[str] = field(default_factory=list)
    disabled_patterns:        list[str] = field(default_factory=list)
    disabled_signal_types:    list[str] = field(default_factory=list)
    high_confidence_patterns: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        s = _s()
        if not self.blacklist:
            self.blacklist = list(s.blacklist)
        if not self.whitelist:
            self.whitelist = list(s.whitelist)
        if not self.disabled_patterns:
            self.disabled_patterns = list(s.disabled_patterns)
        if not self.disabled_signal_types:
            self.disabled_signal_types = list(s.disabled_signal_types)
        if not self.high_confidence_patterns:
            self.high_confidence_patterns = list(s.high_confidence_patterns)

    @classmethod
    def from_settings(cls, settings) -> "SwingConfig":
        """Build a SwingConfig explicitly from a settings object."""
        return cls(
            signal_threshold          = settings.strong_signal_threshold,
            watch_threshold           = settings.watch_threshold,
            rsi_overbought_filter     = settings.rsi_overbought_filter,
            atr_stop_multiplier       = settings.atr_stop_multiplier,
            atr_target1_multiplier    = settings.atr_target1_multiplier,
            atr_target2_multiplier    = settings.atr_target2_multiplier,
            min_risk_reward           = settings.sim_min_rr,
            blacklist                 = list(settings.blacklist),
            whitelist                 = list(settings.whitelist),
            disabled_patterns         = list(settings.disabled_patterns),
            disabled_signal_types     = list(settings.disabled_signal_types),
            high_confidence_patterns  = list(settings.high_confidence_patterns),
            small_cap_atr_adjustment  = settings.small_cap_atr_adjustment,
            small_cap_range_threshold = settings.small_cap_range_threshold,
        )
