"""
config/settings.py — Pydantic-based application settings.

Single source of truth for all tuneable parameters.
Reads from environment variables / .env file.

Usage:
    from config.settings import settings
    print(settings.strong_signal_threshold)
"""
from __future__ import annotations

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from config.exceptions import ConfigurationError


class Settings(BaseSettings):
    """Application-wide settings loaded from .env / environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── API credentials ───────────────────────────────────────────────────────
    anthropic_api_key: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    database_url: str = ""
    dashboard_api_key: str = ""
    redis_url: str = "redis://localhost:6379"

    # ── Scanner ───────────────────────────────────────────────────────────────
    scan_universe: str = "BIST30"
    strong_signal_threshold: float = 7.0
    watch_threshold: float = 6.0          # raised from 5.5 (29% success filter)
    ai_mock_mode: bool = True

    # ── Backtest signal collection ────────────────────────────────────────────
    min_score: float = 7.0                # minimum score to record a backtest trade

    # ── Swing ATR config (Config D) ───────────────────────────────────────────
    atr_stop_multiplier: float = 1.5
    atr_target1_multiplier: float = 2.5
    atr_target2_multiplier: float = 4.0
    sim_min_rr: float = 1.3

    # ── Intraday ATR config ───────────────────────────────────────────────────
    intraday_atr_stop_multiplier:    float = 1.0
    intraday_atr_target1_multiplier: float = 1.8
    intraday_atr_target2_multiplier: float = 2.5
    intraday_min_risk_reward:        float = 1.5
    intraday_signal_threshold:       float = 6.5
    intraday_watch_threshold:        float = 5.5

    # ── Signal-type filter (set by swing optimizer) ───────────────────────────
    enabled_signal_types: list[str] = [
        "TREND_CONTINUATION", "SQUEEZE", "BREAKOUT", "GOLDEN_CROSS",
    ]

    # ── Per-signal-type min_score overrides ───────────────────────────────────
    # Keys override the default min_score for that signal type only.
    # Any type not in this dict falls back to min_score (7.0).
    #   SQUEEZE: EV=0.275 — raise bar to filter low-quality entries
    #   GOLDEN_CROSS: EV=0.749 — high quality, lower the bar slightly
    per_type_min_score: dict[str, float] = {
        "SQUEEZE":      8.0,
        "GOLDEN_CROSS": 6.5,
        "BREAKOUT":     7.5,   # 30% WR / near-zero EV — raise bar
        "WEAK":        99.0,   # negative EV (-0.67% avg) — effectively disabled
    }

    # ── Pattern config ────────────────────────────────────────────────────────
    disabled_patterns: list[str] = ["INSIDE_BAR", "DOJI"]
    high_confidence_patterns: list[str] = [
        "CUP_AND_HANDLE",
        "SYMMETRICAL_TRIANGLE",
        "DESCENDING_CHANNEL",
        "INVERSE_HEAD_AND_SHOULDERS",
    ]

    # ── Ticker lists ──────────────────────────────────────────────────────────
    blacklist: list[str] = ["PGSUS", "BRISA", "PKENT", "PLTUR"]
    whitelist: list[str] = ["TUPRS", "ASELS", "SISE", "VERUS", "RUBNS"]
    disabled_signal_types: list[str] = ["OVERSOLD_BOUNCE"]
    custom_tickers: list[str] = []

    # ── Small cap spread protection ──────────────────────────────────────────
    # Widens the ATR stop multiplier for tickers where avg daily H-L range is
    # less than small_cap_range_threshold × ATR_pct (proxy for wide spread / low liquidity).
    small_cap_atr_adjustment:  float = 0.3   # added to atr_stop_multiplier when condition met
    small_cap_range_threshold: float = 2.0   # multiplier on ATR_pct for the range check

    # ── Market regime thresholds ─────────────────────────────────────────────
    # Added to per-type min_score when XU100 is in NEUTRAL or BEAR regime.
    # BULL regime: no bump (use per_type_min_score as-is)
    regime_neutral_bump: float = 0.5
    regime_bear_bump:    float = 1.5

    # ── RSI filter ────────────────────────────────────────────────────────────
    rsi_overbought_filter: float = 70.0

    # ── Timing ────────────────────────────────────────────────────────────────
    api_delay: float = 0.5       # seconds between yfinance requests
    notify_delay: float = 2.0    # seconds between Telegram sends

    @field_validator(
        "disabled_patterns", "high_confidence_patterns",
        "blacklist", "whitelist", "disabled_signal_types",
        "custom_tickers", "enabled_signal_types",
        mode="before",
    )
    @classmethod
    def _parse_list(cls, v):
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return v

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        """Fail fast if internal values are obviously inconsistent."""
        if self.min_score > self.strong_signal_threshold:
            raise ConfigurationError(
                f"min_score ({self.min_score}) > strong_signal_threshold "
                f"({self.strong_signal_threshold}): backtest would collect no "
                "trades that pass live threshold.\n"
                "  Fix: lower min_score or raise strong_signal_threshold in settings.py"
            )
        return self


# Module-level singleton — import this everywhere
settings = Settings()
