"""
config/__init__.py — Thin shim over config/settings.py.

All tuneable values live in settings.py (single source of truth).
This file re-exports them under legacy UPPER_CASE names so that
existing imports keep working unchanged:

    from config import get_tickers, ATR_STOP_MULTIPLIER, BLACKLIST, ...

Do NOT hardcode values here — read from settings.
"""
import json
import os

from config.settings import settings

# ── Re-export tuneable values (legacy names) ──────────────────────────────────

STRONG_SIGNAL_THRESHOLD  = settings.strong_signal_threshold
WATCH_THRESHOLD          = settings.watch_threshold

ATR_STOP_MULTIPLIER      = settings.atr_stop_multiplier
ATR_TARGET1_MULTIPLIER   = settings.atr_target1_multiplier
ATR_TARGET2_MULTIPLIER   = settings.atr_target2_multiplier
SIM_MIN_RR               = settings.sim_min_rr

BLACKLIST                = list(settings.blacklist)
WHITELIST                = list(settings.whitelist)
DISABLED_SIGNAL_TYPES    = list(settings.disabled_signal_types)
DISABLED_PATTERNS        = list(settings.disabled_patterns)
HIGH_CONFIDENCE_PATTERNS = list(settings.high_confidence_patterns)
ENABLED_SIGNAL_TYPES     = list(settings.enabled_signal_types)

# ── Ticker lists (data, not config) ──────────────────────────────────────────

BIST30 = [
    "THYAO", "EREGL", "SISE",  "KCHOL", "AKBNK",
    "GARAN", "YKBNK", "HALKB", "VAKBN", "ISCTR",
    "BIMAS", "FROTO", "TOASO", "ARCLK", "KORDS",
    "KRDMD", "PETKM", "TUPRS", "ASELS", "TCELL",
    "SAHOL", "EKGYO", "ENKAI", "TTKOM", "DOHOL",
    "PGSUS", "BRISA", "TAVHL", "LOGO",  "MAVI",
]

_BIST100_EXTRA = [
    "AEFES", "AGESA", "AKSEN", "ALARK", "ALBRK",
    "AYGAZ", "BAGFS", "BANVT", "BRYAT", "BVSAN",
    "CANTE", "CIMSA", "CLEBI", "DOAS",  "EGEEN",
    "ENJSA", "FENER", "GLYHO", "GOODY", "GOZDE",
    "GUBRF", "HEKTS", "ISDMR", "ISGYO", "JANTS",
    "KARSN", "KAYSE", "KCAER", "KLNMA", "KMPUR",
    "KONTR", "KONYA", "KTLEV", "LIDFA", "LINK",
    "LKMNH", "LUKSK", "MACKO", "MAGEN", "MARTI",
    "MGROS", "MMCAS", "MNDRS", "MPARK", "NETAS",
    "NTHOL", "NUGYO", "ODAS",  "ORCAY", "OTKAR",
    "OYAKC", "PARSN", "PENGD", "PKENT", "PLTUR",
    "PRKAB", "PRZMA", "RAYSG", "REEDR", "RTALB",
    "RUBNS", "RYSAS", "SELEC", "SILVR", "SKBNK",
    "SMART", "SNGYO", "TGSAS", "TKFEN", "TKNSA",
    "TLMAN", "TMSN",  "TRCAS", "TRGYO", "TRILC",
    "TTRAK", "TURSG", "ULKER", "USAK",  "VAKKO",
    "VERUS", "VESTL", "VKFYO",
]

BIST100 = BIST30 + [s for s in _BIST100_EXTRA if s not in BIST30]

# ── Custom tickers (JSON-backed) ──────────────────────────────────────────────

_CUSTOM_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "custom_tickers.json"
)


def _load_custom_tickers() -> list[str]:
    path = os.path.normpath(_CUSTOM_PATH)
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return [str(t).upper() for t in json.load(f) if t]
        except Exception:
            return []
    return []


def _save_custom_tickers(tickers: list[str]) -> None:
    path = os.path.normpath(_CUSTOM_PATH)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sorted(set(tickers)), f, ensure_ascii=False, indent=2)


def get_tickers(universe: str = "BIST30") -> list[str]:
    """Return Yahoo Finance ticker list, appending custom tickers from JSON."""
    symbols = list(BIST100 if universe == "BIST100" else BIST30)
    seen = set(symbols)
    for t in _load_custom_tickers():
        sym = t.replace(".IS", "").upper()
        if sym not in seen:
            symbols.append(sym)
            seen.add(sym)
    return [f"{s}.IS" for s in symbols]


# ── Startup validation ────────────────────────────────────────────────────────

def validate_config() -> None:
    """
    Verify that derived strategy configs agree with settings.py.
    Call at application startup (main.py / scheduler.py).
    Raises ConfigurationError if any value has drifted.
    """
    from config.exceptions import ConfigurationError
    from strategies.swing.config import SwingConfig
    from strategies.intraday.config import IntradayConfig

    errors: list[str] = []

    swing = SwingConfig()
    checks = [
        ("SwingConfig.signal_threshold",    swing.signal_threshold,    settings.strong_signal_threshold,  "settings.strong_signal_threshold"),
        ("SwingConfig.watch_threshold",     swing.watch_threshold,     settings.watch_threshold,           "settings.watch_threshold"),
        ("SwingConfig.atr_stop_multiplier", swing.atr_stop_multiplier, settings.atr_stop_multiplier,       "settings.atr_stop_multiplier"),
        ("SwingConfig.min_risk_reward",     swing.min_risk_reward,     settings.sim_min_rr,                "settings.sim_min_rr"),
    ]
    for name, actual, expected, src in checks:
        if actual != expected:
            errors.append(
                f"  {name} = {actual!r}  !=  {src} = {expected!r}"
                f"\n    Fix: strategies/swing/config.py or config/settings.py"
            )

    intra = IntradayConfig()
    intra_checks = [
        ("IntradayConfig.signal_threshold",    intra.signal_threshold,    settings.intraday_signal_threshold,       "settings.intraday_signal_threshold"),
        ("IntradayConfig.atr_stop_multiplier", intra.atr_stop_multiplier, settings.intraday_atr_stop_multiplier,   "settings.intraday_atr_stop_multiplier"),
        ("IntradayConfig.min_risk_reward",     intra.min_risk_reward,     settings.intraday_min_risk_reward,        "settings.intraday_min_risk_reward"),
    ]
    for name, actual, expected, src in intra_checks:
        if actual != expected:
            errors.append(
                f"  {name} = {actual!r}  !=  {src} = {expected!r}"
                f"\n    Fix: strategies/intraday/config.py or config/settings.py"
            )

    if errors:
        raise ConfigurationError(
            "Config drift detected — values differ between settings.py and strategy configs:\n"
            + "\n".join(errors)
        )
