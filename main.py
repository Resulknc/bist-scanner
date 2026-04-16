"""
main.py — Application entry point.

Wires together all services, providers, and strategies via dependency
injection and starts the scheduler.

Run with:  python main.py
  Dashboard: http://localhost:8080
"""
from __future__ import annotations

import io
import logging
import signal as _signal
import sys
import threading

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from config.settings import settings
from data.cache import CacheService
from data.yfinance_provider import YFinanceProvider
from scanner.bot import TelegramBot
from scanner.engine import ScannerEngine
from scanner.scheduler import ScannerScheduler
from services.ai_service import AIService
from services.database import DatabaseService
from services.notification import NotificationService
from strategies.intraday import IntradayConfig, IntradayStrategy
from strategies.swing import SwingConfig, SwingStrategy


def _build_services():
    cache      = CacheService(redis_url=settings.redis_url)
    ai_svc     = AIService(api_key=settings.anthropic_api_key, mock_mode=settings.ai_mock_mode)
    notify_svc = NotificationService(token=settings.telegram_bot_token, chat_id=settings.telegram_chat_id)
    db_svc     = DatabaseService(database_url=settings.database_url)
    return cache, ai_svc, notify_svc, db_svc


def _build_engine(cache, ai_svc, notify_svc, db_svc) -> ScannerEngine:
    providers = {
        "yfinance": YFinanceProvider(cache=cache, api_delay=settings.api_delay),
    }
    strategies = [
        SwingStrategy(config=SwingConfig.from_settings(settings)),
        IntradayStrategy(config=IntradayConfig()),
    ]
    return ScannerEngine(
        strategies=strategies,
        providers=providers,
        ai_svc=ai_svc,
        notify_svc=notify_svc,
        db_svc=db_svc,
        universe=settings.scan_universe,
        api_delay=settings.api_delay,
        notify_delay=settings.notify_delay,
        cache=cache,
    )


def _configure_logging() -> None:
    import os
    logs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(logs_dir, "scanner.log")

    fmt = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    for noisy in ("yfinance", "peewee", "urllib3", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _setup_shutdown(notify_svc, db_svc) -> None:
    def _handler(signum, frame):
        logger = logging.getLogger(__name__)
        logger.info("Kapatma sinyali alındı (%d), durduruluyor...", signum)
        try:
            notify_svc.send_message("🔴 Scanner durduruldu.")
        except Exception:
            pass
        try:
            db_svc.close()
        except Exception:
            pass
        sys.exit(0)

    _signal.signal(_signal.SIGINT, _handler)
    try:
        _signal.signal(_signal.SIGTERM, _handler)
    except (OSError, ValueError):
        pass


def _start_api(cache, db_svc, engine, scheduler) -> None:
    import uvicorn
    from api.main import app as api_app

    api_app.state.db_svc    = db_svc
    api_app.state.cache     = cache
    api_app.state.engine    = engine
    api_app.state.scheduler = scheduler

    logger = logging.getLogger(__name__)
    logger.info("API sunucusu başlatılıyor — http://0.0.0.0:8080")
    uvicorn.run(api_app, host="0.0.0.0", port=8080, reload=False, log_level="warning")


_WEAK_API_KEYS = {"changeme", "test", "secret", "password", "admin", "123456", ""}
_WEAK_ENV_VALUES = {
    "anthropic_api_key":  {"your-anthropic-api-key", ""},
    "telegram_bot_token": {"your-telegram-bot-token", ""},
    "telegram_chat_id":   {"your-telegram-chat-id", ""},
    "database_url":       {"your-database-url", ""},
}


def _validate_secrets() -> None:
    logger = logging.getLogger(__name__)

    key = settings.dashboard_api_key
    if not key or key.lower() in _WEAK_API_KEYS or len(key) < 16:
        raise ValueError(
            "dashboard_api_key must be a secure value (min 16 chars, not a placeholder). "
            "Set DASHBOARD_API_KEY in your .env file."
        )

    warnings: list[str] = []
    for field, placeholders in _WEAK_ENV_VALUES.items():
        val = str(getattr(settings, field, "") or "")
        if val in placeholders:
            warnings.append(f"  {field.upper()} looks like a placeholder value")

    if warnings:
        for w in warnings:
            logger.warning("SECURITY WARNING — %s", w)


def main() -> None:
    _configure_logging()
    _validate_secrets()

    cache, ai_svc, notify_svc, db_svc = _build_services()
    db_svc.ensure_schema()
    engine = _build_engine(cache, ai_svc, notify_svc, db_svc)
    _setup_shutdown(notify_svc, db_svc)

    bot = None
    if settings.telegram_bot_token:
        bot = TelegramBot(
            token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
            engine=engine,
            db_svc=db_svc,
            ai_svc=ai_svc,
            notify_svc=notify_svc,
            cache_svc=cache,
        )

    # Create scheduler before API thread so app.state.scheduler is always set
    scheduler = ScannerScheduler(engine=engine, bot=bot)

    api_thread = threading.Thread(
        target=_start_api,
        args=(cache, db_svc, engine, scheduler),
        daemon=True,
        name="api-server",
    )
    api_thread.start()

    scheduler.start()


if __name__ == "__main__":
    main()
