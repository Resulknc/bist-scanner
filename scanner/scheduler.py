"""
scanner/scheduler.py — APScheduler-based scan scheduler.

Strategy schedules:
  Swing   : saatte bir, 10:00–18:00  Mon–Fri
  Intraday: 09:45 + her 30 dk, 10:00–18:00  Mon–Fri

Bot thread watchdog:
  Checks bot thread health every 60 seconds.
  Restarts up to 3 times on failure.
  Sends a direct HTTP Telegram alert if all restarts fail.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import urllib.request

from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_MISSED
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

logger = logging.getLogger(__name__)

_MAX_BOT_RESTARTS = 3


class ScannerScheduler:
    """Schedules recurring scans and manages the bot thread with a watchdog."""

    def __init__(self, engine, bot=None) -> None:
        self._engine    = engine
        self._bot       = bot
        self._scheduler = BlockingScheduler(timezone="Europe/Istanbul")
        self._scheduler.add_listener(
            self._job_listener, EVENT_JOB_ERROR | EVENT_JOB_MISSED,
        )

        # Watchdog state
        self._bot_thread:         threading.Thread | None = None
        self._bot_restart_count:  int   = 0
        self._start_time:         float = 0.0

    # ------------------------------------------------------------------ props

    @property
    def bot_alive(self) -> bool:
        return self._bot_thread is not None and self._bot_thread.is_alive()

    @property
    def bot_restarts(self) -> int:
        return self._bot_restart_count

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self._start_time if self._start_time else 0.0

    # ------------------------------------------------------------------ start

    def start(self) -> None:
        tz = "Europe/Istanbul"
        self._start_time = time.time()

        # ── Swing scan — saatte bir, 10:00–18:00 Istanbul ────────────────────
        swing = next((s for s in self._engine.strategies if s.name == "swing"), None)
        if swing:
            self._scheduler.add_job(
                self._run_swing_scan,
                CronTrigger(hour="10,11,12,13,14,15,16,17,18", minute=0,
                            day_of_week="mon-fri", timezone=tz),
                id="swing_scan",
                misfire_grace_time=300,
            )
            logger.info("Swing tarama zamanlandı — saatte bir, 10:00-18:00 Istanbul (Pzt-Cum)")

        # ── Intraday scan — yarım saatte bir, 09:45–18:00 Istanbul ──────────
        intraday = next((s for s in self._engine.strategies if s.name == "intraday"), None)
        if intraday:
            self._scheduler.add_job(
                self._run_intraday_scan,
                CronTrigger(hour=9, minute=45, day_of_week="mon-fri", timezone=tz),
                id="intraday_open",
                misfire_grace_time=300,
            )
            self._scheduler.add_job(
                self._run_intraday_scan,
                CronTrigger(hour="10,11,12,13,14,15,16,17,18", minute="0,30",
                            day_of_week="mon-fri", timezone=tz),
                id="intraday_halfhourly",
                misfire_grace_time=300,
            )
            logger.info("Intraday tarama zamanlandı — 09:45 + her 30 dk, 10:00-18:00 Istanbul (Pzt-Cum)")

        # Backward-compat fallback
        if not swing and not intraday:
            self._scheduler.add_job(
                self._run_scan_job,
                CronTrigger(hour="9,12,15", minute=0,
                            day_of_week="mon-fri", timezone=tz),
                id="scan_all",
                misfire_grace_time=300,
            )
            logger.info("Genel tarama zamanlandı — 09:00, 12:00, 15:00 Istanbul")

        # ── Active position tracker — every 15 min, market hours ─────────────
        self._scheduler.add_job(
            self._track_positions_job,
            CronTrigger(hour="9-17", minute="*/15", day_of_week="mon-fri", timezone=tz),
            id="position_tracker",
        )
        logger.info("Pozisyon takip zamanlandı — her 15 dk, 09:00-17:45 (Pzt-Cum)")

        # ── Midnight dedup reset ──────────────────────────────────────────────
        self._scheduler.add_job(
            self._reset_daily_dedup,
            CronTrigger(hour=0, minute=1, timezone=tz),
            id="midnight_dedup_reset",
        )

        # ── Bot thread watchdog — every 60 s ──────────────────────────────────
        if self._bot:
            self._start_bot_thread()
            self._scheduler.add_job(
                self._watchdog_bot_thread,
                "interval",
                seconds=60,
                id="bot_watchdog",
            )

        try:
            self._scheduler.start()
        except (KeyboardInterrupt, SystemExit):
            logger.info("Zamanlayici durduruldu.")

    # ------------------------------------------------------------------ bot thread management

    def _start_bot_thread(self) -> None:
        t = threading.Thread(target=self._bot.run, daemon=True, name="telegram-bot")
        t.start()
        self._bot_thread = t
        logger.info("Telegram bot thread baslatildi (restart #%d).", self._bot_restart_count)

    def _watchdog_bot_thread(self) -> None:
        if self._bot is None:
            return
        if self.bot_alive:
            return

        self._bot_restart_count += 1
        logger.error(
            "Telegram bot thread ölü! Restart #%d/%d deneniyor...",
            self._bot_restart_count, _MAX_BOT_RESTARTS,
        )

        if self._bot_restart_count <= _MAX_BOT_RESTARTS:
            try:
                self._start_bot_thread()
                logger.info("Bot thread yeniden başlatıldı (#%d).", self._bot_restart_count)
            except Exception as exc:
                logger.error("Bot thread restart hatası: %s", exc)
        else:
            logger.critical(
                "Bot thread %d restarttan sonra hâlâ ölü — doğrudan HTTP alarmı gönderiliyor.",
                _MAX_BOT_RESTARTS,
            )
            self._send_direct_alert(
                f"🔴 KRITIK: Telegram bot thread {_MAX_BOT_RESTARTS} restart sonrası "
                f"kurtarılamadı. Manuel müdahale gerekiyor."
            )

    def _send_direct_alert(self, text: str) -> None:
        """Send a Telegram message via raw HTTP — bypasses the dead bot library."""
        if self._bot is None:
            return
        try:
            url     = f"https://api.telegram.org/bot{self._bot.token}/sendMessage"
            payload = json.dumps({"chat_id": self._bot.chat_id, "text": text}).encode()
            req     = urllib.request.Request(
                url, data=payload, headers={"Content-Type": "application/json"}
            )
            urllib.request.urlopen(req, timeout=10)
        except Exception as exc:
            logger.error("Doğrudan Telegram HTTP alarmı gönderilemedi: %s", exc)

    # ------------------------------------------------------------------ jobs

    def _run_swing_scan(self) -> None:
        try:
            strategy = next((s for s in self._engine.strategies if s.name == "swing"), None)
            logger.info("Swing tarama basliyor...")
            self._engine.run_scan(strategy=strategy)
        except Exception as exc:
            logger.error("Swing tarama hatasi: %s", exc)

    def _run_intraday_scan(self) -> None:
        try:
            strategy = next((s for s in self._engine.strategies if s.name == "intraday"), None)
            logger.info("Intraday tarama basliyor...")
            self._engine.run_scan(strategy=strategy)
        except Exception as exc:
            logger.error("Intraday tarama hatasi: %s", exc)

    def _run_scan_job(self) -> None:
        try:
            logger.info("Zamanlanmis tarama basliyor...")
            self._engine.run_scan()
        except Exception as exc:
            logger.error("Tarama hatasi: %s", exc)

    def _track_positions_job(self) -> None:
        try:
            self._engine.track_active_positions()
        except Exception as exc:
            logger.error("Pozisyon takip hatası: %s", exc)

    def _reset_daily_dedup(self) -> None:
        try:
            self._engine.reset_daily_dedup()
        except Exception as exc:
            logger.error("Dedup sıfırlama hatası: %s", exc)

    def _job_listener(self, event) -> None:
        if event.code == EVENT_JOB_ERROR:
            logger.error(
                "Zamanlanmış iş çöktü [%s]: %s", event.job_id, event.exception,
            )
        else:
            logger.warning(
                "Zamanlanmış iş atlandı [%s] — sistem meşgul muydu? (planlanan: %s)",
                event.job_id, event.scheduled_run_time,
            )
