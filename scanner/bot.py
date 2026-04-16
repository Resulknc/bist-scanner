"""
scanner/bot.py — Telegram command bot with injected services.

Commands:
  /ekle   TICKER  — Add ticker to scan list
  /cikar  TICKER  — Remove ticker from scan list
  /analiz TICKER  — On-demand single-ticker analysis
  /liste          — Show full scan list
  /izleme         — Show active watchlist
  /durum          — System status dashboard
  /yardim         — Help / command list
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime

from telegram import Update
from telegram.error import Conflict
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes

from services.ai_service import AIService
from services.database import DatabaseService
from services.notification import NotificationService

logger = logging.getLogger(__name__)

# Only this chat ID may issue commands
from config.settings import settings
_ALLOWED_CHAT_IDS: frozenset[str] = frozenset(
    {str(settings.telegram_chat_id)} if settings.telegram_chat_id else set()
)


def _norm(raw: str) -> str:
    """MAVI -> MAVI.IS  |  MAVI.IS -> MAVI.IS"""
    t = raw.strip().upper()
    return t if t.endswith(".IS") else f"{t}.IS"


def _age_str(added_at) -> str:
    if not added_at:
        return "?"
    try:
        now  = datetime.now()
        ts   = added_at.replace(tzinfo=None) if hasattr(added_at, "replace") else added_at
        diff = (now - ts).total_seconds()
        if diff < 3600:
            return f"{int(diff / 60)} dakika"
        if diff < 86400:
            return f"{int(diff / 3600)} saat"
        return f"{int(diff / 86400)} gun"
    except Exception:
        return "?"


class TelegramBot:
    """Telegram command bot driven by injected services."""

    def __init__(
        self,
        token:      str,
        chat_id:    str,
        engine,
        db_svc:     DatabaseService,
        ai_svc:     AIService,
        notify_svc: NotificationService,
        cache_svc=None,
    ) -> None:
        self.token      = token
        self.chat_id    = chat_id
        self.engine     = engine
        self.db_svc     = db_svc
        self.ai_svc     = ai_svc
        self.notify_svc = notify_svc
        self.cache_svc  = cache_svc
        self._start_time: float = time.time()

    # ------------------------------------------------------------------ auth

    @staticmethod
    async def _is_authorized(update: Update) -> bool:
        """Return True if the sender is in the allowed-chat whitelist."""
        chat_id = str(update.effective_chat.id) if update.effective_chat else ""
        if chat_id not in _ALLOWED_CHAT_IDS:
            logger.warning("Unauthorized access attempt: chat_id=%s", chat_id)
            if update.message:
                await update.message.reply_text("⛔ Unauthorized")
            return False
        return True

    # ------------------------------------------------------------------ handlers

    async def cmd_ekle(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._is_authorized(update):
            return
        if not context.args:
            await update.message.reply_text("Kullanim: /ekle TICKER  (ornek: /ekle MAVI)")
            return
        ticker = _norm(context.args[0])
        symbol = ticker.replace(".IS", "")
        await update.message.reply_text(f"Kontrol ediliyor: {ticker}...")

        def _check():
            provider = next(iter(self.engine.providers.values()), None)
            if provider is None:
                return False
            ohlcv = provider.get_ohlcv(ticker, interval="1d", period="5d")
            return ohlcv is not None and not ohlcv.is_empty

        if not await asyncio.to_thread(_check):
            await update.message.reply_text(f"HATA: {ticker} bulunamadi.")
            return

        from config import _load_custom_tickers, _save_custom_tickers
        tickers = _load_custom_tickers()
        if symbol not in tickers:
            tickers.append(symbol)
            _save_custom_tickers(tickers)

        self.db_svc.add_to_watchlist(ticker, score=0.0, signal_type="MANUAL", source="MANUAL")
        await update.message.reply_text(
            f"TAMAM: {ticker} tarama listesine eklendi.\n"
            f"Bir sonraki taramada analiz edilecek."
        )

    async def cmd_cikar(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._is_authorized(update):
            return
        if not context.args:
            await update.message.reply_text("Kullanim: /cikar TICKER  (ornek: /cikar MAVI)")
            return
        ticker = _norm(context.args[0])
        symbol = ticker.replace(".IS", "")

        from config import _load_custom_tickers, _save_custom_tickers, BIST100
        if symbol in set(BIST100):
            await update.message.reply_text(
                f"BILGI: {ticker} BIST listesinde, ozel listeden cikarilmaz."
            )
            return

        tickers = _load_custom_tickers()
        if symbol in tickers:
            tickers.remove(symbol)
            _save_custom_tickers(tickers)
            self.db_svc.remove_from_watchlist(ticker, "Kullanici tarafindan cikarildi")
            await update.message.reply_text(f"TAMAM: {ticker} listeden cikarildi.")
        else:
            await update.message.reply_text(f"BILGI: {ticker} ozel listede degil.")

    async def cmd_analiz(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._is_authorized(update):
            return
        if not context.args:
            await update.message.reply_text(
                "Kullanim:\n"
                "/analiz THYAO\n"
                "/analiz THYAO swing\n"
                "/analiz THYAO intraday"
            )
            return

        ticker        = _norm(context.args[0])
        strategy_name = context.args[1].lower() if len(context.args) > 1 else "swing"

        # Validate strategy name
        valid_names = [s.name for s in self.engine.strategies]
        if strategy_name not in valid_names:
            await update.message.reply_text(
                f"HATA: Bilinmeyen strateji '{strategy_name}'.\n"
                f"Gecerli secenekler: {', '.join(valid_names)}"
            )
            return

        strategy = next(s for s in self.engine.strategies if s.name == strategy_name)
        await update.message.reply_text(
            f"{strategy.label} {ticker} analiz ediliyor..."
        )

        def _run():
            signal = self.engine.analyze_ticker(ticker, strategy_name)
            if signal is not None:
                df       = strategy.get_last_df()
                analysis = self.ai_svc.analyze(signal, df)
                msg      = self.notify_svc._build_message(signal, analysis)
                return "signal", f"{strategy.label} Manuel Analiz: {ticker}\n\n" + msg
            # Below threshold — fetch raw score for informational message
            raw = self.engine.analyze_ticker_raw(ticker, strategy_name)
            return "raw", raw

        try:
            kind, payload = await asyncio.wait_for(
                asyncio.to_thread(_run),
                timeout=45.0
            )
            if kind == "signal":
                await update.message.reply_text(payload)
            elif payload is not None:
                threshold = strategy.watch_threshold
                conditions = "\n".join(
                    f"  • {c}" for c in payload.triggered_conditions
                ) if payload.triggered_conditions else "  • —"
                await update.message.reply_text(
                    f"📊 *{ticker}* — {strategy_name.upper()}\n\n"
                    f"Skor: {payload.score:.1f}/10 "
                    f"_(eşik: {threshold:.1f})_\n"
                    f"Sinyal: {payload.signal_type}\n\n"
                    f"Koşullar:\n{conditions}\n\n"
                    f"⚠️ Eşik altında, sinyal üretilmedi.",
                    parse_mode="Markdown",
                )
            else:
                await update.message.reply_text(
                    f"📊 *{ticker}* — {strategy_name.upper()}\n\n"
                    f"Sinyal üretilemedi. Olası sebepler:\n"
                    f"• MTF CONFLICT (1D ve 4H zıt yönde)\n"
                    f"• Skor çok düşük (eşik altında)\n"
                    f"• Veri yetersiz\n\n"
                    f"_Detay için terminal loglarına bakın._",
                    parse_mode="Markdown",
                )
        except asyncio.TimeoutError:
            await update.message.reply_text(
                f"⏱ {ticker} analizi zaman asimina ugradi. "
                f"yfinance yavas olabilir, tekrar dene."
            )
        except Exception as exc:
            logger.error("Manuel analiz hatasi (%s/%s): %s", ticker, strategy_name, exc)
            await update.message.reply_text(f"HATA: {exc}")

    async def cmd_liste(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._is_authorized(update):
            return
        from config import _load_custom_tickers, BIST30
        bist30_sym = list(BIST30)
        custom_sym = [t for t in _load_custom_tickers() if t not in set(bist30_sym)]
        total      = len(bist30_sym) + len(custom_sym)
        lines = [f"Tarama Listesi ({total} hisse)\n"]
        rows  = [", ".join(bist30_sym[i:i+5]) for i in range(0, len(bist30_sym), 5)]
        lines.append("BIST30:\n  " + "\n  ".join(rows))
        if custom_sym:
            lines.append(f"\nOzel ({len(custom_sym)}):\n  " + ", ".join(custom_sym))
        await update.message.reply_text("\n".join(lines))

    async def cmd_izleme(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._is_authorized(update):
            return
        entries = await asyncio.to_thread(self.db_svc.get_watchlist)
        if not entries:
            await update.message.reply_text("Izleme listesi bos.")
            return
        lines = [f"Izleme Listesi ({len(entries)} hisse)\n"]
        for e in entries:
            age   = _age_str(e.get("added_at"))
            score = e.get("last_score") or 0.0
            stype = e.get("last_signal_type") or "?"
            src   = " [MANUEL]" if e.get("source") == "MANUAL" else ""
            lines.append(f"- {e['ticker']:<12} | Skor: {score:.1f} | {stype:<18} | {age}{src}")
        await update.message.reply_text("\n".join(lines))

    async def cmd_durum(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._is_authorized(update):
            return
        stats    = await asyncio.to_thread(self.db_svc.get_system_stats)
        last_scan = stats.get("last_scan_time")
        scan_str  = last_scan.strftime("%H:%M") if last_scan and hasattr(last_scan, "strftime") else "henuz yok"
        dur       = stats.get("last_scan_duration") or 0
        today_sig = stats.get("today_signals",   0) or 0
        wl_count  = stats.get("watchlist_count", 0) or 0
        total_sig = stats.get("total_signals",   0) or 0
        open_pos  = stats.get("open_positions",  0) or 0
        week_wins = stats.get("week_wins",       0) or 0
        week_res  = stats.get("week_resolved",   0) or 0
        win_pct   = round(week_wins / week_res * 100) if week_res else 0

        market_line = ""
        try:
            mc = getattr(self.engine, "market_context", None)
            if mc and mc._cache:
                market_line = f"\n📈 Piyasa: {mc.get_compact_summary()}"
        except Exception:
            pass

        await update.message.reply_text(
            f"Sistem Durumu\n\n"
            f"Scanner: Aktif\n"
            f"Son tarama: {scan_str} ({dur:.0f}s)\n"
            f"Bugun sinyal: {today_sig}\n"
            f"Izlemede: {wl_count} hisse\n"
            f"DB: {total_sig} sinyal\n"
            f"Acik pozisyon: {open_pos}\n"
            f"Kazanan (bu hafta): {week_wins} (%{win_pct})"
            + market_line
        )

    async def cmd_rapor(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._is_authorized(update):
            return
        days = 7
        if context.args:
            try:
                days = max(1, min(int(context.args[0]), 30))
            except ValueError:
                pass

        await update.message.reply_text(f"Son {days} günün raporu hazırlanıyor...")

        signals = await asyncio.to_thread(self.db_svc.get_signals_summary, days)

        if not signals:
            await update.message.reply_text("Bu dönemde sinyal bulunamadı.")
            return

        wins        = [s for s in signals if s["outcome"] == "win"]
        partial     = [s for s in signals if s["outcome"] == "partial_win"]
        losses      = [s for s in signals if s["outcome"] == "loss"]
        open_sigs   = [s for s in signals if s["outcome"] == "open"]
        neutral     = [s for s in signals if s["outcome"] == "neutral"]

        all_wins    = wins + partial
        resolved    = wins + partial + losses + neutral
        win_rate    = len(all_wins) / len(resolved) * 100 if resolved else 0
        avg_win     = sum(s["pct_return"] for s in all_wins) / len(all_wins) if all_wins else 0
        avg_loss    = sum(s["pct_return"] for s in losses) / len(losses) if losses else 0

        text = (
            f"📊 *SİSTEM RAPORU* (Son {days} Gün)\n"
            f"━━━━━━━━━━━━━━━━━━━━\n\n"
            f"📈 *Genel Özet:*\n"
            f"• Toplam sinyal: {len(signals)}\n"
            f"• ✅ Kazanan (win+kısmi): {len(all_wins)} (%{win_rate:.0f})\n"
            f"• ❌ Kaybeden: {len(losses)}\n"
            f"• ⏳ Açık: {len(open_sigs)}\n"
            f"• ➖ Nötr: {len(neutral)}\n\n"
            f"💰 *Getiri:*\n"
            f"• Ort. kazanç: %+{avg_win:.1f}\n"
            f"• Ort. kayıp: %{avg_loss:.1f}\n"
        )

        if all_wins:
            text += "\n🔥 *Kazananlar:*\n"
            for s in sorted(all_wins, key=lambda x: x["pct_return"], reverse=True)[:10]:
                tag   = "✅" if s["outcome"] == "win" else "🟡"
                stype = s["signal_type"].replace("_", "\\_")
                text += f"{tag} {s['ticker'].replace('.IS','')} {stype} %+{s['pct_return']:.1f}\n"

        if losses:
            text += "\n❌ *Kaybedenler:*\n"
            for s in sorted(losses, key=lambda x: x["pct_return"])[:10]:
                stype = s["signal_type"].replace("_", "\\_")
                text += f"• {s['ticker'].replace('.IS','')} {stype} %{s['pct_return']:.1f}\n"

        await update.message.reply_text(text, parse_mode="Markdown")

        # Açık sinyaller için canlı fiyat çek
        open_current_pcts: list[float] = []
        if open_sigs:
            provider = self.engine.providers.get("yfinance") or next(
                iter(self.engine.providers.values()), None
            )

            def _fetch_open_prices():
                results = []
                for s in open_sigs:
                    current = None
                    if provider:
                        try:
                            data = provider.get_ohlcv(s["ticker"], "1d", "5d")
                            if data and not data.is_empty:
                                current = float(data.df["close"].iloc[-1])
                        except Exception:
                            pass
                    results.append(current)
                return results

            prices = await asyncio.to_thread(_fetch_open_prices)

            open_text = "⏳ *Açık Sinyaller (anlık):*\n"
            for s, current in zip(open_sigs, prices):
                ticker_short = s["ticker"].replace(".IS", "")
                entry = s.get("entry") or 0
                if current and entry:
                    pct   = (current - entry) / entry * 100
                    open_current_pcts.append(pct)
                    emoji = "📈" if pct > 0 else "📉"
                    open_text += (
                        f"{emoji} {ticker_short} | "
                        f"Giriş: {entry:.2f} → Şimdi: {current:.2f} ({pct:+.1f}%)\n"
                    )
                else:
                    open_text += f"📊 {ticker_short} | Giriş: {entry:.2f} — fiyat alınamadı\n"

            await update.message.reply_text(open_text, parse_mode="Markdown")

        # P&L özeti
        position_size = 10_000
        closed        = wins + partial + losses + neutral
        if closed or open_current_pcts:
            simulated_pnl = sum(
                position_size * (s["pct_return"] / 100) for s in closed
            )
            open_pnl = sum(
                position_size * (pct / 100) for pct in open_current_pcts
            )
            total_pnl = simulated_pnl + open_pnl

            avg_pnl  = (
                sum(s["pct_return"] for s in closed) / len(closed)
                if closed else 0.0
            )
            rr_ratio = (
                f"{abs(avg_win / avg_loss):.2f}x" if avg_loss and avg_win else "N/A"
            )

            pnl_text = (
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"💵 *P&L Özeti* (her pozisyona {position_size:,} TL varsayımı)\n"
                f"• Kapalı pozisyonlar: {simulated_pnl:+,.0f} TL\n"
                f"• Açık pozisyonlar: {open_pnl:+,.0f} TL (anlık)\n"
                f"• *Toplam: {total_pnl:+,.0f} TL*\n\n"
                f"📊 *Oran analizi:*\n"
                f"• Kazanma oranı: %{win_rate:.0f}\n"
                f"• Ort. kazanç/kayıp oranı: {rr_ratio}\n"
                f"• Beklenti değeri: %{avg_pnl:.2f} "
                f"({'✅ sistem karlı' if avg_pnl > 0 else '❌ sistem zararda'})"
            )
            await update.message.reply_text(pnl_text, parse_mode="Markdown")

    async def cmd_pozisyonlar(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._is_authorized(update):
            return
        positions = await asyncio.to_thread(self.db_svc.get_active_positions)
        if not positions:
            await update.message.reply_text("📭 Aktif pozisyon yok.")
            return

        provider = self.engine.providers.get("yfinance") or next(iter(self.engine.providers.values()), None)

        def _fetch_prices():
            result = []
            for pos in positions:
                try:
                    data = provider.get_ohlcv(pos["ticker"], "15m", "1d") if provider else None
                    current = float(data.df["close"].iloc[-1]) if (data and not data.is_empty) else None
                except Exception:
                    current = None
                result.append(current)
            return result

        prices = await asyncio.to_thread(_fetch_prices)

        lines = [f"📊 Aktif Pozisyonlar ({len(positions)})\n"]
        for pos, current in zip(positions, prices):
            if current and pos["entry_price"]:
                pct   = (current - pos["entry_price"]) / pos["entry_price"] * 100
                emoji = "📈" if pct > 0 else "📉"
                price_str = f"Şimdi: {current:.2f} | P/L: {pct:+.1f}%"
            else:
                emoji     = "📊"
                price_str = "fiyat alınamadı"
            lines.append(
                f"{emoji} {pos['ticker']}\n"
                f"Giriş: {pos['entry_price']:.2f} | {price_str}\n"
                f"Stop: {pos['stop_loss']:.2f} | Hedef: {pos['target_1']:.2f}\n"
            )
        await update.message.reply_text("\n".join(lines))

    async def handle_button(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._is_authorized(update):
            return
        query = update.callback_query
        await query.answer()

        data      = query.data  # "entered_42", "watching_42", "skip_42"
        action, raw_id = data.rsplit("_", 1)
        signal_id = int(raw_id)

        if action == "entered":
            position = await asyncio.to_thread(self.db_svc.get_position_by_signal, signal_id)
            if not position:
                await query.answer("Pozisyon bulunamadı.", show_alert=True)
                return
            entry_price = position.get("close") or position.get("entry_price")
            await asyncio.to_thread(
                self.db_svc.confirm_position, signal_id, "entered", entry_price
            )
            await query.edit_message_text(
                query.message.text +
                f"\n\n✅ Pozisyon onaylandı!\n"
                f"Giriş: {entry_price:.2f}\n"
                f"Stop: {position['stop_loss']:.2f}\n"
                f"Hedef: {position['target_1']:.2f}\n"
                f"15 dakikada bir takip başladı."
            )
        elif action == "watching":
            await asyncio.to_thread(self.db_svc.confirm_position, signal_id, "watching")
            await query.edit_message_text(
                query.message.text + "\n\n👁 İzleme modunda."
            )
        elif action == "skip":
            await asyncio.to_thread(self.db_svc.confirm_position, signal_id, "skipped")
            await query.edit_message_text(
                query.message.text + "\n\n❌ Pas geçildi."
            )

    async def cmd_health(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._is_authorized(update):
            return

        stats      = await asyncio.to_thread(self.db_svc.get_system_stats)
        last_scan  = stats.get("last_scan_time")
        scan_str   = last_scan.strftime("%d.%m %H:%M") if last_scan and hasattr(last_scan, "strftime") else "henüz yok"
        today_sig  = int(stats.get("today_signals", 0) or 0)

        uptime_sec = int(time.time() - self._start_time)
        h, rem     = divmod(uptime_sec, 3600)
        m, s       = divmod(rem, 60)
        uptime_str = f"{h}s {m}d {s}sn"

        redis_ok   = bool(self.cache_svc and getattr(self.cache_svc, "available", False))
        redis_str  = "✅ Bağlı" if redis_ok else "❌ Kapalı"

        regime     = getattr(self.engine, "current_regime", "NEUTRAL")
        _regime_emoji = {"BULL": "🟢", "NEUTRAL": "🟡", "BEAR": "🔴"}.get(regime, "🟡")
        _regime_tr    = {"BULL": "YÜKSELİŞ", "NEUTRAL": "YATAY", "BEAR": "DÜŞÜŞ"}.get(regime, "YATAY")
        regime_str = f"{_regime_emoji} {_regime_tr}"

        await update.message.reply_text(
            f"🏥 Sistem Sağlık Durumu\n\n"
            f"Scanner : Aktif\n"
            f"Son tarama : {scan_str}\n"
            f"Bugün sinyal : {today_sig}\n"
            f"Çalışma süresi : {uptime_str}\n"
            f"XU100 rejimi : {regime_str}\n"
            f"Redis : {redis_str}"
        )

    async def cmd_yardim(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._is_authorized(update):
            return
        await update.message.reply_text(
            "Kullanilabilir Komutlar\n\n"
            "/ekle TICKER   -- Hisseyi tarama listesine ekle\n"
            "/cikar TICKER  -- Hisseyi listeden cikar\n"
            "/analiz TICKER [swing|intraday] -- Anlik teknik analiz yap\n"
            "/liste         -- Tarama listesini goster\n"
            "/izleme        -- Aktif izleme listesi\n"
            "/pozisyonlar   -- Aktif pozisyonlarini gor\n"
            "/rapor [gun]   -- Haftalik/genel performans raporu (varsayilan: 7 gun)\n"
            "/durum         -- Sistem durumu\n"
            "/health        -- Sağlık: son tarama, Redis, çalışma süresi\n"
            "/yardim        -- Bu mesaj\n\n"
            "Ornek: /analiz THYAO"
        )

    # ------------------------------------------------------------------ app

    def build_app(self) -> Application:
        app = Application.builder().token(self.token).build()
        app.add_handler(CommandHandler("ekle",   self.cmd_ekle))
        app.add_handler(CommandHandler("cikar",  self.cmd_cikar))
        app.add_handler(CommandHandler("analiz", self.cmd_analiz))
        app.add_handler(CommandHandler("liste",  self.cmd_liste))
        app.add_handler(CommandHandler("izleme", self.cmd_izleme))
        app.add_handler(CommandHandler("durum",       self.cmd_durum))
        app.add_handler(CommandHandler("rapor",       self.cmd_rapor))
        app.add_handler(CommandHandler("pozisyonlar", self.cmd_pozisyonlar))
        app.add_handler(CommandHandler("health",      self.cmd_health))
        app.add_handler(CommandHandler("yardim",      self.cmd_yardim))
        app.add_handler(CommandHandler("start",       self.cmd_yardim))
        app.add_handler(CallbackQueryHandler(self.handle_button))
        app.add_error_handler(self._error_handler)
        return app

    def run(self) -> None:
        """Start the bot (blocking). Creates its own event loop."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        logger.info("Telegram bot baslatiliyor...")
        self.build_app().run_polling(drop_pending_updates=True, stop_signals=None)

    @staticmethod
    async def _error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        exc = context.error
        if isinstance(exc, Conflict):
            logger.warning("Baska bir bot instance calisiyor — durduruluyor.")
            context.application.stop_running()
            return
        logger.error("Bot hatasi: %s", exc, exc_info=exc)
