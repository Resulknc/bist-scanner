"""
scanner/engine.py — Core scanner engine.

Accepts a list of TradingStrategy objects and a dict of DataProvider objects.
Iterates over tickers, delegates analysis to the strategy, and handles
AI enrichment, DB persistence, and Telegram notifications.

Backward-compatible: still has reset_daily_dedup() for the scheduler.
"""
from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

from config.settings import settings as _settings
from core.exit_logic import ExitState, PositionState, evaluate_exit, initial_state
from core.indicators import calculate_all
from core.market_context import MarketContextAnalyzer
from core.models import ScanRun, SignalResult
from core.regime import detect_regime
from data.base import DataProvider
from data.cache import CacheService
from services.ai_service import AIService
from services.database import DatabaseService
from services.notification import NotificationService
from strategies.base import TradingStrategy

_TZ_IST = ZoneInfo("Europe/Istanbul")

logger = logging.getLogger(__name__)

_CB_THRESHOLD = 5    # consecutive errors before circuit trips
_CB_WAIT      = 300  # seconds to pause after circuit trips (5 min)


class ScannerEngine:
    """Orchestrates full BIST scans using pluggable strategies and providers."""

    def __init__(
        self,
        strategies:   list[TradingStrategy],
        providers:    dict[str, DataProvider],
        ai_svc:       AIService,
        notify_svc:   NotificationService,
        db_svc:       DatabaseService,
        universe:     str              = "BIST30",
        api_delay:    float            = 0.5,
        notify_delay: float            = 2.0,
        cache:        CacheService | None = None,
    ) -> None:
        self.strategies   = strategies
        self.providers    = providers
        self.ai_svc       = ai_svc
        self.notify_svc   = notify_svc
        self.db_svc       = db_svc
        self.universe     = universe
        self.api_delay    = api_delay
        self.notify_delay = notify_delay
        self._cache       = cache

        # Circuit breaker state
        self._cb_errors:     int   = 0
        self._cb_tripped_at: float = 0.0

        # In-memory dedup fallback (used when Redis is unavailable)
        self._notified_local: set[str] = set()

        # Current XU100 regime — updated once per scan cycle
        self.current_regime: str = "NEUTRAL"

        # Market context — shared across all strategies
        self.market_context = MarketContextAnalyzer(providers.get("yfinance"))
        for strategy in self.strategies:
            strategy.market_context = self.market_context

    # ------------------------------------------------------------------ dedup

    @staticmethod
    def _dedup_key(ticker: str, signal_type: str) -> str:
        day = datetime.now(_TZ_IST).strftime("%Y%m%d")
        return f"notified:{day}:{ticker}:{signal_type}"

    @staticmethod
    def _ttl_to_midnight() -> int:
        """Seconds until midnight Istanbul time (minimum 60 s)."""
        now      = datetime.now(_TZ_IST)
        midnight = (now + timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return max(60, int((midnight - now).total_seconds()))

    def _is_notified(self, ticker: str, signal_type: str) -> bool:
        key = self._dedup_key(ticker, signal_type)
        if self._cache and self._cache.available:
            return self._cache.get(key) is not None
        return key in self._notified_local

    def _mark_notified(self, ticker: str, signal_type: str) -> None:
        key = self._dedup_key(ticker, signal_type)
        if self._cache and self._cache.available:
            try:
                self._cache.set(key, b"1", self._ttl_to_midnight())
                return
            except Exception as exc:
                logger.warning("Redis dedup yazma hatası, bellek fallback: %s", exc)
        self._notified_local.add(key)

    def reset_daily_dedup(self) -> None:
        """Clear the in-memory fallback set. Redis keys expire automatically via TTL."""
        cleared = len(self._notified_local)
        self._notified_local.clear()
        logger.info("Günlük dedup sıfırlandı (%d bellek giriş temizlendi).", cleared)

    # ------------------------------------------------------------------ public

    def run_scan(self, strategy: TradingStrategy | None = None) -> dict:
        """
        Run a full scan for one strategy (or all if strategy=None).
        Returns a results dict for logging / API use.
        """
        targets = [strategy] if strategy else self.strategies
        combined: dict = {"all_signals": [], "strong_signals": [], "watch_list": [], "sent_count": 0}
        for s in targets:
            result = self._run_strategy_scan(s)
            combined["all_signals"]    += result["all_signals"]
            combined["strong_signals"] += result["strong_signals"]
            combined["watch_list"]     += result["watch_list"]
            combined["sent_count"]     += result["sent_count"]
        return combined

    def analyze_ticker(
        self,
        ticker:        str,
        strategy_name: str = "swing",
    ) -> Optional[SignalResult]:
        """
        Single-ticker analysis — used by the Telegram /analiz command.
        Returns SignalResult or None if no signal / provider missing.
        """
        logger.info("analyze_ticker başladı: %s / %s", ticker, strategy_name)

        strategy = next((s for s in self.strategies if s.name == strategy_name), None)
        if not strategy:
            logger.error("Strateji bulunamadı: %s", strategy_name)
            logger.info("Mevcut stratejiler: %s", [s.name for s in self.strategies])
            return None
        logger.info("Strateji bulundu: %s", strategy.name)

        provider = self.providers.get(strategy.provider_type)
        if not provider:
            logger.error("Provider bulunamadı: %s", strategy.provider_type)
            return None

        logger.info("Veri çekiliyor: %s / %s", ticker, strategy.timeframes)
        data = provider.get_multi_timeframe(ticker, strategy.timeframes)
        logger.info("Veri geldi: %s", list(data.keys()) if data else "boş")

        if not data:
            logger.warning("Veri yok: %s", ticker)
            return None

        logger.info("Analiz başlıyor: %s", ticker)
        result = strategy.analyze(ticker, data)
        logger.info("Analiz sonucu: %s", result.score if result else "None")

        return result

    def analyze_ticker_raw(
        self,
        ticker:        str,
        strategy_name: str = "swing",
    ) -> Optional[SignalResult]:
        """
        Eşik kontrolü olmadan ham sinyal döndür.
        watch_threshold'u geçici olarak 0'a çekerek strategy.analyze()'i çağırır.
        /analiz komutu için bilgilendirici mesaj üretmekte kullanılır.
        """
        logger.info("analyze_ticker_raw: %s / %s", ticker, strategy_name)

        strategy = next((s for s in self.strategies if s.name == strategy_name), None)
        if not strategy:
            return None

        provider = self.providers.get(strategy.provider_type)
        if not provider:
            return None

        data = provider.get_multi_timeframe(ticker, strategy.timeframes)
        if not data:
            return None

        # Bypass watch_threshold + MTF CONFLICT filter for informational display
        cfg  = strategy._config
        orig = cfg.watch_threshold
        cfg.watch_threshold = 0.0
        try:
            result = strategy.analyze(ticker, data, raw_mode=True)
        finally:
            cfg.watch_threshold = orig

        logger.info("analyze_ticker_raw sonucu: %s", result.score if result else "None")
        return result

    def track_active_positions(self) -> None:
        """
        Her 15 dakikada çalışır.
        Hybrid exit sistemi: stop genişletme, breakeven, trailing, gün-3 kısmi çıkış, gün-5 kapanış.
        """
        positions = self.db_svc.get_active_positions()
        if not positions:
            return

        logger.info("%d aktif pozisyon takip ediliyor...", len(positions))
        provider = self.providers.get("yfinance")
        if not provider:
            logger.warning("track_active_positions: yfinance provider bulunamadı.")
            return

        for pos in positions:
            try:
                data = provider.get_ohlcv(pos["ticker"], "15m", "1d")
                if data is None or data.is_empty:
                    continue

                df        = data.df
                current   = float(df["close"].iloc[-1])
                day_high  = float(df["high"].iloc[-1])
                day_low   = float(df["low"].iloc[-1])
                entry     = float(pos["entry_price"] or 0.0)
                if entry <= 0:
                    continue

                # Compute days held from confirmation date
                confirmed_at = pos.get("confirmed_at")
                if confirmed_at:
                    days_held = (date.today() - confirmed_at.date()).days
                else:
                    days_held = 0

                # Determine ATR — prefer stored value, fall back to 1 % of entry
                atr_stored = pos.get("atr_at_entry") or 0.0
                atr = float(atr_stored) if atr_stored > 0 else entry * 0.01

                # Determine current stop level — prefer stored, fall back to initial formula
                stop_stored = pos.get("stop_level")
                if stop_stored is not None and float(stop_stored) > 0:
                    stop_level = float(stop_stored)
                else:
                    stop_level = round(entry - _settings.atr_stop_multiplier * atr, 4)

                exit_state_str = pos.get("exit_state") or "OPEN"
                try:
                    exit_state = ExitState(exit_state_str)
                except ValueError:
                    exit_state = ExitState.OPEN

                state = PositionState(
                    entry_price       = entry,
                    atr               = atr,
                    stop_level        = stop_level,
                    exit_state        = exit_state,
                    days_held         = days_held,
                    size_remaining    = float(pos.get("size_remaining") or 1.0),
                    partial_exit_done = bool(pos.get("partial_exit_done") or False),
                )

                decision = evaluate_exit(state, current, day_high, day_low)
                pct      = (current - entry) / entry * 100

                if decision.action == "full_close":
                    exit_p = decision.exit_price or current
                    self.db_svc.close_position(pos["id"], exit_p, decision.outcome)
                    self._notify_full_close(pos["ticker"], entry, exit_p, pct, decision.reason)

                elif decision.action == "partial_close":
                    self.db_svc.record_partial_exit(pos["id"], current)
                    self.db_svc.update_position_state(
                        pos["id"],
                        decision.exit_state.value,
                        decision.new_stop or stop_level,
                    )
                    self._notify_partial_close(pos["ticker"], entry, current, pct)

                elif decision.action == "update_stop":
                    new_stop = decision.new_stop or stop_level
                    self.db_svc.update_position_state(
                        pos["id"],
                        decision.exit_state.value,
                        new_stop,
                    )
                    self._notify_stop_update(pos["ticker"], exit_state, decision.exit_state, new_stop, current)

            except Exception as exc:
                logger.error("Pozisyon takip hatası %s: %s", pos["ticker"], exc)

    def _notify_full_close(
        self, ticker: str, entry: float, exit_p: float, pct: float, reason: str
    ) -> None:
        if "stop_hit" in reason:
            icon = "❌ STOP TETİKLENDİ"
        elif "timeout" in reason:
            icon = "⏰ SÜRE DOLDU (Gün 5)"
        else:
            icon = "✅ POZİSYON KAPATILDI"
        self.notify_svc.send_message(
            f"{icon}\n"
            f"{ticker} | {pct:+.1f}%\n"
            f"Giriş: {entry:.2f} → Çıkış: {exit_p:.2f}"
        )

    def _notify_partial_close(
        self, ticker: str, entry: float, exit_p: float, pct: float
    ) -> None:
        self.notify_svc.send_message(
            f"⚡ KISMİ ÇIKIŞ (%%50) — Gün 3\n"
            f"{ticker} | {pct:+.1f}%%\n"
            f"Giriş: {entry:.2f} → Kısmi çıkış: {exit_p:.2f}\n"
            f"Kalan %%50 trailing stop ile takip ediliyor."
        )

    def _notify_stop_update(
        self,
        ticker:    str,
        old_state: ExitState,
        new_state: ExitState,
        new_stop:  float,
        current:   float,
    ) -> None:
        if new_state == ExitState.BREAKEVEN and old_state == ExitState.OPEN:
            self.notify_svc.send_message(
                f"🔒 BREAKEVEN STOP — {ticker}\n"
                f"Stop giriş fiyatına çekildi: {new_stop:.2f}\n"
                f"Mevcut fiyat: {current:.2f}"
            )
        elif new_state == ExitState.TRAILING and old_state != ExitState.TRAILING:
            self.notify_svc.send_message(
                f"📈 TRAİLİNG STOP AKTİF — {ticker}\n"
                f"Yeni stop: {new_stop:.2f} | Fiyat: {current:.2f}"
            )

    # ------------------------------------------------------------------ internals

    def _swing_session_warning(self, strategy_name: str) -> str:
        """
        Return a warning string if a swing signal fires during opening or closing
        volatility windows where spreads are typically wide.

        Windows (Istanbul time):
          10:00–10:15 — opening (order imbalance, wide spreads)
          17:30–18:00 — closing (stop-hunting, EOD flows)
        """
        if strategy_name != "swing":
            return ""
        now   = datetime.now(_TZ_IST)
        total = now.hour * 60 + now.minute
        if 10 * 60 <= total < 10 * 60 + 15:
            return "⚠️ Piyasa açılış/kapanış saatinde üretildi — spread geniş olabilir"
        if 17 * 60 + 30 <= total < 18 * 60:
            return "⚠️ Piyasa açılış/kapanış saatinde üretildi — spread geniş olabilir"
        return ""

    def _fetch_xu100_context(self) -> tuple[float | None, str]:
        """
        Fetch XU100.IS daily data once and return (drift, regime):
          drift  — rolling 20-day mean daily return (% per day), or None on failure
          regime — "BULL" | "NEUTRAL" | "BEAR" based on EMA20/EMA50 position

        A single API call serves both the XU100 inflation-drift filter and the
        market-regime threshold bump.  Fetched once per scan cycle — NOT per ticker.
        """
        try:
            provider = self.providers.get("yfinance")
            if not provider:
                return None, "NEUTRAL"
            data = provider.get_ohlcv("XU100.IS", "1d", "6mo")
            if data is None or data.is_empty or len(data.df) < 50:
                return None, "NEUTRAL"
            df = calculate_all(data.df)
            # ── drift ──────────────────────────────────────────────────────
            daily_ret   = df["close"].pct_change() * 100.0
            rolling_20d = daily_ret.rolling(20).mean().dropna()
            drift = float(rolling_20d.iloc[-1]) if not rolling_20d.empty else None
            # ── regime ─────────────────────────────────────────────────────
            regime = detect_regime(df)
            return drift, regime
        except Exception as exc:
            logger.warning("XU100 bağlam hesaplanamadı: %s", exc)
            return None, "NEUTRAL"

    def _run_strategy_scan(self, strategy: TradingStrategy) -> dict:
        provider = self.providers.get(strategy.provider_type)
        if not provider:
            logger.error("Provider bulunamadı: %s", strategy.provider_type)
            return {"all_signals": [], "strong_signals": [], "watch_list": [], "sent_count": 0}

        # XU100 context — fetched once (drift + regime) before ticker loop
        xu100_ret, regime = self._fetch_xu100_context()
        self.current_regime = regime
        if hasattr(strategy, "xu100_20d_return"):
            strategy.xu100_20d_return = xu100_ret
        logger.info(
            "XU100 bağlamı: drift=%s rejim=%s",
            f"{xu100_ret:.3f}%/gün" if xu100_ret is not None else "alınamadı",
            regime,
        )

        # Regime bump: BULL → 0, NEUTRAL → +0.5, BEAR → +1.5
        _regime_bump = {
            "BULL":    0.0,
            "NEUTRAL": _settings.regime_neutral_bump,
            "BEAR":    _settings.regime_bear_bump,
        }.get(regime, 0.0)

        tickers    = self._get_ticker_list()
        scan_start = time.time()

        all_signals:    list[SignalResult]  = []
        strong_signals: list[tuple[SignalResult, object]] = []
        watch_list:     list[SignalResult]  = []
        sent_count = 0

        for i, ticker in enumerate(tickers):
            # ── circuit breaker ───────────────────────────────────────────
            if self._cb_errors >= _CB_THRESHOLD:
                wait_rem = _CB_WAIT - (time.time() - self._cb_tripped_at)
                if wait_rem > 0:
                    logger.error(
                        "Devre kesici devrede — tarama %d. hissede durdu (%.0fs).",
                        i, wait_rem,
                    )
                    break
                logger.info("Devre kesici sıfırlandı.")
                self._cb_errors      = 0
                self._cb_tripped_at  = 0.0

            logger.info("[%s] Taranıyor: %s", strategy.name, ticker)
            try:
                data = provider.get_multi_timeframe(ticker, strategy.timeframes)
                if not data:
                    continue

                signal = strategy.analyze(ticker, data)
                self._cb_errors = 0   # success

                if signal is None:
                    continue

                all_signals.append(signal)

                # Per-type threshold + regime bump:
                #   base = per_type_min_score override (or default signal_threshold)
                #   bump = 0 (BULL), +0.5 (NEUTRAL), +1.5 (BEAR)
                base_threshold = _settings.per_type_min_score.get(
                    signal.signal_type, strategy.signal_threshold
                )
                type_threshold = base_threshold + _regime_bump
                if signal.final_score >= type_threshold:
                    strong_signals.append((signal, strategy.get_last_df()))
                elif signal.final_score >= strategy.watch_threshold:
                    watch_list.append(signal)

            except Exception as exc:
                logger.error("Ticker error %s: %s", ticker, exc)
                self._cb_errors += 1
                if self._cb_errors == _CB_THRESHOLD:
                    self._cb_tripped_at = time.time()
                    logger.error("DEVRE KESİCİ: art arda %d hata!", _CB_THRESHOLD)
                    try:
                        self.notify_svc.send_message(
                            f"⚠️ DEVRE KESİCİ\nArt arda {_CB_THRESHOLD} hata — "
                            f"tarama {_CB_WAIT // 60} dk duraklatıldı."
                        )
                    except Exception:
                        pass

            if i < len(tickers) - 1:
                time.sleep(self.api_delay)

        strong_signals.sort(key=lambda x: x[0].final_score, reverse=True)
        watch_list.sort(key=lambda x: x.final_score, reverse=True)

        # ── Piyasa durumu özeti (sinyal varsa) ────────────────────────────
        if strong_signals:
            try:
                summary = self.market_context.get_market_summary()
                self.notify_svc.send_message(f"📊 Piyasa Durumu:\n{summary}")
                time.sleep(self.notify_delay)
            except Exception as exc:
                logger.warning("Piyasa özeti gönderilemedi: %s", exc)

        # ── AI + DB + Telegram ────────────────────────────────────────────
        for signal, df in strong_signals:
            if self._is_notified(signal.ticker, signal.signal_type):
                logger.info("Bugün zaten bildirildi: %s/%s", signal.ticker, signal.signal_type)
                time.sleep(self.notify_delay)
                continue
            try:
                analysis   = self.ai_svc.analyze(signal, df)
                result     = self.db_svc.save_signal(signal, analysis) or {}
                signal_id  = result.get("id")
                if result.get("is_new"):
                    if signal_id:
                        self.db_svc.create_position(
                            signal_id=signal_id,
                            ticker=signal.ticker,
                            stop=signal.stop_loss,
                            target1=signal.target_1,
                            target2=signal.target_2,
                            strategy=strategy.name,
                            atr=signal.atr,
                        )
                    session_warn = self._swing_session_warning(strategy.name)
                    ok = self.notify_svc.send_signal(
                        signal, analysis,
                        signal_id=signal_id,
                        strategy_label=strategy.label,
                        regime=regime,
                        session_warning=session_warn,
                    )
                    if ok:
                        sent_count += 1
                        self._mark_notified(signal.ticker, signal.signal_type)
                else:
                    logger.info("Daha önce bildirilmiş sinyal güncellendi — Telegram gönderilmedi: %s (id=%s)", signal.ticker, signal_id)
            except Exception as exc:
                logger.error("Bildirim/kayıt hatası (%s): %s", signal.ticker, exc)
            time.sleep(self.notify_delay)

        elapsed = time.time() - scan_start

        # ── Save scan run ─────────────────────────────────────────────────
        try:
            self.db_svc.save_scan_run(ScanRun(
                run_time         = datetime.now(),
                stocks_scanned   = len(tickers),
                signals_found    = len(watch_list),
                strong_signals   = len(strong_signals),
                duration_seconds = elapsed,
                sent_count       = sent_count,
            ))
        except Exception as exc:
            logger.error("save_scan_run hatası: %s", exc)

        # ── Update open signals ───────────────────────────────────────────
        try:
            self._update_open_signals(provider, strategy)
        except Exception as exc:
            logger.error("Açık sinyal güncelleme hatası: %s", exc)

        # ── Watchlist management ──────────────────────────────────────────
        try:
            self._manage_watchlist(strong_signals, watch_list, all_signals)
        except Exception as exc:
            logger.error("Watchlist yönetim hatası: %s", exc)

        self._print_report(strategy.name, tickers, strong_signals, watch_list, sent_count, elapsed)

        return {
            "all_signals":    all_signals,
            "strong_signals": [s for s, _ in strong_signals],
            "watch_list":     watch_list,
            "sent_count":     sent_count,
        }

    def _update_open_signals(
        self,
        provider: DataProvider,
        strategy: TradingStrategy,
    ) -> None:
        for s in self.db_svc.get_open_signals():
            try:
                ohlcv = provider.get_ohlcv(s["ticker"], interval="1d", period="5d")
                if ohlcv is None or ohlcv.is_empty:
                    continue
                current_price = float(ohlcv.df["close"].iloc[-1])
                self.db_svc.update_signal_outcome(
                    signal_id=s["signal_id"],
                    current_price=current_price,
                    stop_loss=float(s["stop_loss"]) if s.get("stop_loss") else None,
                    target_1=float(s["hedef_1"])   if s.get("hedef_1")   else None,
                    target_2=float(s["hedef_2"])   if s.get("hedef_2")   else None,
                )
            except Exception as exc:
                logger.error("Sinyal güncelleme hatası (%s): %s", s["ticker"], exc)

    def _manage_watchlist(
        self,
        strong_signals: list[tuple[SignalResult, object]],
        watch_list:     list[SignalResult],
        all_signals:    list[SignalResult],
    ) -> None:
        current_watchlist = {w["ticker"]: w for w in self.db_svc.get_watchlist()}
        strong_threshold  = self.strategies[0].signal_threshold if self.strategies else 7.0

        # 1) Promotions
        for signal, _ in strong_signals:
            if signal.ticker in current_watchlist:
                prev = current_watchlist[signal.ticker].get("last_score") or 0.0
                if prev < strong_threshold:
                    self.db_svc.promote_from_watchlist(signal.ticker)
                    if not self._is_notified(signal.ticker, "WATCHLIST_PROMO"):
                        self.notify_svc.send_message(
                            f"IZLEMEDEN SINYAL YUKSELDI: {signal.ticker}\n"
                            f"Onceki skor: {prev:.1f} -> Yeni: {signal.score:.1f}"
                        )
                        self._mark_notified(signal.ticker, "WATCHLIST_PROMO")

        # 2) Add / refresh watch entries
        for signal in watch_list:
            self.db_svc.add_to_watchlist(signal.ticker, signal.score, signal.signal_type)

        # 3) Decrement below-threshold entries
        watch_tickers  = {s.ticker for s in watch_list}
        strong_tickers = {s.ticker for s, _ in strong_signals}
        all_sig_map    = {s.ticker: s for s in all_signals}

        for ticker in list(current_watchlist):
            if ticker not in watch_tickers and ticker not in strong_tickers:
                sig = all_sig_map.get(ticker)
                if sig:
                    self.db_svc.update_watchlist_score(ticker, sig.score, sig.signal_type)

    def _get_ticker_list(self) -> list[str]:
        from config import get_tickers
        return get_tickers(self.universe)

    @staticmethod
    def _print_report(
        strategy_name: str,
        tickers:        list[str],
        strong_signals: list[tuple[SignalResult, object]],
        watch_list:     list[SignalResult],
        sent_count:     int,
        elapsed:        float,
    ) -> None:
        logger.info(
            "[%s] TARAMA TAMAMLANDI | taranan=%d güçlü=%d izleme=%d telegram=%d süre=%.2fs",
            strategy_name, len(tickers), len(strong_signals), len(watch_list), sent_count, elapsed,
        )
        for s, _ in strong_signals:
            logger.info("GÜÇLÜ SİNYAL [%s] final=%.2f score=%.2f mtf=%s type=%s",
                        s.ticker, s.final_score, s.score, s.mtf_confirmation, s.signal_type)
        for s in watch_list:
            logger.info("İZLEME [%s] final=%.2f score=%.2f type=%s",
                        s.ticker, s.final_score, s.score, s.signal_type)
