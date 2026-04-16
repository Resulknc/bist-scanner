"""
services/notification.py — Telegram notification service.

Only imports from core/ (models) and stdlib.
"""
from __future__ import annotations

import asyncio
import logging

from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.error import TelegramError

from core.models import AIAnalysis, SignalResult

logger = logging.getLogger(__name__)


class NotificationService:
    """Sends formatted Telegram messages for scanner alerts."""

    def __init__(self, token: str = "", chat_id: str = "") -> None:
        self.token   = token
        self.chat_id = chat_id

    # ------------------------------------------------------------------ public

    def send_signal(
        self,
        signal:          SignalResult,
        analysis:        AIAnalysis | None,
        signal_id:       int | None = None,
        strategy_label:  str = "",
        regime:          str = "NEUTRAL",
        session_warning: str = "",
    ) -> bool:
        """Format and send a full signal alert to Telegram, with inline buttons if signal_id given."""
        if not self._configured():
            return False
        text = self._build_message(
            signal, analysis,
            strategy_label=strategy_label,
            regime=regime,
            session_warning=session_warning,
        )
        if signal_id:
            keyboard = InlineKeyboardMarkup([[
                InlineKeyboardButton("✅ Girdim",    callback_data=f"entered_{signal_id}"),
                InlineKeyboardButton("👁 İzliyorum", callback_data=f"watching_{signal_id}"),
                InlineKeyboardButton("❌ Pas",       callback_data=f"skip_{signal_id}"),
            ]])
            try:
                asyncio.run(self._send_async(text, reply_markup=keyboard))
                return True
            except TelegramError as exc:
                logger.error("Telegram hatası: %s", exc)
                return False
            except Exception as exc:
                logger.error("Beklenmeyen hata: %s", exc)
                return False
        return self._send(text)

    def send_message(self, text: str) -> bool:
        """Send a plain text message."""
        if not self._configured():
            return False
        return self._send(text)

    def send_weekly_summary(self, stats: dict) -> bool:
        """Format and send a weekly performance summary."""
        if not self._configured():
            return False
        return self._send(self._build_weekly_summary(stats))

    # ------------------------------------------------------------------ helpers

    def _configured(self) -> bool:
        if not self.token or not self.chat_id:
            logger.error("Telegram token/chat_id eksik.")
            return False
        return True

    def _send(self, text: str) -> bool:
        try:
            asyncio.run(self._send_async(text))
            return True
        except TelegramError as exc:
            logger.error("Telegram hatası: %s", exc)
            return False
        except Exception as exc:
            logger.error("Beklenmeyen hata: %s", exc)
            return False

    async def _send_async(self, text: str, reply_markup=None) -> None:
        bot = Bot(token=self.token)
        async with bot:
            await bot.send_message(
                chat_id=self.chat_id,
                text=text,
                parse_mode=None,
                reply_markup=reply_markup,
            )

    @staticmethod
    def _build_message(
        signal: SignalResult,
        analysis: AIAnalysis | None,
        strategy_label: str = "",
        regime: str = "NEUTRAL",
        session_warning: str = "",
    ) -> str:
        symbol   = signal.ticker.replace(".IS", "")
        macd_str = f"{signal.macd:.2f}" if isinstance(signal.macd, float) else str(signal.macd)
        vol_str  = f"{signal.volume_ratio:.2f}x" if isinstance(signal.volume_ratio, float) else str(signal.volume_ratio)
        rsi_str  = f"{signal.rsi:.2f}" if isinstance(signal.rsi, float) else str(signal.rsi)

        pattern_line = ""
        if signal.patterns:
            best_conf = max(p.confidence for p in signal.patterns)

            def _display_key(p) -> str:
                if p.pattern == "CHANNEL":
                    return "ASCENDING_CHANNEL" if p.signal == "bullish" else "DESCENDING_CHANNEL"
                if p.pattern == "ENGULFING":
                    return "BULLISH_ENGULFING" if p.signal == "bullish" else "BEARISH_ENGULFING"
                return p.pattern

            sorted_pats = sorted(signal.patterns, key=lambda p: p.confidence, reverse=True)
            lines = []
            for p in sorted_pats:
                conf_pct = round(p.confidence * 100)
                star = " ⭐" if p.confidence == best_conf else ""
                lines.append(f"• {_display_key(p)} (guven %{conf_pct}){star}")
            pattern_line = "Formasyonlar:\n" + "\n".join(lines) + "\n"

        cross_line = ""
        if signal.golden_cross and signal.cross_age >= 0:
            emoji = "✨" if signal.cross_type == "fresh" else "📈"
            cross_line = f"{emoji} Golden Cross: {signal.cross_age} mum önce ({signal.cross_type})\n"
        elif signal.death_cross and signal.cross_age >= 0:
            cross_line = f"☠️ Death Cross: {signal.cross_age} mum önce ({signal.cross_type})\n"

        mtf_line = ""
        if signal.mtf_confirmation != "SINGLE":
            _conf_emoji = {
                "CONFIRMED": "✅",
                "PARTIAL":   "🔶",
                "CONFLICT":  "⚠️",
            }.get(signal.mtf_confirmation, "")
            bonus_str = f"{signal.mtf_bonus:+.1f}"
            h4_part = ""
            if signal.h4_score > 0:
                h4_part = f"• 4 Saatlik (4H): {signal.h4_score:.1f}/10 — {signal.h4_signal_type}\n"
            mtf_line = (
                f"Zaman Dilimi Analizi:\n"
                f"• Gunluk (1D): {signal.score:.1f}/10 — {signal.signal_type}\n"
                f"{h4_part}"
                f"• MTF: {_conf_emoji} {signal.mtf_confirmation} ({bonus_str} bonus)\n"
            )

        score_display = f"{signal.final_score:.1f}" if signal.mtf_bonus != 0.0 else f"{signal.score:.1f}"

        # Fiyat seviyeleri her zaman signal'den al — AI'a bağımlı olmasın
        entry_low  = round(signal.close * 0.995, 2)
        entry_high = round(signal.close * 1.005, 2)
        rr         = signal.risk_reward
        rr_str     = f"1:{rr:.2f}" if rr else "N/A"

        if analysis and not analysis.is_mock:
            reasoning = analysis.reasoning
            risk_text = analysis.risk_warnings
        elif analysis:
            reasoning = analysis.reasoning   # mock analiz
            risk_text = analysis.risk_warnings
        else:
            reasoning = "AI analizi yapılamadı."
            risk_text = "Manuel kontrol yapınız."

        _regime_emoji = {"BULL": "🟢", "NEUTRAL": "🟡", "BEAR": "🔴"}.get(regime, "🟡")
        _regime_tr    = {"BULL": "YÜKSELİŞ", "NEUTRAL": "YATAY", "BEAR": "DÜŞÜŞ"}.get(regime, "YATAY")
        regime_line   = f"Piyasa Rejimi: {_regime_emoji} {_regime_tr} (XU100)\n"

        header = f"BIST SINYAL ALARMI  {strategy_label}".rstrip() if strategy_label else "BIST SINYAL ALARMI"
        return (
            f"{header}\n\n"
            f"{signal.ticker} | Skor: {score_display}/10\n"
            f"Sinyal: {signal.signal_type}\n"
            f"{regime_line}"
            f"{pattern_line}"
            f"{cross_line}"
            f"{mtf_line}"
            f"{signal.signal_date}\n\n"
            f"Fiyat Seviyeleri:\n"
            f"- Giris: {entry_low:.2f} - {entry_high:.2f}\n"
            f"- Stop Loss: {signal.stop_loss:.2f}\n"
            f"- Hedef 1: {signal.target_1:.2f}\n"
            f"- Hedef 2: {signal.target_2:.2f}\n"
            f"- Risk/Odul: {rr_str}\n\n"
            f"Teknik Gostergeler:\n"
            f"- RSI: {rsi_str}\n"
            f"- MACD: {macd_str}\n"
            f"- Vol: {vol_str}\n\n"
            f"AI Analizi:\n{reasoning}\n\n"
            f"Risk: {risk_text}\n\n"
            f"#{symbol} #BIST #{signal.signal_type}"
            + (f"\n\n{session_warning}" if session_warning else "")
        )

    @staticmethod
    def _build_weekly_summary(stats: dict) -> str:
        week_wins  = stats.get("week_wins", 0) or 0
        week_res   = stats.get("week_resolved", 0) or 0
        win_pct    = round(week_wins / week_res * 100) if week_res else 0
        avg_return = stats.get("week_avg_return")
        avg_str    = f"{avg_return:.2f}%" if avg_return is not None else "N/A"

        return (
            f"Haftalik Performans Ozeti\n\n"
            f"Toplam sinyal   : {stats.get('week_total', 0)}\n"
            f"Kapanan sinyal  : {week_res}\n"
            f"Kazanan         : {week_wins} (%{win_pct})\n"
            f"Kaybeden        : {stats.get('week_losses', 0)}\n"
            f"Ortalama getiri : {avg_str}\n\n"
            f"Tum zamanlar    : {stats.get('all_total', 0)} sinyal, "
            f"%{round(stats.get('all_wins', 0) / max(stats.get('all_total', 1), 1) * 100)} kazanma"
        )
