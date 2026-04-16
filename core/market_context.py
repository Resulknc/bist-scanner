"""
core/market_context.py — XU100 ve sektör endeksi bağlam analizi.

Her tarama başında endeks verilerini çeker, 30 dakika cache'ler.
Strateji skorlarına BULLISH/BEARISH bonusu veya cezası uygular.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from core.models import MarketContext

if TYPE_CHECKING:
    from data.base import DataProvider

logger = logging.getLogger(__name__)

# Hisse → sektör endeksi eşleştirmesi
SECTOR_MAP: dict[str, str] = {
    # Bankacılık
    "AKBNK": "XBANK", "GARAN": "XBANK", "YKBNK": "XBANK",
    "HALKB": "XBANK", "VAKBN": "XBANK", "ISCTR": "XBANK",
    "SKBNK": "XBANK", "ALBRK": "XBANK",
    # Sanayi
    "EREGL": "XUSIN", "KRDMD": "XUSIN", "PETKM": "XUSIN",
    "TUPRS": "XUSIN", "TOASO": "XUSIN", "FROTO": "XUSIN",
    "ARCLK": "XUSIN", "VESTL": "XUSIN", "ASELS": "XUSIN",
    # Holding
    "KCHOL": "XHOLD", "SAHOL": "XHOLD", "DOHOL": "XHOLD",
    "GLYHO": "XHOLD", "NTHOL": "XHOLD",
    # Perakende/Gıda
    "BIMAS": "XGIDA", "MGROS": "XGIDA", "ULKER": "XGIDA",
    "MAVI":  "XGIDA", "LOGO":  "XGIDA",
    # GYO
    "EKGYO": "XGMYO", "ISGYO": "XGMYO", "TRGYO": "XGMYO",
    # Teknoloji/Telekom
    "TCELL": "XILTM", "TTKOM": "XILTM",
    # Havacılık/Ulaşım
    "THYAO": "XULAS", "PGSUS": "XULAS", "TAVHL": "XULAS",
    # Enerji (XELKT — Elektrik endeksi, yfinance'da mevcut)
    "AKSEN": "XELKT", "ODAS": "XELKT", "ENKAI": "XELKT",
}

# Endeks ticker'ları (yfinance)
INDEX_TICKERS: dict[str, str] = {
    "XU100": "XU100.IS",
    "XBANK": "XBANK.IS",
    "XUSIN": "XUSIN.IS",
    "XHOLD": "XHOLD.IS",
    "XGIDA": "XGIDA.IS",
    "XGMYO": "XGMYO.IS",
    "XILTM": "XILTM.IS",
    "XULAS": "XULAS.IS",
    "XELKT": "XELKT.IS",
}

_CACHE_TTL = timedelta(minutes=30)

_STATUS_EMOJI = {"BULLISH": "🟢", "NEUTRAL": "🟡", "BEARISH": "🔴"}


class MarketContextAnalyzer:
    """
    Tarama başında XU100 + sektör endekslerini çeker.
    get_context(ticker) ile her hisse için skor ayarlaması hesaplar.
    """

    def __init__(self, provider: DataProvider | None) -> None:
        self.provider    = provider
        self._cache:      dict[str, dict]   = {}
        self._cache_time: datetime | None   = None

    # ── Public API ─────────────────────────────────────────────────────────

    def get_context(self, ticker: str) -> MarketContext:
        """
        Ticker için piyasa bağlamını döndür.
        Aynı tarama içinde tekrar çağrılırsa cache'den döner.
        """
        if self._is_cache_stale():
            self._refresh_cache()

        xu100        = self._cache.get("XU100", {})
        ticker_base  = ticker.replace(".IS", "")
        sector_name  = SECTOR_MAP.get(ticker_base, "UNKNOWN")
        sector       = self._cache.get(sector_name, {})

        adjustment = 0.0
        warnings:  list[str] = []

        # XU100 etkisi
        xu100_status = xu100.get("status", "NEUTRAL")
        if xu100_status == "BEARISH":
            adjustment -= 1.5
            warnings.append(f"⚠️ XU100 düşüşte ({xu100.get('daily_change', 0):+.1f}%)")
        elif xu100_status == "BULLISH":
            adjustment += 0.5
            warnings.append(f"✅ XU100 yükselişte ({xu100.get('daily_change', 0):+.1f}%)")

        # Sektör etkisi
        sector_status = sector.get("status", "UNKNOWN")
        if sector_status == "BEARISH":
            adjustment -= 1.0
            warnings.append(f"⚠️ {sector_name} sektörü zayıf")
        elif sector_status == "BULLISH":
            adjustment += 0.5
            warnings.append(f"✅ {sector_name} sektörü güçlü")

        return MarketContext(
            xu100_status       = xu100_status,
            xu100_daily_change = xu100.get("daily_change", 0.0),
            xu100_week_change  = xu100.get("week_change",  0.0),
            xu100_close        = xu100.get("close",        0.0),
            sector_status      = sector_status,
            sector_name        = sector_name,
            sector_daily_change= sector.get("daily_change", 0.0),
            score_adjustment   = adjustment,
            warnings           = warnings,
        )

    def get_market_summary(self) -> str:
        """Telegram için çok satırlı piyasa özeti."""
        if not self._cache:
            return "Endeks verisi yok"

        xu100 = self._cache.get("XU100", {})
        emoji = _STATUS_EMOJI.get(xu100.get("status", "NEUTRAL"), "⚪")
        lines = [
            f"{emoji} XU100: {xu100.get('daily_change', 0):+.1f}% "
            f"({xu100.get('status', 'NEUTRAL')})"
        ]
        for name in ["XBANK", "XUSIN", "XHOLD", "XGIDA"]:
            s = self._cache.get(name)
            if s:
                e = _STATUS_EMOJI.get(s.get("status", "NEUTRAL"), "⚪")
                lines.append(f"{e} {name}: {s.get('daily_change', 0):+.1f}%")

        return "\n".join(lines)

    def get_compact_summary(self) -> str:
        """Tek satır özet — /durum komutu için."""
        if not self._cache:
            return ""
        xu100 = self._cache.get("XU100", {})
        xbank = self._cache.get("XBANK", {})
        xu100_e  = _STATUS_EMOJI.get(xu100.get("status", ""), "⚪")
        xu100_ch = xu100.get("daily_change", 0.0)
        line = f"XU100 {xu100_e} {xu100_ch:+.1f}%"
        if xbank:
            xbank_e  = _STATUS_EMOJI.get(xbank.get("status", ""), "⚪")
            xbank_ch = xbank.get("daily_change", 0.0)
            line += f" | XBANK {xbank_e} {xbank_ch:+.1f}%"
        return line

    # ── Internal ───────────────────────────────────────────────────────────

    def _refresh_cache(self) -> None:
        """Tüm endeks verilerini çek, cache'e kaydet."""
        if self.provider is None:
            logger.warning("MarketContextAnalyzer: provider yok, endeks verisi alınamıyor.")
            self._cache_time = datetime.now()
            return

        from core.indicators import calculate_all

        self._cache_time = datetime.now()

        for name, ticker in INDEX_TICKERS.items():
            try:
                data = self.provider.get_ohlcv(ticker, "1d", "3mo")
                if data is None or data.is_empty or len(data.df) < 22:
                    continue

                df    = calculate_all(data.df)
                close = float(df["close"].iloc[-1])
                prev  = float(df["close"].iloc[-2])
                week  = float(df["close"].iloc[-5])
                ema20 = float(df["EMA20"].iloc[-1]) if "EMA20" in df.columns else close
                ema50 = float(df["EMA50"].iloc[-1]) if "EMA50" in df.columns else close

                daily_change = (close - prev) / prev * 100
                week_change  = (close - week) / week * 100

                if close > ema20 > ema50 and week_change > 0.5:
                    status = "BULLISH"
                elif close < ema20 and week_change < -1.5:
                    status = "BEARISH"
                else:
                    status = "NEUTRAL"

                self._cache[name] = {
                    "status":       status,
                    "daily_change": daily_change,
                    "week_change":  week_change,
                    "close":        close,
                }
                logger.info("Endeks: %s → %s (%+.1f%% günlük)", name, status, daily_change)

            except Exception as exc:
                logger.warning("Endeks verisi alınamadı %s: %s", name, exc)

    def _is_cache_stale(self) -> bool:
        if not self._cache_time:
            return True
        return (datetime.now() - self._cache_time) > _CACHE_TTL
