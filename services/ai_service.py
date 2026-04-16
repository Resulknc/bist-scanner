"""
services/ai_service.py — AI analysis service using Claude.

Input:  SignalResult + enriched DataFrame
Output: AIAnalysis dataclass
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from core.models import AIAnalysis, SignalResult

logger = logging.getLogger(__name__)

_MODEL        = "claude-sonnet-4-6"
_MAX_TOKENS   = 1000
_SYSTEM_PROMPT = (
    "Sen deneyimli bir BIST teknik analistsin. "
    "Sana verilen teknik sinyal verisini analiz et. "
    "Türkçe yanıt ver. "
    "Sadece JSON formatında yanıt ver, başka hiçbir şey yazma."
)


class AIService:
    """Wraps the Anthropic Claude API to produce structured signal analysis."""

    def __init__(self, api_key: str = "", mock_mode: bool = True) -> None:
        self.api_key   = api_key
        self.mock_mode = mock_mode

    def analyze(self, signal: SignalResult, df: pd.DataFrame) -> AIAnalysis:
        """
        Produce an AIAnalysis for a SignalResult.

        In mock mode, generates a deterministic analysis from signal fields.
        """
        if self.mock_mode:
            logger.info("[MOCK] AI analizi simüle ediliyor: %s", signal.ticker)
            return self._mock_analysis(signal)

        if not self.api_key:
            logger.error("ANTHROPIC_API_KEY eksik.")
            return AIAnalysis.fallback("API anahtarı eksik.")

        return self._call_api(signal, df)

    # ------------------------------------------------------------------ helpers

    def _call_api(self, signal: SignalResult, df: pd.DataFrame) -> AIAnalysis:
        import anthropic
        client = anthropic.Anthropic(api_key=self.api_key)
        prompt = self._build_prompt(signal, df)
        raw    = ""
        for attempt in range(2):
            try:
                message = client.messages.create(
                    model=_MODEL,
                    max_tokens=_MAX_TOKENS,
                    system=_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": prompt}],
                )
                raw    = message.content[0].text
                result = self._parse_response(raw)
                if result is not None:
                    logger.info("AI analizi başarılı: %s", signal.ticker)
                    return self._dict_to_analysis(result)
                logger.warning("JSON parse başarısız (attempt %d)", attempt + 1)
            except Exception as exc:
                logger.error("API hatası (attempt %d): %s", attempt + 1, exc)
                if "credit balance" in str(exc).lower():
                    logger.warning("API kredisi bitti, mock moda geçiliyor")
                    return self._mock_analysis(signal)
                if attempt == 1:
                    return AIAnalysis.fallback(str(exc))
        return AIAnalysis.fallback(raw)

    @staticmethod
    def _parse_response(text: str) -> dict | None:
        text = text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _dict_to_analysis(d: dict) -> AIAnalysis:
        return AIAnalysis(
            signal_type      = str(d.get("sinyal_tipi", "N/A")),
            confidence_score = int(d.get("güven_skoru", 0)),
            entry_zone       = str(d.get("giriş_bölgesi", "N/A")),
            stop_loss        = str(d.get("stop_loss", "N/A")),
            target_1         = str(d.get("hedef_1", "N/A")),
            target_2         = str(d.get("hedef_2", "N/A")),
            risk_reward      = str(d.get("risk_ödül", "N/A")),
            reasoning        = str(d.get("gerekçe", "")),
            risk_warnings    = str(d.get("risk_uyarıları", "N/A")),
            summary          = str(d.get("özet", "N/A")),
            is_mock          = False,
        )

    def _mock_analysis(self, signal: SignalResult) -> AIAnalysis:
        close = signal.close
        score = signal.score
        rsi   = signal.rsi
        vol   = signal.volume_ratio
        conds = signal.triggered_conditions

        entry_low  = round(close * 0.99, 2)
        entry_high = round(close * 1.005, 2)
        stop       = signal.stop_loss or round(close * 0.96, 2)
        target1    = signal.target_1  or round(close * 1.05, 2)
        target2    = signal.target_2  or round(close * 1.10, 2)
        rr         = signal.risk_reward
        rr_str     = f"1:{rr:.1f}" if rr else "1:2.0"
        confidence = min(10, round(score * 0.9))

        gerekce = ("Tetiklenen koşullar: " + "; ".join(conds) + ".") if conds \
                  else "Yeterli teknik koşul tetiklenmedi."

        warnings = []
        if rsi > 65:
            warnings.append(f"RSI {rsi:.1f} ile aşırı alım bölgesine yakın")
        elif rsi < 35:
            warnings.append(f"RSI {rsi:.1f} — aşırı satım, dip avı riski")
        if vol < 0.8:
            warnings.append(f"Hacim ortalamanın altında ({vol:.2f}x) — zayıf katılım")
        elif vol > 2.5:
            warnings.append(f"Hacim çok yüksek ({vol:.2f}x) — ani tersine dönüş olabilir")
        risk_str = "; ".join(warnings) if warnings else "Belirgin risk faktörü yok"

        return AIAnalysis(
            signal_type      = signal.signal_type,
            confidence_score = confidence,
            entry_zone       = f"{entry_low:.2f} - {entry_high:.2f}",
            stop_loss        = f"{stop:.2f}",
            target_1         = f"{target1:.2f}",
            target_2         = f"{target2:.2f}",
            risk_reward      = rr_str,
            reasoning        = gerekce,
            risk_warnings    = risk_str,
            summary          = "MOCK MOD - Gerçek AI analizi için API kredisi gerekli",
            is_mock          = True,
        )

    def _build_prompt(self, signal: SignalResult, df: pd.DataFrame) -> str:
        last5    = df.tail(5)[["open", "high", "low", "close", "volume"]].copy()
        candles  = []
        for date_idx, row in last5.iterrows():
            candles.append(
                f"  {str(date_idx)[:10]} | "
                f"O:{row['open']:.2f} H:{row['high']:.2f} "
                f"L:{row['low']:.2f} C:{row['close']:.2f} "
                f"V:{int(row['volume']):,}"
            )
        candle_str = "\n".join(candles)
        last = df.iloc[-1]

        def _fmt(val, fmt):
            return format(val, fmt) if pd.notna(val) else "N/A"

        pattern_section = ""
        best = signal.best_pattern
        if best:
            conf_pct = round(best.confidence * 100)
            pattern_section = (
                f"\n=== TESPİT EDİLEN FORMASYON ===\n"
                f"Formasyon        : {best.pattern} (güven: %{conf_pct})\n"
                f"Formasyon sinyali: {best.signal}\n"
                f"Formasyon stop   : {best.stop_loss}\n"
                f"Kırılım seviyesi : {best.breakout_level}\n"
            )

        rr = signal.risk_reward
        return f"""Aşağıdaki BIST hissesi için teknik analiz yap ve JSON formatında yanıt ver.

=== SİNYAL BİLGİSİ ===
Ticker      : {signal.ticker}
Sinyal Tipi : {signal.signal_type}
Skor        : {signal.score} / 10
Tetiklenen  : {', '.join(signal.triggered_conditions)}

=== TEKNİK GÖSTERGELER ===
RSI         : {signal.rsi}
MACD        : {signal.macd}
EMA20       : {signal.ema20}
EMA50       : {signal.ema50}
Volume Ratio: {signal.volume_ratio}
ATR(14)     : {signal.atr}
BB Upper    : {_fmt(last.get('BB_Upper'), '.2f')}
BB Lower    : {_fmt(last.get('BB_Lower'), '.2f')}
BB Width    : {_fmt(last.get('BB_Width'), '.4f')}

=== ATR BAZLI FİYAT SEVİYELERİ ===
Stop Loss   : {signal.stop_loss}  (giriş - 1.5×ATR)
Hedef 1     : {signal.target_1}  (giriş + 2.5×ATR)
Hedef 2     : {signal.target_2}  (giriş + 4.0×ATR)
Risk/Ödül   : 1:{rr:.2f}{pattern_section}

=== SON 5 MUM (OHLCV) ===
{candle_str}

Yanıtını tam olarak şu JSON şemasına göre ver:
{{
  "sinyal_tipi": "kısa sinyal açıklaması",
  "güven_skoru": 1-10 arası tam sayı,
  "giriş_bölgesi": "fiyat aralığı (örn: 190.00 - 193.00)",
  "stop_loss": "stop seviyesi",
  "hedef_1": "ilk hedef",
  "hedef_2": "ikinci hedef",
  "risk_ödül": "oran (örn: 1:2.5)",
  "gerekçe": "detaylı teknik gerekçe",
  "risk_uyarıları": "dikkat edilmesi gereken riskler",
  "özet": "tek cümlelik özet"
}}"""
