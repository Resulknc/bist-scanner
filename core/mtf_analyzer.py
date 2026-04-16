"""
core/mtf_analyzer.py — Multi-Timeframe signal analysis.

Combines 1D (daily) and 4H SignalResult instances into a single
MTFSignalResult with a confirmation status and score adjustment.

Confirmation logic:
  CONFIRMED — Both timeframes agree (same direction, both >= 6.0).
              Score bonus: +1.5 or +2.0 (when both >= 7.0).
  PARTIAL   — 1D strong (>= 6.0), 4H neutral (4.0–6.0).
              Score bonus: +0.5.
  CONFLICT  — Timeframes contradict each other.
              Score penalty: -1.0 to -1.5.
  SINGLE    — 4H data not available or unusable.
              No change.
"""
from __future__ import annotations

from core.models import MTFSignalResult, SignalResult

# Signal types considered bullish / bearish for conflict detection
_BULLISH_TYPES = frozenset({
    "TREND_CONTINUATION", "GOLDEN_CROSS", "OVERSOLD_BOUNCE", "BREAKOUT", "SQUEEZE",
})
_BEARISH_TYPES = frozenset({"WEAK", "NONE"})


class MTFAnalyzer:
    """Combines 1D and 4H SignalResult into an MTFSignalResult."""

    def analyze(self, daily: SignalResult, h4: SignalResult) -> MTFSignalResult:
        """
        Perform multi-timeframe analysis.

        Args:
            daily:  SignalResult computed on 1D OHLCV data.
            h4:     SignalResult computed on 4H OHLCV data.
                    Pass a zero-score NONE result when 4H data is unavailable.

        Returns:
            MTFSignalResult with confirmation status and bonus/penalty.
        """
        h4_unavailable = h4.score < 0.1 and h4.signal_type in ("NONE", "")

        if h4_unavailable:
            return MTFSignalResult(
                ticker           = daily.ticker,
                daily            = daily,
                h4               = h4,
                mtf_score        = daily.score,
                mtf_confirmation = "SINGLE",
                mtf_bonus        = 0.0,
                final_score      = daily.score,
                dominant_signal  = "1D",
            )

        conflict = self._detect_conflict(daily, h4)

        if conflict["is_conflict"]:
            mtf_bonus    = conflict["penalty"]
            confirmation = "CONFLICT"
            dominant     = "1D"

        elif daily.score >= 6.0 and h4.score >= 6.0:
            if daily.score >= 7.0 and h4.score >= 7.0:
                mtf_bonus = 2.0
            else:
                mtf_bonus = 1.5
            confirmation = "CONFIRMED"
            dominant     = "1D+4H" if abs(daily.score - h4.score) < 1.0 else (
                "1D" if daily.score >= h4.score else "4H"
            )

        elif daily.score >= 6.0 and 4.0 <= h4.score < 6.0:
            mtf_bonus    = 0.5
            confirmation = "PARTIAL"
            dominant     = "1D"

        elif h4.score >= 6.0 and 4.0 <= daily.score < 6.0:
            mtf_bonus    = 0.3
            confirmation = "PARTIAL"
            dominant     = "4H"

        else:
            mtf_bonus    = 0.0
            confirmation = "SINGLE"
            dominant     = "1D"

        final_score = round(min(10.0, daily.score + mtf_bonus), 2)

        return MTFSignalResult(
            ticker           = daily.ticker,
            daily            = daily,
            h4               = h4,
            mtf_score        = round(daily.score + h4.score, 2),
            mtf_confirmation = confirmation,
            mtf_bonus        = mtf_bonus,
            final_score      = final_score,
            dominant_signal  = dominant,
        )

    # ------------------------------------------------------------------ private

    def _detect_conflict(self, daily: SignalResult, h4: SignalResult) -> dict:
        """Return {'is_conflict': bool, 'penalty': float}."""
        daily_bull = daily.signal_type in _BULLISH_TYPES or daily.golden_cross
        daily_bear = daily.death_cross or (
            daily.signal_type in _BEARISH_TYPES and daily.score < 4.0
        )

        h4_bull = h4.signal_type in _BULLISH_TYPES or h4.golden_cross
        h4_bear = h4.death_cross or (
            h4.signal_type in _BEARISH_TYPES and h4.score < 4.0
        )

        # Strongest conflict: bullish 1D trend + 4H death cross
        if daily.signal_type == "TREND_CONTINUATION" and h4.death_cross:
            return {"is_conflict": True, "penalty": -1.5}

        # 1D bullish + 4H bearish
        if daily_bull and h4_bear:
            return {"is_conflict": True, "penalty": -1.0}

        # 1D bearish + 4H bullish
        if daily_bear and h4_bull:
            return {"is_conflict": True, "penalty": -1.0}

        # Pattern conflict: opposite signals
        d_pat = daily.best_pattern
        h_pat = h4.best_pattern
        if (
            d_pat and h_pat
            and d_pat.signal in ("bullish", "bearish")
            and h_pat.signal in ("bullish", "bearish")
            and d_pat.signal != h_pat.signal
        ):
            return {"is_conflict": True, "penalty": -0.5}

        return {"is_conflict": False, "penalty": 0.0}
