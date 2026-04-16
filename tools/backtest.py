"""
tools/backtest.py — Historical backtester with Multi-Timeframe (MTF) support.

New architecture:
  - DataService  for OHLCV fetching + caching
  - calculate_all / calculate_score / PatternDetector  from core/
  - MTFAnalyzer  for 1D + 4H signal combination
  - config.settings  for thresholds and lists

Run:
    python -m tools.backtest            # full optimization
    python -m tools.backtest --sim      # P&L simulation only
    python -m tools.backtest --backtest # win-rate backtest only
"""
from __future__ import annotations

import logging
import os
import re
import sys
import time
from collections import defaultdict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

from config import (
    get_tickers,
    ATR_STOP_MULTIPLIER, ATR_TARGET1_MULTIPLIER, ATR_TARGET2_MULTIPLIER,
    SIM_MIN_RR, BLACKLIST, WHITELIST,
    DISABLED_SIGNAL_TYPES, DISABLED_PATTERNS, HIGH_CONFIDENCE_PATTERNS,
)
from config.settings import settings
from core.indicators import calculate_all
from core.models import SignalResult
from core.mtf_analyzer import MTFAnalyzer
from core.patterns import PatternDetector
from core.scoring import calculate_score
from data.cache import CacheService
from data.yfinance_provider import YFinanceProvider

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

UNIVERSE       = "BIST100"
FETCH_PERIOD   = "6mo"
MIN_SCORE      = settings.min_score   # minimum final_score to record a trade
HOLD_DAYS      = 5
WIN_THRESHOLD  = 2.0
LOSS_THRESHOLD = -2.0
API_DELAY      = 0.3

SCORE_BUCKETS = [
    ("4.0-5.0", 4.0, 5.0),
    ("5.0-6.0", 5.0, 6.0),
    ("6.0-7.0", 6.0, 7.0),
    ("7.0+",    7.0, 99.0),
]

ALL_SIGNAL_TYPES = [
    "SQUEEZE", "OVERSOLD_BOUNCE", "BREAKOUT",
    "TREND_CONTINUATION", "GOLDEN_CROSS", "WEAK", "NONE",
]

ALL_PATTERNS = [
    "DOUBLE_BOTTOM", "DOUBLE_TOP", "INSIDE_BAR",
    "SYMMETRICAL_TRIANGLE", "DOJI",
    "HEAD_AND_SHOULDERS", "INVERSE_HEAD_AND_SHOULDERS",
    "BULLISH_ENGULFING", "BEARISH_ENGULFING",
    "CUP_AND_HANDLE",
    "ASCENDING_CHANNEL", "DESCENDING_CHANNEL",
    "GOLDEN_CROSS",
]

MTF_CONFIRMATIONS = ["CONFIRMED", "PARTIAL", "CONFLICT", "SINGLE"]

SIM_CAPITAL      = 100_000.0
SIM_POSITION_PCT = 0.10
SIM_T1_CLOSE     = 0.60
SIM_T2_CLOSE     = 0.40
SIM_MAX_HOLD     = 10
SIM_MIN_SCORE    = 6.0
SIM_EXCLUDED_TYPES = {"NONE", "WEAK", "BLACKLISTED"}

_OPT_ALL   = ["TREND_CONTINUATION", "SQUEEZE", "BREAKOUT", "GOLDEN_CROSS"]
_OPT_TC_SQ = ["TREND_CONTINUATION", "SQUEEZE"]
_OPT_TC    = ["TREND_CONTINUATION"]

OPT_GRID = [
    ("A", 1.0, 1.5, 3.0, 1.2, _OPT_ALL),
    ("B", 1.0, 2.0, 3.5, 1.2, _OPT_ALL),
    ("C", 1.5, 2.0, 3.5, 1.3, _OPT_ALL),
    ("D", 1.5, 2.5, 4.0, 1.3, _OPT_ALL),
    ("E", 2.0, 2.5, 4.0, 1.3, _OPT_ALL),
    ("F", 2.0, 3.0, 5.0, 1.5, _OPT_ALL),
    ("G", 1.0, 1.5, 3.0, 1.2, _OPT_TC_SQ),
    ("H", 1.0, 2.0, 3.5, 1.2, _OPT_TC_SQ),
    ("I", 1.5, 2.0, 3.5, 1.3, _OPT_TC_SQ),
    ("J", 1.5, 2.5, 4.0, 1.3, _OPT_TC_SQ),
    ("K", 2.0, 2.5, 4.0, 1.3, _OPT_TC_SQ),
    ("L", 2.0, 3.0, 5.0, 1.5, _OPT_TC_SQ),
    ("M", 1.0, 2.0, 3.5, 1.2, _OPT_TC),
    ("N", 1.5, 2.0, 3.5, 1.3, _OPT_TC),
    ("O", 2.0, 2.5, 4.0, 1.3, _OPT_TC),
    ("P", 2.0, 3.0, 5.0, 1.5, _OPT_TC),
]

MONTH_TR = {
    "01": "Ocak",    "02": "Şubat",   "03": "Mart",    "04": "Nisan",
    "05": "Mayıs",   "06": "Haziran", "07": "Temmuz",  "08": "Ağustos",
    "09": "Eylül",   "10": "Ekim",    "11": "Kasım",   "12": "Aralık",
}

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_cache    = CacheService(redis_url=None)
_provider = YFinanceProvider(cache=_cache, api_delay=API_DELAY)
_detector = PatternDetector(disabled_patterns=DISABLED_PATTERNS, min_confidence=0.3)
_mtf      = MTFAnalyzer()


def _run_signal(
    df_ind: pd.DataFrame,
    ticker: str,
    xu100_20d_return: float | None = None,
    small_cap_atr_adj: float = 0.0,
    small_cap_range_threshold: float = 2.0,
) -> SignalResult:
    ema20    = float(df_ind["EMA20"].iloc[-1]) if "EMA20" in df_ind.columns else None
    ema50    = float(df_ind["EMA50"].iloc[-1]) if "EMA50" in df_ind.columns else None
    patterns = _detector.detect_all(df_ind, ema20, ema50)
    return calculate_score(
        df_ind, ticker,
        patterns=patterns,
        blacklist=BLACKLIST,
        whitelist=[],
        disabled_signal_types=DISABLED_SIGNAL_TYPES,
        high_confidence_patterns=HIGH_CONFIDENCE_PATTERNS,
        atr_stop_multiplier=ATR_STOP_MULTIPLIER,
        atr_target1_multiplier=ATR_TARGET1_MULTIPLIER,
        atr_target2_multiplier=ATR_TARGET2_MULTIPLIER,
        xu100_20d_return=xu100_20d_return,
        small_cap_atr_adjustment=small_cap_atr_adj,
        small_cap_range_threshold=small_cap_range_threshold,
    )


def _fetch_xu100_rolling(period: str = FETCH_PERIOD) -> "pd.Series | None":
    """
    Fetch XU100.IS daily data and return a rolling 20-day mean daily return series.
    Used by the backtest to get the index drift at each historical bar date.
    """
    try:
        data = _provider.get_ohlcv("XU100.IS", "1d", period)
        if data is None or data.is_empty or len(data.df) < 21:
            logger.warning("XU100.IS verisi yetersiz")
            return None
        daily_ret   = data.df["close"].pct_change() * 100.0
        rolling     = daily_ret.rolling(20).mean()
        logger.info("XU100 rolling 20-gün drift: %d nokta", rolling.count())
        return rolling
    except Exception as exc:
        logger.warning("XU100 fetch hatası: %s", exc)
        return None


def _pattern_display_names(signal: SignalResult) -> list[str]:
    names = []
    for p in signal.patterns:
        if p.pattern == "ENGULFING":
            names.append("BULLISH_ENGULFING" if p.signal == "bullish" else "BEARISH_ENGULFING")
        elif p.pattern == "CHANNEL":
            names.append("ASCENDING_CHANNEL" if p.signal == "bullish" else "DESCENDING_CHANNEL")
        else:
            names.append(p.pattern)
    if signal.golden_cross:
        names.append("GOLDEN_CROSS")
    return names if names else ["NONE"]


def _eta(elapsed: float, done: int, total: int) -> str:
    if done == 0:
        return "?"
    remaining = (elapsed / done) * (total - done)
    return f"{remaining:.0f} sn" if remaining < 60 else f"{remaining / 60:.1f} dk"


def _win_rate(trades: list[dict]) -> float:
    if not trades:
        return 0.0
    return sum(1 for t in trades if t["outcome"] == "win") / len(trades) * 100


def _avg_return(trades: list[dict]) -> float:
    if not trades:
        return 0.0
    return sum(t["pct_return"] for t in trades) / len(trades)


# ---------------------------------------------------------------------------
# Core backtest logic (with MTF)
# ---------------------------------------------------------------------------

def _backtest_ticker(ticker: str, df_full: pd.DataFrame, df_4h_full: pd.DataFrame) -> list[dict]:
    trades = []
    dates  = df_full.index.tolist()
    cutoff = len(dates) - SIM_MAX_HOLD

    for i in range(50, cutoff):
        df_cut = df_full.iloc[: i + 1]
        try:
            df_ind   = calculate_all(df_cut)
            sig_1d   = _run_signal(df_ind, ticker)

            # 4H slice: use all 4H bars up to the same calendar date
            sig_4h = _empty_signal(ticker)
            if not df_4h_full.empty and len(df_4h_full) >= 30:
                cut_date  = df_full.index[i]
                df_4h_cut = df_4h_full[df_4h_full.index <= cut_date]
                if len(df_4h_cut) >= 30:
                    df_4h_ind = calculate_all(df_4h_cut)
                    sig_4h    = _run_signal(df_4h_ind, ticker)

            mtf_result = _mtf.analyze(sig_1d, sig_4h)

            # Propagate MTF back to 1D signal
            sig_1d.mtf_confirmation = mtf_result.mtf_confirmation
            sig_1d.mtf_bonus        = mtf_result.mtf_bonus
            sig_1d.h4_score         = sig_4h.score
            sig_1d.h4_signal_type   = sig_4h.signal_type

        except Exception:
            continue

        if sig_1d.final_score < MIN_SCORE:
            continue

        # CONFLICT filtresi — backtest da strategy.analyze ile aynı kurala uysun
        if mtf_result.mtf_confirmation == "CONFLICT":
            continue

        entry = float(df_full["close"].iloc[i])
        atr   = float(sig_1d.atr) if sig_1d.atr else 0.0
        if atr > 0:
            stop = entry - ATR_STOP_MULTIPLIER   * atr
            t1   = entry + ATR_TARGET1_MULTIPLIER * atr
            t2   = entry + ATR_TARGET2_MULTIPLIER * atr
        else:
            stop = entry * 0.96
            t1   = entry * 1.05
            t2   = entry * 1.10

        df_fwd = df_full.iloc[i + 1: i + 1 + SIM_MAX_HOLD][["high", "low", "close"]].copy()
        if len(df_fwd) < 1:
            continue

        sim = _simulate_swing_trade_atr(df_fwd, entry, stop, t1, t2, atr=atr)

        trades.append({
            "ticker":           ticker,
            "date":             sig_1d.signal_date,
            "score":            sig_1d.score,
            "final_score":      sig_1d.final_score,
            "signal_type":      sig_1d.signal_type,
            "pattern":          sig_1d.best_pattern.pattern if sig_1d.best_pattern else "NONE",
            "all_patterns":     _pattern_display_names(sig_1d),
            "mtf_confirmation": sig_1d.mtf_confirmation,
            "mtf_bonus":        sig_1d.mtf_bonus,
            "entry":            round(entry, 2),
            "exit":             sim["exit"],
            "stop":             round(stop, 2),
            "target_1":         round(t1, 2),
            "target_2":         round(t2, 2),
            "pct_return":       sim["pct"],
            "outcome":          sim["outcome"],
            "days_held":        sim["days"],
            "stop_hit":         sim["stop_hit"],
            "t1_hit":           sim["t1_hit"],
            "t2_hit":           sim["t2_hit"],
        })

    return trades


def _simulate_swing_trade_atr(
    df_fwd:          pd.DataFrame,
    entry:           float,
    stop:            float,   # kept for API compat (unused — initial_state computes from atr)
    t1:              float,   # kept for API compat
    t2:              float,   # kept for API compat
    atr:             float = 0.0,
    partial_min_pct: float = 0.0,  # Variation A=0.0, B=2.0, C=999.0 (disabled)
    stop_multiplier: float = ATR_STOP_MULTIPLIER,
) -> dict:
    """
    Hybrid exit simülasyonu — core/exit_logic.evaluate_exit ile aynı kurallar.

    Kurallar (öncelik sırasıyla):
      1. Stop tetiklendi (day_low <= stop_level) → kayıpla kapat
      2. Gün 5 zorunlu çıkış
      3. Gün 3 kısmi çıkış (%50, kârdaysa)
      4. Trailing stop aktifleşme (fiyat >= giriş + 1×ATR)
      5. Trailing stop güncelleme
      6. Breakeven stop ayarlama (fiyat >= giriş + 0.5×ATR)
    """
    from core.exit_logic import ExitState, PositionState, evaluate_exit, initial_state

    if atr <= 0:
        atr = entry * 0.01   # fallback: entry'nin %1'i

    pos = initial_state(entry, atr, stop_multiplier=stop_multiplier)
    pos.partial_min_pct = partial_min_pct

    partial_pct  = 0.0
    partial_done = False

    for i in range(len(df_fwd)):
        row      = df_fwd.iloc[i]
        high     = float(row["high"])
        low      = float(row["low"])
        close    = float(row["close"])
        pos.days_held = i + 1

        decision = evaluate_exit(pos, close, high, low)

        if decision.action == "partial_close":
            # Day-3 kısmi çıkış: %50'yi şimdiki fiyattan kapat
            partial_pct           = (close - entry) / entry * 100
            partial_done          = True
            pos.partial_exit_done = True
            pos.size_remaining    = 0.5
            # Stop level değişmeden kalır (decision.new_stop = mevcut stop)

        elif decision.action == "update_stop":
            pos.stop_level = decision.new_stop
            pos.exit_state = decision.exit_state

        elif decision.action == "full_close":
            exit_p = decision.exit_price or close
            final_pct = (exit_p - entry) / entry * 100
            # Kısmi çıkış varsa ağırlıklı ortalama (%50+%50)
            if partial_done:
                blended = 0.5 * partial_pct + 0.5 * final_pct
            else:
                blended = final_pct
            stop_hit = "stop_hit" in decision.reason
            return {
                "outcome":   decision.outcome,
                "exit":      round(exit_p, 2),
                "pct":       round(blended, 2),
                "days":      i + 1,
                "stop_hit":  stop_hit,
                "t1_hit":    pos.exit_state in (ExitState.BREAKEVEN, ExitState.TRAILING),
                "t2_hit":    False,
                "exit_state": pos.exit_state.value,
            }

    # Döngü bitmeden çıkış olmadı — son kapanıştan çık
    exit_p    = float(df_fwd.iloc[-1]["close"])
    final_pct = (exit_p - entry) / entry * 100
    if partial_done:
        blended = 0.5 * partial_pct + 0.5 * final_pct
    else:
        blended = final_pct
    outcome = "win" if blended > 1.0 else "loss" if blended < -1.0 else "neutral"
    return {
        "outcome":   outcome,
        "exit":      round(exit_p, 2),
        "pct":       round(blended, 2),
        "days":      len(df_fwd),
        "stop_hit":  False,
        "t1_hit":    partial_done or pos.exit_state != ExitState.OPEN,
        "t2_hit":    False,
        "exit_state": pos.exit_state.value,
    }


def _empty_signal(ticker: str) -> SignalResult:
    return SignalResult(
        ticker=ticker, score=0.0, signal_type="NONE",
        rsi=0.0, macd=0.0, close=0.0, volume_ratio=0.0, atr=0.0,
        stop_loss=0.0, target_1=0.0, target_2=0.0, risk_reward=0.0,
        ema20=0.0, ema50=0.0,
    )


# ---------------------------------------------------------------------------
# Main backtest runner
# ---------------------------------------------------------------------------

def run_backtest(universe: str = UNIVERSE) -> list[dict]:
    tickers    = get_tickers(universe)
    total      = len(tickers)
    all_trades: list[dict] = []
    start      = time.time()

    print(f"\n  Evren: {universe} ({total} hisse) | Min final_score: {MIN_SCORE} | Elde tutma: {HOLD_DAYS} gün\n")

    for idx, ticker in enumerate(tickers, 1):
        elapsed = time.time() - start
        print(f"  {ticker:<12} ({idx}/{total}) — tahmini kalan: {_eta(elapsed, idx-1, total)}", flush=True)

        mtf_data = _provider.get_multi_timeframe(ticker, ["1d", "4h"])
        d1       = mtf_data.get("1d")
        d4       = mtf_data.get("4h")
        df_1d    = d1.df if d1 and not d1.is_empty else pd.DataFrame()
        df_4h    = d4.df if d4 and not d4.is_empty else pd.DataFrame()

        if df_1d.empty or len(df_1d) < 60:
            print(f"    -> Yetersiz 1D veri, atlanıyor.")
            continue

        trades = _backtest_ticker(ticker, df_1d, df_4h)
        all_trades.extend(trades)

        if idx < total:
            time.sleep(API_DELAY)

    elapsed = time.time() - start
    _print_report(all_trades, elapsed, universe)
    return all_trades


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

_SWING_LEGACY_RETURN = 51.9   # ESKİ mimari ile ölçülen getiri (DataService tabanlı)


def _print_report(trades: list[dict], elapsed: float, universe: str) -> None:
    sep  = "=" * 64
    line = "-" * 64

    total   = len(trades)
    wins    = [t for t in trades if t["outcome"] == "win"]
    losses  = [t for t in trades if t["outcome"] == "loss"]
    neutral = [t for t in trades if t["outcome"] == "neutral"]

    win_pct  = len(wins)   / total * 100 if total else 0
    loss_pct = len(losses) / total * 100 if total else 0
    neu_pct  = len(neutral)/ total * 100 if total else 0
    avg_ret  = _avg_return(trades)

    stop_count = sum(1 for t in trades if t.get("stop_hit"))
    t1_count   = sum(1 for t in trades if t.get("t1_hit") and not t.get("t2_hit"))
    t2_count   = sum(1 for t in trades if t.get("t2_hit"))
    avg_hold   = sum(t.get("days_held", HOLD_DAYS) for t in trades) / total if total else 0

    sim = _simulate_swing_equity_pnl(trades)

    print(f"\n{sep}")
    print(f"  SWING BACKTEST — ATR Bazlı Stop/Hedef ({universe})")
    print(sep)
    print(f"  Toplam sinyal    : {total}")
    print(f"  Kazanan          : {len(wins):>4}  (%{win_pct:.0f})")
    print(f"  Kaybeden         : {len(losses):>4}  (%{loss_pct:.0f})")
    print(f"  Nötr             : {len(neutral):>4}  (%{neu_pct:.0f})")
    print(f"  Ort. getiri      : %{avg_ret:+.2f}")
    print(f"  Max drawdown     : %{sim['max_dd']:.1f}")
    print(f"  Tarama süresi    : {elapsed:.1f} saniye")

    # ── signal type breakdown ──────────────────────────────────────────────
    by_type: dict[str, list] = defaultdict(list)
    for t in trades:
        by_type[t["signal_type"]].append(t)
    if by_type:
        print(f"\n  Sinyal Tipi Bazında Performans:")
        print(f"  {line}")
        print(f"  {'Tip':<22} | {'Sinyal':>6} | {'Kazanan':>7} | {'Başarı%':>7} | Ort.Getiri%")
        print(f"  {line}")
        type_stats = []
        for sig_type in ALL_SIGNAL_TYPES:
            ts = by_type.get(sig_type, [])
            if not ts:
                continue
            wr  = _win_rate(ts)
            avg = _avg_return(ts)
            w   = sum(1 for t in ts if t["outcome"] == "win")
            type_stats.append((sig_type, len(ts), w, wr, avg))
            print(f"  {sig_type:<22} | {len(ts):>6} | {w:>7} | {wr:>6.0f}%  | %{avg:+.2f}")
        print(f"  {line}")
        if type_stats:
            best  = max(type_stats, key=lambda x: x[3])
            worst = min(type_stats, key=lambda x: x[3])
            print(f"  En güvenilir tip : {best[0]} (%{best[3]:.0f})")
            print(f"  En riskli tip    : {worst[0]} (%{worst[3]:.0f})")

    # ── MTF confirmation breakdown ─────────────────────────────────────────
    by_mtf: dict[str, list] = defaultdict(list)
    for t in trades:
        by_mtf[t["mtf_confirmation"]].append(t)
    if by_mtf:
        print(f"\n  MTF Onayı İstatistikleri:")
        print(f"  {line}")
        print(f"  {'MTF Durumu':<14} | {'Sinyal':>6} | {'Başarı%':>7} | Ort.Getiri%")
        print(f"  {line}")
        for conf in MTF_CONFIRMATIONS:
            ts = by_mtf.get(conf, [])
            if not ts:
                continue
            wr  = _win_rate(ts)
            avg = _avg_return(ts)
            print(f"  {conf:<14} | {len(ts):>6} | {wr:>6.0f}%  | %{avg:+.2f}")
        print(f"  {line}")

    # ── pattern breakdown ──────────────────────────────────────────────────
    by_pat: dict[str, list] = defaultdict(list)
    for t in trades:
        for pat in t.get("all_patterns", []):
            if pat != "NONE":
                by_pat[pat].append(t)
    if by_pat:
        print(f"\n  Pattern Bazında Performans:")
        print(f"  {line}")
        print(f"  {'Pattern':<26} | {'Sinyal':>6} | {'Başarı':>7} | Ort.Getiri%")
        print(f"  {line}")
        for pat in ALL_PATTERNS:
            ts = by_pat.get(pat, [])
            if not ts:
                continue
            wr  = _win_rate(ts)
            avg = _avg_return(ts)
            w   = sum(1 for t in ts if t["outcome"] == "win")
            print(f"  {pat:<26} | {len(ts):>6} | {w:>5} ({wr:>3.0f}%) | %{avg:+.2f}")
        print(f"  {line}")

    # ── score bucket analysis ──────────────────────────────────────────────
    print(f"\n  Score eşiği:")
    print("  " + "-" * 46)
    for label, lo, hi in SCORE_BUCKETS:
        bucket = [t for t in trades if lo <= t["final_score"] < hi]
        if bucket:
            wr  = _win_rate(bucket)
            avg = _avg_return(bucket)
            print(f"  {label:<12} → %{wr:.0f} başarı  (ort: %{avg:+.2f})")
        else:
            print(f"  {label:<12} → —")

    # ── ATR bazlı P&L simülasyonu ──────────────────────────────────────────
    sim_count = sim["trade_count"]
    sim_wins  = sum(1 for t in trades[:sim_count] if t.get("outcome") == "win") if sim_count else 0

    print(f"\n{sep}")
    print(f"  SWING P&L SİMÜLASYONU (ATR Bazlı Stop/Hedef)")
    print(f"  Başlangıç: {SIM_CAPITAL:,.0f} TL  |  Pozisyon: %{int(SIM_POSITION_PCT*100)}  |  Max 5 eş zamanlı")
    print(sep)
    print(f"  Toplam işlem      : {sim['trade_count']}")
    print(f"  Kârlı             : {len(wins):>4}  (%{win_pct:.0f})")
    print(f"  Zararlı           : {len(losses):>4}  (%{loss_pct:.0f})")
    print(f"  Stop tetiklendi   : {stop_count:>4}  (%{stop_count/total*100:.0f})" if total else f"  Stop tetiklendi   :    0")
    print(f"  Hedef 1 tuttu     : {t1_count:>4}  (%{t1_count/total*100:.0f})" if total else f"  Hedef 1 tuttu     :    0")
    print(f"  Hedef 2 tuttu     : {t2_count:>4}  (%{t2_count/total*100:.0f})" if total else f"  Hedef 2 tuttu     :    0")
    print(f"  Ort. tutma süresi : {avg_hold:.1f} gün")
    print()
    print(f"  Toplam getiri     : %{sim['tot_ret']:+.1f}")
    print(f"  Bitiş sermayesi   : {sim['capital']:>12,.0f} TL")
    print(f"  Max drawdown      : %{sim['max_dd']:.1f}")
    print(f"  Sharpe benzeri    : {sim['sharpe']:.2f}")

    if sim["by_month"]:
        print(f"\n  Aylık breakdown:")
        for key in sorted(sim["by_month"].keys()):
            try:
                year, mon = key.split("-")
                month_name = MONTH_TR.get(mon, mon) + " " + year
            except ValueError:
                month_name = key
            month_pnl   = sum(sim["by_month"][key])
            month_count = len(sim["by_month"][key])
            sign        = "+" if month_pnl >= 0 else ""
            print(f"  {month_name:<14} : {sign}{month_pnl:>10,.0f} TL | {month_count:>3} işlem")

    # ── eski vs yeni mimari ────────────────────────────────────────────────
    print(f"\n  ESKİ vs YENİ MİMARİ:")
    print(f"  Eski (5 günlük sabit exit)     : %+{_SWING_LEGACY_RETURN:.1f} getiri")
    print(f"  Yeni (ATR bazlı stop/hedef)    : %{sim['tot_ret']:+.1f} getiri")

    print(f"\n{sep}\n")


# ---------------------------------------------------------------------------
# P&L Simulation
# ---------------------------------------------------------------------------

def _simulate_trade(entry: float, df_fwd: pd.DataFrame,
                    stop: float, t1: float, t2: float) -> dict:
    t1_hit      = False
    exit_price  = None
    exit_day    = 0
    exit_reason = "timeout"

    for day in range(1, min(SIM_MAX_HOLD + 1, len(df_fwd) + 1)):
        row   = df_fwd.iloc[day - 1]
        low   = float(row["low"])
        high  = float(row["high"])
        close = float(row["close"])

        if low <= stop:
            exit_price  = stop
            exit_reason = "stop" if not t1_hit else "stop_after_t1"
            exit_day    = day
            break
        if high >= t2:
            exit_price  = t2
            exit_reason = "t2"
            exit_day    = day
            t1_hit      = True
            break
        if high >= t1 and not t1_hit:
            t1_hit = True
        if day == SIM_MAX_HOLD or day == len(df_fwd):
            exit_price  = close
            exit_reason = "timeout" if not t1_hit else "timeout_after_t1"
            exit_day    = day
            break

    if exit_price is None:
        exit_price  = float(df_fwd.iloc[-1]["close"])
        exit_reason = "timeout"
        exit_day    = len(df_fwd)

    position_value = SIM_CAPITAL * SIM_POSITION_PCT
    shares = position_value / entry

    if exit_reason == "stop":
        pnl = shares * (exit_price - entry)
    elif exit_reason == "t2":
        pnl = shares * SIM_T1_CLOSE * (t1 - entry) + shares * SIM_T2_CLOSE * (exit_price - entry)
    elif exit_reason in ("timeout_after_t1", "stop_after_t1"):
        pnl = shares * SIM_T1_CLOSE * (t1 - entry) + shares * SIM_T2_CLOSE * (exit_price - entry)
    else:
        pnl = shares * (exit_price - entry)

    return {
        "entry":       entry,
        "exit_price":  round(exit_price, 2),
        "exit_reason": exit_reason,
        "exit_day":    exit_day,
        "t1_hit":      t1_hit or exit_reason == "t2",
        "t2_hit":      exit_reason == "t2",
        "stop_hit":    "stop" in exit_reason,
        "pnl":         round(pnl, 2),
    }


def _collect_raw_signals(universe: str) -> list[tuple]:
    tickers = get_tickers(universe)
    total   = len(tickers)
    raw: list[tuple] = []
    start   = time.time()

    print(f"\n  Sinyal verisi toplanıyor ({total} hisse)...\n")

    for idx, ticker in enumerate(tickers, 1):
        elapsed = time.time() - start
        print(f"  {ticker:<12} ({idx}/{total}) — tahmini kalan: {_eta(elapsed, idx-1, total)}", flush=True)

        mtf_data = _provider.get_multi_timeframe(ticker, ["1d", "4h"])
        d1       = mtf_data.get("1d")
        d4       = mtf_data.get("4h")
        df_1d    = d1.df if d1 and not d1.is_empty else pd.DataFrame()
        df_4h    = d4.df if d4 and not d4.is_empty else pd.DataFrame()

        if df_1d.empty or len(df_1d) < 60:
            continue

        dates  = df_1d.index.tolist()
        cutoff = len(dates) - SIM_MAX_HOLD

        for i in range(50, cutoff):
            df_cut = df_1d.iloc[: i + 1]
            try:
                df_ind = calculate_all(df_cut)
                sig_1d = _run_signal(df_ind, ticker)

                sig_4h = _empty_signal(ticker)
                if not df_4h.empty and len(df_4h) >= 30:
                    cut_date  = df_1d.index[i]
                    df_4h_cut = df_4h[df_4h.index <= cut_date]
                    if len(df_4h_cut) >= 30:
                        df_4h_ind = calculate_all(df_4h_cut)
                        sig_4h    = _run_signal(df_4h_ind, ticker)

                mtf_result = _mtf.analyze(sig_1d, sig_4h)
                sig_1d.mtf_confirmation = mtf_result.mtf_confirmation
                sig_1d.mtf_bonus        = mtf_result.mtf_bonus
                sig_1d.h4_score         = sig_4h.score
                sig_1d.h4_signal_type   = sig_4h.signal_type

            except Exception:
                continue

            if sig_1d.final_score < 5.0:
                continue
            if sig_1d.signal_type in {"NONE", "BLACKLISTED"}:
                continue
            if mtf_result.mtf_confirmation == "CONFLICT":
                continue

            df_fwd = df_1d.iloc[i + 1: i + 1 + SIM_MAX_HOLD][["high", "low", "close"]].copy()
            if len(df_fwd) < 2:
                continue

            raw.append((sig_1d, df_fwd, float(df_1d.iloc[i]["close"])))

        if idx < total:
            time.sleep(API_DELAY)

    print(f"\n  Toplam ham sinyal: {len(raw)}\n")
    return raw


def _run_config(
    raw_signals: list,
    stop_mult: float,
    t1_mult: float,
    t2_mult: float,
    enabled_types: list,
    min_rr: float,
    min_score: float = SIM_MIN_SCORE,
) -> dict:
    results: list[dict] = []
    capital     = SIM_CAPITAL
    peak        = capital
    max_dd      = 0.0
    rr_filtered = 0
    by_month: dict[str, list] = defaultdict(list)

    for signal, df_fwd, entry_price in raw_signals:
        if signal.final_score < min_score:
            continue
        if signal.signal_type not in enabled_types:
            continue

        atr = float(signal.atr) if signal.atr else 0.0
        if atr > 0:
            stop = entry_price - stop_mult * atr
            t1   = entry_price + t1_mult  * atr
            t2   = entry_price + t2_mult  * atr
        else:
            stop = entry_price * 0.96
            t1   = entry_price * 1.05
            t2   = entry_price * 1.10

        risk   = entry_price - stop
        reward = t1 - entry_price
        rr     = reward / risk if risk > 0 else 0.0

        if rr < min_rr:
            rr_filtered += 1
            continue

        trade = _simulate_trade(entry_price, df_fwd, stop, t1, t2)
        trade["ticker"]           = signal.ticker
        trade["date"]             = signal.signal_date
        trade["pattern"]          = signal.best_pattern.pattern if signal.best_pattern else "NONE"
        trade["all_patterns"]     = _pattern_display_names(signal)
        trade["mtf_confirmation"] = signal.mtf_confirmation
        results.append(trade)

        capital += trade["pnl"]
        if capital > peak:
            peak = capital
        dd = (capital - peak) / peak * 100
        if dd < max_dd:
            max_dd = dd

        month_key = signal.signal_date[:7] if signal.signal_date else "unknown"
        by_month[month_key].append(trade["pnl"])

    total_return = (capital - SIM_CAPITAL) / SIM_CAPITAL * 100
    total_pnl    = sum(r["pnl"] for r in results)
    profitable   = [r for r in results if r["pnl"] > 0]

    return {
        "capital":      round(capital, 2),
        "total_return": round(total_return, 2),
        "max_dd":       round(max_dd, 2),
        "trade_count":  len(results),
        "win_count":    len(profitable),
        "total_pnl":    round(total_pnl, 2),
        "avg_pnl":      round(total_pnl / len(results), 2) if results else 0.0,
        "stop_count":   sum(1 for r in results if r["stop_hit"]),
        "t1_count":     sum(1 for r in results if r["t1_hit"]),
        "t2_count":     sum(1 for r in results if r["t2_hit"]),
        "rr_filtered":  rr_filtered,
        "by_month":     dict(sorted(by_month.items())),
        "results":      results,
    }


def run_optimization(universe: str = UNIVERSE) -> None:
    raw_signals = _collect_raw_signals(universe)

    sep  = "=" * 74
    line = "-" * 74

    print(f"\n{sep}")
    print(f"  KONFİGÜRASYON OPTİMİZASYONU — {len(OPT_GRID)} config × {universe} (MTF)")
    print(sep)
    print(
        f"  {'Cfg':<4} | {'Stop':>5} {'T1':>5} {'T2':>5} {'MinRR':>6} | "
        f"{'Tipler':<30} | {'İşlem':>6} | {'Getiri%':>8} | {'MaxDD%':>7} | {'OPTskor':>8}"
    )
    print(f"  {line}")

    scored: list[tuple] = []
    for label, stop_m, t1_m, t2_m, min_rr, types in OPT_GRID:
        r = _run_config(raw_signals, stop_m, t1_m, t2_m, types, min_rr)
        opt_score = (r["total_return"] - 1.5 * abs(r["max_dd"])
                     if r["trade_count"] >= 10 else -999.0)
        scored.append((label, stop_m, t1_m, t2_m, min_rr, types, r, opt_score))
        types_str = "+".join(t[:4] for t in types)
        print(
            f"  {label:<4} | {stop_m:>5.1f} {t1_m:>5.1f} {t2_m:>5.1f} {min_rr:>6.1f} | "
            f"{types_str:<30} | {r['trade_count']:>6} | "
            f"{r['total_return']:>+7.1f}% | {r['max_dd']:>6.1f}% | {opt_score:>+8.2f}"
        )

    print(f"  {line}")
    scored.sort(key=lambda x: x[7], reverse=True)
    best_label, best_stop, best_t1, best_t2, best_rr, best_types, best_r, best_score = scored[0]

    print(f"\n  ★  En iyi config : {best_label}  (OPTskor: {best_score:+.2f})")
    print(f"     Stop×ATR: {best_stop}  T1×ATR: {best_t1}  T2×ATR: {best_t2}  MinR/R: {best_rr}")
    print(f"     Tipler  : {best_types}")
    print(f"     Getiri  : %{best_r['total_return']:+.1f}  MaxDD: %{best_r['max_dd']:.1f}  İşlem: {best_r['trade_count']}")

    # Monthly breakdown
    print(f"\n{sep}")
    print(f"  Aylık Breakdown (Config {best_label}):")
    print(sep)
    for key in sorted(best_r["by_month"].keys()):
        year, mon   = key.split("-")
        month_pnl   = sum(best_r["by_month"][key])
        month_count = len(best_r["by_month"][key])
        sign        = "+" if month_pnl >= 0 else ""
        print(f"  {MONTH_TR.get(mon, mon)+' '+year:<14} : {sign}{month_pnl:>10,.0f} TL | {month_count:>3} işlem")
    print(sep)

    # MTF stats for best config
    best_trades = best_r.get("results", [])
    _print_mtf_stats(best_trades, f"Config {best_label}")

    # Pattern breakdown
    by_pat: dict[str, list] = defaultdict(list)
    for tr in best_trades:
        for pat in tr.get("all_patterns", []):
            if pat != "NONE":
                by_pat[pat].append(tr)
    if by_pat:
        print(f"\n  Pattern Bazında Performans (Config {best_label}):")
        print(f"  {'-'*64}")
        print(f"  {'Pattern':<26} | {'Sinyal':>6} | {'Başarı%':>8} | Ort.Getiri%")
        print(f"  {'-'*64}")
        for pat in ALL_PATTERNS:
            ts = by_pat.get(pat, [])
            if not ts:
                continue
            wins = sum(1 for t in ts if t["pnl"] > 0)
            wr   = wins / len(ts) * 100
            avg_pct = sum((t["exit_price"] - t["entry"]) / t["entry"] * 100 for t in ts) / len(ts)
            print(f"  {pat:<26} | {len(ts):>6} | {wr:>7.0f}%  | %{avg_pct:+.2f}")
        print(f"  {'-'*64}")

    # Full ranking
    print(f"\n  Tüm Config Sıralaması:")
    print(f"  {'Sıra':<5} {'Cfg':<5} {'Getiri%':>8}  {'MaxDD%':>7}  {'OPTskor':>8}  Tipler")
    print("  " + "-" * 62)
    for rank, (lbl, *_, r, sc) in enumerate(scored, 1):
        types_str = "+".join(t[:4] for t in scored[rank - 1][5])
        print(f"  {rank:<5} {lbl:<5} {r['total_return']:>+7.1f}%  {r['max_dd']:>6.1f}%  {sc:>+8.2f}  {types_str}")

    _write_best_config(best_label, best_stop, best_t1, best_t2, best_types, best_rr)


def _print_mtf_stats(trades: list[dict], label: str = "") -> None:
    sep = "-" * 58
    print(f"\n  MTF Onayı İstatistikleri ({label}):")
    print(f"  {sep}")
    print(f"  {'MTF Durumu':<14} | {'Sinyal':>6} | {'Başarı%':>7} | Ort.Getiri%")
    print(f"  {sep}")
    by_mtf: dict[str, list] = defaultdict(list)
    for t in trades:
        by_mtf[t.get("mtf_confirmation", "SINGLE")].append(t)
    for conf in MTF_CONFIRMATIONS:
        ts = by_mtf.get(conf, [])
        if not ts:
            continue
        wr  = sum(1 for t in ts if t.get("pnl", t.get("pct_return", 0)) > 0) / len(ts) * 100
        avg = sum(t.get("pct_return", 0) for t in ts) / len(ts)
        print(f"  {conf:<14} | {len(ts):>6} | {wr:>6.0f}%  | %{avg:+.2f}")
    print(f"  {sep}")


def _write_best_config(
    label: str,
    stop_mult: float,
    t1_mult: float,
    t2_mult: float,
    enabled_types: list,
    min_rr: float,
) -> None:
    """Write the winning swing ATR config back to config/settings.py (single source of truth)."""
    import os, re as _re
    settings_path = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "settings.py")
    )
    with open(settings_path, "r", encoding="utf-8") as f:
        content = f.read()

    patches = [
        (r"(atr_stop_multiplier\s*:\s*float\s*=\s*)[\d.]+",    rf"\g<1>{stop_mult}"),
        (r"(atr_target1_multiplier\s*:\s*float\s*=\s*)[\d.]+", rf"\g<1>{t1_mult}"),
        (r"(atr_target2_multiplier\s*:\s*float\s*=\s*)[\d.]+", rf"\g<1>{t2_mult}"),
        (r"(sim_min_rr\s*:\s*float\s*=\s*)[\d.]+",             rf"\g<1>{min_rr}"),
    ]
    for pattern, replacement in patches:
        content = _re.sub(pattern, replacement, content, count=1)

    # Patch enabled_signal_types list
    types_repr = repr(enabled_types)
    content = _re.sub(
        r"(enabled_signal_types\s*:\s*list\[str\]\s*=\s*)\[.*?\]",
        rf"\g<1>{types_repr}",
        content,
        flags=_re.DOTALL,
        count=1,
    )

    with open(settings_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"\n  config/settings.py güncellendi → Config {label}")
    print(f"    atr_stop_multiplier    = {stop_mult}")
    print(f"    atr_target1_multiplier = {t1_mult}")
    print(f"    atr_target2_multiplier = {t2_mult}")
    print(f"    sim_min_rr             = {min_rr}")
    print(f"    enabled_signal_types   = {types_repr}")


# ---------------------------------------------------------------------------
# Intraday Backtest
# ---------------------------------------------------------------------------

INTRADAY_UNIVERSE    = "BIST30"
INTRADAY_PERIOD      = "60d"
INTRADAY_MIN_SCORE   = 5.0
INTRADAY_HOLD_BARS   = 3          # 3 hours for 1H bars
INTRADAY_STOP_MULT   = 0.8
INTRADAY_TARGET_MULT = 1.5
INTRADAY_CAPITAL     = 100_000.0
INTRADAY_POS_PCT     = 0.10

INTRADAY_SIGNAL_TYPES = [
    "VWAP_BOUNCE", "EMA9_CROSS", "INTRADAY_BREAK", "MOMENTUM_SURGE", "STOCH_OVERSOLD", "WEAK",
]


def _fetch_1h_df(ticker: str) -> pd.DataFrame:
    """Download 60 days of 1H OHLCV data from Yahoo Finance."""
    import yfinance as yf
    for attempt in range(1, 4):
        try:
            t  = yf.Ticker(ticker)
            df = t.history(interval="1h", period=INTRADAY_PERIOD)
            if df.empty:
                return pd.DataFrame()
            # history() returns standard column names; drop timezone from index
            df.index = df.index.tz_localize(None) if df.index.tzinfo is None else df.index.tz_convert(None)
            df.columns = [c.lower() for c in df.columns]
            return df[["open", "high", "low", "close", "volume"]]
        except Exception as exc:
            if attempt < 3:
                time.sleep(2.0 * attempt)
            else:
                logger.warning("1H veri hatası %s: %s", ticker, exc)
    return pd.DataFrame()


def _backtest_intraday_ticker(ticker: str, df_full: pd.DataFrame) -> list[dict]:
    """Walk-forward intraday backtest for a single ticker on 1H data."""
    from strategies.intraday.config import IntradayConfig
    from strategies.intraday.indicators import calculate_intraday_all
    from strategies.intraday.scoring import calculate_intraday_score

    cfg    = IntradayConfig()
    trades = []
    n      = len(df_full)
    cutoff = n - INTRADAY_HOLD_BARS

    for i in range(50, cutoff):
        df_cut = df_full.iloc[: i + 1]
        try:
            df_ind = calculate_intraday_all(df_cut)
            sig    = calculate_intraday_score(df_ind, ticker, cfg)
        except Exception:
            continue

        if sig.score < INTRADAY_MIN_SCORE or sig.signal_type in {"BLACKLISTED", "NONE"}:
            continue

        entry_price = float(df_full["close"].iloc[i])
        atr         = float(sig.atr) if sig.atr > 0 else entry_price * 0.01
        stop        = entry_price - INTRADAY_STOP_MULT   * atr
        target      = entry_price + INTRADAY_TARGET_MULT * atr

        # Check next INTRADAY_HOLD_BARS bars — stop or target hit?
        outcome    = "neutral"
        exit_price = float(df_full["close"].iloc[min(i + INTRADAY_HOLD_BARS, n - 1)])

        for j in range(i + 1, min(i + INTRADAY_HOLD_BARS + 1, n)):
            bar_high = float(df_full["high"].iloc[j])
            bar_low  = float(df_full["low"].iloc[j])
            if bar_low <= stop:
                outcome    = "loss"
                exit_price = stop
                break
            if bar_high >= target:
                outcome    = "win"
                exit_price = target
                break

        pct_return = (exit_price - entry_price) / entry_price * 100

        # Count how many bars were actually held
        bars_held  = INTRADAY_HOLD_BARS
        for jj in range(i + 1, min(i + INTRADAY_HOLD_BARS + 1, n)):
            bar_high = float(df_full["high"].iloc[jj])
            bar_low  = float(df_full["low"].iloc[jj])
            bars_held = jj - i
            if bar_low <= stop or bar_high >= target:
                break

        signal_date = df_full.index[i]
        trades.append({
            "ticker":      ticker,
            "date":        signal_date.strftime("%Y-%m-%d %H:%M") if hasattr(signal_date, "strftime") else str(signal_date),
            "score":       round(sig.score, 2),
            "signal_type": sig.signal_type,
            "entry":       round(entry_price, 2),
            "exit":        round(exit_price, 2),
            "stop":        round(stop, 2),
            "target":      round(target, 2),
            "atr":         round(atr, 4),
            "pct_return":  round(pct_return, 2),
            "outcome":     outcome,
            "bars_held":   bars_held,
        })

    return trades


def _simulate_intraday_equity(trades: list[dict]) -> tuple[float, float]:
    """Simple equity curve simulation. Returns (final_capital, max_drawdown_pct)."""
    capital = INTRADAY_CAPITAL
    peak    = capital
    max_dd  = 0.0

    for t in trades:
        pos_size = capital * INTRADAY_POS_PCT
        shares   = pos_size / t["entry"] if t["entry"] > 0 else 0
        pnl      = shares * (t["exit"] - t["entry"])
        capital += pnl
        if capital > peak:
            peak = capital
        dd = (capital - peak) / peak * 100
        if dd < max_dd:
            max_dd = dd

    return round(capital, 2), round(max_dd, 2)


def _simulate_swing_equity_pnl(trades: list[dict]) -> dict:
    """
    Swing P&L simülasyonu:
    - Başlangıç: 100.000 TL
    - Pozisyon: %10
    - Max 5 eş zamanlı pozisyon (sinyal tarihi + days_held ile takip)
    """
    import statistics
    from datetime import datetime, timedelta

    SIM_MAX_POS = 5
    capital     = SIM_CAPITAL
    peak        = capital
    max_dd      = 0.0

    sorted_trades = sorted(trades, key=lambda t: str(t.get("date", "")))
    open_close_dates: list[str] = []   # close dates of open positions
    pnl_list:   list[float]     = []
    by_month:   dict[str, list] = defaultdict(list)

    for trade in sorted_trades:
        signal_date = str(trade.get("date", ""))[:10]

        # Kapanan pozisyonları temizle
        open_close_dates = [cd for cd in open_close_dates if cd > signal_date]

        if len(open_close_dates) >= SIM_MAX_POS:
            continue

        # Kapanış tarihini hesapla
        try:
            sig_dt     = datetime.strptime(signal_date, "%Y-%m-%d")
            close_dt   = sig_dt + timedelta(days=int(trade.get("days_held", SIM_MAX_HOLD)))
            close_date = close_dt.strftime("%Y-%m-%d")
        except Exception:
            close_date = signal_date

        open_close_dates.append(close_date)

        pos_size = capital * SIM_POSITION_PCT
        pnl      = pos_size * trade["pct_return"] / 100
        capital += pnl

        if capital > peak:
            peak = capital
        dd = (capital - peak) / peak * 100
        if dd < max_dd:
            max_dd = dd

        pnl_list.append(pnl)
        month_key = signal_date[:7] if len(signal_date) >= 7 else "unknown"
        by_month[month_key].append(pnl)

    # Sharpe benzeri (ortalama PnL / std PnL)
    if len(pnl_list) > 1:
        avg_pnl = statistics.mean(pnl_list)
        std_pnl = statistics.stdev(pnl_list)
        sharpe  = avg_pnl / std_pnl if std_pnl > 0 else 0.0
    else:
        sharpe = 0.0

    return {
        "capital":     round(capital, 2),
        "tot_ret":     round((capital - SIM_CAPITAL) / SIM_CAPITAL * 100, 2),
        "max_dd":      round(max_dd, 2),
        "sharpe":      round(sharpe, 2),
        "trade_count": len(pnl_list),
        "pnl_list":    pnl_list,
        "by_month":    dict(sorted(by_month.items())),
    }


def _per_type_min_score(signal_type: str, base: float) -> float:
    """Return the effective min_score for this signal type, applying per-type overrides."""
    return settings.per_type_min_score.get(signal_type, base)


def _simulate_variation(
    raw_signals:      list,
    partial_min_pct:  float,
    min_score:        float = MIN_SCORE,
    type_overrides:   bool  = False,   # when True, apply per-type min_score from settings
    use_signal_stop:  bool  = False,   # when True, use sig.stop_loss instead of ATR formula
) -> dict:
    """
    Collect trades for one partial-exit variation and return P&L summary.

    raw_signals      : list of (sig_1d, df_fwd, entry_price) from _collect_raw_signals()
    partial_min_pct  : 0.0 = any profit (Var A), 2.0 = >2% profit (Var B), 999 = disabled (Var C)
    min_score        : minimum final_score to include a signal
    use_signal_stop  : when True, use sig.stop_loss directly (respects small cap adjustment);
                       when False, recompute from ATR_STOP_MULTIPLIER (historical default)
    """
    trades: list[dict] = []

    for sig, df_fwd, entry in raw_signals:
        effective_min = _per_type_min_score(sig.signal_type, min_score) if type_overrides else min_score
        if sig.final_score < effective_min:
            continue
        if sig.signal_type not in _OPT_ALL:
            continue

        atr = float(sig.atr) if sig.atr else 0.0
        if use_signal_stop and sig.stop_loss > 0 and sig.stop_loss < entry:
            stop = sig.stop_loss
        elif atr > 0:
            stop = entry - ATR_STOP_MULTIPLIER * atr
        else:
            stop = entry * 0.96
        if atr > 0:
            t1 = entry + ATR_TARGET1_MULTIPLIER * atr
            t2 = entry + ATR_TARGET2_MULTIPLIER * atr
        else:
            t1   = entry * 1.05
            t2   = entry * 1.10

        risk   = entry - stop
        reward = t1 - entry
        if risk <= 0 or reward / risk < SIM_MIN_RR:
            continue

        sim = _simulate_swing_trade_atr(
            df_fwd, entry, stop, t1, t2,
            atr=atr,
            partial_min_pct=partial_min_pct,
        )

        trades.append({
            "date":        sig.signal_date,
            "signal_type": sig.signal_type,
            "pct_return":  sim["pct"],
            "outcome":     sim["outcome"],
            "days_held":   sim["days"],
            "stop_hit":   sim["stop_hit"],
            "t1_hit":     sim["t1_hit"],
        })

    pnl = _simulate_swing_equity_pnl(trades)
    # Corrected win rate: blended P&L > 0 (not outcome=="win" which requires blended > 1%)
    wins = sum(1 for t in trades if t["pct_return"] > 0)
    wr   = wins / len(trades) * 100 if trades else 0.0
    stops = sum(1 for t in trades if t["stop_hit"])
    stop_rate = stops / len(trades) * 100 if trades else 0.0
    avg_days  = sum(t["days_held"] for t in trades) / len(trades) if trades else 0.0
    return {
        "total_return": pnl["tot_ret"],
        "max_dd":       pnl["max_dd"],
        "sharpe":       pnl["sharpe"],
        "capital":      pnl["capital"],
        "trade_count":  len(trades),
        "win_rate":     round(wr, 1),
        "stop_rate":    round(stop_rate, 1),
        "avg_days":     round(avg_days, 1),
    }


def _collect_raw_signals_and_xu100(
    universe: str,
) -> tuple[list[tuple], list[tuple], dict]:
    """
    Single-pass collection that scores every ticker/bar TWICE:
      baseline  — no XU100 filter (current behaviour)
      xu100     — EMA uptrend bonus requires stock to outperform XU100

    Returns:
      baseline_raw : list of (sig_base, df_fwd, entry)
      xu100_raw    : list of (sig_xu100, df_fwd, entry)
      stats        : {"ema_downgraded", "dropped_5", "dropped_7"}
    """
    tickers = get_tickers(universe)
    total   = len(tickers)
    baseline_raw: list[tuple] = []
    xu100_raw:    list[tuple] = []
    stats = {"ema_downgraded": 0, "dropped_5": 0, "dropped_7": 0}
    start = time.time()

    print(f"  XU100.IS drift serisi çekiliyor...", flush=True)
    xu100_rolling = _fetch_xu100_rolling()
    if xu100_rolling is None:
        print("  ⚠ XU100 verisi alınamadı — analiz iptal edildi.\n")
        return baseline_raw, xu100_raw, stats

    print(f"\n  Sinyal verisi toplanıyor ({total} hisse, çift skorlama)...\n")

    for idx, ticker in enumerate(tickers, 1):
        elapsed = time.time() - start
        print(f"  {ticker:<12} ({idx}/{total}) — tahmini kalan: {_eta(elapsed, idx-1, total)}", flush=True)

        mtf_data = _provider.get_multi_timeframe(ticker, ["1d", "4h"])
        d1       = mtf_data.get("1d")
        d4       = mtf_data.get("4h")
        df_1d    = d1.df if d1 and not d1.is_empty else pd.DataFrame()
        df_4h    = d4.df if d4 and not d4.is_empty else pd.DataFrame()

        if df_1d.empty or len(df_1d) < 60:
            continue

        dates  = df_1d.index.tolist()
        cutoff = len(dates) - SIM_MAX_HOLD

        for i in range(50, cutoff):
            df_cut = df_1d.iloc[: i + 1]
            try:
                df_ind   = calculate_all(df_cut)
                sig_base = _run_signal(df_ind, ticker)   # baseline (no XU100 filter)

                # XU100 rolling value at this bar's date
                bar_date    = df_1d.index[i]
                xu100_slice = xu100_rolling[xu100_rolling.index <= bar_date]
                xu100_val: float | None = None
                if not xu100_slice.empty and pd.notna(xu100_slice.iloc[-1]):
                    xu100_val = float(xu100_slice.iloc[-1])

                # Filtered signal (CPU only — reuses df_ind, no IO)
                sig_xu100 = _run_signal(df_ind, ticker, xu100_20d_return=xu100_val)

                # 4H MTF (shared — filter doesn't affect 4H scoring)
                sig_4h = _empty_signal(ticker)
                if not df_4h.empty and len(df_4h) >= 30:
                    df_4h_cut = df_4h[df_4h.index <= bar_date]
                    if len(df_4h_cut) >= 30:
                        df_4h_ind = calculate_all(df_4h_cut)
                        sig_4h    = _run_signal(df_4h_ind, ticker)

                mtf_result = _mtf.analyze(sig_base, sig_4h)

                # Apply MTF to both versions
                for sig in (sig_base, sig_xu100):
                    sig.mtf_confirmation = mtf_result.mtf_confirmation
                    sig.mtf_bonus        = mtf_result.mtf_bonus
                    sig.h4_score         = sig_4h.score
                    sig.h4_signal_type   = sig_4h.signal_type

            except Exception:
                continue

            if mtf_result.mtf_confirmation == "CONFLICT":
                continue
            if sig_base.signal_type in {"NONE", "BLACKLISTED"}:
                continue

            df_fwd = df_1d.iloc[i + 1: i + 1 + SIM_MAX_HOLD][["high", "low", "close"]].copy()
            if len(df_fwd) < 2:
                continue

            entry = float(df_1d.iloc[i]["close"])

            # Track EMA score downgrades
            score_diff = round(sig_base.score - sig_xu100.score, 4)
            if score_diff > 0.001:          # EMA bonus was reduced
                stats["ema_downgraded"] += 1
                if sig_base.final_score >= 5.0 and sig_xu100.final_score < 5.0:
                    stats["dropped_5"] += 1
                if sig_base.final_score >= MIN_SCORE and sig_xu100.final_score < MIN_SCORE:
                    stats["dropped_7"] += 1

            if sig_base.final_score >= 5.0:
                baseline_raw.append((sig_base, df_fwd, entry))
            if (sig_xu100.final_score >= 5.0
                    and sig_xu100.signal_type not in {"NONE", "BLACKLISTED"}):
                xu100_raw.append((sig_xu100, df_fwd, entry))

        if idx < total:
            time.sleep(API_DELAY)

    print(f"\n  Ham sinyal havuzu: baseline={len(baseline_raw)}, xu100-filtered={len(xu100_raw)}")
    print(f"  EMA bonusu düşürülen: {stats['ema_downgraded']}")
    print(f"  ≥5.0 altına düşen  : {stats['dropped_5']}")
    print(f"  ≥7.0 altına düşen  : {stats['dropped_7']}\n")
    return baseline_raw, xu100_raw, stats


def run_xu100_filter_comparison(universe: str = UNIVERSE) -> None:
    """
    Test the XU100 inflation-adjustment filter.

    Compares Variation-B simulation with and without the filter.
    Decision rule: keep filter if corrected win rate improves >= 2pp.

    Outputs:
      - EMA bonus removal stats
      - Signal count and type distribution change
      - Score distribution shift
      - P&L metrics side-by-side
      - Pass/fail decision
    """
    sep  = "=" * 72
    PARTIAL_PCT = 2.0
    DECISION_THRESHOLD = 2.0    # pp corrected win-rate improvement required

    print(f"\n{sep}")
    print(f"  XU100 ENFLASYON FİLTRESİ TEST — Variation B — {universe}")
    print(f"  Filtre: EMA uptrend bonusu yalnızca XU100'ü geçen hisseler için")
    print(f"  Karar kriteri: düzeltilmiş kazanma oranı >= +{DECISION_THRESHOLD:.0f}pp iyileşme")
    print(sep)

    baseline_raw, xu100_raw, stats = _collect_raw_signals_and_xu100(universe)

    if not xu100_raw:
        print("  ⚠ XU100-filtered havuz boş — analiz iptal.\n")
        return

    # ── Simulate both ─────────────────────────────────────────────────────────
    print("  Baseline simüle ediliyor...", flush=True)
    r_base = _simulate_variation(baseline_raw, PARTIAL_PCT, min_score=MIN_SCORE, type_overrides=True)

    print("  XU100-filtered simüle ediliyor...", flush=True)
    r_xu100 = _simulate_variation(xu100_raw, PARTIAL_PCT, min_score=MIN_SCORE, type_overrides=True)

    # ── Corrected win rate (pct > 0) ──────────────────────────────────────────
    def _cwr(raw: list[tuple]) -> tuple[float, int]:
        wins = total = 0
        for sig, df_fwd, entry in raw:
            if sig.final_score < MIN_SCORE or sig.signal_type not in _OPT_ALL:
                continue
            if sig.final_score < _per_type_min_score(sig.signal_type, MIN_SCORE):
                continue
            atr = float(sig.atr) if sig.atr else 0.0
            if atr > 0:
                stop = entry - ATR_STOP_MULTIPLIER * atr
                t1   = entry + ATR_TARGET1_MULTIPLIER * atr
                t2   = entry + ATR_TARGET2_MULTIPLIER * atr
            else:
                stop = entry * 0.96; t1 = entry * 1.05; t2 = entry * 1.10
            if (entry - stop) <= 0 or (t1 - entry) / (entry - stop) < SIM_MIN_RR:
                continue
            sim = _simulate_swing_trade_atr(
                df_fwd, entry, stop, t1, t2, atr=atr, partial_min_pct=PARTIAL_PCT
            )
            total += 1
            if sim["pct"] > 0:
                wins += 1
        return (wins / total * 100 if total else 0.0), total

    cwr_base,  n_base  = _cwr(baseline_raw)
    cwr_xu100, n_xu100 = _cwr(xu100_raw)

    # ── Signal type distribution ───────────────────────────────────────────────
    def _type_dist(raw: list[tuple]) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for sig, _, _ in raw:
            if (sig.final_score >= MIN_SCORE
                    and sig.signal_type in _OPT_ALL
                    and sig.final_score >= _per_type_min_score(sig.signal_type, MIN_SCORE)):
                counts[sig.signal_type] += 1
        return dict(counts)

    dist_b = _type_dist(baseline_raw)
    dist_x = _type_dist(xu100_raw)

    # ── Score distribution shift ───────────────────────────────────────────────
    SCORE_BANDS_XU = [
        ("7.0–7.5", 7.0, 7.5), ("7.5–8.0", 7.5, 8.0),
        ("8.0–8.5", 8.0, 8.5), ("8.5+",    8.5, 99.0),
    ]

    def _score_dist(raw: list[tuple]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for label, lo, hi in SCORE_BANDS_XU:
            counts[label] = sum(
                1 for sig, _, _ in raw
                if lo <= sig.final_score < hi and sig.signal_type in _OPT_ALL
            )
        return counts

    sdist_b = _score_dist(baseline_raw)
    sdist_x = _score_dist(xu100_raw)

    # ── Print report ───────────────────────────────────────────────────────────
    print(f"\n  EMA BONUS KALDIRMA İSTATİSTİKLERİ")
    print(f"  {'-'*50}")
    print(f"  EMA bonusu düşürülen sinyal (tüm havuz)  : {stats['ema_downgraded']}")
    print(f"  ≥5.0 altına düşen (ön-filtre elendi)     : {stats['dropped_5']}")
    print(f"  ≥7.0 altına düşen (min_score elendi)     : {stats['dropped_7']}")

    print(f"\n  SİNYAL TİPİ DAĞILIMI (min_score={MIN_SCORE})")
    print(f"  {'Tip':<22} | {'Baseline':>9} | {'XU100-filt':>10} | {'Δ':>6}")
    print(f"  {'-'*54}")
    for stype in _OPT_ALL:
        b = dist_b.get(stype, 0); x = dist_x.get(stype, 0)
        print(f"  {stype:<22} | {b:>9} | {x:>10} | {x-b:>+6}")
    print(f"  {'TOPLAM':<22} | {sum(dist_b.values()):>9} | {sum(dist_x.values()):>10} | {sum(dist_x.values())-sum(dist_b.values()):>+6}")

    print(f"\n  SKOR BANDI DAĞILIM DEĞİŞİMİ")
    print(f"  {'Band':<12} | {'Baseline':>9} | {'XU100-filt':>10} | {'Δ':>6}")
    print(f"  {'-'*44}")
    for label, _, _ in SCORE_BANDS_XU:
        b = sdist_b.get(label, 0); x = sdist_x.get(label, 0)
        print(f"  {label:<12} | {b:>9} | {x:>10} | {x-b:>+6}")

    print(f"\n{sep}")
    print(f"  ÖZET KARŞILAŞTIRMA")
    print(sep)
    print(f"  {'Metrik':<26} | {'Baseline':>10} | {'XU100-filt':>11} | {'Δ':>8}")
    print(f"  {'-'*66}")
    rows_data = [
        ("Sinyal sayısı",      r_base["trade_count"],  r_xu100["trade_count"]),
        ("Ham Kaz% (out==win)", r_base["win_rate"],     r_xu100["win_rate"]),
        ("Düz. Kaz% (pct>0)",  cwr_base,               cwr_xu100),
        ("Toplam getiri%",     r_base["total_return"],  r_xu100["total_return"]),
        ("MaxDD%",             r_base["max_dd"],        r_xu100["max_dd"]),
        ("Sharpe",             r_base["sharpe"],        r_xu100["sharpe"]),
        ("Ort. tutma (gün)",   r_base["avg_days"],      r_xu100["avg_days"]),
    ]
    for label, bval, xval in rows_data:
        delta = xval - bval
        if isinstance(bval, int):
            print(f"  {label:<26} | {bval:>10}  | {xval:>11}  | {delta:>+8}")
        else:
            print(f"  {label:<26} | {bval:>9.1f}  | {xval:>10.1f}  | {delta:>+7.1f}")
    print(f"  {'-'*66}")

    # ── Decision ───────────────────────────────────────────────────────────────
    wr_delta = cwr_xu100 - cwr_base
    ret_delta = r_xu100["total_return"] - r_base["total_return"]
    print(f"\n  KARAR")
    print(f"  {'─'*50}")
    print(f"  Düzeltilmiş kazanma Δ : {wr_delta:>+.1f}pp  (eşik: +{DECISION_THRESHOLD:.0f}pp)")
    print(f"  Getiri Δ              : {ret_delta:>+.1f}pp")
    print(f"  MaxDD Δ               : {r_xu100['max_dd'] - r_base['max_dd']:>+.1f}pp")
    if wr_delta >= DECISION_THRESHOLD:
        print(f"\n  ✓ FİLTRE KABUL — canlı sistemde aktif edildi")
        print(f"    Kazanma +{wr_delta:.1f}pp iyileşme eşiği karşıladı")
    else:
        print(f"\n  ✗ FİLTRE REDDEDİLDİ — iyileşme eşiğin altında ({wr_delta:+.1f}pp < +{DECISION_THRESHOLD:.0f}pp)")
        print(f"    Öneri: Mevcut baseline'ı koru")
        print(f"    Baseline: +{r_base['total_return']:.1f}% getiri | %{cwr_base:.1f} düz.kazanma | {r_base['max_dd']:.1f}% MaxDD")

    print(f"\n{sep}\n")


def run_per_type_threshold_comparison(universe: str = UNIVERSE) -> None:
    """
    Collect signals once (min_score>=5.0), then compare:
      Baseline  — uniform min_score=7.0 for all types
      Overrides — SQUEEZE>=8.0, GOLDEN_CROSS>=6.5, others>=7.0 (from settings)

    Reports signal-type distribution shift and P&L metrics side-by-side.
    """
    sep  = "=" * 72
    line = "-" * 72
    PARTIAL_PCT = 2.0   # Variation B
    BASE_MIN    = 7.0

    print(f"\n{sep}")
    print(f"  PER-TİP SKOR EŞİĞİ KARŞILAŞTIRMASI — Variation B — {universe}")
    print(f"  Baseline    : tüm tipler min_score={BASE_MIN}")
    print(f"  Override    : SQUEEZE>={settings.squeeze_min_score}  "
          f"GOLDEN_CROSS>={settings.golden_cross_min_score}  diğerleri={BASE_MIN}")
    print(sep)

    raw_signals = _collect_raw_signals(universe)

    # ── Count distribution per type for both configs ──────────────────────────
    def _type_counts(use_overrides: bool) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for sig, _, _ in raw_signals:
            if sig.signal_type not in _OPT_ALL:
                continue
            eff = _per_type_min_score(sig.signal_type, BASE_MIN) if use_overrides else BASE_MIN
            if sig.final_score >= eff:
                counts[sig.signal_type] += 1
        return dict(counts)

    base_counts     = _type_counts(False)
    override_counts = _type_counts(True)

    print(f"\n  Sinyal Tipi Dağılımı:")
    print(f"  {'Tip':<22} | {'Eşik (base)':>12} | {'Baseline':>9} | {'Eşik (new)':>11} | {'Override':>9} | {'Δ':>6}")
    print(f"  {'-'*76}")
    for stype in _OPT_ALL:
        base_thr = BASE_MIN
        new_thr  = _per_type_min_score(stype, BASE_MIN)
        b_cnt    = base_counts.get(stype, 0)
        o_cnt    = override_counts.get(stype, 0)
        delta    = o_cnt - b_cnt
        marker   = " ▼" if delta < 0 else (" ▲" if delta > 0 else "")
        print(
            f"  {stype:<22} | {base_thr:>12.1f} | {b_cnt:>9} | {new_thr:>11.1f} | "
            f"{o_cnt:>9} | {delta:>+5}{marker}"
        )
    print(f"  {'-'*76}")
    base_total     = sum(base_counts.values())
    override_total = sum(override_counts.values())
    print(f"  {'TOPLAM':<22} | {'':>12} | {base_total:>9} | {'':>11} | {override_total:>9} | {override_total-base_total:>+6}")

    # ── Run both simulations ──────────────────────────────────────────────────
    print(f"\n  Simülasyon çalışıyor: Baseline...", flush=True)
    r_base = _simulate_variation(raw_signals, PARTIAL_PCT, min_score=BASE_MIN, type_overrides=False)

    print(f"  Simülasyon çalışıyor: Override...", flush=True)
    r_over = _simulate_variation(raw_signals, PARTIAL_PCT, min_score=BASE_MIN, type_overrides=True)

    # Corrected win rate (pct>0) — need to re-run to get trade-level data
    def _corrected_wr(use_overrides: bool) -> float:
        wins = total = 0
        for sig, df_fwd, entry in raw_signals:
            if sig.signal_type not in _OPT_ALL:
                continue
            eff = _per_type_min_score(sig.signal_type, BASE_MIN) if use_overrides else BASE_MIN
            if sig.final_score < eff:
                continue
            atr = float(sig.atr) if sig.atr else 0.0
            if atr > 0:
                stop = entry - ATR_STOP_MULTIPLIER   * atr
                t1   = entry + ATR_TARGET1_MULTIPLIER * atr
                t2   = entry + ATR_TARGET2_MULTIPLIER * atr
            else:
                stop = entry * 0.96; t1 = entry * 1.05; t2 = entry * 1.10
            risk = entry - stop; reward = t1 - entry
            if risk <= 0 or reward / risk < SIM_MIN_RR:
                continue
            sim = _simulate_swing_trade_atr(df_fwd, entry, stop, t1, t2, atr=atr, partial_min_pct=PARTIAL_PCT)
            total += 1
            if sim["pct"] > 0:
                wins += 1
        return wins / total * 100 if total else 0.0

    print(f"  Düzeltilmiş kazanma oranı hesaplanıyor...", flush=True)
    cwr_base = _corrected_wr(False)
    cwr_over = _corrected_wr(True)

    # ── Side-by-side results table ────────────────────────────────────────────
    BASELINE_REFERENCE = {
        "total_return": 50.0,
        "win_rate":     20.0,   # raw outcome=="win" from score-filter run
        "corrected_wr": 41.6,
        "max_dd":       -11.2,
        "sharpe":       0.15,
        "trade_count":  1165,
    }

    print(f"\n{sep}")
    print(f"  ÖZET KARŞILAŞTIRMA")
    print(sep)
    print(f"  {'Metrik':<26} | {'Baseline (7.0)':>15} | {'Override':>15} | {'Δ':>10}")
    print(f"  {'-'*72}")

    rows = [
        ("Sinyal sayısı",      r_base["trade_count"],  r_over["trade_count"],  True),
        ("Ham Kaz% (out==win)", r_base["win_rate"],     r_over["win_rate"],     True),
        ("Düz. Kaz% (pct>0)",  cwr_base,               cwr_over,               True),
        ("Toplam getiri%",     r_base["total_return"],  r_over["total_return"], True),
        ("MaxDD%",             r_base["max_dd"],        r_over["max_dd"],       False),  # less neg = better
        ("Sharpe",             r_base["sharpe"],        r_over["sharpe"],       True),
        ("Stop oranı%",        r_base["stop_rate"],     r_over["stop_rate"],    False),
        ("Ort. tutma (gün)",   r_base["avg_days"],      r_over["avg_days"],     False),
    ]

    for label, bval, oval, higher_is_better in rows:
        delta   = oval - bval
        sign    = "+" if delta >= 0 else ""
        better  = (delta > 0) if higher_is_better else (delta < 0)
        marker  = " ◄ İYİ" if better else (" ◄ KÖTÜ" if (delta != 0) else "")
        if isinstance(bval, float):
            print(f"  {label:<26} | {bval:>14.1f}  | {oval:>14.1f}  | {sign}{delta:>+8.1f}{marker}")
        else:
            print(f"  {label:<26} | {bval:>14}  | {oval:>14}  | {delta:>+9}{marker}")

    print(f"  {'-'*72}")

    # Compare against original reference
    print(f"\n  vs. Orijinal referans (+%50.0 getiri, %41.6 düz.kaz, -%11.2 MaxDD, Sharpe +0.15):")
    ref_delta_ret = r_over["total_return"] - 50.0
    ref_delta_wr  = cwr_over - 41.6
    ref_delta_dd  = r_over["max_dd"] - (-11.2)
    ref_delta_sh  = r_over["sharpe"] - 0.15
    print(f"    Getiri Δ  : {ref_delta_ret:>+.1f}pp")
    print(f"    Düz.Kaz Δ : {ref_delta_wr:>+.1f}pp")
    print(f"    MaxDD Δ   : {ref_delta_dd:>+.1f}pp  (pozitif = daha az drawdown)")
    print(f"    Sharpe Δ  : {ref_delta_sh:>+.2f}")

    print(f"\n{sep}\n")


def _collect_raw_signals_and_small_cap(
    universe: str,
) -> tuple[list[tuple], list[tuple], dict]:
    """
    Single-pass collection that scores every ticker/bar TWICE:
      baseline  — no small cap stop adjustment (current behaviour)
      small_cap — atr_stop_multiplier widened for low-liquidity tickers

    Returns:
      baseline_raw : list of (sig_base, df_fwd, entry)
      sc_raw       : list of (sig_sc,   df_fwd, entry)
      stats        : {
          "triggered":    int  — number of (ticker, bar) pairs where adjustment fired
          "total_scored": int  — total bars scored
          "avg_range_all": float  — mean avg_daily_range_pct across all scored bars
          "avg_range_triggered": float  — mean for triggered bars only
      }
    """
    SC_ADJ = settings.small_cap_atr_adjustment   # 0.3
    SC_THR = settings.small_cap_range_threshold  # 2.0

    tickers      = get_tickers(universe)
    total        = len(tickers)
    baseline_raw: list[tuple] = []
    sc_raw:       list[tuple] = []
    stats = {
        "triggered": 0, "total_scored": 0,
        "avg_range_all": 0.0, "avg_range_triggered": 0.0,
    }
    range_vals: list[float]       = []
    range_triggered: list[float]  = []
    start = time.time()

    print(f"  Sinyal verisi toplanıyor ({total} hisse)...\n")

    for idx, ticker in enumerate(tickers, 1):
        elapsed = time.time() - start
        print(f"  {ticker:<12} ({idx}/{total}) — tahmini kalan: {_eta(elapsed, idx-1, total)}", flush=True)

        mtf_data = _provider.get_multi_timeframe(ticker, ["1d", "4h"])
        d1       = mtf_data.get("1d")
        d4       = mtf_data.get("4h")
        df_1d    = d1.df if d1 and not d1.is_empty else pd.DataFrame()
        df_4h    = d4.df if d4 and not d4.is_empty else pd.DataFrame()

        if df_1d.empty or len(df_1d) < 60:
            continue

        dates  = df_1d.index.tolist()
        cutoff = len(dates) - SIM_MAX_HOLD

        for i in range(50, cutoff):
            df_cut = df_1d.iloc[: i + 1]
            try:
                df_ind   = calculate_all(df_cut)
                sig_base = _run_signal(df_ind, ticker)

                sig_4h = _empty_signal(ticker)
                if not df_4h.empty and len(df_4h) >= 30:
                    cut_date  = df_1d.index[i]
                    df_4h_cut = df_4h[df_4h.index <= cut_date]
                    if len(df_4h_cut) >= 30:
                        df_4h_ind = calculate_all(df_4h_cut)
                        sig_4h    = _run_signal(df_4h_ind, ticker)

                mtf_result = _mtf.analyze(sig_base, sig_4h)
                sig_base.mtf_confirmation = mtf_result.mtf_confirmation
                sig_base.mtf_bonus        = mtf_result.mtf_bonus
                sig_base.h4_score         = sig_4h.score
                sig_base.h4_signal_type   = sig_4h.signal_type

            except Exception:
                continue

            if sig_base.final_score < 5.0:
                continue
            if sig_base.signal_type in {"NONE", "BLACKLISTED"}:
                continue
            if mtf_result.mtf_confirmation == "CONFLICT":
                continue

            # Second scoring pass — small cap adjustment (CPU-only, same df_ind)
            try:
                sig_sc = _run_signal(
                    df_ind, ticker,
                    small_cap_atr_adj=SC_ADJ,
                    small_cap_range_threshold=SC_THR,
                )
                sig_sc.mtf_confirmation = mtf_result.mtf_confirmation
                sig_sc.mtf_bonus        = mtf_result.mtf_bonus
                sig_sc.h4_score         = sig_4h.score
                sig_sc.h4_signal_type   = sig_4h.signal_type
            except Exception:
                sig_sc = sig_base

            # Track range stats
            close_col = "close" if "close" in df_ind.columns else "Close"
            high_col  = "high"  if "high"  in df_ind.columns else "High"
            low_col   = "low"   if "low"   in df_ind.columns else "Low"
            if all(c in df_ind.columns for c in [close_col, high_col, low_col]) and len(df_ind) >= 30:
                tail = df_ind.tail(30)
                avg_r = float(((tail[high_col] - tail[low_col]) / tail[close_col]).mean())
                range_vals.append(avg_r)
                if sig_sc.stop_loss < sig_base.stop_loss:   # adjustment was applied
                    stats["triggered"] += 1
                    range_triggered.append(avg_r)

            stats["total_scored"] += 1
            df_fwd = df_1d.iloc[i + 1: i + 1 + SIM_MAX_HOLD][["high", "low", "close"]].copy()
            if len(df_fwd) < 2:
                continue

            entry = float(df_1d.iloc[i]["close"])
            baseline_raw.append((sig_base, df_fwd, entry))
            sc_raw.append((sig_sc,   df_fwd, entry))

        if idx < total:
            time.sleep(API_DELAY)

    if range_vals:
        stats["avg_range_all"] = float(sum(range_vals) / len(range_vals))
    if range_triggered:
        stats["avg_range_triggered"] = float(sum(range_triggered) / len(range_triggered))

    print(f"\n  Baseline sinyal: {len(baseline_raw)}  |  Small-cap adjusted: {len(sc_raw)}")
    print(f"  Small cap tetiklendi: {stats['triggered']} / {stats['total_scored']} bar")
    return baseline_raw, sc_raw, stats


def run_small_cap_protection_test(universe: str = UNIVERSE) -> None:
    """
    Test the small cap spread protection filter.

    For each bar where avg_daily_range_pct < 2 × ATR_pct, the ATR stop multiplier
    is widened by settings.small_cap_atr_adjustment (default 0.3).  A wider stop
    means fewer false stop-outs on illiquid instruments.

    Reports:
      - How many ticker/bar pairs triggered the adjustment
      - avg_daily_range_pct distribution
      - P&L metrics: baseline vs small-cap-adjusted
      - Decision: keep if MaxDD improves >= 0.5pp AND return stays positive

    Swing only — intraday has no meaningful 1H historical data beyond 7 days.
    """
    sep  = "=" * 72
    line = "-" * 72
    PARTIAL_PCT        = 2.0    # Variation B
    DD_THRESHOLD       = 0.5    # MaxDD improvement required (pp)
    SC_ADJ  = settings.small_cap_atr_adjustment
    SC_THR  = settings.small_cap_range_threshold

    print(f"\n{sep}")
    print(f"  SMALL CAP SPREAD PROTECTION TEST — Variation B — {universe}")
    print(f"  Koşul : avg_daily_range < {SC_THR}×ATR_pct → stop_mult +{SC_ADJ}")
    print(f"  Karar : MaxDD >= +{DD_THRESHOLD:.1f}pp iyileşme VE getiri > 0")
    print(sep)

    # ── Collect ────────────────────────────────────────────────────────────────
    print("\n  Sinyaller toplanıyor (her bar 2× puanlama)...", flush=True)
    baseline_raw, sc_raw, cstats = _collect_raw_signals_and_small_cap(universe)

    if not sc_raw:
        print("  ⚠ Sinyal bulunamadı — analiz iptal.\n")
        return

    # ── Trigger stats ──────────────────────────────────────────────────────────
    pct_triggered = cstats["triggered"] / cstats["total_scored"] * 100 if cstats["total_scored"] else 0.0
    print(f"\n  Small cap tetiklenme istatistikleri:")
    print(f"    Toplam puanlanan bar  : {cstats['total_scored']}")
    print(f"    Tetiklenen bar        : {cstats['triggered']}  (%{pct_triggered:.1f})")
    print(f"    Tüm barlar ort. range : %{cstats['avg_range_all']*100:.2f}")
    print(f"    Tetiklenen ort. range : %{cstats['avg_range_triggered']*100:.2f}")

    # ── Simulate ────────────────────────────────────────────────────────────────
    # use_signal_stop=True: simulation reads sig.stop_loss, which reflects the
    # small cap wider stop on sc_raw signals. Baseline signals have stop_loss
    # numerically equal to the ATR formula, so baseline results are unchanged.
    print(f"\n  Baseline simüle ediliyor...", flush=True)
    r_base = _simulate_variation(baseline_raw, PARTIAL_PCT, min_score=MIN_SCORE, type_overrides=True, use_signal_stop=True)

    print(f"  Small cap korumalı simüle ediliyor...", flush=True)
    r_sc = _simulate_variation(sc_raw, PARTIAL_PCT, min_score=MIN_SCORE, type_overrides=True, use_signal_stop=True)

    # ── Metrics table ──────────────────────────────────────────────────────────
    print(f"\n  {line}")
    print(f"  {'Metrik':<26} | {'Baseline':>14}  | {'Small Cap':>14}  | {'Δ':>9}")
    print(f"  {line}")

    def _row(label, bval, oval, fmt=".1f", higher_is_better=True):
        raw_delta = oval - bval
        delta     = f"{raw_delta:+{fmt}}"
        if abs(raw_delta) < 0.005:
            marker = ""
        elif (raw_delta > 0) == higher_is_better:
            marker = "  ◄ İYİ"
        else:
            marker = "  ◄ KÖTÜ"
        print(f"  {label:<26} | {bval:>{14}{fmt}}  | {oval:>{14}{fmt}}  | {delta:>9}{marker}")

    _row("Sinyal sayısı",   r_base["trade_count"], r_sc["trade_count"], fmt="d",   higher_is_better=False)
    _row("Kazanma oranı %", r_base["win_rate"],    r_sc["win_rate"],    higher_is_better=True)
    _row("Toplam getiri %", r_base["total_return"], r_sc["total_return"], higher_is_better=True)
    _row("MaxDD %",         r_base["max_dd"],      r_sc["max_dd"],      higher_is_better=False)
    _row("Sharpe",          r_base["sharpe"],      r_sc["sharpe"],      fmt=".3f", higher_is_better=True)
    _row("Stop oranı %",    r_base["stop_rate"],   r_sc["stop_rate"],   higher_is_better=False)
    _row("Ort. gün",        r_base["avg_days"],    r_sc["avg_days"],    higher_is_better=False)
    print(f"  {line}")

    # ── Decision ───────────────────────────────────────────────────────────────
    dd_delta  = r_base["max_dd"] - r_sc["max_dd"]    # positive = MaxDD improved (less negative)
    ret_ok    = r_sc["total_return"] > 0
    wr_delta  = r_sc["win_rate"] - r_base["win_rate"]
    sh_delta  = r_sc["sharpe"]  - r_base["sharpe"]

    print(f"\n  KARAR:")
    print(f"  MaxDD Δ       : {dd_delta:>+.2f}pp  (eşik: +{DD_THRESHOLD:.1f}pp)")
    print(f"  Getiri        : {r_sc['total_return']:>+.1f}%  (pozitif olmalı: {'✓' if ret_ok else '✗'})")
    print(f"  Kazanma Δ     : {wr_delta:>+.1f}pp")
    print(f"  Sharpe Δ      : {sh_delta:>+.3f}")

    if dd_delta >= DD_THRESHOLD and ret_ok:
        print(f"\n  ✓ FİLTRE KABUL — canlı sistemde aktif")
        print(f"    MaxDD +{dd_delta:.2f}pp iyileşme eşiği karşıladı, getiri pozitif")
        print(f"    settings.small_cap_atr_adjustment = {SC_ADJ} aktif kalıyor")
    else:
        reasons = []
        if dd_delta < DD_THRESHOLD:
            reasons.append(f"MaxDD iyileşmesi yetersiz ({dd_delta:+.2f}pp < +{DD_THRESHOLD:.1f}pp)")
        if not ret_ok:
            reasons.append(f"Getiri negatif ({r_sc['total_return']:+.1f}%)")
        print(f"\n  ✗ FİLTRE REDDEDİLDİ — {'; '.join(reasons)}")
        print(f"    Öneri: settings.small_cap_atr_adjustment = 0.0 ile devre dışı bırak")

    print(f"\n{sep}\n")


def run_faz2_final_combined(universe: str = UNIVERSE) -> None:
    """
    Final Faz 2 combined backtest with all active filters:
      ✓ Per-type min_score (SQUEEZE≥8.0, GOLDEN_CROSS≥6.5)
      ✓ XU100 inflation filter (passive — zero-cost when drift absent)
      ✓ Regime filter (passive — BULL bump=0 in current market)
      ✓ Small cap protection (if settings.small_cap_atr_adjustment > 0)

    Reports vs both reference baselines:
      Faz 1 reference : +50.0%, 41.6% win, -11.2% MaxDD, Sharpe 0.15
      Faz 2 baseline  : +65.7%, 42.5% win,  -8.0% MaxDD, Sharpe 0.190
    """
    sep  = "=" * 72
    line = "-" * 72
    PARTIAL_PCT = 2.0   # Variation B

    FAZ1_REF = {"total_return": 50.0, "win_rate": 41.6, "max_dd": -11.2, "sharpe": 0.15,  "trade_count": 1165}
    FAZ2_REF = {"total_return": 65.7, "win_rate": 42.5, "max_dd":  -8.0, "sharpe": 0.190, "trade_count":  884}

    SC_ADJ = settings.small_cap_atr_adjustment
    use_sc = SC_ADJ > 0

    print(f"\n{sep}")
    print(f"  FAZ 2 KAPANIŞ — TÜM AKTİF FİLTRELER — {universe}")
    print(f"  Per-type overrides : SQUEEZE≥8.0, GOLDEN_CROSS≥6.5")
    print(f"  XU100 drift filter : pasif (filtre kodda var, eşiği geçemedi)")
    print(f"  Rejim filtresi     : pasif (BULL rejimi, bump=0)")
    print(f"  Small cap koruma   : {'aktif (adj=' + str(SC_ADJ) + ')' if use_sc else 'pasif (adj=0.0)'}")
    print(sep)

    # ── Collect signals ────────────────────────────────────────────────────────
    if use_sc:
        print("\n  Sinyaller toplanıyor (small cap korumalı)...", flush=True)
        _, sc_raw, _ = _collect_raw_signals_and_small_cap(universe)
        raw_signals  = sc_raw
    else:
        print("\n  Sinyaller toplanıyor...", flush=True)
        raw_signals = _collect_raw_signals(universe)

    if not raw_signals:
        print("  ⚠ Sinyal bulunamadı.\n")
        return

    # ── Simulate ───────────────────────────────────────────────────────────────
    # use_signal_stop when small cap is active — signals carry the adjusted stop_loss
    print("  Simüle ediliyor...", flush=True)
    r = _simulate_variation(raw_signals, PARTIAL_PCT, min_score=MIN_SCORE, type_overrides=True, use_signal_stop=use_sc)

    # ── Results ────────────────────────────────────────────────────────────────
    print(f"\n  {line}")
    print(f"  {'Metrik':<26} | {'Faz 1 Ref':>12} | {'Faz 2 Ref':>12} | {'Faz 2 Final':>12}")
    print(f"  {line}")

    def _frow(label, f1v, f2v, fv, fmt=".1f", higher_is_better=True):
        d1 = fv - f1v
        d2 = fv - f2v
        def _m(d): return " ◄+" if (d > 0.01) == higher_is_better else (" ◄-" if abs(d) > 0.01 else "")
        print(
            f"  {label:<26} | {f1v:>{12}{fmt}} | {f2v:>{12}{fmt}} | {fv:>{12}{fmt}}"
            f"   Δ vs Faz1: {d1:>+.2f}{_m(d1)}   Δ vs Faz2: {d2:>+.2f}{_m(d2)}"
        )

    _frow("Sinyal sayısı",   FAZ1_REF["trade_count"],  FAZ2_REF["trade_count"],  r["trade_count"],  fmt="d", higher_is_better=False)
    _frow("Kazanma oranı %", FAZ1_REF["win_rate"],     FAZ2_REF["win_rate"],     r["win_rate"])
    _frow("Toplam getiri %", FAZ1_REF["total_return"], FAZ2_REF["total_return"], r["total_return"])
    _frow("MaxDD %",         FAZ1_REF["max_dd"],       FAZ2_REF["max_dd"],       r["max_dd"],       higher_is_better=False)
    _frow("Sharpe",          FAZ1_REF["sharpe"],       FAZ2_REF["sharpe"],       r["sharpe"],       fmt=".3f")

    print(f"  {line}")
    print(f"\n  Faz 2 kapanış referans değerleri:")
    print(f"    Return  : {r['total_return']:>+.1f}%")
    print(f"    Win rate: %{r['win_rate']:.1f}")
    print(f"    MaxDD   : {r['max_dd']:.1f}%")
    print(f"    Sharpe  : {r['sharpe']:.3f}")
    print(f"    Sinyaller: {r['trade_count']}")
    print(f"\n{sep}\n")


def _fetch_xu100_regime_series(period: str = FETCH_PERIOD) -> "pd.Series | None":
    """
    Fetch XU100.IS and return a date-indexed Series of regime strings.
    Requires EMA20 + EMA50 (computed via calculate_all).
    """
    try:
        from core.indicators import calculate_all as _calc_all
        from core.regime import detect_regime_series
        data = _provider.get_ohlcv("XU100.IS", "1d", "6mo")
        if data is None or data.is_empty or len(data.df) < 50:
            logger.warning("XU100.IS veri yetersiz (rejim serisi)")
            return None
        df = _calc_all(data.df)
        series = detect_regime_series(df)
        if series.empty:
            return None
        logger.info("XU100 rejim serisi: %d nokta", len(series))
        return series
    except Exception as exc:
        logger.warning("XU100 rejim serisi alınamadı: %s", exc)
        return None


def _tag_signals_with_regime(
    raw_signals: list[tuple],
    regime_series: "pd.Series",
) -> list[tuple]:
    """
    Add a regime label to each raw signal tuple by matching signal_date to
    the XU100 regime_series index.

    Returns list of (sig, df_fwd, entry, regime) tuples.
    """
    import datetime
    result: list[tuple] = []
    regime_index = regime_series.index

    for sig, df_fwd, entry in raw_signals:
        # Parse signal date (format: "YYYY-MM-DD" or similar)
        regime = "NEUTRAL"
        try:
            sig_date_str = sig.signal_date[:10] if sig.signal_date else ""
            if sig_date_str:
                sig_date = pd.Timestamp(sig_date_str)
                # Use the closest prior date in regime_series
                prior = regime_index[regime_index <= sig_date]
                if len(prior) > 0:
                    regime = str(regime_series[prior[-1]])
        except Exception:
            pass
        result.append((sig, df_fwd, entry, regime))
    return result


def _simulate_variation_regime(
    tagged_signals: list[tuple],
    partial_min_pct: float,
    min_score: float = MIN_SCORE,
) -> dict:
    """
    Like _simulate_variation(type_overrides=True) but applies per-type AND regime bumps.

    tagged_signals: list of (sig, df_fwd, entry, regime)
    Regime bumps from settings:
      BULL    → +0.0
      NEUTRAL → +regime_neutral_bump
      BEAR    → +regime_bear_bump
    """
    from config.settings import settings as _s
    _bump_map = {
        "BULL":    0.0,
        "NEUTRAL": _s.regime_neutral_bump,
        "BEAR":    _s.regime_bear_bump,
    }
    trades: list[dict] = []

    for sig, df_fwd, entry, regime in tagged_signals:
        bump          = _bump_map.get(regime, 0.0)
        base_min      = _per_type_min_score(sig.signal_type, min_score)
        effective_min = base_min + bump

        if sig.final_score < effective_min:
            continue
        if sig.signal_type not in _OPT_ALL:
            continue

        atr = float(sig.atr) if sig.atr else 0.0
        if atr > 0:
            stop = entry - ATR_STOP_MULTIPLIER   * atr
            t1   = entry + ATR_TARGET1_MULTIPLIER * atr
            t2   = entry + ATR_TARGET2_MULTIPLIER * atr
        else:
            stop = entry * 0.96
            t1   = entry * 1.05
            t2   = entry * 1.10

        risk   = entry - stop
        reward = t1 - entry
        if risk <= 0 or reward / risk < SIM_MIN_RR:
            continue

        sim = _simulate_swing_trade_atr(
            df_fwd, entry, stop, t1, t2,
            atr=atr,
            partial_min_pct=partial_min_pct,
        )
        trades.append({
            "date":        sig.signal_date,
            "signal_type": sig.signal_type,
            "regime":      regime,
            "pct_return":  sim["pct"],
            "outcome":     sim["outcome"],
            "days_held":   sim["days"],
            "stop_hit":    sim["stop_hit"],
            "t1_hit":      sim["t1_hit"],
        })

    pnl       = _simulate_swing_equity_pnl(trades)
    # Corrected win rate: blended P&L > 0 (not outcome=="win" which requires blended > 1%)
    wins      = sum(1 for t in trades if t["pct_return"] > 0)
    wr        = wins / len(trades) * 100 if trades else 0.0
    stops     = sum(1 for t in trades if t["stop_hit"])
    stop_rate = stops / len(trades) * 100 if trades else 0.0
    avg_days  = sum(t["days_held"] for t in trades) / len(trades) if trades else 0.0
    return {
        "total_return": pnl["tot_ret"],
        "max_dd":       pnl["max_dd"],
        "sharpe":       pnl["sharpe"],
        "capital":      pnl["capital"],
        "trade_count":  len(trades),
        "win_rate":     round(wr, 1),
        "stop_rate":    round(stop_rate, 1),
        "avg_days":     round(avg_days, 1),
        "trades":       trades,
    }


def run_regime_filter_comparison(universe: str = UNIVERSE) -> None:
    """
    Test the XU100 market-regime threshold bump filter.

    Compares Variation-B simulation (baseline with per-type overrides) against
    a regime-adjusted version where thresholds are bumped:
      BULL    → no change
      NEUTRAL → +0.5 to each threshold
      BEAR    → +1.5 to each threshold

    Decision rule: keep filter if Sharpe improves >= 0.02.

    Outputs:
      - Regime distribution in collected signals (% of BULL/NEUTRAL/BEAR days)
      - Per-regime signal count and win rate
      - P&L metrics side-by-side
      - Pass/fail decision
    """
    sep  = "=" * 72
    line = "-" * 72
    PARTIAL_PCT        = 2.0   # Variation B
    DECISION_THRESHOLD = 0.02  # Sharpe improvement required

    print(f"\n{sep}")
    print(f"  XU100 PİYASA REJİMİ FİLTRESİ TEST — Variation B — {universe}")
    print(f"  BULL: eşik değişmez | NEUTRAL: +0.5 | BEAR: +1.5")
    print(f"  Karar kriteri: Sharpe >= +{DECISION_THRESHOLD:.2f} iyileşme")
    print(sep)

    # ── Collect signals ───────────────────────────────────────────────────────
    print("\n  Ham sinyaller toplanıyor...", flush=True)
    raw_signals = _collect_raw_signals(universe)

    if not raw_signals:
        print("  ⚠ Sinyal bulunamadı — analiz iptal.\n")
        return

    # ── Fetch regime series ───────────────────────────────────────────────────
    print("  XU100 rejim serisi çekiliyor...", flush=True)
    regime_series = _fetch_xu100_regime_series()
    if regime_series is None:
        print("  ⚠ XU100 rejim serisi alınamadı — analiz iptal.\n")
        return

    # ── Tag signals with regime ───────────────────────────────────────────────
    tagged = _tag_signals_with_regime(raw_signals, regime_series)

    # ── Regime distribution across trading days (series-level) ────────────────
    regime_counts = regime_series.value_counts()
    total_days    = len(regime_series)
    print(f"\n  Backtest dönemindeki rejim dağılımı ({total_days} gün):")
    for r in ["BULL", "NEUTRAL", "BEAR"]:
        cnt = int(regime_counts.get(r, 0))
        pct = cnt / total_days * 100 if total_days else 0.0
        print(f"    {r:<8}: {cnt:>3} gün  (%{pct:.0f})")

    # ── Per-regime signal stats from collected signals ────────────────────────
    print(f"\n  Sinyal havuzu rejim dağılımı ({len(tagged)} sinyal):")
    from collections import defaultdict as _dd
    reg_sig_stats: dict[str, dict] = {r: {"count": 0, "wins": 0} for r in ["BULL", "NEUTRAL", "BEAR"]}
    PARTIAL_PCT_CWR = 2.0
    for sig, df_fwd, entry, regime in tagged:
        if sig.final_score < MIN_SCORE or sig.signal_type not in _OPT_ALL:
            continue
        base_min = _per_type_min_score(sig.signal_type, MIN_SCORE)
        if sig.final_score < base_min:
            continue
        r = regime if regime in reg_sig_stats else "NEUTRAL"
        atr = float(sig.atr) if sig.atr else 0.0
        if atr > 0:
            stop = entry - ATR_STOP_MULTIPLIER * atr
            t1   = entry + ATR_TARGET1_MULTIPLIER * atr
            t2   = entry + ATR_TARGET2_MULTIPLIER * atr
        else:
            stop = entry * 0.96; t1 = entry * 1.05; t2 = entry * 1.10
        if (entry - stop) <= 0 or (t1 - entry) / (entry - stop) < SIM_MIN_RR:
            continue
        sim = _simulate_swing_trade_atr(df_fwd, entry, stop, t1, t2, atr=atr, partial_min_pct=PARTIAL_PCT_CWR)
        reg_sig_stats[r]["count"] += 1
        if sim["pct"] > 0:
            reg_sig_stats[r]["wins"] += 1

    for r in ["BULL", "NEUTRAL", "BEAR"]:
        cnt = reg_sig_stats[r]["count"]
        wr  = reg_sig_stats[r]["wins"] / cnt * 100 if cnt else 0.0
        print(f"    {r:<8}: {cnt:>3} sinyal  kazanma %{wr:.1f}")

    # ── Simulate both ─────────────────────────────────────────────────────────
    print(f"\n  Baseline simüle ediliyor (per-type overrides, rejim yok)...", flush=True)
    r_base = _simulate_variation(raw_signals, PARTIAL_PCT, min_score=MIN_SCORE, type_overrides=True)

    print(f"  Rejim-filtreli simüle ediliyor...", flush=True)
    r_regime = _simulate_variation_regime(tagged, PARTIAL_PCT, min_score=MIN_SCORE)

    # ── Corrected win rate helper ─────────────────────────────────────────────
    cwr_base  = r_base["win_rate"]
    cwr_regime = r_regime["win_rate"]

    # ── Metrics table ─────────────────────────────────────────────────────────
    print(f"\n  {line}")
    print(f"  {'Metrik':<26} | {'Baseline':>14}  | {'Rejim-filtreli':>14}  | {'Δ':>9}")
    print(f"  {line}")

    def _row(label, bval, oval, fmt=".1f", higher_is_better=True):
        raw_delta = oval - bval
        delta     = f"{raw_delta:+{fmt}}"
        if abs(raw_delta) < 0.01:
            marker = ""
        elif (raw_delta > 0) == higher_is_better:
            marker = "  ◄ İYİ"
        else:
            marker = "  ◄ KÖTÜ"
        print(f"  {label:<26} | {bval:>{14}{fmt}}  | {oval:>{14}{fmt}}  | {delta:>9}{marker}")

    _row("Sinyal sayısı",   r_base["trade_count"], r_regime["trade_count"], fmt="d",  higher_is_better=False)
    _row("Kazanma oranı %", cwr_base,  cwr_regime,                fmt=".1f", higher_is_better=True)
    _row("Toplam getiri %", r_base["total_return"], r_regime["total_return"], higher_is_better=True)
    _row("MaxDD %",         r_base["max_dd"],       r_regime["max_dd"],       higher_is_better=False)
    _row("Sharpe",          r_base["sharpe"],       r_regime["sharpe"],       fmt=".3f", higher_is_better=True)
    _row("Stop oranı %",    r_base["stop_rate"],    r_regime["stop_rate"],    higher_is_better=False)
    _row("Ort. gün",        r_base["avg_days"],     r_regime["avg_days"],     higher_is_better=False)

    print(f"  {line}")

    # ── Per-regime trade breakdown (regime version) ───────────────────────────
    print(f"\n  Rejim filtreli işlem dağılımı:")
    trades_regime = r_regime.get("trades", [])
    for r in ["BULL", "NEUTRAL", "BEAR"]:
        r_trades = [t for t in trades_regime if t.get("regime") == r]
        if not r_trades:
            print(f"    {r:<8}: — (filtreden çıktı)")
            continue
        r_wins = sum(1 for t in r_trades if t["pct_return"] > 0)
        r_wr   = r_wins / len(r_trades) * 100
        r_ret  = sum(t["pct_return"] for t in r_trades) / len(r_trades)
        print(f"    {r:<8}: {len(r_trades):>3} işlem  %{r_wr:.1f} kazanma  ort.getiri {r_ret:+.2f}%")

    # ── Decision ──────────────────────────────────────────────────────────────
    sharpe_delta = r_regime["sharpe"] - r_base["sharpe"]
    wr_delta     = cwr_regime - cwr_base
    ret_delta    = r_regime["total_return"] - r_base["total_return"]

    print(f"\n  KARAR:")
    print(f"  Sharpe Δ      : {sharpe_delta:>+.3f}  (eşik: +{DECISION_THRESHOLD:.2f})")
    print(f"  Kazanma Δ     : {wr_delta:>+.1f}pp")
    print(f"  Getiri Δ      : {ret_delta:>+.1f}pp")
    print(f"  MaxDD Δ       : {r_regime['max_dd'] - r_base['max_dd']:>+.1f}pp")

    if sharpe_delta >= DECISION_THRESHOLD:
        print(f"\n  ✓ FİLTRE KABUL — canlı sistemde aktif edildi")
        print(f"    Sharpe +{sharpe_delta:.3f} iyileşme eşiği karşıladı")
    else:
        print(f"\n  ✗ FİLTRE REDDEDİLDİ — Sharpe iyileşmesi yetersiz ({sharpe_delta:+.3f} < +{DECISION_THRESHOLD:.2f})")
        print(f"    Öneri: Mevcut baseline'ı koru")
        print(f"    Baseline: +{r_base['total_return']:.1f}% getiri | %{cwr_base:.1f} kazanma | {r_base['max_dd']:.1f}% MaxDD | Sharpe {r_base['sharpe']:.3f}")

    print(f"\n{sep}\n")


def run_variation_comparison(universe: str = UNIVERSE) -> None:
    """
    Collect signals once, then test all 3 partial-exit variations:
      A — close 50% on day 3 if ANY profit  (partial_min_pct=0.0)
      B — close 50% on day 3 if profit >2%  (partial_min_pct=2.0)
      C — no partial exit, trailing only    (partial_min_pct=999.0)
    """
    sep = "=" * 70

    print(f"\n{sep}")
    print(f"  HYBRID EXIT VARİASYON KARŞILAŞTIRMASI — {universe}")
    print(f"  (Veriler bir kez toplanır, 3 simülasyon çalışır)")
    print(sep)

    raw_signals = _collect_raw_signals(universe)

    VARIATIONS = [
        ("A — Gün-3 kısmi (herhangi kâr)",  0.0),
        ("B — Gün-3 kısmi (>%2 kâr)",       2.0),
        ("C — Kısmi çıkış yok (trailing)",  999.0),
    ]

    results = []
    for label, pmin in VARIATIONS:
        print(f"\n  Simüle ediliyor: {label} ...", flush=True)
        r = _simulate_variation(raw_signals, pmin)
        results.append((label, pmin, r))
        print(f"    Getiri: %{r['total_return']:+.1f}  Kazanma: %{r['win_rate']:.0f}  MaxDD: %{r['max_dd']:.1f}  Sharpe: {r['sharpe']:+.2f}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print(f"  ÖZET KARŞILAŞTIRMA")
    print(sep)
    hdr = f"  {'Varyasyon':<38} | {'Getiri%':>8} | {'Kazanma%':>9} | {'MaxDD%':>7} | {'Sharpe':>7} | {'Stop%':>6} | {'İşlem':>6}"
    print(hdr)
    print(f"  {'-'*84}")
    for label, _, r in results:
        print(
            f"  {label:<38} | {r['total_return']:>+7.1f}% | "
            f"{r['win_rate']:>8.0f}% | {r['max_dd']:>6.1f}% | "
            f"{r['sharpe']:>+6.2f}  | {r['stop_rate']:>5.0f}% | {r['trade_count']:>6}"
        )
    print(f"  {'-'*84}")

    # Highlight best on each metric
    best_ret = max(results, key=lambda x: x[2]["total_return"])
    best_wr  = max(results, key=lambda x: x[2]["win_rate"])
    best_dd  = max(results, key=lambda x: x[2]["max_dd"])  # least negative = max
    print(f"\n  En yüksek getiri  : {best_ret[0]} (%{best_ret[2]['total_return']:+.1f})")
    print(f"  En yüksek kazanma : {best_wr[0]}  (%{best_wr[2]['win_rate']:.0f})")
    print(f"  En düşük drawdown : {best_dd[0]} (%{best_dd[2]['max_dd']:.1f})")

    # Goal check: win_rate > 30% AND total_return > 40%
    print(f"\n  Hedef: Kazanma > %%30 VE Getiri > %%40")
    print(f"  {'-'*50}")
    for label, _, r in results:
        ok_wr  = r["win_rate"]  > 30.0
        ok_ret = r["total_return"] > 40.0
        status = "HEDEF KARŞILANDI" if ok_wr and ok_ret else (
            "Kazanma eksik" if not ok_wr else "Getiri eksik"
        )
        print(f"  {label:<38} → {status}")
    print(f"\n{sep}\n")


def run_score_threshold_test(universe: str = UNIVERSE) -> None:
    """
    Collect signals once, print score distribution histogram, then
    test Variation B exit logic (partial_min_pct=2.0) at score thresholds
    5.0, 6.0, 7.0, 8.0.
    Flags any threshold with <30 signals as statistically insufficient.
    """
    sep = "=" * 70
    THRESHOLDS    = [5.0, 6.0, 7.0, 8.0]
    PARTIAL_PCT   = 2.0   # Variation B
    MIN_SIGNALS   = 30

    print(f"\n{sep}")
    print(f"  SKOR EŞİĞİ TESTİ — Variation B (Gün-3 kısmi >%2) — {universe}")
    print(f"  (Veriler bir kez toplanır, {len(THRESHOLDS)} simülasyon çalışır)")
    print(sep)

    raw_signals = _collect_raw_signals(universe)

    # ── Score distribution histogram ─────────────────────────────────────────
    HIST_BUCKETS = [
        ("5.0–5.5",  5.0, 5.5),
        ("5.5–6.0",  5.5, 6.0),
        ("6.0–6.5",  6.0, 6.5),
        ("6.5–7.0",  6.5, 7.0),
        ("7.0–7.5",  7.0, 7.5),
        ("7.5–8.0",  7.5, 8.0),
        ("8.0+",     8.0, 99.0),
    ]

    # Count only signals that pass signal-type filter (same as _simulate_variation)
    scores = [
        sig.final_score
        for sig, _, _ in raw_signals
        if sig.signal_type in _OPT_ALL
    ]

    print(f"\n  SKOR DAĞILIMI (toplam sinyal: {len(scores)})")
    print(f"  {'Aralık':<12} | {'Sayı':>5} | {'Bar'}")
    print(f"  {'-'*50}")
    max_count = max((sum(1 for s in scores if lo <= s < hi) for _, lo, hi in HIST_BUCKETS), default=1)
    for label, lo, hi in HIST_BUCKETS:
        n   = sum(1 for s in scores if lo <= s < hi)
        bar = "█" * int(n / max(max_count, 1) * 30)
        print(f"  {label:<12} | {n:>5} | {bar}")
    print()

    # ── Threshold simulations ─────────────────────────────────────────────────
    results = []
    for thr in THRESHOLDS:
        sig_count = sum(1 for s in scores if s >= thr)
        print(f"  Simüle ediliyor: skor >= {thr:.1f}  ({sig_count} sinyal)...", flush=True)
        r = _simulate_variation(raw_signals, PARTIAL_PCT, min_score=thr)
        results.append((thr, sig_count, r))

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print(f"  SKOR EŞİĞİ KARŞILAŞTIRMASI (Variation B)")
    print(sep)
    hdr = (
        f"  {'Eşik':>6} | {'Sinyal':>6} | {'Getiri%':>8} | {'Kazanma%':>9} | "
        f"{'MaxDD%':>7} | {'Sharpe':>7} | {'OrtGün':>7} | {'Not'}"
    )
    print(hdr)
    print(f"  {'-'*80}")
    for thr, sig_count, r in results:
        flag = "  ⚠ < 30 sinyal" if sig_count < MIN_SIGNALS else ""
        print(
            f"  {thr:>6.1f} | {sig_count:>6} | {r['total_return']:>+7.1f}% | "
            f"{r['win_rate']:>8.0f}% | {r['max_dd']:>6.1f}% | "
            f"{r['sharpe']:>+6.2f}  | {r['avg_days']:>6.1f}d |{flag}"
        )
    print(f"  {'-'*80}")

    # Best per metric (only among thresholds with >= MIN_SIGNALS)
    valid = [(thr, sc, r) for thr, sc, r in results if sc >= MIN_SIGNALS]
    if valid:
        best_ret = max(valid, key=lambda x: x[2]["total_return"])
        best_wr  = max(valid, key=lambda x: x[2]["win_rate"])
        best_dd  = max(valid, key=lambda x: x[2]["max_dd"])
        print(f"\n  (Yalnızca istatistiksel olarak geçerli eşikler — >= {MIN_SIGNALS} sinyal)")
        print(f"  En yüksek getiri  : skor >= {best_ret[0]:.1f} (%{best_ret[2]['total_return']:+.1f})")
        print(f"  En yüksek kazanma : skor >= {best_wr[0]:.1f}  (%{best_wr[2]['win_rate']:.0f})")
        print(f"  En düşük drawdown : skor >= {best_dd[0]:.1f} (%{best_dd[2]['max_dd']:.1f})")
    else:
        print(f"\n  Tüm eşikler < {MIN_SIGNALS} sinyal — hiçbiri istatistiksel olarak geçerli değil.")

    print(f"\n{sep}\n")


def run_winrate_analysis(universe: str = UNIVERSE) -> None:
    """
    Deep win-rate analysis in 5 sections.

    Collects signals once (min_score=5.0), simulates with Variation B
    (partial_min_pct=2.0) at min_score=7.0, then prints:
      1. Measurement fix   — corrected win rate vs raw outcome=="win"
      2. Signal breakdown  — by signal type (sorted by expected value)
      3. Score bands       — 7.0-7.5 / 7.5-8.0 / 8.0-8.5 / 8.5+
      4. Time breakdown    — day of week + month
      5. Loser analysis    — stop hit % vs day-5 timeout % vs other
    """
    from datetime import datetime

    PARTIAL_PCT = 2.0
    MIN_SCORE   = 7.0
    sep  = "=" * 70
    line = "-" * 70

    print(f"\n{sep}")
    print(f"  WIN RATE ANALİZİ — Variation B (>%2 kısmi) | min_score={MIN_SCORE}")
    print(f"  Evren: {universe}")
    print(sep)

    raw_signals = _collect_raw_signals(universe)

    # ── Build rich per-trade list ─────────────────────────────────────────────
    trades: list[dict] = []

    for sig, df_fwd, entry in raw_signals:
        if sig.final_score < MIN_SCORE:
            continue
        if sig.signal_type not in _OPT_ALL:
            continue

        atr = float(sig.atr) if sig.atr else 0.0
        if atr > 0:
            stop = entry - ATR_STOP_MULTIPLIER   * atr
            t1   = entry + ATR_TARGET1_MULTIPLIER * atr
            t2   = entry + ATR_TARGET2_MULTIPLIER * atr
        else:
            stop = entry * 0.96
            t1   = entry * 1.05
            t2   = entry * 1.10

        risk   = entry - stop
        reward = t1 - entry
        if risk <= 0 or reward / risk < SIM_MIN_RR:
            continue

        sim = _simulate_swing_trade_atr(
            df_fwd, entry, stop, t1, t2,
            atr=atr,
            partial_min_pct=PARTIAL_PCT,
        )

        # Parse signal date for day-of-week and month
        date_str = sig.signal_date or ""
        try:
            dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
            dow   = dt.strftime("%A")      # Monday … Sunday
            month = dt.strftime("%Y-%m")   # 2024-03
        except Exception:
            dow   = "Unknown"
            month = "Unknown"

        trades.append({
            "signal_type":   sig.signal_type,
            "final_score":   sig.final_score,
            "pct":           sim["pct"],          # blended P&L — correct metric
            "outcome":       sim["outcome"],       # raw: win/loss/neutral/partial_win
            "corrected_win": sim["pct"] > 0,      # TRUE win: blended P&L positive
            "stop_hit":      sim["stop_hit"],
            "days_held":     sim["days"],
            "exit_state":    sim["exit_state"],
            "dow":           dow,
            "month":         month,
        })

    total = len(trades)
    if total == 0:
        print("\n  Analiz için yeterli sinyal bulunamadı.\n")
        return

    # ═══════════════════════════════════════════════════════════════════════════
    # SECTION 1 — Measurement Fix
    # ═══════════════════════════════════════════════════════════════════════════
    raw_wins     = sum(1 for t in trades if t["outcome"] == "win")
    corrected_w  = sum(1 for t in trades if t["corrected_win"])
    partial_wins = sum(1 for t in trades if t["outcome"] == "partial_win")
    neutral_cnt  = sum(1 for t in trades if t["outcome"] == "neutral")
    raw_losses   = sum(1 for t in trades if t["outcome"] == "loss")

    raw_wr = raw_wins / total * 100
    cor_wr = corrected_w / total * 100

    avg_pct       = sum(t["pct"] for t in trades) / total
    avg_pct_wins  = sum(t["pct"] for t in trades if t["corrected_win"]) / max(corrected_w, 1)
    avg_pct_loss  = sum(t["pct"] for t in trades if not t["corrected_win"]) / max(total - corrected_w, 1)

    print(f"\n{'─'*70}")
    print(f"  BÖLÜM 1 — ÖLÇÜM DÜZELTMESİ")
    print(f"{'─'*70}")
    print(f"  Toplam sinyal (min_score={MIN_SCORE}) : {total}")
    print()
    print(f"  {'Metrik':<40} | {'Değer':>10}")
    print(f"  {'-'*54}")
    print(f"  {'Ham kazanma (outcome==win)':<40} | {raw_wins:>5}  (%{raw_wr:.1f})")
    print(f"  {'Düzeltilmiş kazanma (pct>0)':<40} | {corrected_w:>5}  (%{cor_wr:.1f})")
    print(f"  {'Ölçüm artefaktı (fark)':<40} | {corrected_w - raw_wins:>+5}  (%{cor_wr - raw_wr:+.1f})")
    print()
    print(f"  Ham Outcome Dağılımı:")
    print(f"  {'outcome':<18} | {'Sayı':>6} | {'Oran':>7}")
    print(f"  {'-'*36}")
    for label, cnt in [
        ("win",         raw_wins),
        ("partial_win", partial_wins),
        ("neutral",     neutral_cnt),
        ("loss",        raw_losses),
    ]:
        print(f"  {label:<18} | {cnt:>6} | {cnt/total*100:>6.1f}%")
    print()
    print(f"  Ortalama blended P&L (tüm) : %{avg_pct:+.2f}")
    print(f"  Ortalama P&L (kazananlar)  : %{avg_pct_wins:+.2f}")
    print(f"  Ortalama P&L (kaybedenler) : %{avg_pct_loss:+.2f}")

    # ═══════════════════════════════════════════════════════════════════════════
    # SECTION 2 — Signal Type Breakdown
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*70}")
    print(f"  BÖLÜM 2 — SİNYAL TİPİ BAZINDA PERFORMANS")
    print(f"{'─'*70}")

    by_type: dict[str, list] = defaultdict(list)
    for t in trades:
        by_type[t["signal_type"]].append(t)

    type_rows = []
    for stype, ts in by_type.items():
        n       = len(ts)
        cw      = sum(1 for t in ts if t["corrected_win"])
        wr      = cw / n * 100
        avg_r   = sum(t["pct"] for t in ts) / n
        avg_d   = sum(t["days_held"] for t in ts) / n
        ev      = wr / 100 * avg_r   # expected value
        type_rows.append((stype, n, cw, wr, avg_r, avg_d, ev))

    type_rows.sort(key=lambda x: x[6], reverse=True)   # sort by EV

    print(f"\n  {'Sinyal Tipi':<22} | {'Sayı':>5} | {'Kaz%':>6} | {'OrtGetiri%':>10} | {'OrtGün':>6} | {'BeklDeğer':>9}")
    print(f"  {'-'*72}")
    for stype, n, cw, wr, avg_r, avg_d, ev in type_rows:
        print(
            f"  {stype:<22} | {n:>5} | {wr:>5.0f}% | "
            f"{avg_r:>+9.2f}% | {avg_d:>5.1f}d | {ev:>+8.3f}"
        )
    print(f"  {'-'*72}")

    # ═══════════════════════════════════════════════════════════════════════════
    # SECTION 3 — Score Band Breakdown
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*70}")
    print(f"  BÖLÜM 3 — SKOR BANDI BAZINDA PERFORMANS")
    print(f"{'─'*70}")

    SCORE_BANDS = [
        ("7.0–7.5",  7.0, 7.5),
        ("7.5–8.0",  7.5, 8.0),
        ("8.0–8.5",  8.0, 8.5),
        ("8.5+",     8.5, 99.0),
    ]

    print(f"\n  {'Band':<12} | {'Sayı':>5} | {'Kaz%':>6} | {'OrtGetiri%':>10} | {'OrtGün':>6} | {'BeklDeğer':>9}")
    print(f"  {'-'*58}")
    for label, lo, hi in SCORE_BANDS:
        band = [t for t in trades if lo <= t["final_score"] < hi]
        if not band:
            print(f"  {label:<12} | {'—':>5}")
            continue
        n     = len(band)
        cw    = sum(1 for t in band if t["corrected_win"])
        wr    = cw / n * 100
        avg_r = sum(t["pct"] for t in band) / n
        avg_d = sum(t["days_held"] for t in band) / n
        ev    = wr / 100 * avg_r
        print(
            f"  {label:<12} | {n:>5} | {wr:>5.0f}% | "
            f"{avg_r:>+9.2f}% | {avg_d:>5.1f}d | {ev:>+8.3f}"
        )
    print(f"  {'-'*58}")

    # ═══════════════════════════════════════════════════════════════════════════
    # SECTION 4 — Time Breakdown
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*70}")
    print(f"  BÖLÜM 4 — ZAMAN BAZINDA PERFORMANS")
    print(f"{'─'*70}")

    # Day of week
    DOW_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    by_dow: dict[str, list] = defaultdict(list)
    for t in trades:
        by_dow[t["dow"]].append(t)

    print(f"\n  Haftanın Günü:")
    print(f"  {'Gün':<12} | {'Sayı':>5} | {'Kaz%':>6} | {'OrtGetiri%':>10}")
    print(f"  {'-'*40}")
    for dow in DOW_ORDER:
        ts = by_dow.get(dow, [])
        if not ts:
            continue
        n     = len(ts)
        wr    = sum(1 for t in ts if t["corrected_win"]) / n * 100
        avg_r = sum(t["pct"] for t in ts) / n
        print(f"  {dow:<12} | {n:>5} | {wr:>5.0f}% | {avg_r:>+9.2f}%")
    print(f"  {'-'*40}")

    # Month
    by_month: dict[str, list] = defaultdict(list)
    for t in trades:
        by_month[t["month"]].append(t)

    print(f"\n  Ay Bazında:")
    print(f"  {'Ay':<10} | {'Sayı':>5} | {'Kaz%':>6} | {'OrtGetiri%':>10}")
    print(f"  {'-'*38}")
    for month in sorted(by_month.keys()):
        ts = by_month[month]
        n     = len(ts)
        wr    = sum(1 for t in ts if t["corrected_win"]) / n * 100
        avg_r = sum(t["pct"] for t in ts) / n
        try:
            yr, mn = month.split("-")
            label  = MONTH_TR.get(mn, mn) + " " + yr
        except ValueError:
            label = month
        print(f"  {label:<10} | {n:>5} | {wr:>5.0f}% | {avg_r:>+9.2f}%")
    print(f"  {'-'*38}")

    # ═══════════════════════════════════════════════════════════════════════════
    # SECTION 5 — Loser Analysis
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*70}")
    print(f"  BÖLÜM 5 — KAYBEDEN TRADE ANALİZİ")
    print(f"{'─'*70}")

    losers = [t for t in trades if not t["corrected_win"]]
    n_lose  = len(losers)

    if n_lose == 0:
        print("\n  Kaybeden trade yok!\n")
    else:
        stop_hit  = sum(1 for t in losers if t["stop_hit"])
        day5_tout = sum(1 for t in losers if not t["stop_hit"] and t["days_held"] >= SIM_MAX_HOLD)
        other     = n_lose - stop_hit - day5_tout

        stop_pct  = stop_hit  / n_lose * 100
        day5_pct  = day5_tout / n_lose * 100
        other_pct = other     / n_lose * 100

        # avg loss for each category
        avg_stop  = (sum(t["pct"] for t in losers if t["stop_hit"]) / stop_hit
                     if stop_hit else 0.0)
        avg_d5    = (sum(t["pct"] for t in losers if not t["stop_hit"] and t["days_held"] >= SIM_MAX_HOLD)
                     / day5_tout if day5_tout else 0.0)
        avg_oth   = (sum(t["pct"] for t in losers
                         if not t["stop_hit"] and t["days_held"] < SIM_MAX_HOLD)
                     / other if other else 0.0)

        print(f"\n  Toplam kaybeden: {n_lose}  (%{n_lose/total*100:.1f} tüm sinyallerin)")
        print()
        print(f"  {'Çıkış Nedeni':<28} | {'Sayı':>5} | {'Oran':>7} | {'OrtGetiri%':>10}")
        print(f"  {'-'*58}")
        print(f"  {'Stop tetiklendi':<28} | {stop_hit:>5} | {stop_pct:>6.1f}% | {avg_stop:>+9.2f}%")
        print(f"  {'Gün-5 timeout (hâlâ zarar)':<28} | {day5_tout:>5} | {day5_pct:>6.1f}% | {avg_d5:>+9.2f}%")
        print(f"  {'Diğer (erken çıkış)':<28} | {other:>5} | {other_pct:>6.1f}% | {avg_oth:>+9.2f}%")
        print(f"  {'-'*58}")

        # Days held distribution for losers
        print(f"\n  Kaybedenlerde Tutma Süresi Dağılımı:")
        print(f"  {'Gün':<6} | {'Sayı':>5} | {'Bar'}")
        print(f"  {'-'*36}")
        day_dist: dict[int, int] = defaultdict(int)
        for t in losers:
            day_dist[t["days_held"]] += 1
        max_d = max(day_dist.values(), default=1)
        for d in sorted(day_dist.keys()):
            bar = "█" * int(day_dist[d] / max(max_d, 1) * 20)
            print(f"  {d:<6} | {day_dist[d]:>5} | {bar}")

    print(f"\n{sep}\n")


def run_intraday_backtest(universe: str = INTRADAY_UNIVERSE) -> list[dict]:
    """Run walk-forward intraday backtest on 1H data."""
    import yfinance as yf

    tickers    = get_tickers(universe)
    total      = len(tickers)
    all_trades: list[dict] = []
    start      = time.time()

    print(f"\n{'=' * 60}")
    print(f"  INTRADAY BACKTEST (Son {INTRADAY_PERIOD}, 1H) — {universe}")
    print(f"  Min skor: {INTRADAY_MIN_SCORE} | Tutma: {INTRADAY_HOLD_BARS} bar")
    print(f"  Stop: {INTRADAY_STOP_MULT}×ATR | Hedef: {INTRADAY_TARGET_MULT}×ATR")
    print(f"{'=' * 60}\n")

    for idx, ticker in enumerate(tickers, 1):
        elapsed = time.time() - start
        print(f"  {ticker:<12} ({idx}/{total}) — tahmini kalan: {_eta(elapsed, idx - 1, total)}", flush=True)

        df_1h = _fetch_1h_df(ticker)
        if df_1h.empty or len(df_1h) < 60:
            print(f"    -> Yetersiz 1H veri, atlanıyor.")
            continue

        trades = _backtest_intraday_ticker(ticker, df_1h)
        all_trades.extend(trades)

        if idx < total:
            time.sleep(API_DELAY)

    elapsed = time.time() - start
    capital_final, max_dd = _simulate_intraday_equity(all_trades)
    _print_intraday_report(all_trades, elapsed, capital_final, max_dd)
    return all_trades


def _print_intraday_report(
    trades: list[dict],
    elapsed: float,
    capital_final: float,
    max_dd: float,
) -> None:
    sep  = "=" * 60
    line = "-" * 60

    total   = len(trades)
    wins    = [t for t in trades if t["outcome"] == "win"]
    losses  = [t for t in trades if t["outcome"] == "loss"]
    neutral = [t for t in trades if t["outcome"] == "neutral"]

    win_pct  = len(wins)    / total * 100 if total else 0
    loss_pct = len(losses)  / total * 100 if total else 0
    neu_pct  = len(neutral) / total * 100 if total else 0
    avg_ret  = sum(t["pct_return"] for t in trades) / total if total else 0
    tot_ret  = (capital_final - INTRADAY_CAPITAL) / INTRADAY_CAPITAL * 100

    print(f"\n{sep}")
    print(f"  INTRADAY BACKTEST (Son {INTRADAY_PERIOD}, 1H)")
    print(f"  Başlangıç: {INTRADAY_CAPITAL:,.0f} TL")
    print(sep)
    print(f"  Toplam sinyal     : {total}")
    print(f"  Kazanan (>hedef)  : {len(wins):>4}  (%{win_pct:.0f})")
    print(f"  Kaybeden (<stop)  : {len(losses):>4}  (%{loss_pct:.0f})")
    print(f"  Nötr              : {len(neutral):>4}  (%{neu_pct:.0f})")
    print(f"  Ortalama getiri   : %{avg_ret:+.2f}")
    print(f"  Max drawdown      : %{max_dd:.1f}")
    print(f"  Toplam getiri     : %{tot_ret:+.1f}  ({INTRADAY_CAPITAL:,.0f} → {capital_final:,.0f} TL)")
    print(f"  Tarama süresi     : {elapsed:.1f} sn")

    # Signal type breakdown
    by_type: dict[str, list] = defaultdict(list)
    for t in trades:
        by_type[t["signal_type"]].append(t)

    if by_type:
        print(f"\n  Sinyal tipi bazında:")
        print(f"  {line}")
        print(f"  {'Tip':<18} │ {'Sinyal':>7} │ {'Başarı':>6} │ Ort.Getiri%")
        print(f"  {line}")
        for stype in INTRADAY_SIGNAL_TYPES:
            ts = by_type.get(stype, [])
            if not ts:
                continue
            wr  = sum(1 for t in ts if t["outcome"] == "win") / len(ts) * 100
            avg = sum(t["pct_return"] for t in ts) / len(ts)
            print(f"  {stype:<18} │ {len(ts):>7} │ {wr:>5.0f}%  │ %{avg:+.2f}")
        print(f"  {line}")

    print(f"\n{sep}\n")


# ---------------------------------------------------------------------------
# Swing vs Intraday Comparison
# ---------------------------------------------------------------------------

def _extract_swing_metrics(trades: list[dict], days: float = 180) -> dict:
    total    = len(trades)
    wins     = sum(1 for t in trades if t["outcome"] == "win")
    avg_ret  = sum(t["pct_return"] for t in trades) / total if total else 0
    avg_hold = sum(t.get("days_held", HOLD_DAYS) for t in trades) / total if total else HOLD_DAYS

    sim = _simulate_swing_equity_pnl(trades)

    return {
        "total":     total,
        "win_pct":   wins / total * 100 if total else 0,
        "avg_ret":   avg_ret,
        "max_dd":    sim["max_dd"],
        "tot_ret":   sim["tot_ret"],
        "capital":   sim["capital"],
        "per_day":   total / days if days > 0 else 0,
        "avg_hold":  avg_hold,
        "hold_unit": "gün",
    }


def _extract_intraday_metrics(trades: list[dict], days: float = 60) -> dict:
    total    = len(trades)
    wins     = sum(1 for t in trades if t["outcome"] == "win")
    avg_ret  = sum(t["pct_return"] for t in trades) / total if total else 0
    avg_hold = sum(t.get("bars_held", INTRADAY_HOLD_BARS) for t in trades) / total if total else INTRADAY_HOLD_BARS
    capital, max_dd = _simulate_intraday_equity(trades)
    tot_ret = (capital - INTRADAY_CAPITAL) / INTRADAY_CAPITAL * 100
    return {
        "total":     total,
        "win_pct":   wins / total * 100 if total else 0,
        "avg_ret":   avg_ret,
        "max_dd":    max_dd,
        "tot_ret":   tot_ret,
        "capital":   capital,
        "per_day":   total / days if days > 0 else 0,
        "avg_hold":  avg_hold,
        "hold_unit": "saat",
    }


def _print_comparison_report(
    swing_metrics: dict,
    intraday_metrics: dict,
) -> None:
    sep  = "=" * 60
    line = "─" * 20 + "┼" + "─" * 10 + "┼" + "─" * 10

    print(f"\n{sep}")
    print(f"  SWING vs INTRADAY KARŞILAŞTIRMA")
    print(sep)
    print(f"  {'Metrik':<20}│ {'Swing':>9} │ {'Intraday':>9}")
    print(f"  {line}")

    s_hold = f"{swing_metrics['avg_hold']:.1f} {swing_metrics.get('hold_unit','gün')}"
    i_hold = f"{intraday_metrics['avg_hold']:.1f} {intraday_metrics.get('hold_unit','saat')}"

    rows = [
        ("Toplam sinyal",  f"{swing_metrics['total']}",         f"{intraday_metrics['total']}"),
        ("Kazanan %",      f"%{swing_metrics['win_pct']:.0f}",   f"%{intraday_metrics['win_pct']:.0f}"),
        ("Ortalama getiri",f"%{swing_metrics['avg_ret']:+.2f}",  f"%{intraday_metrics['avg_ret']:+.2f}"),
        ("Max drawdown",   f"%{swing_metrics['max_dd']:.1f}",    f"%{intraday_metrics['max_dd']:.1f}"),
        ("Toplam getiri",  f"%{swing_metrics['tot_ret']:+.1f}",  f"%{intraday_metrics['tot_ret']:+.1f}"),
        ("Sinyal/gün",     f"{swing_metrics['per_day']:.1f}",    f"{intraday_metrics['per_day']:.1f}"),
        ("Ort. tutma",     s_hold,                               i_hold),
    ]

    for label, sv, iv in rows:
        print(f"  {label:<20}│ {sv:>9} │ {iv:>9}")

    print(f"  {line}")
    print(sep)


def run_comparison(universe: str = INTRADAY_UNIVERSE) -> None:
    """Run both swing and intraday backtests then print a side-by-side comparison."""
    print("\n  [1/2] Swing backtest çalışıyor...")
    swing_trades = run_backtest(universe)

    print("\n  [2/2] Intraday backtest çalışıyor...")
    intraday_trades = run_intraday_backtest(universe)

    swing_m    = _extract_swing_metrics(swing_trades,    days=180)
    intraday_m = _extract_intraday_metrics(intraday_trades, days=60)
    _print_comparison_report(swing_m, intraday_m)


# ---------------------------------------------------------------------------
# Intraday Configuration Optimizer
# ---------------------------------------------------------------------------

INTRADAY_CONFIGS = [
    # (label,             stop_mult, target_mult, min_score, hold_bars)
    ("A — Mevcut",        0.8,       1.5,         5.0,       3),
    ("B — Geniş Stop",    1.2,       2.0,         5.0,       3),
    ("C — Yüksek Eşik",   0.8,       1.5,         6.0,       3),
    ("D — Uzun Tut",      1.0,       1.8,         5.5,       5),
]


def _backtest_intraday_ticker_cfg(
    ticker:      str,
    df_full:     pd.DataFrame,
    df_full_ind: pd.DataFrame,   # pre-computed indicators
    stop_mult:   float,
    target_mult: float,
    min_score:   float,
    hold_bars:   int,
) -> list[dict]:
    """Walk-forward backtest reusing pre-computed indicators (O(n) instead of O(n²)).

    df_full_ind must be the result of calculate_intraday_all(df_full).
    We slice the pre-computed df for signal detection, avoiding per-bar recomputation.
    """
    from strategies.intraday.config import IntradayConfig
    from strategies.intraday.scoring import calculate_intraday_score

    cfg    = IntradayConfig(
        atr_stop_multiplier=stop_mult,
        atr_target1_multiplier=target_mult,
    )
    trades = []
    n      = len(df_full)
    cutoff = n - hold_bars

    for i in range(50, cutoff):
        df_slice = df_full_ind.iloc[: i + 1]
        try:
            sig = calculate_intraday_score(df_slice, ticker, cfg)
        except Exception:
            continue

        if sig.score < min_score or sig.signal_type in {"BLACKLISTED", "NONE"}:
            continue

        entry_price = float(df_full["close"].iloc[i])
        atr         = float(sig.atr) if sig.atr > 0 else entry_price * 0.01
        stop        = entry_price - stop_mult   * atr
        target      = entry_price + target_mult * atr

        outcome    = "neutral"
        exit_price = float(df_full["close"].iloc[min(i + hold_bars, n - 1)])

        for j in range(i + 1, min(i + hold_bars + 1, n)):
            bar_high = float(df_full["high"].iloc[j])
            bar_low  = float(df_full["low"].iloc[j])
            if bar_low <= stop:
                outcome    = "loss"
                exit_price = stop
                break
            if bar_high >= target:
                outcome    = "win"
                exit_price = target
                break

        pct_return  = (exit_price - entry_price) / entry_price * 100
        signal_date = df_full.index[i]
        trades.append({
            "ticker":      ticker,
            "date":        signal_date.strftime("%Y-%m-%d %H:%M") if hasattr(signal_date, "strftime") else str(signal_date),
            "score":       round(sig.score, 2),
            "signal_type": sig.signal_type,
            "entry":       round(entry_price, 2),
            "exit":        round(exit_price, 2),
            "stop":        round(stop, 2),
            "target":      round(target, 2),
            "atr":         round(atr, 4),
            "pct_return":  round(pct_return, 2),
            "outcome":     outcome,
        })

    return trades


def _save_best_intraday_config(best: dict) -> None:
    """Write the winning intraday config back to config/settings.py (single source of truth)."""
    settings_path = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "config", "settings.py")
    )
    with open(settings_path, encoding="utf-8") as f:
        content = f.read()

    content = re.sub(
        r"(intraday_atr_stop_multiplier\s*:\s*float\s*=\s*)[\d.]+",
        rf"\g<1>{best['stop_mult']}",
        content,
        count=1,
    )
    content = re.sub(
        r"(intraday_atr_target1_multiplier\s*:\s*float\s*=\s*)[\d.]+",
        rf"\g<1>{best['target_mult']}",
        content,
        count=1,
    )
    content = re.sub(
        r"(intraday_watch_threshold\s*:\s*float\s*=\s*)[\d.]+",
        rf"\g<1>{best['min_score']}",
        content,
        count=1,
    )

    with open(settings_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"  Kaydedildi → config/settings.py")
    print(f"    intraday_atr_stop_multiplier    = {best['stop_mult']}")
    print(f"    intraday_atr_target1_multiplier = {best['target_mult']}")
    print(f"    intraday_watch_threshold        = {best['min_score']}")


def run_intraday_optimize(universe: str = INTRADAY_UNIVERSE) -> None:
    """Test INTRADAY_CONFIGS, print comparison table, save winner to config.py."""
    tickers = get_tickers(universe)
    total   = len(tickers)
    start   = time.time()

    print(f"\n{'=' * 70}")
    print(f"  INTRADAY KONFİGÜRASYON OPTİMİZASYONU — {universe}")
    print(f"  {len(INTRADAY_CONFIGS)} konfigürasyon × {total} hisse × {INTRADAY_PERIOD}")
    print(f"{'=' * 70}\n")

    # ── Phase 1: fetch all data once ─────────────────────────────────────────
    print("  [Aşama 1/2] Veri indiriliyor...\n")
    ticker_data: dict[str, pd.DataFrame] = {}
    for idx, ticker in enumerate(tickers, 1):
        elapsed = time.time() - start
        print(f"  {ticker:<12} ({idx}/{total}) — {_eta(elapsed, idx - 1, total)}", flush=True)
        df = _fetch_1h_df(ticker)
        if not df.empty and len(df) >= 60:
            ticker_data[ticker] = df
        if idx < total:
            time.sleep(API_DELAY)

    fetch_elapsed = time.time() - start
    print(f"\n  {len(ticker_data)}/{total} hisse hazır. ({fetch_elapsed:.1f}s)\n")

    # ── Phase 2a: pre-compute indicators once per ticker ─────────────────────
    from strategies.intraday.indicators import calculate_intraday_all

    print("  [Aşama 2/3] İndikatörler hesaplanıyor...\n", flush=True)
    ind_data: dict[str, pd.DataFrame] = {}
    for idx, (ticker, df_1h) in enumerate(ticker_data.items(), 1):
        print(f"  {ticker:<12} ({idx}/{len(ticker_data)})", flush=True)
        try:
            ind_data[ticker] = calculate_intraday_all(df_1h)
        except Exception as exc:
            logger.warning("İndikatör hatası %s: %s", ticker, exc)
    print(f"\n  İndikatörler hazır. ({time.time() - start:.1f}s)\n", flush=True)

    # ── Phase 2b: run each config on cached indicator data ────────────────────
    print("  [Aşama 3/3] Konfigürasyonlar test ediliyor...\n", flush=True)
    results = []
    for label, stop_mult, target_mult, min_score, hold_bars in INTRADAY_CONFIGS:
        cfg_start  = time.time()
        all_trades: list[dict] = []
        for ticker, df_1h in ticker_data.items():
            df_ind = ind_data.get(ticker)
            if df_ind is None:
                continue
            all_trades.extend(
                _backtest_intraday_ticker_cfg(
                    ticker, df_1h, df_ind, stop_mult, target_mult, min_score, hold_bars
                )
            )
        capital, max_dd = _simulate_intraday_equity(all_trades)
        t_total  = len(all_trades)
        wins     = sum(1 for t in all_trades if t["outcome"] == "win")
        losses   = sum(1 for t in all_trades if t["outcome"] == "loss")
        win_pct  = wins   / t_total * 100 if t_total else 0
        loss_pct = losses / t_total * 100 if t_total else 0
        tot_ret  = (capital - INTRADAY_CAPITAL) / INTRADAY_CAPITAL * 100
        # Calmar-like score to balance return vs drawdown
        calmar   = tot_ret / abs(max_dd) if max_dd < -0.1 else tot_ret

        cfg_elapsed = time.time() - cfg_start
        print(f"  {label:<22} → {t_total:>5} sinyal  ({cfg_elapsed:.1f}s)", flush=True)
        results.append({
            "label":       label,
            "stop_mult":   stop_mult,
            "target_mult": target_mult,
            "min_score":   min_score,
            "hold_bars":   hold_bars,
            "total":       t_total,
            "win_pct":     win_pct,
            "loss_pct":    loss_pct,
            "tot_ret":     tot_ret,
            "max_dd":      max_dd,
            "calmar":      calmar,
        })

    # ── Comparison table ──────────────────────────────────────────────────────
    best = max(results, key=lambda r: r["calmar"])

    sep  = "=" * 80
    line = "-" * 80
    print(f"\n{sep}")
    print(f"  KARŞILAŞTIRMA TABLOSU")
    print(sep)
    print(
        f"  {'Config':<22} │ {'Sinyal':>6} │ {'Kazanan%':>9} │"
        f" {'Kaybeden%':>10} │ {'Getiri%':>9} │ {'MaxDD%':>7}"
    )
    print(f"  {line}")
    for r in results:
        marker   = "  ◄ EN İYİ" if r["label"] == best["label"] else ""
        tot_str  = "%+" + f"{r['tot_ret']:.1f}"
        dd_str   = "%"  + f"{r['max_dd']:.1f}"
        win_str  = "%"  + str(round(r["win_pct"]))
        loss_str = "%"  + str(round(r["loss_pct"]))
        print(
            f"  {r['label']:<22} │ {r['total']:>6} │"
            f" {win_str:>9} │"
            f" {loss_str:>10} │"
            f" {tot_str:>9} │"
            f" {dd_str:>7}"
            f"{marker}"
        )
    print(f"  {line}")
    print(f"\n  KAZANAN: {best['label']}")
    print(
        f"  stop={best['stop_mult']}×ATR  "
        f"hedef={best['target_mult']}×ATR  "
        f"eşik={best['min_score']}  "
        f"hold={best['hold_bars']} bar  "
        f"(Calmar={best['calmar']:.2f})"
    )
    print(sep)

    # ── Save best to config.py ────────────────────────────────────────────────
    print()
    _save_best_intraday_config(best)
    print(f"\n  Toplam süre: {time.time() - start:.1f}s\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="BIST Backtester (MTF + Intraday)")
    parser.add_argument(
        "--mode",
        choices=[
            "swing", "intraday", "compare", "optimize", "intraday-optimize",
            "variation", "score-filter", "winrate", "per-type",
            "xu100", "regime", "small-cap", "final",
        ],
        default="swing",
        help=(
            "swing=win-rate backtest | intraday=1H backtest | "
            "compare=both | optimize=ATR grid | intraday-optimize=config optimizer | "
            "variation=partial-exit A/B/C comparison | score-filter=score threshold test | "
            "winrate=deep win-rate analysis (5 sections) | "
            "per-type=per-signal-type min_score override comparison | "
            "xu100=XU100 inflation filter | regime=XU100 market regime filter | "
            "small-cap=small cap spread protection test | "
            "final=Faz 2 closing combined backtest"
        ),
    )
    parser.add_argument("--universe", default=None, help="BIST30 | BIST100")
    args = parser.parse_args()
    if args.universe is None:
        args.universe = INTRADAY_UNIVERSE if args.mode in ("intraday", "intraday-optimize") else UNIVERSE

    if args.mode == "swing":
        run_backtest(args.universe)
    elif args.mode == "intraday":
        run_intraday_backtest(args.universe)
    elif args.mode == "compare":
        run_comparison(args.universe)
    elif args.mode == "optimize":
        run_optimization(args.universe)
    elif args.mode == "intraday-optimize":
        run_intraday_optimize(args.universe)
    elif args.mode == "variation":
        run_variation_comparison(args.universe)
    elif args.mode == "score-filter":
        run_score_threshold_test(args.universe)
    elif args.mode == "winrate":
        run_winrate_analysis(args.universe)
    elif args.mode == "per-type":
        run_per_type_threshold_comparison(args.universe)
    elif args.mode == "xu100":
        run_xu100_filter_comparison(args.universe)
    elif args.mode == "regime":
        run_regime_filter_comparison(args.universe)
    elif args.mode == "small-cap":
        run_small_cap_protection_test(args.universe)
    elif args.mode == "final":
        run_faz2_final_combined(args.universe)
