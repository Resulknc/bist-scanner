import logging
import sys
import time
from collections import defaultdict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import yfinance as yf

from config import (
    get_tickers,
    ATR_STOP_MULTIPLIER, ATR_TARGET1_MULTIPLIER, ATR_TARGET2_MULTIPLIER,
    SIM_MIN_RR,
    BLACKLIST, WHITELIST, DISABLED_SIGNAL_TYPES, DISABLED_PATTERNS,
    HIGH_CONFIDENCE_PATTERNS,
)
from core.indicators import calculate_all
from core.patterns import PatternDetector
from core.scoring import calculate_score
from core.models import SignalResult

logging.basicConfig(level="WARNING", format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

UNIVERSE       = "BIST100"   # "BIST30" or "BIST100"
FETCH_PERIOD   = "6mo"
MIN_SCORE      = 5.0
HOLD_DAYS      = 5
WIN_THRESHOLD  = 2.0         # % gain → win
LOSS_THRESHOLD = -2.0        # % loss → loss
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

# Shared detector instance (stateless — safe to reuse)
_DETECTOR = PatternDetector(
    disabled_patterns=DISABLED_PATTERNS,
    min_confidence=0.3,
)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _get_ohlcv(ticker: str, period: str = FETCH_PERIOD, interval: str = "1d") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval,
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def _run_signal(df_ind: pd.DataFrame, ticker: str) -> SignalResult:
    """Compute patterns + score for a single df slice."""
    ema20 = float(df_ind["EMA20"].iloc[-1]) if "EMA20" in df_ind.columns else None
    ema50 = float(df_ind["EMA50"].iloc[-1]) if "EMA50" in df_ind.columns else None
    patterns = _DETECTOR.detect_all(df_ind, ema20, ema50)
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
    )


def _pattern_display_names(signal: SignalResult) -> list[str]:
    """
    Expand pattern list to display names used in the backtest table.
    ENGULFING → BULLISH_ENGULFING / BEARISH_ENGULFING
    CHANNEL   → ASCENDING_CHANNEL / DESCENDING_CHANNEL
    """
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


# ---------------------------------------------------------------------------
# Core backtest logic
# ---------------------------------------------------------------------------

def _backtest_ticker(ticker: str, df_full: pd.DataFrame) -> list[dict]:
    trades = []
    dates  = df_full.index.tolist()
    cutoff = len(dates) - HOLD_DAYS

    for i in range(50, cutoff):
        df_cut = df_full.iloc[: i + 1]
        try:
            df_ind = calculate_all(df_cut)
            signal = _run_signal(df_ind, ticker)
        except Exception:
            continue

        if signal.score < MIN_SCORE:
            continue

        entry_price = float(df_full["Close"].iloc[i])
        exit_idx    = i + HOLD_DAYS
        if exit_idx >= len(dates):
            continue
        exit_price  = float(df_full["Close"].iloc[exit_idx])
        pct_return  = (exit_price - entry_price) / entry_price * 100

        if pct_return > WIN_THRESHOLD:
            outcome = "win"
        elif pct_return < LOSS_THRESHOLD:
            outcome = "loss"
        else:
            outcome = "neutral"

        trades.append({
            "ticker":        ticker,
            "date":          signal.signal_date,
            "score":         signal.score,
            "signal_type":   signal.signal_type,
            "pattern":       signal.best_pattern.pattern if signal.best_pattern else "NONE",
            "all_patterns":  _pattern_display_names(signal),
            "entry":         entry_price,
            "exit":          exit_price,
            "pct_return":    round(pct_return, 2),
            "outcome":       outcome,
        })

    return trades


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def _win_rate(trades: list[dict]) -> float:
    if not trades:
        return 0.0
    return sum(1 for t in trades if t["outcome"] == "win") / len(trades) * 100


def _avg_return(trades: list[dict]) -> float:
    if not trades:
        return 0.0
    return sum(t["pct_return"] for t in trades) / len(trades)


def _eta(elapsed: float, done: int, total: int) -> str:
    if done == 0:
        return "?"
    remaining = (elapsed / done) * (total - done)
    if remaining < 60:
        return f"{remaining:.0f} sn"
    return f"{remaining / 60:.1f} dk"


# ---------------------------------------------------------------------------
# Main backtest runner
# ---------------------------------------------------------------------------

def run_backtest(universe: str = UNIVERSE) -> list[dict]:
    tickers    = get_tickers(universe)
    total      = len(tickers)
    all_trades: list[dict] = []
    start      = time.time()

    print(f"\n  Evren: {universe} ({total} hisse) | Min score: {MIN_SCORE} | Elde tutma: {HOLD_DAYS} gün\n")

    for idx, ticker in enumerate(tickers, 1):
        elapsed = time.time() - start
        eta     = _eta(elapsed, idx - 1, total)
        print(f"  {ticker:<12} işleniyor... ({idx}/{total}) — tahmini kalan: {eta}", flush=True)

        df = _get_ohlcv(ticker)
        if df.empty:
            print(f"    -> Veri yok, atlanıyor.")
            continue

        if len(df) < 60:
            print(f"    -> Yetersiz veri ({len(df)} gün), atlanıyor.")
            continue

        trades = _backtest_ticker(ticker, df)
        all_trades.extend(trades)

        if idx < total:
            time.sleep(API_DELAY)

    elapsed = time.time() - start
    _print_report(all_trades, elapsed, universe)
    return all_trades


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _print_report(trades: list[dict], elapsed: float, universe: str) -> None:
    sep  = "=" * 60
    line = "-" * 60

    total   = len(trades)
    wins    = [t for t in trades if t["outcome"] == "win"]
    losses  = [t for t in trades if t["outcome"] == "loss"]
    neutral = [t for t in trades if t["outcome"] == "neutral"]

    win_pct  = len(wins)    / total * 100 if total else 0
    loss_pct = len(losses)  / total * 100 if total else 0
    neu_pct  = len(neutral) / total * 100 if total else 0
    avg_ret  = _avg_return(trades)

    print(f"\n{sep}")
    print(f"  BACKTEST SONUÇLARI — {universe} (Son 6 Ay)")
    print(sep)
    print(f"  Toplam sinyal    : {total}")
    print(f"  Kazanan (>%{WIN_THRESHOLD:.0f})   : {len(wins):>4}  (%{win_pct:.0f})")
    print(f"  Kaybeden (<%-{abs(LOSS_THRESHOLD):.0f}) : {len(losses):>4}  (%{loss_pct:.0f})")
    print(f"  Nötr             : {len(neutral):>4}  (%{neu_pct:.0f})")
    print(f"  Ort. getiri      : %{avg_ret:+.2f}")
    print(f"  Tarama süresi    : {elapsed:.1f} saniye")

    # -------------------------------------------------- signal type detail
    by_type: dict[str, list] = defaultdict(list)
    for t in trades:
        by_type[t["signal_type"]].append(t)

    if by_type:
        print(f"\n  Sinyal Tipi Bazında Performans:")
        print(f"  {line}")
        header = f"  {'Tip':<22} | {'Sinyal':>6} | {'Kazanan':>7} | {'Başarı%':>7} | Ort.Getiri%"
        print(header)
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
            print(
                f"  {sig_type:<22} | {len(ts):>6} | {w:>7} | "
                f"{wr:>6.0f}%  | %{avg:+.2f}"
            )

        print(f"  {line}")

        if type_stats:
            best  = max(type_stats, key=lambda x: x[3])
            worst = min(type_stats, key=lambda x: x[3])
            print(f"  En güvenilir tip : {best[0]} (%{best[3]:.0f}) — önerilir")
            print(f"  En riskli tip    : {worst[0]} (%{worst[3]:.0f}) — filtrele")

    # -------------------------------------------------- per-ticker stats
    by_ticker: dict[str, list] = defaultdict(list)
    for t in trades:
        by_ticker[t["ticker"]].append(t)

    ticker_stats = sorted(
        [
            {
                "ticker":   tk,
                "count":    len(ts),
                "win_rate": _win_rate(ts),
                "avg_ret":  _avg_return(ts),
            }
            for tk, ts in by_ticker.items()
            if len(ts) >= 2
        ],
        key=lambda x: x["win_rate"],
        reverse=True,
    )

    if ticker_stats:
        col     = f"  {'TICKER':<14} | {'Sinyal':>6} | {'Başarı':>7} | Ort. Getiri"
        row_sep = "  " + "-" * 46

        print(f"\n  En iyi hisseler:")
        print(col)
        print(row_sep)
        for s in ticker_stats[:5]:
            print(
                f"  {s['ticker']:<14} | {s['count']:>6} | "
                f"{s['win_rate']:>6.0f}%  | %{s['avg_ret']:+.2f}"
            )

        print(f"\n  En kötü hisseler:")
        print(col)
        print(row_sep)
        for s in ticker_stats[-5:][::-1]:
            print(
                f"  {s['ticker']:<14} | {s['count']:>6} | "
                f"{s['win_rate']:>6.0f}%  | %{s['avg_ret']:+.2f}"
            )

    # -------------------------------------------------- pattern performance
    # Each trade can carry multiple patterns — count every occurrence
    by_pattern: dict[str, list] = defaultdict(list)
    for t in trades:
        for pat in t.get("all_patterns", []):
            if pat != "NONE":
                by_pattern[pat].append(t)

    if by_pattern:
        pat_line = "-" * 64
        print(f"\n  Pattern bazinda performans:")
        print(f"  {pat_line}")
        print(f"  {'Pattern':<26} | {'Sinyal':>6} | {'Basari':>7} | Ort.Getiri%")
        print(f"  {pat_line}")
        for pat in ALL_PATTERNS:
            ts = by_pattern.get(pat, [])
            if not ts:
                continue
            wr  = _win_rate(ts)
            avg = _avg_return(ts)
            w   = sum(1 for t in ts if t["outcome"] == "win")
            print(
                f"  {pat:<26} | {len(ts):>6} | {w:>5} ({wr:>3.0f}%) | %{avg:+.2f}"
            )
        print(f"  {pat_line}")

    # -------------------------------------------------- score bucket analysis
    print(f"\n  Score esigi analizi:")
    print(f"  {'Aralik':<12} | {'Sinyal':>6} | {'Basari':>7} | Ort. Getiri")
    print("  " + "-" * 44)
    for label, lo, hi in SCORE_BUCKETS:
        bucket = [t for t in trades if lo <= t["score"] < hi]
        if bucket:
            print(
                f"  {label:<12} | {len(bucket):>6} | "
                f"{_win_rate(bucket):>6.0f}%  | %{_avg_return(bucket):+.2f}"
            )
        else:
            print(f"  {label:<12} | {'—':>6} | {'—':>7} | —")

    print(f"\n{sep}\n")


# ---------------------------------------------------------------------------
# P&L Simulation
# ---------------------------------------------------------------------------

SIM_CAPITAL      = 100_000.0   # TL
SIM_POSITION_PCT = 0.10        # 10% per trade
SIM_MAX_OPEN     = 10          # max concurrent positions
SIM_T1_CLOSE     = 0.60        # close 60% at target 1
SIM_T2_CLOSE     = 0.40        # close remaining 40% at target 2
SIM_MAX_HOLD     = 10          # days before forced exit
SIM_MIN_SCORE    = 6.0
SIM_EXCLUDED_TYPES = {"NONE", "WEAK", "BLACKLISTED"}

# ATR multipliers and min R/R are read from config (Config D)
# ATR_STOP_MULTIPLIER, ATR_TARGET1_MULTIPLIER, ATR_TARGET2_MULTIPLIER, SIM_MIN_RR


def _simulate_trade(entry: float, df_fwd: pd.DataFrame,
                    stop: float, t1: float, t2: float) -> dict:
    """
    Walk forward through df_fwd (rows after entry day) and apply the
    ATR-based stop/target ladder.  Returns a trade result dict.
    """
    t1_hit      = False
    exit_price  = None
    exit_day    = 0
    exit_reason = "timeout"

    for day in range(1, min(SIM_MAX_HOLD + 1, len(df_fwd) + 1)):
        row   = df_fwd.iloc[day - 1]
        low   = float(row["Low"])
        high  = float(row["High"])
        close = float(row["Close"])

        # Check stop first (intraday low)
        if low <= stop:
            exit_price  = stop
            exit_reason = "stop" if not t1_hit else "stop_after_t1"
            exit_day    = day
            break

        # Check T2 (intraday high)
        if high >= t2:
            exit_price  = t2
            exit_reason = "t2"
            exit_day    = day
            t1_hit      = True
            break

        # Check T1 (intraday high)
        if high >= t1 and not t1_hit:
            t1_hit = True

        # Timeout: last day
        if day == SIM_MAX_HOLD or day == len(df_fwd):
            exit_price  = close
            exit_reason = "timeout" if not t1_hit else "timeout_after_t1"
            exit_day    = day
            break

    if exit_price is None:
        exit_price  = float(df_fwd.iloc[-1]["Close"])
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
    """
    Fetch data and generate signals for all tickers once.
    Returns list of (signal, df_fwd, entry_price) for signals with score >= 5.0.
    Used by run_optimization() to avoid re-fetching data for every config.
    """
    tickers = get_tickers(universe)
    total   = len(tickers)
    raw: list[tuple] = []
    start = time.time()

    print(f"\n  Sinyal verisi toplanıyor ({total} hisse)...\n")

    for idx, ticker in enumerate(tickers, 1):
        elapsed = time.time() - start
        eta     = _eta(elapsed, idx - 1, total)
        print(f"  {ticker:<12} ({idx}/{total}) — tahmini kalan: {eta}", flush=True)

        df = _get_ohlcv(ticker)
        if df.empty or len(df) < 60:
            continue

        dates  = df.index.tolist()
        cutoff = len(dates) - SIM_MAX_HOLD

        for i in range(50, cutoff):
            df_cut = df.iloc[: i + 1]
            try:
                df_ind = calculate_all(df_cut)
                signal = _run_signal(df_ind, ticker)
            except Exception:
                continue

            if signal.score < 5.0:
                continue
            if signal.signal_type in {"NONE", "BLACKLISTED"}:
                continue

            df_fwd = df.iloc[i + 1: i + 1 + SIM_MAX_HOLD][["High", "Low", "Close"]].copy()
            if len(df_fwd) < 2:
                continue

            raw.append((signal, df_fwd, float(df.iloc[i]["Close"])))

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
    """Simulate one parameter configuration on pre-collected signals."""
    results: list[dict] = []
    capital     = SIM_CAPITAL
    peak        = capital
    max_dd      = 0.0
    rr_filtered = 0
    by_month: dict[str, list] = defaultdict(list)

    for signal, df_fwd, entry_price in raw_signals:
        if signal.score < min_score:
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
        trade["ticker"]       = signal.ticker
        trade["date"]         = signal.signal_date
        trade["pattern"]      = signal.best_pattern.pattern if signal.best_pattern else "NONE"
        trade["all_patterns"] = _pattern_display_names(signal)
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


def run_simulation(universe: str = UNIVERSE) -> None:
    tickers = get_tickers(universe)
    total   = len(tickers)

    print(f"\n  Simülasyon verisi çekiliyor ({total} hisse)...\n")

    sim_signals: list[tuple] = []

    for idx, ticker in enumerate(tickers, 1):
        print(f"  {ticker:<12} işleniyor... ({idx}/{total})", flush=True)

        df = _get_ohlcv(ticker)
        if df.empty or len(df) < 60:
            continue

        dates  = df.index.tolist()
        cutoff = len(dates) - SIM_MAX_HOLD

        for i in range(50, cutoff):
            df_cut = df.iloc[: i + 1]
            try:
                df_ind = calculate_all(df_cut)
                signal = _run_signal(df_ind, ticker)
            except Exception:
                continue

            if signal.score < SIM_MIN_SCORE:
                continue
            if signal.signal_type in SIM_EXCLUDED_TYPES:
                continue

            df_fwd = df.iloc[i + 1: i + 1 + SIM_MAX_HOLD][["High", "Low", "Close"]].copy()
            if len(df_fwd) < 2:
                continue

            entry_price = float(df.iloc[i]["Close"])

            atr = float(signal.atr) if signal.atr else 0.0
            if atr > 0:
                stop_level = entry_price - ATR_STOP_MULTIPLIER    * atr
                t1_level   = entry_price + ATR_TARGET1_MULTIPLIER * atr
                t2_level   = entry_price + ATR_TARGET2_MULTIPLIER * atr
            else:
                stop_level = entry_price * 0.96
                t1_level   = entry_price * 1.05
                t2_level   = entry_price * 1.10

            risk   = entry_price - stop_level
            reward = t1_level - entry_price
            rr     = reward / risk if risk > 0 else 0.0

            sim_signals.append((signal, df_fwd, entry_price, stop_level, t1_level, t2_level, rr))

        if idx < total:
            time.sleep(API_DELAY)

    # -------------------------------------------------- run trades
    results      = []
    capital      = SIM_CAPITAL
    equity_curve = [capital]
    peak_equity  = capital
    max_dd       = 0.0
    rr_filtered  = 0
    rr_values    = []

    by_month: dict[str, list] = defaultdict(list)

    for signal, df_fwd, entry_price, stop_level, t1_level, t2_level, rr in sim_signals:
        if rr < SIM_MIN_RR:
            rr_filtered += 1
            continue
        rr_values.append(rr)
        trade = _simulate_trade(entry_price, df_fwd, stop_level, t1_level, t2_level)
        trade["ticker"]       = signal.ticker
        trade["date"]         = signal.signal_date
        trade["rr"]           = round(rr, 2)
        trade["all_patterns"] = _pattern_display_names(signal)
        results.append(trade)

        capital += trade["pnl"]
        equity_curve.append(capital)

        if capital > peak_equity:
            peak_equity = capital
        dd = (capital - peak_equity) / peak_equity * 100
        if dd < max_dd:
            max_dd = dd

        month_key = signal.signal_date[:7] if signal.signal_date else "unknown"
        by_month[month_key].append(trade["pnl"])

    # -------------------------------------------------- print report
    sep          = "=" * 60
    total_trades = len(results)
    profitable   = [r for r in results if r["pnl"] > 0]
    losing       = [r for r in results if r["pnl"] <= 0]
    stops        = [r for r in results if r["stop_hit"]]
    t1_list      = [r for r in results if r["t1_hit"]]
    t2_list      = [r for r in results if r["t2_hit"]]
    total_pnl    = sum(r["pnl"] for r in results)
    avg_pnl      = total_pnl / total_trades if total_trades else 0
    total_return = (capital - SIM_CAPITAL) / SIM_CAPITAL * 100

    best_trade  = max(results, key=lambda r: r["pnl"], default=None)
    worst_trade = min(results, key=lambda r: r["pnl"], default=None)

    def pct(n, d): return f"%{n/d*100:.0f}" if d else "—"

    avg_rr = sum(rr_values) / len(rr_values) if rr_values else 0.0

    print(f"\n{sep}")
    print(f"  P&L SİMÜLASYONU — Son 6 Ay (ATR Bazlı)")
    print(f"  Başlangıç: {SIM_CAPITAL:,.0f} TL  |  Min R/R: {SIM_MIN_RR}")
    print(sep)
    print(f"  ATR filtresi      : {rr_filtered} sinyal atlandı (R/R < {SIM_MIN_RR})")
    print(f"  Ort. R/R (işlenen): 1:{avg_rr:.2f}")
    print(f"  Toplam işlem      : {total_trades}")
    print(f"  Kârlı işlem       : {len(profitable):>4}  ({pct(len(profitable), total_trades)})")
    print(f"  Zararlı işlem     : {len(losing):>4}  ({pct(len(losing), total_trades)})")
    print(f"  Stop tetiklendi   : {len(stops):>4}  ({pct(len(stops), total_trades)})")
    print(f"  Hedef 1 tuttu     : {len(t1_list):>4}  ({pct(len(t1_list), total_trades)})")
    print(f"  Hedef 2 tuttu     : {len(t2_list):>4}  ({pct(len(t2_list), total_trades)})")
    print()
    pnl_sign = "+" if total_pnl >= 0 else ""
    print(f"  Toplam Kâr/Zarar  : {pnl_sign}{total_pnl:,.0f} TL")
    print(f"  Bitiş sermayesi   : {capital:,.0f} TL")
    print(f"  Toplam getiri     : %{total_return:+.1f}")
    print(f"  Ortalama işlem    : {'+' if avg_pnl >= 0 else ''}{avg_pnl:,.0f} TL")
    print(f"  Max drawdown      : %{max_dd:.1f}")

    if best_trade:
        print(f"  En iyi işlem      : {best_trade['ticker']} +{best_trade['pnl']:,.0f} TL  ({best_trade['date']})")
    if worst_trade:
        print(f"  En kötü işlem     : {worst_trade['ticker']} {worst_trade['pnl']:,.0f} TL  ({worst_trade['date']})")

    # -------------------------------------------------- pattern breakdown
    by_pat_sim: dict[str, list] = defaultdict(list)
    for tr in results:
        for pat in tr.get("all_patterns", []):
            if pat != "NONE":
                by_pat_sim[pat].append(tr)

    if by_pat_sim:
        pat_sep = "-" * 64
        print(f"\n  Pattern bazında performans (simülasyon):")
        print(f"  {pat_sep}")
        print(f"  {'Pattern':<26} | {'Sinyal':>6} | {'Basari%':>8} | Ort.Getiri%")
        print(f"  {pat_sep}")
        for pat in ALL_PATTERNS:
            ts = by_pat_sim.get(pat, [])
            if not ts:
                continue
            wins = sum(1 for t in ts if t["pnl"] > 0)
            wr   = wins / len(ts) * 100
            avg_pct = sum(
                (t["exit_price"] - t["entry"]) / t["entry"] * 100
                for t in ts
            ) / len(ts)
            print(f"  {pat:<26} | {len(ts):>6} | {wr:>7.0f}%  | %{avg_pct:+.2f}")
        print(f"  {pat_sep}")

    # Monthly breakdown
    MONTH_TR = {
        "01": "Ocak", "02": "Şubat", "03": "Mart",   "04": "Nisan",
        "05": "Mayıs", "06": "Haziran", "07": "Temmuz", "08": "Ağustos",
        "09": "Eylül", "10": "Ekim",   "11": "Kasım",  "12": "Aralık",
    }
    if by_month:
        print(f"\n  Aylık breakdown:")
        for key in sorted(by_month.keys()):
            year, mon    = key.split("-")
            month_pnl    = sum(by_month[key])
            month_trades = len(by_month[key])
            sign         = "+" if month_pnl >= 0 else ""
            label        = f"{MONTH_TR.get(mon, mon)} {year}"
            print(f"  {label:<14} : {sign}{month_pnl:>10,.0f} TL | {month_trades:>3} işlem")

    print(f"\n{sep}\n")


# ---------------------------------------------------------------------------
# Optimisation grid
# ---------------------------------------------------------------------------

_OPT_ALL   = ["TREND_CONTINUATION", "SQUEEZE", "BREAKOUT", "GOLDEN_CROSS"]
_OPT_TC_SQ = ["TREND_CONTINUATION", "SQUEEZE"]
_OPT_TC    = ["TREND_CONTINUATION"]

OPT_GRID = [
    # (label, stop_mult, t1_mult, t2_mult, min_rr, types)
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


def _write_best_config(
    label: str,
    stop_mult: float,
    t1_mult: float,
    t2_mult: float,
    enabled_types: list,
    min_rr: float,
) -> None:
    import os
    config_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "config", "__init__.py"
    )

    with open(config_path, "r", encoding="utf-8") as f:
        content = f.read()

    MARKER = "# ── Aktif Konfigürasyon"
    if MARKER in content:
        content = content[: content.index(MARKER)].rstrip() + "\n"

    types_repr = repr(enabled_types)
    block = f"""
# ── Aktif Konfigürasyon — Config {label} (otomatik seçildi) ──────────
BEST_CONFIG             = "{label}"
ATR_STOP_MULTIPLIER    = {stop_mult}
ATR_TARGET1_MULTIPLIER = {t1_mult}
ATR_TARGET2_MULTIPLIER = {t2_mult}
ENABLED_SIGNAL_TYPES   = {types_repr}
SIM_MIN_RR             = {min_rr}
# ─────────────────────────────────────────────────────────────────────
"""
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(content + block)

    print(f"\n  config/__init__.py güncellendi:")
    print(f"    BEST_CONFIG             = \"{label}\"")
    print(f"    ATR_STOP_MULTIPLIER    = {stop_mult}")
    print(f"    ATR_TARGET1_MULTIPLIER = {t1_mult}")
    print(f"    ATR_TARGET2_MULTIPLIER = {t2_mult}")
    print(f"    ENABLED_SIGNAL_TYPES   = {types_repr}")
    print(f"    SIM_MIN_RR             = {min_rr}")


def run_optimization(universe: str = UNIVERSE) -> None:
    """
    Grid-search over 16 ATR/type/RR configurations.
    Fetches data once, runs all configs, selects the best by
    risk-adjusted return, prints monthly breakdown, and writes to config/__init__.py.
    """
    raw_signals = _collect_raw_signals(universe)

    sep  = "=" * 70
    line = "-" * 70

    print(f"\n{sep}")
    print(f"  KONFİGÜRASYON OPTİMİZASYONU — {len(OPT_GRID)} config × BIST100")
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
    print(f"     Stop mult     : {best_stop}×ATR")
    print(f"     T1 mult       : {best_t1}×ATR")
    print(f"     T2 mult       : {best_t2}×ATR")
    print(f"     Min R/R       : {best_rr}")
    print(f"     Sinyal tipleri: {best_types}")
    print(f"     Getiri        : %{best_r['total_return']:+.1f}  |  "
          f"Max DD: %{best_r['max_dd']:.1f}  |  "
          f"İşlem: {best_r['trade_count']}")

    # -------------------------------------------------- monthly breakdown
    print(f"\n{sep}")
    print(f"  Aylık breakdown (kazanan konfig: {best_label}):")
    print(sep)
    for key in sorted(best_r["by_month"].keys()):
        year, mon   = key.split("-")
        month_pnl   = sum(best_r["by_month"][key])
        month_count = len(best_r["by_month"][key])
        sign        = "+" if month_pnl >= 0 else ""
        label_str   = f"{MONTH_TR.get(mon, mon)} {year}"
        print(f"  {label_str:<14} : {sign}{month_pnl:>10,.0f} TL | {month_count:>3} işlem")
    print(sep)

    # -------------------------------------------------- pattern breakdown (best config)
    best_trades = best_r.get("results", [])
    by_pat: dict[str, list] = defaultdict(list)
    for tr in best_trades:
        for pat in tr.get("all_patterns", []):
            if pat != "NONE":
                by_pat[pat].append(tr)

    if by_pat:
        pat_sep = "-" * 64
        print(f"\n  Pattern bazinda performans (Config {best_label}):")
        print(f"  {pat_sep}")
        print(f"  {'Pattern':<26} | {'Sinyal':>6} | {'Basari%':>8} | Ort.Getiri%")
        print(f"  {pat_sep}")
        for pat in ALL_PATTERNS:
            ts = by_pat.get(pat, [])
            if not ts:
                continue
            wins = sum(1 for t in ts if t["pnl"] > 0)
            wr   = wins / len(ts) * 100
            avg_pct = sum(
                (t["exit_price"] - t["entry"]) / t["entry"] * 100
                for t in ts
            ) / len(ts)
            print(f"  {pat:<26} | {len(ts):>6} | {wr:>7.0f}%  | %{avg_pct:+.2f}")
        print(f"  {pat_sep}")

    # -------------------------------------------------- all config ranking
    print(f"\n  Tüm config siralaması (en iyi → en kötü):")
    print(f"  {'Sıra':<5} {'Cfg':<5} {'Getiri%':>8}  {'MaxDD%':>7}  {'OPTskor':>8}  Tipler")
    print("  " + "-" * 60)
    for rank, (lbl, *_, r, sc) in enumerate(scored, 1):
        types_str = "+".join(t[:4] for t in scored[rank - 1][5])
        print(
            f"  {rank:<5} {lbl:<5} {r['total_return']:>+7.1f}%  "
            f"{r['max_dd']:>6.1f}%  {sc:>+8.2f}  {types_str}"
        )

    # -------------------------------------------------- write config
    _write_best_config(best_label, best_stop, best_t1, best_t2, best_types, best_rr)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_optimization(UNIVERSE)
