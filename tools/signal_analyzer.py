"""
tools/signal_analyzer.py — Canlı sinyal performans analizi.

DB'deki gerçek sonuçları analiz eder, kazanan/kaybedenleri karşılaştırır
ve sistem iyileştirme önerileri üretir.

Kullanım:
    python -m tools.signal_analyzer
    python -m tools.signal_analyzer --days 30
    python -m tools.signal_analyzer --days 14 --min-signals 5
"""
from __future__ import annotations

import argparse
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

from config.settings import settings
from services.database import DatabaseService

W = 62  # separator width


def _sep(char="="):
    print(char * W)


def _section(title: str):
    print(f"\n--- {title} ---")


def _pct_bar(rate: float, width: int = 20) -> str:
    """Basit ASCII ilerleme çubuğu."""
    filled = round(rate / 100 * width)
    return "[" + "█" * filled + "░" * (width - filled) + f"] %{rate:.0f}"


def analyze_live_signals(days: int = 7, min_signals: int = 3) -> None:
    db = DatabaseService(settings.database_url)
    signals = db.get_signals_for_analysis(days=days)

    if not signals:
        print("Yeterli veri yok — DB'de kapalı sinyal bulunamadı.")
        return

    df = pd.DataFrame(signals)

    # partial_win'i wins grubuna dahil et
    wins    = df[df["outcome"].isin(["win", "partial_win"])]
    losses  = df[df["outcome"] == "loss"]
    neutral = df[df["outcome"] == "neutral"]
    closed  = df  # zaten sadece kapalı sinyaller

    total    = len(closed)
    resolved = len(wins) + len(losses)
    win_rate = len(wins) / resolved * 100 if resolved else 0
    avg_ret  = closed["pct_return"].mean()

    _sep()
    print(f"  CANLI SİNYAL ANALİZİ  —  Son {days} gün")
    _sep()
    print(f"Toplam kapalı : {total}")
    print(f"Kazanan       : {len(wins)}  (win + partial_win)")
    print(f"Kaybeden      : {len(losses)}")
    print(f"Nötr          : {len(neutral)}")
    print(f"Kazanma oranı : {_pct_bar(win_rate)}")
    print(f"Ort. getiri   : %{avg_ret:+.2f}")

    # ── 1. SKOR ANALİZİ ──────────────────────────────────────────────────────
    _section("1. SKOR ANALİZİ")
    if len(wins) and len(losses):
        print(f"Kazanan ort. skor : {wins['score'].mean():.2f}")
        print(f"Kaybeden ort. skor: {losses['score'].mean():.2f}")

    print("\nSkor dilimi bazında:")
    print(f"  {'Dilim':<8} {'Adet':>5} {'Kazanma':>10} {'Ort %':>8}")
    for low, high in [(5, 6), (6, 7), (7, 8), (8, 10)]:
        bucket = closed[(closed["score"] >= low) & (closed["score"] < high)]
        if bucket.empty:
            continue
        w     = len(bucket[bucket["outcome"].isin(["win", "partial_win"])])
        rate  = w / len(bucket) * 100
        avg   = bucket["pct_return"].mean()
        print(f"  {low}-{high:<5}  {len(bucket):>5}  {_pct_bar(rate, 12)}  {avg:>+7.1f}%")

    # ── 2. RSI ANALİZİ ───────────────────────────────────────────────────────
    _section("2. RSI ANALİZİ")
    if "rsi" in df.columns and df["rsi"].notna().any():
        if len(wins) and len(losses):
            print(f"Kazanan ort. RSI : {wins['rsi'].mean():.1f}")
            print(f"Kaybeden ort. RSI: {losses['rsi'].mean():.1f}")
        print()
        for (lo, hi), label in [
            ((0,  30),  "Aşırı Satım"),
            ((30, 50),  "Düşük      "),
            ((50, 70),  "Nötr       "),
            ((70, 100), "Aşırı Alım "),
        ]:
            b = closed[(closed["rsi"] >= lo) & (closed["rsi"] < hi)]
            if b.empty:
                continue
            w    = len(b[b["outcome"].isin(["win", "partial_win"])])
            rate = w / len(b) * 100
            avg  = b["pct_return"].mean()
            print(f"  RSI {lo:>2}-{hi:<3} ({label}): "
                  f"{len(b):>3} sinyal  {_pct_bar(rate, 10)}  {avg:>+6.1f}%")

    # ── 3. HACİM ANALİZİ ─────────────────────────────────────────────────────
    _section("3. HACİM ANALİZİ")
    if "volume_ratio" in df.columns and df["volume_ratio"].notna().any():
        if len(wins) and len(losses):
            print(f"Kazanan ort. Vol Ratio : {wins['volume_ratio'].mean():.2f}x")
            print(f"Kaybeden ort. Vol Ratio: {losses['volume_ratio'].mean():.2f}x")
        print()
        for threshold in [1.0, 1.5, 2.0, 3.0]:
            above = closed[closed["volume_ratio"] >= threshold]
            if above.empty:
                continue
            w    = len(above[above["outcome"].isin(["win", "partial_win"])])
            rate = w / len(above) * 100
            avg  = above["pct_return"].mean()
            print(f"  Vol >= {threshold:.1f}x: {len(above):>3} sinyal  "
                  f"{_pct_bar(rate, 10)}  {avg:>+6.1f}%")

    # ── 4. SİNYAL TİPİ ANALİZİ ──────────────────────────────────────────────
    _section("4. SİNYAL TİPİ")
    print(f"  {'Tip':<22} {'Adet':>5} {'Kazanma':>12} {'Ort %':>8}")
    for stype in sorted(closed["signal_type"].dropna().unique()):
        b    = closed[closed["signal_type"] == stype]
        w    = len(b[b["outcome"].isin(["win", "partial_win"])])
        rate = w / len(b) * 100
        avg  = b["pct_return"].mean()
        print(f"  {stype:<22} {len(b):>5}  {_pct_bar(rate, 10)}  {avg:>+6.1f}%")

    # ── 5. PATTERN ANALİZİ ───────────────────────────────────────────────────
    _section("5. PATTERN")
    has_pat = closed[closed["pattern"].notna()]
    no_pat  = closed[closed["pattern"].isna()]

    for label, subset in [("Pattern VAR", has_pat), ("Pattern YOK", no_pat)]:
        if subset.empty:
            continue
        w    = len(subset[subset["outcome"].isin(["win", "partial_win"])])
        rate = w / len(subset) * 100
        avg  = subset["pct_return"].mean()
        print(f"  {label}: {len(subset):>3} sinyal  {_pct_bar(rate, 10)}  {avg:>+6.1f}%")

    if not has_pat.empty:
        print()
        print(f"  {'Pattern':<28} {'Adet':>5} {'Kazanma':>12} {'Ort %':>8}")
        for pattern in sorted(has_pat["pattern"].dropna().unique()):
            b    = has_pat[has_pat["pattern"] == pattern]
            w    = len(b[b["outcome"].isin(["win", "partial_win"])])
            rate = w / len(b) * 100
            avg  = b["pct_return"].mean()
            print(f"  {pattern:<28} {len(b):>5}  {_pct_bar(rate, 10)}  {avg:>+6.1f}%")

    # ── 6. MTF ONAY ANALİZİ ──────────────────────────────────────────────────
    _section("6. MTF ONAY")
    mtf_col = closed["mtf_confirmation"].dropna()
    if not mtf_col.empty:
        print(f"  {'MTF':<14} {'Adet':>5} {'Kazanma':>12} {'Ort %':>8}")
        for mtf in sorted(mtf_col.unique()):
            b    = closed[closed["mtf_confirmation"] == mtf]
            w    = len(b[b["outcome"].isin(["win", "partial_win"])])
            rate = w / len(b) * 100
            avg  = b["pct_return"].mean()
            print(f"  {mtf:<14} {len(b):>5}  {_pct_bar(rate, 10)}  {avg:>+6.1f}%")
    else:
        print("  MTF verisi bulunamadı.")

    # ── 7. GOLDEN CROSS ──────────────────────────────────────────────────────
    _section("7. GOLDEN CROSS")
    for label, mask in [
        ("Golden Cross VAR", closed["golden_cross"] == True),
        ("Golden Cross YOK", closed["golden_cross"] != True),
    ]:
        b = closed[mask]
        if b.empty:
            continue
        w    = len(b[b["outcome"].isin(["win", "partial_win"])])
        rate = w / len(b) * 100
        avg  = b["pct_return"].mean()
        print(f"  {label}: {len(b):>3}  {_pct_bar(rate, 10)}  {avg:>+6.1f}%")

    # ── 8. HİSSE BAZINDA ─────────────────────────────────────────────────────
    _section("8. HİSSE BAZINDA")
    ticker_stats = (
        closed.groupby("ticker")
        .agg(
            sinyal      = ("outcome", "count"),
            kazanma_pct = ("outcome", lambda x: x.isin(["win", "partial_win"]).mean() * 100),
            ort_getiri  = ("pct_return", "mean"),
        )
        .query(f"sinyal >= {min_signals}")
        .sort_values("kazanma_pct", ascending=False)
    )

    if ticker_stats.empty:
        print(f"  Min {min_signals} sinyalli hisse bulunamadı.")
    else:
        print(f"  {'Ticker':<12} {'Sinyal':>6} {'Kazanma%':>10} {'Ort Getiri':>12}")
        print(f"  {'En başarılı (top 5)':}")
        for ticker, row in ticker_stats.head(5).iterrows():
            print(f"  {ticker:<12} {row['sinyal']:>6}   "
                  f"{_pct_bar(row['kazanma_pct'], 10)}   {row['ort_getiri']:>+6.1f}%")
        if len(ticker_stats) > 5:
            print(f"  {'En başarısız (bottom 5)':}")
            for ticker, row in ticker_stats.tail(5).iterrows():
                print(f"  {ticker:<12} {row['sinyal']:>6}   "
                      f"{_pct_bar(row['kazanma_pct'], 10)}   {row['ort_getiri']:>+6.1f}%")

    # ── 9. OTOMATİK ÖNERİLER ─────────────────────────────────────────────────
    _sep()
    print("  OTOMATİK İYİLEŞTİRME ÖNERİLERİ")
    _sep()
    recommendations: list[str] = []

    # Optimal skor eşiği
    best_threshold, best_rate = None, 0.0
    for t in [5.5, 6.0, 6.5, 7.0, 7.5, 8.0]:
        subset = closed[closed["score"] >= t]
        if len(subset) >= 10:
            rate = subset["outcome"].isin(["win", "partial_win"]).mean()
            if rate > best_rate:
                best_rate, best_threshold = rate, t
    if best_threshold is not None:
        current = settings.watch_threshold
        if best_threshold != current:
            recommendations.append(
                f"Optimal skor eşiği: {best_threshold}  "
                f"(%{best_rate*100:.0f} başarı) "
                f"[şu an: {current}]"
            )
        else:
            recommendations.append(
                f"Skor eşiği {current} zaten optimal görünüyor "
                f"(%{best_rate*100:.0f} başarı)"
            )

    # RSI filtresi önerisi
    if len(wins) and len(losses):
        rsi_loss = losses["rsi"].mean()
        rsi_win  = wins["rsi"].mean()
        if pd.notna(rsi_loss) and rsi_loss > 65:
            recommendations.append(
                f"RSI > 65 filtresi ekle — "
                f"kaybedenler ort RSI {rsi_loss:.0f} "
                f"(kazananlar {rsi_win:.0f})"
            )
        elif pd.notna(rsi_win) and rsi_win < rsi_loss:
            recommendations.append(
                f"RSI daha düşükken daha başarılı: "
                f"kazananlar {rsi_win:.0f}, kaybedenler {rsi_loss:.0f}"
            )

    # Hacim filtresi önerisi
    if len(wins) and len(losses):
        vol_win  = wins["volume_ratio"].mean()
        vol_loss = losses["volume_ratio"].mean()
        if pd.notna(vol_win) and pd.notna(vol_loss) and vol_win > vol_loss * 1.3:
            recommendations.append(
                f"Min hacim eşiğini artır — "
                f"kazananlar {vol_win:.1f}x, kaybedenler {vol_loss:.1f}x"
            )

    # Kötü performanslı sinyal tipleri
    for stype in closed["signal_type"].dropna().unique():
        b = closed[closed["signal_type"] == stype]
        if len(b) >= min_signals:
            rate = b["outcome"].isin(["win", "partial_win"]).mean()
            if rate < 0.25:
                recommendations.append(
                    f"'{stype}' sinyallerini devre dışı bırak "
                    f"(%{rate*100:.0f} başarı, {len(b)} sinyal)"
                )

    # Kara liste önerileri
    if not ticker_stats.empty:
        bad = ticker_stats[ticker_stats["kazanma_pct"] < 25].index.tolist()
        if bad:
            recommendations.append(
                f"Kara listeye eklenebilir: {', '.join(bad)}"
            )
        good = ticker_stats[ticker_stats["kazanma_pct"] > 70].index.tolist()
        if good:
            recommendations.append(
                f"Beyaz listeye eklenebilir: {', '.join(good)}"
            )

    if recommendations:
        for i, rec in enumerate(recommendations, 1):
            print(f"  {i}. → {rec}")
    else:
        print("  Yeterli veri veya belirgin iyileştirme alanı bulunamadı.")

    _sep()
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="BIST Scanner — Canlı sinyal performans analizi"
    )
    parser.add_argument(
        "--days", type=int, default=7,
        help="Kaç günlük veriyi analiz et (varsayılan: 7)"
    )
    parser.add_argument(
        "--min-signals", type=int, default=3,
        help="Hisse bazlı analizde min sinyal sayısı (varsayılan: 3)"
    )
    args = parser.parse_args()
    analyze_live_signals(days=args.days, min_signals=args.min_signals)
