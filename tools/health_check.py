"""
tools/health_check.py — External health check for BIST Scanner.

Checks:
  1. DB connectivity  (SELECT 1 via DatabaseService.health_check)
  2. Last scan age    (warn if > 24 h since last scan_runs entry)
  3. yfinance access  (fetch 5 days of THYAO.IS daily data)

Exit codes:
  0 — all checks passed
  1 — one or more checks failed

Run with:
  python -m tools.health_check
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone


def _check_db(db_svc) -> bool:
    ok = db_svc.health_check()
    print(f"  DB connectivity:   {'OK' if ok else 'FAIL'}")
    return ok


def _check_last_scan(db_svc) -> bool:
    stats = db_svc.get_system_stats()
    if not stats:
        print("  Last scan:         FAIL (could not query)")
        return False

    last_scan = stats.get("last_scan_time")
    if not last_scan:
        print("  Last scan:         NEVER")
        return False

    now = datetime.now(timezone.utc)
    if last_scan.tzinfo is None:
        last_scan = last_scan.replace(tzinfo=timezone.utc)
    hours = (now - last_scan).total_seconds() / 3600
    ok = hours < 24
    print(f"  Last scan:         {'OK' if ok else 'STALE'} ({hours:.1f}h ago)")
    return ok


def _check_yfinance(data_svc) -> bool:
    ohlcv = data_svc.get_ohlcv("THYAO.IS", interval="1d", period="5d")
    ok = not ohlcv.is_empty
    print(f"  yfinance access:   {'OK' if ok else 'FAIL'}")
    return ok


def main() -> None:
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from config.settings import settings
    from services.data_service import DataService
    from services.database import DatabaseService

    print("=== BIST Scanner Health Check ===")
    db_svc   = DatabaseService(database_url=settings.database_url)
    data_svc = DataService(api_delay=0.0)

    results: list[bool] = []

    db_ok = _check_db(db_svc)
    results.append(db_ok)

    if db_ok:
        results.append(_check_last_scan(db_svc))
    else:
        print("  Last scan:         SKIP (DB unavailable)")

    results.append(_check_yfinance(data_svc))

    all_ok = all(results)
    print(f"\nOverall: {'HEALTHY' if all_ok else 'UNHEALTHY'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
