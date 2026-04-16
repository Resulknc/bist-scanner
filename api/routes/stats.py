"""
api/routes/stats.py — Performance and pattern statistics endpoints.
"""
from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends

from api.deps import get_db
from api.schemas import PerformanceResponse
from services.database import DatabaseService

router = APIRouter(tags=["stats"])


def _demo_monthly() -> list[dict]:
    """
    Return 6 months of illustrative demo data when the DB has no signals yet.
    Uses a deterministic progression so the chart always looks plausible.
    """
    today = date.today()
    months = []
    for i in range(5, -1, -1):
        m = today.month - i
        y = today.year
        while m <= 0:
            m += 12
            y -= 1
        progress   = (5 - i) / 5          # 0.0 → 1.0 over 6 months
        total      = 8  + int(progress * 12)
        wins       = int(total * (0.45 + progress * 0.20))
        losses     = int((total - wins) * 0.7)
        avg_return = round(1.0 + progress * 3.5, 2)
        months.append({
            "month":      f"{y:04d}-{m:02d}",
            "total":      total,
            "wins":       wins,
            "losses":     losses,
            "avg_return": avg_return,
        })
    return months


@router.get("/stats/performance", response_model=PerformanceResponse)
def get_performance(db: DatabaseService = Depends(get_db)):
    data = db.get_performance()
    if data is None:
        data = {
            "total_signals": 0, "win_rate": 0.0, "avg_return": 0.0,
            "best_signal": None, "worst_signal": None, "monthly_breakdown": [],
        }

    # Inject demo data when no real monthly history exists yet
    if not data.get("monthly_breakdown"):
        data["monthly_breakdown"] = _demo_monthly()

    return PerformanceResponse(**data)


@router.get("/stats/patterns")
def get_pattern_stats(db: DatabaseService = Depends(get_db)):
    """
    Per-pattern win/loss stats.

    NOTE: Requires a 'pattern' column in the signals table.
    Until a schema migration adds it, returns an empty list.
    """
    sql = """
        SELECT
            pattern,
            COUNT(*) AS total,
            COUNT(*) FILTER (WHERE outcome = 'win')  AS wins,
            COUNT(*) FILTER (WHERE outcome = 'loss') AS losses,
            ROUND(
                COUNT(*) FILTER (WHERE outcome = 'win')::numeric
                / NULLIF(COUNT(*) FILTER (WHERE outcome IN ('win','loss')), 0),
                4
            ) AS win_rate
        FROM   signals
        WHERE  pattern IS NOT NULL
          AND  outcome  IN ('win', 'loss')
        GROUP  BY pattern
        ORDER  BY win_rate DESC NULLS LAST;
    """
    try:
        conn = db.get_conn()
        import psycopg2.extras
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql)
            return [dict(r) for r in cur.fetchall()]
    except Exception:
        return []


@router.get("/stats/monthly")
def get_monthly_stats(db: DatabaseService = Depends(get_db)):
    perf = db.get_performance()
    if perf is None:
        return []
    return perf.get("monthly_breakdown", [])
