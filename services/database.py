"""
services/database.py — Database access service.

Wraps psycopg2 operations using SignalResult, AIAnalysis, and ScanRun dataclasses.
Only imports from core/ and stdlib.
"""
from __future__ import annotations

import functools
import logging
from datetime import date

import psycopg2
import psycopg2.extras

from core.models import AIAnalysis, ScanRun, SignalResult

logger = logging.getLogger(__name__)


def safe_db_operation(func):
    """
    Decorator that catches any unhandled exception from a DB method,
    resets the connection, and returns None.

    Methods already have individual try/except for expected errors; this
    decorator is the last resort for unexpected failures (e.g. rollback
    itself throwing) and ensures self._conn is reset so the next call
    gets a fresh connection.
    """
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        try:
            return func(self, *args, **kwargs)
        except Exception as exc:
            logger.error("Unhandled DB error in %s: %s", func.__name__, exc)
            self._reset_conn()
            return None
    return wrapper

_SIGNAL_HOLD_DAYS = 10
_WATCH_THRESHOLD  = 5.5
_LOW_SCORE_LIMIT  = 3


class DatabaseService:
    """All database interactions for the BIST Scanner."""

    def __init__(self, database_url: str = "") -> None:
        self._url  = database_url
        self._conn = None

    # ------------------------------------------------------------------ connection

    def get_conn(self):
        if self._conn is None or self._conn.closed:
            if not self._url:
                raise RuntimeError("DATABASE_URL eksik.")
            self._conn = psycopg2.connect(self._url)
            self._conn.autocommit = False
            logger.info("PostgreSQL bağlantısı kuruldu.")
        return self._conn

    def close(self) -> None:
        if self._conn and not self._conn.closed:
            self._conn.close()
            self._conn = None

    def ensure_schema(self) -> None:
        """
        Idempotent migration: create tables if missing, add new columns, and
        create the unique index that enables UPSERT deduplication.
        Safe to call at every startup.

        Each ALTER TABLE runs in its own transaction so a lock timeout on one
        column does not abort the remaining columns.
        """
        create_tables = """
            CREATE TABLE IF NOT EXISTS signals (
                id                  SERIAL PRIMARY KEY,
                ticker              VARCHAR(20)  NOT NULL,
                signal_date         DATE         NOT NULL,
                signal_type         VARCHAR(50),
                score               FLOAT,
                rsi                 FLOAT,
                macd                FLOAT,
                close               FLOAT,
                ema20               FLOAT,
                ema50               FLOAT,
                atr                 FLOAT,
                volume_ratio        FLOAT,
                stop_loss           FLOAT,
                hedef_1             FLOAT,
                hedef_2             FLOAT,
                risk_odul           FLOAT,
                sent_telegram       BOOLEAN      DEFAULT FALSE,
                outcome             VARCHAR(20)  DEFAULT 'open',
                exit_price          FLOAT,
                exit_date           DATE,
                pct_return          FLOAT,
                pattern             VARCHAR(50),
                pattern_confidence  FLOAT,
                mtf_confirmation    VARCHAR(20),
                golden_cross        BOOLEAN      DEFAULT FALSE,
                death_cross         BOOLEAN      DEFAULT FALSE,
                updated_at          TIMESTAMPTZ,
                created_at          TIMESTAMPTZ  DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS scan_runs (
                id              SERIAL PRIMARY KEY,
                universe        VARCHAR(20)  DEFAULT 'BIST30',
                total_scanned   INT          DEFAULT 0,
                strong_count    INT          DEFAULT 0,
                watch_count     INT          DEFAULT 0,
                sent_count      INT          DEFAULT 0,
                duration_sec    FLOAT,
                run_at          TIMESTAMPTZ  DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS watchlist (
                id                  SERIAL PRIMARY KEY,
                ticker              VARCHAR(20)  NOT NULL UNIQUE,
                added_at            TIMESTAMPTZ  DEFAULT NOW(),
                source              VARCHAR(20)  DEFAULT 'AUTO',
                last_score          FLOAT,
                last_signal_type    VARCHAR(50),
                last_checked        TIMESTAMPTZ,
                status              VARCHAR(20)  DEFAULT 'ACTIVE',
                low_score_count     INT          DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS user_positions (
                id              SERIAL PRIMARY KEY,
                signal_id       INT REFERENCES signals(id),
                ticker          VARCHAR(20) NOT NULL,
                status          VARCHAR(20) DEFAULT 'pending',
                entry_price     FLOAT,
                stop_loss       FLOAT,
                target_1        FLOAT,
                target_2        FLOAT,
                strategy        VARCHAR(20),
                confirmed_at    TIMESTAMPTZ,
                closed_at       TIMESTAMPTZ,
                exit_price      FLOAT,
                pct_return      FLOAT,
                outcome         VARCHAR(20),
                created_at      TIMESTAMPTZ DEFAULT NOW()
            );
        """
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(create_tables)
            conn.commit()
            logger.info("Tablolar hazır (CREATE TABLE IF NOT EXISTS).")
        except Exception as exc:
            logger.error("Tablo oluşturma hatası: %s", exc)
            self._rollback()
            return

        add_columns = [
            "ALTER TABLE signals ADD COLUMN IF NOT EXISTS pattern            VARCHAR(50)",
            "ALTER TABLE signals ADD COLUMN IF NOT EXISTS pattern_confidence FLOAT",
            "ALTER TABLE signals ADD COLUMN IF NOT EXISTS mtf_confirmation   VARCHAR(20)",
            "ALTER TABLE signals ADD COLUMN IF NOT EXISTS golden_cross       BOOLEAN DEFAULT FALSE",
            "ALTER TABLE signals ADD COLUMN IF NOT EXISTS death_cross        BOOLEAN DEFAULT FALSE",
            "ALTER TABLE signals ADD COLUMN IF NOT EXISTS updated_at         TIMESTAMPTZ",
            # ── Hybrid exit system columns (user_positions) ──────────────────
            "ALTER TABLE user_positions ADD COLUMN IF NOT EXISTS atr_at_entry       FLOAT",
            "ALTER TABLE user_positions ADD COLUMN IF NOT EXISTS stop_level         FLOAT",
            "ALTER TABLE user_positions ADD COLUMN IF NOT EXISTS exit_state         VARCHAR(20) DEFAULT 'OPEN'",
            "ALTER TABLE user_positions ADD COLUMN IF NOT EXISTS partial_exit_done  BOOLEAN DEFAULT FALSE",
            "ALTER TABLE user_positions ADD COLUMN IF NOT EXISTS size_remaining     FLOAT DEFAULT 1.0",
            "ALTER TABLE user_positions ADD COLUMN IF NOT EXISTS partial_exit_price FLOAT",
            "ALTER TABLE user_positions ADD COLUMN IF NOT EXISTS partial_exit_at    TIMESTAMPTZ",
        ]
        check_index = """
            SELECT 1 FROM pg_indexes
            WHERE indexname = 'idx_signals_ticker_date'
        """
        dedup_sql = """
            DELETE FROM signals
            WHERE id NOT IN (
                SELECT DISTINCT ON (ticker, DATE(signal_date)) id
                FROM   signals
                ORDER  BY ticker, DATE(signal_date), score DESC, id DESC
            )
        """
        create_index = """
            CREATE UNIQUE INDEX idx_signals_ticker_date
            ON signals(ticker, DATE(signal_date))
        """

        # --- Step 1: each column in its own transaction ---
        for alter_sql in add_columns:
            try:
                conn = self.get_conn()
                with conn.cursor() as cur:
                    cur.execute("SET LOCAL lock_timeout = '5s'")
                    cur.execute(alter_sql)
                conn.commit()
            except Exception as exc:
                logger.warning("ALTER TABLE atlandı (%s): %s", alter_sql.split()[-1], exc)
                self._rollback()

        # --- Step 2: unique index (one-time, skipped if already exists) ---
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(check_index)
                index_exists = cur.fetchone() is not None

            if not index_exists:
                with conn.cursor() as cur:
                    cur.execute("SET LOCAL lock_timeout = '15s'")
                    cur.execute(dedup_sql)
                    deleted = cur.rowcount
                    if deleted:
                        logger.info("Duplicate sinyal temizlendi: %d satır silindi.", deleted)
                    cur.execute(create_index)
                conn.commit()
                logger.info("Unique index oluşturuldu: idx_signals_ticker_date")

            logger.info("Schema migration tamamlandı.")
        except Exception as exc:
            logger.warning("Index migration atlandı: %s", exc)
            self._rollback()

    # ------------------------------------------------------------------ signals

    @safe_db_operation
    def save_signal(self, signal: SignalResult, analysis: AIAnalysis | None = None) -> int | None:
        best_p = signal.best_pattern
        sql = """
            INSERT INTO signals (
                ticker, signal_date, signal_type, score,
                rsi, macd, close, ema20, ema50, atr,
                volume_ratio, stop_loss, hedef_1, hedef_2,
                risk_odul, sent_telegram, outcome,
                pattern, pattern_confidence, mtf_confirmation,
                golden_cross, death_cross
            ) VALUES (
                %(ticker)s, %(signal_date)s, %(signal_type)s, %(score)s,
                %(rsi)s, %(macd)s, %(close)s, %(ema20)s, %(ema50)s, %(atr)s,
                %(volume_ratio)s, %(stop_loss)s, %(target_1)s, %(target_2)s,
                %(risk_reward)s, TRUE, 'open',
                %(pattern)s, %(pattern_confidence)s, %(mtf_confirmation)s,
                %(golden_cross)s, %(death_cross)s
            )
            ON CONFLICT (ticker, DATE(signal_date))
            DO UPDATE SET
                score              = EXCLUDED.score,
                signal_type        = EXCLUDED.signal_type,
                rsi                = EXCLUDED.rsi,
                macd               = EXCLUDED.macd,
                close              = EXCLUDED.close,
                stop_loss          = EXCLUDED.stop_loss,
                hedef_1            = EXCLUDED.hedef_1,
                hedef_2            = EXCLUDED.hedef_2,
                risk_odul          = EXCLUDED.risk_odul,
                volume_ratio       = EXCLUDED.volume_ratio,
                atr                = EXCLUDED.atr,
                pattern            = EXCLUDED.pattern,
                pattern_confidence = EXCLUDED.pattern_confidence,
                mtf_confirmation   = EXCLUDED.mtf_confirmation,
                golden_cross       = EXCLUDED.golden_cross,
                death_cross        = EXCLUDED.death_cross,
                updated_at         = NOW()
            WHERE  EXCLUDED.score > signals.score
            RETURNING id, (xmax = 0) AS inserted;
        """
        row = {
            "ticker":             signal.ticker,
            "signal_date":        date.today(),   # her zaman işlem günü, bar tarihine güvenme
            "signal_type":        signal.signal_type,
            "score":              signal.score,
            "rsi":                signal.rsi,
            "macd":               signal.macd,
            "close":              signal.close,
            "ema20":              signal.ema20,
            "ema50":              signal.ema50,
            "atr":                signal.atr,
            "volume_ratio":       signal.volume_ratio,
            "stop_loss":          signal.stop_loss,
            "target_1":           signal.target_1,
            "target_2":           signal.target_2,
            "risk_reward":        signal.risk_reward,
            "pattern":            best_p.pattern    if best_p else None,
            "pattern_confidence": best_p.confidence if best_p else None,
            "mtf_confirmation":   signal.mtf_confirmation or None,
            "golden_cross":       signal.golden_cross,
            "death_cross":        signal.death_cross,
        }
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(sql, row)
                result = cur.fetchone()
            conn.commit()
            if result:
                row_id, is_new = result[0], bool(result[1])
                action = "eklendi" if is_new else "güncellendi (yüksek skor)"
                logger.info("Signal %s: %s score=%.1f (id=%d)",
                            action, signal.ticker, signal.score, row_id)
                return {"id": row_id, "is_new": is_new}
            # Conflict: existing score was already higher — skip entirely
            logger.info("Signal atlandı (mevcut skor daha yüksek): %s score=%.1f",
                        signal.ticker, signal.score)
            return {"id": None, "is_new": False}
        except Exception as exc:
            logger.error("save_signal hatası: %s", exc)
            self._rollback()
            return None

    @safe_db_operation
    def get_open_signals(self) -> list[dict]:
        sql = """
            SELECT id AS signal_id, ticker, signal_date,
                   close AS entry_price, stop_loss, hedef_1, hedef_2
            FROM   signals
            WHERE  outcome = 'open'
              AND  signal_date >= CURRENT_DATE - INTERVAL '15 days'
            ORDER  BY signal_date DESC;
        """
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql)
                return [dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.error("get_open_signals hatası: %s", exc)
            return []

    @safe_db_operation
    def update_signal_outcome(
        self,
        signal_id:     int,
        current_price: float,
        stop_loss:     float | None,
        target_1:      float | None,
        target_2:      float | None,
    ) -> None:
        """
        Evaluate outcome for an open signal and persist to DB.

        Outcome priority:
          1. stop_loss hit  → loss        (exit at current_price)
          2. hedef_2 hit    → win         (exit at target_2)
          3. hedef_1 hit    → partial_win (exit at target_1)
          4. still open     → pct_return updated, no exit recorded
        """
        sql_get = """
            SELECT close AS entry_price, signal_date
            FROM   signals WHERE id = %s AND outcome = 'open';
        """
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql_get, (signal_id,))
                row = cur.fetchone()
            if not row:
                return

            entry      = float(row["entry_price"]) if row["entry_price"] else None
            signal_day = row["signal_date"]
            days_held  = (date.today() - signal_day).days

            if not entry:
                return

            # Determine outcome
            if stop_loss and current_price <= stop_loss:
                outcome    = "loss"
                exit_price = round(current_price, 2)
                pct_return = round((current_price - entry) / entry * 100, 4)
            elif target_2 and current_price >= target_2:
                outcome    = "win"
                exit_price = round(target_2, 2)
                pct_return = round((target_2 - entry) / entry * 100, 4)
            elif target_1 and current_price >= target_1:
                outcome    = "partial_win"
                exit_price = round(target_1, 2)
                pct_return = round((target_1 - entry) / entry * 100, 4)
            elif days_held >= _SIGNAL_HOLD_DAYS:
                # Time-based close
                pct_return = round((current_price - entry) / entry * 100, 4)
                outcome = ("win" if pct_return >= 2.0
                           else "loss" if pct_return <= -2.0
                           else "neutral")
                exit_price = round(current_price, 2)
            else:
                # Still open — update running pct_return only
                pct_return = round((current_price - entry) / entry * 100, 4)
                sql_upd = """
                    UPDATE signals
                    SET pct_return = %s, updated_at = NOW()
                    WHERE id = %s AND outcome = 'open';
                """
                with conn.cursor() as cur:
                    cur.execute(sql_upd, (pct_return, signal_id))
                conn.commit()
                return

            sql_upd = """
                UPDATE signals
                SET outcome    = %s,
                    exit_price = %s,
                    exit_date  = CURRENT_DATE,
                    pct_return = %s,
                    updated_at = NOW()
                WHERE id = %s AND outcome = 'open';
            """
            with conn.cursor() as cur:
                cur.execute(sql_upd, (outcome, exit_price, pct_return, signal_id))
            conn.commit()
            logger.info(
                "Sinyal güncellendi: id=%d outcome=%s pct=%.2f%%",
                signal_id, outcome, pct_return,
            )
        except Exception as exc:
            logger.error("update_signal_outcome hatası: %s", exc)
            self._rollback()

    # ------------------------------------------------------------------ scan_runs

    @safe_db_operation
    def save_scan_run(self, scan_run: ScanRun) -> int | None:
        sql = """
            INSERT INTO scan_runs (
                universe, total_scanned, strong_count, watch_count,
                sent_count, duration_sec
            ) VALUES ('BIST30', %s, %s, %s, %s, %s)
            RETURNING id;
        """
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(sql, (
                    scan_run.stocks_scanned,
                    scan_run.strong_signals,
                    scan_run.signals_found,
                    scan_run.sent_count,
                    scan_run.duration_seconds,
                ))
                row_id = cur.fetchone()[0]
            conn.commit()
            return row_id
        except Exception as exc:
            logger.error("save_scan_run hatası: %s", exc)
            self._rollback()
            return None

    # ------------------------------------------------------------------ watchlist

    @safe_db_operation
    def add_to_watchlist(self, ticker: str, score: float, signal_type: str, source: str = "AUTO") -> None:
        sql = """
            INSERT INTO watchlist (ticker, source, last_score, last_signal_type, last_checked)
            VALUES (%s, %s, %s, %s, NOW())
            ON CONFLICT (ticker) DO UPDATE SET
                last_score       = EXCLUDED.last_score,
                last_signal_type = EXCLUDED.last_signal_type,
                last_checked     = NOW(),
                low_score_count  = 0,
                status           = CASE
                    WHEN watchlist.status = 'PROMOTED' THEN 'PROMOTED'
                    ELSE 'ACTIVE'
                END
            WHERE watchlist.status != 'PROMOTED';
        """
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(sql, (ticker, source, score, signal_type))
            conn.commit()
        except Exception as exc:
            logger.error("add_to_watchlist hatası: %s", exc)
            self._rollback()

    @safe_db_operation
    def get_watchlist(self) -> list[dict]:
        sql = """
            SELECT id, ticker, added_at, source,
                   last_score, last_signal_type, last_checked,
                   status, low_score_count
            FROM   watchlist
            WHERE  status = 'ACTIVE'
            ORDER  BY last_score DESC, added_at DESC;
        """
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql)
                return [dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.error("get_watchlist hatası: %s", exc)
            return []

    @safe_db_operation
    def update_watchlist_score(self, ticker: str, new_score: float, signal_type: str) -> bool:
        if new_score >= _WATCH_THRESHOLD:
            self.add_to_watchlist(ticker, new_score, signal_type)
            return False

        sql_inc = """
            UPDATE watchlist
            SET    last_score       = %s,
                   last_signal_type = %s,
                   last_checked     = NOW(),
                   low_score_count  = low_score_count + 1,
                   status           = CASE
                       WHEN low_score_count + 1 >= %s THEN 'REMOVED'
                       ELSE status
                   END
            WHERE  ticker = %s AND status = 'ACTIVE'
            RETURNING status, low_score_count;
        """
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(sql_inc, (new_score, signal_type, _LOW_SCORE_LIMIT, ticker))
                row = cur.fetchone()
            conn.commit()
            if row and row[0] == "REMOVED":
                logger.info("Watchlist'ten çıkarıldı: %s", ticker)
                return True
            return False
        except Exception as exc:
            logger.error("update_watchlist_score hatası: %s", exc)
            self._rollback()
            return False

    @safe_db_operation
    def promote_from_watchlist(self, ticker: str) -> None:
        sql = """
            UPDATE watchlist SET status = 'PROMOTED', last_checked = NOW()
            WHERE ticker = %s AND status = 'ACTIVE';
        """
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(sql, (ticker,))
            conn.commit()
            logger.info("Watchlist promoted: %s", ticker)
        except Exception as exc:
            logger.error("promote_from_watchlist hatası: %s", exc)
            self._rollback()

    @safe_db_operation
    def remove_from_watchlist(self, ticker: str, reason: str = "") -> None:
        sql = """
            UPDATE watchlist SET status = 'REMOVED', last_checked = NOW()
            WHERE ticker = %s AND status = 'ACTIVE';
        """
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(sql, (ticker,))
            conn.commit()
            logger.info("Watchlist removed: %s (%s)", ticker, reason or "manual")
        except Exception as exc:
            logger.error("remove_from_watchlist hatası: %s", exc)
            self._rollback()

    # ------------------------------------------------------------------ positions

    @safe_db_operation
    def create_position(
        self,
        signal_id:   int,
        ticker:      str,
        stop:        float,
        target1:     float,
        target2:     float,
        strategy:    str,
        atr:         float = 0.0,
    ) -> int | None:
        sql = """
            INSERT INTO user_positions
                (signal_id, ticker, stop_loss, target_1, target_2, strategy,
                 atr_at_entry, exit_state, size_remaining)
            VALUES (%s, %s, %s, %s, %s, %s, %s, 'OPEN', 1.0)
            ON CONFLICT DO NOTHING
            RETURNING id;
        """
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(sql, (signal_id, ticker, stop, target1, target2, strategy, atr))
                row = cur.fetchone()
            conn.commit()
            return row[0] if row else None
        except Exception as exc:
            logger.error("create_position hatası: %s", exc)
            self._rollback()
            return None

    @safe_db_operation
    def confirm_position(
        self,
        signal_id:   int,
        status:      str,
        entry_price: float | None = None,
    ) -> bool:
        """status: entered / watching / skipped"""
        sql = """
            UPDATE user_positions
            SET status       = %s,
                entry_price  = COALESCE(%s, entry_price),
                confirmed_at = NOW()
            WHERE signal_id = %s AND status NOT IN ('entered', 'skipped')
        """
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(sql, (status, entry_price, signal_id))
                updated = cur.rowcount
            conn.commit()
            return updated > 0
        except Exception as exc:
            logger.error("confirm_position hatası: %s", exc)
            self._rollback()
            return False

    @safe_db_operation
    def get_active_positions(self) -> list[dict]:
        """status='entered' olan pozisyonlar."""
        sql = """
            SELECT id, signal_id, ticker, status,
                   entry_price, stop_loss, target_1, target_2,
                   strategy, confirmed_at, created_at,
                   atr_at_entry, stop_level, exit_state,
                   partial_exit_done, size_remaining
            FROM   user_positions
            WHERE  status = 'entered'
            ORDER  BY confirmed_at ASC;
        """
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql)
                return [dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.error("get_active_positions hatası: %s", exc)
            return []

    @safe_db_operation
    def close_position(
        self,
        position_id: int,
        exit_price:  float,
        outcome:     str,
    ) -> bool:
        sql = """
            UPDATE user_positions
            SET exit_price  = %s,
                outcome     = %s,
                status      = 'closed',
                closed_at   = NOW(),
                pct_return  = ROUND(CAST((%s - entry_price) / entry_price * 100 AS NUMERIC), 4)
            WHERE id = %s AND status = 'entered'
        """
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(sql, (exit_price, outcome, exit_price, position_id))
                updated = cur.rowcount
            conn.commit()
            return updated > 0
        except Exception as exc:
            logger.error("close_position hatası: %s", exc)
            self._rollback()
            return False

    @safe_db_operation
    def update_position_state(
        self,
        position_id: int,
        exit_state:  str,
        stop_level:  float,
    ) -> bool:
        """Update exit state machine fields for a live position (no close)."""
        sql = """
            UPDATE user_positions
            SET exit_state = %s,
                stop_level = %s
            WHERE id = %s AND status = 'entered'
        """
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(sql, (exit_state, stop_level, position_id))
                updated = cur.rowcount
            conn.commit()
            return updated > 0
        except Exception as exc:
            logger.error("update_position_state hatası: %s", exc)
            self._rollback()
            return False

    @safe_db_operation
    def record_partial_exit(
        self,
        position_id:   int,
        partial_price: float,
    ) -> bool:
        """Record a 50 % partial close on day 3 without closing the position."""
        sql = """
            UPDATE user_positions
            SET partial_exit_done  = TRUE,
                partial_exit_price = %s,
                partial_exit_at    = NOW(),
                size_remaining     = 0.5
            WHERE id = %s AND status = 'entered' AND partial_exit_done = FALSE
        """
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute(sql, (partial_price, position_id))
                updated = cur.rowcount
            conn.commit()
            return updated > 0
        except Exception as exc:
            logger.error("record_partial_exit hatası: %s", exc)
            self._rollback()
            return False

    @safe_db_operation
    def get_position_by_signal(self, signal_id: int) -> dict | None:
        sql = """
            SELECT p.*, s.close
            FROM   user_positions p
            JOIN   signals s ON s.id = p.signal_id
            WHERE  p.signal_id = %s
            LIMIT  1;
        """
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, (signal_id,))
                row = cur.fetchone()
                return dict(row) if row else None
        except Exception as exc:
            logger.error("get_position_by_signal hatası: %s", exc)
            return None

    # ------------------------------------------------------------------ stats

    @safe_db_operation
    def get_weekly_summary(self) -> dict:
        sql = """
            SELECT
                COUNT(*) FILTER (WHERE signal_date >= CURRENT_DATE - 7 AND sent_telegram = TRUE)                    AS week_total,
                COUNT(*) FILTER (WHERE signal_date >= CURRENT_DATE - 7 AND outcome != 'open' AND sent_telegram = TRUE) AS week_resolved,
                COUNT(*) FILTER (WHERE signal_date >= CURRENT_DATE - 7 AND outcome = 'win')                         AS week_wins,
                COUNT(*) FILTER (WHERE signal_date >= CURRENT_DATE - 7 AND outcome = 'loss')                        AS week_losses,
                AVG(pct_return) FILTER (WHERE signal_date >= CURRENT_DATE - 7 AND pct_return IS NOT NULL)           AS week_avg_return,
                COUNT(*) FILTER (WHERE sent_telegram = TRUE)                                                         AS all_total,
                COUNT(*) FILTER (WHERE outcome = 'win')                                                              AS all_wins,
                AVG(pct_return) FILTER (WHERE pct_return IS NOT NULL)                                               AS all_avg_return
            FROM signals;
        """
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql)
                return dict(cur.fetchone())
        except Exception as exc:
            logger.error("get_weekly_summary hatası: %s", exc)
            return {}

    @safe_db_operation
    def get_system_stats(self) -> dict:
        sql = """
            SELECT
                (SELECT run_at       FROM scan_runs ORDER BY id DESC LIMIT 1) AS last_scan_time,
                (SELECT duration_sec FROM scan_runs ORDER BY id DESC LIMIT 1) AS last_scan_duration,
                (SELECT COUNT(*) FROM signals WHERE signal_date = CURRENT_DATE)                              AS today_signals,
                (SELECT COUNT(*) FROM watchlist WHERE status = 'ACTIVE')                                     AS watchlist_count,
                (SELECT COUNT(*) FROM signals)                                                                AS total_signals,
                (SELECT COUNT(*) FROM signals WHERE outcome = 'open')                                        AS open_positions,
                (SELECT COUNT(*) FROM signals WHERE outcome = 'win' AND signal_date >= CURRENT_DATE - 7)     AS week_wins,
                (SELECT COUNT(*) FROM signals WHERE outcome != 'open' AND signal_date >= CURRENT_DATE - 7)   AS week_resolved;
        """
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql)
                return dict(cur.fetchone())
        except Exception as exc:
            logger.error("get_system_stats hatası: %s", exc)
            return {}

    # ------------------------------------------------------------------ API queries

    # Shared column list used by all signal-fetch queries.
    # ensure_schema() adds pattern/mtf_confirmation/golden_cross/death_cross
    # before these queries run, so we can reference them directly.
    _SIG_COLS = """
        id, ticker, signal_date::text, signal_type, score,
        close, stop_loss, hedef_1, hedef_2, risk_odul,
        rsi, volume_ratio, atr, ema20, ema50,
        outcome, pct_return, exit_price, exit_date::text,
        pattern, pattern_confidence, mtf_confirmation,
        NULL::text AS ai_reasoning
    """

    @safe_db_operation
    def get_signals(
        self,
        limit: int = 50,
        status: str | None = None,
        ticker: str | None = None,
        days: int = 30,
    ) -> list[dict]:
        from datetime import date, timedelta
        since  = date.today() - timedelta(days=int(days))
        parts  = ["signal_date >= %s"]
        params: list = [since]
        if status:
            parts.append("outcome = %s")
            params.append(status.lower())
        if ticker:
            parts.append("ticker = %s")
            params.append(ticker.upper())
        params.append(int(limit))
        sql = f"""
            SELECT {self._SIG_COLS}
            FROM   signals
            WHERE  {' AND '.join(parts)}
            ORDER  BY signal_date DESC, id DESC
            LIMIT  %s
        """
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, params)
                return [dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.error("get_signals hatası: %s", exc)
            return []

    @safe_db_operation
    def get_signal_by_id(self, signal_id: int) -> dict | None:
        sql = f"SELECT {self._SIG_COLS} FROM signals WHERE id = %s"
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, (signal_id,))
                row = cur.fetchone()
                return dict(row) if row else None
        except Exception as exc:
            logger.error("get_signal_by_id hatası: %s", exc)
            return None

    @safe_db_operation
    def get_ticker_history(self, ticker: str) -> list[dict]:
        sql = f"""
            SELECT {self._SIG_COLS}
            FROM   signals
            WHERE  ticker = %s
            ORDER  BY signal_date DESC, id DESC
        """
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, (ticker.upper(),))
                return [dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.error("get_ticker_history hatası: %s", exc)
            return []

    @safe_db_operation
    def get_signals_after(self, last_id: int) -> list[dict]:
        """Return up to 10 signals inserted after last_id (for WebSocket push)."""
        sql = f"""
            SELECT {self._SIG_COLS}
            FROM   signals
            WHERE  id > %s AND sent_telegram = TRUE
            ORDER  BY id ASC
            LIMIT  10
        """
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, (last_id,))
                return [dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.error("get_signals_after hatası: %s", exc)
            return []

    @safe_db_operation
    def get_signals_for_analysis(self, days: int = 7) -> list[dict]:
        """Kapalı sinyalleri analiz için döndür (win/loss/partial_win)."""
        sql = """
            SELECT
                id, ticker, signal_type, score, rsi, macd,
                volume_ratio, pattern, pattern_confidence,
                mtf_confirmation, golden_cross, death_cross,
                outcome, COALESCE(pct_return, 0) AS pct_return,
                signal_date::text, created_at::text
            FROM signals
            WHERE signal_date >= CURRENT_DATE - %s::int * INTERVAL '1 day'
              AND outcome IN ('win', 'loss', 'partial_win', 'neutral')
            ORDER BY signal_date DESC
        """
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, (days,))
                return [dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.error("get_signals_for_analysis hatası: %s", exc)
            return []

    @safe_db_operation
    def get_signals_summary(self, days: int = 7) -> list[dict]:
        """Son N günün sinyal özetini döndür."""
        sql = """
            SELECT
                id, ticker, signal_date::text, signal_type, score,
                close AS entry, stop_loss, hedef_1, hedef_2,
                outcome, COALESCE(pct_return, 0) AS pct_return
            FROM signals
            WHERE signal_date >= CURRENT_DATE - %s::int * INTERVAL '1 day'
            ORDER BY signal_date DESC, score DESC
        """
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, (days,))
                return [dict(r) for r in cur.fetchall()]
        except Exception as exc:
            logger.error("get_signals_summary hatası: %s", exc)
            return []

    def get_performance(self) -> dict:
        """All-time performance stats + monthly breakdown for the dashboard."""
        sql_stats = """
            SELECT
                COUNT(*) FILTER (WHERE sent_telegram = TRUE)              AS total_signals,
                COUNT(*) FILTER (WHERE outcome = 'win')                   AS wins,
                COUNT(*) FILTER (WHERE outcome IN ('win','loss','neutral'))AS resolved,
                AVG(pct_return) FILTER (WHERE pct_return IS NOT NULL)     AS avg_return,
                (SELECT ticker FROM signals
                 ORDER BY pct_return DESC NULLS LAST LIMIT 1)             AS best_signal,
                (SELECT ticker FROM signals WHERE pct_return < 0
                 ORDER BY pct_return ASC  NULLS LAST LIMIT 1)             AS worst_signal
            FROM signals;
        """
        sql_monthly = """
            SELECT
                TO_CHAR(signal_date, 'YYYY-MM')                               AS month,
                COUNT(*)                                                        AS total,
                COUNT(*) FILTER (WHERE outcome = 'win')                         AS wins,
                COUNT(*) FILTER (WHERE outcome = 'loss')                        AS losses,
                COALESCE(AVG(pct_return) FILTER (WHERE pct_return IS NOT NULL), 0) AS avg_return
            FROM   signals
            WHERE  sent_telegram = TRUE
            GROUP  BY TO_CHAR(signal_date, 'YYYY-MM')
            ORDER  BY month ASC
            LIMIT  12;
        """
        _empty = {
            "total_signals": 0, "win_rate": 0.0, "avg_return": 0.0,
            "best_signal": None, "worst_signal": None, "monthly_breakdown": [],
        }
        try:
            conn = self.get_conn()
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql_stats)
                row = dict(cur.fetchone())
                cur.execute(sql_monthly)
                monthly = [dict(r) for r in cur.fetchall()]

            wins     = int(row.get("wins") or 0)
            resolved = int(row.get("resolved") or 0)
            return {
                "total_signals":    int(row.get("total_signals") or 0),
                "win_rate":         round(wins / resolved, 4) if resolved else 0.0,
                "avg_return":       round(float(row.get("avg_return") or 0), 2),
                "best_signal":      row.get("best_signal"),
                "worst_signal":     row.get("worst_signal"),
                "monthly_breakdown": [
                    {
                        "month":      str(r["month"]),
                        "total":      int(r["total"] or 0),
                        "wins":       int(r["wins"] or 0),
                        "losses":     int(r["losses"] or 0),
                        "avg_return": round(float(r["avg_return"] or 0), 2),
                    }
                    for r in monthly
                ],
            }
        except Exception as exc:
            logger.error("get_performance hatası: %s", exc)
            return _empty

    # ------------------------------------------------------------------ health

    def health_check(self) -> bool:
        """Return True if the database is reachable (SELECT 1)."""
        try:
            conn = self.get_conn()
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            logger.debug("DB health check: OK")
            return True
        except Exception as exc:
            logger.error("DB health check failed: %s", exc)
            self._reset_conn()
            return False

    # ------------------------------------------------------------------ private

    def _rollback(self) -> None:
        try:
            if self._conn and not self._conn.closed:
                self._conn.rollback()
        except Exception:
            pass

    def _reset_conn(self) -> None:
        """Close the current connection and clear the reference so the next
        call to get_conn() creates a fresh one."""
        try:
            if self._conn and not self._conn.closed:
                self._conn.rollback()
                self._conn.close()
        except Exception:
            pass
        self._conn = None
