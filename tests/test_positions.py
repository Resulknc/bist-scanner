"""Unit tests for user_positions DB methods in services/database.py"""
from unittest.mock import MagicMock, patch, call
import pytest

from services.database import DatabaseService


def _make_db() -> DatabaseService:
    db = DatabaseService.__new__(DatabaseService)
    db._url  = "postgresql://test"
    db._conn = None
    return db


def _mock_conn(fetchone=None, fetchall=None, rowcount=1):
    """Build a mock psycopg2 connection that returns preset results."""
    cur  = MagicMock()
    cur.__enter__ = lambda s: s
    cur.__exit__  = MagicMock(return_value=False)
    cur.fetchone  = MagicMock(return_value=fetchone)
    cur.fetchall  = MagicMock(return_value=fetchall or [])
    cur.rowcount  = rowcount

    conn = MagicMock()
    conn.closed   = False
    conn.cursor   = MagicMock(return_value=cur)
    conn.commit   = MagicMock()
    conn.rollback = MagicMock()
    return conn, cur


# ------------------------------------------------------------------ create_position

def test_create_position():
    db   = _make_db()
    conn, cur = _mock_conn(fetchone=(42,))
    db._conn = conn

    result = db.create_position(
        signal_id=1, ticker="THYAO.IS",
        stop=95.0, target1=105.0, target2=115.0, strategy="swing",
    )

    assert result == 42
    conn.commit.assert_called_once()


def test_create_position_conflict_returns_none():
    """ON CONFLICT DO NOTHING — fetchone returns None."""
    db   = _make_db()
    conn, cur = _mock_conn(fetchone=None)
    db._conn = conn

    result = db.create_position(
        signal_id=1, ticker="THYAO.IS",
        stop=95.0, target1=105.0, target2=115.0, strategy="swing",
    )

    assert result is None


# ------------------------------------------------------------------ confirm_position

def test_confirm_position_entered():
    db   = _make_db()
    conn, cur = _mock_conn(rowcount=1)
    db._conn = conn

    ok = db.confirm_position(signal_id=1, status="entered", entry_price=100.5)

    assert ok is True
    conn.commit.assert_called_once()
    # entry_price must be passed in execute args
    args = cur.execute.call_args[0][1]
    assert args[0] == "entered"
    assert args[1] == 100.5
    assert args[2] == 1


def test_confirm_position_skipped():
    db   = _make_db()
    conn, cur = _mock_conn(rowcount=1)
    db._conn = conn

    ok = db.confirm_position(signal_id=5, status="skipped")

    assert ok is True
    args = cur.execute.call_args[0][1]
    assert args[0] == "skipped"
    assert args[1] is None   # no entry_price


# ------------------------------------------------------------------ close_position

def test_close_position_win():
    db   = _make_db()
    conn, cur = _mock_conn(rowcount=1)
    db._conn = conn

    ok = db.close_position(position_id=7, exit_price=115.0, outcome="win")

    assert ok is True
    conn.commit.assert_called_once()
    args = cur.execute.call_args[0][1]
    assert args[0] == 115.0    # exit_price
    assert args[1] == "win"


def test_close_position_loss():
    db   = _make_db()
    conn, cur = _mock_conn(rowcount=1)
    db._conn = conn

    ok = db.close_position(position_id=8, exit_price=90.0, outcome="loss")

    assert ok is True
    args = cur.execute.call_args[0][1]
    assert args[1] == "loss"


# ------------------------------------------------------------------ get_active_positions

def test_get_active_positions_only_entered():
    """get_active_positions should query status='entered' only (via SQL)."""
    db   = _make_db()
    row  = {
        "id": 3, "signal_id": 10, "ticker": "SISE.IS", "status": "entered",
        "entry_price": 100.0, "stop_loss": 95.0, "target_1": 108.0,
        "target_2": 116.0, "strategy": "swing", "confirmed_at": None,
        "created_at": None,
    }

    conn = MagicMock()
    conn.closed = False
    conn.commit = MagicMock()

    cur = MagicMock()
    cur.__enter__ = lambda s: s
    cur.__exit__  = MagicMock(return_value=False)
    cur.fetchall  = MagicMock(return_value=[row])
    conn.cursor   = MagicMock(return_value=cur)
    db._conn = conn

    results = db.get_active_positions()

    assert len(results) == 1
    assert results[0]["status"] == "entered"
    # Verify SQL contains status = 'entered'
    sql_called = cur.execute.call_args[0][0]
    assert "status = 'entered'" in sql_called
