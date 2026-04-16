"""
tests/test_exit_logic.py — Pure unit tests for core/exit_logic.py

No DB, no network — only the state machine logic.
"""
import pytest
from core.exit_logic import (
    DAY_HARD_EXIT,
    DAY_PARTIAL_EXIT,
    ExitState,
    PositionState,
    evaluate_exit,
    initial_state,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _pos(
    entry: float = 100.0,
    atr:   float = 2.0,
    days:  int   = 1,
    state: ExitState = ExitState.OPEN,
    stop:  float | None = None,
    partial_done: bool = False,
    size_remaining: float = 1.0,
) -> PositionState:
    if stop is None:
        stop = entry - 2.0 * atr      # INITIAL_STOP_MULT = 2.0
    return PositionState(
        entry_price       = entry,
        atr               = atr,
        stop_level        = stop,
        exit_state        = state,
        days_held         = days,
        size_remaining    = size_remaining,
        partial_exit_done = partial_done,
    )


# ── Rule 1: Stop hit ──────────────────────────────────────────────────────────

def test_stop_hit_on_day1_returns_loss():
    pos = _pos(entry=100.0, atr=2.0)
    # stop = 96.0; low goes below it
    d = evaluate_exit(pos, current_price=95.0, day_high=98.0, day_low=95.0)
    assert d.action == "full_close"
    assert d.outcome == "loss"
    assert d.exit_price == pytest.approx(96.0)
    assert "stop_hit" in d.reason


def test_stop_hit_above_entry_is_neutral():
    # Stop was moved to breakeven (entry = 100), then low hits it
    pos = _pos(entry=100.0, atr=2.0, state=ExitState.BREAKEVEN, stop=100.0)
    d = evaluate_exit(pos, current_price=99.0, day_high=101.0, day_low=99.0)
    assert d.action == "full_close"
    assert d.outcome == "neutral"


def test_stop_not_hit_when_low_above_stop():
    pos = _pos(entry=100.0, atr=2.0)   # stop = 96
    d = evaluate_exit(pos, current_price=97.0, day_high=98.0, day_low=96.5)
    assert d.action != "full_close"


# ── Rule 2: Day-5 hard exit ───────────────────────────────────────────────────

def test_day5_hard_exit_in_profit():
    pos = _pos(entry=100.0, atr=2.0, days=DAY_HARD_EXIT)
    d = evaluate_exit(pos, current_price=103.0, day_high=104.0, day_low=101.0)
    assert d.action == "full_close"
    assert d.outcome == "win"
    assert f"day{DAY_HARD_EXIT}_timeout" in d.reason


def test_day5_hard_exit_in_loss():
    pos = _pos(entry=100.0, atr=2.0, days=DAY_HARD_EXIT, stop=90.0)
    d = evaluate_exit(pos, current_price=98.0, day_high=99.0, day_low=97.0)
    assert d.action == "full_close"
    assert d.outcome == "loss"


def test_day5_hard_exit_takes_priority_over_trailing():
    # Even with TRAILING state, day-5 should close
    pos = _pos(entry=100.0, atr=2.0, days=DAY_HARD_EXIT, state=ExitState.TRAILING)
    d = evaluate_exit(pos, current_price=105.0, day_high=106.0, day_low=103.0)
    assert d.action == "full_close"
    assert f"day{DAY_HARD_EXIT}_timeout" in d.reason


# ── Rule 3: Day-3 partial exit ────────────────────────────────────────────────

def test_day3_partial_when_in_profit():
    pos = _pos(entry=100.0, atr=2.0, days=DAY_PARTIAL_EXIT)
    d = evaluate_exit(pos, current_price=102.0, day_high=103.0, day_low=99.0)
    assert d.action == "partial_close"
    assert d.close_fraction == 0.5
    assert d.outcome == "partial_win"
    assert f"day{DAY_PARTIAL_EXIT}_partial" in d.reason


def test_day3_no_partial_when_at_loss():
    pos = _pos(entry=100.0, atr=2.0, days=DAY_PARTIAL_EXIT, stop=90.0)
    d = evaluate_exit(pos, current_price=98.0, day_high=99.0, day_low=97.0)
    assert d.action != "partial_close"


def test_day3_partial_only_once():
    pos = _pos(entry=100.0, atr=2.0, days=DAY_PARTIAL_EXIT, partial_done=True)
    d = evaluate_exit(pos, current_price=103.0, day_high=104.0, day_low=101.0)
    assert d.action != "partial_close"


def test_day3_stop_wins_over_partial():
    """If day_low <= stop on day 3, stop takes priority (Rule 1 > Rule 3)."""
    pos = _pos(entry=100.0, atr=2.0, days=DAY_PARTIAL_EXIT)
    # stop = 96, low = 95 → stop hit
    d = evaluate_exit(pos, current_price=103.0, day_high=103.0, day_low=95.0)
    assert d.action == "full_close"
    assert "stop_hit" in d.reason


# ── Rule 4: Trailing stop activation ─────────────────────────────────────────

def test_trailing_activates_when_high_reaches_trigger():
    # trail trigger = entry + 1×ATR = 100 + 2 = 102
    pos = _pos(entry=100.0, atr=2.0)
    d = evaluate_exit(pos, current_price=102.5, day_high=102.5, day_low=100.5)
    assert d.action == "update_stop"
    assert d.exit_state == ExitState.TRAILING
    # new_stop = day_high − 1.5×ATR = 102.5 − 3 = 99.5
    assert d.new_stop == pytest.approx(99.5)
    assert "trailing_activated" in d.reason


def test_trailing_activates_from_breakeven_state():
    pos = _pos(entry=100.0, atr=2.0, state=ExitState.BREAKEVEN, stop=100.0)
    d = evaluate_exit(pos, current_price=102.5, day_high=103.0, day_low=101.0)
    assert d.exit_state == ExitState.TRAILING


def test_trailing_stop_never_below_current_stop():
    """
    If the trail formula gives a stop lower than the existing stop,
    the stop must not move backward.
    """
    # Existing stop = 100 (breakeven), ATR = 2
    pos = _pos(entry=100.0, atr=2.0, state=ExitState.OPEN, stop=98.0)
    # day_high = 102.2 → candidate = 102.2 − 3 = 99.2 < existing stop 98? No, 99.2 > 98
    # Let's set existing stop high enough: 100
    pos.stop_level = 100.0
    pos.exit_state = ExitState.OPEN
    # high = 102.1 → candidate = 102.1 − 3 = 99.1 < 100 → should clamp to 100
    d = evaluate_exit(pos, current_price=102.1, day_high=102.1, day_low=100.5)
    if d.action == "update_stop":
        assert d.new_stop >= 100.0


# ── Rule 5: Trailing updates ──────────────────────────────────────────────────

def test_trailing_updates_as_price_rises():
    # Already in TRAILING state, stop = 99.5
    pos = _pos(entry=100.0, atr=2.0, state=ExitState.TRAILING, stop=99.5)
    # new high = 105 → candidate = 105 − 3 = 102 > 99.5 → update
    d = evaluate_exit(pos, current_price=104.0, day_high=105.0, day_low=102.0)
    assert d.action == "update_stop"
    assert d.new_stop == pytest.approx(102.0)


def test_trailing_does_not_move_backward():
    pos = _pos(entry=100.0, atr=2.0, state=ExitState.TRAILING, stop=102.0)
    # low high → candidate = 103 − 3 = 100 < 102 → no update
    d = evaluate_exit(pos, current_price=102.5, day_high=103.0, day_low=101.0)
    # Either action="none" or stop stays >= 102
    if d.action == "update_stop":
        assert d.new_stop >= 102.0


# ── Rule 6: Breakeven ─────────────────────────────────────────────────────────

def test_breakeven_sets_stop_to_entry():
    # breakeven trigger = entry + 0.5×ATR = 100 + 1 = 101
    pos = _pos(entry=100.0, atr=2.0)
    d = evaluate_exit(pos, current_price=101.5, day_high=101.5, day_low=99.5)
    assert d.action == "update_stop"
    assert d.exit_state == ExitState.BREAKEVEN
    assert d.new_stop == pytest.approx(100.0)
    assert "breakeven_set" in d.reason


def test_breakeven_not_set_if_already_trailing():
    pos = _pos(entry=100.0, atr=2.0, state=ExitState.TRAILING, stop=102.0)
    d = evaluate_exit(pos, current_price=101.5, day_high=101.5, day_low=100.5)
    # Should not downgrade from TRAILING to BREAKEVEN
    assert d.exit_state != ExitState.BREAKEVEN


# ── No trigger ────────────────────────────────────────────────────────────────

def test_no_trigger_on_neutral_bar():
    pos = _pos(entry=100.0, atr=2.0, days=1)
    d = evaluate_exit(pos, current_price=100.5, day_high=100.8, day_low=99.0)
    assert d.action == "none"
    assert d.outcome == ""


# ── Full lifecycle integration ────────────────────────────────────────────────

def test_full_lifecycle_breakeven_then_trailing_then_close():
    """
    Day 1: neutral bar
    Day 2: high reaches breakeven trigger → stop = entry
    Day 3: in profit → partial exit (50 %)
    Day 4: high reaches trail trigger → trailing activates
    Day 5: hard exit (day 5 rule)
    """
    entry = 100.0
    atr   = 2.0
    pos   = initial_state(entry, atr)

    # Day 1 — nothing
    pos.days_held = 1
    d = evaluate_exit(pos, current_price=100.3, day_high=100.5, day_low=98.5)
    assert d.action == "none"

    # Day 2 — breakeven (high = 101.2 >= 101)
    pos.days_held = 2
    d = evaluate_exit(pos, current_price=101.0, day_high=101.2, day_low=99.5)
    assert d.exit_state == ExitState.BREAKEVEN
    pos.stop_level = d.new_stop
    pos.exit_state = d.exit_state

    # Day 3 — partial exit (profit)
    pos.days_held = 3
    d = evaluate_exit(pos, current_price=102.0, day_high=102.5, day_low=100.5)
    assert d.action == "partial_close"
    pos.partial_exit_done = True
    pos.size_remaining    = 0.5

    # Day 4 — trailing activates (high = 102.5 >= 102)
    pos.days_held = 4
    d = evaluate_exit(pos, current_price=102.0, day_high=102.5, day_low=100.5)
    assert d.exit_state == ExitState.TRAILING
    pos.stop_level = d.new_stop
    pos.exit_state = d.exit_state

    # Day 5 — hard exit
    pos.days_held = 5
    d = evaluate_exit(pos, current_price=103.0, day_high=104.0, day_low=101.5)
    assert d.action == "full_close"
    assert f"day{DAY_HARD_EXIT}_timeout" in d.reason


# ── initial_state factory ─────────────────────────────────────────────────────

def test_initial_state_stop_is_1p5x_atr():
    state = initial_state(entry_price=200.0, atr=5.0)
    assert state.stop_level == pytest.approx(192.5)   # 200 − 1.5×5
    assert state.exit_state == ExitState.OPEN
    assert state.size_remaining == 1.0
    assert not state.partial_exit_done
    assert state.days_held == 0
