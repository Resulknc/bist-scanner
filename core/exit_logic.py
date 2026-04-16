"""
core/exit_logic.py — Hybrid exit state machine for swing positions.

Pure functions — no DB, no network, no side effects.
Used by both the live position tracker and the backtest simulator
so that live and backtest behaviour are identical.

Exit rules (evaluated in priority order every bar / tracking tick):
  1. Stop hit          — day_low <= stop_level → full close (loss or neutral)
  2. Day-5 hard exit   — days_held >= 5        → full close whatever the price
  3. Day-3 partial     — days_held >= 3, in profit, not done yet → close 50 %
  4. Trailing activate — high >= entry + 1.0×ATR and state == OPEN/BREAKEVEN
                          → stop = high − 1.5×ATR, state = TRAILING
  5. Trail update      — state == TRAILING
                          → candidate = high − 1.5×ATR; if > stop_level, update
  6. Breakeven set     — high >= entry + 0.5×ATR and state == OPEN
                          → stop = entry, state = BREAKEVEN_SET
  7. None              — nothing triggered, tick the state forward
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# ── ATR multipliers ───────────────────────────────────────────────────────────
BREAKEVEN_TRIGGER  = 0.5   # entry + 0.5 × ATR → move stop to entry
TRAIL_TRIGGER      = 1.0   # entry + 1.0 × ATR → start trailing
TRAIL_STOP_DIST    = 1.5   # current − 1.5 × ATR (trailing stop distance)
DAY_PARTIAL_EXIT   = 3     # close 50 % on day 3 if in profit
DAY_HARD_EXIT      = 5     # close everything on day 5


class ExitState(str, Enum):
    OPEN      = "OPEN"
    BREAKEVEN = "BREAKEVEN_SET"
    TRAILING  = "TRAILING"
    CLOSED    = "CLOSED"


@dataclass
class PositionState:
    entry_price:       float
    atr:               float
    stop_level:        float
    exit_state:        ExitState
    days_held:         int
    size_remaining:    float = 1.0   # 1.0 = full, 0.5 = after day-3 partial
    partial_exit_done: bool  = False
    partial_min_pct:   float = 0.0   # min profit % to trigger partial exit (0=any, 999=disabled)


@dataclass
class ExitDecision:
    action:           str         # "none" | "update_stop" | "partial_close" | "full_close"
    exit_state:       ExitState
    new_stop:         float | None
    close_fraction:   float       # 0.0 = no close, 0.5 = partial, 1.0 = full
    outcome:          str         # "win" | "loss" | "neutral" | ""
    exit_price:       float | None
    reason:           str


# ── Factory ───────────────────────────────────────────────────────────────────

def initial_state(entry_price: float, atr: float, stop_multiplier: float = 1.5) -> PositionState:
    """Create the opening state for a new position."""
    stop = round(entry_price - stop_multiplier * atr, 4)
    return PositionState(
        entry_price       = entry_price,
        atr               = atr,
        stop_level        = stop,
        exit_state        = ExitState.OPEN,
        days_held         = 0,
        size_remaining    = 1.0,
        partial_exit_done = False,
    )


# ── Core evaluator ────────────────────────────────────────────────────────────

def evaluate_exit(
    pos:           PositionState,
    current_price: float,
    day_high:      float,
    day_low:       float,
) -> ExitDecision:
    """
    Evaluate one bar of price action and return an ExitDecision.

    Parameters
    ----------
    pos           : current mutable state (caller updates it after acting)
    current_price : bar close price (used for P&L and day-3 profit check)
    day_high      : bar high (used for breakeven / trailing trigger)
    day_low       : bar low  (used for stop check)
    """
    entry = pos.entry_price
    atr   = pos.atr

    # ── Rule 1: Stop hit ─────────────────────────────────────────────────────
    if day_low <= pos.stop_level:
        # Outcome is "neutral" if stop is at or above entry (breakeven / profit lock)
        exit_p  = pos.stop_level
        pct     = (exit_p - entry) / entry if entry else 0.0
        outcome = "neutral" if exit_p >= entry else "loss"
        return ExitDecision(
            action         = "full_close",
            exit_state     = ExitState.CLOSED,
            new_stop       = None,
            close_fraction = pos.size_remaining,
            outcome        = outcome,
            exit_price     = round(exit_p, 4),
            reason         = f"stop_hit (stop={exit_p:.2f} low={day_low:.2f})",
        )

    # ── Rule 2: Day-5 hard exit ───────────────────────────────────────────────
    if pos.days_held >= DAY_HARD_EXIT:
        exit_p  = current_price
        pct     = (exit_p - entry) / entry if entry else 0.0
        outcome = "win" if pct > 0.01 else "loss" if pct < -0.01 else "neutral"
        return ExitDecision(
            action         = "full_close",
            exit_state     = ExitState.CLOSED,
            new_stop       = None,
            close_fraction = pos.size_remaining,
            outcome        = outcome,
            exit_price     = round(exit_p, 4),
            reason         = f"day{DAY_HARD_EXIT}_timeout",
        )

    # ── Rule 3: Day-3 partial exit ────────────────────────────────────────────
    profit_pct = (current_price - entry) / entry * 100 if entry else 0.0
    if (
        pos.days_held >= DAY_PARTIAL_EXIT
        and not pos.partial_exit_done
        and current_price > entry
        and profit_pct >= pos.partial_min_pct
    ):
        return ExitDecision(
            action         = "partial_close",
            exit_state     = pos.exit_state,   # state unchanged
            new_stop       = pos.stop_level,
            close_fraction = 0.5,
            outcome        = "partial_win",
            exit_price     = round(current_price, 4),
            reason         = f"day{DAY_PARTIAL_EXIT}_partial (50%% closed at {current_price:.2f})",
        )

    # ── Rule 4: Trailing activate ─────────────────────────────────────────────
    trail_trigger_price = entry + TRAIL_TRIGGER * atr
    if (
        day_high >= trail_trigger_price
        and pos.exit_state in (ExitState.OPEN, ExitState.BREAKEVEN)
    ):
        candidate = day_high - TRAIL_STOP_DIST * atr
        new_stop  = max(candidate, pos.stop_level)   # never move backward
        return ExitDecision(
            action         = "update_stop",
            exit_state     = ExitState.TRAILING,
            new_stop       = round(new_stop, 4),
            close_fraction = 0.0,
            outcome        = "",
            exit_price     = None,
            reason         = f"trailing_activated (stop→{new_stop:.2f})",
        )

    # ── Rule 5: Trail update ─────────────────────────────────────────────────
    if pos.exit_state == ExitState.TRAILING:
        candidate = day_high - TRAIL_STOP_DIST * atr
        if candidate > pos.stop_level:
            return ExitDecision(
                action         = "update_stop",
                exit_state     = ExitState.TRAILING,
                new_stop       = round(candidate, 4),
                close_fraction = 0.0,
                outcome        = "",
                exit_price     = None,
                reason         = f"trailing_updated (stop→{candidate:.2f})",
            )

    # ── Rule 6: Breakeven set ─────────────────────────────────────────────────
    be_trigger_price = entry + BREAKEVEN_TRIGGER * atr
    if day_high >= be_trigger_price and pos.exit_state == ExitState.OPEN:
        return ExitDecision(
            action         = "update_stop",
            exit_state     = ExitState.BREAKEVEN,
            new_stop       = round(entry, 4),
            close_fraction = 0.0,
            outcome        = "",
            exit_price     = None,
            reason         = f"breakeven_set (stop→{entry:.2f})",
        )

    # ── Rule 7: Nothing triggered ─────────────────────────────────────────────
    return ExitDecision(
        action         = "none",
        exit_state     = pos.exit_state,
        new_stop       = pos.stop_level,
        close_fraction = 0.0,
        outcome        = "",
        exit_price     = None,
        reason         = "no_trigger",
    )
