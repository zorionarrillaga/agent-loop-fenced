"""Bar-by-bar opening-range-breakout simulator.

Harvested from the original evaluator with one change of substance: the
hardcoded absolute path to a private bar archive is gone, replaced by the
supplied-data seam in :mod:`fenced_loop.data`. Everything about the
simulation is unchanged -- entry slippage, stop slippage, commission, one
position at a time, hard flatten at the window close, end-of-day flatten.

The simulator never looks at a bar the decision function has not been shown.
That is enforced by construction: ``check_entry`` receives only the current
bar and state accumulated from strictly earlier bars.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fenced_loop.program import param

BAR_COLUMNS = ("minute", "open", "high", "low", "close", "volume")

TRADE_COLUMNS = (
    "date", "direction", "entry_price", "exit_price",
    "exit_reason", "pnl_pts", "pnl_dollar", "bars_held",
)


class CandidateCrash(RuntimeError):
    """The candidate's own code raised. Contained here, reverted by the loop."""


# Fallbacks for any knob a candidate deletes. Chosen to be inert, not helpful.
DEFAULTS = {
    "ORB_PERIOD_BARS": 15,
    "ORB_MIN_RANGE_PTS": 0.0,
    "ORB_MAX_RANGE_PTS": 1e9,
    "DIRECTION": "both",
    "TP_MULTIPLIER": 1.0,
    "SL_BUFFER_PTS": 0.0,
    "USE_VOLUME_FILTER": False,
    "VOL_FILTER_MULT": 1.0,
    "VOL_LOOKBACK": 20,
    "SESSION_START_UTC": 14.5,
    "WINDOW_CLOSE_UTC": 20.0,
    "MAX_TRADES_PER_SESSION": 2,
    "DAILY_PROFIT_CAP": 1e9,
    "DAILY_LOSS_LIMIT": 1e9,
    "ENTRY_SLIPPAGE_TICKS": 1,
    "SL_SLIPPAGE_TICKS": 1,
    "COMMISSION_RT": 1.64,
    "TICK_SIZE": 0.25,
    "POINT_VALUE": 2.0,
}


def _p(program: Any, name: str) -> Any:
    return param(program, name, DEFAULTS[name])


def run_backtest(program: Any, bars: pd.DataFrame) -> pd.DataFrame:
    """Simulate ``program`` over ``bars`` and return the trade ledger."""
    df = bars.copy()
    df["minute"] = pd.to_datetime(df["minute"], utc=True)
    df["hour_frac"] = df["minute"].dt.hour + df["minute"].dt.minute / 60.0
    df["cal_date"] = df["minute"].dt.date

    session_start = float(_p(program, "SESSION_START_UTC"))
    window_close = float(_p(program, "WINDOW_CLOSE_UTC"))
    orb_bars_needed = int(_p(program, "ORB_PERIOD_BARS"))
    vol_lookback = int(_p(program, "VOL_LOOKBACK"))
    max_trades = int(_p(program, "MAX_TRADES_PER_SESSION"))
    profit_cap = float(_p(program, "DAILY_PROFIT_CAP"))
    loss_limit = float(_p(program, "DAILY_LOSS_LIMIT"))
    tick = float(_p(program, "TICK_SIZE"))
    point_value = float(_p(program, "POINT_VALUE"))
    commission = float(_p(program, "COMMISSION_RT"))
    entry_slip = float(_p(program, "ENTRY_SLIPPAGE_TICKS")) * tick
    sl_slip = float(_p(program, "SL_SLIPPAGE_TICKS")) * tick

    rth = df[(df["hour_frac"] >= session_start) & (df["hour_frac"] < window_close)]
    rth = rth.reset_index(drop=True)
    if rth.empty:
        return pd.DataFrame(columns=list(TRADE_COLUMNS))

    trades: list[dict[str, Any]] = []

    for session_date in rth["cal_date"].unique():
        session_idx = rth.index[rth["cal_date"] == session_date].tolist()
        if len(session_idx) < orb_bars_needed + 2:
            continue

        range_high, range_low = -np.inf, np.inf
        range_width = 0.0
        orb_ready = False
        orb_bars = 0
        volumes: list[float] = []

        long_triggered = short_triggered = False
        session_trade_count = 0
        daily_pnl = 0.0

        pos_dir = 0
        pos_entry = pos_tp = pos_sl = 0.0
        pos_entry_bar = 0

        for bar_num, i in enumerate(session_idx):
            row = rth.loc[i]
            bar_open = float(row["open"])
            bar_high = float(row["high"])
            bar_low = float(row["low"])
            bar_close = float(row["close"])
            bar_vol = float(row["volume"])

            volumes.append(bar_vol)
            if len(volumes) > vol_lookback:
                volumes.pop(0)
            vol_sma = float(np.mean(volumes)) if len(volumes) >= 5 else 0.0

            if not orb_ready:
                range_high = max(range_high, bar_high)
                range_low = min(range_low, bar_low)
                orb_bars += 1
                if orb_bars >= orb_bars_needed:
                    orb_ready = True
                    range_width = range_high - range_low
                continue

            range_width = range_high - range_low

            if pos_dir != 0:
                exit_price = None
                exit_reason = None
                if row["hour_frac"] >= window_close - (2.0 / 60.0):
                    exit_price, exit_reason = bar_close, "FLATTEN"
                elif pos_dir == 1 and bar_low <= pos_sl:
                    exit_price, exit_reason = pos_sl - sl_slip, "SL"
                elif pos_dir == -1 and bar_high >= pos_sl:
                    exit_price, exit_reason = pos_sl + sl_slip, "SL"
                elif pos_dir == 1 and bar_high >= pos_tp:
                    exit_price, exit_reason = pos_tp, "TP"
                elif pos_dir == -1 and bar_low <= pos_tp:
                    exit_price, exit_reason = pos_tp, "TP"

                if exit_price is not None:
                    pnl_pts = pos_dir * (exit_price - pos_entry)
                    pnl_dollar = pnl_pts * point_value - commission
                    daily_pnl += pnl_dollar
                    trades.append({
                        "date": session_date, "direction": pos_dir,
                        "entry_price": pos_entry, "exit_price": exit_price,
                        "exit_reason": exit_reason, "pnl_pts": pnl_pts,
                        "pnl_dollar": pnl_dollar, "bars_held": bar_num - pos_entry_bar,
                    })
                    pos_dir = 0
                    continue

            if pos_dir != 0:
                continue
            if session_trade_count >= max_trades:
                continue
            if daily_pnl >= profit_cap or daily_pnl <= -loss_limit:
                continue

            try:
                direction, sl_ref = program.check_entry(
                    bar_close, bar_high, bar_low, bar_vol, bar_open,
                    range_high, range_low, range_width, vol_sma,
                    long_triggered, short_triggered,
                )
            except Exception as exc:  # a crashing candidate is a rejected candidate
                raise CandidateCrash(f"check_entry raised: {exc!r}") from exc

            if direction == 0:
                continue

            entry_real = bar_close + entry_slip if direction == 1 else bar_close - entry_slip

            try:
                tp_price, sl_price = program.compute_bracket(
                    direction, entry_real, range_width, sl_ref
                )
            except Exception as exc:
                raise CandidateCrash(f"compute_bracket raised: {exc!r}") from exc

            if direction == 1 and tp_price <= entry_real:
                continue
            if direction == -1 and tp_price >= entry_real:
                continue

            pos_dir, pos_entry, pos_tp, pos_sl = direction, entry_real, tp_price, sl_price
            pos_entry_bar = bar_num
            session_trade_count += 1
            if direction == 1:
                long_triggered = True
            else:
                short_triggered = True

        if pos_dir != 0:
            exit_price = float(rth.loc[session_idx[-1], "close"])
            pnl_pts = pos_dir * (exit_price - pos_entry)
            trades.append({
                "date": session_date, "direction": pos_dir,
                "entry_price": pos_entry, "exit_price": exit_price,
                "exit_reason": "EOD", "pnl_pts": pnl_pts,
                "pnl_dollar": pnl_pts * point_value - commission,
                "bars_held": len(session_idx) - pos_entry_bar,
            })

    if not trades:
        return pd.DataFrame(columns=list(TRADE_COLUMNS))
    return pd.DataFrame(trades)
