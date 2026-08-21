"""ORB candidate program — the file the agent rewrites each iteration.

All tunable parameters and structural logic live here.
The harness loads this module and runs the backtest against it.

RULES FOR MODIFICATION:
- Change ONE thing per iteration (parameter OR structure, not both)
- Never add look-ahead bias (no future data in decisions)
- Keep it simple — complexity without edge is noise
- Document your hypothesis in the commit message
"""

# === OPENING RANGE ===
ORB_PERIOD_BARS = 30       # Minutes after session open to form the range (classic 30-min ORB)
ORB_MIN_RANGE_PTS = 8.0    # Skip ranges narrower than this (too tight = whipsaw)
ORB_MAX_RANGE_PTS = 100.0  # Skip ranges wider than this (news/volatility days = unreliable)

# === ENTRY ===
DIRECTION = "long"          # "long", "short", or "both" — long-only: NQ has bullish bias
ENTRY_CONFIRMATION = None   # None, "volume", "close_beyond" — extra confirmation logic

# === TAKE PROFIT ===
TP_MULTIPLIER = 0.5         # TP = entry ± (multiplier × range_width) — 0.5× for faster profit capture

# === STOP LOSS ===
SL_BUFFER_PTS = 0.0         # SL = opposite boundary exactly — achieves true 1:1 R:R

# === VOLUME FILTER ===
USE_VOLUME_FILTER = True
VOL_FILTER_MULT = 1.2       # Lowered from 1.5 — bar_low>=range_high already ensures structural quality;
                             # 1.2× admits more genuine breakouts on moderately-active days
VOL_LOOKBACK = 10           # Bars for volume SMA — shorter = more adaptive to recent conditions

# === REGIME FILTER ===
USE_ADX_FILTER = False       # ADX < threshold = halt (needs ADX computation)
ADX_THRESHOLD = 20.0
ADX_PERIOD = 14

# === SESSION TIMING (UTC hours) ===
SESSION_START_UTC = 14.5     # 09:30 ET — ORB starts forming
WINDOW_CLOSE_UTC = 20.0     # 15:00 ET — hard flatten (extended from 11:30 ET)

# === RISK ===
MAX_TRADES_PER_SESSION = 2   # Max 1 long + 1 short = 2
DAILY_PROFIT_CAP = 200.0     # Stop after this much profit ($)
DAILY_LOSS_LIMIT = 200.0     # Stop after this much loss ($)

# === EXECUTION FRICTION ===
ENTRY_SLIPPAGE_TICKS = 1     # 1 tick adverse slippage on entry
SL_SLIPPAGE_TICKS = 1        # 1 tick adverse slippage on SL hit
COMMISSION_RT = 1.64         # Round-trip commission per contract

# === INSTRUMENT ===
TICK_SIZE = 0.25
POINT_VALUE = 2.0            # dollars per point for the instrument


def check_entry(bar_close, bar_high, bar_low, bar_volume, bar_open,
                range_high, range_low, range_width, vol_sma,
                long_triggered, short_triggered):
    """Check if current bar triggers an ORB breakout entry.

    Returns: (direction, sl_ref) or (0, 0) for no signal.
        direction: +1 long, -1 short, 0 no signal
        sl_ref: price level for SL reference (opposite ORB boundary)
    """
    # Range filter
    if range_width < ORB_MIN_RANGE_PTS or range_width > ORB_MAX_RANGE_PTS:
        return 0, 0

    # Volume filter
    if USE_VOLUME_FILTER and vol_sma > 0:
        if bar_volume < vol_sma * VOL_FILTER_MULT:
            return 0, 0

    # Entry confirmation (structural — AI can change this)
    if ENTRY_CONFIRMATION == "close_beyond":
        # Require candle body fully beyond the range
        long_ok = bar_open >= range_high and bar_close > range_high
        short_ok = bar_open <= range_low and bar_close < range_low
    else:
        # Default: close beyond range boundary + full bar above (no wick back inside)
        # For longs: bar_low >= range_high ensures the entire bar stayed above range_high,
        # filtering breakout bars that wicked back inside (rejection signal).
        long_ok = bar_close > range_high and bar_low >= range_high
        short_ok = bar_close < range_low

    # LONG breakout
    if DIRECTION in ("long", "both") and not long_triggered and long_ok:
        return 1, range_low

    # SHORT breakout
    if DIRECTION in ("short", "both") and not short_triggered and short_ok:
        return -1, range_high

    return 0, 0


def compute_bracket(direction, entry_price, range_width, sl_ref):
    """Compute TP and SL prices for a given entry.

    Returns: (tp_price, sl_price)
    """
    if direction == 1:  # LONG
        tp = entry_price + TP_MULTIPLIER * range_width
        sl = sl_ref - SL_BUFFER_PTS
    else:  # SHORT
        tp = entry_price - TP_MULTIPLIER * range_width
        sl = sl_ref + SL_BUFFER_PTS

    # Snap to tick
    tp = round(tp / TICK_SIZE) * TICK_SIZE
    sl = round(sl / TICK_SIZE) * TICK_SIZE
    return tp, sl