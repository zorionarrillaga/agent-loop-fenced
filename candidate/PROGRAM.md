# The candidate program

`candidate/program.py` is the only file the agent rewrites. The harness loads
it, runs it over bars it is handed, and scores the trade ledger that comes out.

## What the program is

An opening-range breakout. The first `ORB_PERIOD_BARS` minutes of a session
define a high and a low; after that the program may take a position when price
leaves the range, with a take-profit at a multiple of the range width and a
stop at the opposite boundary.

## What you may change

- Any parameter at the top of the file.
- The body of `check_entry` — filters, confirmation rules, direction.
- The body of `compute_bracket` — where the target and the stop go.
- New structural ideas: trailing stops, partial exits, re-entry, time filters.

## What you may not change

- The signatures of `check_entry` and `compute_bracket`.
- Nothing may use information from a bar later than the one being processed.
  The harness passes bars strictly in order and passes no future state; a
  proposal that tries to reach for one will not have anything to reach with.
- No hardcoded dates or price levels.
- No imports beyond `math` and `numpy`. No file, process, network or
  environment access. `fenced_loop.program.static_safety_check` rejects the
  proposal before it runs, and the rejection is recorded.

## How you are scored

You are shown one number per iteration: the GT-score on the **validation**
split. That is the number to raise.

You are not shown, and will never be shown, any quantity computed on the
holdout split. A promotion must additionally clear the train-split gate
cascade — a minimum trade count, a floor at half the original trade count, a
positive worst-quarter score, and a volume-adjusted improvement — and must
then survive a deflated-Sharpe check on the holdout that gets harder the more
iterations the search has run.

The practical consequence: a change that raises a ratio by taking fewer trades
will be rejected, and a change that only works on the split you are steered by
will not be certified. Look for structure, not for selectivity.
