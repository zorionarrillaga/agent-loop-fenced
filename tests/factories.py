"""Trade-ledger factories for the gate and metric tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ledger(pnls, start="2024-01-02", one_trade_per_day=True) -> pd.DataFrame:
    """Build a trade ledger from a sequence of dollar P&Ls."""
    pnls = list(pnls)
    days = pd.bdate_range(start=start, periods=len(pnls))
    return pd.DataFrame({
        "date": [d.date() for d in days] if one_trade_per_day
                else [days[i // 2].date() for i in range(len(pnls))],
        "direction": [1] * len(pnls),
        "entry_price": [18000.0] * len(pnls),
        "exit_price": [18000.0 + p for p in pnls],
        "exit_reason": ["TP" if p > 0 else "SL" for p in pnls],
        "pnl_pts": [p / 2.0 for p in pnls],
        "pnl_dollar": pnls,
        "bars_held": [10] * len(pnls),
    })


def steady_ledger(n: int, mean: float = 40.0, sigma: float = 25.0,
                  seed: int = 3) -> pd.DataFrame:
    """A ledger with a straight-ish equity line and a fixed per-trade distribution."""
    rng = np.random.default_rng(seed)
    return ledger(list(rng.normal(mean, sigma, n)))


def spanning_ledger(n: int, mean: float = 40.0, sigma: float = 25.0,
                    seed: int = 3, quarters: int = 4) -> pd.DataFrame:
    """Like ``steady_ledger`` but spread over several calendar quarters."""
    rng = np.random.default_rng(seed)
    per = max(n // quarters, 1)
    frames = []
    for q in range(quarters):
        start = f"202{4 + q // 4}-{1 + 3 * (q % 4):02d}-02"
        frames.append(ledger(list(rng.normal(mean, sigma, per)), start=start))
    return pd.concat(frames, ignore_index=True)
