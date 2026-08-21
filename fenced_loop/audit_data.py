"""A fourth segment, for the demonstration only.

The demonstration has to answer a question the harness itself cannot: when a
run steers on the split it then reports, what was that program actually worth?
Answering needs a segment neither arrangement has touched.

:func:`synthetic_with_audit` produces the three-way :class:`DataSpec` the
harness sees plus a fourth block of sessions that no loop, no fence and no
proposer is ever given. The demo scores both winners on it once, at the end.
It exists to make the fence's value measurable rather than asserted, and it is
not part of the harness.
"""

from __future__ import annotations

import pandas as pd

from fenced_loop.data import BarSeries, DataSpec, _generate_bars
from fenced_loop.splits import Split

import numpy as np


def synthetic_with_audit(
    seed: int = 20260321,
    train_sessions: int = 320,
    validation_sessions: int = 160,
    holdout_sessions: int = 160,
    audit_sessions: int = 160,
    trend_session_probability: float = 0.45,
) -> tuple[DataSpec, pd.DataFrame]:
    """Return ``(spec, audit_bars)``. ``audit_bars`` never enters the harness."""
    rng = np.random.default_rng(seed)
    total = train_sessions + validation_sessions + holdout_sessions + audit_sessions
    frame = _generate_bars(rng, total, trend_session_probability)

    dates = pd.to_datetime(frame["minute"], utc=True).dt.date
    days = sorted(dates.unique())
    cuts = (
        train_sessions,
        train_sessions + validation_sessions,
        train_sessions + validation_sessions + holdout_sessions,
    )

    def block(subset) -> pd.DataFrame:
        return frame[dates.isin(set(subset))].reset_index(drop=True)

    spec = DataSpec(segments={
        Split.TRAIN: (BarSeries("synthetic_train", block(days[:cuts[0]])),),
        Split.VALIDATION: (BarSeries("synthetic_validation", block(days[cuts[0]:cuts[1]])),),
        Split.HOLDOUT: (BarSeries("synthetic_holdout", block(days[cuts[1]:cuts[2]])),),
    })
    return spec, block(days[cuts[2]:])
