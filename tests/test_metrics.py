"""Pins for the metrics dict -- especially the units it now carries.

The defect this guards against is not an arithmetic error. It is a metrics
dict with a key called ``sharpe`` and no statement of what ``sharpe`` means,
handed to a function whose formula wanted a different one.
"""

import math

import pytest

from fenced_loop.metrics import (compute_metrics, empty_metrics,
                                 sharpe_sample_from_metrics)
from fenced_loop.statistics import TRADING_DAYS_PER_YEAR
from tests.factories import ledger, spanning_ledger, steady_ledger


def test_metrics_carry_both_sharpe_units():
    metrics = compute_metrics(steady_ledger(120))
    assert metrics["sharpe"] == pytest.approx(
        metrics["sharpe_per_observation"] * math.sqrt(TRADING_DAYS_PER_YEAR), abs=1e-3
    )


def test_n_observations_is_sessions_not_trades():
    """The second half of the units bug: n was the trade count, not the sample size."""
    two_per_day = ledger([10.0] * 60, one_trade_per_day=False)
    metrics = compute_metrics(two_per_day)
    assert metrics["trades"] == 60
    assert metrics["n_observations"] == 30
    assert metrics["n_observations"] == metrics["sessions"]


def test_sharpe_sample_uses_observations_not_trades():
    metrics = compute_metrics(ledger([10.0, -5.0] * 40, one_trade_per_day=False))
    sample = sharpe_sample_from_metrics(metrics)
    assert sample.n_observations == metrics["n_observations"]
    assert sample.n_observations != metrics["trades"]


def test_excess_kurtosis_is_reported_as_excess():
    """pandas reports Fisher kurtosis; the dict says so by naming the key."""
    metrics = compute_metrics(steady_ledger(400, seed=17))
    assert "excess_kurtosis" in metrics
    assert abs(metrics["excess_kurtosis"]) < 1.0, "a normal-ish sample is near 0, not near 3"


def test_empty_ledger_is_zeroed_not_undefined():
    metrics = empty_metrics()
    assert metrics["trades"] == 0
    assert metrics["gt"] == 0.0
    assert metrics["n_observations"] == 0


def test_gt_is_zero_for_a_negative_edge():
    losing = compute_metrics(steady_ledger(80, mean=-30.0, sigma=20.0))
    assert losing["gt"] == 0.0


def test_regime_breakdown_splits_by_quarter():
    metrics = compute_metrics(spanning_ledger(200, quarters=4))
    assert len(metrics["regime_breakdown"]) >= 4
    assert all("gt" in v and "pnl" in v for v in metrics["regime_breakdown"].values())
