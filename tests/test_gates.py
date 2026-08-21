"""Pins for the gate cascade -- the part of the original scorer that worked."""

import pytest

from fenced_loop.gates import GateConfig, score_experiment
from fenced_loop.metrics import compute_gt_score, compute_metrics
from tests.factories import ledger, spanning_ledger, steady_ledger


def test_min_trades_gate_names_itself():
    baseline = compute_metrics(spanning_ledger(200))
    candidate = compute_metrics(steady_ledger(9))
    verdict = score_experiment(baseline, candidate, initial_baseline_trades=200)
    assert not verdict.accepted
    assert verdict.reject_reason.startswith("insufficient_trades (9 < 15)")


def test_volume_floor_is_anchored_to_the_original_baseline():
    """The anchor is the first baseline, not the current one, so it cannot ratchet."""
    baseline = compute_metrics(spanning_ledger(200))
    candidate = compute_metrics(spanning_ledger(80))
    verdict = score_experiment(baseline, candidate, initial_baseline_trades=200)
    assert not verdict.accepted
    assert "volume_floor (80 < 100" in verdict.reject_reason

    # A later baseline of 120 does not move the floor.
    later_baseline = compute_metrics(spanning_ledger(120))
    verdict2 = score_experiment(later_baseline, candidate, initial_baseline_trades=200)
    assert not verdict2.accepted
    assert "volume_floor (80 < 100" in verdict2.reject_reason


def test_without_an_anchor_the_floor_ratchets_downward():
    """Why the anchor exists, stated as a test rather than as a comment.

    80 trades is below half of the original 200 and is refused. Let the
    baseline drift to 120 and drop the anchor, and the same 80-trade candidate
    now clears a floor of 60. That is the ratchet.
    """
    shrinking = compute_metrics(spanning_ledger(80))
    baseline_120 = compute_metrics(spanning_ledger(120))

    anchored = score_experiment(baseline_120, shrinking, initial_baseline_trades=200)
    assert "volume_floor (80 < 100" in anchored.reject_reason

    unanchored = score_experiment(baseline_120, shrinking, initial_baseline_trades=0)
    assert "volume_floor" not in unanchored.reject_reason


def test_worst_regime_gate():
    good = spanning_ledger(160, mean=50.0, sigma=20.0, seed=11)
    bad_quarter = ledger([-90.0] * 20, start="2025-01-02")
    candidate = compute_metrics(
        __import__("pandas").concat([good, bad_quarter], ignore_index=True)
    )
    baseline = compute_metrics(spanning_ledger(180, mean=5.0, sigma=40.0, seed=5))
    verdict = score_experiment(baseline, candidate, initial_baseline_trades=180,
                               config=GateConfig(worst_regime_gt_min=0.01))
    assert not verdict.accepted
    assert verdict.reject_reason.startswith("worst_regime_gt")


def test_ln_n_term_rewards_the_larger_sample():
    """Same per-trade distribution, more observations, higher GT-score.

    This is the term that stops a search improving a ratio by deleting trades.
    """
    small = compute_gt_score(steady_ledger(30, seed=21))
    large = compute_gt_score(steady_ledger(240, seed=21))
    assert large > small > 0


def test_volume_adjustment_halves_the_score_of_a_halved_sample():
    baseline = compute_metrics(spanning_ledger(200, seed=4))
    candidate = compute_metrics(spanning_ledger(100, seed=4))
    verdict = score_experiment(baseline, candidate, initial_baseline_trades=200)
    if verdict.accepted:
        assert verdict.volume_mult == pytest.approx(0.5, abs=0.02)
    else:
        assert "volume_floor" in verdict.reject_reason or \
               "no_adjusted_gt_improvement" in verdict.reject_reason


def test_the_trade_count_collapse_is_rejected():
    """The headline case: a beautiful ratio on almost no trades.

    A ledger of six wins in a row has a perfect equity line and an enormous
    Sharpe. The cascade refuses it at the first gate, by name.
    """
    baseline = compute_metrics(spanning_ledger(300, mean=8.0, sigma=45.0, seed=2))
    collapsed = compute_metrics(ledger([120.0, 118.0, 125.0, 119.0, 121.0, 123.0]))
    assert collapsed["sharpe"] > 40, "the collapsed ledger really does show a huge Sharpe"
    verdict = score_experiment(baseline, collapsed, initial_baseline_trades=300)
    assert not verdict.accepted
    assert verdict.reject_reason.startswith("insufficient_trades (6 < 15)")


def test_a_genuine_improvement_is_accepted():
    baseline = compute_metrics(spanning_ledger(240, mean=6.0, sigma=45.0, seed=9))
    better = compute_metrics(spanning_ledger(260, mean=22.0, sigma=42.0, seed=9))
    verdict = score_experiment(baseline, better, initial_baseline_trades=240)
    assert verdict.accepted, verdict.reject_reason
    assert verdict.gt_delta > 0
