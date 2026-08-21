"""Pins for the statistics module -- including the defect it replaced.

``test_legacy_step_function_is_degenerate`` is the regression test for the bug:
it asserts that the predecessor really does return the same two values across
the whole plausible input domain. If someone reinstates that arithmetic, this
test says so in one line.
"""

import math

import pytest

from fenced_loop.statistics import (SharpeSample, TRADING_DAYS_PER_YEAR,
                                    UnitsError, deannualise,
                                    deflated_sharpe_ratio,
                                    excess_to_raw_kurtosis, expected_max_sharpe,
                                    legacy_step_function, _norm_cdf, _norm_ppf,
                                    probabilistic_sharpe_ratio,
                                    sharpe_variance_from_trials)

# The domain the predecessor was actually used on: the recorded evaluations
# carried annualised Sharpes between 2.8 and 9.0 on 15 to 260 trades.
ANNUALISED_GRID = [2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 35.0, 54.03, 80.0]
N_GRID = [15, 25, 40, 80, 150, 300]

# Where the corrected statistic is checked for interiority. Beyond an
# annualised Sharpe of about 8 on a long sample, norm.cdf saturates in float64
# for any correct implementation; that is arithmetic, not a defect.
PSR_SHARPE_GRID = [1.5, 2.0, 3.0, 5.0, 8.0]
PSR_N_GRID = [10, 15, 25, 40, 80, 150]


# --------------------------------------------------------------- the defect


def test_legacy_step_function_is_degenerate():
    """The predecessor returns exactly 1.0 everywhere in the domain it was used on.

    Recorded evidence from the run this replaces: 1,313 evaluations produced
    1,129 exact 0.0 values and 184 exact 1.0 values and nothing in between.
    """
    values = {legacy_step_function(sr, n) for sr in ANNUALISED_GRID for n in N_GRID}
    assert values == {1.0}, f"expected a constant 1.0, got {sorted(values)}"


def test_legacy_step_function_is_only_non_constant_outside_that_domain():
    """It does vary -- in a corner no recorded evaluation ever occupied.

    At exactly the minimum sample size the guard allows, and only for small
    Sharpes, the predecessor returns 0.999 to 0.9999. That is the whole of its
    dynamic range, and the data never went there.
    """
    corner = {legacy_step_function(sr, 10) for sr in (1.5, 2.0, 3.0)}
    assert corner == {0.999, 0.9997, 0.9999}
    assert all(v > 0.99 for v in corner)


def test_legacy_step_function_other_branch_is_zero():
    """And exactly 0.0 on the guard branch. Two values, nothing in between."""
    zeros = (
        [legacy_step_function(sr, 9) for sr in ANNUALISED_GRID]
        + [legacy_step_function(-1.0, n) for n in N_GRID]
        + [legacy_step_function(0.0, n) for n in N_GRID]
    )
    assert set(zeros) == {0.0}


def test_legacy_step_function_carries_no_information_about_sharpe():
    """A Sharpe of 2 and a Sharpe of 54 are indistinguishable to it."""
    assert legacy_step_function(2.0, 40) == legacy_step_function(54.03, 40)


# ------------------------------------------------------------------ the fix


def test_units_are_explicit_and_reversible():
    assert deannualise(15.874507866387544) == pytest.approx(1.0, abs=1e-12)
    sample = SharpeSample.from_annualised(3.0, 120)
    assert sample.annualised() == pytest.approx(3.0)
    assert sample.sharpe_per_observation == pytest.approx(3.0 / math.sqrt(252))


def test_deannualise_rejects_impossible_periods():
    with pytest.raises(UnitsError):
        deannualise(1.0, 0)


def test_kurtosis_convention_is_converted():
    assert excess_to_raw_kurtosis(0.0) == 3.0
    assert excess_to_raw_kurtosis(1.1) == pytest.approx(4.1)


def test_psr_produces_interior_values_across_the_whole_grid():
    """The same domain that made the predecessor constant now spreads out."""
    values = [
        probabilistic_sharpe_ratio(SharpeSample.from_annualised(sr, n))
        for sr in PSR_SHARPE_GRID for n in PSR_N_GRID
    ]
    assert len(values) == 30
    assert all(0.0 < v < 1.0 for v in values)
    assert len({round(v, 9) for v in values}) == len(values)
    assert max(values) < 1.0


def test_psr_pinned_interior_values():
    """Exact values, so a change in the arithmetic cannot pass silently."""
    cases = {
        (2.0, 20): 0.707812,
        (3.0, 60): 0.924898,
        (5.0, 120): 0.999601,
        (1.5, 250): 0.931589,
    }
    for (sr_annual, n), expected in cases.items():
        got = probabilistic_sharpe_ratio(SharpeSample.from_annualised(sr_annual, n))
        assert got == pytest.approx(expected, abs=5e-6), f"{sr_annual}/{n}: {got}"


def test_psr_is_monotone_in_sharpe():
    n = 60
    values = [probabilistic_sharpe_ratio(SharpeSample.from_annualised(sr, n))
              for sr in PSR_SHARPE_GRID]
    assert values == sorted(values)


def test_psr_is_monotone_in_sample_size():
    sr = 2.0
    values = [probabilistic_sharpe_ratio(SharpeSample.from_annualised(sr, n))
              for n in PSR_N_GRID]
    assert values == sorted(values)


def test_psr_rejects_a_one_observation_sample():
    with pytest.raises(UnitsError):
        probabilistic_sharpe_ratio(SharpeSample(0.5, 1))


def test_psr_reacts_to_skew_and_kurtosis():
    plain = probabilistic_sharpe_ratio(SharpeSample.from_annualised(3.0, 60))
    fat = probabilistic_sharpe_ratio(
        SharpeSample.from_annualised(3.0, 60, skew=0.0, excess_kurtosis=6.0))
    left = probabilistic_sharpe_ratio(
        SharpeSample.from_annualised(3.0, 60, skew=-1.5, excess_kurtosis=0.0))
    assert fat < plain, "fat tails should lower confidence"
    assert left < plain, "left skew should lower confidence"


# ----------------------------------------------------------- the deflation


def test_expected_max_sharpe_grows_with_trials():
    var = 0.01
    values = [expected_max_sharpe(n, var) for n in (1, 2, 10, 100, 1000)]
    assert values[0] == 0.0
    assert values == sorted(values)
    assert values[-1] > values[1]


def test_deflated_sharpe_falls_as_the_search_widens():
    """The statistic this repository actually wants: more looks, higher bar."""
    trials_sharpes = [0.02, 0.05, -0.01, 0.09, 0.13, 0.04, 0.19, 0.07,
                      -0.03, 0.11, 0.16, 0.21, 0.06]
    var = sharpe_variance_from_trials(trials_sharpes)
    sample = SharpeSample.from_annualised(3.0, 120, skew=0.2, excess_kurtosis=1.1)
    values = [deflated_sharpe_ratio(sample, n, var) for n in (1, 5, 13, 60, 500)]
    assert all(0.0 < v < 1.0 for v in values)
    assert values == sorted(values, reverse=True)


def test_deflated_sharpe_pinned_values():
    trials_sharpes = [0.02, 0.05, -0.01, 0.09, 0.13, 0.04, 0.19, 0.07,
                      -0.03, 0.11, 0.16, 0.21, 0.06]
    var = sharpe_variance_from_trials(trials_sharpes)
    assert var == pytest.approx(0.005459, abs=1e-6)
    sample = SharpeSample.from_annualised(3.0, 120, skew=0.2, excess_kurtosis=1.1)
    assert deflated_sharpe_ratio(sample, 1, var) == pytest.approx(0.980870, abs=5e-6)
    assert deflated_sharpe_ratio(sample, 60, var) == pytest.approx(0.568324, abs=5e-6)


def test_trial_variance_needs_two_trials():
    assert sharpe_variance_from_trials([]) == 0.0
    assert sharpe_variance_from_trials([0.3]) == 0.0


def test_deflation_is_not_optional():
    """No default for the trial variance: guessing it is the mistake."""
    with pytest.raises(TypeError):
        deflated_sharpe_ratio(SharpeSample(0.1, 100), 10)   # type: ignore[call-arg]


# ------------------------------------------------------------- primitives


def test_norm_cdf_and_ppf_are_inverses():
    for p in (0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999):
        assert _norm_cdf(_norm_ppf(p)) == pytest.approx(p, abs=1e-9)


def test_norm_ppf_known_quantiles():
    assert _norm_ppf(0.975) == pytest.approx(1.959963985, abs=1e-8)
    assert _norm_ppf(0.5) == pytest.approx(0.0, abs=1e-12)


def test_trading_days_constant():
    assert TRADING_DAYS_PER_YEAR == 252
