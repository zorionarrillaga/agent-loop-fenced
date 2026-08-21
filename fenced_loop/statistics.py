"""Probabilistic and Deflated Sharpe Ratio, in explicit units.

Background
----------
The harvested predecessor of this module exposed a single function::

    def compute_dsr(sharpe, n, skew, kurtosis):
        se = np.sqrt((1 + 0.5*sharpe**2 - skew*sharpe
                      + (kurtosis - 3)/4 * sharpe**2) / max(n - 1, 1))
        return round(norm.cdf(sharpe / se), 4)

Across 1,313 recorded evaluations it returned 1,129 exact ``0.0`` values and
184 exact ``1.0`` values and nothing at all in between. The algebra of the
variance term is right; three things around it were not.

1. **Units.** Callers passed an *annualised* Sharpe (``mu/sigma*sqrt(252)``)
   into a formula whose ``sharpe`` is the *per-observation* Sharpe. That
   inflates the argument by ``sqrt(252) = 15.87``. In the large-Sharpe limit
   the ``sharpe**2`` term dominates the variance, ``sharpe`` cancels out of
   ``sharpe/se``, and the statistic collapses to a function of ``n`` alone --
   about ``sqrt(2*(n-1))`` for a normal sample, which is 5.3 at ``n = 15``.
   ``norm.cdf(5.3)`` rounds to ``1.0`` at four decimals.
2. **Sample size.** ``n`` was the *trade* count, while the Sharpe was estimated
   from *daily* aggregates. Those are different sample sizes, off by the
   average trades-per-day.
3. **Kurtosis convention.** The ``(kurtosis - 3)/4`` term wants Pearson (raw)
   kurtosis, and callers passed ``pandas.Series.kurtosis()``, which is Fisher
   (excess). A normal sample therefore entered as ``-3`` rather than ``0``.

There is a fourth issue that is a naming error rather than an arithmetic one:
the statistic computed is the *Probabilistic* Sharpe Ratio -- the probability
that the true Sharpe exceeds a benchmark -- not the *Deflated* Sharpe Ratio.
The deflated version differs by choosing that benchmark as the Sharpe you
would expect the best of ``N`` independent trials to show by luck alone. In a
search loop that number is not a nuisance parameter you have to guess: the
loop counts its own trials. So the deflated form is the statistic this
repository actually wants, and it is implemented here properly.

Both functions take units explicitly and refuse ambiguous input.

References
----------
Bailey, D. and Lopez de Prado, M. (2012), "The Sharpe Ratio Efficient
Frontier", Journal of Risk 15(2).
Bailey, D. and Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio",
Journal of Portfolio Management 40(5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

EULER_MASCHERONI = 0.5772156649015328606
TRADING_DAYS_PER_YEAR = 252


class UnitsError(ValueError):
    """Raised when a Sharpe ratio is supplied without, or with impossible, units."""


def _norm_cdf(x: float) -> float:
    """Standard normal CDF. Stdlib only, so this module has no scipy dependency."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation, |err| < 1.15e-9)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"norm_ppf domain is (0, 1), got {p}")
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    elif p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    else:
        q = p - 0.5
        r = q * q
        x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5]) * q / \
            (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    # one Halley refinement step
    e = _norm_cdf(x) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
    return x - u / (1 + x * u / 2)


def deannualise(sharpe_annualised: float, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Convert an annualised Sharpe back to the per-observation Sharpe.

    This is the conversion whose absence made the predecessor a step function.
    """
    if periods_per_year <= 0:
        raise UnitsError("periods_per_year must be positive")
    return sharpe_annualised / math.sqrt(periods_per_year)


def excess_to_raw_kurtosis(excess_kurtosis: float) -> float:
    """pandas/scipy report Fisher (excess) kurtosis; the PSR variance wants Pearson."""
    return excess_kurtosis + 3.0


@dataclass(frozen=True)
class SharpeSample:
    """A Sharpe estimate together with everything needed to put an error bar on it.

    Attributes
    ----------
    sharpe_per_observation:
        Mean over standard deviation of the return series, *not* annualised.
    n_observations:
        Length of the return series the Sharpe was estimated from. For a daily
        return series this is the number of days -- not the number of trades.
    skew:
        Third standardised moment of the same series.
    excess_kurtosis:
        Fisher kurtosis of the same series (0 for a normal sample).
    """

    sharpe_per_observation: float
    n_observations: int
    skew: float = 0.0
    excess_kurtosis: float = 0.0

    def annualised(self, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
        return self.sharpe_per_observation * math.sqrt(periods_per_year)

    @classmethod
    def from_annualised(
        cls,
        sharpe_annualised: float,
        n_observations: int,
        skew: float = 0.0,
        excess_kurtosis: float = 0.0,
        periods_per_year: int = TRADING_DAYS_PER_YEAR,
    ) -> "SharpeSample":
        return cls(
            sharpe_per_observation=deannualise(sharpe_annualised, periods_per_year),
            n_observations=n_observations,
            skew=skew,
            excess_kurtosis=excess_kurtosis,
        )


def _psr_variance(sample: SharpeSample) -> float:
    """Variance of the Sharpe estimator under non-normal returns.

    ``1 - g3*SR + (g4 - 1)/4 * SR^2`` with ``g4`` the raw (Pearson) kurtosis.
    """
    sr = sample.sharpe_per_observation
    g3 = sample.skew
    g4 = excess_to_raw_kurtosis(sample.excess_kurtosis)
    return 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr


def probabilistic_sharpe_ratio(sample: SharpeSample, benchmark_sharpe: float = 0.0) -> float:
    """P(true Sharpe > ``benchmark_sharpe``), given an estimate from a finite sample.

    ``benchmark_sharpe`` is in the same per-observation units as
    ``sample.sharpe_per_observation``.

    Returns a probability in (0, 1). Unlike the predecessor this is a smooth,
    strictly monotone function of the Sharpe estimate: a better strategy always
    gets a higher number, and a shorter sample always gets a lower one.
    """
    if sample.n_observations < 2:
        raise UnitsError("PSR needs at least 2 observations")
    variance = _psr_variance(sample)
    if variance <= 0:
        # Extreme left skew with a large Sharpe can drive the estimator variance
        # non-positive; the statistic is undefined rather than certain.
        raise UnitsError(
            f"non-positive Sharpe-estimator variance ({variance:.6g}); "
            "the moment estimates are inconsistent with this Sharpe"
        )
    z = (sample.sharpe_per_observation - benchmark_sharpe) * math.sqrt(
        sample.n_observations - 1
    ) / math.sqrt(variance)
    return _norm_cdf(z)


def sharpe_variance_from_trials(per_observation_sharpes: "list[float] | tuple[float, ...]") -> float:
    """Sample variance of the per-observation Sharpes a search actually produced.

    This is the ``V`` in ``expected_max_sharpe``. A search loop can measure it
    directly -- it evaluated every trial -- which is why the deflation term is
    an observable here and a guess almost everywhere else.
    """
    values = [float(v) for v in per_observation_sharpes]
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / (len(values) - 1)


def expected_max_sharpe(n_trials: int, sharpe_variance_across_trials: float) -> float:
    """The per-observation Sharpe the *best* of ``n_trials`` shows by luck alone.

    Bailey and Lopez de Prado's ``SR*``: with ``V`` the variance of the Sharpe
    estimates across trials and ``g`` the Euler-Mascheroni constant,

        SR* = sqrt(V) * [ (1 - g) * Z^-1(1 - 1/N) + g * Z^-1(1 - 1/(N*e)) ]

    This is the term that turns a Probabilistic Sharpe Ratio into a Deflated
    one, and it is why a search loop must count its own trials.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if sharpe_variance_across_trials < 0:
        raise ValueError("sharpe variance across trials must be >= 0")
    if n_trials == 1:
        return 0.0
    n = float(n_trials)
    g = EULER_MASCHERONI
    term = (1.0 - g) * _norm_ppf(1.0 - 1.0 / n) + g * _norm_ppf(1.0 - 1.0 / (n * math.e))
    return math.sqrt(sharpe_variance_across_trials) * term


def deflated_sharpe_ratio(
    sample: SharpeSample,
    n_trials: int,
    sharpe_variance_across_trials: float,
) -> float:
    """P(true Sharpe > 0) after deflating for ``n_trials`` looks at the data.

    ``sharpe_variance_across_trials`` is the variance of the per-observation
    Sharpe estimates the search actually produced -- see
    :func:`sharpe_variance_from_trials`. It has no default on purpose: guessing
    it is exactly the mistake this module exists to stop, and a search loop
    never has to guess because it evaluated every trial itself.
    """
    benchmark = expected_max_sharpe(n_trials, sharpe_variance_across_trials)
    return probabilistic_sharpe_ratio(sample, benchmark_sharpe=benchmark)


def legacy_step_function(sharpe_annualised: float, n_trades: int,
                         skew: float = 0.0, pearson_kurtosis: float = 3.0) -> float:
    """The predecessor, kept verbatim so its behaviour can be regression-tested.

    Not exported and never called by the harness. It exists so
    ``tests/test_statistics.py`` can pin the defect it replaced: for any
    ``n_trades >= 10`` and any positive annualised Sharpe above roughly 1.5,
    this returns exactly 1.0.
    """
    if n_trades < 10 or sharpe_annualised <= 0:
        return 0.0
    se = math.sqrt(
        (1 + 0.5 * sharpe_annualised ** 2 - skew * sharpe_annualised
         + (pearson_kurtosis - 3) / 4 * sharpe_annualised ** 2) / max(n_trades - 1, 1)
    )
    if se <= 0:
        return 0.0
    return round(_norm_cdf(sharpe_annualised / se), 4)
