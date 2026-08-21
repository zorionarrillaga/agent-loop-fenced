"""Performance metrics for a trade ledger.

Harvested from a larger private scoring module. Three things here earn their
keep and are pinned by tests:

* ``compute_gt_score`` -- the ``ln(N)`` term makes a result worth more when it
  rests on more observations, which is the cheapest available defence against
  a search that improves a ratio by deleting trades.
* ``compute_regime_breakdown`` -- per-quarter decomposition, so a single lucky
  window cannot carry a whole result.
* the ``sharpe_sample`` field -- the metrics dict now carries the *per
  observation* Sharpe and the *number of return observations* alongside the
  annualised headline number, so downstream statistics cannot be fed the wrong
  units by accident.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from fenced_loop.statistics import SharpeSample, TRADING_DAYS_PER_YEAR


def daily_pnl(trades_df: pd.DataFrame) -> pd.Series:
    """Aggregate a trade ledger into one P&L observation per session."""
    if trades_df.empty:
        return pd.Series(dtype=float)
    return trades_df.groupby("date")["pnl_dollar"].sum()


def compute_gt_score(trades_df: pd.DataFrame) -> float:
    """``mu_daily * ln(N) * R^2 / sigma_daily``.

    ``R^2`` is the squared correlation between session index and cumulative
    P&L: a straight equity line scores near 1, a curve that is one jump and
    then nothing scores near 0. ``ln(N)`` is the volume term. Returns 0.0 for
    a negative or unmeasurable edge rather than a negative number, so the
    acceptance rule never has to reason about the sign of a ratio.
    """
    if trades_df.empty or len(trades_df) < 5:
        return 0.0

    daily = daily_pnl(trades_df)
    if len(daily) < 3:
        return 0.0

    mu = float(daily.mean())
    sigma = float(daily.std())
    if sigma <= 0 or mu <= 0:
        return 0.0

    n = len(trades_df)
    cum_pnl = daily.cumsum().to_numpy()
    x = np.arange(len(cum_pnl))
    if len(x) > 2:
        corr = np.corrcoef(x, cum_pnl)[0, 1]
        r_squared = float(corr ** 2) if not np.isnan(corr) else 0.0
    else:
        r_squared = 0.0

    return round(float(mu * np.log(max(n, 2)) * r_squared / sigma), 4)


def compute_regime_breakdown(trades_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Split the ledger by calendar quarter and score each independently."""
    if trades_df.empty:
        return {}

    df = trades_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["quarter"] = df["date_dt"].dt.to_period("Q").astype(str)

    regimes: Dict[str, Dict[str, Any]] = {}
    for quarter, group in df.groupby("quarter"):
        n = len(group)
        regimes[str(quarter)] = {
            "trades": n,
            "pnl": round(float(group["pnl_dollar"].sum()), 2),
            "gt": round(compute_gt_score(group) if n >= 5 else 0.0, 4),
            "wr": round(float((group["pnl_dollar"] > 0).mean() * 100), 1),
        }
    return regimes


def compute_axes(trades_df: pd.DataFrame) -> Dict[str, float]:
    """Five diagnostic axes, each scaled 1-10. Reporting only; nothing gates on these."""
    keys = ["profitability", "consistency", "activity", "robustness", "generalizability"]
    if trades_df.empty or len(trades_df) < 5:
        return {k: 1.0 for k in keys}

    daily = daily_pnl(trades_df)
    n = len(trades_df)
    n_sessions = trades_df["date"].nunique()

    gains = float(daily[daily > 0].sum())
    losses = abs(float(daily[daily <= 0].sum()))
    omega = gains / max(losses, 1.0)
    prof = min(10.0, max(1.0, omega * 2.5))

    mu, sigma = float(daily.mean()), float(daily.std())
    sharpe = mu / max(sigma, 1e-6) * np.sqrt(TRADING_DAYS_PER_YEAR)
    cons = min(10.0, max(1.0, sharpe * 1.5))

    act = min(10.0, max(1.0, (n / max(n_sessions, 1)) * 3.33))

    regimes = compute_regime_breakdown(trades_df)
    regime_gts = [v.get("gt", 0.0) for v in regimes.values()]
    worst_gt = min(regime_gts) if regime_gts else 0.0
    rob = min(10.0, max(1.0, worst_gt * 3 + 1))

    n_profitable = sum(1 for v in regimes.values() if v.get("pnl", 0) > 0)
    gen = min(10.0, max(1.0, (n_profitable / max(len(regimes), 1)) * 10))

    return {
        "profitability": round(prof, 1),
        "consistency": round(cons, 1),
        "activity": round(act, 1),
        "robustness": round(rob, 1),
        "generalizability": round(gen, 1),
    }


def empty_metrics() -> Dict[str, Any]:
    return {
        "trades": 0, "sessions": 0, "pnl_usd": 0.0, "sharpe": 0.0,
        "sharpe_per_observation": 0.0, "n_observations": 0,
        "skew": 0.0, "excess_kurtosis": 0.0,
        "pf": 0.0, "wr": 0.0, "max_dd": 0.0, "gt": 0.0,
        "axes": compute_axes(pd.DataFrame()), "regime_breakdown": {}, "exit_breakdown": {},
    }


def compute_metrics(trades_df: pd.DataFrame) -> Dict[str, Any]:
    """Full metrics dict, carrying units explicitly."""
    if trades_df.empty:
        return empty_metrics()

    n = len(trades_df)
    pnl = float(trades_df["pnl_dollar"].sum())
    wr = float((trades_df["pnl_dollar"] > 0).mean() * 100)
    gw = float(trades_df.loc[trades_df["pnl_dollar"] > 0, "pnl_dollar"].sum())
    gl = abs(float(trades_df.loc[trades_df["pnl_dollar"] <= 0, "pnl_dollar"].sum()))
    pf = gw / max(gl, 1.0)

    daily = daily_pnl(trades_df)
    mu, sigma = float(daily.mean()), float(daily.std())
    # A single session has no dispersion, and pandas returns NaN for its std.
    # A NaN in a score column propagates into comparisons as a silent False,
    # which is a worse failure than a zero, so it is refused here.
    if len(daily) < 2 or np.isnan(sigma) or sigma <= 0:
        sharpe_per_obs = 0.0
    else:
        sharpe_per_obs = mu / sigma
    sharpe_annual = sharpe_per_obs * np.sqrt(TRADING_DAYS_PER_YEAR)

    skew = float(daily.skew()) if len(daily) > 3 else 0.0
    excess_kurt = float(daily.kurtosis()) if len(daily) > 3 else 0.0
    if np.isnan(skew):
        skew = 0.0
    if np.isnan(excess_kurt):
        excess_kurt = 0.0

    cum = trades_df["pnl_dollar"].cumsum()
    max_dd = float((cum - cum.cummax()).min())

    return {
        "trades": n,
        "sessions": int(trades_df["date"].nunique()),
        "pnl_usd": round(pnl, 2),
        "sharpe": round(float(sharpe_annual), 4),
        "sharpe_per_observation": round(float(sharpe_per_obs), 6),
        "n_observations": int(len(daily)),
        "skew": round(skew, 4),
        "excess_kurtosis": round(excess_kurt, 4),
        "pf": round(pf, 2),
        "wr": round(wr, 1),
        "max_dd": round(max_dd, 2),
        "gt": compute_gt_score(trades_df),
        "axes": compute_axes(trades_df),
        "regime_breakdown": compute_regime_breakdown(trades_df),
        "exit_breakdown": trades_df["exit_reason"].value_counts().to_dict()
        if "exit_reason" in trades_df.columns else {},
    }


def sharpe_sample_from_metrics(metrics: Dict[str, Any]) -> SharpeSample:
    """Build a units-correct :class:`SharpeSample` from a metrics dict.

    Uses the number of *daily return observations*, not the trade count.
    """
    return SharpeSample(
        sharpe_per_observation=float(metrics.get("sharpe_per_observation", 0.0)),
        n_observations=int(metrics.get("n_observations", 0)),
        skew=float(metrics.get("skew", 0.0)),
        excess_kurtosis=float(metrics.get("excess_kurtosis", 0.0)),
    )
