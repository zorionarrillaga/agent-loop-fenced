"""The gate cascade: a candidate must clear all of these before it is a candidate.

Harvested unchanged in behaviour from a larger private scorer. These gates are
the part of the original system that worked, and they work for a reason worth
stating: every one of them costs a strategy something for *shrinking*.

    Gate 1  N >= min_trades
            A ratio computed on four trades is not a measurement.
    Gate 2  N >= 50% of the ORIGINAL baseline's trade count
            The anchor is the first baseline, not the current one. Without a
            permanent anchor the floor ratchets downward: accept a candidate
            with 60% of the trades, and next iteration 60% of *that* passes.
    Gate 3  worst-quarter GT > 0
            One good regime cannot carry four bad ones.
    Gate 4  volume-adjusted GT must improve
            GT is multiplied by ``min(N / N_initial, 2.0)`` before comparison,
            so halving the trade count halves the score it is judged on.

Gate 2 and gate 4 are what a search cannot route around by being more
selective, which is the direction every unconstrained ratio search travels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping


@dataclass(frozen=True)
class GateConfig:
    min_trades: int = 15
    worst_regime_gt_min: float = 0.0
    volume_floor_fraction: float = 0.5
    volume_mult_cap: float = 2.0


@dataclass(frozen=True)
class GateVerdict:
    verdict: str                      # "ACCEPT" | "REJECT"
    reject_reason: str = ""
    gt_delta: float = 0.0
    volume_mult: float = 1.0
    adjusted_gt: float = 0.0
    detail: Mapping[str, Any] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.verdict == "ACCEPT"


def score_experiment(
    baseline_metrics: Dict[str, Any],
    candidate_metrics: Dict[str, Any],
    config: GateConfig = GateConfig(),
    initial_baseline_trades: int = 0,
) -> GateVerdict:
    """Run the cascade. The first failing gate names itself in ``reject_reason``.

    ``initial_baseline_trades`` is the trade count of the *original* configuration
    and is the permanent volume anchor. Passing 0 disables the volume terms,
    which is only appropriate when reproducing pre-anchor behaviour.
    """
    cand_n = int(candidate_metrics.get("trades", 0))
    cand_gt = float(candidate_metrics.get("gt", 0.0))
    base_gt = float(baseline_metrics.get("gt", 0.0))
    base_n = int(baseline_metrics.get("trades", 0))

    if cand_n < config.min_trades:
        return GateVerdict(
            "REJECT",
            f"insufficient_trades ({cand_n} < {config.min_trades})",
            gt_delta=cand_gt - base_gt,
        )

    init_n = initial_baseline_trades if initial_baseline_trades > 0 else base_n
    volume_floor = max(int(init_n * config.volume_floor_fraction), config.min_trades)
    if cand_n < volume_floor:
        return GateVerdict(
            "REJECT",
            f"volume_floor ({cand_n} < {volume_floor}, "
            f"{config.volume_floor_fraction:.0%} of initial {init_n})",
            gt_delta=cand_gt - base_gt,
        )

    cand_regimes = candidate_metrics.get("regime_breakdown", {}) or {}
    if cand_regimes:
        regime_gts = [float(v.get("gt", 0.0)) for v in cand_regimes.values()]
        worst_gt = min(regime_gts) if regime_gts else 0.0
        if worst_gt < config.worst_regime_gt_min:
            return GateVerdict(
                "REJECT",
                f"worst_regime_gt ({worst_gt:.2f} < {config.worst_regime_gt_min})",
                gt_delta=cand_gt - base_gt,
                detail={"worst_regime_gt": worst_gt},
            )

    if init_n > 0:
        volume_mult = min(cand_n / init_n, config.volume_mult_cap)
        adjusted_cand_gt = cand_gt * volume_mult
        adjusted_base_gt = base_gt * min(base_n / init_n, config.volume_mult_cap)
    else:
        volume_mult = 1.0
        adjusted_cand_gt = cand_gt
        adjusted_base_gt = base_gt

    gt_delta = adjusted_cand_gt - adjusted_base_gt
    if gt_delta <= 0:
        return GateVerdict(
            "REJECT",
            f"no_adjusted_gt_improvement (raw_gt={cand_gt:.4f}, "
            f"vol_mult={volume_mult:.2f}, adj_delta={gt_delta:+.4f})",
            gt_delta=gt_delta,
            volume_mult=round(volume_mult, 2),
            adjusted_gt=round(adjusted_cand_gt, 4),
        )

    return GateVerdict(
        "ACCEPT",
        "",
        gt_delta=gt_delta,
        volume_mult=round(volume_mult, 2),
        adjusted_gt=round(adjusted_cand_gt, 4),
    )
