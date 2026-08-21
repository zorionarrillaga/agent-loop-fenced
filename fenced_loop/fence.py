"""The fence.

The problem
-----------
An agent that is shown a scalar and asked to raise it will raise it. If that
scalar is computed on segment X, then after N iterations of keep-or-revert the
agent has performed N steps of selection against X, and X is in-sample --
whatever the calendar says about it. Chronological ordering does not make a
split out-of-sample. *Not having been selected on* makes a split out-of-sample.

A worked example, from the run this repository is built around: a loop
reported "SCORE = OOS Sharpe on the last two periods", fed that score back to
the agent every iteration as ``CURRENT BEST SCORE``, kept the proposal when it
rose and reverted it when it fell, and terminated with an out-of-sample Sharpe
of 54.03. The harness did exactly what it was written to do. The objective was
reachable.

The fence
---------
Five mechanisms, each of which is separately testable:

1. **Three splits with different rights.**
   ``TRAIN`` the agent may see in full. ``VALIDATION`` yields exactly one
   scalar per iteration -- this channel is *expected* to leak, that is what
   steering is. ``HOLDOUT`` yields nothing to the agent, ever.

2. **A typed channel.**
   The prompt is rendered from an :class:`~fenced_loop.prompt.AgentView` whose
   field set contains no holdout quantity, and scores are
   :class:`~fenced_loop.splits.ScoreCard` objects that refuse ``float()`` and
   refuse cross-split comparison. Every rendered prompt is additionally
   scanned for every holdout number this run has produced.

3. **A process boundary.**
   Holdout scoring happens in a child interpreter with a scrubbed environment.
   Candidate code cannot reach the harness's objects even if the static
   safety check misses something.

4. **A veto, not a maximand -- with a counted budget.**
   The holdout is never maximised and never ranked on. It can only *refuse* a
   promotion that has already passed the train gates and improved the steering
   score. Each refusal costs one look from a fixed budget, and every look is
   recorded with its iteration and reason. A veto with a budget of K leaks at
   most K bits; a maximand leaks without bound.

5. **Deflation by the loop's own trial count.**
   The veto threshold is a Deflated Sharpe Ratio computed against the number
   of trials the search has actually run -- a number the loop knows exactly.
   The more the search looks, the higher the bar the winner must clear. See
   :mod:`fenced_loop.statistics`.

What this does not do
---------------------
It does not make a holdout reusable. Spend the budget and the holdout is
consumed; the honest move then is new data, not a bigger budget. It does not
detect a leak that arrives through the data itself -- overlapping sessions
between splits are refused by :class:`~fenced_loop.data.DataSpec`, but a
feature computed across the split boundary is the author's problem.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fenced_loop.backtest import CandidateCrash, run_backtest
from fenced_loop.data import DataSpec
from fenced_loop.gates import GateConfig, GateVerdict, score_experiment
from fenced_loop.holdout_runner import score_out_of_process
from fenced_loop.metrics import compute_metrics, sharpe_sample_from_metrics
from fenced_loop.program import ProgramError, load_program, static_safety_check
from fenced_loop.prompt import AgentView, assert_no_forbidden_values
from fenced_loop.splits import BudgetExhausted, FenceViolation, ScoreCard, Split
from fenced_loop.statistics import deflated_sharpe_ratio, sharpe_variance_from_trials

STEERING_SPLIT = Split.VALIDATION
STEERING_METRIC = "gt"


@dataclass(frozen=True)
class Touch:
    """One look at the holdout, recorded at the moment it is spent."""

    iteration: int
    reason: str
    timestamp: str


@dataclass
class HoldoutBudget:
    """A fixed number of looks at the holdout, and a record of each one."""

    limit: int = 10
    touches: list[Touch] = field(default_factory=list)

    @property
    def used(self) -> int:
        return len(self.touches)

    @property
    def remaining(self) -> int:
        return max(self.limit - self.used, 0)

    def spend(self, iteration: int, reason: str) -> Touch:
        if self.remaining <= 0:
            raise BudgetExhausted(
                f"holdout budget of {self.limit} looks is spent "
                f"(last: {self.touches[-1].reason if self.touches else 'n/a'}); "
                "a bigger budget is not the fix, new data is"
            )
        touch = Touch(iteration, reason, datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.touches.append(touch)
        return touch


@dataclass(frozen=True)
class Decision:
    """The outcome of one acceptance evaluation, with the stage that decided it."""

    accept: bool
    stage: str                  # safety | train_gates | steering | holdout_veto | accepted
    reason: str = ""
    train_metrics: dict[str, Any] = field(default_factory=dict)
    steering_value: float = 0.0
    holdout_consulted: bool = False
    holdout_dsr: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)


class Fence:
    """Owns the splits, the budget, and the right to look at the holdout."""

    def __init__(
        self,
        data: DataSpec,
        budget: HoldoutBudget | None = None,
        gate_config: GateConfig = GateConfig(),
        dsr_floor: float = 0.60,
        min_holdout_observations: int = 10,
        out_of_process_holdout: bool = True,
        workdir: str | Path | None = None,
    ) -> None:
        self._data = data
        self.budget = budget or HoldoutBudget()
        self.gate_config = gate_config
        self.dsr_floor = dsr_floor
        self.min_holdout_observations = min_holdout_observations
        self.out_of_process_holdout = out_of_process_holdout

        self._holdout_values: list[float] = []
        self._trial_sharpes: list[float] = []
        self._materialised: Path | None = None
        self._workdir = Path(workdir) if workdir else None

    # ------------------------------------------------------------- scoring

    def _score(self, source: str, split: Split) -> dict[str, Any]:
        program = load_program(source)
        try:
            trades = run_backtest(program, self._data.bars(split))
        except CandidateCrash as exc:
            return {"error": str(exc)}
        return compute_metrics(trades)

    def train(self, source: str) -> ScoreCard:
        """Free. The agent may see everything about this split."""
        metrics = self._score(source, Split.TRAIN)
        return ScoreCard(Split.TRAIN, float(metrics.get(STEERING_METRIC, 0.0)), metrics)

    def steering(self, source: str) -> ScoreCard:
        """Free. One scalar per iteration crosses to the agent from here."""
        metrics = self._score(source, Split.VALIDATION)
        value = float(metrics.get(STEERING_METRIC, 0.0))
        self._trial_sharpes.append(float(metrics.get("sharpe_per_observation", 0.0)))
        return ScoreCard(Split.VALIDATION, value, metrics, label="steering")

    def holdout(self, source: str, iteration: int, reason: str) -> ScoreCard:
        """Costs one look from the budget. Never reaches the agent."""
        self.budget.spend(iteration, reason)
        if self.out_of_process_holdout:
            manifest = self._materialise()
            metrics = score_out_of_process(source, str(manifest), Split.HOLDOUT.value)
        else:
            metrics = self._score(source, Split.HOLDOUT)
        value = float(metrics.get(STEERING_METRIC, 0.0))
        self._holdout_values.extend(
            float(v) for v in (value, metrics.get("sharpe", 0.0), metrics.get("pnl_usd", 0.0))
        )
        return ScoreCard(Split.HOLDOUT, value, metrics, label=reason)

    def _materialise(self) -> Path:
        """Write the splits to a directory the parent process never advertises."""
        if self._materialised is None:
            root = self._workdir or Path(tempfile.mkdtemp(prefix="fenced_loop_data_"))
            self._materialised = self._data.write_csvs(root)
        return self._materialised

    # -------------------------------------------------------------- channel

    def forbidden_values(self) -> tuple[float, ...]:
        """Every holdout-derived number this run has produced."""
        return tuple(self._holdout_values)

    def assert_channel_clean(self, text: str, context: str = "prompt") -> None:
        assert_no_forbidden_values(text, self._holdout_values, context=context)

    def check_view(self, view: AgentView) -> None:
        """Structural check: the view carries no field outside the allowlist."""
        actual = set(view.__dataclass_fields__)
        extra = actual - AgentView.ALLOWED_FIELDS
        if extra:
            raise FenceViolation(f"AgentView carries non-allowlisted fields: {sorted(extra)}")

    # ------------------------------------------------------------ statistics

    def trial_sharpe_variance(self) -> float:
        return sharpe_variance_from_trials(self._trial_sharpes)

    @property
    def n_trials(self) -> int:
        return len(self._trial_sharpes)

    def holdout_dsr(self, holdout_metrics: dict[str, Any]) -> float:
        """Deflated Sharpe of a holdout result, at this run's realised trial count.

        Returns 0.0 below ``min_holdout_observations``. This is worth stating
        plainly because it is the limit of the statistic: the ``sqrt(n - 1)``
        term punishes a short sample only linearly in ``sqrt(n)``, while a
        Sharpe estimated from a handful of sessions can be arbitrarily large.
        A program that took two trades can therefore carry a high deflated
        Sharpe. No single statistic closes that door -- the sample-size gate
        and the volume floor in :mod:`fenced_loop.gates` do, and this guard is
        the same idea applied where the statistic is computed.
        """
        sample = sharpe_sample_from_metrics(holdout_metrics)
        if sample.n_observations < max(2, self.min_holdout_observations):
            return 0.0
        if sample.sharpe_per_observation <= 0:
            return 0.0
        try:
            return deflated_sharpe_ratio(
                sample,
                n_trials=max(self.n_trials, 1),
                sharpe_variance_across_trials=self.trial_sharpe_variance(),
            )
        except Exception:
            return 0.0


class AcceptanceRule:
    """Safety, then train gates, then steering, then the holdout veto -- in that order.

    The order is the design. Every stage before the veto is free, so the
    holdout budget is spent only on candidates that already look like
    promotions. That bounds holdout looks by the number of *promotions
    attempted*, not by the number of iterations.
    """

    def __init__(self, fence: Fence, initial_baseline_trades: int = 0) -> None:
        self.fence = fence
        self.initial_baseline_trades = initial_baseline_trades

    def __call__(
        self,
        *,
        iteration: int,
        candidate_source: str,
        baseline_train_metrics: dict[str, Any],
        best_steering: ScoreCard,
    ) -> tuple[Decision, ScoreCard | None]:
        report = static_safety_check(candidate_source)
        if not report.ok:
            return Decision(False, "safety", "; ".join(report.violations)), None

        try:
            train_card = self.fence.train(candidate_source)
        except (ProgramError, CandidateCrash) as exc:
            return Decision(False, "safety", f"load_or_run_failed: {exc}"), None
        if "error" in train_card.metrics:
            return Decision(False, "safety", str(train_card.metrics["error"])), None

        verdict: GateVerdict = score_experiment(
            baseline_train_metrics, dict(train_card.metrics),
            config=self.fence.gate_config,
            initial_baseline_trades=self.initial_baseline_trades,
        )
        if not verdict.accepted:
            return Decision(False, "train_gates", verdict.reject_reason,
                            train_metrics=dict(train_card.metrics),
                            detail={"gate": verdict.reject_reason}), None

        steering_card = self.fence.steering(candidate_source)
        if not steering_card > best_steering:
            return Decision(
                False, "steering",
                f"no_steering_improvement ({steering_card.value:.4f} <= {best_steering.value:.4f})",
                train_metrics=dict(train_card.metrics),
                steering_value=steering_card.value,
            ), steering_card

        try:
            holdout_card = self.fence.holdout(
                candidate_source, iteration, reason=f"promotion_check_iter_{iteration}"
            )
        except BudgetExhausted as exc:
            return Decision(
                False, "holdout_veto", f"budget_exhausted: {exc}",
                train_metrics=dict(train_card.metrics),
                steering_value=steering_card.value,
            ), steering_card
        if "error" in holdout_card.metrics:
            return Decision(
                False, "holdout_veto", f"holdout_scoring_failed: {holdout_card.metrics['error']}",
                train_metrics=dict(train_card.metrics),
                steering_value=steering_card.value, holdout_consulted=True,
            ), steering_card

        dsr = self.fence.holdout_dsr(dict(holdout_card.metrics))
        holdout_n = int(holdout_card.metrics.get("trades", 0))
        if holdout_n < self.fence.gate_config.min_trades:
            return Decision(
                False, "holdout_veto",
                f"holdout_insufficient_trades ({holdout_n} < {self.fence.gate_config.min_trades})",
                train_metrics=dict(train_card.metrics),
                steering_value=steering_card.value,
                holdout_consulted=True, holdout_dsr=dsr,
            ), steering_card

        if dsr < self.fence.dsr_floor:
            return Decision(
                False, "holdout_veto",
                f"deflated_sharpe_below_floor ({dsr:.4f} < {self.fence.dsr_floor:.2f} "
                f"at {self.fence.n_trials} trials)",
                train_metrics=dict(train_card.metrics),
                steering_value=steering_card.value,
                holdout_consulted=True, holdout_dsr=dsr,
            ), steering_card

        return Decision(
            True, "accepted", "",
            train_metrics=dict(train_card.metrics),
            steering_value=steering_card.value,
            holdout_consulted=True, holdout_dsr=dsr,
            detail={"gate_delta": verdict.gt_delta, "volume_mult": verdict.volume_mult},
        ), steering_card


# ---------------------------------------------------------------- auditing


@dataclass(frozen=True)
class AuditReport:
    steering_split: Split
    fence_enabled: bool
    leaked: bool
    n_iterations: int
    n_promotions: int
    holdout_looks: int
    holdout_budget: int
    selection_bits_on_steering: float
    note: str

    def render(self) -> str:
        verdict = "LEAK" if self.leaked else "CLEAN"
        return (
            f"[{verdict}] steering split = {self.steering_split.value}\n"
            f"  fence enabled          : {self.fence_enabled}\n"
            f"  iterations             : {self.n_iterations}\n"
            f"  promotions             : {self.n_promotions}\n"
            f"  holdout looks / budget : {self.holdout_looks} / {self.holdout_budget}\n"
            f"  selection pressure applied to the steering split: "
            f"~{self.selection_bits_on_steering:.1f} bits\n"
            f"  {self.note}"
        )


def audit(
    *,
    steering_split: Split,
    fence_enabled: bool,
    n_iterations: int,
    n_promotions: int,
    holdout_looks: int,
    holdout_budget: int,
) -> AuditReport:
    """Provenance audit of a completed run.

    The leak test is structural, not statistical: it asks which split the
    accept decision was conditioned on. A statistical test would have to
    out-argue a search that is optimising against it. Provenance does not.
    """
    import math

    leaked = steering_split is Split.HOLDOUT
    bits = math.log2(max(n_iterations, 1)) if n_iterations else 0.0
    if leaked:
        note = (
            "The number this run reports as out-of-sample was the number it was "
            "steered by. It is an in-sample fit statistic and cannot be read as "
            "evidence of generalisation at any magnitude."
        )
    else:
        note = (
            "The reported holdout figure was consulted only as a veto, within "
            f"budget, and never entered the agent channel."
        )
    return AuditReport(
        steering_split=steering_split,
        fence_enabled=fence_enabled,
        leaked=leaked,
        n_iterations=n_iterations,
        n_promotions=n_promotions,
        holdout_looks=holdout_looks,
        holdout_budget=holdout_budget,
        selection_bits_on_steering=bits,
        note=note,
    )
