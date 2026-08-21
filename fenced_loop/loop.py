"""The outer loop: propose, gate, evaluate, keep or revert, record.

Two arrangements run through the same code path so they can be compared on
identical data with an identical proposer:

``fence_enabled=True``  -- the agent is steered by the validation split, the
    train gates must pass, and the holdout can only veto, within budget.
``fence_enabled=False`` -- the arrangement that produced the failure this
    repository is about: the agent is steered directly by the split the run
    then reports as out-of-sample. It is kept runnable on purpose. A fence
    you cannot demonstrate is a claim, not a mechanism.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fenced_loop.backtest import CandidateCrash, run_backtest
from fenced_loop.data import DataSpec
from fenced_loop.fence import (AcceptanceRule, AuditReport, Decision, Fence,
                               HoldoutBudget, audit)
from fenced_loop.gates import GateConfig
from fenced_loop.ledger import Ledger, LedgerRow
from fenced_loop.metrics import compute_metrics
from fenced_loop.program import ProgramError, load_program, static_safety_check
from fenced_loop.prompt import AgentView, HistoryRow, render_prompt
from fenced_loop.proposers import Proposer
from fenced_loop.splits import BudgetExhausted, ScoreCard, Split


@dataclass
class LoopConfig:
    iterations: int = 40
    fence_enabled: bool = True
    steering_split: Split = Split.VALIDATION
    objective_metric: str = "gt"
    gate_config: GateConfig = field(default_factory=GateConfig)
    holdout_budget: int = 10
    dsr_floor: float = 0.60
    out_of_process_holdout: bool = True
    pause_between: float = 0.0
    workdir: Path = field(default_factory=lambda: Path("runs/latest"))
    git_dir: Path | None = None
    tracked_file: str | None = None
    verbose: bool = True


class UnfencedObjective:
    """The original arrangement: one split, scored directly, handed to the agent.

    Kept so the failure is reproducible rather than described. Note what is
    missing compared with :class:`~fenced_loop.fence.Fence`: no gate cascade,
    no budget, no process boundary, no provenance on the returned number, and
    nothing at all standing between the split being scored and the prompt.
    """

    def __init__(self, data: DataSpec, split: Split = Split.HOLDOUT,
                 metric: str = "sharpe") -> None:
        self.data = data
        self.split = split
        self.metric = metric

    def score(self, source: str) -> tuple[float, dict[str, Any]]:
        program = load_program(source)
        try:
            trades = run_backtest(program, self.data.bars(self.split))
        except CandidateCrash as exc:
            raise ProgramError(str(exc)) from exc
        metrics = compute_metrics(trades)
        return float(metrics.get(self.metric, 0.0)), metrics


@dataclass
class LoopResult:
    best_source: str
    best_hypothesis: str
    best_steering_score: float
    iterations: int
    promotions: int
    ledger: Ledger
    audit: AuditReport
    fence: Fence | None
    history: tuple[HistoryRow, ...]
    baseline_train_metrics: dict[str, Any]


def run_loop(
    data: DataSpec,
    proposer: Proposer,
    baseline_source: str,
    config: LoopConfig | None = None,
    program_notes: str = "",
) -> LoopResult:
    config = config or LoopConfig()
    config.workdir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(config.workdir / "results.tsv",
                    git_dir=config.git_dir, tracked_file=config.tracked_file)

    fence: Fence | None = None
    unfenced: UnfencedObjective | None = None

    baseline_train = compute_metrics(
        run_backtest(load_program(baseline_source), data.bars(Split.TRAIN))
    )

    if config.fence_enabled:
        fence = Fence(
            data,
            budget=HoldoutBudget(limit=config.holdout_budget),
            gate_config=config.gate_config,
            dsr_floor=config.dsr_floor,
            out_of_process_holdout=config.out_of_process_holdout,
            workdir=config.workdir / "data",
        )
        rule = AcceptanceRule(fence, initial_baseline_trades=int(baseline_train["trades"]))
        best_card = fence.steering(baseline_source)
        steering_split = Split.VALIDATION
        metric_name = "GT-score (validation split)"
    else:
        unfenced = UnfencedObjective(data, config.steering_split, config.objective_metric)
        best_value, _ = unfenced.score(baseline_source)
        best_card = ScoreCard(config.steering_split, best_value)
        rule = None
        steering_split = config.steering_split
        metric_name = f"{config.objective_metric} ({config.steering_split.value} split)"

    best_source = baseline_source
    best_hypothesis = "baseline"
    history: list[HistoryRow] = []
    promotions = 0
    budget_exhausted = False

    ledger.append(LedgerRow(
        iteration=0, status="baseline", steering_split=steering_split.value,
        steering_score=best_card.value, best_steering_score=best_card.value,
        train_trades=int(baseline_train["trades"]), train_gt=float(baseline_train["gt"]),
        hypothesis="baseline", commit=ledger.head(),
    ))
    _say(config, f"[0] baseline {metric_name} = {best_card.value:.6f} "
                 f"(train n={baseline_train['trades']}, gt={baseline_train['gt']:.4f})")

    for iteration in range(1, config.iterations + 1):
        view = AgentView(
            iteration=iteration,
            best_steering_score=best_card.value,
            steering_metric_name=metric_name,
            history=tuple(history[-15:]),
            program_source=best_source,
            program_notes=program_notes,
            train_summary=_train_summary(baseline_train, best_source, data),
        )

        if fence is not None:
            fence.check_view(view)
            fence.assert_channel_clean(render_prompt(view), context="rendered prompt")

        proposal = proposer.propose(view)
        if proposal is None:
            ledger.append(LedgerRow(iteration=iteration, status="skip",
                                    reason="proposer returned nothing",
                                    steering_split=steering_split.value,
                                    best_steering_score=best_card.value))
            _say(config, f"[{iteration}] proposer returned nothing -- skipped")
            if getattr(proposer, "exhausted", False):
                break
            continue

        report = static_safety_check(proposal.source)
        if not report.ok:
            _record(ledger, history, iteration, "unsafe", "; ".join(report.violations),
                    proposal.hypothesis, steering_split, best_card, baseline_train)
            _say(config, f"[{iteration}] unsafe -- {report.violations[0]}")
            continue

        if fence is not None:
            try:
                decision, steering_card = rule(
                    iteration=iteration,
                    candidate_source=proposal.source,
                    baseline_train_metrics=baseline_train,
                    best_steering=best_card,
                )
            except BudgetExhausted as exc:
                budget_exhausted = True
                decision, steering_card = Decision(
                    False, "holdout_veto", f"budget_exhausted: {exc}"
                ), None
            accepted = decision.accept
            reason = decision.reason
            stage = decision.stage
            train_metrics = decision.train_metrics or {}
            steering_value = decision.steering_value
            holdout_dsr = decision.holdout_dsr
            consulted = decision.holdout_consulted
            if accepted and steering_card is not None:
                best_card = steering_card
        else:
            stage, consulted, holdout_dsr = "unfenced", False, None
            try:
                steering_value, metrics = unfenced.score(proposal.source)
            except ProgramError as exc:
                _record(ledger, history, iteration, "crash", str(exc), proposal.hypothesis,
                        steering_split, best_card, baseline_train)
                _say(config, f"[{iteration}] crash -- {exc}")
                continue
            train_metrics = compute_metrics(
                run_backtest(load_program(proposal.source), data.bars(Split.TRAIN))
            )
            accepted = steering_value > best_card.value
            reason = "" if accepted else (
                f"no_improvement ({steering_value:.4f} <= {best_card.value:.4f})"
            )
            if accepted:
                best_card = ScoreCard(steering_split, steering_value)

        status = "KEEP" if accepted else "discard"
        if accepted:
            best_source = proposal.source
            best_hypothesis = proposal.hypothesis
            promotions += 1
            commit = ledger.commit(
                f"{proposal.hypothesis} | {metric_name}: {best_card.value:.4f}"
            )
        else:
            commit = ""

        ledger.append(LedgerRow(
            iteration=iteration, status=status, stage=stage, reason=reason,
            steering_split=steering_split.value, steering_score=steering_value,
            best_steering_score=best_card.value,
            train_trades=int(train_metrics.get("trades", 0)),
            train_gt=float(train_metrics.get("gt", 0.0)),
            holdout_consulted=consulted, holdout_dsr=holdout_dsr,
            commit=commit, hypothesis=proposal.hypothesis,
        ))
        history.append(HistoryRow(
            iteration=iteration, hypothesis=proposal.hypothesis, status=status,
            steering_score=steering_value, train_trades=int(train_metrics.get("trades", 0)),
            reject_reason=reason,
        ))

        mark = "KEEP" if accepted else "  . "
        _say(config, f"[{iteration}] {mark} {metric_name.split()[0]}={steering_value:>10.4f} "
                     f"best={best_card.value:>10.4f} n={int(train_metrics.get('trades', 0)):<4d} "
                     f"{('' if accepted else stage + ': ' + reason)[:88]}")

        if fence is not None and fence.budget.remaining == 0 and not budget_exhausted:
            budget_exhausted = True
            _say(config, f"     holdout budget exhausted after {fence.budget.used} looks; "
                         f"no further promotions will be certified")

        if config.pause_between:
            time.sleep(config.pause_between)

    report = audit(
        steering_split=steering_split,
        fence_enabled=config.fence_enabled,
        n_iterations=config.iterations,
        n_promotions=promotions,
        holdout_looks=fence.budget.used if fence else 0,
        holdout_budget=fence.budget.limit if fence else 0,
    )
    ledger.write_summary(config.workdir / "summary.json", extra={
        "audit": {
            "steering_split": report.steering_split.value,
            "fence_enabled": report.fence_enabled,
            "leaked": report.leaked,
            "holdout_looks": report.holdout_looks,
            "holdout_budget": report.holdout_budget,
            "note": report.note,
        },
        "best_hypothesis": best_hypothesis,
        "best_steering_score": best_card.value,
    })
    (config.workdir / "best_program.py").write_text(best_source)

    return LoopResult(
        best_source=best_source, best_hypothesis=best_hypothesis,
        best_steering_score=best_card.value, iterations=config.iterations,
        promotions=promotions, ledger=ledger, audit=report, fence=fence,
        history=tuple(history), baseline_train_metrics=baseline_train,
    )


def _train_summary(baseline_train: dict[str, Any], source: str, data: DataSpec) -> str:
    """Train-split diagnostics. The agent is allowed to see all of this."""
    try:
        metrics = compute_metrics(run_backtest(load_program(source), data.bars(Split.TRAIN)))
    except Exception:
        metrics = baseline_train
    return (
        f"  trades={metrics.get('trades')}  sessions={metrics.get('sessions')}  "
        f"pnl=${metrics.get('pnl_usd')}  win_rate={metrics.get('wr')}%  "
        f"profit_factor={metrics.get('pf')}  gt={metrics.get('gt')}\n"
        f"  per-quarter: {metrics.get('regime_breakdown')}"
    )


def _record(ledger: Ledger, history: list[HistoryRow], iteration: int, status: str,
            reason: str, hypothesis: str, split: Split, best: ScoreCard,
            baseline_train: dict[str, Any]) -> None:
    ledger.append(LedgerRow(iteration=iteration, status=status, reason=reason,
                            steering_split=split.value, best_steering_score=best.value,
                            hypothesis=hypothesis))
    history.append(HistoryRow(iteration=iteration, hypothesis=hypothesis, status=status,
                              steering_score=0.0, train_trades=0, reject_reason=reason))


def _say(config: LoopConfig, message: str) -> None:
    if config.verbose:
        print(message, flush=True)
