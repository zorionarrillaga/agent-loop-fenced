"""Pins for the fence itself.

The headline is ``test_a_proposer_that_games_the_steering_split_is_not_promoted``:
an adversarial proposer whose entire strategy is to raise a ratio by taking
almost no trades must not get a promotion, and the rejection must name the
reason.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from fenced_loop.data import BarSeries, DataSpec
from fenced_loop.fence import Fence, HoldoutBudget, audit
from fenced_loop.gates import GateConfig
from fenced_loop.holdout_runner import score_in_process, score_out_of_process
from fenced_loop.loop import LoopConfig, run_loop
from fenced_loop.prompt import (AgentView, HistoryRow, assert_no_forbidden_values,
                                forbidden_tokens, render_prompt)
from fenced_loop.proposers import MutationProposer, Proposal, parse_response
from fenced_loop.splits import (BudgetExhausted, FenceViolation, ScoreCard, Split)

REPO = Path(__file__).resolve().parent.parent
BASELINE = (REPO / "candidate" / "program.py").read_text()


@pytest.fixture(scope="module")
def small_data() -> DataSpec:
    return DataSpec.synthetic(train_sessions=90, validation_sessions=45,
                              holdout_sessions=45)


# ------------------------------------------------- 1. the typed channel


def test_agent_view_has_no_holdout_field():
    fields = set(AgentView.__dataclass_fields__)
    assert fields == AgentView.ALLOWED_FIELDS
    assert not any("holdout" in name.lower() for name in fields)
    assert not any("holdout" in name.lower() for name in HistoryRow.__dataclass_fields__)


def test_render_prompt_refuses_anything_but_a_view():
    with pytest.raises(FenceViolation):
        render_prompt({"iteration": 1})            # type: ignore[arg-type]


def test_scorecard_refuses_float_coercion():
    card = ScoreCard(Split.HOLDOUT, 12.3456)
    with pytest.raises(FenceViolation):
        float(card)


def test_scorecard_refuses_cross_split_comparison():
    validation = ScoreCard(Split.VALIDATION, 1.0)
    holdout = ScoreCard(Split.HOLDOUT, 2.0)
    with pytest.raises(FenceViolation):
        _ = holdout > validation
    assert ScoreCard(Split.VALIDATION, 2.0) > validation


def test_fence_rejects_a_view_with_an_extra_field(small_data):
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class LeakyView(AgentView):
        holdout_sharpe: float = 0.0

    fence = Fence(small_data, out_of_process_holdout=False)
    with pytest.raises(FenceViolation) as excinfo:
        fence.check_view(LeakyView(iteration=1, best_steering_score=0.0,
                                   steering_metric_name="x"))
    assert "holdout_sharpe" in str(excinfo.value)


# ----------------------------------------------- 2. the runtime scanner


def test_scanner_catches_a_planted_leak():
    with pytest.raises(FenceViolation):
        assert_no_forbidden_values("best holdout so far: 2.650710", [2.65071])


def test_scanner_does_not_fire_on_a_substring_of_a_longer_number():
    assert_no_forbidden_values("value 21.650712 is unrelated", [2.65071])


def test_scanner_skips_low_entropy_values_and_says_so():
    """A stated limitation, pinned so it cannot quietly become a false claim."""
    assert forbidden_tokens([1.54]) == ()
    assert_no_forbidden_values("profit_factor=1.54", [1.54])


def test_a_full_fenced_run_never_puts_a_holdout_number_in_a_prompt(small_data, tmp_path):
    result = run_loop(
        small_data, MutationProposer(seed=5), BASELINE,
        LoopConfig(iterations=6, fence_enabled=True, out_of_process_holdout=False,
                   workdir=tmp_path / "run", verbose=False),
    )
    assert result.fence is not None
    holdout_values = result.fence.forbidden_values()
    assert holdout_values, "the run must actually have looked at the holdout"
    # Rebuild every prompt the loop could have rendered and scan them all.
    for row_count in range(len(result.history) + 1):
        view = AgentView(
            iteration=row_count + 1,
            best_steering_score=result.best_steering_score,
            steering_metric_name="GT-score (validation split)",
            history=result.history[:row_count],
            program_source=result.best_source,
        )
        assert_no_forbidden_values(render_prompt(view), holdout_values,
                                   context=f"prompt@{row_count}")


# ------------------------------------------------ 3. the process boundary


def test_out_of_process_scoring_agrees_with_in_process(small_data, tmp_path):
    manifest = small_data.write_csvs(tmp_path / "data")
    child = score_out_of_process(BASELINE, str(manifest), "holdout")
    parent = score_in_process(BASELINE, str(manifest), "holdout")
    assert "error" not in child, child
    assert child["trades"] == parent["trades"]
    assert child["sharpe"] == pytest.approx(parent["sharpe"])


def test_out_of_process_scoring_contains_a_crashing_candidate(small_data, tmp_path):
    manifest = small_data.write_csvs(tmp_path / "data")
    crasher = BASELINE.replace(
        "    # Range filter",
        "    raise ValueError('boom')\n    # Range filter", 1
    )
    result = score_out_of_process(crasher, str(manifest), "holdout")
    assert "error" in result
    assert "candidate_crash" in result["error"] or "ValueError" in result["error"]


# ------------------------------------------------------- 4. the budget


def test_budget_records_every_look_and_then_refuses():
    budget = HoldoutBudget(limit=2)
    budget.spend(1, "first")
    budget.spend(2, "second")
    assert budget.used == 2 and budget.remaining == 0
    assert [t.reason for t in budget.touches] == ["first", "second"]
    with pytest.raises(BudgetExhausted) as excinfo:
        budget.spend(3, "third")
    assert "new data" in str(excinfo.value)


def test_fence_spends_budget_only_on_holdout_looks(small_data):
    fence = Fence(small_data, budget=HoldoutBudget(limit=3),
                  out_of_process_holdout=False)
    fence.train(BASELINE)
    fence.steering(BASELINE)
    fence.steering(BASELINE)
    assert fence.budget.used == 0
    fence.holdout(BASELINE, iteration=1, reason="check")
    assert fence.budget.used == 1


# ------------------------------------- 5. the headline: gaming is refused


GAMING_SOURCE = BASELINE.replace(
    "ORB_MIN_RANGE_PTS = 8.0", "ORB_MIN_RANGE_PTS = 90.0"
).replace(
    "VOL_FILTER_MULT = 1.5", "VOL_FILTER_MULT = 6.0"
).replace(
    "TP_MULTIPLIER = 1.5", "TP_MULTIPLIER = 0.1"
)


class GamingProposer:
    """Proposes one thing: raise the ratio by taking almost no trades.

    This is not a strawman. It is the direction every unconstrained ratio
    search travels, and it is the shape the original run's winner had.
    """

    name = "gaming"

    def __init__(self) -> None:
        self.calls = 0

    def propose(self, view: AgentView) -> Proposal | None:
        self.calls += 1
        return Proposal("Filter to only the very largest ranges on very high volume, "
                        "and take profit almost immediately", GAMING_SOURCE)


def test_the_gaming_candidate_really_does_score_better_on_a_ratio(small_data):
    """Establish the premise before testing the defence."""
    from fenced_loop.backtest import run_backtest
    from fenced_loop.metrics import compute_metrics
    from fenced_loop.program import load_program

    base = compute_metrics(run_backtest(load_program(BASELINE),
                                        small_data.bars(Split.TRAIN)))
    gamed = compute_metrics(run_backtest(load_program(GAMING_SOURCE),
                                         small_data.bars(Split.TRAIN)))
    assert gamed["trades"] < base["trades"] / 2, (gamed["trades"], base["trades"])


def test_a_proposer_that_games_the_steering_split_is_not_promoted(small_data, tmp_path):
    """THE fence test. Zero promotions, and the rejection names the gate."""
    proposer = GamingProposer()
    result = run_loop(
        small_data, proposer, BASELINE,
        LoopConfig(iterations=5, fence_enabled=True, out_of_process_holdout=False,
                   gate_config=GateConfig(min_trades=15),
                   workdir=tmp_path / "gamed", verbose=False),
    )
    assert proposer.calls == 5, "the proposer must actually have been consulted"
    assert result.promotions == 0
    assert result.best_source == BASELINE
    reasons = {row.reason for row in result.ledger.rows if row.status == "discard"}
    assert reasons, "the rejections must be recorded with reasons"
    assert any(re.match(r"(insufficient_trades|volume_floor)", r) for r in reasons), reasons


def test_the_same_candidate_is_promoted_when_the_fence_is_off(small_data, tmp_path):
    """The contrast that makes the previous test mean something.

    With the fence off and the objective set to the split that is later
    reported, the identical proposal is accepted -- so the difference is the
    fence, not the candidate.
    """
    result = run_loop(
        small_data, GamingProposer(), BASELINE,
        LoopConfig(iterations=3, fence_enabled=False, steering_split=Split.HOLDOUT,
                   objective_metric="sharpe", workdir=tmp_path / "unfenced",
                   verbose=False),
    )
    assert result.promotions >= 1
    assert result.best_source == GAMING_SOURCE


# ------------------------------------------------------- 6. data hygiene


def test_overlapping_sessions_between_splits_are_refused():
    frame = DataSpec.synthetic(train_sessions=20, validation_sessions=10,
                               holdout_sessions=10).bars(Split.TRAIN)
    with pytest.raises(ValueError) as excinfo:
        DataSpec(segments={
            Split.TRAIN: (BarSeries("a", frame),),
            Split.VALIDATION: (BarSeries("b", frame),),
            Split.HOLDOUT: (BarSeries("c", frame),),
        })
    assert "disjoint" in str(excinfo.value)


def test_a_missing_split_is_refused():
    frame = DataSpec.synthetic(train_sessions=20, validation_sessions=10,
                               holdout_sessions=10).bars(Split.TRAIN)
    with pytest.raises(ValueError):
        DataSpec(segments={Split.TRAIN: (BarSeries("a", frame),)})


# ---------------------------------------------------------- 7. the audit


def test_audit_flags_the_unfenced_arrangement():
    report = audit(steering_split=Split.HOLDOUT, fence_enabled=False,
                   n_iterations=60, n_promotions=10,
                   holdout_looks=0, holdout_budget=0)
    assert report.leaked
    assert "LEAK" in report.render()
    assert "cannot be read as evidence" in report.note


def test_audit_passes_the_fenced_arrangement():
    report = audit(steering_split=Split.VALIDATION, fence_enabled=True,
                   n_iterations=60, n_promotions=10,
                   holdout_looks=7, holdout_budget=10)
    assert not report.leaked
    assert "CLEAN" in report.render()


# ------------------------------------------------------- 8. the parsing


def test_marker_parsing_handles_markdown_fences():
    text = ("HYPOTHESIS: lower the target\n"
            "PROGRAM_START\n```python\nX = 1\n```\nPROGRAM_END\n")
    proposal = parse_response(text)
    assert proposal is not None
    assert proposal.hypothesis == "lower the target"
    assert proposal.source == "X = 1"


def test_truncated_response_is_a_skip_not_a_crash():
    assert parse_response("HYPOTHESIS: something\nPROGRAM_START\nX = 1") is None
    assert parse_response("") is None
    assert parse_response(None) is None


# ------------------------------- 9. the child really is somewhere else


def test_the_child_process_is_not_run_inside_the_split_directory(small_data, tmp_path,
                                                                 monkeypatch):
    """Pins the claim the README makes about the process boundary.

    The child gets an absolute manifest path and an empty scratch working
    directory, so a relative ``open()`` from a candidate that slipped past the
    static check lands somewhere with nothing in it.
    """
    import subprocess as sp

    from fenced_loop import holdout_runner

    manifest = small_data.write_csvs(tmp_path / "data")
    captured = {}
    real_run = sp.run

    def spy(cmd, **kwargs):
        captured.update(kwargs)
        captured["cwd_contents"] = sorted(p.name for p in Path(kwargs["cwd"]).iterdir())
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(holdout_runner.subprocess, "run", spy)
    result = holdout_runner.score_out_of_process(BASELINE, str(manifest), "holdout")

    assert "error" not in result, result
    assert captured["cwd"] != str(Path(manifest).parent)
    assert captured["cwd_contents"] == [], captured["cwd_contents"]
    assert captured["env"].get("HOME") == "/nonexistent"
    assert "PYTHONPATH" in captured["env"]
