"""End-to-end pins for the loop and its ledger."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from fenced_loop.data import DataSpec
from fenced_loop.ledger import COLUMNS
from fenced_loop.loop import LoopConfig, run_loop
from fenced_loop.proposers import MutationProposer, ScriptedProposer
from fenced_loop.splits import Split

REPO = Path(__file__).resolve().parent.parent
BASELINE = (REPO / "candidate" / "program.py").read_text()


@pytest.fixture(scope="module")
def small_data() -> DataSpec:
    return DataSpec.synthetic(train_sessions=90, validation_sessions=45,
                              holdout_sessions=45)


def test_loop_runs_end_to_end_and_writes_its_artifacts(small_data, tmp_path):
    result = run_loop(
        small_data, MutationProposer(seed=11), BASELINE,
        LoopConfig(iterations=5, out_of_process_holdout=False,
                   workdir=tmp_path / "run", verbose=False),
    )
    assert (tmp_path / "run" / "results.tsv").exists()
    assert (tmp_path / "run" / "summary.json").exists()
    assert (tmp_path / "run" / "best_program.py").read_text() == result.best_source


def test_every_ledger_row_states_which_split_its_score_came_from(small_data, tmp_path):
    """The original TSV had a column called 'score' and no provenance at all."""
    run_loop(small_data, MutationProposer(seed=11), BASELINE,
             LoopConfig(iterations=4, out_of_process_holdout=False,
                        workdir=tmp_path / "run", verbose=False))
    with (tmp_path / "run" / "results.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert rows
    assert "steering_split" in COLUMNS
    assert {r["steering_split"] for r in rows} == {"validation"}


def test_summary_records_the_audit(small_data, tmp_path):
    run_loop(small_data, MutationProposer(seed=11), BASELINE,
             LoopConfig(iterations=3, out_of_process_holdout=False,
                        workdir=tmp_path / "run", verbose=False))
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert summary["audit"]["steering_split"] == "validation"
    assert summary["audit"]["leaked"] is False
    assert summary["audit"]["holdout_budget"] == 10


def test_the_loop_never_touches_git_unless_asked(small_data, tmp_path):
    """Importing and running the package must not be able to mutate a repository."""
    result = run_loop(small_data, MutationProposer(seed=3), BASELINE,
                      LoopConfig(iterations=3, out_of_process_holdout=False,
                                 workdir=tmp_path / "run", verbose=False))
    assert not (tmp_path / "run" / ".git").exists()
    assert result.ledger.git_dir is None
    assert result.ledger.git_enabled is False
    assert result.ledger.commit("would be a commit") == ""
    assert all(row.commit == "" for row in result.ledger.rows)


def test_an_unsafe_proposal_is_recorded_and_reverted(small_data, tmp_path):
    hostile = "import os\n" + BASELINE
    proposer = ScriptedProposer([("try to import os", hostile)])
    result = run_loop(small_data, proposer, BASELINE,
                      LoopConfig(iterations=2, out_of_process_holdout=False,
                                 workdir=tmp_path / "run", verbose=False))
    statuses = [row.status for row in result.ledger.rows]
    assert "unsafe" in statuses
    assert result.best_source == BASELINE
    assert result.promotions == 0


def test_a_crashing_candidate_is_contained(small_data, tmp_path):
    crasher = BASELINE.replace(
        "    # Range filter", "    raise ValueError('boom')\n    # Range filter", 1
    )
    result = run_loop(small_data, ScriptedProposer([("crash", crasher)]), BASELINE,
                      LoopConfig(iterations=2, out_of_process_holdout=False,
                                 workdir=tmp_path / "run", verbose=False))
    assert result.promotions == 0
    assert result.best_source == BASELINE


def test_budget_exhaustion_stops_promotions_but_not_the_run(small_data, tmp_path):
    result = run_loop(
        small_data, MutationProposer(seed=2), BASELINE,
        LoopConfig(iterations=12, holdout_budget=2, out_of_process_holdout=False,
                   workdir=tmp_path / "run", verbose=False),
    )
    assert result.fence is not None
    assert result.fence.budget.used <= 2
    assert len(result.ledger.rows) >= 10, "the run continues after the budget is spent"


def test_unfenced_arrangement_is_reproducible_and_flagged(small_data, tmp_path):
    result = run_loop(
        small_data, MutationProposer(seed=11), BASELINE,
        LoopConfig(iterations=6, fence_enabled=False, steering_split=Split.HOLDOUT,
                   objective_metric="sharpe", workdir=tmp_path / "run", verbose=False),
    )
    assert result.audit.leaked
    assert result.fence is None
