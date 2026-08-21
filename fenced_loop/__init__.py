"""A fenced agent optimisation loop.

An LLM proposes edits to a candidate program; a harness compiles, runs,
scores and either commits or reverts them. The scoring half is *fenced*:
the number the agent is steered by and the number used to judge the run
are computed on different data, by different processes, and the second
one can never reach the agent.

Public surface:
    Split, ScoreCard, FenceViolation      -- fenced_loop.splits
    probabilistic_sharpe_ratio,
    deflated_sharpe_ratio                 -- fenced_loop.statistics
    compute_metrics, compute_gt_score     -- fenced_loop.metrics
    score_experiment                      -- fenced_loop.gates
    Fence, HoldoutBudget, AcceptanceRule  -- fenced_loop.fence
    DataSpec, BarSeries                   -- fenced_loop.data
    run_loop, LoopConfig                  -- fenced_loop.loop
"""

__version__ = "1.0.0"

from fenced_loop.splits import FenceViolation, ScoreCard, Split

__all__ = ["FenceViolation", "ScoreCard", "Split", "__version__"]
