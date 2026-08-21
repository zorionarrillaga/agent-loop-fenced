"""The agent-facing channel, and the only thing allowed through it.

Everything the agent ever sees is assembled from an :class:`AgentView`. The
view is a frozen dataclass with a fixed set of fields, none of which is
holdout-derived, and the prompt renderer accepts nothing else. That is the
first half of the fence: a holdout number cannot reach the agent because
there is no field to put it in and no parameter to pass it through.

The second half is :func:`assert_no_forbidden_values`, a runtime scan of the
rendered text. Types stop the honest mistake -- someone adding a helpful
"holdout so far" line to the prompt. The scan stops the mistake that gets past
types: a holdout number laundered through a float, a formatted string, or a
diagnostic that was never meant to ship.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from fenced_loop.splits import FenceViolation


@dataclass(frozen=True)
class HistoryRow:
    """One past iteration, as the agent is allowed to remember it.

    There is deliberately no holdout field. Adding one is the whole failure
    this repository is about, and ``tests/test_fence.py`` asserts the field set.
    """

    iteration: int
    hypothesis: str
    status: str                 # KEEP | discard | syntax_error | crash | unsafe
    steering_score: float       # validation only
    train_trades: int
    reject_reason: str = ""


@dataclass(frozen=True)
class AgentView:
    """Everything the agent may condition on. Nothing outside this reaches it."""

    iteration: int
    best_steering_score: float
    steering_metric_name: str
    history: tuple[HistoryRow, ...] = ()
    program_source: str = ""
    program_notes: str = ""
    train_summary: str = ""

    ALLOWED_FIELDS = frozenset({
        "iteration", "best_steering_score", "steering_metric_name",
        "history", "program_source", "program_notes", "train_summary",
    })


PROMPT_TEMPLATE = """You are an autonomous research agent improving a candidate trading program.
You are iteration {iteration} of a long-running search loop.

CURRENT BEST {metric} : {best:.6f}   (higher is better)

TRAIN-SPLIT DIAGNOSTICS FOR THE CURRENT PROGRAM:
{train_summary}

WHAT HAS ALREADY BEEN TRIED:
{history}

CURRENT PROGRAM:
```python
{source}
```

NOTES FOR THE AUTHOR OF THIS PROGRAM:
{notes}

YOUR TASK:
1. Read the history. Do not repeat a change that was already discarded.
2. Form ONE hypothesis about a change that could improve the score.
3. Output the COMPLETE new program with that ONE change applied.

RULES:
- Exactly ONE change per iteration, parameter OR structural, never both.
- No look-ahead: a decision may use only the bar being processed and state
  accumulated from strictly earlier bars.
- No hardcoded dates or price levels.
- Keep the signatures of check_entry and compute_bracket.
- No imports beyond math and numpy. No file, process or network access.
- The file must be valid Python.

OUTPUT FORMAT (follow EXACTLY):
HYPOTHESIS: <one sentence: what you are changing and why>
PROGRAM_START
<complete program source>
PROGRAM_END"""


def render_history(rows: Sequence[HistoryRow], limit: int = 15) -> str:
    if not rows:
        return "(nothing yet -- this is the first iteration)"
    lines = []
    for row in rows[-limit:]:
        tail = f" [{row.reject_reason}]" if row.reject_reason else ""
        lines.append(
            f"  #{row.iteration:<4d} {row.status:<12s} score={row.steering_score:>10.4f} "
            f"n={row.train_trades:<5d} {row.hypothesis[:150]}{tail}"
        )
    return "\n".join(lines)


def render_prompt(view: AgentView) -> str:
    """Build the agent prompt. Takes an :class:`AgentView` and nothing else."""
    if not isinstance(view, AgentView):
        raise FenceViolation(
            "render_prompt accepts only an AgentView; passing raw scores here is "
            "how a holdout value reaches the agent"
        )
    return PROMPT_TEMPLATE.format(
        iteration=view.iteration,
        metric=view.steering_metric_name,
        best=view.best_steering_score,
        train_summary=view.train_summary or "(none)",
        history=render_history(view.history),
        source=view.program_source,
        notes=view.program_notes or "(none)",
    )


MIN_SIGNIFICANT_DIGITS = 5


def _significant_digits(text: str) -> int:
    """Information content of a rendering, ignoring leading and trailing zeros.

    ``1.5400`` carries the same three digits as ``1.54``; padding it out with
    format zeros does not make it a distinctive token.
    """
    digits = text.strip("-").replace(".", "").lstrip("0").rstrip("0")
    return len(digits)


def forbidden_tokens(values: Iterable[float]) -> tuple[str, ...]:
    """Every plausible rendering of a holdout-derived number, above an entropy floor.

    A leak rarely arrives as ``repr(x)``. It arrives as ``f"{x:.4f}"`` in a log
    line someone pasted into the prompt, so all the formats this codebase
    actually uses are covered.

    Renderings with fewer than :data:`MIN_SIGNIFICANT_DIGITS` significant
    digits are **not** enforced. ``1.54`` is a plausible profit factor, a
    plausible multiplier and a plausible holdout Sharpe all at once; enforcing
    it produces false positives, and a scanner that cries wolf gets switched
    off. This is a stated limitation, not an oversight: the scan is the
    *second* control. The first one -- :class:`AgentView` having no field to
    carry a holdout number -- does not depend on entropy at all.
    """
    tokens: set[str] = set()
    for value in values:
        value = float(value)
        if value != value or value in (0.0, float("inf"), float("-inf")):
            continue
        for spec in ("", ".2f", ".4f", ".6f"):
            text = format(value, spec) if spec else repr(value)
            if _significant_digits(text) >= MIN_SIGNIFICANT_DIGITS:
                tokens.add(text)
    return tuple(sorted(tokens))


def low_entropy_values(values: Iterable[float]) -> tuple[float, ...]:
    """Holdout values the scan cannot enforce, so a caller can see the gap."""
    weak = []
    for value in values:
        value = float(value)
        if value != value:
            continue
        renderings = [format(value, spec) for spec in (".2f", ".4f", ".6f")] + [repr(value)]
        if not any(_significant_digits(t) >= MIN_SIGNIFICANT_DIGITS for t in renderings):
            weak.append(value)
    return tuple(weak)


def assert_no_forbidden_values(text: str, values: Iterable[float],
                               context: str = "prompt") -> None:
    """Raise :class:`FenceViolation` if a holdout-derived number appears in ``text``.

    Matching is boundary-aware: ``1.5432`` does not fire inside ``21.54321``.
    """
    hits = []
    for token in forbidden_tokens(values):
        pattern = re.compile(rf"(?<![\d.]){re.escape(token)}(?![\d])")
        if pattern.search(text):
            hits.append(token)
    if hits:
        raise FenceViolation(
            f"holdout-derived value(s) {hits[:5]} found in {context}; "
            "the agent channel is not clean"
        )
