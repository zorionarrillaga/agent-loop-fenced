"""Provenance types: every score carries the split it was computed on.

The whole fence rests on one idea: a floating point number does not
remember where it came from, so we never pass floats across the seam.
A :class:`ScoreCard` remembers, refuses to be coerced to ``float``, and
refuses to be compared to a card from a different split.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Mapping


class Split(str, enum.Enum):
    """The three data segments.

    TRAIN       the agent may see everything: bars, trades, metrics, source.
    VALIDATION  the agent sees exactly one scalar per iteration. This channel
                is *expected* to leak -- steering an optimiser is what it is
                for. Anything selected on VALIDATION is in-sample by the end.
    HOLDOUT     the agent sees nothing, ever. Not the value, not the sign,
                not the trade count, not whether it improved.
    """

    TRAIN = "train"
    VALIDATION = "validation"
    HOLDOUT = "holdout"


class FenceViolation(RuntimeError):
    """Raised when a holdout-derived quantity reaches an agent-facing surface."""


class BudgetExhausted(RuntimeError):
    """Raised when the holdout look budget is spent."""


@dataclass(frozen=True)
class ScoreCard:
    """A scalar plus the provenance that makes it safe to reason about."""

    split: Split
    value: float
    metrics: Mapping[str, Any] = field(default_factory=dict)
    label: str = ""

    def __float__(self) -> float:  # pragma: no cover - defensive
        raise FenceViolation(
            f"refusing to coerce a {self.split.value} ScoreCard to float; "
            "use .value explicitly so the provenance is visible at the call site"
        )

    def __lt__(self, other: "ScoreCard") -> bool:
        self._same_split(other)
        return self.value < other.value

    def __gt__(self, other: "ScoreCard") -> bool:
        self._same_split(other)
        return self.value > other.value

    def _same_split(self, other: "ScoreCard") -> None:
        if not isinstance(other, ScoreCard):
            raise FenceViolation("ScoreCard may only be compared to another ScoreCard")
        if other.split is not self.split:
            raise FenceViolation(
                f"refusing to compare a {self.split.value} score to a "
                f"{other.split.value} score: they are not the same quantity"
            )

    def __repr__(self) -> str:
        return f"ScoreCard({self.split.value}={self.value:.6f})"
