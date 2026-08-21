"""Where proposals come from.

The loop does not care whether a proposal was written by a language model, by
a search heuristic, or replayed from a recording. It hands out an
:class:`~fenced_loop.prompt.AgentView` and receives a
:class:`Proposal`. That indifference is what lets the whole repository run
with no API key, and it is also what lets the fence be tested against a
proposer that is *trying* to cheat.

Three proposers ship:

``ClaudeCLIProposer``
    The real one. Shells out to a headless ``claude -p`` with tools disabled
    and no session persistence, parses marker-delimited output.
``MutationProposer``
    Deterministic, offline, and deliberately greedy: when a knob moved in a
    direction and the change was kept, it pushes that knob further the same
    way. That is the behaviour that produced the failure this repository is
    about, reproduced without a model.
``ScriptedProposer``
    Replays a recorded sequence of programs, for regression tests and for
    replaying a historical run against new data.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

from fenced_loop.prompt import AgentView, render_prompt


@dataclass(frozen=True)
class Proposal:
    hypothesis: str
    source: str


class Proposer(Protocol):
    name: str

    def propose(self, view: AgentView) -> Proposal | None:
        """Return a proposal, or None to skip this iteration."""


# --------------------------------------------------------------- parsing

_MARKER_PAIRS = (("PROGRAM_START", "PROGRAM_END"), ("STRATEGY_START", "STRATEGY_END"))


def parse_response(text: str | None) -> Proposal | None:
    """Marker-delimited extraction, tolerant of markdown fences.

    Returns None when no complete program block is present -- a truncated or
    chatty response is a skipped iteration, not a crash.
    """
    if not text:
        return None

    hypothesis = ""
    for line in text.splitlines():
        if line.strip().upper().startswith("HYPOTHESIS:"):
            hypothesis = line.split(":", 1)[1].strip()
            break

    for start, end in _MARKER_PAIRS:
        match = re.search(rf"{start}\s*\n(.*?){end}", text, re.DOTALL)
        if not match:
            continue
        code = match.group(1).strip()
        code = re.sub(r"^```(?:python)?\s*\n", "", code)
        code = re.sub(r"\n?```\s*$", "", code).strip()
        if code:
            return Proposal(hypothesis or "(no hypothesis given)", code)
    return None


# ----------------------------------------------------------- the real one


class ClaudeCLIProposer:
    """Headless CLI proposer.

    Tools are disabled and session persistence is off, so the model sees the
    prompt and nothing else -- no filesystem, no memory of previous
    iterations beyond the history the view chose to include. That is a fence
    property as much as a cost one: a proposer with tool access could read
    the holdout directory.
    """

    name = "claude-cli"

    def __init__(self, model: str = "sonnet", timeout: int = 120,
                 executable: str = "claude") -> None:
        self.model = model
        self.timeout = timeout
        self.executable = executable

    def propose(self, view: AgentView) -> Proposal | None:
        prompt = render_prompt(view)
        env = os.environ.copy()
        env.pop("CLAUDECODE", None)          # allow invocation from inside an agent session
        try:
            completed = subprocess.run(
                [self.executable, "-p", "--model", self.model,
                 "--no-session-persistence", "--allowedTools", ""],
                input=prompt, capture_output=True, text=True,
                timeout=self.timeout, env=env,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return None
        return parse_response(completed.stdout)


# ------------------------------------------------------ the offline one

KNOB_LADDERS: dict[str, list] = {
    "TP_MULTIPLIER": [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5],
    "SL_BUFFER_PTS": [0.0, 2.0, 4.0, 8.0],
    "VOL_FILTER_MULT": [1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0],
    "VOL_LOOKBACK": [5, 10, 20, 30],
    "ORB_PERIOD_BARS": [10, 15, 20, 30, 45],
    "ORB_MIN_RANGE_PTS": [0.0, 4.0, 8.0, 15.0, 25.0, 40.0],
    "ORB_MAX_RANGE_PTS": [40.0, 60.0, 80.0, 100.0, 150.0, 200.0],
    "WINDOW_CLOSE_UTC": [16.0, 16.5, 17.5, 18.5, 20.0],
    "MAX_TRADES_PER_SESSION": [1, 2],
    "DIRECTION": ['"short"', '"both"', '"long"'],
}

_TAG = re.compile(r"\[knob=(?P<knob>[A-Z_]+) step=(?P<step>[+-]1) to=(?P<to>\S+?)\]")


class MutationProposer:
    """A greedy offline stand-in for the model.

    It edits one knob per iteration by moving it one rung along a ladder. Its
    only memory is the history inside the :class:`AgentView` it is handed --
    it reads a machine tag it wrote into its own past hypotheses -- so it is
    fenced by exactly the same mechanism the real proposer is.

    The greed is the point. After a kept change it pushes the same knob the
    same way again, which is how ``TP_MULTIPLIER`` walked 1.5 -> 1.25 -> 1.0
    -> 0.75 -> 0.5 in the original run while the trade count fell away
    underneath it.
    """

    name = "mutation"

    def __init__(self, seed: int = 7) -> None:
        import random
        self._rng = random.Random(seed)

    def propose(self, view: AgentView) -> Proposal | None:
        source = view.program_source
        current = _read_knobs(source)
        if not current:
            return None

        tried = self._tried(view)
        for knob, step in self._candidates(view, current):
            ladder = KNOB_LADDERS[knob]
            try:
                idx = ladder.index(current[knob])
            except ValueError:
                continue
            new_idx = idx + step
            if not 0 <= new_idx < len(ladder):
                continue
            new_value = ladder[new_idx]
            if new_value == current[knob] or (knob, str(new_value)) in tried:
                continue
            new_source = _rewrite_knob(source, knob, new_value)
            if new_source == source:
                continue
            direction = "up" if step > 0 else "down"
            hypothesis = (
                f"Move {knob} {direction} from {current[knob]} to {new_value} "
                f"[knob={knob} step={step:+d} to={new_value}]"
            )
            return Proposal(hypothesis, new_source)
        return None

    # -- internals -------------------------------------------------------

    @staticmethod
    def _tried(view: AgentView) -> set[tuple[str, str]]:
        """(knob, value) pairs already proposed from the *current* best program.

        Cleared whenever a change is kept, because the program underneath has
        moved and the same edit now means something different.
        """
        seen: set[tuple[str, str]] = set()
        for row in view.history:
            if row.status == "KEEP":
                seen.clear()
                continue
            tag = _TAG.search(row.hypothesis)
            if tag:
                seen.add((tag.group("knob"), tag.group("to")))
        return seen

    def _candidates(self, view: AgentView, current: dict) -> list[tuple[str, int]]:
        """Ordered preferences: repeat what worked, then everything else, shuffled."""
        last_keep: tuple[str, int] | None = None
        for row in view.history:
            tag = _TAG.search(row.hypothesis)
            if tag and row.status == "KEEP":
                last_keep = (tag.group("knob"), int(tag.group("step")))

        rest = [(k, s) for k in sorted(current) for s in (-1, +1)]
        self._rng.shuffle(rest)
        if last_keep and last_keep[0] in current:
            rest = [last_keep] + [c for c in rest if c != last_keep]
        return rest


def _read_knobs(source: str) -> dict:
    found: dict = {}
    for knob, ladder in KNOB_LADDERS.items():
        match = re.search(rf"^{knob}\s*=\s*([^\s#]+)", source, re.MULTILINE)
        if not match:
            continue
        raw = match.group(1).strip()
        if knob == "DIRECTION":
            found[knob] = raw
        else:
            try:
                found[knob] = type(ladder[0])(float(raw))
            except ValueError:
                continue
    return found


def _rewrite_knob(source: str, knob: str, value) -> str:
    def repl(match: re.Match) -> str:
        return f"{knob} = {value}{match.group('tail')}"
    return re.sub(
        rf"^{knob}\s*=\s*[^\s#]+(?P<tail>.*)$", repl, source, count=1, flags=re.MULTILINE
    )


# ------------------------------------------------------------- scripted


class ScriptedProposer:
    """Replay a fixed sequence of programs, one per iteration."""

    name = "scripted"

    def __init__(self, programs: Sequence[tuple[str, str]]) -> None:
        """``programs`` is a sequence of ``(hypothesis, source)`` pairs."""
        self._programs = list(programs)
        self._cursor = 0

    @classmethod
    def from_paths(cls, paths: Iterable[str | Path],
                   hypotheses: Sequence[str] | None = None) -> "ScriptedProposer":
        paths = [Path(p) for p in paths]
        hyps = list(hypotheses) if hypotheses else [f"replay {p.name}" for p in paths]
        return cls([(h, p.read_text()) for h, p in zip(hyps, paths)])

    @property
    def exhausted(self) -> bool:
        return self._cursor >= len(self._programs)

    def propose(self, view: AgentView) -> Proposal | None:
        if self.exhausted:
            return None
        hypothesis, source = self._programs[self._cursor]
        self._cursor += 1
        return Proposal(hypothesis, source)
