"""The experiment ledger: a TSV row per iteration, and optionally a git commit.

The original harness used ``git`` as its experiment database -- one commit per
kept change, the hypothesis and the score delta in the commit message, revert
by ``git checkout``. That is a good idea and it is preserved here, with two
changes.

* It is **opt-in**. The library never runs ``git init`` and never commits
  unless a caller asks for it, so importing this package cannot mutate a
  repository.
* Every row records **which split** each number came from. The original TSV
  had a column called ``score`` with no provenance, and a column called
  ``score`` with no provenance is how a holdout number ends up being read as
  an out-of-sample result a year later.
"""

from __future__ import annotations

import csv
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

COLUMNS = (
    "iteration", "timestamp", "status", "stage", "reason",
    "steering_split", "steering_score", "best_steering_score",
    "train_trades", "train_gt", "holdout_consulted", "holdout_dsr",
    "commit", "hypothesis",
)


@dataclass
class LedgerRow:
    iteration: int
    status: str                     # baseline | KEEP | discard | syntax_error | crash | unsafe | skip
    stage: str = ""
    reason: str = ""
    steering_split: str = ""
    steering_score: float = 0.0
    best_steering_score: float = 0.0
    train_trades: int = 0
    train_gt: float = 0.0
    holdout_consulted: bool = False
    holdout_dsr: float | None = None
    commit: str = ""
    hypothesis: str = ""
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    )

    def as_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["hypothesis"] = (row["hypothesis"] or "").replace("\t", " ").replace("\n", " ")[:220]
        return {k: row.get(k, "") for k in COLUMNS}


class Ledger:
    """Append-only TSV, plus an optional git commit per kept change."""

    def __init__(self, path: str | Path, git_dir: str | Path | None = None,
                 tracked_file: str | None = None) -> None:
        self.path = Path(path)
        self.git_dir = Path(git_dir) if git_dir else None
        self.tracked_file = tracked_file
        self.rows: list[LedgerRow] = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="") as handle:
                csv.DictWriter(handle, COLUMNS, delimiter="\t").writeheader()

    def append(self, row: LedgerRow) -> None:
        self.rows.append(row)
        with self.path.open("a", newline="") as handle:
            csv.DictWriter(handle, COLUMNS, delimiter="\t").writerow(row.as_row())

    # ---------------------------------------------------------------- git

    @property
    def git_enabled(self) -> bool:
        return self.git_dir is not None and (self.git_dir / ".git").is_dir()

    def commit(self, message: str) -> str:
        """Commit the tracked file. No-op unless a git dir was supplied and exists."""
        if not self.git_enabled or not self.tracked_file:
            return ""
        subprocess.run(["git", "add", self.tracked_file], cwd=self.git_dir,
                       capture_output=True, text=True, check=False)
        subprocess.run(["git", "commit", "-m", message], cwd=self.git_dir,
                       capture_output=True, text=True, check=False)
        return self.head()

    def head(self) -> str:
        if not self.git_enabled:
            return ""
        done = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=self.git_dir,
                              capture_output=True, text=True, check=False)
        return done.stdout.strip()

    def write_summary(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        path = Path(path)
        payload = {
            "rows": [r.as_row() for r in self.rows],
            "counts": {
                status: sum(1 for r in self.rows if r.status == status)
                for status in sorted({r.status for r in self.rows})
            },
        }
        if extra:
            payload.update(extra)
        path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
        return path
