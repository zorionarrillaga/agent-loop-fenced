"""Score a candidate on one split, in a separate process.

Run as::

    python -m fenced_loop.holdout_runner   # request JSON on stdin, metrics on stdout

Request::

    {"source": "<candidate python>", "manifest": "/path/manifest.json", "split": "holdout"}

Why a subprocess. The static check in :mod:`fenced_loop.program` is the first
line of defence and it is a static check -- it can be wrong. If candidate code
executes in the same interpreter as the harness, then one missed AST case is
enough to reach the harness's own objects: the loaded holdout frame, the
budget, the ledger. Executing it in a child process with a scrubbed
environment, a working directory it was not told about, and a single JSON
document as the only return channel means a missed AST case costs a wrong
score rather than a silent leak.

The child never learns which split it is scoring beyond the name it is handed,
and it returns metrics only -- never bars, never per-trade rows.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

TIMEOUT_SECONDS = 300


def score_in_process(source: str, manifest: str, split: str) -> dict[str, Any]:
    """The body the child runs. Importable for tests; not the fenced path."""
    from fenced_loop.backtest import CandidateCrash, run_backtest
    from fenced_loop.data import DataSpec
    from fenced_loop.metrics import compute_metrics
    from fenced_loop.program import load_program
    from fenced_loop.splits import Split

    spec = DataSpec.from_manifest(manifest)
    program = load_program(source)
    try:
        trades = run_backtest(program, spec.bars(Split(split)))
    except CandidateCrash as exc:
        return {"error": f"candidate_crash: {exc}"}
    return compute_metrics(trades)


def score_out_of_process(source: str, manifest: str, split: str,
                         timeout: int = TIMEOUT_SECONDS) -> dict[str, Any]:
    """Score ``source`` on ``split`` in a child process. Returns a metrics dict."""
    manifest_abs = Path(manifest).resolve()
    request = json.dumps({"source": source, "manifest": str(manifest_abs), "split": split})
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
        "PYTHONHASHSEED": "0",
        "HOME": "/nonexistent",
    }
    repo_root = str(Path(__file__).resolve().parent.parent)
    bootstrap = (
        "import sys;"
        f"sys.path.insert(0, {repo_root!r});"
        "from fenced_loop.holdout_runner import main;"
        "raise SystemExit(main())"
    )
    # An empty scratch directory, not the directory the split CSVs live in.
    # If the static check ever misses an escape, a relative open() from the
    # child lands somewhere with nothing in it.
    with tempfile.TemporaryDirectory(prefix="fenced_loop_cwd_") as scratch:
        try:
            completed = subprocess.run(
                [sys.executable, "-E", "-s", "-c", bootstrap],
                input=request, capture_output=True, text=True,
                timeout=timeout, env=env, cwd=scratch,
            )
        except subprocess.TimeoutExpired:
            return {"error": "holdout_scoring_timeout"}
    if completed.returncode != 0:
        return {"error": f"holdout_runner_exit_{completed.returncode}: "
                         f"{completed.stderr.strip()[-400:]}"}
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {"error": f"holdout_runner_bad_output: {completed.stdout[:200]!r}"}


def main() -> int:
    request = json.loads(sys.stdin.read())
    try:
        result = score_in_process(
            request["source"], request["manifest"], request["split"]
        )
    except Exception as exc:                    # noqa: BLE001 - report, never crash the parent
        result = {"error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(result, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
