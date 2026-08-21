#!/usr/bin/env python3
"""The same loop, driven by a real model instead of the offline proposer.

    python3 demo/run_with_claude.py --iterations 40 --model sonnet

Requires the ``claude`` CLI on PATH. Everything else is identical to
``run_demo.py``: same data, same fence, same gates, same ledger. Swapping the
proposer is the only change, which is the property the harness is built for.

The CLI is invoked headless with tools disabled and session persistence off.
That is a cost decision and a fence decision at once -- a proposer with tool
access could read the split directories directly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from fenced_loop.data import DataSpec                    # noqa: E402
from fenced_loop.gates import GateConfig                 # noqa: E402
from fenced_loop.loop import LoopConfig, run_loop        # noqa: E402
from fenced_loop.proposers import ClaudeCLIProposer      # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--model", default="sonnet")
    parser.add_argument("--data", type=Path, default=None,
                        help="directory holding manifest.json; omit for synthetic data")
    parser.add_argument("--out", type=Path, default=REPO / "runs" / "claude")
    args = parser.parse_args()

    data = DataSpec.from_dir(args.data) if args.data else DataSpec.synthetic()
    baseline = (REPO / "candidate" / "program.py").read_text()
    notes = (REPO / "candidate" / "PROGRAM.md").read_text()

    result = run_loop(
        data, ClaudeCLIProposer(model=args.model), baseline,
        LoopConfig(iterations=args.iterations, fence_enabled=True,
                   gate_config=GateConfig(min_trades=15),
                   holdout_budget=10, dsr_floor=0.60,
                   workdir=args.out, pause_between=2.0),
        program_notes=notes,
    )
    print("\n" + result.audit.render())
    print(f"\nbest hypothesis: {result.best_hypothesis}")
    print(f"artifacts: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
