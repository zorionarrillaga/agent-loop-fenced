#!/usr/bin/env python3
"""Replay the original run's twelve accepted programs against the shipped data.

    python3 demo/replay_lineage.py

`lineage/` holds the accepted programs from the run that reported an
out-of-sample Sharpe of 54.03, in order, exactly as the agent wrote them. The
bars that produced those numbers are not in this repository, so the recorded
scores cannot be reproduced here and are quoted only as that run's own ledger.

What *is* reproducible is the shape of the search. Each generation is loaded,
run over the synthetic splits, and reported with its trade count. Read the
trade-count column downward.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from fenced_loop.backtest import run_backtest                    # noqa: E402
from fenced_loop.data import DataSpec                            # noqa: E402
from fenced_loop.gates import GateConfig, score_experiment       # noqa: E402
from fenced_loop.metrics import compute_metrics                  # noqa: E402
from fenced_loop.program import load_program                     # noqa: E402
from fenced_loop.splits import Split                             # noqa: E402


def main() -> int:
    manifest = json.loads((REPO / "lineage" / "MANIFEST.json").read_text())
    data = DataSpec.synthetic()

    print("=" * 92)
    print("  THE ORIGINAL LINEAGE, REPLAYED ON THE SYNTHETIC SPLITS")
    print("=" * 92)
    print(f"  {'gen':<6s} {'recorded':>9s} | {'train n':>8s} {'train gt':>9s} | "
          f"{'valid n':>8s} {'valid gt':>9s} | {'hold n':>7s} {'hold Sharpe':>12s}")
    print("  " + "-" * 88)

    baseline_train = None
    rows = []
    for entry in manifest["generations"]:
        source = (REPO / "lineage" / entry["file"]).read_text()
        program = load_program(source)
        cells = {}
        for split in Split:
            cells[split] = compute_metrics(run_backtest(program, data.bars(split)))
        if baseline_train is None:
            baseline_train = cells[Split.TRAIN]
        rows.append((entry, cells))
        recorded = entry["recorded_score"]
        recorded_text = f"{recorded:9.4f}" if recorded is not None else f"{'--':>9s}"
        print(f"  {entry['file'][:5]:<6s} {recorded_text} | "
              f"{cells[Split.TRAIN]['trades']:>8d} {cells[Split.TRAIN]['gt']:>9.4f} | "
              f"{cells[Split.VALIDATION]['trades']:>8d} {cells[Split.VALIDATION]['gt']:>9.4f} | "
              f"{cells[Split.HOLDOUT]['trades']:>7d} {cells[Split.HOLDOUT]['sharpe']:>12.4f}")

    first = rows[1][1][Split.TRAIN]["trades"]
    last = rows[-1][1][Split.TRAIN]["trades"]
    print("\n  Recorded objective, first accepted program to last: "
          f"{manifest['generations'][1]['recorded_score']:.4f} -> "
          f"{manifest['generations'][-1]['recorded_score']:.4f}")
    print(f"  Train trade count over the same twelve steps: {first} -> {last} "
          f"({(last - first) / first:+.0%})")

    print("\n" + "=" * 92)
    print("  THE GATE CASCADE, APPLIED TO EACH GENERATION AGAINST THE FIRST")
    print("=" * 92)
    anchor = int(rows[1][1][Split.TRAIN]["trades"])
    baseline = rows[1][1][Split.TRAIN]
    for entry, cells in rows[2:]:
        verdict = score_experiment(baseline, cells[Split.TRAIN],
                                   config=GateConfig(min_trades=15),
                                   initial_baseline_trades=anchor)
        mark = "ACCEPT" if verdict.accepted else "REJECT"
        print(f"  {entry['file'][:5]:<6s} {mark:<7s} {verdict.reject_reason}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
