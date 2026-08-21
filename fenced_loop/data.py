"""The supplied-data seam, and a synthetic generator so the repo runs empty-handed.

The original evaluator opened an absolute path into a private bar archive. That
path is gone. A :class:`DataSpec` is now handed to the harness, and it can come
from three places:

* :meth:`DataSpec.from_manifest` -- your own CSVs, described by a small JSON
  manifest that assigns each file to a split.
* :meth:`DataSpec.synthetic` -- deterministic generated bars, shipped so a
  stranger can run everything in this repository with no data and no API key.
* constructed directly, if you already have DataFrames in hand.

The synthetic generator contains a **known, planted edge**: roughly a third of
sessions are trend sessions in which the move after the opening range persists
in the direction of the breakout. This is stated plainly because it is what
makes the demonstration legible -- an honest strategy should find that edge and
carry it to the holdout, and a strategy that has instead fitted the steering
split should not. Nothing in this repository claims the planted edge resembles
any real market.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from fenced_loop.splits import Split

BAR_COLUMNS = ["minute", "open", "high", "low", "close", "volume"]

SESSION_START_UTC = 14.5      # 14:30 UTC
SESSION_END_UTC = 20.0        # 20:00 UTC
MINUTES_PER_SESSION = int((SESSION_END_UTC - SESSION_START_UTC) * 60)


@dataclass(frozen=True)
class BarSeries:
    name: str
    frame: pd.DataFrame

    def __post_init__(self) -> None:
        missing = [c for c in BAR_COLUMNS if c not in self.frame.columns]
        if missing:
            raise ValueError(f"{self.name}: bar frame missing columns {missing}")

    @property
    def sessions(self) -> int:
        return int(pd.to_datetime(self.frame["minute"], utc=True).dt.date.nunique())


@dataclass(frozen=True)
class DataSpec:
    """Bars assigned to the three splits. Nothing else in the harness reads files."""

    segments: Mapping[Split, tuple[BarSeries, ...]]

    def __post_init__(self) -> None:
        for split in Split:
            if split not in self.segments or not self.segments[split]:
                raise ValueError(f"DataSpec is missing bars for the {split.value} split")
        self._assert_disjoint()

    def _assert_disjoint(self) -> None:
        """No session may appear in two splits. A shared day is a leak."""
        seen: dict[object, Split] = {}
        for split, series in self.segments.items():
            for s in series:
                for day in pd.to_datetime(s.frame["minute"], utc=True).dt.date.unique():
                    prior = seen.get(day)
                    if prior is not None and prior is not split:
                        raise ValueError(
                            f"session {day} appears in both {prior.value} and "
                            f"{split.value}: splits must be disjoint"
                        )
                    seen[day] = split

    def bars(self, split: Split) -> pd.DataFrame:
        frames = [s.frame for s in self.segments[split]]
        out = pd.concat(frames, ignore_index=True)
        out["minute"] = pd.to_datetime(out["minute"], utc=True)
        return out.sort_values("minute").reset_index(drop=True)

    def summary(self) -> dict[str, dict[str, int]]:
        return {
            split.value: {
                "series": len(self.segments[split]),
                "bars": int(sum(len(s.frame) for s in self.segments[split])),
                "sessions": int(sum(s.sessions for s in self.segments[split])),
            }
            for split in Split
        }

    # ---------------------------------------------------------------- loaders

    @classmethod
    def from_manifest(cls, manifest_path: str | Path) -> "DataSpec":
        """Load CSVs described by a JSON manifest.

        ::

            {
              "timestamp_column": "minute",
              "segments": {
                "train":      ["2024_h1.csv", "2024_h2.csv"],
                "validation": ["2025_h1.csv"],
                "holdout":    ["2025_h2.csv"]
              }
            }

        Paths are resolved relative to the manifest. Each CSV needs
        ``open, high, low, close, volume`` plus the timestamp column.
        """
        manifest_path = Path(manifest_path)
        spec = json.loads(manifest_path.read_text())
        ts_col = spec.get("timestamp_column", "minute")
        root = manifest_path.parent

        segments: dict[Split, tuple[BarSeries, ...]] = {}
        for split in Split:
            files: Iterable[str] = spec.get("segments", {}).get(split.value, [])
            series = []
            for fname in files:
                frame = _read_bar_csv(root / fname, ts_col)
                series.append(BarSeries(name=fname, frame=frame))
            segments[split] = tuple(series)
        return cls(segments=segments)

    @classmethod
    def from_dir(cls, directory: str | Path) -> "DataSpec":
        """Load ``<directory>/manifest.json``."""
        return cls.from_manifest(Path(directory) / "manifest.json")

    @classmethod
    def synthetic(
        cls,
        seed: int = 20260321,
        train_sessions: int = 320,
        validation_sessions: int = 160,
        holdout_sessions: int = 160,
        trend_session_probability: float = 0.45,
    ) -> "DataSpec":
        """Deterministic generated bars, split chronologically with no overlap."""
        rng = np.random.default_rng(seed)
        total = train_sessions + validation_sessions + holdout_sessions
        frame = _generate_bars(rng, total, trend_session_probability)

        days = sorted(pd.to_datetime(frame["minute"], utc=True).dt.date.unique())
        cut_a = train_sessions
        cut_b = train_sessions + validation_sessions

        def slice_days(subset) -> pd.DataFrame:
            wanted = set(subset)
            mask = pd.to_datetime(frame["minute"], utc=True).dt.date.isin(wanted)
            return frame[mask].reset_index(drop=True)

        return cls(segments={
            Split.TRAIN: (BarSeries("synthetic_train", slice_days(days[:cut_a])),),
            Split.VALIDATION: (BarSeries("synthetic_validation", slice_days(days[cut_a:cut_b])),),
            Split.HOLDOUT: (BarSeries("synthetic_holdout", slice_days(days[cut_b:])),),
        })

    def write_csvs(self, directory: str | Path) -> Path:
        """Materialise this spec as CSVs plus a manifest, for inspection or reuse."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        manifest: dict = {"timestamp_column": "minute", "segments": {}}
        for split in Split:
            names = []
            for series in self.segments[split]:
                fname = f"{series.name}.csv"
                series.frame[BAR_COLUMNS].to_csv(directory / fname, index=False)
                names.append(fname)
            manifest["segments"][split.value] = names
        path = directory / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        return path


def _read_bar_csv(path: Path, ts_col: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if ts_col not in frame.columns:
        raise ValueError(f"{path}: no timestamp column {ts_col!r}")
    if ts_col != "minute":
        frame = frame.rename(columns={ts_col: "minute"})
    frame["minute"] = pd.to_datetime(frame["minute"], utc=True)
    missing = [c for c in BAR_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return frame[BAR_COLUMNS].sort_values("minute").reset_index(drop=True)


def _generate_bars(rng: np.random.Generator, n_sessions: int,
                   trend_probability: float) -> pd.DataFrame:
    """One-minute bars for ``n_sessions`` weekday sessions.

    Session shape: an opening range of elevated volatility and volume, then
    either a continuation leg in the direction price left the opening range
    (the planted edge) or a mean-reverting chop around the range midpoint.
    Volume arrives in bursts so that a volume filter has something to filter.
    """
    start_day = pd.Timestamp("2024-01-02", tz="UTC")
    price = 18000.0
    rows: list[np.ndarray] = []
    stamps: list[pd.Timestamp] = []
    opening_range_bars = 30

    day = start_day
    made = 0
    while made < n_sessions:
        if day.dayofweek >= 5:
            day = day + pd.Timedelta(days=1)
            continue

        session_open = day + pd.Timedelta(hours=14, minutes=30)
        # Slow regime drift. Real tape is not stationary, and a threshold tuned
        # on one block of sessions is mistuned on the next. Without this a
        # search that overfits still generalises, and the demonstration would
        # be flattering rather than informative.
        phase = 2.0 * np.pi * made
        p_trend = float(np.clip(trend_probability + 0.24 * np.sin(phase / 97.0 + 0.7),
                                0.10, 0.80))
        vol_regime = 1.0 + 0.40 * np.sin(phase / 61.0 + 2.1)
        is_trend = rng.random() < p_trend
        base_vol = 5.0 * vol_regime * (0.75 + 0.5 * rng.random())
        price = max(price + rng.normal(0.0, 22.0), 1000.0)

        range_high, range_low = -np.inf, np.inf
        drift_per_bar = 0.0
        anchor = price
        mid = price
        burst_left = 0

        for m in range(MINUTES_PER_SESSION):
            if m < opening_range_bars:
                sigma = base_vol * 1.2
                # A balanced open: the first half hour oscillates around the
                # anchor, which is what makes the opening range a range.
                drift = -0.25 * (price - anchor)
                vol_scale = 1.9 - 0.7 * (m / opening_range_bars)
            else:
                sigma = base_vol
                if m == opening_range_bars:
                    mid = 0.5 * (range_high + range_low)
                    # The planted edge: on a trend session the leg follows the
                    # side price is on when the opening range completes.
                    side = 1.0 if price >= mid else -1.0
                    drift_per_bar = side * base_vol * 0.30 if is_trend else 0.0
                drift = drift_per_bar if is_trend else -0.12 * (price - mid)
                burst_p = (0.12 if is_trend else 0.035) * (0.6 + 0.8 * vol_regime)
                if burst_left <= 0 and rng.random() < burst_p:
                    burst_left = int(rng.integers(2, 7))
                vol_scale = (2.3 + 0.9 * rng.random()) if burst_left > 0 else (0.8 + 0.4 * rng.random())
                if burst_left > 0:
                    burst_left -= 1
                    sigma = base_vol * 1.4

            step = rng.normal(drift, sigma)
            o = price
            c = price + step
            h = max(o, c) + abs(rng.normal(0.0, sigma * 0.55))
            low = min(o, c) - abs(rng.normal(0.0, sigma * 0.55))
            v = max(1.0, rng.normal(1000.0 * vol_scale * vol_regime, 190.0))
            rows.append(np.array([o, h, low, c, v]))
            stamps.append(session_open + pd.Timedelta(minutes=m))
            price = c
            if m < opening_range_bars:
                range_high = max(range_high, h)
                range_low = min(range_low, low)

        made += 1
        day = day + pd.Timedelta(days=1)

    arr = np.vstack(rows)
    return pd.DataFrame({
        "minute": stamps,
        "open": arr[:, 0], "high": arr[:, 1], "low": arr[:, 2],
        "close": arr[:, 3], "volume": arr[:, 4].round(0),
    })
