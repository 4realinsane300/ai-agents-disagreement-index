"""Bars, CSV loaders (prices and agent votes) and a labelled synthetic generator."""
from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Bars:
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    label: str = "bars"
    synthetic: bool = False

    def __len__(self) -> int:
        return len(self.close)


def load_bars(path: str) -> Bars:
    """CSV with open,high,low,close columns (header required, case-insensitive)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}: no rows")
    cols = {k.lower().strip(): k for k in rows[0]}
    missing = [c for c in ("open", "high", "low", "close") if c not in cols]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    arr = {c: np.array([float(r[cols[c]]) for r in rows]) for c in ("open", "high", "low", "close")}
    if not all(np.isfinite(v).all() and (v > 0).all() for v in arr.values()):
        raise ValueError(f"{path}: non-finite or non-positive prices")
    return Bars(arr["open"], arr["high"], arr["low"], arr["close"], path, False)


def quantize(scores: np.ndarray, band: float = 0.2) -> np.ndarray:
    """Turn continuous agent scores in [-1, 1] into votes {-1, 0, +1}; |score| <= band means 'no view'."""
    s = np.asarray(scores, float)
    return np.where(s > band, 1, np.where(s < -band, -1, 0)).astype(int)


def load_votes(path: str, n_bars: int, band: float | None = None) -> tuple[list[str], np.ndarray]:
    """CSV with one column per agent, one row per bar (same order as the bars).

    Values must be -1, 0, +1, or pass `band` to quantize continuous scores.
    A vote in row t must have been produced using information available at the close of bar t only."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n_bars:
        raise ValueError(f"{path}: {len(rows)} rows but {n_bars} bars")
    names = list(rows[0].keys())
    if len(names) < 2:
        raise ValueError(f"{path}: need at least 2 agents (columns)")
    raw = np.array([[float(r[n]) for n in names] for r in rows])
    if not np.isfinite(raw).all():
        raise ValueError(f"{path}: non-finite votes")
    if band is not None:
        return names, quantize(raw, band)
    if not np.isin(raw, (-1, 0, 1)).all():
        raise ValueError(f"{path}: votes must be -1, 0 or 1 (or pass --band to quantize scores)")
    return names, raw.astype(int)


def synthetic(seed: int = 7, n: int = 1500, vol: float = 0.012) -> Bars:
    """Random walk with volatility clustering. No edge by construction; always flagged synthetic."""
    rng = np.random.default_rng(seed)
    sig = np.empty(n)
    s = vol
    for i in range(n):
        s = 0.94 * s + 0.06 * vol * (0.4 + 0.75 * abs(rng.normal()))  # mean level ~ vol
        sig[i] = s
    close = 100.0 * np.exp(np.cumsum(sig * rng.normal(size=n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    hi = np.maximum(open_, close) * (1 + np.abs(0.4 * sig * rng.normal(size=n)))
    lo = np.minimum(open_, close) * (1 - np.abs(0.4 * sig * rng.normal(size=n)))
    return Bars(open_, hi, lo, close, f"synthetic(seed={seed})", True)
