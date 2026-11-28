"""The Agent Disagreement Index.

For N agents voting long (+1), short (-1) or no view (0) on one bar:

    ADI = 2 * min(n_long, n_short) / N          in [0, 1]

* 0   : nobody is on the other side (everyone agrees, or the dissenters are just sitting out)
* 1   : half the team is long and half is short (maximum conflict)
* 0.67: e.g. 4 long vs 2 short of 6

Agents with no view never add disagreement; they only dilute the vote. Companion columns:

    consensus = mean(votes)                      in [-1, 1]  (the net direction of the team)
    spread    = entropy of {long, flat, short}   in [0, 1]  (how scattered the team is, flat included)

`smoothed` is a causal EMA of ADI. Regimes use the smoothed value:
calm <= lo, split >= hi, mixed otherwise (defaults 0.33 / 0.66)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CALM, MIXED, SPLIT = 0, 1, 2
REGIME_NAMES = {CALM: "calm", MIXED: "mixed", SPLIT: "split"}


def _check(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v)
    if v.ndim != 2 or v.shape[1] < 1:
        raise ValueError("votes must be a 2-D array (bars x agents)")
    if not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("votes must be -1, 0 or 1")
    return v


def adi(votes: np.ndarray) -> np.ndarray:
    v = _check(votes)
    n_long, n_short = (v == 1).sum(1), (v == -1).sum(1)
    return 2.0 * np.minimum(n_long, n_short) / v.shape[1]


def consensus(votes: np.ndarray) -> np.ndarray:
    return _check(votes).mean(1)


def spread(votes: np.ndarray) -> np.ndarray:
    v = _check(votes)
    n = v.shape[1]
    h = np.zeros(len(v))
    for k in (-1, 0, 1):
        p = (v == k).sum(1) / n
        with np.errstate(divide="ignore", invalid="ignore"):
            h -= np.where(p > 0, p * np.log(p), 0.0)
    return h / np.log(3)


def smooth(x: np.ndarray, n: int) -> np.ndarray:
    """Causal EMA seeded with the first value. n <= 1 returns x unchanged."""
    x = np.asarray(x, float)
    if n <= 1 or len(x) == 0:
        return x.copy()
    a = 2.0 / (n + 1)
    out = np.empty(len(x))
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def regime(smoothed: np.ndarray, lo: float = 0.33, hi: float = 0.66) -> np.ndarray:
    return np.where(smoothed <= lo, CALM, np.where(smoothed >= hi, SPLIT, MIXED))


@dataclass(frozen=True)
class Index:
    adi: np.ndarray
    smoothed: np.ndarray
    consensus: np.ndarray
    spread: np.ndarray
    regime: np.ndarray
    names: list[str]
    votes: np.ndarray


def compute(votes: np.ndarray, names: list[str] | None = None, smooth_len: int = 5,
            lo: float = 0.33, hi: float = 0.66) -> Index:
    v = _check(votes)
    a = adi(v)
    s = smooth(a, smooth_len)
    return Index(a, s, consensus(v), spread(v), regime(s, lo, hi),
                 names or [f"agent{i + 1}" for i in range(v.shape[1])], v)
