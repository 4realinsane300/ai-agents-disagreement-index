"""Does the index tell you anything, or is it decoration? Two questions, both with a luck test.

Rules (fixed): the index and the team's vote are read at the CLOSE of bar t; trades happen on bar t+1;
fee per side on every position change; nothing is annualised.

Q1  VOLATILITY  Is the next bar's absolute move different when the team is split vs calm?
Q2  FILTER      Does "follow the team's consensus, but stand aside while split" beat the same
                rule with the stand-aside windows placed at random?

Both p-values come from circular shifts of the regime labels / the stand-aside mask: this keeps
their autocorrelation and exposure and only destroys the timing. Two tests are run, so the
threshold is alpha / 2 (Bonferroni)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .index import CALM, MIXED, SPLIT, REGIME_NAMES, Index

MIN_BUCKET = 30


@dataclass(frozen=True)
class Bucket:
    name: str
    n: int
    mean_abs_next_bps: float | None
    mean_net_bps: float | None


@dataclass(frozen=True)
class Evaluation:
    start: int
    n: int
    buckets: list[Bucket]
    vol_diff_bps: float | None
    vol_p: float | None
    base_total: float
    filt_total: float
    base_trades: int
    filt_trades: int
    exposure: float
    filt_p: float | None
    alpha: float
    fee_bps: float
    runs: int


def follow_net(close: np.ndarray, signal: np.ndarray, fee_bps: float) -> tuple[np.ndarray, int]:
    """Per-bar net returns and trade count under the fixed rules."""
    ret = np.zeros(len(close))
    ret[1:] = close[1:] / close[:-1] - 1.0
    held = np.zeros(len(close))
    held[1:] = signal[:-1]
    change = np.abs(np.diff(held, prepend=0.0))
    return held * ret - change * fee_bps / 1e4, int((change > 0).sum())


def _shifts(m: int, runs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo, hi = max(1, m // 10), max(2, m - m // 10)
    return rng.integers(lo, hi, size=runs)


def evaluate(close: np.ndarray, idx: Index, start: int, fee_bps: float = 2.0, hi: float = 0.66,
             runs: int = 1000, seed: int = 1, alpha: float = 0.05) -> Evaluation:
    T = len(close)
    if T - start < 3 * MIN_BUCKET:
        raise ValueError("not enough bars after warm-up to evaluate")
    sig = np.sign(idx.consensus)
    ret = np.zeros(T)
    ret[1:] = close[1:] / close[:-1] - 1.0

    # --- buckets (decision at t, outcome on t+1)
    t = np.arange(start, T - 1)
    reg = idx.regime[t]
    abs_next = np.abs(ret[t + 1])
    net_full, _ = follow_net(close, sig, fee_bps)
    net_next = net_full[t + 1]
    buckets = []
    for k in (CALM, MIXED, SPLIT):
        m = reg == k
        n = int(m.sum())
        ok = n >= MIN_BUCKET
        buckets.append(Bucket(REGIME_NAMES[k], n, float(abs_next[m].mean() * 1e4) if ok else None,
                              float(net_next[m].mean() * 1e4) if ok else None))

    # --- Q1 volatility difference with shifted labels
    vol_diff = vol_p = None
    if buckets[CALM].n >= MIN_BUCKET and buckets[SPLIT].n >= MIN_BUCKET:
        def stat(lab):
            return abs_next[lab == SPLIT].mean() - abs_next[lab == CALM].mean()
        vol_diff = float(stat(reg) * 1e4)
        null = []
        for k in _shifts(len(reg), runs, seed):
            lab = np.roll(reg, int(k))
            if (lab == SPLIT).any() and (lab == CALM).any():
                null.append(stat(lab))
        null = np.array(null)
        vol_p = float((np.sum(np.abs(null) >= abs(stat(reg))) + 1) / (len(null) + 1))

    # --- Q2 filter against randomly placed stand-aside windows
    c, s_ = close[start:], sig[start:]
    mask = (idx.smoothed[start:] < hi).astype(float)  # 1 = trade, 0 = stand aside
    base, base_tr = follow_net(c, s_, fee_bps)
    filt, filt_tr = follow_net(c, s_ * mask, fee_bps)
    filt_p = None
    if 0 < mask.sum() < len(mask):
        tot = float(filt.sum())
        nulls = np.array([follow_net(c, s_ * np.roll(mask, int(k)), fee_bps)[0].sum()
                          for k in _shifts(len(mask), runs, seed + 1)])
        filt_p = float((np.sum(nulls >= tot) + 1) / (len(nulls) + 1))
    return Evaluation(start, T - start, buckets, vol_diff, vol_p, float(base.sum()), float(filt.sum()), base_tr,
                      filt_tr, float(mask.mean()), filt_p, alpha / 2, fee_bps, runs)
