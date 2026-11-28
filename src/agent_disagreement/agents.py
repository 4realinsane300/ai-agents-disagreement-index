"""Six simple rule agents, used when you have no agents of your own.

Each agent votes at the CLOSE of bar t using bars <= t only: +1 long, -1 short, 0 no view.
Definitions match pine/adi.pine one to one. They are deliberately plain: the point of the index is
to measure how much a *team* disagrees, whatever the team is made of (see docs/LLM_AGENTS.md)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Bars

NAMES = ["trend", "rsi_revert", "breakout", "momentum", "bollinger_fade", "ema_slope"]


@dataclass(frozen=True)
class Config:
    fast: int = 10
    slow: int = 50
    rsi_len: int = 14
    rsi_lo: int = 30
    rsi_hi: int = 70
    brk: int = 20
    mom: int = 20
    bb_len: int = 20
    bb_mult: float = 2.0


def sma(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        c = np.cumsum(np.insert(x, 0, 0.0))
        out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def ema(x: np.ndarray, n: int) -> np.ndarray:
    a = 2.0 / (n + 1)
    out = np.empty(len(x))
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def rsi(close: np.ndarray, n: int) -> np.ndarray:
    """Wilder RSI (RMA seeded with the SMA of the first n changes)."""
    out = np.full(len(close), np.nan)
    if len(close) <= n:
        return out
    d = np.diff(close, prepend=close[0])
    up, dn = np.maximum(d, 0.0), np.maximum(-d, 0.0)
    au, ad = up[1:n + 1].mean(), dn[1:n + 1].mean()
    for i in range(n, len(close)):
        if i > n:
            au = (au * (n - 1) + up[i]) / n
            ad = (ad * (n - 1) + dn[i]) / n
        out[i] = 100.0 if ad == 0 else 100.0 - 100.0 / (1.0 + au / ad)
    return out


def votes(bars: Bars, cfg: Config = Config()) -> tuple[list[str], np.ndarray]:
    """Return (agent names, votes array of shape (n_bars, 6) with values in {-1, 0, 1})."""
    c, n = bars.close, len(bars)
    v = np.zeros((n, 6), dtype=int)

    f, s = sma(c, cfg.fast), sma(c, cfg.slow)
    ok = ~np.isnan(s)
    v[ok, 0] = np.where(f[ok] > s[ok], 1, -1)

    r = rsi(c, cfg.rsi_len)
    st = 0
    for i in range(n):
        if not np.isnan(r[i]):
            if r[i] < cfg.rsi_lo:
                st = 1
            elif r[i] > cfg.rsi_hi:
                st = -1
            elif 45 < r[i] < 55:
                st = 0
        v[i, 1] = st

    st = 0
    for i in range(cfg.brk, n):
        hh, ll = bars.high[i - cfg.brk:i].max(), bars.low[i - cfg.brk:i].min()
        if c[i] > hh:
            st = 1
        elif c[i] < ll:
            st = -1
        v[i, 2] = st

    for i in range(cfg.mom, n):
        v[i, 3] = 1 if c[i] > c[i - cfg.mom] else (-1 if c[i] < c[i - cfg.mom] else 0)

    basis = sma(c, cfg.bb_len)
    st = 0
    for i in range(cfg.bb_len - 1, n):
        sd = c[i - cfg.bb_len + 1:i + 1].std()
        if c[i] < basis[i] - cfg.bb_mult * sd:
            st = 1
        elif c[i] > basis[i] + cfg.bb_mult * sd:
            st = -1
        elif (st > 0 and c[i] >= basis[i]) or (st < 0 and c[i] <= basis[i]):
            st = 0
        v[i, 4] = st

    e = ema(c, cfg.slow)
    d = np.diff(e, prepend=e[0])
    v[1:, 5] = np.where(d[1:] > 0, 1, np.where(d[1:] < 0, -1, 0))
    return list(NAMES), v


def warmup(cfg: Config = Config()) -> int:
    """Bars before every agent has a defined vote."""
    return max(cfg.slow, cfg.rsi_len, cfg.brk, cfg.mom, cfg.bb_len) + 1
