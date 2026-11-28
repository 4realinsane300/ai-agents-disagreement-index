"""Plain-text report with a terminal sparkline. No dependencies."""
from __future__ import annotations

import numpy as np

from .data import Bars
from .evaluate import Evaluation
from .index import REGIME_NAMES, Index

G, R, Y, D, B, X = "\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[2m", "\x1b[1m", "\x1b[0m"
BLOCKS = " ▁▂▃▄▅▆▇█"
REG_COLOR = {0: G, 1: Y, 2: R}


def _c(col: str, s: str, on: bool) -> str:
    return f"{col}{s}{X}" if on else s


def sparkline(x: np.ndarray, regimes: np.ndarray, color: bool) -> str:
    out = []
    for v, r in zip(x, regimes):
        ch = BLOCKS[int(round(min(1.0, max(0.0, v)) * 8))]
        out.append(_c(REG_COLOR[int(r)], ch, color))
    return "".join(out)


def _verdict(p: float | None, alpha: float, what: str) -> str:
    if p is None:
        return f"{what}: not enough bars in a bucket to test"
    if p < alpha:
        return f"{what}: p={p:.3f} < {alpha:.3f}. Unlikely to be timing luck on this sample (one sample is not proof)."
    return f"{what}: p={p:.3f} >= {alpha:.3f}. No evidence it is more than luck on this sample."


def render(bars: Bars, idx: Index, ev: Evaluation | None, last: int = 60, color: bool = False) -> str:
    L: list[str] = []
    L.append(_c(B, "ADI  Agent Disagreement Index", color) + _c(D, "   research tool · not financial advice", color))
    tag = "SYNTHETIC DATA (no edge by construction)" if bars.synthetic else "bars from your CSV (not verified)"
    L.append(_c(Y if bars.synthetic else G, f"data: {bars.label} · {len(bars)} bars · {tag}", color))
    L.append(_c(D, f"agents ({len(idx.names)}): " + ", ".join(idx.names), color))
    L.append("")
    k = min(last, len(idx.smoothed))
    reg_now = int(idx.regime[-1])
    L.append(f"last {k} bars  {sparkline(idx.smoothed[-k:], idx.regime[-k:], color)}")
    L.append(f"now  ADI {idx.adi[-1]:.2f}  smoothed {idx.smoothed[-1]:.2f}  "
             + _c(REG_COLOR[reg_now], REGIME_NAMES[reg_now].upper(), color)
             + f"  consensus {idx.consensus[-1]:+.2f}  spread {idx.spread[-1]:.2f}")
    if ev is not None:
        L.append("")
        L.append(_c(D, f"evaluation: bars {ev.start}..{ev.start + ev.n - 1}, signal at close, trade next bar, "
                       f"{ev.fee_bps:g} bps per side, {ev.runs} random shifts", color))
        L.append(f"{'regime':<8} {'bars':>6} {'mean |next move|':>18} {'follow-team net / bar':>23}")
        for b in ev.buckets:
            a = f"{b.mean_abs_next_bps:.1f} bps" if b.mean_abs_next_bps is not None else "too few"
            n = f"{b.mean_net_bps:+.1f} bps" if b.mean_net_bps is not None else "too few"
            L.append(f"{b.name:<8} {b.n:>6} {a:>18} {n:>23}")
        L.append("")
        if ev.vol_diff_bps is not None:
            L.append(f"split minus calm, mean |next move|: {ev.vol_diff_bps:+.1f} bps")
        L.append(_verdict(ev.vol_p, ev.alpha, "Q1 volatility"))
        L.append(f"follow the team, all bars:           sum of net bar returns {ev.base_total * 100:+.1f}%  ({ev.base_trades} trades)")
        L.append(f"follow the team, stand aside if split: sum of net bar returns {ev.filt_total * 100:+.1f}%  "
                 f"({ev.filt_trades} trades, trading {ev.exposure * 100:.0f}% of bars)")
        L.append(_verdict(ev.filt_p, ev.alpha, "Q2 filter vs random stand-aside windows"))
        L.append(_c(D, f"two tests, so the threshold is {ev.alpha:.3f} (Bonferroni). Sums are additive bar returns, not a compounded or annualised result.", color))
    L.append("")
    L.append("research tool. paper only. not financial advice.")
    return "\n".join(L)
