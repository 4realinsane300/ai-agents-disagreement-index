"""adi command line.

  adi demo                                   synthetic data + the six built-in rule agents (offline)
  adi report  --csv bars.csv [--votes v.csv] index, sparkline and the luck tests
  adi compute --csv bars.csv [--votes v.csv] [--out adi.csv]   per-bar ADI table
"""
from __future__ import annotations

import argparse
import csv
import sys

from . import __version__
from . import agents as ag
from .data import Bars, load_bars, load_votes, synthetic
from .evaluate import evaluate
from .index import REGIME_NAMES, Index, compute
from .report import render


def _build(a: argparse.Namespace) -> tuple[Bars, Index, int]:
    bars = load_bars(a.csv) if getattr(a, "csv", None) else synthetic(a.seed, a.bars)
    if getattr(a, "votes", None):
        names, v = load_votes(a.votes, len(bars), a.band)
        start = a.warmup
    else:
        names, v = ag.votes(bars)
        start = ag.warmup()
    return bars, compute(v, names, a.smooth, a.lo, a.hi), start


def _common(p: argparse.ArgumentParser, csv_default: bool) -> None:
    p.add_argument("--csv", help="bars CSV with open,high,low,close" + ("" if csv_default else " (default: synthetic)"))
    p.add_argument("--votes", help="CSV of your own agents' votes, one column per agent, one row per bar")
    p.add_argument("--band", type=float, help="quantize continuous scores in [-1,1] with this dead band")
    p.add_argument("--smooth", type=int, default=5)
    p.add_argument("--lo", type=float, default=0.33)
    p.add_argument("--hi", type=float, default=0.66)
    p.add_argument("--warmup", type=int, default=60, help="bars to skip when using --votes")
    p.add_argument("--fee-bps", type=float, default=2.0)
    p.add_argument("--runs", type=int, default=1000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--bars", type=int, default=1500, help="synthetic bars when no --csv")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="adi", description="Agent Disagreement Index. Research tool, not financial advice.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    _common(sub.add_parser("demo"), False)
    _common(sub.add_parser("report"), True)
    c = sub.add_parser("compute")
    _common(c, True)
    c.add_argument("--out", help="write CSV here (default: stdout)")
    a = ap.parse_args(argv)

    bars, idx, start = _build(a)
    if a.cmd == "compute":
        f = open(a.out, "w", newline="") if a.out else sys.stdout
        w = csv.writer(f)
        w.writerow(["bar", "adi", "smoothed", "consensus", "spread", "regime"] + idx.names)
        for i in range(len(bars)):
            w.writerow([i, f"{idx.adi[i]:.4f}", f"{idx.smoothed[i]:.4f}", f"{idx.consensus[i]:.4f}", f"{idx.spread[i]:.4f}",
                        REGIME_NAMES[int(idx.regime[i])], *idx.votes[i]])
        if a.out:
            f.close()
        return 0
    ev = evaluate(bars.close, idx, start, a.fee_bps, a.hi, a.runs, a.seed)
    print(render(bars, idx, ev, color=sys.stdout.isatty()))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
