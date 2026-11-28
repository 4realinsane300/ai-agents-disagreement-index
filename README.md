# ai-agents-disagreement-index

**ADI: how split is your team of AI agents right now?**

One number per bar. 0 means nobody is arguing. 1 means half the team is long and half is short.
Works with any agents (LLMs, bots, indicators) that can say long, short or nothing. Python + a Pine Script
version for TradingView. Ships with a built-in check against random timing, so you can test it on your own data.

![ADI terminal: price, six agents' votes and the index (synthetic series, not market data)](assets/adi-terminal.png)

```
(demo on synthetic data)
last 60 bars  ▅▅▅▅▅▅▅▄▂▂▂▃▄▄▅▅▅▅▄▄▃▃▄▃▃▃▃▄▄▄▃▃▃▃▃▃▃▃▃▃▃▄▄▅▄▄▃▃▃▃▃▃▄▄▅▅▅▅▅▅
now  ADI 0.67  smoothed 0.66  MIXED  consensus -0.33  spread 0.58
```

> research tool. paper only. not financial advice. It does not say what to buy or sell.

## The idea in 20 seconds

N agents vote on each bar: **+1 long, -1 short, 0 no view.**

```
ADI = 2 * min(n_long, n_short) / N
```

| votes (N = 6) | ADI |
|---|---|
| 6 long | 0 |
| 5 long, 1 short | 0.33 |
| 4 long, 2 short | 0.67 |
| 3 long, 3 short | 1 |
| 6 flat | 0 |

An agent that sits out creates no disagreement. Dissent needs two sides. Smoothed ADI is bucketed into
`calm` (≤ 0.33), `mixed` and `split` (≥ 0.66). Full definition: [docs/DEFINITION.md](docs/DEFINITION.md).

![ADI: how the index is counted (illustration, not market data)](assets/adi-concept.png)

## Try it (no key, no network)

```bash
pip install -e ".[dev]"
adi demo                  # synthetic data + six built-in rule agents
pytest -q
```

The demo runs on generated sample data (marked `SYNTHETIC` in the output). To use real prices, pass your own
file with `--csv`.

## Use your own agents

```bash
adi report  --csv bars.csv --votes votes.csv     # index, sparkline, checks
adi compute --csv bars.csv --votes votes.csv --out adi.csv
```

`bars.csv` has `open,high,low,close`. `votes.csv` has one column per agent and one row per bar, values
`-1 / 0 / 1` (or scores in [-1, 1] with `--band 0.2`). The vote in row *t* must use information from the
close of bar *t* only: see [docs/LLM_AGENTS.md](docs/LLM_AGENTS.md) for the no-peeking checklist.

## Checking it on your data (what `adi report` answers)

| question | how it is tested |
|---|---|
| **Volatility:** is the next bar's move different after split bars than after calm bars? | difference of means vs circularly shifted regime labels |
| **Filter:** does "follow the team's consensus but stand aside while split" beat the same rule with random stand-aside windows? | filtered result vs shifted masks (same exposure, wrong timing) |

Rules: signal at the close, trade on the next bar, 2 bps per side, two tests so the threshold is 0.025,
buckets under 30 bars are not reported, nothing is annualised. The checks themselves are tested: they ignore
random data and detect a relationship planted on purpose.

## TradingView

[`pine/adi.pine`](pine/adi.pine) plots the smoothed index with calm / split bands and alerts. It uses the same
six rule agents and definitions. It has not been run on TradingView by the author, so compare a few bars with
`adi compute` first.

## Layout

```
.github/workflows/   CI (pytest on 3.10 to 3.13 + offline demo)
assets/              adi-terminal.png, adi-concept.png (illustrations, not market data)
docs/                DEFINITION, LLM_AGENTS (feeding your own votes), HONESTY (rules and limits)
examples/            vote template, a tiny hand-made team
pine/                adi.pine
scripts/             make_synthetic_csv.py
src/agent_disagreement/   data, agents, index, evaluate, report, cli
tests/               28 tests
```

## Status and honesty

Early (0.1.0). The six built-in agents are plain rules so the repo runs offline. Disagreement among rules
built from the same prices is partly mechanical, so whether a team of *different* agents carries information is
exactly the question this tool helps you ask. It does not answer it for you. More in
[docs/HONESTY.md](docs/HONESTY.md).

## License

MIT
