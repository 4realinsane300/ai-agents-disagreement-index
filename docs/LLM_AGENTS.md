# Using your own (LLM) agents

The built-in agents are plain rules so the repo runs offline. The index is meant for a team of *your* agents:
LLM agents, other indicators, strategy bots, anything that can say long, short or nothing.

## 1. Record each agent's vote per bar

One CSV, one column per agent, one row per bar, **same order as your bars file**:

```csv
fable,gemini,trend_bot,mean_rev_bot
1,1,1,-1
1,0,1,-1
0,-1,1,-1
```

Values are `-1`, `0` or `1`. If your agents output scores in [-1, 1], pass `--band 0.2` and anything within
±0.2 becomes "no view".

## 2. Run it

```bash
adi report  --csv bars.csv --votes votes.csv --warmup 60
adi compute --csv bars.csv --votes votes.csv --out adi.csv
```

## The one rule that matters: no peeking

The vote in row *t* must come from information available at the close of bar *t*. If an LLM agent saw the
next bar (a prompt that includes future data, a chart with the full history, a tool call that reads
today's data when you are replaying last year), the index will look brilliant and mean nothing.

Checklist before you trust a result:

- The prompt for bar *t* contains only bars up to *t*.
- The model has no tools that can fetch newer prices during a replay.
- You save each agent's raw answer (a journal) so the votes can be audited.
- Votes are produced once and stored, not re-generated until they look good.

## What to expect

`adi report` prints two luck tests (volatility after split bars; a stand-aside filter against random
windows). If they say "no evidence", believe them. A team of agents can disagree a lot and it can still tell
you nothing about the next bar.
