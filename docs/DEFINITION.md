# Definition

N agents each vote at the close of a bar: **+1 long, -1 short, 0 no view.**

```
ADI       = 2 * min(n_long, n_short) / N        0 .. 1
consensus = mean(votes)                         -1 .. +1
spread    = entropy of {long, flat, short} / ln 3   0 .. 1
smoothed  = causal EMA(ADI, smooth_len)         default 5
regime    = calm   if smoothed <= 0.33
            split  if smoothed >= 0.66
            mixed  otherwise
```

| votes (N = 6) | ADI |
|---|---|
| 6 long | 0 |
| 3 long, 3 flat | 0 |
| 5 long, 1 short | 0.33 |
| 4 long, 2 short | 0.67 |
| 3 long, 3 short | 1 |
| 6 flat | 0 |

Why this shape:

- **Dissent needs two sides.** An agent that sits out does not create disagreement. It only dilutes the vote.
- **Symmetric.** Flipping every vote leaves ADI unchanged and flips the sign of consensus.
- **Order-free.** It does not matter which agent said what, only how the team splits.
- **Coarse on purpose.** With 6 agents ADI takes values in steps of 1/3. The EMA smooths that into a line.

`spread` is a second view: it also counts "flat" as scatter (a team that is 2 long, 2 short, 2 flat is more
scattered than 3 long, 3 short). It is reported but is not the headline.

## Rules shared with the Pine script

* Votes are read at the close of bar *t*. The evaluation trades them on bar *t+1*.
* Warm-up: an agent votes 0 until it has enough bars (`agents.warmup()`).
* The six built-in agents are `trend`, `rsi_revert`, `breakout`, `momentum`, `bollinger_fade`, `ema_slope`
  (parameters in `agents.Config`, same defaults as the Pine inputs).
