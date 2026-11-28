# Honesty rules

1. **Research tool, not a signal service.** Nothing here says what to buy or sell. paper only. not financial advice.
2. **Synthetic data is labelled `SYNTHETIC`.** It is a random walk with no edge by construction, so the luck
   tests should say "no evidence" on it. The test suite asserts that they rarely do not.
3. **The detector is tested both ways:** it must stay quiet on random data and fire on a relationship we plant on purpose.
4. **Fees are on** (default 2 bps per side) and the evaluation trades on the bar after the signal.
5. **Two tests, one threshold:** with two questions the p-value threshold is alpha / 2.
6. **Small buckets are not reported** (fewer than 30 bars show "too few").
7. **No headline returns.** Sums are additive bar returns, never annualised or compounded.

## Known limits

- The luck tests use circular shifts. They keep autocorrelation and exposure and destroy timing, but one
  sample of one market is still one sample.
- Disagreement among the six built-in rule agents is partly mechanical: rules built from the same prices tend
  to disagree in choppy markets and agree in trends. Whether a team of *different* agents does better is the
  open question this tool helps you ask, not one it answers.
- The Pine script is a port of the same definitions. It has not been run on TradingView by the author. Check
  a few bars against `adi compute` before relying on it. EMA seeding can differ slightly in the first bars.
- ADI is coarse for small teams (N = 3 gives steps of 2/3 and 0).

paper only. not financial advice.
