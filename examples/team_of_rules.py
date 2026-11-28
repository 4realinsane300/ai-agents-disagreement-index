"""Build the index in Python from your own votes array and read the result.

    python examples/team_of_rules.py
"""
import numpy as np

from agent_disagreement.index import REGIME_NAMES, compute

# three agents, five bars: +1 long, -1 short, 0 no view
votes = np.array([
    [1, 1, 1],    # everyone long        -> ADI 0
    [1, 1, -1],   # two vs one           -> ADI 0.67 (of N=3: 2*1/3)
    [1, 0, -1],   # one each, one idle   -> ADI 0.67
    [0, 0, 0],    # nobody has a view    -> ADI 0
    [1, -1, 0],
])
idx = compute(votes, ["fable", "gemini", "trend_bot"], smooth_len=1)
for t in range(len(votes)):
    print(t, votes[t], f"ADI={idx.adi[t]:.2f}", REGIME_NAMES[int(idx.regime[t])], f"consensus={idx.consensus[t]:+.2f}")
