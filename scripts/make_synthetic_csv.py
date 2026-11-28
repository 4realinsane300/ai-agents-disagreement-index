"""Write synthetic OHLC bars to a CSV, for trying `adi report --csv`. Synthetic = no edge by construction."""
import sys

from agent_disagreement.data import synthetic

out = sys.argv[1] if len(sys.argv) > 1 else "synthetic_bars.csv"
b = synthetic(7, 1500)
with open(out, "w") as f:
    f.write("open,high,low,close\n")
    for o, h, l, c in zip(b.open, b.high, b.low, b.close):
        f.write(f"{o:.4f},{h:.4f},{l:.4f},{c:.4f}\n")
print("wrote", out, "(SYNTHETIC)")
