"""Write a votes.csv template next to a bars file so you can see the expected shape.

    python examples/make_votes_template.py bars.csv votes_template.csv

The values are all zeros ("no view"): replace each column with one agent's real votes,
produced at the close of each bar without seeing later data. See docs/LLM_AGENTS.md."""
import sys

from agent_disagreement.data import load_bars

bars = load_bars(sys.argv[1])
out = sys.argv[2] if len(sys.argv) > 2 else "votes_template.csv"
with open(out, "w") as f:
    f.write("agent_a,agent_b,agent_c\n")
    f.write("\n".join("0,0,0" for _ in range(len(bars))) + "\n")
print("wrote", out, f"({len(bars)} rows)")
