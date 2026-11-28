import numpy as np
import pytest

from agent_disagreement import agents as ag
from agent_disagreement.cli import main
from agent_disagreement.data import Bars, load_bars, load_votes, synthetic
from agent_disagreement.evaluate import MIN_BUCKET, evaluate, follow_net
from agent_disagreement.index import compute


def test_follow_net_timing_and_fees():
    c = np.array([100, 110, 121, 133.1])
    net, trades = follow_net(c, np.array([1.0, 1.0, 1.0, 1.0]), 0.0)
    assert net[0] == 0 and net[1] == pytest.approx(0.10) and trades == 1
    flat = np.full(5, 100.0)
    net, trades = follow_net(flat, np.array([1.0, -1.0, -1.0, 0.0, 0.0]), 10.0)
    assert net.sum() == pytest.approx(-4 * 10 / 1e4) and trades == 3  # enter, flip (2 sides), exit


def _planted(seed, n=1500):
    """Votes engineered so that high disagreement at t precedes a big move at t+1 (cheating on purpose)."""
    rng = np.random.default_rng(seed)
    big = rng.random(n) < 0.3
    ret = np.where(np.roll(big, 1), 0.03, 0.004) * rng.choice([-1, 1], size=n)
    close = 100 * np.exp(np.cumsum(ret))
    v = np.ones((n, 6), dtype=int)
    v[big, :3] = -1  # 3 long vs 3 short on bars right before a big move
    return close, compute(v, None, 1)


def test_detector_fires_on_a_planted_relationship():
    close, idx = _planted(1)
    ev = evaluate(close, idx, 50, runs=500)
    assert ev.vol_p is not None and ev.vol_p < 0.01
    assert ev.vol_diff_bps > 100


def test_random_data_rarely_looks_significant():
    """No edge exists in synthetic data: across seeds the luck test must not keep 'finding' something."""
    hits, total = 0, 0
    for seed in range(8):
        b = synthetic(seed, 1000)
        names, v = ag.votes(b)
        ev = evaluate(b.close, compute(v, names), ag.warmup(), runs=300, seed=seed)
        for p in (ev.vol_p, ev.filt_p):
            if p is not None:
                total += 1
                hits += p < ev.alpha
    assert total >= 8 and hits <= 2


def test_small_bucket_is_reported_as_too_few():
    n = 400
    close = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, n)))
    v = np.ones((n, 6), dtype=int)  # everybody always agrees -> no split bars
    ev = evaluate(close, compute(v), 50, runs=100)
    split = [b for b in ev.buckets if b.name == "split"][0]
    assert split.n < MIN_BUCKET and split.mean_abs_next_bps is None and ev.vol_p is None


def test_not_enough_bars():
    with pytest.raises(ValueError):
        evaluate(np.linspace(100, 101, 100), compute(np.ones((100, 3), dtype=int)), 50)


def test_load_votes_validation(tmp_path):
    p = tmp_path / "v.csv"
    p.write_text("a,b\n1,-1\n0,1\n")
    names, v = load_votes(str(p), 2)
    assert names == ["a", "b"] and v.tolist() == [[1, -1], [0, 1]]
    with pytest.raises(ValueError):
        load_votes(str(p), 3)  # wrong number of rows
    q = tmp_path / "s.csv"
    q.write_text("a,b\n0.7,-0.9\n0.1,0.4\n")
    with pytest.raises(ValueError):
        load_votes(str(q), 2)  # continuous scores need --band
    assert load_votes(str(q), 2, band=0.2)[1].tolist() == [[1, -1], [0, 1]]
    one = tmp_path / "o.csv"
    one.write_text("a\n1\n0\n")
    with pytest.raises(ValueError):
        load_votes(str(one), 2)  # one agent cannot disagree


def test_load_bars_validation(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("Open,High,Low,Close\n1,2,0.5,1.5\n")
    assert len(load_bars(str(p))) == 1
    bad = tmp_path / "bad.csv"
    bad.write_text("open,high,low\n1,2,3\n")
    with pytest.raises(ValueError):
        load_bars(str(bad))


def test_cli_demo_and_compute(tmp_path, capsys):
    assert main(["demo", "--runs", "50", "--bars", "400"]) == 0
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out and "not financial advice" in out
    o = tmp_path / "adi.csv"
    assert main(["compute", "--bars", "300", "--out", str(o)]) == 0
    head = o.read_text().splitlines()[0]
    assert head.startswith("bar,adi,smoothed,consensus,spread,regime,trend")
    assert len(o.read_text().splitlines()) == 301


def test_cli_with_custom_votes(tmp_path, capsys):
    b = synthetic(3, 500)
    bars = tmp_path / "b.csv"
    bars.write_text("open,high,low,close\n" + "\n".join(f"{o},{h},{l},{c}" for o, h, l, c in zip(b.open, b.high, b.low, b.close)) + "\n")
    rng = np.random.default_rng(0)
    votes = tmp_path / "v.csv"
    votes.write_text("llm_a,llm_b,llm_c\n" + "\n".join(",".join(map(str, rng.integers(-1, 2, 3))) for _ in range(500)) + "\n")
    assert main(["report", "--csv", str(bars), "--votes", str(votes), "--runs", "50"]) == 0
    out = capsys.readouterr().out
    assert "llm_a" in out and "your CSV" in out
