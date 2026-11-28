import numpy as np
import pytest

from agent_disagreement import agents as ag
from agent_disagreement.data import quantize, synthetic
from agent_disagreement.index import CALM, MIXED, SPLIT, adi, compute, consensus, regime, smooth, spread


def V(*rows):
    return np.array(rows, dtype=int)


@pytest.mark.parametrize(
    "row,expected",
    [
        ([1, 1, 1, 1, 1, 1], 0.0),  # unanimous
        ([1, 1, 1, -1, -1, -1], 1.0),  # half and half
        ([1, 1, 1, 1, -1, -1], 2 / 3),
        ([1, 1, 1, 1, 1, -1], 1 / 3),
        ([0, 0, 0, 0, 0, 0], 0.0),  # nobody has a view: no argument
        ([1, 1, 1, 0, 0, 0], 0.0),  # dissent needs someone on the other side
        ([1, -1, 0, 0, 0, 0], 1 / 3),
    ],
)
def test_adi_known_cases(row, expected):
    assert adi(V(row))[0] == pytest.approx(expected)


def test_single_agent_never_disagrees():
    assert adi(V([1], [-1], [0])).tolist() == [0.0, 0.0, 0.0]


def test_symmetry_and_order_invariance():
    rng = np.random.default_rng(0)
    v = rng.integers(-1, 2, size=(200, 6))
    assert np.array_equal(adi(v), adi(-v))
    assert np.allclose(consensus(v), -consensus(-v))
    assert np.array_equal(adi(v), adi(v[:, ::-1]))
    assert np.allclose(spread(v), spread(v[:, rng.permutation(6)]))


def test_bounds():
    rng = np.random.default_rng(1)
    v = rng.integers(-1, 2, size=(500, 5))
    for x in (adi(v), spread(v)):
        assert x.min() >= 0 and x.max() <= 1 + 1e-12
    assert np.abs(consensus(v)).max() <= 1


def test_spread_extremes():
    assert spread(V([1, 1, 1]))[0] == pytest.approx(0.0)
    assert spread(V([1, 0, -1]))[0] == pytest.approx(1.0)


def test_votes_must_be_discrete():
    with pytest.raises(ValueError):
        adi(np.array([[0.5, 1]]))
    with pytest.raises(ValueError):
        adi(np.array([1, -1]))


def test_smoothing_is_causal_and_constant_stays_constant():
    x = np.random.default_rng(2).random(100)
    y = x.copy()
    y[60:] = 0.0
    assert np.allclose(smooth(x, 5)[:60], smooth(y, 5)[:60])
    assert np.allclose(smooth(np.full(50, 0.4), 7), 0.4)
    assert np.array_equal(smooth(x, 1), x)


def test_regimes():
    r = regime(np.array([0.0, 0.33, 0.5, 0.66, 1.0]))
    assert r.tolist() == [CALM, CALM, MIXED, SPLIT, SPLIT]


def test_quantize():
    assert quantize(np.array([-0.9, -0.2, 0.0, 0.2, 0.21, 1.0]), 0.2).tolist() == [-1, 0, 0, 0, 1, 1]


def test_compute_shapes():
    v = np.random.default_rng(3).integers(-1, 2, size=(40, 4))
    idx = compute(v, ["a", "b", "c", "d"], 3)
    assert len(idx.adi) == len(idx.smoothed) == len(idx.regime) == 40 and idx.names == ["a", "b", "c", "d"]


def test_builtin_agents_shape_values_and_no_lookahead():
    b = synthetic(5, 600)
    names, v = ag.votes(b)
    assert v.shape == (600, 6) and len(names) == 6 and np.isin(v, (-1, 0, 1)).all()
    t = 400
    rng = np.random.default_rng(0)
    c2 = b.close.copy()
    c2[t + 1:] *= 1 + 0.2 * rng.normal(size=len(c2) - t - 1)
    from agent_disagreement.data import Bars

    b2 = Bars(b.open, np.maximum(b.high, c2), np.minimum(b.low, c2), c2)
    # a future change must not move any vote at or before t (high/low of future bars are also changed)
    _, v2 = ag.votes(b2)
    assert np.array_equal(v[: t + 1], v2[: t + 1])


def test_warmup_votes_are_zero_before_defined():
    b = synthetic(5, 300)
    _, v = ag.votes(b)
    assert (v[: ag.Config().slow - 1, 0] == 0).all()  # trend undefined until the slow SMA exists
    assert (v[: ag.Config().brk, 2] == 0).all()
    assert (v[: ag.Config().mom, 3] == 0).all()


def test_rsi_extremes():
    up = np.linspace(100, 200, 60)
    assert ag.rsi(up, 14)[-1] == pytest.approx(100.0)
    down = np.linspace(200, 100, 60)
    assert ag.rsi(down, 14)[-1] == pytest.approx(0.0, abs=1e-9)
