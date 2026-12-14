import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), "scripts"))
from eval_motion import lag_stats  # noqa: E402


def traces(delay, T=120, n=40, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=float)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    amp = rng.uniform(0.04, 0.10, n)
    ph = rng.uniform(0, 1, n)
    f = lambda tt: amp[None, :] * np.sin(2 * np.pi * (tt[:, None] / 24.0 + ph[None, :]))
    tb = f(t)[:, :, None] * d[None]
    ty = f(t - delay)[:, :, None] * d[None] + 0.02 * d[None]
    return list(tb), list(ty)


def test_lag_recovers_a_known_delay():
    for delay in (0, 1, 2):
        out = lag_stats(*traces(delay))
        assert abs(out["lag_xcorr"] - delay) < 0.25
        assert abs(out["lag_reversal"] - delay) < 0.5
        assert out["n_reversals"] > 40


def test_lag_none_when_nothing_moves():
    tb = [np.zeros((5, 3))] * 40
    assert lag_stats(tb, tb) is None
