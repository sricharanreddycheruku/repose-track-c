"""Shapley attribution (scripts/shapley27.py) and the contact 2x2 on synthetic games with a known answer."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import shapley27 as sh  # noqa: E402
import interaction22 as ia  # noqa: E402

PATS = sh.patterns()


def game(f):
    return {p: f([int(c) for c in p]) for p in PATS}


def test_additive_game_shares_equal_effects():
    eff = np.array([0.4, 0.3, 0.2, 0.1])
    v = game(lambda b: 10.0 - float(np.dot(eff, b)))
    phi, shares, total = sh.shapley(v)
    assert np.allclose(phi, eff)
    assert np.allclose(shares, 100 * eff / eff.sum())
    assert abs(shares.sum() - 100) < 1e-9 and abs(total - 1.0) < 1e-9


def test_pure_interaction_splits_equally():
    # gain only when contact and cloth are both on: the two share it, the others get nothing
    v = game(lambda b: 5.0 - 2.0 * b[0] * b[3])
    phi, shares, _ = sh.shapley(v)
    assert np.allclose(phi, [1.0, 0.0, 0.0, 1.0])
    assert np.allclose(shares, [50, 0, 0, 50])


def test_efficiency_on_random_game():
    rng = np.random.default_rng(1)
    v = {p: float(rng.normal()) for p in PATS}
    v["0000"] = 3.0
    v["1111"] = 1.0
    phi, shares, total = sh.shapley(v)
    assert abs(phi.sum() - total) < 1e-9 and abs(shares.sum() - 100) < 1e-9


def _items(eff, n_people=6, takes=2):
    items = {}
    for p in range(n_people):
        for t in range(takes):
            rows = []
            for pat in PATS:
                b = [int(c) for c in pat]
                for fr in range(3):
                    rows.append({"method": "m" + pat, "chamfer": 2.0 - float(np.dot(eff, b)) + 0.01 * p, "p2s": 1.0})
            items["p%d_t%d" % (p, t)] = {"subject": "p%d" % p, "rows": {}}
            for r in rows:
                items["p%d_t%d" % (p, t)]["rows"].setdefault(r["method"], []).append(r)
    return items


def test_analyse_shares_add_to_100_and_ci_cover():
    eff = [0.4, 0.3, 0.2, 0.1]
    cells = {p: "m" + p for p in PATS}
    r = sh.analyse(_items(eff), cells, "chamfer", 200)
    assert r["people"] == 6 and r["items"] == 12
    assert abs(r["share_sum"] - 100) < 0.1
    for c, e in zip(sh.COMPONENTS, [40, 30, 20, 10]):
        s = r["shares"][c]
        assert abs(s["pct"] - e) < 1e-6 and s["ci"][0] <= e <= s["ci"][1]


def test_zero_gain_gives_no_shares():
    cells = {p: "m" + p for p in PATS}
    r = sh.analyse(_items([0, 0, 0, 0]), cells, "p2s", 50)
    assert r["share_sum"] is None and r["shares"] == {}


def _bench_take(name, subject, cells):
    rows = []
    for m, val in cells.items():
        rows.append({"method": m, "local_stretch": val, "pen_area": val, "p2s": val, "chamfer": val, "local_p2s": val, "pen_near": val})
    methods = {m: {"false_removed": 0, "intact_removed": 0, "wrong_side": int(10 * v), "side_verts": 100} for m, v in cells.items()}
    return {"name": name, "subject": subject, "false": 8, "intact": 8, "methods": methods, "rows": rows}


def test_contact_interaction_known_values():
    ia._CACHE.clear()
    # weights alone -1, repair alone -1, both -3: interaction -1
    vals = {"ours_r26a_none": 5.0, "ours_r26a_veto": 4.0, "ours_r26a_cut": 4.0, "ours_r26a_full": 2.0}
    people = {p: [_bench_take("%s_t%d" % (p, i), p, vals) for i in range(2)] for p in ("a", "b", "c")}
    r = ia.interaction(people, 10)
    assert r["people"] == 3
    assert abs(r["p2s"]["I"] + 1.0) < 1e-9 and abs(r["p2s"]["veto"] + 1.0) < 1e-9 and abs(r["p2s"]["cut"] + 1.0) < 1e-9
    assert r["p2s"]["I_ci"][0] <= -1.0 <= r["p2s"]["I_ci"][1]
