"""Checks of the weight solve on real shells: the conductances of the operator actually used, seed coverage of
every connected component, the range of the output rows, and how many faces each contact rule cuts.

    python scripts/weight_checks.py --econ <ECON out dir> --smplx <models> --names n1 n2 ... --out checks.json

The source stage of every preset is run on the reconstruction (body hands, smoothing, subdivision as in the
default), then ``check`` reports on its output mesh. ``contact_bench.py`` calls ``check`` on every take.
"""
import argparse
import json
import os.path as osp
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), ".."))
from repose.geometry import laplacian  # noqa: E402
from repose.skinning import nonneg_conductance  # noqa: E402


def conductance(L):
    """Off-diagonal conductances c_ij = -L_ij (one per edge)."""
    C = sp.triu(-sp.csr_matrix(L), k=1).tocoo()
    return C.data


def check(X, F, W, known, nonneg=False):
    X, F, W = np.asarray(X), np.asarray(F, np.int64), np.asarray(W)
    used = np.zeros(len(X), bool)
    used[F.ravel()] = True
    L, _ = laplacian(X, F)
    c = conductance(L)
    out = {"verts": int(used.sum()), "faces": len(F), "edges": len(c),
           "cond_negative": int((c < 0).sum()), "cond_min": float(c.min()),
           "cond_negative_share": float((c < 0).mean())}
    if nonneg:
        L = nonneg_conductance(L)
        out["cond_min_used"] = float(conductance(L).min())
    _, lab = connected_components(L != 0, directed=False)
    lab_u = lab[used]
    comps = np.unique(lab_u)
    seeded = np.isin(comps, np.unique(lab[used & known]))
    size = np.array([(lab_u == k).sum() for k in comps])
    out.update(components=len(comps), unseeded_components=int((~seeded).sum()),
               unseeded_verts=int(size[~seeded].sum()), unseeded_share=float(size[~seeded].sum() / used.sum()),
               known_share=float((known & used).sum() / used.sum()),
               w_min=float(W[used].min()), rowsum_err=float(np.abs(W[used].sum(1) - 1).max()),
               w_negative_rows=int((W[used] < -1e-9).any(1).sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--econ", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--presets", nargs="+", default=["ours", "ours_r26a_full", "ours_r26a_parts", "ours_r26a_abd"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from repose import econ_io as E
    from repose.pipeline import PRESETS, PRESETS_R26A, _source_stage
    PRESETS = {**PRESETS, **PRESETS_R26A}
    res = {}
    for name in a.names:
        X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), name)
        m = E.model_for(p, a.smplx)
        src = E.source_body(m, p)
        W_body = m.lbs_weights.numpy()
        res[name] = {}
        for k in a.presets:
            cfg = PRESETS[k]
            s = _source_stage(X, F, src, W_body, cfg)
            info = s["info"]
            r = check(s["X"], s["F"], s["W"], info.get("confident", np.ones(len(s["X"]), bool)),
                      nonneg=cfg.contact and cfg.contact_rule != "r19")
            r.update(n_bridge=info.get("n_bridge"), cap_verts=int(info["patch"].sum()) if "patch" in info else 0,
                     ambiguous=int(info["ambiguous"].sum()) if "ambiguous" in info else 0)
            res[name][k] = r
            print(name, k, r, flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
