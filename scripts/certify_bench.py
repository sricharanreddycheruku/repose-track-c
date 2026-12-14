"""Certified-clearance solve: checks of the assumptions, DEV rows and the DEV verdict.

    python certify_bench.py lipschitz --smplx MODELS --motion MOTION --out FILE.json     # is phi 1-Lipschitz near the body?
    python certify_bench.py rows RUN_PY [run.py arguments]     # the Round 19 dev runner with PRESETS_R27A, one cert record per frame
    python certify_bench.py verdict --runs DIR                 # rule R27A_RULES.md on merged DEV rows + cert records

``lipschitz`` samples pairs of points near the SMPL-X skin (eyeballs removed, the body the metrics use) in several poses and
reports max |phi(x) - phi(y)| / |x - y|, where the pairs that break the bound lie, and their distance to the boundary of the skin
(the eye openings). ``rows`` writes, next to each set's item jsons, cert_<pid>.jsonl with the solver's certificate, stop reason
and an independent check of every re-posed frame of a certified preset. Run from the ECON root on a box (r13 env).
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
sys.path[:0] = [osp.dirname(HERE), HERE]


def boundary_points(F, V, step=0.001):
    """Points every ``step`` along the boundary edges (edges with one face) of a mesh."""
    from repose.geometry import unique_rows
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    E, cnt = unique_rows(E, return_counts=True)
    E = E[cnt == 1]
    out = []
    for a, b in E:
        n = max(int(np.linalg.norm(V[a] - V[b]) / step), 1)
        t = np.linspace(0, 1, n + 1)[:, None]
        out.append(V[a] + t * (V[b] - V[a]))
    return (np.concatenate(out) if out else np.zeros((0, 3))), len(E)


def lipschitz(a):
    import torch
    from scipy.spatial import cKDTree
    from eval_wild import motion_poses
    from repose import body as B
    from repose.geometry import signed_distance, vertex_normals
    from repose.metrics import surface_samples, points_at
    model = B.load_model(a.smplx)
    poses = [torch.zeros(55, 3)] + motion_poses(a.motion, a.poses - 1)[1]
    rng = np.random.default_rng(0)
    res = {"pairs_per_pose": a.n, "poses": []}
    for k, pose in enumerate(poses):
        st = B.forward(model, np.zeros(10), pose)
        V, F = st.verts.numpy().astype(np.float64), st.faces
        bp, nb = boundary_points(F, V)
        fid, u, v = surface_samples(V, F, a.n, seed=k)
        P = points_at(V, F, fid, u, v)
        n = vertex_normals(V, F)[F[fid]].mean(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        x = P + rng.uniform(-a.band, a.band, (a.n, 1)) * n
        d = rng.normal(size=(a.n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        r = rng.uniform(1e-4, a.radius, (a.n, 1))
        y = x + r * d
        px, py = signed_distance(x, V, F)[0], signed_distance(y, V, F)[0]
        ratio = np.abs(px - py) / r[:, 0]
        bad = ratio > 1 + 1e-6
        tree = cKDTree(bp) if len(bp) else None
        db = np.minimum(tree.query(x)[0], tree.query(y)[0]) if tree else np.full(a.n, np.inf)
        item = {"pose": k, "boundary_edges": int(nb), "max_ratio": float(ratio.max()), "n_bad": int(bad.sum()),
                "share_bad": float(bad.mean())}
        if bad.any():
            item.update(bad_dist_to_boundary_max_mm=1000 * float(db[bad].max()),
                        bad_dist_to_boundary_p50_mm=1000 * float(np.median(db[bad])),
                        bad_jump_max_mm=1000 * float((np.abs(px - py) - r[:, 0])[bad].max()))
        for rho in (0.01, 0.02, 0.03):
            far = db > rho
            item[f"max_ratio_outside_{int(rho * 1000)}mm"] = float(ratio[far].max()) if far.any() else None
        res["poses"].append(item)
        print(json.dumps(item), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


def check(Y, F, info, body, n=100000):
    """Independent check of a certified frame: area samples on the cloth faces outside the excluded and released sets, phi from
    geometry.signed_distance (no buried-sample drop), and metrics.interior_check on the same faces."""
    from repose.geometry import signed_distance
    from repose.metrics import cloth_faces, interior_check, points_at, surface_samples
    c = info["cert"]
    cloth = cloth_faces(F, info["weights"])
    claim = cloth & ~(c["excluded"] | c["released"])
    fid, u, v = surface_samples(Y, F, n)
    on = claim[fid]
    s = signed_distance(points_at(Y, F, fid[on], u[on], v[on]), body.verts, body.faces)[0]
    ic = interior_check(Y, F, body, face_ok=claim)
    t = np.asarray(Y)[F]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    return {"samples": int(on.sum()), "deep_samples": int((s < -0.002).sum()), "phi_min_mm": 1000 * float(s.min()) if len(s) else 0.0,
            "interior_deep_faces": int(ic["faces_vertex_deep"] + ic["faces_interior_only"]),
            "cloth_area_excluded": float(area[cloth & c["excluded"]].sum() / max(area[cloth].sum(), 1e-12)),
            "cloth_area_released": float(area[cloth & c["released"] & ~c["excluded"]].sum() / max(area[cloth].sum(), 1e-12)),
            "lb_min_claim_mm": 1000 * float(c["lb"][claim].min()) if claim.any() else 0.0,
            "holds_cloth": bool((c["lb"][claim] >= -0.002 - 1e-9).all())}


def rows(argv):
    """Run r19_dev/run.py with PRESETS_R27A merged in; one record per certified frame in OUT/cert_<pid>.jsonl."""
    import repose.pipeline as P
    from repose import econ_io as E
    P.PRESETS_R22.update(P.PRESETS_R27A)
    out = osp.abspath(osp.expanduser(argv[argv.index("--out") + 1]))
    os.makedirs(out, exist_ok=True)
    log = open(osp.join(out, f"cert_{os.getpid()}.jsonl"), "a")
    names = {id(v): k for k, v in P.PRESETS_R27A.items()}
    cur = {"item": None, "frame": 0}
    load, orig = E.load_reconstruction, P.repose

    def load_named(obj_dir, name):
        cur.update(item=name, frame=0)
        return load(obj_dir, name)

    def repose_logged(X, F, body_src, body_tgt, W_body, cfg, **kw):
        Y, F2, info = orig(X, F, body_src, body_tgt, W_body, cfg, **kw)
        if "cert" in info:
            t = time.perf_counter()
            c = info["cert"]
            rec = {"item": cur["item"], "call": cur["frame"], "preset": names.get(id(cfg), "cert=" + cfg.phys_cert),
                   **{k: v for k, v in c.items() if k not in ("lb", "released", "excluded")}, **check(Y, F2, info, body_tgt)}
            rec["check_sec"] = time.perf_counter() - t
            log.write(json.dumps(rec) + "\n")
            log.flush()
        cur["frame"] += 1
        return Y, F2, info

    E.load_reconstruction, P.repose = load_named, repose_logged
    run_py = argv[0]
    sys.path.insert(0, osp.dirname(osp.abspath(run_py)))
    import run
    if os.environ.get("R27A_DD"):                   # a 4D-DRESS folder with the same layout as run.DD (more takes on this box)
        run.DD = osp.expanduser(os.environ["R27A_DD"])
    sys.argv = [run_py] + argv[1:]
    run.main()


SETS = ("4dd_dev", "cape_dev", "wild_dev", "identity_dev")
CANDS = ("ours_r27_cert", "ours_r27_certp", "ours_r27_certf")
NO_D = ("ours_r27_certf",)                  # fallback post-pass: rule (d) dropped (amendment 9 Dec 15:10 IST)


def verdict(a):
    """Merge rows (+ ours_e1k rows of R22), run select.py, apply the R27A rule, write the verdict file."""
    import glob
    import importlib.util
    import subprocess
    merged = osp.join(a.runs, "merged")
    recs = []
    for sname in SETS:
        os.makedirs(osp.join(merged, sname), exist_ok=True)
        seen = set()
        for p in sorted(glob.glob(osp.join(a.runs, "raw", "*", sname, "*.json"))):
            name = osp.basename(p)
            if name in seen:
                continue
            seen.add(name)
            d = json.load(open(p))
            ref = osp.join(a.r22, sname, name)
            if not osp.exists(ref):
                print("no R22 item", sname, name)
                continue
            have = {r["method"] for r in d["rows"]}
            d["rows"] += [r for r in json.load(open(ref))["rows"] if r["method"] == "ours_e1k" and "ours_e1k" not in have]
            json.dump(d, open(osp.join(merged, sname, name), "w"))
        for p in sorted(glob.glob(osp.join(a.runs, "raw", "*", sname, "cert_*.jsonl"))):
            recs += [dict(json.loads(line), set=sname) for line in open(p) if line.strip()]
    sel = subprocess.run([sys.executable, a.select, "--runs", merged, "--ref", "ours_e1k"], capture_output=True, text=True,
                         cwd=osp.dirname(a.out) or ".")
    text = sel.stdout + sel.stderr
    spec = importlib.util.spec_from_file_location("r19select", a.select)
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    items = {k: S.load(osp.join(merged, k)) for k in SETS}
    lines = ["", "== R27A rule (R27A_RULES.md)"]
    ok = {}
    by = {}
    for r in recs:                                  # one record per (set, item, call); later duplicates (pass 2) dropped
        by.setdefault((r["preset"], r["set"], r["item"], r["call"]), r)
    for c in CANDS:
        R = [r for k, r in by.items() if k[0] == c]
        n = len(R)
        if not n:
            lines.append(f"  {c}: no cert records")
            ok[c] = (False, None)
            continue
        a_ok = all(r["holds"] and r["holds_cloth"] and r["deep_samples"] == 0 and r["interior_deep_faces"] == 0 for r in R)
        n_cert = sum(r["holds"] and r["holds_cloth"] and r["deep_samples"] == 0 and r["interior_deep_faces"] == 0 for r in R)
        tol = sum(r["stop"] == "tol" for r in R) / n
        pc = S.d4dd(items["4dd_dev"], c, "ours_e1k", "penetration_cloth")
        m2 = S.dflat(items["wild_dev"], c, "ours_e1k", "penetration_cloth")
        ch = S.d4dd(items["4dd_dev"], c, "ours_e1k", "chamfer")
        b_ok = bool(pc and pc[0] < 0 and pc[2] < 0 and m2 and m2[0] < 0)
        g_ok = f"== {c}" in text and text.split(f"== {c}")[1].split("== ")[0].count("all guards pass: True") == 1
        stops = {k: sum(r["stop"] == k for r in R) for k in ("tol", "budget", "stalled", "post")}
        lines += [f"  {c}: frames {n}",
                  f"    (a) certificate + independent check: {n_cert}/{n} frames -> {'PASS' if a_ok else 'FAIL'}",
                  f"    (b) 4DD cloth pen diff {pc[0]:+.4f} CI [{pc[1]:+.4f}, {pc[2]:+.4f}]; wild M2 diff {m2[0]:+.4f} -> "
                  f"{'PASS' if b_ok else 'FAIL'}" if pc and m2 else "    (b) no rows -> FAIL",
                  f"    (c) select.py guards -> {'PASS' if g_ok else 'FAIL'}",
                  f"    (d) stop by tol {tol:.1%} (>= 90%) {stops} -> {'PASS' if tol >= 0.9 else 'FAIL'}" if c not in NO_D else
                  f"    (d) dropped for the post-pass (no convergence claim); stops {stops}",
                  f"    info: Chamfer diff {ch[0]:+.4f} CI [{ch[1]:+.4f}, {ch[2]:+.4f}]" if ch else "    info: no Chamfer rows",
                  f"    info: iters mean {np.mean([r['iters'] for r in R]):.1f}, solve sec mean {np.mean([r['sec'] for r in R]):.1f}, "
                  f"released cloth area mean {np.mean([r['cloth_area_released'] for r in R]):.5f} max "
                  f"{np.max([r['cloth_area_released'] for r in R]):.5f}, excluded cloth area mean "
                  f"{np.mean([r['cloth_area_excluded'] for r in R]):.5f}, lb min {min(r['lb_min_claim_mm'] for r in R):+.3f} mm"]
        ok[c] = (a_ok and b_ok and g_ok and (tol >= 0.9 or c in NO_D), pc[0] if pc else None)
    el = [c for c in CANDS if ok[c][0]]
    pick = None
    if len(el) == 2:
        x, y = ok["ours_r27_cert"][1], ok["ours_r27_certp"][1]
        pick = "ours_r27_certp" if abs(x - y) < 0.005 or y < x else "ours_r27_cert"
    elif "ours_r27_certf" in el:
        pick = "ours_r27_certf"
    elif el:
        pick = el[0]
    lines.append(f"\nR27A DEV VERDICT: {pick or 'none'} (eligible: {el or 'none'}) PROPOSED DEFAULT {'yes' if pick else 'no'}")
    out = text + "\n".join(lines) + "\n"
    open(a.out, "w").write(out)
    print(out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lipschitz")
    p.add_argument("--smplx", required=True)
    p.add_argument("--motion", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--poses", type=int, default=6)
    p.add_argument("--n", type=int, default=200000)
    p.add_argument("--band", type=float, default=0.03, help="points within this of the skin along the normal (m)")
    p.add_argument("--radius", type=float, default=0.01, help="largest pair distance (m)")
    p = sub.add_parser("verdict")
    p.add_argument("--runs", required=True, help="DIR with raw/<box>/<set>/ (item jsons and cert_*.jsonl)")
    p.add_argument("--r22", required=True, help="R22 DEV rows with ours_e1k (r19_dev/runs/r22)")
    p.add_argument("--select", required=True, help="a copy of r19_dev/select.py outside r19_dev")
    p.add_argument("--out", required=True)
    if len(sys.argv) > 1 and sys.argv[1] == "rows":
        return rows(sys.argv[2:])
    a = ap.parse_args()
    {"lipschitz": lipschitz, "verdict": verdict}[a.cmd](a)


if __name__ == "__main__":
    main()
