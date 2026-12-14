"""Sensitivity of the contact / transport parameters around the default (ours_e1k), one family at a time.

Families (default in brackets): tau_d, the gating distance [5 cm]; tau_n, the gating normal agreement [cos 0.5]; sigma, the falloff of
the anchored path [3 cm]; delta_c, the contact ambiguity margin [2 cm]. The three lengths are also run body-size-normalised: the value is
that of a 1.7 m body and is scaled by the height of the source SMPL-X body / 1.7 m for every subject (presets ``sn_*``; absolute: ``sw_*``).

    python scripts/sens_sweep.py list                                   # preset names, one family per line
    python scripts/sens_sweep.py run --set 4dd_dev --presets sw_tau_d_30 ... --out DIR [--shard k/n --no_normals]
        (the arguments after ``run`` are those of r19_dev/run.py, which supplies the dev sets and the evaluation)
    python scripts/sens_sweep.py table --runs DIR_4dd DIR_cape DIR_wild --sets 4dd_dev cape_dev wild_dev --out results/sensitivity
    python scripts/sens_sweep.py prep --out results/sensitivity/prep.json    # displacement / volume of the input preparation

Run ``run`` and ``prep`` on a box (r13 kit: ECON root as the working directory, econ environment, REPO = this repository, RUN19 = path of run.py).
"""
import argparse
import json
import os
import os.path as osp
import sys
from dataclasses import replace

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
sys.path[:0] = [osp.dirname(HERE), HERE]

DEFAULT = "ours_e1k"
FAMILIES = {                       # value grids (m, or cosine for tau_n); the default value is added where the family is normalised
    "tau_d": [0.03, 0.04, 0.06, 0.08],
    "tau_n": [0.2, 0.35, 0.65, 0.8],
    "sigma": [0.02, 0.025, 0.035, 0.04, 0.05],
    "delta_c": [0.01, 0.03, 0.04],
}
LENGTH = ("tau_d", "sigma", "delta_c")
DEFAULTS = {"tau_d": 0.05, "tau_n": 0.5, "sigma": 0.03, "delta_c": 0.02}
HEIGHT = 1.7
# stable-interval margins against the default, paired by item (rules in R26D_RULES.md, fixed before the runs)
MARGINS = {"chamfer": 0.01, "p2s": 0.01, "penetration": 0.1, "normal": 0.001, "stretch": 0.5, "volume": 0.5}


def tag(fam, v):
    return f"{round(v * 1000)}" if fam in LENGTH else f"{round(v * 100)}"


def sweep_presets():
    """name -> (family, value, normalised, Config); the default first."""
    from repose.pipeline import PRESETS
    base = PRESETS[DEFAULT]
    out = {DEFAULT: (None, None, False, base)}
    for fam, vals in FAMILIES.items():
        for v in vals:
            out[f"sw_{fam}_{tag(fam, v)}"] = (fam, v, False, replace(base, **{fam: v}))
        if fam in LENGTH:
            for v in sorted(vals + [DEFAULTS[fam]]):
                out[f"sn_{fam}_{tag(fam, v)}"] = (fam, v, True, replace(base, **{fam: v}))
    return out


def body_height(body):
    v = np.asarray(body.verts.detach().cpu() if hasattr(body.verts, "detach") else body.verts)
    return float(v[:, 1].max() - v[:, 1].min())


def install(presets):
    """Register the presets where run.py reads them and scale the normalised ones by the height of the source body."""
    import repose.pipeline as P
    norm = {id(cfg): fam for _, (fam, _, n, cfg) in presets.items() if n}
    P.PRESETS_R22.update({k: c for k, (_, _, _, c) in presets.items() if k != DEFAULT})
    heights = {}
    sys.path.insert(0, os.environ.get("R19DIR", osp.expanduser("~/3dcv/r26d")))
    import run19 as R
    hook0 = R.hook

    def hook(modules):
        hook0(modules)
        for m in modules:
            def wrap(f):
                def g(X, F, body_src, body_tgt, W, cfg, **kw):
                    fam = norm.get(id(cfg))
                    if fam is not None:
                        h = body_height(body_src)
                        heights[round(h, 3)] = heights.get(round(h, 3), 0) + 1
                        cfg = replace(cfg, **{fam: getattr(cfg, fam) * h / HEIGHT})
                    return f(X, F, body_src, body_tgt, W, cfg, **kw)
                return g
            m.repose = wrap(m.repose)
    R.hook = hook
    return R, heights


def run(rest):
    presets = sweep_presets()
    R, heights = install(presets)
    sys.argv = ["run.py"] + rest
    try:
        R.main()
    finally:
        out = rest[rest.index("--out") + 1] if "--out" in rest else "."
        if heights:
            with open(osp.join(out, "heights.json"), "w") as f:
                json.dump({str(k): v for k, v in sorted(heights.items())}, f)


# ---------------------------------------------------------------- tables
KEYS = {"chamfer": "chamfer", "p2s": "p2s", "penetration": "penetration", "normal": "normal", "stretch": "stretch",
        "volume": "volume", "penetration_vtx": "penetration_vtx"}


def item_means(run_dir):
    """{method: {item: {metric: mean over the item's frames}}}"""
    out = {}
    for f in sorted(os.listdir(run_dir)):
        if not f.endswith(".json") or f == "heights.json":
            continue
        r = json.load(open(osp.join(run_dir, f)))
        acc = {}
        for row in r["rows"]:
            for k in KEYS:
                if k in row and row[k] is not None:
                    acc.setdefault(row["method"], {}).setdefault(k, []).append(row[k])
        for m, d in acc.items():
            out.setdefault(m, {})[f[:-5]] = {k: float(np.mean(v)) for k, v in d.items()}
    return out


def table(a):
    presets = sweep_presets()
    res = {}
    for d, s in zip(a.runs, a.sets):
        means = {}
        for rd in d.split(","):                       # a set can be spread over several run folders
            for m, items in item_means(rd).items():
                means.setdefault(m, {}).update(items)
        base = means.get(DEFAULT, {})
        rows = {}
        for name, (fam, v, norm, _) in presets.items():
            if name not in means:
                continue
            items = sorted(set(means[name]) & set(base))
            row = {"family": fam, "value": v, "normalised": norm, "n_items": len(items)}
            for k in ("chamfer", "p2s", "penetration", "normal", "stretch", "volume"):
                xs = [(means[name][i][k], base[i][k]) for i in items if k in means[name][i] and k in base[i]]
                if xs:
                    x, b = np.array(xs).T
                    row[k] = float(x.mean())
                    row["d_" + k] = float((x - b).mean())
                    row["se_" + k] = float((x - b).std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None
            ok = all(abs(row["d_" + k]) <= MARGINS[k] for k in MARGINS if "d_" + k in row)
            row["stable"] = bool(ok) if items else None
            rows[name] = row
        res[s] = rows
    os.makedirs(a.out, exist_ok=True)
    with open(osp.join(a.out, "sweep.json"), "w") as f:
        json.dump({"margins": MARGINS, "default": DEFAULT, "sets": res}, f, indent=1)
    lines = []
    for s, rows in res.items():
        lines += [f"### {s}", "", "family | value | norm | n | d chamfer | d p2s | d pen (pp) | d normal | d stretch | d volume | stable", "-|-|-|-|-|-|-|-|-|-|-"]
        for name, r in rows.items():
            if r["family"] is None:
                continue
            f_ = lambda k, nd=3: "" if "d_" + k not in r else f"{r['d_' + k]:+.{nd}f}"
            v = f"{r['value'] * 100:g} cm" if r["family"] in LENGTH else f"{r['value']:g}"
            lines.append(f"{r['family']} | {v} | {'yes' if r['normalised'] else ''} | {r['n_items']} | {f_('chamfer')} | {f_('p2s')} | "
                         f"{f_('penetration', 2)} | {f_('normal', 4)} | {f_('stretch', 2)} | {f_('volume', 2)} | {r['stable']}")
        lines.append("")
    with open(osp.join(a.out, "sweep.md"), "w") as f:
        f.write("\n".join(lines))
    summary(res, a.out)
    figure(res, a.out)


def summary(res, out):
    """Per set and family: the stable interval around the default (contiguous run of stable values containing it)."""
    lines = ["set | family | mode | tested | stable interval around the default"]
    lines.append("-|-|-|-|-")
    for s, rows in res.items():
        for fam in FAMILIES:
            for norm in (False, True):
                pts = sorted([(r["value"], r["stable"]) for r in rows.values() if r["family"] == fam and r["normalised"] == norm
                              and r["stable"] is not None] + [(DEFAULTS[fam], True)])
                if len(pts) < 2:
                    continue
                vs = [v for v, _ in pts]
                i = [j for j, v in enumerate(vs) if abs(v - DEFAULTS[fam]) < 1e-9][0]
                lo = i
                while lo > 0 and pts[lo - 1][1]:
                    lo -= 1
                hi = i
                while hi < len(pts) - 1 and pts[hi + 1][1]:
                    hi += 1
                unit = (lambda v: f"{v * 100:g} cm") if fam in LENGTH else (lambda v: f"{v:g}")
                lines.append(f"{s} | {fam} | {'normalised' if norm else 'absolute'} | {unit(vs[0])} to {unit(vs[-1])} | "
                             f"{unit(vs[lo])} to {unit(vs[hi])}")
    with open(osp.join(out, "stable_ranges.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [("d_chamfer", "change in Chamfer (cm)", MARGINS["chamfer"]), ("d_penetration", "change in area penetration (pp)", MARGINS["penetration"])]
    colour = {"4dd_dev": "#1f77b4", "cape_dev": "#d95f02", "wild_dev": "#1b9e77"}
    fig, ax = plt.subplots(2, 4, figsize=(11, 4.4), squeeze=False)
    for c, fam in enumerate(FAMILIES):
        scale = 100 if fam in LENGTH else 1
        for r, (key, lab, mg) in enumerate(metrics):
            a = ax[r][c]
            a.axhspan(-mg, mg, color="0.9", zorder=0)
            a.axvline(DEFAULTS[fam] * scale, color="0.6", lw=0.8)
            for s, rows in res.items():
                for norm, ls in ((False, "-"), (True, "--")):
                    pts = sorted((x["value"], x[key]) for x in rows.values() if x["family"] == fam and x["normalised"] == norm and key in x)
                    if not norm:
                        pts = sorted(pts + [(DEFAULTS[fam], 0.0)])
                    if len(pts) > 1:
                        a.plot([p * scale for p, _ in pts], [q for _, q in pts], ls, color=colour.get(s, "k"), lw=1.2,
                               marker="o", ms=2.5, label=f"{s}{' (normalised)' if norm else ''}")
            if r == 1:
                a.set_xlabel({"tau_d": "tau_d (cm)", "tau_n": "tau_n (cos)", "sigma": "sigma (cm)", "delta_c": "delta_c (cm)"}[fam], fontsize=8)
            if c == 0:
                a.set_ylabel(lab, fontsize=8)
            a.tick_params(labelsize=7)
    h, l = ax[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(osp.join(out, "sensitivity.png"), dpi=200)
    fig.savefig(osp.join(out, "sensitivity.pdf"))


# ---------------------------------------------------------------- preparation (critique 9)
def mesh_volume(V, F):
    V = np.asarray(V, np.float64)
    a, b, c = (V[np.asarray(F)[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def prep(a):
    """Displacement and volume change of the input preparation (subdivision, smoothing) and the hand-seam quality, per dev item."""
    from repose import econ_io as E
    from repose.geometry import as_np, closest_on_mesh, humphrey_smooth, subdivide, vertex_normals
    from repose.pipeline import head_mask
    from repose.skinning import PARTS_HANDS, replace_hands
    sys.path.insert(0, os.environ.get("R19DIR", osp.expanduser("~/3dcv/r26d")))
    import run19 as R
    from scipy.spatial import cKDTree
    smplx = osp.join(R.ECON, R.SMPLX)
    dd, wild, cape = R.items("4dd_dev"), R.items("wild_dev"), R.items("cape_dev")
    jobs = [("4dd_dev", n, R.DD + "/ref/econ") for n in dd] + [("wild_dev", n, R.WILD_ECON) for n in wild] \
        + [("cape_dev", n, R.CAPE_DEV + "/ref/econ") for n in cape]
    if a.names:
        jobs = [j for j in jobs if j[1] in a.names.split(",")]
    rows = []
    for s, name, econ in jobs:
        X, F, p = E.load_reconstruction(osp.join(econ, "obj"), name)
        m = E.model_for(p, smplx)
        src = E.source_body(m, p)
        Vb, Fb, W = as_np(src.verts), np.asarray(src.faces), m.lbs_weights.numpy()
        row = {"set": s, "item": name, "height_m": float(Vb[:, 1].max() - Vb[:, 1].min()), "n_vertices": int(len(X)),
               "volume_dm3": mesh_volume(X, F) * 1e3}
        # (1) subdivision to max_edge: new vertices are edge midpoints, so the surface must not move
        Xs, Fs, _ = subdivide(X, F, 0.02)
        d = closest_on_mesh(Xs, X, F)[0]
        row["subdivide_2cm"] = {"n_vertices": int(len(Xs)), "max_dist_to_input_mm": float(1e3 * d.max()),
                                "mean_dist_mm": float(1e3 * d.mean()), "volume_change_pct": float(100 * (mesh_volume(Xs, Fs) / mesh_volume(X, F) - 1))}
        # (2) Humphrey smoothing: displacement of the input vertices, volume, and the surface near the body
        near = closest_on_mesh(X, Vb, Fb)[0] < 0.01
        nrm = vertex_normals(X, F)
        hm = head_mask(X, F, Vb, W)
        for k in (3, 5, 10):
            Y = humphrey_smooth(X, F, k)
            for keep in (False, True):
                Z = X + (1.0 - hm)[:, None] * (Y - X) if keep else Y
                disp = np.linalg.norm(Z - X, axis=1)
                dn = np.einsum("ij,ij->i", Z - X, nrm)
                row[f"smooth_{k}{'_keephead' if keep else ''}"] = {
                    "mean_disp_mm": float(1e3 * disp.mean()), "p95_disp_mm": float(1e3 * np.percentile(disp, 95)),
                    "max_disp_mm": float(1e3 * disp.max()), "volume_change_pct": float(100 * (mesh_volume(Z, F) / mesh_volume(X, F) - 1)),
                    "near_body_n": int(near.sum()), "near_body_normal_disp_mm": float(1e3 * dn[near].mean()) if near.any() else None,
                    "head_mean_disp_mm": float(1e3 * disp[hm > 0.5].mean()) if (hm > 0.5).any() else None}
        # (3) hand seam: the cut edge on the reconstructed side against the inserted body hand
        Xh, Fh = replace_hands(X, F, Vb, Fb, W, as_np(src.joints))
        n_hand = 0
        tree = cKDTree(Vb)
        while n_hand < len(Xh) and tree.query(Xh[-1 - n_hand])[0] < 1e-9:
            n_hand += 1
        n_ecn = len(Xh) - n_hand
        ecn_faces = np.asarray(Fh)[(np.asarray(Fh) < n_ecn).all(1)]
        wr = as_np(src.joints)[[20, 21]]
        bnd = _boundary(ecn_faces, len(Xh)) & (np.linalg.norm(Xh[:, None] - wr[None], axis=-1).min(1) < 0.12) & (np.arange(len(Xh)) < n_ecn)
        seam = {"n_hand_vertices": int(n_hand), "n_seam_vertices": int(bnd.sum())}
        if bnd.any() and n_hand:
            hand_faces = np.asarray(Fh)[(np.asarray(Fh) >= n_ecn).all(1)]
            d, fid, _, C = closest_on_mesh(Xh[bnd], Xh, hand_faces)
            nh = vertex_normals(Xh, np.asarray(Fh))
            fn = _face_normals(Xh, hand_faces)[fid]
            nv = nh[bnd]
            ang = np.degrees(np.arccos(np.clip(np.abs((fn * nv).sum(1)), 0, 1)))
            el = _edge_len(Xh, ecn_faces, bnd)
            hl = _edge_len(Xh, hand_faces, np.ones(len(Xh), bool))
            seam.update({"gap_to_hand_mean_mm": float(1e3 * d.mean()), "gap_to_hand_max_mm": float(1e3 * d.max()),
                         "normal_jump_mean_deg": float(ang.mean()), "normal_jump_p95_deg": float(np.percentile(ang, 95)),
                         "edge_len_ratio_recon_over_body_hand": float(el / hl) if hl > 0 else None})
        row["hand_seam"] = seam
        rows.append(row)
        print(s, name, flush=True)
    os.makedirs(osp.dirname(osp.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"rows": rows, "mean": _mean_rows(rows)}, f, indent=1)


def _boundary(F, n):
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    u, c = np.unique(E, axis=0, return_counts=True)
    b = np.zeros(n, bool)
    b[u[c == 1].ravel()] = True
    return b


def _face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)


def _edge_len(V, F, mask):
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = E[mask[E].any(1)]
    return float(np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1).mean()) if len(E) else 0.0


def _mean_rows(rows):
    def walk(vals):
        if isinstance(vals[0], dict):
            return {k: walk([v[k] for v in vals if k in v]) for k in vals[0]}
        xs = [v for v in vals if isinstance(v, (int, float)) and v is not None]
        return float(np.mean(xs)) if xs else None
    keep = [{k: v for k, v in r.items() if isinstance(v, dict)} for r in rows]
    return walk(keep) if keep else {}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("run")
    t = sub.add_parser("table")
    t.add_argument("--runs", nargs="+", required=True, help="per set: folders separated by commas")
    t.add_argument("--sets", nargs="+", required=True)
    t.add_argument("--out", default="results/sensitivity")
    pp = sub.add_parser("prep")
    pp.add_argument("--out", default="results/sensitivity/prep.json")
    pp.add_argument("--names", default="")
    a, rest = ap.parse_known_args()
    if a.cmd == "list":
        for k, (fam, v, n, _) in sweep_presets().items():
            print(k)
    elif a.cmd == "run":
        run(rest)
    elif a.cmd == "table":
        table(a)
    else:
        prep(a)


if __name__ == "__main__":
    main()
