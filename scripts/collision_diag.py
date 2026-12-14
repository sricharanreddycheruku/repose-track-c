"""Collision and cloth-stage diagnostics of the default preset (ours_e1k) on 4D-DRESS DEV takes.

    python collision_diag.py run --data DD --econ DD/ref/econ --pairs DD/pairs.json --smplx data/smpl_related/models --out DIR
        [--people 00127 ...] [--max_targets 2] [--preset ours_e1k]
    python collision_diag.py remesh ... --edges 0.015 0.025          # same items, other max_edge, compared with the default 2 cm
    python collision_diag.py summary DIR [--remesh DIR2] --out results/formulation

One json per take. Convention everywhere: phi = signed distance to the target body, positive outside; the refinement enforces
phi(y_i) >= c_i with c_i = min(margin_i, refine_eps) (margin_i the source clearance, +inf for cleared cloth), the cloth stage
phi(y_i) >= min(margin_i, phys_margin); residual r_i = max(c_i - phi(y_i), 0). The default outputs are not changed by the diagnostics.
Run from the ECON root on a box with the r13 environment.
"""
import argparse
import json
import os
import os.path as osp
import sys
import time
from dataclasses import replace

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
sys.path[:0] = [osp.dirname(HERE), HERE]
DEV = {"00127", "00135", "00137", "00147", "00149", "00152", "00156", "00163", "00168", "00170", "00175", "00179", "00185", "00188"}


def region_labels(W, F, info):
    from repose.pipeline import HEAD_JOINTS
    from repose.skinning import HANDS
    j = np.asarray(W).argmax(1)
    lab = np.full(len(j), "cloth", dtype=object)
    lab[np.isin(j, HEAD_JOINTS + [12])] = "head"
    lab[np.isin(j, [k for J in HANDS.values() for k in J])] = "hand"
    patch = info.get("patch")
    if patch is not None and len(patch) == len(lab):
        lab[np.asarray(patch, bool) & (lab == "cloth")] = "cap"
    return lab


def diagnose(X, F, W, Y, info, body_src, body_tgt, cfg, sec):
    from repose import metrics as M
    from repose.geometry import as_np
    dg = info["diag"]
    margin = dg["margin"]
    Xs = info["X"]
    cf = M.cloth_faces(F, W)
    lab = region_labels(W, F, info)
    area = M.vertex_areas(Xs, F, cf)
    out = {"seconds": sec}
    r = dg["refine"]
    floor_r = np.minimum(margin, cfg.refine_eps)
    out["convention"] = {"refine_eps": cfg.refine_eps, "phys_margin": cfg.phys_margin, "keep_source": cfg.keep_source,
                         "share_floor_below_eps": float((floor_r < cfg.refine_eps - 1e-9).mean())}
    stuck = r["stuck"]
    out["refine"] = {"stop": r["stop"], "iters_run": r["iters_run"], "iters_cap": cfg.refine_iters,
                     "released_vertices": int(stuck.sum()), "released_vertex_share": float(stuck.mean()),
                     "released_area_share_cloth": float(area[stuck].sum() / max(area.sum(), 1e-12)),
                     "max_push_m": r["max_push"], "trace_free": [t["free"] for t in r["trace"]],
                     "trace_r_max_mm": [1000 * t["r_max"] for t in r["trace"]],
                     "trace_move_max_mm": [1000 * t.get("move_max", 0.0) for t in r["trace"]]}
    Yref = info["state"]["pre"]                       # refined, before the cloth solve (cfg.phys)
    res_ref, phi_ref = M.clearance_residual(Yref, body_tgt, floor_r)
    out["refine"]["residual_all"] = M.residual_summary(res_ref, area)
    out["refine"]["residual_free"] = M.residual_summary(res_ref[~stuck], area[~stuck])
    out["refine"]["residual_released"] = M.residual_summary(res_ref[stuck], area[stuck]) if stuck.any() else None
    floor_p = np.minimum(margin, cfg.phys_margin)
    res_fin, phi_fin = M.clearance_residual(Y, body_tgt, floor_p)
    out["after_cloth"] = {"residual_all": M.residual_summary(res_fin, area),
                          "residual_released": M.residual_summary(res_fin[stuck], area[stuck]) if stuck.any() else None,
                          "vertex_phi_lt_0": float((phi_fin < 0).mean()), "vertex_phi_lt_minus_eps": float((phi_fin < -cfg.phys_margin).mean())}
    ph = dg.get("phys", {})
    rounds = ph.get("rounds", [])
    out["cloth"] = {k: ph[k] for k in ph if k != "rounds"}
    if rounds:
        out["cloth"].update(rounds=len(rounds), cg_rel_last=rounds[-1]["cg_rel"], cg_rel_max=max(x["cg_rel"] for x in rounds),
                            move_last_mm=1000 * rounds[-1]["move_max"], move_first_mm=1000 * rounds[0]["move_max"])
    alpha = info.get("alpha")
    if alpha is not None:
        out["cloth"]["alpha_lt_0.05_area_share"] = float(area[alpha < 0.05].sum() / max(area.sum(), 1e-12))
        out["cloth"]["alpha_ge_0.5_area_share"] = float(area[alpha >= 0.5].sum() / max(area.sum(), 1e-12))
    out["provenance"] = M.penetration_provenance(Xs, Y, F, body_src, body_tgt, lab)
    out["interior"] = M.interior_check(Y, F, body_tgt, face_ok=cf)
    out["penetration_area_pct"] = 100 * M.penetration_rate(Y, F, body_tgt)
    out["stretch_pct"] = M.edge_stretch(Xs, Y, F)
    out["faces"] = int(len(F))
    return out


def load_take(a, job):
    import eval_4ddress as ev
    from repose import body as B
    from repose import econ_io as E
    seq = ev.take_dir(a.data, job["subject"], job["outfit"], job["take"])
    X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), job["name"])
    m = E.model_for(p, a.smplx)
    return ev, B, seq, X, F, p, m, E.source_body(m, p)


def target_body(ev, B, seq, m, p, src_pose, frame):
    pose, hands = ev.gt_pose(seq, frame)
    pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
    if not hands:
        pose[25:] = src_pose[25:]
    return B.forward(m, p["betas"], pose, expression=p["expression"])


def jobs_of(a):
    jobs = json.load(open(a.pairs))
    keep = set(a.people) if a.people else DEV
    assert keep <= DEV, "only DEV people"
    return [j for j in jobs if j["subject"] in keep and osp.exists(osp.join(a.econ, "obj", j["name"] + "_0_full.obj"))]


def run(a):
    import torch
    from repose.pipeline import PRESETS, repose
    cfg = replace(PRESETS[a.preset], diag=True)
    os.makedirs(a.out, exist_ok=True)
    for job in jobs_of(a):
        dst = osp.join(a.out, job["name"] + ".json")
        if osp.exists(dst):
            continue
        torch.set_num_threads(2)
        ev, B, seq, X, F, p, m, src = load_take(a, job)
        W_body, src_pose = m.lbs_weights.numpy(), B.full_pose_from_params(p).reshape(55, 3)
        rows = []
        for frame in job["targets"][:a.max_targets]:
            tgt = target_body(ev, B, seq, m, p, src_pose, frame)
            t0 = time.time()
            Y, F2, info = repose(X, F, src, tgt, W_body, cfg)
            sec = time.time() - t0
            rows.append({"frame": frame, **diagnose(X, F2, info["weights"], Y, info, src, tgt, cfg, sec)})
        json.dump({"name": job["name"], "subject": job["subject"], "preset": a.preset, "rows": rows}, open(dst + ".tmp", "w"))
        os.replace(dst + ".tmp", dst)
        print("done", job["name"], flush=True)


def remesh(a):
    """Final result at other max_edge values on the first target of the first take of each person, against the 2 cm default."""
    import torch
    from repose import metrics as M
    from repose.pipeline import PRESETS, repose
    os.makedirs(a.out, exist_ok=True)
    seen = set()
    for job in jobs_of(a):
        if job["subject"] in seen:
            continue
        seen.add(job["subject"])
        dst = osp.join(a.out, job["name"] + ".json")
        if osp.exists(dst):
            continue
        torch.set_num_threads(2)
        ev, B, seq, X, F, p, m, src = load_take(a, job)
        W_body, src_pose = m.lbs_weights.numpy(), B.full_pose_from_params(p).reshape(55, 3)
        tgt = target_body(ev, B, seq, m, p, src_pose, job["targets"][0])
        res = {}
        for e in [0.02] + list(a.edges):
            cfg = replace(PRESETS[a.preset], max_edge=e, diag=True)
            Y, F2, info = repose(X, F, src, tgt, W_body, cfg)
            r = info["diag"]["refine"]
            cf = M.cloth_faces(F2, info["weights"])
            area = M.vertex_areas(info["X"], F2, cf)
            res_ref, _ = M.clearance_residual(info["state"]["pre"], tgt, np.minimum(info["diag"]["margin"], cfg.refine_eps))
            res[str(e)] = dict(Y=Y, F=F2, faces=len(F2), stop=r["stop"], iters=r["iters_run"],
                               released_area_share=float(area[r["stuck"]].sum() / max(area.sum(), 1e-12)),
                               residual=M.residual_summary(res_ref, area), pen=100 * M.penetration_rate(Y, F2, tgt),
                               stretch=M.edge_stretch(info["X"], Y, F2))
        base = res["0.02"]
        rows = {}
        for k, v in res.items():
            row = {x: v[x] for x in ("faces", "stop", "iters", "released_area_share", "residual", "pen", "stretch")}
            if k != "0.02":
                d = M.chamfer_p2s(v["Y"], v["F"], base["Y"], base["F"])
                row.update(dist_to_default_mm=10 * d["chamfer"], p2s_to_default_mm=10 * d["p2s"],
                           d_pen=v["pen"] - base["pen"], d_released=v["released_area_share"] - base["released_area_share"])
            rows[k] = row
        json.dump({"name": job["name"], "subject": job["subject"], "rows": rows}, open(dst + ".tmp", "w"))
        os.replace(dst + ".tmp", dst)
        print("done", job["name"], flush=True)


# ------------------------------------------------------------------------------------------------- summary
def mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else float("nan")


def by_person(items, fn):
    """fn(row) -> value; mean over targets, takes, then people (the units of the main tables)."""
    per = {}
    for it in items:
        v = [fn(r) for r in it["rows"]]
        v = [x for x in v if x is not None]
        if v:
            per.setdefault(it["subject"], []).append(float(np.mean(v)))
    return mean([np.mean(v) for v in per.values()]), len(per)


def pool(items, fn):
    v = [fn(r) for it in items for r in it["rows"]]
    return [x for x in v if x is not None]


def summary(a):
    import glob
    items = [json.load(open(p)) for p in sorted(glob.glob(osp.join(a.dir, "*.json")))]
    os.makedirs(a.out, exist_ok=True)
    L = [f"# Collision and cloth-stage diagnostics: {len(items)} takes, {sum(len(i['rows']) for i in items)} re-posed frames (4D-DRESS DEV)", ""]
    cv = items[0]["rows"][0]["convention"]
    L += [f"Convention: phi positive outside the target body; floor c_i = min(margin_i, eps), refine_eps = {cv['refine_eps']*1000:.1f} mm, "
          f"phys_margin = {cv['phys_margin']*1000:.1f} mm are clearances outside the surface (phi >= +eps); margin is +inf for cleared cloth, so "
          f"the floor is eps except on the head (source depth kept; {100*mean(pool(items, lambda r: r['convention']['share_floor_below_eps'])):.1f}% of vertices). "
          "Residual r_i = max(c_i - phi(y_i), 0). Area metrics use the slack phi < -2 mm.", ""]
    st = pool(items, lambda r: r["refine"]["stop"])
    L += ["## Refinement stopping and release", "",
          f"- stopped by convergence (no free vertex with r > 1e-5): {st.count('converged')} of {len(st)} frames; iteration cap reached: {st.count('cap')}.",
          f"- iterations run (mean / max, cap {items[0]['rows'][0]['refine']['iters_cap']}): {mean(pool(items, lambda r: r['refine']['iters_run'])):.1f} / "
          f"{max(pool(items, lambda r: r['refine']['iters_run']))}",
          f"- released vertices (3 cm push budget): mean {100*mean(pool(items, lambda r: r['refine']['released_vertex_share'])):.3f}% of vertices, "
          f"cloth area share mean {100*mean(pool(items, lambda r: r['refine']['released_area_share_cloth'])):.3f}% (max {100*max(pool(items, lambda r: r['refine']['released_area_share_cloth'])):.3f}%)",
          ""]
    L += ["## Residual depth r (mm), vertices with r > 1e-5, mean over frames of the per-frame statistic", "",
          "| stage | set | frames with r>0 | vertices r>0 (share) | area share | p50 | p95 | max (mean) | max (worst frame) |", "|---|---|---|---|---|---|---|---|---|"]
    for stage, key in (("after refinement", "refine"), ("after cloth stage", "after_cloth")):
        for sname in ("residual_all", "residual_released"):
            rows = pool(items, lambda r: r[key].get(sname))
            if not rows:
                continue
            pos = [x for x in rows if x["n_pos"] > 0]
            L.append(f"| {stage} | {sname[9:]} | {len(pos)}/{len(rows)} | {100*mean([x['share_pos'] for x in rows]):.3f}% | "
                     f"{100*mean([x['area_share_pos'] for x in rows]):.3f}% | {mean([x['p50_mm'] for x in pos]):.2f} | {mean([x['p95_mm'] for x in pos]):.2f} | "
                     f"{mean([x['max_mm'] for x in pos]):.2f} | {max([x['max_mm'] for x in pos] or [0]):.2f} |")
    L += ["", "## Penetration provenance (phi < -2 mm at the pose of each surface; source = source-stage mesh)", "",
          "Vertex columns are counts per frame averaged over frames; area columns are fractions of the sampled area of the region (100k samples per frame, mean over frames). inherited = also inside at the source; new = inside only at the target; cleared = inside at the source only.", "",
          "| region | vertices | v in source | v in target | v inherited | v new | v cleared | area in source | area in target | area inherited | area new | area cleared | share of surface |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    regions = sorted({k for it in items for r in it["rows"] for k in r["provenance"]}, key=lambda k: (k != "all", k))
    for g in regions:
        f = lambda key: mean(pool(items, lambda r: r["provenance"].get(g, {}).get(key)))
        L.append(f"| {g} | {f('n_vertices'):.0f} | {f('vertex_inside_source'):.0f} | {f('vertex_inside_target'):.0f} | {f('vertex_inherited'):.0f} | {f('vertex_new'):.0f} | "
                 f"{f('vertex_cleared'):.0f} | {100*f('area_inside_source'):.2f}% | {100*f('area_inside_target'):.2f}% | {100*f('area_inherited'):.2f}% | "
                 f"{100*f('area_new'):.2f}% | {100*f('area_cleared'):.2f}% | {100*f('area_share_of_surface'):.1f}% |")
    L += ["", "## Triangle interiors (7 interior points per cloth face, buried body parts excluded)", "",
          f"- cloth faces per frame: {mean(pool(items, lambda r: r['interior']['faces'])):.0f}",
          f"- area share with a vertex deeper than 2 mm: {100*mean(pool(items, lambda r: r['interior']['area_share_vertex_deep'])):.3f}%",
          f"- area share of interior-only faces (all vertices clear, an interior point deeper than 2 mm): mean {100*mean(pool(items, lambda r: r['interior']['area_share_interior_only'])):.4f}%, "
          f"worst frame {100*max(pool(items, lambda r: r['interior']['area_share_interior_only'])):.4f}%",
          f"- depth of those interior points (mm), mean of per-frame p95 / worst max: "
          f"{mean(pool(items, lambda r: r['interior'].get('interior_only_p95_mm'))):.2f} / {max(pool(items, lambda r: r['interior'].get('interior_only_max_mm')) or [0]):.2f}", ""]
    worst = sorted(((r["interior"]["area_share_interior_only"], it["name"], r["frame"]) for it in items for r in it["rows"]), reverse=True)[:5]
    L += ["Worst five frames by interior-only area share: " + "; ".join(f"{n} frame {f}: {100*s:.4f}%" for s, n, f in worst), ""]
    L += ["## Cloth stage convergence and attachment", "",
          f"- projective-dynamics rounds: {mean(pool(items, lambda r: r['cloth'].get('rounds'))):.0f}; relative residual of the last global solve (mean / max over frames): "
          f"{mean(pool(items, lambda r: r['cloth'].get('cg_rel_last'))):.2e} / {max(pool(items, lambda r: r['cloth'].get('cg_rel_last')) or [0]):.2e}",
          f"- largest vertex move in the first / last round (mm, mean over frames): {mean(pool(items, lambda r: r['cloth'].get('move_first_mm'))):.2f} / {mean(pool(items, lambda r: r['cloth'].get('move_last_mm'))):.3f}",
          f"- edge strain against the source rest length after the last round (rest edges > 0.1 mm; short edges per frame: {mean(pool(items, lambda r: r['cloth'].get('n_short_edges'))):.0f}): mean {100*mean(pool(items, lambda r: r['cloth'].get('strain_mean'))):.2f}%, p95 {100*mean(pool(items, lambda r: r['cloth'].get('strain_p95'))):.2f}%, max {100*mean(pool(items, lambda r: r['cloth'].get('strain_max'))):.1f}%",
          f"- dihedral deviation after the last round (rad): p95 {mean(pool(items, lambda r: r['cloth'].get('dihedral_p95'))):.3f}, max {mean(pool(items, lambda r: r['cloth'].get('dihedral_max'))):.2f}",
          f"- attachment stiffness: k_far {mean(pool(items, lambda r: r['cloth'].get('k_far'))):.1f}, k_near {mean(pool(items, lambda r: r['cloth'].get('k_near'))):.0f} (per unit mass); area share with anchoring weight < 0.05 (held only by k_far): "
          f"{100*mean(pool(items, lambda r: r['cloth'].get('alpha_lt_0.05_area_share'))):.1f}%, >= 0.5: {100*mean(pool(items, lambda r: r['cloth'].get('alpha_ge_0.5_area_share'))):.1f}%",
          f"- penetration (area, < -2 mm): {mean(pool(items, lambda r: r['penetration_area_pct'])):.3f}%; stretch {mean(pool(items, lambda r: r['stretch_pct'])):.2f}%", ""]
    if a.remesh:
        rm = [json.load(open(p)) for p in sorted(glob.glob(osp.join(a.remesh, "*.json")))]
        L += [f"## Remeshing robustness ({len(rm)} people, first target of the first take; difference to the 2 cm default)", "",
              "| max_edge | faces | refinement stop (converged/cap) | released area | residual p95 (mm) | penetration (area) | d penetration | surface distance to default (mm, Chamfer / P2S) | stretch |", "|---|---|---|---|---|---|---|---|---|"]
        for k in sorted({k for it in rm for k in it["rows"]}, key=float):
            rows = [it["rows"][k] for it in rm if k in it["rows"]]
            stops = [x["stop"] for x in rows]
            L.append(f"| {float(k)*100:.1f} cm | {mean([x['faces'] for x in rows]):.0f} | {stops.count('converged')}/{stops.count('cap')} | "
                     f"{100*mean([x['released_area_share'] for x in rows]):.3f}% | {mean([x['residual']['p95_mm'] for x in rows]):.2f} | {mean([x['pen'] for x in rows]):.3f}% | "
                     f"{mean([x.get('d_pen') for x in rows]):+.3f} | {mean([x.get('dist_to_default_mm') for x in rows]):.2f} / {mean([x.get('p2s_to_default_mm') for x in rows]):.2f} | {mean([x['stretch'] for x in rows]):.2f}% |")
    open(osp.join(a.out, "collision_diag.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "remesh", "summary"])
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--data")
    ap.add_argument("--econ")
    ap.add_argument("--pairs")
    ap.add_argument("--smplx")
    ap.add_argument("--out")
    ap.add_argument("--people", nargs="*")
    ap.add_argument("--max_targets", type=int, default=2)
    ap.add_argument("--preset", default="ours_e1k")
    ap.add_argument("--edges", nargs="*", type=float, default=[0.015, 0.025])
    ap.add_argument("--remesh")
    a = ap.parse_args()
    {"run": run, "remesh": remesh, "summary": summary}[a.cmd](a)
