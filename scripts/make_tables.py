"""Build the result tables (Markdown + LaTeX) from the JSON files written by the eval scripts.

    python scripts/make_tables.py --wild results/wild --wild2d results/wild_2d.json \
        --identity results/wild_identity.json --compute results/wild_compute.jsonl --dress results/4ddress --out results/tables
"""
import argparse
import json
import os
import os.path as osp
from glob import glob

import numpy as np

ABL = ["abl_nocollide", "abl_nobend", "abl_nogate", "abl_it5", "abl_it40"]
ORDER = ["econ_avatar", "econ_avatar_bodyJ", "econ_avatar_bodyJ_clear", "lbs_knn", "dqs_knn", "lbs_nearest", "lbs_inpaint",
         "dqs_inpaint", "anchor", "anchor_ref", "full", "full_clear", "full_dqs",
         "full_clear_head", "ours"]
LABEL = {"econ_avatar": "ECON avatarizer (released)", "econ_avatar_bodyJ": "ECON avatarizer, body joints",
         "econ_avatar_bodyJ_clear": "body joints + our source-penetration step",
         "lbs_knn": "kNN weights + LBS", "dqs_knn": "kNN weights + DQS", "lbs_nearest": "nearest weights + LBS",
         "lbs_inpaint": "gated + inpainted weights, LBS", "dqs_inpaint": "gated + inpainted weights, DQS",
         "anchor": "+ body-anchored transport", "anchor_ref": "+ penetration refinement",
         "full": "+ contact handling (full)",
         "full_clear": "full, source penetration also removed",
         "full_dqs": "full, DQS away from the body",
         "full_clear_head": "full, source penetration removed except head", "ours": "Ours (full + cloth stage)",
         "lhm": "LHM", "mia": "Make-It-Animatable", "mia_bodyJ": "Make-It-Animatable, body joints",
         "ours_c1": "Ours, penetration-first setting", "ours_i40": "Ours, previous default (40 iterations)",
         "full_phys": "full + cloth physics", "full_phys_clear": "full, source penetration removed + cloth physics",
         "full_phys_cold": "full + cloth physics, no warm start",
         "abl_nocollide": "cloth physics, no collision", "abl_nobend": "cloth physics, no bending",
         "abl_nogate": "cloth physics, uniform attachment", "abl_it5": "cloth physics, 5 iterations",
         "abl_it40": "cloth physics, 40 iterations",
         "ours_t01": "Ours, temporal term 0.1", "ours_t1": "Ours, temporal term 1",
         "ours_s3": "Ours, temporal term 3, skinned offset",
         "ours_s10": "Ours, temporal term 10, skinned offset",
         "ours_ab3": "Ours, temporal term 3, anchored prediction",
         "ours_ab3_f5": "Ours, temporal term 3, anchored prediction, floor 0.5",
         "ours_ab3_f5_n10": "Ours, near-body temporal term up to 10",
         "ours_ab3_f5_n30": "Ours, near-body temporal term up to 30",
         "ours_canon": "Ours, canonical far path", "ours_on_avatar": "Ours on the avatarizer surface"}
MOTION_LABEL = {"ours": "Ours, warm start", "ours_i20": "Ours, warm start (20-iteration base)", "ours_s3": "Ours, temporal term 3 on the skinned offset",
                "ours_ab3_f5": "Ours (temporal term 3, anchored prediction, floor 0.5)"}
MOTION_ROWS = ["econ_avatar", "econ_avatar_bodyJ", "econ_avatar_bodyJ_clear", "full", "full_clear", "full_phys", "full_phys_clear",
               "full_phys_cold", "ours", "ours_i20", "ours_t01", "ours_t1", "ours_s3", "ours_s10", "ours_ab3", "ours_ab3_f5",
               "ours_ab3_f5_n10", "ours_ab3_f5_n30"]
TARGET_ROWS = ["econ_avatar", "econ_avatar_bodyJ", "anchor_ref", "full", "full_clear"]
WILD_COLS = [("penetration", "Pen. (%)"), ("penetration_self", "Self-int. (%)"), ("penetration_vtx", "Vtx pen. (%)"), ("penetration_new", "New pen. (%)"),
             ("volume", "Vol. change (%)"), ("stretch", "Stretch (%)"), ("time", "Time (s)")]
# The cloth stage reuses the cached result of its twin (same config without it), so its own time
# covers the solve only; the table reports twin + solve. Ours refines with 40 iterations and full_clear_head
# with 20, so ours has no twin and its rows hold the whole time.
TWIN = {"full_phys": "full", "full_phys_clear": "full_clear",
        **{m: "full_clear" for m in ABL}}


def write(out, name, header, rows):
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    tex = ["\\begin{tabular}{l" + "c" * (len(header) - 1) + "}", "\\toprule",
           " & ".join(header).replace("%", "\\%").replace("Δ", "$\\Delta$").replace("°", "$^\\circ$").replace("±", "$\\pm$").replace("<", "$<$") + " \\\\", "\\midrule"]
    tex += [" & ".join(r).replace("%", "\\%").replace("±", "$\\pm$") + " \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}"]
    with open(osp.join(out, name + ".md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    with open(osp.join(out, name + ".tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(tex) + "\n")
    print("\n".join(md), "\n")


def wild_table(folder, out, name="wild", time_folder=None):
    rows = [r for p in sorted(glob(osp.join(folder, "*.json"))) for r in json.load(open(p))["rows"]]
    # the main run timed ours before the per-frame cache on loaded boxes; a timing rerun replaces its time cell
    timed = [r["time"] for p in sorted(glob(osp.join(time_folder, "*.json"))) for r in json.load(open(p))["rows"]
             if r["method"] == "ours"] if time_folder else []
    src = [json.load(open(p))["source_penetration"] for p in glob(osp.join(folder, "*.json"))]
    n_sub = len(src)
    n_frames = len({(r["frame"]) for r in rows})
    table = []
    for m in ORDER:
        sel = [r for r in rows if r["method"] == m]
        if not sel:
            continue
        cells = [LABEL[m]]
        twin = [r["time"] for r in rows if r["method"] == TWIN.get(m)]
        for key, _ in WILD_COLS:
            v = np.array([r[key] for r in sel if key in r])
            if key == "time" and m == "ours" and timed:
                v, twin = np.array(timed), []
            cells.append("-" if not len(v) else f"{v.mean() + (np.mean(twin) if twin else 0):.2f}" if key == "time"
                         else f"{v.mean():.2f} ± {v.std():.2f}")
        table.append(cells)
    write(out, name, ["Method"] + [c for _, c in WILD_COLS], table)
    target = []
    for m in TARGET_ROWS:
        sel = [r for r in rows if r["method"] == m]
        if sel:
            pen, vtx, new = (np.array([r[k] for r in sel]) for k in ("penetration", "penetration_vtx", "penetration_new"))
            target.append([LABEL[m], f"{np.median(pen):.2f}", f"{100 * np.mean(pen < 1):.1f}",
                           f"{np.median(vtx):.2f}", f"{100 * np.mean(vtx < 1):.1f}",
                           f"{np.median(new):.2f}", f"{100 * np.mean(new < 1):.1f}"])
    write(out, name + "_pen_target", ["Method", "Pen. median", "Frames < 1% (%)", "Vtx pen. median", "Frames < 1% (%)", "New pen. median", "Frames < 1% (%)"], target)
    with open(osp.join(out, name + "_meta.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"subjects": n_sub, "frames": n_frames,
                   "source_penetration_mean": float(np.mean(src)), "pairs_per_method": n_sub * n_frames}, f, indent=1)


def wild2d_table(path, out):
    rows = json.load(open(path))

    def stat(key, scale=None):
        v = np.array([r[key] / (r[scale] / 100 if scale else 1) for r in rows if r[key] is not None])
        return f"{v.mean():.2f} ± {v.std():.2f}"

    write(out, "wild_2d", ["Images", "IoU clothed", "IoU clothed (fit mask)", "IoU body", "Joint err. (px)",
                           "Joint err. (% height)", "Joint err. vs fit landmarks (px)"],
          [[str(len(rows)), stat("iou_cloth"), stat("iou_cloth_fit"), stat("iou_body"), stat("joint_px"),
            stat("joint_px", "height_px"), stat("joint_px_fit")]])


def identity_table(path, out):
    d = json.load(open(path))
    rows = d["rows"]

    def sims(sel):
        v = np.array([r["similarity"] for r in sel if r["similarity"] is not None])
        return f"{v.mean():.3f} ± {v.std():.3f}" if len(v) else "-"

    table = []
    for m in ["source"] + ORDER:
        sel = [r for r in rows if r["method"] == m]
        if not sel:
            continue
        label = "Input pose, no re-posing" if m == "source" else LABEL[m]
        found = 100 * np.mean([r["similarity"] is not None for r in sel])
        table.append([label, sims([r for r in sel if r["yaw"] == 0]), sims([r for r in sel if r["yaw"] != 0]),
                      f"{found:.1f}"])
    imp = np.array(d["impostor_source"])
    table.append(["Different subjects (input pose)", f"{imp.mean():.3f} ± {imp.std():.3f}", "-", "-"])
    write(out, "wild_identity", ["Method", "Face sim. 0°", "Face sim. ±30°", "Faces found (%)"], table)


def mean_std(rows, key):
    v = np.array([r[key] for r in rows if r.get(key) is not None])
    return f"{v.mean():.3f} ± {v.std():.3f}" if key == "normal" else f"{v.mean():.2f} ± {v.std():.2f}" \
        if len(v) else "-"


def add_rows(takes, folders, method="econ_avatar_bodyJ_clear"):
    """Append the rows of ``method`` from other runs of the same takes (matched by name)."""
    extra = {}
    for f in folders or []:
        for p in sorted(glob(osp.join(f, "*.json"))):
            t = json.load(open(p))
            extra[t["name"]] = [r for r in t["rows"] if r["method"] == method]
    for t in takes:
        t["rows"] = [r for r in t["rows"] if r["method"] != method] + extra.get(t["name"], [])
    return takes


def dress_tables(folder, out, prefix="4ddress", outfits=("Inner", "Outer"), clear=None, lhm=None):
    folders = [folder] if isinstance(folder, str) else folder
    takes = add_rows([json.load(open(p)) for f in folders for p in sorted(glob(osp.join(f, "*.json")))], clear)
    rec_cols = [("chamfer", "Chamfer (cm)"), ("p2s", "P2S (cm)"), ("normal", "Normal")]
    groups = [g for g in [("Inner (tight)", "Inner"), ("Outer (loose)", "Outer")] if g[1] in outfits] + [("All", None)]
    table = []
    for label, outfit in groups:
        rec = [t["reconstruction"] for t in takes if outfit in (None, t["outfit"])]
        if rec:
            table.append([label, str(len(rec))] + [mean_std(rec, k) for k, _ in rec_cols])
    write(out, f"{prefix}_recon", ["Outfit", "Frames"] + [c for _, c in rec_cols], table)

    common = set.intersection(*[{r["method"] for r in t["rows"]} for t in takes])   # pooled sets: shared methods only
    rows = [dict(r, outfit=t["outfit"]) for t in takes for r in t["rows"] if r["method"] in common]
    if lhm:
        names = {t["name"] for t in takes}
        rows += [dict(r, outfit=t["outfit"]) for p in sorted(glob(osp.join(lhm, "*.json")))
                 for t in [json.load(open(p))] if t["name"] in names for r in t["rows"]]
    cols = [("chamfer", "Chamfer (cm)"), ("p2s", "P2S (cm)"), ("chamfer_joint", "Chamfer near joints (cm)"),
            ("normal", "Normal"), ("penetration_new", "New pen. (%)"), ("stretch", "Stretch (%)")]
    table = []
    for m in ORDER:
        sel = [r for r in rows if r["method"] == m]
        if not sel:
            continue
        split = [np.mean([r["chamfer"] for r in sel if r["outfit"] == o] or [np.nan]) for o in outfits]
        table.append([LABEL[m]] + [mean_std(sel, k) for k, _ in cols] + ["-" if np.isnan(v) else f"{v:.2f}" for v in split])
    write(out, f"{prefix}_repose", ["Method"] + [c for _, c in cols] + [f"Chamfer {o}" for o in outfits], table)

    by = {m: [r for r in rows if r["method"] == m] for m in DRESS_COMPACT}
    table = [[LABEL[m]] + [f"{np.mean([r[k] for r in by[m]]):.3f}" if k == "normal" else
                           f"{np.mean([r[k] for r in by[m]]):.2f}" for k, _ in COMPACT_COLS]
             for m in DRESS_COMPACT if by[m]]
    write(out, f"{prefix}_compact", ["Method"] + [c for _, c in COMPACT_COLS], table)
    base = by["econ_avatar_bodyJ"]
    wins = {m: {k: float(100 * np.mean([f[k] < r[k] for f, r in zip(by[m], base)])) for k, _ in COMPACT_COLS}
            for m in ("full", "ours") if by[m] and len(by[m]) == len(base)}
    with open(osp.join(out, f"{prefix}_meta.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"takes": len(takes), "pairs_per_method": len(rows) // max(len({r["method"] for r in rows}), 1),
                   "pose_deg_mean": float(np.mean([r["pose_deg"] for r in rows])) if rows else None,
                   "align_body_cm_mean": float(np.mean([r["align_body_cm"] for r in rows])) if rows else None,
                   "wins_vs_bodyJ_pct": wins},
                  f, indent=1)


COMPACT_ROWS = ["econ_avatar", "econ_avatar_bodyJ", "econ_avatar_bodyJ_clear", "lhm", "lbs_knn", "full", "ours"]
COMPACT_COLS = [("chamfer", "Chamfer"), ("p2s", "P2S"), ("chamfer_joint", "Ch. joints"), ("normal", "Normal"),
                ("penetration_new", "New pen."), ("penetration_vtx", "Vtx pen.")]
DRESS_COMPACT = ["econ_avatar", "econ_avatar_bodyJ", "econ_avatar_bodyJ_clear", "lhm", "lbs_knn", "full", "ours"]


def cape_compact(folder, out, fit_cm=15.0, lhm=None, clear=None):
    """Short CAPE table for the report (means), plus the statistics quoted in the text."""
    takes = add_rows([json.load(open(p)) for p in sorted(glob(osp.join(folder, "*.json")))], clear)
    rows = [dict(r, fit=t["align_body_cm"]) for t in takes for r in t["rows"]]
    if lhm:
        fit = {t["name"]: t["align_body_cm"] for t in takes}
        rows += [dict(r, fit=fit[t["name"]]) for p in sorted(glob(osp.join(lhm, "*.json")))
                 for t in [json.load(open(p))] if t["name"] in fit for r in t["rows"]]
    by = {m: [r for r in rows if r["method"] == m] for m in COMPACT_ROWS}
    table = [[LABEL[m]] + [f"{np.mean([r[k] for r in by[m]]):.3f}" if k == "normal" else
                           f"{np.mean([r[k] for r in by[m]]):.2f}" for k, _ in COMPACT_COLS]
             for m in COMPACT_ROWS if by[m]]
    write(out, "cape_compact", ["Method"] + [c for _, c in COMPACT_COLS], table)
    rec = [t["reconstruction"] for t in takes]
    good = [t["reconstruction"] for t in takes if t["align_body_cm"] < fit_cm]
    meta = {"takes": len(takes), "outfits": sorted({t["outfit"] for t in takes}),
            "subjects": sorted({t["subject"] for t in takes}),
            "recon_median": {k: float(np.median([r[k] for r in rec])) for k in ("chamfer", "p2s", "normal")},
            "fit_threshold_cm": fit_cm, "takes_good_fit": len(good),
            "recon_good_fit_mean": {k: float(np.mean([r[k] for r in good])) for k in ("chamfer", "p2s", "normal")},
            "worst_take": max(takes, key=lambda t: t["reconstruction"]["chamfer"])["name"],
            "median": {m: {k: float(np.median([r[k] for r in by[m]])) for k, _ in COMPACT_COLS} for m in by if by[m]},
            "good_fit_mean": {m: {k: float(np.mean([r[k] for r in by[m] if r["fit"] < fit_cm])) for k, _ in COMPACT_COLS}
                              for m in by if by[m]},
            "full_wins_pct": {b: {k: float(100 * np.mean([f[k] < r[k] for f, r in zip(by["full"], by[b])]))
                                  for k, _ in COMPACT_COLS} for b in ("econ_avatar", "econ_avatar_bodyJ")},
            "ours_wins_pct": {b: {k: float(100 * np.mean([f[k] < r[k] for f, r in zip(by["ours"], by[b])]))
                                  for k, _ in COMPACT_COLS} for b in ("econ_avatar", "econ_avatar_bodyJ")
                              if by["ours"] and len(by["ours"]) == len(by[b])},
            "per_subject": {s: {m: {k: float(np.mean([r[k] for t in takes if t["subject"] == s for r in t["rows"]
                                                      if r["method"] == m])) for k, _ in COMPACT_COLS}
                                for m in by if by[m]} for s in sorted({t["subject"] for t in takes})}}
    with open(osp.join(out, "cape_stats.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=1)


PHYS_ROWS = ["full_clear", "full_phys_clear", "abl_nocollide", "abl_nobend", "abl_nogate", "abl_it5", "abl_it40",
             "full", "full_phys"]


def phys_ablation(cape, wild, out):
    """Cloth-stage ablations on CAPE and the wild set: table plus per-method means and paired differences."""
    cols = [("penetration_vtx", "Vtx pen. (%)"), ("penetration", "Pen. (%)"), ("penetration_new", "New pen. (%)"),
            ("volume", "Vol. change (%)"), ("stretch", "Stretch (%)")]
    cape_cols = [("chamfer", "Chamfer (cm)"), ("p2s", "P2S (cm)"), ("normal", "Normal")]
    res = {}
    for tag, folder, extra in (("cape", cape, cape_cols), ("wild", wild, [])):
        rows = [dict(r, _f=osp.basename(p)) for p in sorted(glob(osp.join(folder, "*.json")))
                for r in json.load(open(p))["rows"]]
        table = []
        for m in PHYS_ROWS:
            sel = [r for r in rows if r["method"] == m]
            if not sel:
                continue
            ent = {k: float(np.mean([r[k] for r in sel])) for k, _ in cols + extra}
            ent["n"] = len(sel)
            ent["vtx_pen_lt1_pct"] = float(100 * np.mean([r["penetration_vtx"] < 1 for r in sel]))
            res.setdefault(tag, {})[m] = ent
            table.append([LABEL[m]] + [f"{ent[k]:.3f}" if k == "normal" else f"{ent[k]:.2f}" for k, _ in extra + cols])
        write(out, f"phys_ablation_{tag}", ["Method"] + [c for _, c in extra + cols], table)
        by = {m: {(r["_f"], r["frame"]): r for r in rows if r["method"] == m} for m in PHYS_ROWS}
        for a_, b_ in (("full_phys", "full"), ("full_phys_clear", "full_clear")):
            if by.get(a_) and by.get(b_):
                keys = sorted(set(by[a_]) & set(by[b_]), key=str)
                res.setdefault(tag + "_paired", {})[f"{a_} vs {b_}"] = {
                    k: {"mean_diff": float(np.mean([by[a_][q][k] - by[b_][q][k] for q in keys])),
                        "pct_better": float(100 * np.mean([by[a_][q][k] < by[b_][q][k] for q in keys]))}
                    for k, _ in cols + extra}
    with open(osp.join(out, "phys_ablation.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def bodyfit_table(body, folders, diag, out):
    """Stage 1 body-fit ablation on CAPE: body error of each fit, and for fits that were carried
    through ECON and re-posing, source and re-posed (full method) Chamfer and vertex penetration."""
    fits = [("old", "PIXIE (ECON default)"), ("init", "Multi-HMR"), ("sil", "Multi-HMR + silhouette"),
            ("silkp", "Multi-HMR + silhouette, 2D joints"), ("full", "Multi-HMR + silhouette, 2D joints, normals")]
    B = json.load(open(body))
    D = json.load(open(diag)) if diag else []
    res, table = {}, []
    for tag, label in fits:
        pve = np.array([r[tag]["pa_pve_cm"] for r in B if tag in r])
        if not len(pve):
            continue
        ent = {"n": len(pve), "pa_pve_cm": float(pve.mean()), "pa_pve_median_cm": float(np.median(pve)),
               "pa_mpjpe_cm": float(np.mean([r[tag]["pa_mpjpe_cm"] for r in B if tag in r])),
               "over_15cm": int((pve > 15).sum())}
        if tag in folders:
            runs = [json.load(open(p)) for p in sorted(glob(osp.join(folders[tag], "*.json")))]
            rows = [r for j in runs for r in j["rows"] if r["method"] == "full"]
            ent.update(source_chamfer=float(np.mean([j["reconstruction"]["chamfer"] for j in runs])),
                       repose_chamfer=float(np.mean([r["chamfer"] for r in rows])),
                       repose_vtx_pen=float(np.mean([r["penetration_vtx"] for r in rows])), pairs=len(rows))
        ins = [d[tag]["inside_pct"] for d in D if tag in d]
        if ins:
            ent["cloth_inside_pct"] = float(np.mean(ins))
        res[tag] = ent
        table.append([label, f"{ent['pa_pve_cm']:.2f}", f"{ent['pa_mpjpe_cm']:.2f}", str(ent["over_15cm"])]
                     + [f"{ent[k]:.2f}" if k in ent else "-" for k in
                        ("source_chamfer", "repose_chamfer", "repose_vtx_pen", "cloth_inside_pct")])
    write(out, "bodyfit_cape", ["Body fit", "PA-PVE (cm)", "PA-MPJPE (cm)", "Fits > 15 cm", "Source Chamfer (cm)",
                                "Re-posed Chamfer (cm)", "Re-posed vtx pen. (%)", "Cloth inside body (%)"], table)
    with open(osp.join(out, "bodyfit_cape.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


ORACLE_ROWS = ["lbs_knn", "dqs_knn", "lbs_nearest", "lbs_inpaint", "anchor", "anchor_ref", "full", "full_clear",
               "full_phys_clear", "ours", "ours_canon"]
ORACLE_COLS = [("chamfer", "Chamfer"), ("p2s", "P2S"), ("chamfer_joint", "Ch. joints"), ("penetration_vtx", "Vtx pen."),
               ("penetration_new", "New pen."), ("stretch", "Stretch")]


def oracle_table(folder, out):
    """Re-posing quality alone: ground-truth scan and ground-truth bodies (eval_4ddress_oracle.py results)."""
    runs = [json.load(open(p)) for p in sorted(glob(osp.join(folder, "*.json")))]
    rows = [dict(r, _f=j["name"]) for j in runs for r in j["rows"]]
    by = {m: {(r["_f"], r["frame"]): r for r in rows if r["method"] == m} for m in ORACLE_ROWS}
    table = [[LABEL[m]] + [f"{np.mean([r[k] for r in by[m].values()]):.2f}" for k, _ in ORACLE_COLS]
             for m in ORACLE_ROWS if by[m]]
    write(out, "4ddress_oracle", ["Method"] + [c for _, c in ORACLE_COLS], table)
    base = by["lbs_knn"]
    wins = {m: {k: float(100 * np.mean([by[m][q][k] < base[q][k] for q in base]))
                for k in ("chamfer", "chamfer_joint")}
            for m in ORACLE_ROWS[1:] if len(by[m]) == len(base)}
    pose = {q: r["pose_deg"] for q, r in base.items()}
    with open(osp.join(out, "4ddress_oracle_meta.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"takes": len(runs), "pairs": len(base), "pose_deg_mean": float(np.mean(list(pose.values()))),
                   "lower_than_lbs_knn_pct": wins}, f, indent=1)


CMP_ROWS = ["econ_avatar_bodyJ", "mia", "mia_bodyJ", "ours", "ours_c1"]
CMP_WILD = [("penetration", "Pen. (%)"), ("penetration_cloth", "Cloth pen. (%)"), ("penetration_vtx", "Vtx pen. (%)"),
            ("penetration_new", "New pen. (%)"), ("volume", "Vol. change (%)"), ("stretch", "Stretch (%)")]
CMP_GT = [("chamfer", "Chamfer (cm)"), ("p2s", "P2S (cm)"), ("normal", "Normal"), ("penetration_cloth", "Cloth pen. (%)"),
          ("penetration_vtx", "Vtx pen. (%)"), ("penetration_new", "New pen. (%)"), ("stretch", "Stretch (%)"),
          ("volume", "Vol. change (%)")]


def read_rows(folders):
    return [r for f in folders for p in sorted(glob(osp.join(f, "*.json"))) for r in json.load(open(p))["rows"]]


def cmp_table(name, out, folders, cols, rows_=CMP_ROWS):
    """Mean of each metric per method; every method is read from the first folder list that holds it.
    folders: {method: [folder, ...]}; "-" where the metric was not recorded for that row."""
    table, n = [], {}
    for m in rows_:
        if m not in folders:
            continue
        src, fs = folders[m] if isinstance(folders[m], tuple) else (m, folders[m])
        sel = [r for r in read_rows(fs) if r["method"] == src]
        n[m] = len(sel)
        cells = [LABEL[m]]
        for k, _ in cols:
            v = [r[k] for r in sel if k in r]
            cells.append("-" if len(v) < len(sel) else f"{np.mean(v):.3f}" if k == "normal" else f"{np.mean(v):.2f}")
        table.append(cells)
    write(out, name, ["Method"] + [c for _, c in cols], table)
    with open(osp.join(out, name + "_meta.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"pairs_per_method": n}, f, indent=1)


def lst(x):
    return [x] if isinstance(x, str) else list(x)


def baseline_tables(a, out):
    """Outside baseline (Make-It-Animatable) and the penetration-first setting (ours_c1), next to ours.
    Ours comes from the Round-14 folders (rows ours_e1k, the same rows as the main folders plus the cloth-stage metrics); ours_c1 (and the previous default, stored as "ours" there) from the Round-10 folders."""
    for tag, main, mia, c1, new, cols in (("wild", a.wild, a.mia_wild, a.c1_wild, a.new_wild, CMP_WILD),
                                          ("cape", a.cape, a.mia_cape, a.c1_cape, a.new_cape, CMP_GT),
                                          ("4ddress_all", a.dress_all, a.mia_dress, a.c1_dress, a.new_dress, CMP_GT)):
        if not (main and mia and c1 and new):
            continue
        main, mia, c1, new = lst(main), lst(mia), lst(c1), lst(new)
        cmp_table("mia_" + tag, out, {"econ_avatar_bodyJ": main, "mia": mia, "mia_bodyJ": mia, "ours": ("ours_e1k", new), "ours_c1": c1}, cols)
    # ours (Round-14 folders, method ours_e1k) against the penetration-first setting and the previous default
    # (the Round-10 folders hold the previous default as "ours")
    table = []
    for tag, label, fs, cols, cur in (("wild", "In the wild, 16 frames", a.c1_wild, CMP_WILD, (a.new_wild, "ours_e1k")),
                                      ("wild40", "In the wild, 40 frames", a.c1_wild40, CMP_WILD, (a.new_wild40, "ours_e1k")),
                                      ("cape", "CAPE", a.c1_cape, CMP_GT, (a.new_cape, "ours_e1k")),
                                      ("dress", "4D-DRESS", a.c1_dress, CMP_GT, (a.new_dress, "ours_e1k"))):
        if not fs or not cur[0]:
            continue
        for lab, m, folders in (("Ours", cur[1], lst(cur[0])), ("Penetration-first", "ours_c1", lst(fs)),
                                ("Previous default", "ours", lst(fs))):
            sel = [r for r in read_rows(folders) if r["method"] == m]
            table.append([label if lab == "Ours" else "", lab] +
                         [f"{np.mean([r[k] for r in sel if k in r]):.3f}" if k == "normal" and any(k in r for r in sel) else
                          f"{np.mean([r[k] for r in sel if k in r]):.2f}" if any(k in r for r in sel) else "-"
                          for k in C1_KEYS])
    write(out, "penetration_first", ["Set", "Setting"] + [c for _, c in C1_COLS], table)


C1_COLS = [("penetration", "Pen. (%)"), ("penetration_cloth", "Cloth pen. (%)"), ("penetration_vtx", "Vtx pen. (%)"),
           ("chamfer", "Chamfer (cm)"), ("p2s", "P2S (cm)"), ("normal", "Normal"), ("stretch", "Stretch (%)"),
           ("volume", "Vol. change (%)")]
C1_KEYS = [k for k, _ in C1_COLS]


def compute_table(path, out):
    runs = [json.loads(line) for line in open(path) if line.strip()]
    ok = [r for r in runs if r["ok"]]
    infer = np.array([r["infer_s"] for r in ok])
    avatar = np.array([r["avatar_s"] for r in ok if r["avatar_ok"]])
    torch_peak = [r["peak_torch_mib"] for r in ok if r["peak_torch_mib"] is not None]
    smi = np.array([r["peak_smi_mib"] - r["idle_smi_mib"] for r in ok])
    rows = [["ECON reconstruction (per image)", f"{infer.mean():.0f} ± {infer.std():.0f}",
             f"{max(torch_peak) / 1024:.1f}" if torch_peak else "-", f"{smi.max() / 1024:.1f}",
             f"{max(r['max_rss_mib'] for r in ok) / 1024:.1f}"],
            ["ECON avatarizer (per image)", f"{avatar.mean():.0f} ± {avatar.std():.0f}", "-", "-", "-"]]
    write(out, "compute", ["Stage", "Time (s)", "Peak torch (GiB)", "Peak GPU (GiB)", "Peak RAM (GiB)"], rows)
    with open(osp.join(out, "compute_meta.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"images": len(runs), "succeeded": len(ok), "avatar_succeeded": int(len(avatar)),
                   "gpu_hours": float((infer.sum() + avatar.sum()) / 3600)}, f, indent=1)


def motion_summary(inp, out, methods):
    """Per-method motion metrics over the eval_motion.py result folders (rows of one sequence are merged)."""
    runs = {}
    for d in inp:                               # several output folders: rows of the same sequence are merged
        d, _, suffix = d.partition("=")         # (a method already read from an earlier folder is kept);
        for f in sorted(os.listdir(d)):         # "folder=_sfx" renames that folder's methods to <method>_sfx
            if f.endswith(".json") and f != "motion_summary.json":
                r = json.load(open(osp.join(d, f)))
                for row in r["rows"]:
                    row["method"] += suffix
                if r["name"] in runs:
                    have = {row["method"] for row in runs[r["name"]]["rows"]}
                    runs[r["name"]]["rows"] += [row for row in r["rows"] if row["method"] not in have]
                else:
                    runs[r["name"]] = r
    runs = list(runs.values())
    cols = ["penetration_vtx", "penetration_new", "stretch", "volume", "jitter"]
    res = {"sequences": [{k: r[k] for k in ("name", "kind", "motion", "frames")} for r in runs],
           "frames_total": sum(r["frames"] for r in runs), "methods": {}}
    for k in methods:
        rows = [row for r in runs for row in r["rows"] if row["method"] == k]
        if not rows:
            continue
        ent = {"n_frames": len(rows)}
        for c in cols:
            v = np.array([row[c] for row in rows if c in row])
            ent[c] = {"mean": float(v.mean()), "std": float(v.std()), "median": float(np.median(v)),
                      "p95": float(np.percentile(v, 95)), "worst": float(v.max())}
        # worst frame of each sequence, averaged over sequences
        ent["worst_seq_mean"] = {c: float(np.mean([max(row[c] for row in r["rows"] if row["method"] == k and c in row)
                                                   for r in runs])) for c in cols}
        ent["frac_pen_vtx_lt1"] = float(100 * np.mean([row["penetration_vtx"] < 1 for row in rows]))
        ent["per_sequence"] = {r["name"]: {c: float(np.mean([row[c] for row in r["rows"]
                                                             if row["method"] == k and c in row])) for c in cols}
                               for r in runs}
        res["methods"][k] = ent
    os.makedirs(out, exist_ok=True)
    with open(osp.join(out, "motion_summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    tdir = osp.join(out, "tables")
    os.makedirs(tdir, exist_ok=True)
    hdr = ["Method", "Vtx pen. (%)", "New pen. (%)", "Stretch (%)", "Vol. change (%)", "Jitter (cm/step²)",
           "Worst vtx pen. (%)", "Worst new pen. (%)", "Vtx pen. < 1% (%)"]
    table = []
    for k, e in res["methods"].items():
        cells = [MOTION_LABEL.get(k) or LABEL.get(k, k)]
        for c in cols:
            cells.append(f"{e[c]['mean']:.2f} ± {e[c]['std']:.2f}" if c != "jitter" else
                         f"{e[c]['mean']:.3f} ± {e[c]['std']:.3f}")
        cells += [f"{e['worst_seq_mean']['penetration_vtx']:.2f}", f"{e['worst_seq_mean']['penetration_new']:.2f}",
                  f"{e['frac_pen_vtx_lt1']:.1f}"]
        table.append(cells)
    write(tdir, "motion", hdr, table)


def jitter_diag(inp, out):
    """Table of scripts/diag_jitter.py: jitter per stage and solve variant, and where the acceleration sits."""
    D = [json.load(open(f)) for f in sorted(glob(osp.join(inp, "*.json")))]
    lines = [f"Jitter (cm/step^2, mean over {len(D)} sequences and frames) and share of the acceleration on vertices",
             "whose refinement set or collision set (signed distance < 4 mm) changed over the three frames.", "",
             "| variant | jitter | refinement-set flip | collision-set flip | no flip |", "|---|---|---|---|---|"]
    for k in D[0]["jitter"]:
        A = [d["attr"][k] for d in D]
        tot = sum(sum(a["flip_ref"]) + sum(a["flip_col"]) + sum(a["stable"]) for a in A)
        fr = sum(sum(a["flip_ref"]) for a in A) / tot
        fc = sum(sum(a["flip_col"]) for a in A) / tot
        jit = np.concatenate([d["jitter"][k] for d in D]).mean()
        lines.append(f"| {k} | {jit:.4f} | {fr:.2f} | {fc:.2f} | {1 - fr - fc:.2f} |")
    open(osp.join(out, "jitter_diag.md"), "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wild")
    ap.add_argument("--wild_time", help="eval_wild.py rerun with the per-frame cache; its ours time goes into the wild table")
    ap.add_argument("--wild2d")
    ap.add_argument("--identity", help="results of eval_wild_identity.py")
    ap.add_argument("--compute")
    ap.add_argument("--dress", help="folder of eval_4ddress.py results")
    ap.add_argument("--dress_all", nargs="+", help="several such folders pooled (methods present in all)")
    ap.add_argument("--clear_dress", nargs="*", help="runs holding econ_avatar_bodyJ_clear rows of the --dress_all takes")
    ap.add_argument("--clear_cape", nargs="*", help="runs holding econ_avatar_bodyJ_clear rows of the --cape sequences")
    ap.add_argument("--cape", help="folder of eval_cape.py results")
    ap.add_argument("--phys_cape", help="folder of eval_cape.py results with the cloth-physics methods")
    ap.add_argument("--phys_wild", help="folder of eval_wild.py results with the cloth-physics methods")
    ap.add_argument("--lhm_cape", help="folder of LHM results on the CAPE pairs")
    ap.add_argument("--lhm_dress", help="folder of LHM results on the --dress_all takes")
    ap.add_argument("--oracle", help="folder of eval_4ddress_oracle.py results")
    ap.add_argument("--bodyfit", help="per-sequence body error of each Stage 1 fit (JSON list)")
    ap.add_argument("--bodyfit_cape", nargs="*", default=[], metavar="FIT=DIR",
                    help="eval_cape.py results per fit, e.g. old=results/cape init=results/cape_init")
    ap.add_argument("--bodyfit_diag", help="per-sequence cloth/body diagnosis of the fits (JSON list)")
    ap.add_argument("--motion", nargs="*", default=[], help="eval_motion.py result folders")
    ap.add_argument("--jitter_diag", help="folder of diag_jitter.py results")
    ap.add_argument("--mia_wild", help="folder of Make-It-Animatable rows on the wild pairs")
    ap.add_argument("--mia_cape")
    ap.add_argument("--mia_dress", nargs="+", help="Make-It-Animatable rows on the 4D-DRESS folders")
    ap.add_argument("--c1_wild", help="folder with ours and ours_c1 (wild, 16 frames)")
    ap.add_argument("--new_wild", help="Round-14 folder with ours_e1k rows (wild, 16 frames)")
    ap.add_argument("--new_wild40", help="Round-14 folder with ours_e1k rows (wild, 40 frames)")
    ap.add_argument("--new_cape", help="Round-14 folder with ours_e1k rows (CAPE)")
    ap.add_argument("--new_dress", nargs="+", help="Round-14 folders with ours_e1k rows (4D-DRESS 52)")
    ap.add_argument("--c1_wild40")
    ap.add_argument("--c1_cape")
    ap.add_argument("--c1_dress", nargs="+")
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.wild:
        wild_table(a.wild, a.out, time_folder=a.wild_time)
    if a.wild2d:
        wild2d_table(a.wild2d, a.out)
    if a.identity:
        identity_table(a.identity, a.out)
    if a.compute:
        compute_table(a.compute, a.out)
    if a.dress:
        dress_tables(a.dress, a.out)
    if a.dress_all:
        dress_tables(a.dress_all, a.out, "4ddress_all", clear=a.clear_dress, lhm=a.lhm_dress)
    if a.cape:
        dress_tables(a.cape, a.out, "cape", outfits=(), clear=a.clear_cape)
        cape_compact(a.cape, a.out, lhm=a.lhm_cape, clear=a.clear_cape)
    if a.phys_wild:
        wild_table(a.phys_wild, a.out, "phys_wild")
    if a.phys_cape:
        dress_tables(a.phys_cape, a.out, "phys_cape", outfits=())
    if a.phys_cape and a.phys_wild:
        phys_ablation(a.phys_cape, a.phys_wild, a.out)
    if a.oracle:
        oracle_table(a.oracle, a.out)
    if a.motion:
        motion_summary(a.motion, osp.dirname(a.out.rstrip("/")) or ".", MOTION_ROWS)
    if a.jitter_diag:
        jitter_diag(a.jitter_diag, a.out)
    if a.mia_wild or a.c1_wild:
        baseline_tables(a, a.out)
    if a.bodyfit:
        bodyfit_table(a.bodyfit, dict(x.split("=", 1) for x in a.bodyfit_cape), a.bodyfit_diag, a.out)


if __name__ == "__main__":
    main()
