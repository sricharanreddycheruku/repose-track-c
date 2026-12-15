"""Paired significance tests of one method against the baselines on every evaluation set.

Pairs (source, target frame) that share a source reconstruction are not independent, so the
unit of the main test is the source: per-source mean differences, a Wilcoxon signed-rank test
over sources (p_src) and a 95% bootstrap interval of the mean difference resampling sources.
The pair-level Wilcoxon test (p_pair) and the share of pairs where the method is lower are
reported as well. A difference is called significant when p_src < 0.05 and the interval
excludes zero.

    python scripts/stats.py --ours ours --out results/tables
"""
import argparse
import json
import os.path as osp
from glob import glob

import numpy as np
from scipy.stats import wilcoxon

GT_METRICS = ["chamfer", "p2s", "chamfer_joint", "normal", "penetration_new", "penetration_vtx", "stretch"]
WILD_METRICS = ["penetration", "penetration_vtx", "penetration_new", "volume", "stretch"]
SETS = {  # name: (folder, metrics, baselines)
    "cape": ("cape", GT_METRICS, ["econ_avatar", "econ_avatar_bodyJ", "lbs_knn", "lhm"]),
    "4ddress": ("4ddress", GT_METRICS, ["econ_avatar", "econ_avatar_bodyJ", "lbs_knn"]),
    # benchmark takes pooled with the 36 further takes (fixed rule, see EXTRA): 52 sources, 208 pairs
    "4ddress_all": (("4ddress", "4ddress_ext", "4ddress_ext2"), GT_METRICS, ["econ_avatar", "econ_avatar_bodyJ", "lbs_knn", "lhm"]),
    "oracle": ("4ddress_oracle", [m for m in GT_METRICS if m != "normal"], ["lbs_knn", "dqs_knn"]),
    "wild": ("wild", WILD_METRICS, ["econ_avatar", "econ_avatar_bodyJ", "lbs_knn"]),
}
LHM = {"cape": "lhm_cape", "4ddress_all": "lhm_4dd"}
ID_BASES = ["econ_avatar", "econ_avatar_bodyJ", "full", "full_clear"]
# Rows of the compact LaTeX table: the strongest baseline of each set and the headline metrics.
TEX_ROWS = [("cape", "econ_avatar_bodyJ", ["chamfer", "chamfer_joint", "penetration_vtx", "stretch"]),
            ("4ddress_all", "econ_avatar_bodyJ", ["chamfer", "chamfer_joint", "penetration_vtx", "stretch"]),
            ("oracle", "lbs_knn", ["chamfer", "chamfer_joint", "stretch"]),
            ("wild", "econ_avatar_bodyJ", ["penetration_vtx", "penetration_new", "stretch"])]
SET_TEX = {"cape": "CAPE", "4ddress": "4D-DRESS (16 takes)", "4ddress_all": "4D-DRESS", "oracle": "4D-DRESS oracle", "wild": "In the wild",
           "identity": "In the wild"}
BASE_TEX = {"econ_avatar_bodyJ": "avatarizer, body joints", "lbs_knn": "kNN + LBS"}
# Decomposition and variant tests: (key, [folder or (folder, suffix added to the method names)], method,
# baseline, metrics, targets). targets "pose" drops the source-pose and next-frame targets, "source" and
# "next" keep only those. repose_err = Chamfer at the target minus Chamfer at the source pose (same method).
REGIONS = ["cd_skin", "cd_hair", "cd_shoe", "cd_upper", "cd_lower", "cd_outer", "cd_band0", "cd_band1", "cd_band2", "cd_band3"]
MOTION = ["jitter", "penetration_new", "stretch", "penetration_vtx"]
EXTRA = [("p2b_cape", ["p2b_cape"], "ours_on_avatar", "econ_avatar_bodyJ", ["chamfer", "chamfer_joint", "repose_err"], "pose"),
         ("p2b_cape", ["p2b_cape"], "ours", "econ_avatar_bodyJ", ["repose_err"], "pose"),
         ("p2b_cape", ["p2b_cape"], "ours", "econ_avatar_bodyJ", ["chamfer"], "source"),
         ("p2b_4ddress", ["p2b_4ddress"], "ours_on_avatar", "econ_avatar_bodyJ", ["chamfer", "chamfer_joint", "repose_err"], "pose"),
         ("p2b_4ddress", ["p2b_4ddress"], "ours", "econ_avatar_bodyJ", ["repose_err"], "pose"),
         ("p2b_4ddress", ["p2b_4ddress"], "ours", "econ_avatar_bodyJ", ["chamfer"], "source"),
         # input smoothed like the avatarizer's surface (Humphrey, 10 iterations) against our default input
         ("smooth_cape", ["smooth_cape"], "ours_sm", "ours", ["chamfer", "p2s", "normal", "stretch"], "pose"),
         ("smooth_4ddress", ["smooth_4ddress"], "ours_sm", "ours", ["chamfer", "p2s", "normal", "stretch"], "pose"),
         ("regions", ["4ddress_regions"], "ours", "lbs_knn", REGIONS, "pose"),
         ("regions", ["4ddress_regions"], "ours", "lbs_knn", ["chamfer"], "next"),
         ("motion", [("i20/motion", "_i20"), "motion_temporal", "motion_temporal2"], "ours_t1", "ours_i20", MOTION, "all"),
         ("motion", ["motion", "motion_temporal", "motion_temporal2"], "ours_t1", "full_phys_cold", MOTION, "all"),
         ("motion", [("i20/motion", "_i20"), "motion_temporal", "motion_temporal2"], "ours_t01", "ours_i20", MOTION, "all"),
         ("motion", ["motion", "motion_temporal", "motion_temporal2"], "ours_t1", "econ_avatar_bodyJ", MOTION, "all"),
         ("motion", ["motion", "motion_temporal", "motion_temporal2"], "ours_s3", "ours_t1", MOTION, "all"),
         ("motion", ["motion", "motion_temporal", "motion_temporal2"], "ours_s10", "ours_t1", MOTION, "all"),
         ("motion", ["motion", "motion_temporal", "motion_temporal2"], "ours_s10", "ours_s3", MOTION, "all"),
         ("motion", [("i20/motion", "_i20"), "motion_temporal", "motion_temporal2"], "ours_s3", "ours_i20", MOTION, "all"),
         ("motion", ["motion", "motion_temporal", "motion_temporal2"], "ours_s3", "full_phys_cold", MOTION, "all"),
         ("motion", ["motion", "motion_temporal", "motion_temporal2"], "ours_s3", "econ_avatar_bodyJ", MOTION, "all"),
         ("motion", ["motion_temporal2", "motion_temporal3"], "ours_s5", "ours_s3", MOTION, "all"),
         ("motion", ["motion_temporal2", "motion_temporal3"], "ours_s3_it8", "ours_s3", MOTION, "all"),
         ("motion", ["motion", "motion_temporal", "motion_temporal2"], "ours_s3", "full_clear", MOTION, "all"),
         # anchored temporal prediction (the sequence default, ours_ab3_f5) against the previous default and the baselines
         ("motion", ["motion_anchor"], "ours_ab3_f5", "ours_s3", MOTION, "all"),
         ("motion", ["motion_anchor"], "ours_ab3", "ours_s3", MOTION, "all"),
         ("motion", ["motion_anchor"], "ours_ab3_f5", "ours_ab3", MOTION, "all"),
         ("motion", [("i20/motion", "_i20"), "motion_anchor"], "ours_ab3_f5", "ours_i20", MOTION, "all"),
         ("motion", ["motion", "motion_anchor"], "ours_ab3_f5", "full_phys_cold", MOTION, "all"),
         ("motion", ["motion", "motion_anchor"], "ours_ab3_f5", "econ_avatar_bodyJ", MOTION, "all"),
         ("motion", ["motion_clear", "motion_anchor"], "ours_ab3_f5", "econ_avatar_bodyJ_clear", MOTION, "all"),
         # near-body inertia (k_t = k_near (3 + n a)) against the default, run beside a fresh default
         ("motion", ["motion_near"], "ours_ab3_f5_n10", "ours_ab3_f5", MOTION, "all"),
         ("motion", ["motion_near"], "ours_ab3_f5_n30", "ours_ab3_f5", MOTION, "all"),
         ("motion", ["motion", "motion_near"], "ours_ab3_f5_n10", "econ_avatar_bodyJ", ["jitter"], "all"),
         ("motion", ["motion", "motion_near"], "ours_ab3_f5_n30", "econ_avatar_bodyJ", ["jitter"], "all"),
         # ablation ladder (in the wild) and the cloth stage (ours against full_clear)
         ("wild", ["wild"], "lbs_inpaint", "lbs_knn", ["stretch", "penetration_new"], "all"),
         ("wild", ["wild"], "anchor", "lbs_inpaint", ["penetration_new"], "all"),
         ("wild", ["wild"], "full_dqs", "full", ["penetration_new", "volume"], "all"),
         ("wild", ["wild"], "anchor_ref", "anchor", ["penetration_new"], "all"),
         ("wild", ["wild"], "full", "anchor_ref", ["stretch", "volume", "penetration", "penetration_vtx"], "all"),
         ("wild", ["wild"], "full", "econ_avatar", ["penetration_new", "penetration_vtx"], "all"),
         ("wild", ["wild"], "full_clear", "full", ["penetration_vtx", "volume"], "all"),
         ("wild", ["wild"], "ours", "full_clear", ["penetration_vtx", "penetration_new", "stretch", "volume"], "all"),
         ("cape", ["cape"], "ours", "full_clear", ["chamfer", "penetration_vtx", "stretch"], "all"),
         # 4D-DRESS: 16 further takes of the same subjects (fixed rule: first two non-benchmark takes per
         # subject and outfit), alone and pooled with the 16 benchmark takes (32 sources, 128 pairs)
         # 20 more takes (every remaining take of the raw archives), alone and pooled to 52 sources (see 4ddress_all)
         *[(k, f, "ours", b, GT_METRICS, "all") for k, f in (("4ddress_ext", ["4ddress_ext"]),
                                                              ("4ddress_ext2", ["4ddress_ext2"]),
                                                              ("4ddress_32", ["4ddress", "4ddress_ext"]))
           for b in ("econ_avatar_bodyJ", "econ_avatar", "lbs_knn")],
         # fitted body hands in place of the reconstructed ones, against ours and the body-joint avatarizer
         *[(k, [k], "ours_bh", b, GT_METRICS, "all") for k in ("bh_cape", "bh_4ddress")
           for b in ("ours", "econ_avatar_bodyJ")],
         # round 5: the avatarizer's input processing (fitted hands + smoothing) inside our pipeline (ours_bhsm), and ours on the
         # avatarizer surface (ours_on_avatar, reference only), against ours and the body-joint avatarizer; 4D-DRESS pooled to 52 sources
         *[(k, f, m, b, wm, "all") for k, f, wm in (("r5_cape", ["r5_cape"], GT_METRICS),
                                                    ("r5_4dd52", ["r5_4dd", "r5_4dd_ext", "r5_4dd_ext2"], GT_METRICS),
                                                    ("r5_wild", ["r5_wild"], WILD_METRICS))
           for m, bs in (("ours_bhsm", ("ours", "econ_avatar_bodyJ")), ("ours_on_avatar", ("ours",)))
           for b in bs],
         # round 6: lighter smoothing with fitted hands (ours_bhsm3, ours_bhsm5) against ours; r6_4dd_ext (16 sources) is the pick set,
         # 4D-DRESS pooled to 52 sources
         *[(k, f, m, "ours", wm, "all") for k, f, wm in (("r6_4dd_ext", ["r6_4dd_ext"], GT_METRICS),
                                                         ("r6_cape", ["r6_cape"], GT_METRICS),
                                                         ("r6_4dd52", ["r6_4dd", "r6_4dd_ext", "r6_4dd_ext2"], GT_METRICS),
                                                         ("r6_wild", ["r6_wild"], WILD_METRICS))
           for m in ("ours_bhsm3", "ours_bhsm5")],
         # round 7: clearance, smoothness and iteration variants against ours of the same folder; 4D-DRESS pooled to 52 sources
         *[("r7_wild40", ["r7_wild40"], m, "ours", WILD_METRICS, "all") for m in ("ours_m3", "ours_m4", "ours_m6", "ours_m8")],
         *[(p + k, [p + f for f in fs], m, "ours", wm, "all")
           for p, ms in (("r7", ("ours_m4", "ours_m6")), ("r7b", ("ours_m3", "ours_m8", "ours_lam03", "ours_lam3", "ours_i40")),
                         ("r7e", ("ours_m4e1", "ours_m6e1")))
           for k, fs, wm in (("_wild", ["_wild"], WILD_METRICS), ("_cape", ["_cape"], GT_METRICS + ["volume"]),
                             ("_4dd52", ["_4dd", "_4dd_ext", "_4dd_ext2"], GT_METRICS + ["volume"]))
           for m in ms],
         *[("r7_wild40b", ["r7_wild40b"], m, "ours", WILD_METRICS, "all") for m in ("ours_lam3", "ours_i40")],
         # round 8: caps split to the input edge length, edge-midpoint collisions, both; against ours of the same folder
         *[(k, f, m, "ours", wm, "all")
           for k, f, wm in (("r8_wild", ["r8_wild"], WILD_METRICS), ("r8_wild40", ["r8_wild40"], WILD_METRICS),
                            ("r8_cape", ["r8_cape"], GT_METRICS + ["volume"]),
                            ("r8_4dd52", ["r8_4dd", "r8_4dd_ext", "r8_4dd_ext2"], GT_METRICS + ["volume"]))
           for m in ("ours_cap", "ours_mid", "ours_cap_mid")],
         # round 9: edge-midpoint contacts also in the global step of the cloth stage; against ours of the same folder
         *[(k, f, m, "ours", wm, "all")
           for k, f, wm in (("r9_wild", ["r9_wild"], WILD_METRICS), ("r9_wild40", ["r9_wild40"], WILD_METRICS),
                            ("r9_cape", ["r9_cape"], GT_METRICS + ["volume"]),
                            ("r9_4dd52", ["r9_4dd", "r9_4dd_ext", "r9_4dd_ext2"], GT_METRICS + ["volume"]))
           for m in ("ours_pmid", "ours_pmid0", "ours_pmid_i30")],
         # round 10: cloth penetration below 1% (M2 = penetration_cloth); against ours of the same folder
         *[(k, f, m, "ours", wm, "all")
           for k, f, wm in (("r10_wild", ["r10_wild"], WILD_METRICS + ["penetration_cloth"]),
                            ("r10_wild40", ["r10_wild40"], WILD_METRICS + ["penetration_cloth"]),
                            ("r10_cape", ["r10_cape"], GT_METRICS + ["volume", "penetration", "penetration_cloth"]),
                            ("r10_4dd52", ["r10_4dd", "r10_4dd_ext", "r10_4dd_ext2"],
                             GT_METRICS + ["volume", "penetration", "penetration_cloth"]),
                            ("r10_identity", ["r10_identity"], ["face_sim"]))
           for m in ("ours_c1", "ours_c2", "ours_c3")],
         # round 12: the cloth stage only where the cloth meets the body; against ours of the same folder
         *[(k, f, m, "ours", wm, "all")
           for k, f, wm in (("r12_wild", ["r12_wild"], WILD_METRICS + ["penetration_cloth"]),
                            ("r12_wild40", ["r12_wild40"], WILD_METRICS + ["penetration_cloth"]),
                            ("r12_cape", ["r12_cape"], GT_METRICS + ["volume", "penetration", "penetration_cloth"]),
                            ("r12_4dd52", ["r12_4dd", "r12_4dd_ext", "r12_4dd_ext2"],
                             GT_METRICS + ["volume", "penetration", "penetration_cloth"]),
                            ("r12_identity", ["r12_identity"], ["face_sim"]))
           for m in ("ours_d1", "ours_d2", "ours_d3")],
         # round 13: c1 x input surface (+ triangle repair), against ours of the same folder
         *[(k, f, m, "ours", wm, "all")
           for k, f, wm in (("r13_wild", ["r13_wild"], WILD_METRICS + ["penetration_cloth"]),
                            ("r13_wild40", ["r13_wild40"], WILD_METRICS + ["penetration_cloth"]),
                            ("r13_cape", ["r13_cape"], GT_METRICS + ["volume", "penetration", "penetration_cloth"]),
                            ("r13_4dd52", ["r13_4dd", "r13_4dd_ext", "r13_4dd_ext2"],
                             GT_METRICS + ["volume", "penetration", "penetration_cloth"]),
                            ("r13_identity", ["r13_identity"], ["face_sim"]))
           for m in ("ours_c1", "ours_e1", "ours_e2", "ours_tri")],
         # round 14: e1 with the head kept as reconstructed, against the new default ours_c1; candidate rows in r14_* folders,
         # the ours_c1 rows of the Round 13 folders (suffix _r13) are the reference
         *[(k, [(f, "_r13") for f in rf] + ["r14_" + f[4:] for f in rf], m, "ours_c1_r13", wm, "all")
           for k, rf, wm in (("r14_wild", ["r13_wild"], WILD_METRICS + ["penetration_cloth"]),
                             ("r14_wild40", ["r13_wild40"], WILD_METRICS + ["penetration_cloth"]),
                             ("r14_cape", ["r13_cape"], GT_METRICS + ["volume", "penetration", "penetration_cloth"]),
                             ("r14_4dd52", ["r13_4dd", "r13_4dd_ext", "r13_4dd_ext2"],
                              GT_METRICS + ["volume", "penetration", "penetration_cloth"]),
                             ("r14_identity", ["r13_identity"], ["face_sim"]))
           for m in ("ours_e1k", "ours_e1kh")],
         # round 16: fitted feet / wider anchored band on ours_e1k; candidate rows in r16_* folders, the ours_e1k rows of the
         # Round 14 folders (suffix _r14) are the reference; then the same candidates against the body-joint avatarizer
         *[(k, [(f, "_r14") for f in rf] + ["r16_" + f[4:] for f in rf], m, "ours_e1k_r14", wm, "all")
           for k, rf, wm in (("r16_wild", ["r14_wild"], WILD_METRICS + ["penetration_cloth"]),
                             ("r16_wild40", ["r14_wild40"], WILD_METRICS + ["penetration_cloth"]),
                             ("r16_cape", ["r14_cape"], GT_METRICS + ["volume", "penetration", "penetration_cloth"]),
                             ("r16_4dd52", ["r14_4dd", "r14_4dd_ext", "r14_4dd_ext2"],
                              GT_METRICS + ["volume", "penetration", "penetration_cloth"]),
                             ("r16_identity", ["r14_identity"], ["face_sim"]))
           for m in ("ours_e1kp", "ours_e1ks", "ours_e1kps")],
         *[(k, f, m, "econ_avatar_bodyJ", GT_METRICS + ["volume"], "all")
           for k, f in (("r16_cape_bj", ["cape", "r16_cape"]),
                        ("r16_4dd52_bj", ["4ddress", "4ddress_ext", "4ddress_ext2", "r16_4dd", "r16_4dd_ext", "r16_4dd_ext2"]))
           for m in ("ours_e1kp", "ours_e1ks", "ours_e1kps")],
         # outside baseline: Make-It-Animatable (mia: its own skeleton; mia_bodyJ: its weights on the fitted-body joints), ours
         # and the body-joint avatarizer from the main folders; 4D-DRESS pooled to 52 sources
         *[(k, f, "ours", b, wm, "all")
           for k, f, wm in (("mia_wild", ["wild", "mia_wild"], WILD_METRICS),
                            ("mia_cape", ["cape", "mia_cape"], GT_METRICS + ["volume"]),
                            ("mia_4dd52", ["4ddress", "4ddress_ext", "4ddress_ext2", "mia_4dd", "mia_4dd_ext", "mia_4dd_ext2"],
                             GT_METRICS + ["volume"]))
           for b in ("mia", "mia_bodyJ")],
         # side studies below were run on the 20-iteration base, so they pair with those frozen rows (results/i20, method ours_i20)
         # faster body refinement (50 steps, normals every 10th) against the default fit, 10 CAPE sources
         ("refine_speed", [("refine_speed/eval_k10_s50", "_k10s50"), ("i20/cape", "_i20")], "ours_k10s50", "ours_i20",
          ["chamfer", "penetration_vtx"], "pose"),
         # coarse-to-fine rasterisation in the body refinement (now the default), and a same-settings
         # rerun of the original fit as the noise floor, 10 CAPE sources
         ("fast_raster", [("fast_raster/eval_fast", "_fast"), ("i20/cape", "_i20")], "ours_fast", "ours_i20", ["chamfer", "p2s", "stretch"], "pose"),
         ("fast_raster", [("fast_raster/eval_rerun", "_rerun"), ("i20/cape", "_i20")], "ours_rerun", "ours_i20", ["chamfer", "p2s", "stretch"], "pose"),
         ("fast_raster", [("fast_raster/eval_fast", "_fast"), ("fast_raster/eval_rerun", "_rerun")], "ours_fast", "ours_rerun",
          ["chamfer", "p2s", "stretch"], "pose")]
METRIC_TEX = {"chamfer": "Chamfer (cm)", "chamfer_joint": "Chamfer near joints (cm)", "penetration_vtx": "Vtx pen. (\\%)",
              "penetration_new": "New pen. (\\%)", "stretch": "Stretch (\\%)", "face_sim": "Face similarity"}


def write_tex(out, path):
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Metric & Ours & Baseline & Diff.\\ [95\\% CI] & $p_S$ \\\\"]
    head = None
    for name, base, metrics in TEX_ROWS:
        for m in metrics:
            c = out.get(name, {}).get(base, {}).get(m)
            if c is None:
                continue
            if (SET_TEX[name], base) != head:
                head = (SET_TEX[name], base)
                lines += ["\\midrule", f"\\multicolumn{{5}}{{l}}{{\\emph{{{SET_TEX[name]} vs.\\ {BASE_TEX[base]}}}}} \\\\"]
            mark = "$^\\dagger$" if not c["significant"] else "" if c["holm"] else "$^\\ddagger$"
            lines.append(f"{METRIC_TEX[m]} & {c['ours']:.3f} & {c['base']:.3f} & "
                         f"{c['diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]{mark} & {c['p_src']:.0e} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def load_identity(path):
    """Frontal face similarity (higher is better) keyed like load(); faces not found are skipped."""
    t = json.load(open(path))
    return {(r["name"], r["method"], r["frame"]): {"face_sim": r["similarity"]} for r in t["rows"]
            if r["yaw"] == 0 and r["similarity"] is not None}


def load(folder, extra=None):
    rows = {}
    for f in ([folder] if isinstance(folder, str) else folder):
        for p in sorted(glob(osp.join(f, "*.json"))):
            t = json.load(open(p))
            for r in t["rows"]:
                rows[(t["name"], r["method"], r["frame"])] = r
    if extra:
        for p in sorted(glob(osp.join(extra, "*.json"))):
            t = json.load(open(p))
            for r in t["rows"]:
                rows[(t["name"], r["method"], r["frame"])] = r
    return rows


def load_extra(results, folders, targets):
    """Rows of several folders keyed like load(), filtered by target kind, with repose_err added."""
    rows, src = {}, {}
    for f in folders:
        f, suf = (f, "") if isinstance(f, str) else f
        for p in sorted(glob(osp.join(results, f, "*.json"))):
            t = json.load(open(p))
            for r in t["rows"]:
                if "yaw" in r:          # face identity rows (eval_wild_identity.py): frontal view, as load_identity
                    if r["yaw"] != 0 or r["similarity"] is None:
                        continue
                    r = {**r, "face_sim": r["similarity"]}
                n = r.get("name", t.get("name"))
                m = r["method"] + suf
                kind = ("source" if r.get("pose_deg", 1) < 1e-6 else
                        "next" if "source" in t and int(r["frame"]) == int(t["source"]) + 1 else "pose")
                if kind == "source" and "chamfer" in r:
                    src[(n, m)] = r["chamfer"]
                if targets == "all" or kind == targets:
                    rows[(n, m, r["frame"])] = dict(r)
    for (n, m, _), r in rows.items():
        if (n, m) in src and "chamfer" in r:
            r["repose_err"] = r["chamfer"] - src[(n, m)]
    return rows


def compare(rows, ours, base, metric, n_boot=5000, seed=0):
    keys = [(s, f) for (s, m, f) in rows if m == ours and (s, base, f) in rows
            and metric in rows[(s, m, f)] and metric in rows[(s, base, f)]]
    if len(keys) < 5:
        return None
    a = np.array([rows[(s, ours, f)][metric] for s, f in keys])
    b = np.array([rows[(s, base, f)][metric] for s, f in keys])
    src = np.array([s for s, _ in keys])
    names = np.unique(src)
    d_src = np.array([(a - b)[src == n].mean() for n in names])
    rng = np.random.default_rng(seed)
    boot = d_src[rng.integers(0, len(names), (n_boot, len(names)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    def p(x):
        return float(wilcoxon(x).pvalue) if np.any(x != 0) else 1.0

    p_src = p(d_src)
    return {"pairs": len(keys), "sources": len(names), "ours": float(a.mean()), "base": float(b.mean()),
            "diff": float((a - b).mean()), "ci": [float(lo), float(hi)], "lower_pct": float(100 * np.mean(a < b)),
            "p_pair": p(a - b), "p_src": p_src, "significant": bool(p_src < 0.05 and (hi < 0 or lo > 0))}


def holm(tests, alpha=0.05):
    """Holm step-down over all tests: how many significant verdicts survive the family-wise correction
    (each test also gets "holm": whether it passes)."""
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p_src"])
    keep = [False] * len(tests)
    for k, i in enumerate(order):
        if tests[i]["p_src"] > alpha / (len(tests) - k):
            break
        keep[i] = True
    for t, k in zip(tests, keep):
        t["holm"] = k
    sig = [i for i, t in enumerate(tests) if t["significant"]]
    return {"tests": len(tests), "significant": len(sig), "survive": sum(keep[i] for i in sig)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--ours", default="ours")
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()
    out, lines = {}, []
    for name, (folder, metrics, bases) in SETS.items():
        folders = [osp.join(a.results, f) for f in ([folder] if isinstance(folder, str) else folder)]
        rows = load(folders, osp.join(a.results, LHM[name]) if name in LHM else None)
        if not rows:
            continue
        out[name] = {}
        for base in bases:
            for metric in metrics:
                c = compare(rows, a.ours, base, metric)
                if c is None:
                    continue
                out[name].setdefault(base, {})[metric] = c
                verdict = ("lower" if c["diff"] < 0 else "higher") if c["significant"] else "tie"
                lines.append(f"| {name} | {base} | {metric} | {c['ours']:.3f} | {c['base']:.3f} | "
                             f"{c['diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {c['lower_pct']:.0f} | "
                             f"{c['p_src']:.1e} | {c['p_pair']:.1e} | {verdict} |")
    ident = osp.join(a.results, "wild_identity.json")
    if osp.exists(ident):
        rows = load_identity(ident)
        out["identity"] = {}
        for base in ID_BASES:
            c = compare(rows, a.ours, base, "face_sim")
            if c is None:
                continue
            out["identity"][base] = {"face_sim": c}
            verdict = ("lower" if c["diff"] < 0 else "higher") if c["significant"] else "tie"
            lines.append(f"| identity | {base} | face_sim | {c['ours']:.3f} | {c['base']:.3f} | "
                         f"{c['diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {c['lower_pct']:.0f} | "
                         f"{c['p_src']:.1e} | {c['p_pair']:.1e} | {verdict} |")
    extra, xlines = [], []
    for key, folders, m, base, metrics, targets in EXTRA:
        rows = load_extra(a.results, folders, targets)
        for metric in metrics:
            c = compare(rows, m, base, metric)
            if c is None:
                continue
            extra.append({"set": key, "method": m, "base": base, "metric": metric, "targets": targets, **c})
            verdict = ("lower" if c["diff"] < 0 else "higher") if c["significant"] else "tie"
            xlines.append(f"| {key} ({targets}) | {m} | {base} | {metric} | {c['ours']:.3f} | {c['base']:.3f} | "
                          f"{c['diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {c['lower_pct']:.0f} | "
                          f"{c['sources']} | {c['p_src']:.1e} | {verdict} |")
    # two families: the main comparisons (stats.md) and the decomposition and variant tests (this file)
    hm = {"main": holm([c for s in out.values() for b in s.values() for c in b.values()]), "extra": holm(extra)}
    for k, where in (("main", "stats.md"), ("extra", "this file")):
        xlines.append(f"\nHolm correction over the {hm[k]['tests']} tests of {where}: "
                      f"{hm[k]['survive']} of {hm[k]['significant']} significant verdicts survive.")
    with open(osp.join(a.out, "stats.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"ours": a.ours, "sets": out, "extra": extra, "holm": hm}, f, indent=1)
    xhead = ["| Set (targets) | Method | Baseline | Metric | Method | Baseline | Diff [95% CI] | Lower (% pairs) | Sources | p (sources) | Verdict |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    with open(osp.join(a.out, "stats_extra.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(xhead + xlines) + "\n")
    write_tex(out, osp.join(a.out, "stats.tex"))
    head = ["Sets: `4ddress` = the first 16 4D-DRESS takes (the set fixed first), `4ddress_all` = all 52 takes (16 + 36 added later); the report quotes `4ddress_all`.", "",
            "| Set | Baseline | Metric | Ours | Baseline | Diff [95% CI] | Lower (% pairs) | p (sources) | p (pairs) | Verdict |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    with open(osp.join(a.out, "stats.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(head + lines) + "\n")
    print("\n".join(head + lines))


if __name__ == "__main__":
    main()
