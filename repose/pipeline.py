"""Re-posing a clothed mesh fitted with SMPL-X: one entry point, ablatable parts."""
import hashlib
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import scipy.sparse as sp

from .body import relative_transforms
from .calib import offset_cal
from . import fast as _fast
from .face import face_shift, face_weight, limit_stretch
from .deform import anchor_blend, anchor_frame, anchored_normal, dqs, lbs, resolve_penetration
from .geometry import (as_np, closest_on_mesh, humphrey_smooth, signed_distance, subdivide, uniform_laplacian,
                       vertex_normals, view_visible)
from .physics import Cloth, solve
from . import certify as _certify                 # R27A
from .repair import repair
from .skinning import HANDS, PARTS_FEET, find_held, hold_weights, replace_hands, replace_parts, skin


@dataclass
class Config:
    weights: str = "ours"        # knn | nearest | ours | abd
    contact: bool = True         # contact-aware gating and bridge cutting (ours only)
    blend: str = "lbs"           # skinning path away from the body: lbs | dqs
    anchor: bool = True          # body-anchored transport near the body
    refine: bool = True          # penetration-aware refinement
    canon: bool = False          # far path through the canonical pose with the body's pose correctives
    tau_d: float = 0.05          # gating distance (m)
    tau_n: float = 0.5           # gating normal agreement (cosine)
    sigma: float = 0.03          # anchored-path falloff (m)
    lam: float = 1.0             # refinement smoothness
    delta_c: float = 0.02        # contact ambiguity margin (m)
    keep_source: bool = True     # refinement keeps penetration already in the reconstruction
    clear_head: bool = False     # with keep_source=False, still keep it on the head (face, hair)
    max_edge: float = 0.02       # input subdivided to this edge length (m), 0: off
    smooth_input: int = 0        # Humphrey smoothing iterations on the input mesh (ECON's avatarizer uses 10)
    body_hands: bool = False     # replace the reconstructed hands with the fitted body's (as ECON's avatarizer)
    body_feet: bool = False      # the same for the feet, cut at the ankle plane
    refine_iters: int = 20       # refinement re-linearisations
    rigid_hold: bool = False     # bind objects held in a hand rigidly to that hand
    hold_rings: int = 3          # rings over which a held object blends into its surroundings
    phys: bool = False           # quasi-static cloth solve (projective dynamics) after refinement
    phys_iters: int = 15         # local-global iterations
    phys_bend: float = 2.0       # bending stiffness (0: no bending term)
    phys_near: float = 3e3       # attachment stiffness on the body (far from it: g / sag)
    phys_collide: bool = True    # body collision constraints
    phys_margin: float = 0.002   # smallest signed distance to the body the solve enforces (m)
    phys_gated: bool = True      # attachment stiffness follows the anchoring weight (else uniform, stiff)
    phys_temporal: float = 0.0   # inertia toward the previous frame's cloth offset, in units of phys_near (0: off)
    phys_temporal_skin: bool = False  # measure that offset from the skinned surface before refinement (else after it)
    phys_temporal_anchor: bool = False  # near the body, carry the previous cloth in the body-anchored frame (needs anchor)
    phys_temporal_anchor_floor: float = 0.0  # lower bound on that weight away from the body (1 = carry all of it)
    phys_temporal_near: float = 0.0  # extra inertia, in units of phys_near, scaled by the anchoring weight (0: off)
    refine_eps: float = 0.002    # clearance the refinement leaves to the target body (m); the cloth stage uses phys_margin
    cap_edge: float = 0.0        # caps of cut contacts split to this edge length (m) before they are laid on the body, 0: off
    phys_mid: bool = False       # the cloth stage also keeps edge midpoints outside the body
    phys_contact: float = 0.0    # weight of the contacts in the cloth stage's global step (0: contacts only as projections)
    phys_mid_floor: float = 1.0  # edge midpoints stay at least min(endpoint clearance, this) outside the body (m; >= 1: off)
    phys_local: float = 0.0      # > 0: away from the body keep the default cloth solve; this solve only within this
                                 # distance of the body, blended into the default over the next phys_local (m; 0: off)
    phys_tri: bool = False       # after the cloth solve, lift face interiors that dip into the body (local tilt-preserving patch solve)
    phys_tri_lam: float = 30.0   # weight of the face-tilt term against the displacement term in the repair
    phys_tri_stretch: float = 300.0  # weight of the edge-extension term in the repair
    phys_tri_rings: int = 2      # rings of the repair patch (the outermost ring is pinned)
    smooth_keep_head: bool = False  # smooth_input leaves the head (nearest body vertex skinned to the head) as reconstructed
    phys_face: bool = False      # after the cloth solve, translate the front facial patch along the carried camera direction (smallest t <= phys_face_t)
    phys_face_t: float = 0.003   # largest shift (m)
    phys_face_cam: tuple = (0.0, 0.0, -1.0)  # direction from the source surface to the camera, in the source frame (ECON body frame: camera at -z)
    clear_head_back: bool = False   # with clear_head, keep the source penetration only on the face side of the head
    collide_exterior: bool = False  # refinement and cloth stage collide with the outer surface of the target body only
                                    # (faces buried where the body intersects itself are left out)
    avatar_parts: tuple = ()        # joints whose regions take the avatarizer's source surface where it is within
                                    # avatar_reach of ECON's (needs repose(..., avatar=(Va, Fa))); (): off
    avatar_reach: float = 0.02      # beyond this distance ECON's surface is kept (loose cloth) (m)
    face_stretch: bool = False      # after the cloth solve, limit the visible face's in-image stretch to [0.9, 1.1] (moves <= face_stretch_cap)
    face_stretch_cap: float = 0.002 # largest in-image move of a facial vertex (m)
    sleeve_keep: float = 0.0        # body_hands: the taper onto the wrist keeps the sleeve's offset from the forearm, up to this (m); 0: off
    avatar_prov: bool = False       # the avatarizer's source surface (within avatar_reach) replaces only surface that ECON filled in
                                    # rather than measured (not seen from the front or back view, or |n_z| <= 0.5), within
                                    # avatar_prov_near of the body (needs repose(..., avatar=(Va, Fa)))
    avatar_prov_near: float = 0.02  # largest distance to the source body of a replaced vertex (m)
    phys_slip: float = 0.0          # cloth stage: the attachment near the body slides tangentially up to this (m); 0: off
    inpaint_order: int = 1          # weight inpainting: 1 harmonic, 2 biharmonic (smooth at the confident boundary)
    # R26B
    offset_cal: bool = False        # shift loosely anchored vertices along the target body normal by the offset table
                                    # fitted on 4D-DRESS DEV people (repose/data/offset_cal.json), before refinement

    # R26C
    anchor_rule: str = "rot"        # anchored path: rot (offset rotated by the corrected blended rotation) | normal (a_t + h n_t)
    diag: bool = False              # fill info["diag"] with refinement and cloth-solve diagnostics (outputs unchanged)
    # R26A
    contact_rule: str = "r19"       # bridge test with contact: r19 (1-ring strip) | r26 (supported bridge, same-side caps,
                                    # non-negative conductances) | parts (body-part contact after Mueller et al. 2021)
    contact_veto: bool = True       # with contact: ambiguous vertices withhold their attachment (unknown in the inpainting)
    contact_cut: bool = True        # with contact: cut false bridges and cap them per group
    tau_near: float = 0.03          # r26: a cut face lies within this of the body surfaces of both groups at every corner (m)

    # R26E
    fast: bool = False              # per-frame stages (refinement, cloth solve) on the GPU (repose.fast); output unchanged
                                    # to float32 precision, falls back to the CPU code when diag is set
    # R27A
    phys_cert: str = ""             # certified-clearance solve (repose.certify): "" off | solve (replaces the cloth solve)
                                    # | polish (started from the cloth solve's output); fills info["cert"]
    phys_cert_iters: int = 60       # its iteration budget
    # R28D
    body_proxy: bool = False        # the given bodies are the anatomical skeleton; every surface role uses their surface pushed
                                    # out along the normals by repose(..., proxy_h=h), h >= 0 per body vertex (m)

    def name(self):
        return "_".join(f"{k}={v}" for k, v in asdict(self).items())


HEAD_JOINTS = [15, 22, 23, 24]                    # SMPL-X head, jaw, eyes

PRESETS = {
    "lbs_knn":     Config("knn", False, "lbs", False, False),
    "dqs_knn":     Config("knn", False, "dqs", False, False),
    "lbs_nearest": Config("nearest", False, "lbs", False, False),
    "lbs_inpaint": Config("ours", False, "lbs", False, False),
    "dqs_inpaint": Config("ours", False, "dqs", False, False),
    "anchor":      Config("ours", False, "lbs", True, False),
    "anchor_ref":  Config("ours", False, "lbs", True, True),
    "full":        Config("ours", True, "lbs", True, True),
    "full_clear":  Config("ours", True, "lbs", True, True, keep_source=False),
    "full_dqs":    Config("ours", True, "dqs", True, True),
    "full_rigid":  Config("ours", True, "lbs", True, True, rigid_hold=True),
    "full_phys":   Config("ours", True, "lbs", True, True, phys=True),
    "full_phys_clear": Config("ours", True, "lbs", True, True, keep_source=False, phys=True),
    "full_clear_head": Config("ours", True, "lbs", True, True, keep_source=False, clear_head=True),
    "ours":        Config("ours", True, "lbs", True, True, keep_source=False, clear_head=True, phys=True),
}
_P = PRESETS["full_phys_clear"]
PRESETS.update({                                  # ablations of the cloth stage (all on full_phys_clear)
    "abl_nocollide": replace(_P, phys_collide=False),
    "abl_nobend":    replace(_P, phys_bend=0.0),
    "abl_nogate":    replace(_P, phys_gated=False),
    "abl_it5":       replace(_P, phys_iters=5),
    "abl_it40":      replace(_P, phys_iters=40),
    "ours_t01":      replace(PRESETS["ours"], phys_temporal=0.1),
    "ours_t1":       replace(PRESETS["ours"], phys_temporal=1.0),
    "ours_s3":       replace(PRESETS["ours"], phys_temporal=3.0, phys_temporal_skin=True),
    "ours_s10":      replace(PRESETS["ours"], phys_temporal=10.0, phys_temporal_skin=True),
    "ours_s5":       replace(PRESETS["ours"], phys_temporal=5.0, phys_temporal_skin=True),
    "ours_s3_it8":   replace(PRESETS["ours"], phys_temporal=3.0, phys_temporal_skin=True, phys_iters=8),
    "ours_canon":    replace(PRESETS["ours"], canon=True),
    "ours_sm":       replace(PRESETS["ours"], smooth_input=10),
    "ours_bh":       replace(PRESETS["ours"], body_hands=True),
    "ours_bhsm":     replace(PRESETS["ours"], body_hands=True, smooth_input=10),   # the avatarizer's input processing
    "ours_bhsm3":    replace(PRESETS["ours"], body_hands=True, smooth_input=3),
    "ours_bhsm5":    replace(PRESETS["ours"], body_hands=True, smooth_input=5),
    "ours_ab3":      replace(PRESETS["ours"], phys_temporal=3.0, phys_temporal_anchor=True),
    "ours_ab10":     replace(PRESETS["ours"], phys_temporal=10.0, phys_temporal_anchor=True),
    "ours_ab3_f5":   replace(PRESETS["ours"], phys_temporal=3.0, phys_temporal_anchor=True, phys_temporal_anchor_floor=0.5),
    "ours_ab10_f5":  replace(PRESETS["ours"], phys_temporal=10.0, phys_temporal_anchor=True, phys_temporal_anchor_floor=0.5),
    "ours_ab3_f5_n10": replace(PRESETS["ours"], phys_temporal=3.0, phys_temporal_anchor=True,
                               phys_temporal_anchor_floor=0.5, phys_temporal_near=7.0),
    "ours_ab3_f5_n30": replace(PRESETS["ours"], phys_temporal=3.0, phys_temporal_anchor=True,
                               phys_temporal_anchor_floor=0.5, phys_temporal_near=27.0),
})


def _clear(cfg, m, **kw):
    """Same preset with m metres of clearance to the body in the refinement and the cloth stage."""
    return replace(cfg, refine_eps=m, phys_margin=m, **kw)


_A = PRESETS["ours_ab3_f5"]
PRESETS.update({                                  # round 7: area penetration (all off by default)
    "ours_m3":     _clear(PRESETS["ours"], 0.003),
    "ours_m4":     _clear(PRESETS["ours"], 0.004),
    "ours_m6":     _clear(PRESETS["ours"], 0.006),
    "ours_m8":     _clear(PRESETS["ours"], 0.008),
    "ours_m4e1":   _clear(PRESETS["ours"], 0.004, max_edge=0.01),
    "ours_m6e1":   _clear(PRESETS["ours"], 0.006, max_edge=0.01),
    "ours_lam03":  replace(PRESETS["ours"], lam=0.3),
    "ours_lam3":   replace(PRESETS["ours"], lam=3.0),
    "ours_i40":    replace(PRESETS["ours"], refine_iters=40),
    "ours_ab3_f5_m4": _clear(_A, 0.004),
    "ours_ab3_f5_m6": _clear(_A, 0.006),
})
PRESETS.update({                                  # round 8: caps and dips between vertices (all off by default)
    "ours_cap":     replace(PRESETS["ours"], cap_edge=0.02),
    "ours_mid":     replace(PRESETS["ours"], phys_mid=True),
    "ours_cap_mid": replace(PRESETS["ours"], cap_edge=0.02, phys_mid=True),
})
_M = replace(PRESETS["ours"], phys_mid=True, phys_contact=1e6)
PRESETS.update({                                  # round 9: midpoint contacts in the global step (all off by default)
    "ours_pmid":     _M,
    "ours_pmid0":    replace(_M, phys_mid_floor=0.0),
    "ours_pmid_i30": replace(_M, phys_iters=30),
})
# Round 7 adopted 40 refinement iterations for the single-image default. The presets above keep the
# 20-iteration base they were evaluated against; it stays available as ours_i20.
PRESETS["ours_i20"] = PRESETS["ours"]
PRESETS["ours"] = PRESETS["ours_i40"]
_C = replace(PRESETS["ours"], phys_mid=True, phys_contact=1e6, phys_iters=30)
PRESETS.update({                                  # round 10: cloth penetration below 1% (all off by default)
    "ours_c1": _C,
    "ours_c2": replace(_C, phys_mid_floor=0.0),
    "ours_c3": replace(_C, clear_head=False),
})
PRESETS.update({                                  # round 12: the cloth stage only where the cloth meets the body (all off by default)
    "ours_d1": replace(PRESETS["ours"], phys_mid=True),
    "ours_d2": replace(PRESETS["ours"], phys_mid=True, phys_contact=1e6, phys_local=0.01),
    "ours_d3": replace(_C, phys_local=0.01),
})
PRESETS.update({                                  # round 13: the input surface (Humphrey smoothing 3, body hands) x c1, on 40 iterations
    "ours_e1": replace(_C, body_hands=True, smooth_input=3),
    "ours_e2": replace(PRESETS["ours"], body_hands=True, smooth_input=3),
})
PRESETS.update({                                  # round 13: repair of triangle interiors (off by default)
    "ours_tri":    replace(PRESETS["ours"], phys_tri=True),
})
PRESETS.update({                                  # round 14: e1 with the head left as reconstructed by the input smoothing (off by default)
    "ours_e1k":  replace(PRESETS["ours_e1"], smooth_keep_head=True),
    "ours_e1kh": replace(_C, smooth_input=3, smooth_keep_head=True),
})
PRESETS.update({                                  # round 15: ours_e1k plus the triangle-interior repair (off by default)
    "ours_e1kt": replace(PRESETS["ours_e1k"], phys_tri=True),
})
PRESETS.update({                                  # round 15b: ours_e1k plus the coherent translation of the facial patch (off by default)
    "ours_e1kf": replace(PRESETS["ours_e1k"], phys_face=True),
})
PRESETS.update({                                  # round 16: fitted feet and a wider anchored band on ours_e1k (off by default)
    "ours_e1kp":  replace(PRESETS["ours_e1k"], body_feet=True),
    "ours_e1ks":  replace(PRESETS["ours_e1k"], sigma=0.05),
    "ours_e1kps": replace(PRESETS["ours_e1k"], body_feet=True, sigma=0.05),
})
# Round 13 adopted ours_c1 (midpoint contacts, 30 cloth iterations) as the default; the previous default stays available as ours_i40.
PRESETS["ours"] = PRESETS["ours_c1"]
# Round 14 adopted ours_e1k (c1 with body hands and input smoothing 3, the head kept as reconstructed) as the default; ours_c1 stays available.
PRESETS["ours"] = PRESETS["ours_e1k"]
_E = PRESETS["ours_e1k"]
PRESETS.update({                                  # round 17: leave-one-out ablation of the default (evaluation only)
    "loo_knn":     replace(_E, weights="knn"),    # kNN weights: no gating, inpainting or contact cut
    "loo_contact": replace(_E, contact=False),
    "loo_anchor":  replace(_E, anchor=False),
    "loo_refine":  replace(_E, refine=False),
    "loo_clear":   replace(_E, keep_source=True),
    "loo_cloth":   replace(_E, phys=False),
    "loo_mid":     replace(_E, phys_mid=False, phys_contact=0.0, phys_iters=15),
    "loo_i20":     replace(_E, refine_iters=20),
    "loo_hands":   replace(_E, body_hands=False),
    "loo_smooth":  replace(_E, smooth_input=0),
})
PRESETS.update({                                  # round 18: collisions with the outer surface of the target body (off by default)
    "ours_e1kx": replace(_E, collide_exterior=True),
    "ours_e1kxb": replace(_E, collide_exterior=True, clear_head_back=True),
    "ours_e1kb": replace(_E, clear_head_back=True),
})
# Round 19 candidates on ours_e1k. They are kept out of PRESETS, so runs over every preset are unchanged; the
# avatar_parts rows also need the avatarizer's source surface, which the evaluation scripts do not pass yet.
TORSO_THIGHS = (0, 1, 2, 3, 6, 9, 13, 14)                 # pelvis, spine, collars, thighs
LIMBS = (4, 5, 16, 17, 18, 19)                             # shins, upper arms, forearms
PRESETS_R19 = {
    "ours_r19_thigh":  replace(_E, avatar_parts=TORSO_THIGHS),
    "ours_r19_avb":    replace(_E, avatar_parts=TORSO_THIGHS + LIMBS),
    "ours_r19_sleeve": replace(_E, sleeve_keep=0.004),
    "ours_r19_face":   replace(_E, face_stretch=True),
    "ours_r19_g1": replace(_E, smooth_input=5),
    "ours_r19_g2": replace(_E, smooth_input=10),
    "ours_r19_g3": _clear(_E, 0.001),
    "ours_r19_g4": replace(_E, sigma=0.02),
    "ours_r19_g5": replace(_E, phys_near=1e4),
    "ours_r19_g6": replace(_E, phys_bend=0.5),
    "ours_r19_g7": replace(_E, lam=0.5),
    "ours_r19_g8": replace(_E, refine_iters=60),
}
# Round 20 candidates on ours_e1k, also kept out of PRESETS: the avatarizer surface within a shorter reach or on fewer
# regions (Round 19 lowered CAPE Chamfer but raised 4DD P2S), and single-parameter steps around the default.
HIPS = (1, 2)                                              # thighs
TORSO = (0, 3, 6, 9, 13, 14)                               # pelvis, spine, collars
PRESETS_R20 = {
    "ours_r20_th_r10": replace(_E, avatar_parts=TORSO_THIGHS, avatar_reach=0.01),
    "ours_r20_th_r05": replace(_E, avatar_parts=TORSO_THIGHS, avatar_reach=0.005),
    "ours_r20_av_r10": replace(_E, avatar_parts=TORSO_THIGHS + LIMBS, avatar_reach=0.01),
    "ours_r20_av_r05": replace(_E, avatar_parts=TORSO_THIGHS + LIMBS, avatar_reach=0.005),
    "ours_r20_hip_r20": replace(_E, avatar_parts=HIPS),
    "ours_r20_hip_r10": replace(_E, avatar_parts=HIPS, avatar_reach=0.01),
    "ours_r20_tor_r10": replace(_E, avatar_parts=TORSO, avatar_reach=0.01),
    "ours_r20_s025": replace(_E, sigma=0.025),
    "ours_r20_s035": replace(_E, sigma=0.035),
    "ours_r20_td04": replace(_E, tau_d=0.04),
    "ours_r20_td06": replace(_E, tau_d=0.06),
    "ours_r20_re1": replace(_E, refine_eps=0.001),
    "ours_r20_re3": replace(_E, refine_eps=0.003),
    "ours_r20_dc1": replace(_E, delta_c=0.01),
    "ours_r20_th_r10_s02": replace(_E, avatar_parts=TORSO_THIGHS, avatar_reach=0.01, sigma=0.02),
    "ours_r20_av_r10_s02": replace(_E, avatar_parts=TORSO_THIGHS + LIMBS, avatar_reach=0.01, sigma=0.02),
}
# Round 21 candidates: Round 20's avatarizer regions and reaches combined with its single-parameter steps.
PRESETS_R21 = {
    "ours_r21_th_r05_s025": replace(_E, avatar_parts=TORSO_THIGHS, avatar_reach=0.005, sigma=0.025),
    "ours_r21_th_r10_s025": replace(_E, avatar_parts=TORSO_THIGHS, avatar_reach=0.01, sigma=0.025),
    "ours_r21_av_r05_s025": replace(_E, avatar_parts=TORSO_THIGHS + LIMBS, avatar_reach=0.005, sigma=0.025),
    "ours_r21_av_r10_s025": replace(_E, avatar_parts=TORSO_THIGHS + LIMBS, avatar_reach=0.01, sigma=0.025),
    "ours_r21_hip_r10_s025": replace(_E, avatar_parts=HIPS, avatar_reach=0.01, sigma=0.025),
    "ours_r21_hip_r20_s025": replace(_E, avatar_parts=HIPS, sigma=0.025),
    "ours_r21_tor_r10_s025": replace(_E, avatar_parts=TORSO, avatar_reach=0.01, sigma=0.025),
    "ours_r21_th_r10_re3": replace(_E, avatar_parts=TORSO_THIGHS, avatar_reach=0.01, refine_eps=0.003),
    "ours_r21_th_r05_re3": replace(_E, avatar_parts=TORSO_THIGHS, avatar_reach=0.005, refine_eps=0.003),
    "ours_r21_th_r10_td06": replace(_E, avatar_parts=TORSO_THIGHS, avatar_reach=0.01, tau_d=0.06),
    "ours_r21_s025_re3": replace(_E, sigma=0.025, refine_eps=0.003),
    "ours_r21_s025_td06": replace(_E, sigma=0.025, tau_d=0.06),
}
# Round 22 candidates on ours_e1k, kept out of PRESETS: the avatarizer surface only where ECON filled the surface in,
# tangential slip of the cloth attachment, biharmonic weight inpainting.
PRESETS_R22 = {
    "ours_r22_prov": replace(_E, avatar_prov=True),
    "ours_r22_slip": replace(_E, phys_slip=0.01),
    "ours_r22_bih": replace(_E, inpaint_order=2),
    "ours_r22_prov_slip": replace(_E, avatar_prov=True, phys_slip=0.01),
    "ours_r22_cal": replace(_E, offset_cal=True),
}
# R26C: transport rule candidates (off by default). normal: the anchored path is a_t + h n_t; lbs: skinning only.
PRESETS_R26C = {
    "ours_r26c_normal": replace(_E, anchor_rule="normal"),
    "ours_r26c_lbs": replace(_E, anchor=False),
}


def filled_mask(X, F, V_body, F_body, near=0.02):
    """1 on vertices of ECON's surface that no normal map measured (not seen from the front or back view,
    or facing sideways, |n_z| <= 0.5) and that lie within ``near`` of the body; 0 elsewhere."""
    measured = view_visible(X, F) & (np.abs(vertex_normals(X, F)[:, 2]) > 0.5)
    return (~measured & (closest_on_mesh(X, V_body, F_body)[0] < near)).astype(np.float64)


def head_mask(X, F, V_body, W_body, rings=3):
    """1 on vertices whose nearest body vertex is skinned (argmax) to the head joints, falling off to 0
    over ``rings`` rings of the mesh (neighbour averages), so a change masked by it leaves no step."""
    from scipy.spatial import cKDTree
    h = np.isin(as_np(W_body).argmax(1), HEAD_JOINTS)[cKDTree(as_np(V_body)).query(as_np(X))[1]].astype(np.float64)
    L, _ = uniform_laplacian(len(X), F)
    A = sp.diags(1.0 / L.diagonal().clip(1)) @ (sp.diags(L.diagonal()) - L)
    m = h.copy()
    for _ in range(rings):
        m = np.maximum(m, A @ m)
    return np.clip(m, 0.0, 1.0)

# R26A: contact decision rules on ours_e1k (off by default). The 2x2 rows (veto x cut) share the r26 operator, so they
# differ in one factor each; abd is the published weight transfer of Abdrashitov et al. 2023 (no contact handling).
_R26 = replace(_E, contact_rule="r26")
PRESETS_R26A = {
    "ours_r26a_none": replace(_R26, contact_veto=False, contact_cut=False),
    "ours_r26a_veto": replace(_R26, contact_cut=False),
    "ours_r26a_cut": replace(_R26, contact_veto=False),
    "ours_r26a_full": _R26,
    "ours_r26a_parts": replace(_E, contact_rule="parts", contact_veto=False),
    "ours_r26a_abd": replace(_E, weights="abd", contact=False),
    "ours_r26a_veto19": replace(_E, contact_cut=False),       # the old rule with one part only
    "ours_r26a_cut19": replace(_E, contact_veto=False),
}
PRESETS_R26E = {"ours_e1k_fast": replace(_E, fast=True)}      # R26E: the default on the GPU (output unchanged)
# R27A: certified-clearance cloth stage on ours_e1k (off by default): the certified solve instead of the cloth solve, or after it.
PRESETS_R27A = {
    "ours_r27_cert": replace(_E, phys_cert="solve"),
    "ours_r27_certp": replace(_E, phys_cert="polish"),
    "ours_r27_certf": replace(_E, phys_cert="polish", phys_cert_iters=0),   # cloth stage, then phase I + certificate only
}
# R27B: contact topology as a minimum s-t cut on ours_e1k (repose/contact_cut.py, off by default), with the five
# kinematic groups or nine parts (upper/lower limb segments, for contacts within a limb).
PRESETS_R27B = {
    "ours_r27_cut": replace(_E, contact_rule="mincut"),
    "ours_r27_cut9": replace(_E, contact_rule="mincut9"),
}
# R28B: the same cut with rest-geodesic evidence, 5 / 10 cm proximity and band removal (contact_cut.RULES).
PRESETS_R28B = {f"ours_r28_{k[7:]}": replace(_E, contact_rule=k)
                for k in ("mincut_geo", "mincut_geob", "mincut_geo20", "mincut_geo20w")}
# R28D: decoupled body (off by default). The anatomical body keeps its joints, transforms and pose correctives (skeleton);
# a clothing proxy layer P = V + h N on its surface takes the surface roles (weights, anchoring, clearance, collisions).
PRESETS_R28D = {"ours_r28_proxy": replace(_E, body_proxy=True)}


def proxy_layer(V, faces, S_V, S_F, gap=0.0, h_max=0.10):
    """Non-negative normal offset per body vertex that grows the body to the enclosing surface S, less ``gap``."""
    return np.clip(-signed_distance(as_np(V), as_np(S_V), S_F)[0] - gap, 0.0, h_max)


def proxy_body(body, h):
    """The body with its surface pushed out by h along the vertex normals; skeleton unchanged."""
    import torch
    V = as_np(body.verts)
    P = V + np.asarray(h, np.float64)[:, None] * vertex_normals(V, body.faces)
    return replace(body, verts=torch.as_tensor(P, dtype=body.verts.dtype) if torch.is_tensor(body.verts) else P)


_SOURCE_FIELDS = ("avatar_parts", "avatar_reach", "avatar_prov", "avatar_prov_near", "inpaint_order", "weights", "contact", "tau_d", "tau_n", "delta_c", "cap_edge",
                  "max_edge", "smooth_input", "smooth_keep_head", "body_hands", "sleeve_keep", "body_feet")
_SOURCE_FIELDS += ("contact_rule", "contact_veto", "contact_cut", "tau_near")   # R26A
_SOURCE = {}


def _digest(*arrays):
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        h.update(np.ascontiguousarray(as_np(a)).tobytes())
    return h.digest()


def _source_stage(X, F, body_src, W_body, cfg: Config, avatar=None):
    """Input surface and skinning weights: everything before the cloth stage that does not depend on the
    target pose. Kept for the next frames of the same subject (``margin`` is filled in when first needed)."""
    key = (tuple(getattr(cfg, k) for k in _SOURCE_FIELDS),
           _digest(X, F, W_body, body_src.verts, body_src.joints, body_src.G, body_src.faces,
                   *(avatar if avatar is not None and (cfg.avatar_parts or cfg.avatar_prov) else ())))
    if key not in _SOURCE:
        if len(_SOURCE) >= 4:
            _SOURCE.pop(next(iter(_SOURCE)))
        if cfg.avatar_parts or cfg.avatar_prov:
            if avatar is None:
                raise ValueError("avatar_parts / avatar_prov need the avatarizer's source surface (avatar=(Va, Fa))")
            from .econ_io import avatar_surface
            mask = filled_mask(X, F, as_np(body_src.verts), body_src.faces, cfg.avatar_prov_near) if cfg.avatar_prov else None
            X, _ = avatar_surface(X, F, *avatar, body_src, W_body, cfg.avatar_parts, reach=cfg.avatar_reach, mask=mask)
        if cfg.smooth_input:
            Xs = humphrey_smooth(X, F, cfg.smooth_input)
            w = 1.0 - head_mask(X, F, body_src.verts, W_body) if cfg.smooth_keep_head else 1.0
            X = X + np.reshape(w, (-1, 1)) * (Xs - X)
        if cfg.body_hands:
            X, F = replace_hands(X, F, body_src.verts, body_src.faces, W_body, body_src.joints, sleeve=cfg.sleeve_keep)
        if cfg.body_feet:
            X, F = replace_parts(X, F, body_src.verts, body_src.faces, W_body, body_src.joints, PARTS_FEET)
        if cfg.max_edge:
            X, F, _ = subdivide(X, F, cfg.max_edge)
        X, F, W, info = skin(X, F, body_src, W_body, method=cfg.weights, tau_d=cfg.tau_d,
                             tau_n=cfg.tau_n, contact=cfg.contact, delta_c=cfg.delta_c, cap_edge=cfg.cap_edge,
                             order=cfg.inpaint_order, rule=cfg.contact_rule, veto=cfg.contact_veto,
                             cut=cfg.contact_cut, tau_near=cfg.tau_near)
        _SOURCE[key] = {"X": X, "F": F, "W": W, "info": info, "margin": None}
    return _SOURCE[key]


def _prepare(X, F, body_src, body_tgt, W_body, cfg: Config, avatar=None):
    """Skinning, anchoring and refinement: everything before the cloth solve."""
    X = as_np(X)
    W_body = as_np(W_body)
    src = _source_stage(X, F, body_src, W_body, cfg, avatar)
    X, F, W, info = src["X"], src["F"], src["W"], dict(src["info"])
    R = as_np(relative_transforms(body_src, body_tgt))
    beta = None
    if cfg.rigid_hold and "dist" in info:
        held = find_held(X, F, info, body_src.verts, W_body)
        if held:
            W, beta = hold_weights(W, F, held, cfg.hold_rings)
    if cfg.canon:
        Y = canonical(X, W, info, body_src, body_tgt)
    else:
        Y = lbs(X, W, R) if cfg.blend == "lbs" else dqs(X, W, R)
    Y_hold = Y

    if cfg.anchor:
        if "fid" not in info:
            d, fid, bary, _ = closest_on_mesh(X, body_src.verts, body_src.faces)
            info.update(dist=d, fid=fid, bary=bary)
        p_s, p_t, Q = anchor_frame(info, body_src, body_tgt, W_body, R)
        Ya = p_t + np.einsum("nab,nb->na", Q, X - p_s)
        if cfg.anchor_rule == "normal":
            Ya = anchored_normal(X, info, body_src, body_tgt, W_body, R)
        info.update(anchor_p=p_t, anchor_Q=Q)
        a = anchor_blend(X, F, info["dist"], sigma=cfg.sigma)
        if beta is not None:
            a = a * (1 - beta)
        Y = a[:, None] * Ya + (1 - a[:, None]) * Y
        info["alpha"] = a

    margin = None
    if cfg.refine or cfg.phys:
        if src["margin"] is None:
            src["margin"] = signed_distance(X, body_src.verts, body_src.faces)[0]
        margin = src["margin"]
        if not cfg.keep_source:
            head = np.isin(W.argmax(1), HEAD_JOINTS) if cfg.clear_head else np.zeros(len(X), bool)
            if cfg.clear_head_back:                 # the face side of the head frame is +z
                G = as_np(body_src.G)[15]
                head &= (X - G[:3, 3]) @ G[:3, 2] > 0
            margin = np.where(head, margin, np.inf)
    info["skinned"] = Y
    if cfg.diag:
        info["diag"] = {"margin": margin}
    if cfg.offset_cal:
        Y = offset_cal(Y, W, info["alpha"] if "alpha" in info else anchor_blend(X, F, info["dist"], sigma=cfg.sigma),
                       body_src, body_tgt)
    if cfg.refine:
        if cfg.fast and not cfg.diag:
            Y = _fast.resolve_penetration(Y, F, body_tgt, margin, lam=cfg.lam, iters=cfg.refine_iters,
                                          eps=cfg.refine_eps, exterior=cfg.collide_exterior)
        else:
            Y = resolve_penetration(Y, F, body_tgt, margin, lam=cfg.lam, iters=cfg.refine_iters,
                                    eps=cfg.refine_eps, exterior=cfg.collide_exterior,
                                    diag=info["diag"].setdefault("refine", {}) if cfg.diag else None)
    return X, Y, F, info, W, R, margin, Y_hold, beta


def canonical(X, W, info, body_src, body_tgt):
    """y = M_t (M_s^-1 x + B_t - B_s), M = sum_j w_j G_j, B the body's pose correctives at the anchor."""
    if "fid" not in info:
        d, fid, bary, _ = closest_on_mesh(X, body_src.verts, body_src.faces)
        info.update(dist=d, fid=fid, bary=bary)
    Ms = np.einsum("nj,jab->nab", W, as_np(body_src.G))
    Mt = np.einsum("nj,jab->nab", W, as_np(body_tgt.G))
    tri = body_src.faces[info["fid"]]
    dB = as_np(body_tgt.pose_offsets) - as_np(body_src.pose_offsets)
    dB = np.einsum("nk,nka->na", info["bary"], dB[tri])
    Xh = np.concatenate([X, np.ones((len(X), 1))], 1)
    xc = np.einsum("nab,nb->na", np.linalg.inv(Ms), Xh)[:, :3] + dB
    return np.einsum("nab,nb->na", Mt[:, :3, :3], xc) + Mt[:, :3, 3]


def _jaw_angle(body_src, body_tgt):
    """Angle (rad) by which the jaw turns relative to the head between the source and the target pose."""
    Gs, Gt = as_np(body_src.G), as_np(body_tgt.G)
    Rs = np.linalg.inv(Gs[15])[:3, :3] @ Gs[22][:3, :3]
    Rt = np.linalg.inv(Gt[15])[:3, :3] @ Gt[22][:3, :3]
    return float(np.arccos(np.clip((np.trace(Rs.T @ Rt) - 1) / 2, -1.0, 1.0)))


_CACHE = {}


def repose(X, F, body_src, body_tgt, W_body, cfg: Config, prev=None, avatar=None, proxy_h=None):
    """Return target-pose vertices, faces (changed by subdivision and bridge cuts) and diagnostics.

    ``avatar`` (Va, Fa): ECON's avatarizer surface at the source pose, used only with cfg.avatar_parts or cfg.avatar_prov.

    ``prev`` (info["state"] of the previous frame of a sequence, same topology) warm-starts the
    cloth solve and, with phys_temporal > 0, predicts this frame's cloth: the previous offset from
    the pre-solve positions (with phys_temporal_skin: from the skinned positions before refinement),
    rotated by the change of the per-vertex skinning rotation. With phys_temporal_anchor the prediction
    near the body carries the whole previous cloth in the body-anchored frame,
    y~ = w (p_t + Q_t Q_{t-1}^-1 (y_{t-1} - p_{t-1})) + (1 - w) y~_skin, w = max(a, floor),
    a the anchoring weight. The inertia weight is k_t = phys_near (phys_temporal + phys_temporal_near a).
    The stage before the cloth solve is
    reused when only the ``phys_*`` fields of the config differ between consecutive calls on the
    same inputs.
    """
    if cfg.body_proxy:                          # R28D
        body_src, body_tgt = proxy_body(body_src, proxy_h), proxy_body(body_tgt, proxy_h)
    avatar = avatar if cfg.avatar_parts or cfg.avatar_prov else None
    key = (tuple(v for k, v in asdict(cfg).items() if not k.startswith("phys")), id(X), id(F), id(body_tgt),
           None if avatar is None else id(avatar[0]))
    if key not in _CACHE:
        if len(_CACHE) >= 4:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = ((X, F, body_tgt, avatar), _prepare(X, F, body_src, body_tgt, W_body, cfg, avatar))
    X, Y, F, info, W, R, margin, Y_hold, beta = _CACHE[key][1]
    info = dict(info)
    if cfg.phys:
        alpha = info["alpha"] if "alpha" in info else anchor_blend(X, F, info["dist"], sigma=cfg.sigma)
        Rb = np.einsum("nj,jab->nab", W, R)[:, :3, :3]
        Y_pre, y0, y_t = Y, None, None
        anc = cfg.phys_temporal_anchor and "anchor_Q" in info
        base = info["skinned"] if cfg.phys_temporal_skin or anc else Y_pre
        if anc:
            Qi = np.linalg.inv(info["anchor_Q"])
        if prev is not None and len(prev["Y"]) == len(Y):
            y0 = prev["Y"]
            if cfg.phys_temporal > 0:
                y_t = base + np.einsum("nab,ncb,nc->na", Rb, prev["R"], prev["Y"] - prev.get("base", prev["pre"]))
                if anc and "Qi" in prev:
                    y_a = info["anchor_p"] + np.einsum("nab,nbc,nc->na", info["anchor_Q"], prev["Qi"], prev["Y"] - prev["p"])
                    w = np.maximum(alpha, cfg.phys_temporal_anchor_floor)[:, None]
                    y_t = w * y_a + (1 - w) * y_t
                y0 = y_t
        gpu = cfg.fast and not cfg.diag
        cloth, floor = _fast.cloth_for(X, F) if gpu else Cloth(X, F), np.minimum(margin, cfg.phys_margin)
        solve_ = _fast.solve if gpu else solve
        kw = dict(R=Rb, y0=y0, k_b=cfg.phys_bend, k_near=cfg.phys_near, collide=cfg.phys_collide, gated=cfg.phys_gated,
                  k_t=cfg.phys_near * (cfg.phys_temporal + cfg.phys_temporal_near * alpha) if y_t is not None else 0.0,
                  y_t=y_t, exterior=cfg.collide_exterior, slip=cfg.phys_slip,
                  **({} if gpu else dict(log=info["diag"].setdefault("phys", {}) if cfg.diag else None)))
        if cfg.phys_cert == "solve":            # R27A
            Y, info["cert"] = _certify.solve(X, F, Y_pre, alpha, body_tgt, floor, R=Rb, k_b=cfg.phys_bend, k_near=cfg.phys_near,
                                             gated=cfg.phys_gated, iters=cfg.phys_cert_iters)
        else:
            Y = solve_(cloth, Y_pre, alpha, body_tgt, floor, iters=cfg.phys_iters, mid=cfg.phys_mid, k_c=cfg.phys_contact,
                      mid_floor=cfg.phys_mid_floor if cfg.phys_mid_floor < 1.0 else None, **kw)
        if cfg.phys_cert == "polish":           # R27A
            Y, info["cert"] = _certify.solve(X, F, Y_pre, alpha, body_tgt, floor, R=Rb, y0=Y, k_b=cfg.phys_bend,
                                             k_near=cfg.phys_near, gated=cfg.phys_gated, iters=cfg.phys_cert_iters)
        if cfg.phys_local > 0:
            Y0 = solve_(cloth, Y_pre, alpha, body_tgt, floor, iters=Config.phys_iters, **kw)
            w = np.clip(2 - signed_distance(Y0, body_tgt.verts, body_tgt.faces)[0] / cfg.phys_local, 0, 1)
            Y = Y0 + w[:, None] * (Y - Y0)
        if cfg.phys_tri:
            skin_j = np.isin(np.asarray(W).argmax(1), HEAD_JOINTS + [12] + [j for J in HANDS.values() for j in J])
            Y, info["tri"] = repair(Y, F, body_tgt, eps=cfg.phys_margin, protect=skin_j, rings=cfg.phys_tri_rings, lam=cfg.phys_tri_lam, stretch=cfg.phys_tri_stretch,
                                    cloth=skin_j[np.asarray(F)].sum(1) < 2)
        if cfg.phys_face:
            t0 = time.perf_counter()
            w = face_weight(X, F, body_src, W_body, cfg.phys_face_cam)
            f = R[15, :3, :3] @ np.asarray(cfg.phys_face_cam, dtype=np.float64)
            t, info["face"] = face_shift(Y, F, w, f, body_tgt, t_max=cfg.phys_face_t)
            Y = Y + (t * w)[:, None] * (f / np.linalg.norm(f))
            info["face"]["sec"] = time.perf_counter() - t0
        if cfg.face_stretch and _jaw_angle(body_src, body_tgt) < np.deg2rad(2.0):
            w = face_weight(X, F, body_src, W_body, cfg.phys_face_cam)
            T = as_np(body_src.G)[15] @ np.linalg.inv(as_np(body_tgt.G)[15])
            Y, info["face_moved"] = limit_stretch(X, Y, F, w, T, cfg.phys_face_cam, cap=cfg.face_stretch_cap)
        info["state"] = {"Y": Y, "pre": Y_pre, "base": base, "R": Rb}
        if anc:
            info["state"].update(p=info["anchor_p"], Qi=Qi)
    else:
        info["state"] = {"Y": Y, "pre": Y, "R": None}
    if beta is not None:
        Y = beta[:, None] * Y_hold + (1 - beta[:, None]) * Y
    info["hold"] = beta
    info["weights"] = W
    info["X"] = X
    return Y, F, info
