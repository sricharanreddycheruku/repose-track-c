"""Evaluation metrics (distances in cm, following the ICON/ECON protocol)."""
import numpy as np

from .geometry import as_np, closest_on_mesh, mesh_volume, signed_distance, uniform_laplacian
from .pipeline import HEAD_JOINTS
from .skinning import HANDS


def surface_samples(V, F, n, seed=0):
    """Area-uniform sample locations (face id, u, v) on a triangle mesh, fixed seed."""
    V = as_np(V)
    rng = np.random.default_rng(seed)
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    fid = rng.choice(len(F), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return fid, u, v


def points_at(V, F, fid, u, v):
    t = as_np(V)[F[fid]]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def sample_surface(V, F, n, seed=0):
    """Area-uniform samples on a triangle mesh (fixed seed for paired comparisons)."""
    return points_at(V, F, *surface_samples(V, F, n, seed))


def chamfer_p2s(Vp, Fp, Vg, Fg, n=10000, joints=None, radius=0.1, seed=0):
    """Chamfer and P2S in cm; P2S = mean distance from ground-truth samples to the prediction.

    With ``joints`` also returns both metrics restricted to samples within ``radius``
    of any of the given joints.
    """
    sg = sample_surface(Vg, Fg, n, seed)
    sp_ = sample_surface(Vp, Fp, n, seed + 1)
    d_g2p = closest_on_mesh(sg, Vp, Fp)[0] * 100.0
    d_p2g = closest_on_mesh(sp_, Vg, Fg)[0] * 100.0
    out = {"p2s": float(d_g2p.mean()), "chamfer": float(0.5 * (d_g2p.mean() + d_p2g.mean()))}
    if joints is not None:
        J = as_np(joints)
        near_g = np.linalg.norm(sg[:, None] - J[None], axis=-1).min(1) < radius
        near_p = np.linalg.norm(sp_[:, None] - J[None], axis=-1).min(1) < radius
        if near_g.any() and near_p.any():
            out["p2s_joint"] = float(d_g2p[near_g].mean())
            out["chamfer_joint"] = float(0.5 * (d_g2p[near_g].mean() + d_p2g[near_p].mean()))
    return out


def normalise(V, center, scale):
    return (as_np(V) - center) * scale


def normal_error(Vp, Fp, Vg, Fg, render):
    """ECON's normal consistency: 4 orthographic normal renders, mean squared difference x4.

    ``render`` is ECON's ``lib.common.render.Render``. Both meshes are normalised with the
    same transform, derived from the ground truth, into the renderer's [-1, 1] frame.
    """
    import torch
    from torchvision.utils import make_grid

    Vg = as_np(Vg)
    lo, hi = Vg.min(0), Vg.max(0)
    center, scale = 0.5 * (lo + hi), 1.8 / (hi - lo).max()
    imgs = []
    for V, F in ((Vp, Fp), (Vg, Fg)):
        render.load_meshes(normalise(V, center, scale), np.asarray(F, dtype=np.int64))
        im = make_grid(torch.cat(render.get_image(cam_type="four", bg="black"), 0),
                       nrow=4, padding=0)
        nrm = torch.norm(im, dim=0, keepdim=True)
        nrm[nrm == 0] = 1.0
        imgs.append((im / nrm + 1.0) * 0.5)
    return float(((imgs[0] - imgs[1]) ** 2).sum(0).mean() * 4.0)


def penetration_rate(V, F, body, eps=0.002, n=100000):
    """Fraction of the surface area deeper than eps inside the body (area-uniform samples)."""
    P = sample_surface(V, F, n)
    return float(np.mean(signed_distance(P, body.verts, body.faces)[0] < -eps))


def penetration_split(V, F, body, eps=0.002, n=100000, probe=0.003):
    """Area fraction inside the body, and the part of it where the target body intersects itself.

    A penetrating sample counts as self-intersection when its closest body point, moved ``probe``
    outward along the body face normal, is still inside the body: that body surface is buried in
    another body part (a forearm in the torso), so no cloth placement can clear it.
    """
    P = sample_surface(V, F, n)
    Vb, Fb = as_np(body.verts), np.asarray(body.faces)
    s, fid, C = signed_distance(P, Vb, Fb)
    pen = s < -eps
    if not pen.any():
        return 0.0, 0.0
    t = Vb[Fb[fid[pen]]]
    nb = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nb /= np.linalg.norm(nb, axis=1, keepdims=True) + 1e-12
    buried = signed_distance(C[pen] + probe * nb, Vb, Fb)[0] < 0
    return float(pen.mean()), float(buried.sum() / len(P))


def cloth_vertices(W):
    """Vertices that are cloth: skinned (argmax of the weights W) to neither the head, the neck nor the hands."""
    joint = np.asarray(W).argmax(1)
    return ~np.isin(joint, HEAD_JOINTS + [12] + [j for J in HANDS.values() for j in J])


def cloth_faces(F, W):
    """Faces that are cloth: at most one vertex skinned (argmax of the weights W) to the head, neck or hands."""
    return (~cloth_vertices(W))[np.asarray(F)].sum(1) < 2


def penetration_cloth(V, F, body, cloth, eps=0.002, n=100000, probe=0.003):
    """Area fraction of the cloth deeper than eps inside the body.

    The samples of penetration_split; samples on non-cloth faces (``cloth`` False, skin of head and
    hands) and samples where the target body intersects itself are dropped from both counts.
    """
    fid, u, v = surface_samples(V, F, n)
    P = points_at(V, F, fid, u, v)
    Vb, Fb = as_np(body.verts), np.asarray(body.faces)
    s, bfid, C = signed_distance(P, Vb, Fb)
    pen = s < -eps
    keep = np.asarray(cloth)[fid]
    if pen.any():
        t = Vb[Fb[bfid[pen]]]
        nb = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        nb /= np.linalg.norm(nb, axis=1, keepdims=True) + 1e-12
        keep[np.flatnonzero(pen)[signed_distance(C[pen] + probe * nb, Vb, Fb)[0] < 0]] = False
    return float((pen & keep).sum() / max(keep.sum(), 1))


def volume_change(X, Y, F):
    """Relative volume change in percent between source and re-posed mesh."""
    v0, v1 = mesh_volume(X, F), mesh_volume(Y, F)
    return float(100.0 * abs(v1 - v0) / abs(v0))


def edge_stretch(X, Y, F):
    """Mean relative change of edge length in percent."""
    _, E = uniform_laplacian(len(X), F)
    X, Y = as_np(X), as_np(Y)
    l0 = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    l1 = np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=1)
    ok = l0 > 1e-9
    return float(100.0 * np.abs(l1[ok] / l0[ok] - 1.0).mean())


def induced_penetration(X, Y, F, body_src, body_tgt, eps=0.002, n=100000):
    """Area fraction that re-posing pushes into the body: deeper than eps and than at the source.

    A single-image reconstruction already dips slightly inside its fitted body in places;
    this counts only penetration created by the deformation.
    Samples are area-uniform on the re-posed surface and evaluated at the same surface
    locations (face, barycentrics) on the source mesh.
    """
    smp = surface_samples(Y, F, n)
    s_src = signed_distance(points_at(X, F, *smp), body_src.verts, body_src.faces)[0]
    s_tgt = signed_distance(points_at(Y, F, *smp), body_tgt.verts, body_tgt.faces)[0]
    return float(np.mean((s_tgt < -eps) & (s_tgt < s_src - eps)))


def evaluate(Y, F, X, gt_V, gt_F, body_src, body_tgt, joint_ids, render=None):
    """All re-posing metrics for one pair; X is the source mesh with Y's topology."""
    J = as_np(body_tgt.joints)[list(joint_ids)]
    out = chamfer_p2s(Y, F, gt_V, gt_F, joints=J)
    out["penetration"] = 100.0 * penetration_rate(Y, F, body_tgt)
    out["penetration_new"] = 100.0 * induced_penetration(X, Y, F, body_src, body_tgt)
    out["volume"] = volume_change(X, Y, F)
    out["stretch"] = edge_stretch(X, Y, F)
    if render is not None:
        out["normal"] = normal_error(Y, F, gt_V, gt_F, render)
    return out


# ----------------------------------------------------------------------------------- collision diagnostics (R26C)
# Convention: phi is the signed distance to the target body, positive outside. A vertex has clearance deficit
# r_i = max(c_i - phi(y_i), 0) against its floor c_i (refine_eps / phys_margin outside the surface, or the source depth where
# the source was already deeper). The area metrics above use the separate slack phi < -eps (2 mm inside).

def vertex_areas(V, F, face_mask=None):
    """Area attributed to each vertex (a third of every incident face), optionally over a subset of faces."""
    V, F = as_np(V), np.asarray(F)
    t = V[F]
    a = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    if face_mask is not None:
        a = a * np.asarray(face_mask)
    out = np.zeros(len(V))
    for k in range(3):
        np.add.at(out, F[:, k], a / 3.0)
    return out


def clearance_residual(P, body, floor):
    """r_i = max(floor_i - phi(p_i), 0) (m) and phi (m)."""
    phi = signed_distance(P, body.verts, body.faces)[0]
    return (as_np(floor) - phi).clip(0), phi


def residual_summary(r, w=None, tol=1e-5):
    """Count and area share of the vertices with residual above ``tol`` and p50 / p95 / max (mm) of those residuals."""
    r = np.asarray(r)
    pos = r > tol
    w = np.ones(len(r)) if w is None else np.asarray(w)
    out = {"n": int(len(r)), "n_pos": int(pos.sum()), "share_pos": float(pos.mean()), "area_share_pos": float(w[pos].sum() / max(w.sum(), 1e-12))}
    if pos.any():
        q = np.quantile(r[pos], [0.5, 0.95])
        out.update(p50_mm=1000 * float(q[0]), p95_mm=1000 * float(q[1]), max_mm=1000 * float(r[pos].max()))
    else:
        out.update(p50_mm=0.0, p95_mm=0.0, max_mm=0.0)
    return out


def penetration_provenance(X, Y, F, body_src, body_tgt, labels, tol=0.002, n=100000):
    """Penetration of the re-posed surface split into inherited (also inside at the source) and new, with denominators.

    ``X`` is the source-stage mesh (after subdivision, hand replacement, cuts and caps) with the topology of ``Y``; a vertex or
    surface sample is *inside* when phi < -tol at its own pose (source body for X, target body for Y). ``labels`` maps each vertex
    to a region name (e.g. hand, head, cap, cloth); faces take the label of their first vertex for the area split.
    Vertex counts are over all vertices of the region; area fractions are over the total sampled area of the region.
    """
    X, Y, F = as_np(X), as_np(Y), np.asarray(F)
    ps = signed_distance(X, body_src.verts, body_src.faces)[0] < -tol
    pt = signed_distance(Y, body_tgt.verts, body_tgt.faces)[0] < -tol
    labels = np.asarray(labels)
    fid, u, v = surface_samples(Y, F, n)
    sp_t = signed_distance(points_at(Y, F, fid, u, v), body_tgt.verts, body_tgt.faces)[0] < -tol
    sp_s = signed_distance(points_at(X, F, fid, u, v), body_src.verts, body_src.faces)[0] < -tol
    lab_f = labels[F[fid, 0]]
    out = {}
    for name in ["all"] + sorted(set(labels.tolist())):
        m = np.ones(len(X), bool) if name == "all" else labels == name
        ms = np.ones(len(fid), bool) if name == "all" else lab_f == name
        out[name] = {
            "n_vertices": int(m.sum()), "n_samples": int(ms.sum()),
            "vertex_inside_source": int((ps & m).sum()), "vertex_inside_target": int((pt & m).sum()),
            "vertex_inherited": int((ps & pt & m).sum()), "vertex_new": int((~ps & pt & m).sum()),
            "vertex_cleared": int((ps & ~pt & m).sum()),
            "area_inside_source": float((sp_s & ms).sum() / max(ms.sum(), 1)),
            "area_inside_target": float((sp_t & ms).sum() / max(ms.sum(), 1)),
            "area_inherited": float((sp_s & sp_t & ms).sum() / max(ms.sum(), 1)),
            "area_new": float((~sp_s & sp_t & ms).sum() / max(ms.sum(), 1)),
            "area_cleared": float((sp_s & ~sp_t & ms).sum() / max(ms.sum(), 1)),
            "area_share_of_surface": float(ms.mean())}
    return out


_INNER = np.array([[1 / 3, 1 / 3, 1 / 3], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8],
                   [0.45, 0.45, 0.1], [0.1, 0.45, 0.45], [0.45, 0.1, 0.45]])


def interior_check(Y, F, body, tol=0.002, face_ok=None, probe=0.003):
    """Triangle-interior penetration: seven interior points per face against the vertex test.

    A face is *interior-only* when its three vertices are not deeper than ``tol`` but an interior point is. Samples whose closest body
    point is buried in another body part (self-intersection of the target body, where nothing can clear the cloth) are dropped from the
    deep counts. Returns counts, area shares (faces weighted by area) and the depth quantiles (mm) of the interior-only samples.
    """
    Y, F = as_np(Y), np.asarray(F)
    Vb, Fb = as_np(body.verts), np.asarray(body.faces)
    t = Y[F]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    if face_ok is None:
        face_ok = np.ones(len(F), bool)
    sv = signed_distance(Y, Vb, Fb)[0]
    vert_in = (sv[F] < -tol).any(1)
    P = np.einsum("kb,fba->fka", _INNER, t).reshape(-1, 3)
    s, bfid, C = signed_distance(P, Vb, Fb)
    s = s.reshape(len(F), len(_INNER))
    deep = s < -tol
    if deep.any():
        idx = np.flatnonzero(deep.ravel())
        tri = Vb[Fb[bfid[idx]]]
        nb = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nb /= np.linalg.norm(nb, axis=1, keepdims=True) + 1e-12
        buried = signed_distance(C[idx] + probe * nb, Vb, Fb)[0] < 0
        flat = deep.ravel()
        flat[idx[buried]] = False
        deep = flat.reshape(deep.shape)
    inner_only = deep.any(1) & ~vert_in & face_ok
    a = area * face_ok
    out = {"faces": int(face_ok.sum()), "faces_vertex_deep": int((vert_in & face_ok).sum()),
           "faces_interior_only": int(inner_only.sum()), "area_share_vertex_deep": float(a[vert_in].sum() / max(a.sum(), 1e-12)),
           "area_share_interior_only": float(a[inner_only].sum() / max(a.sum(), 1e-12)),
           "area_share_any_deep": float(a[deep.any(1) & face_ok].sum() / max(a.sum(), 1e-12))}
    if inner_only.any():
        d = -s[inner_only][deep[inner_only]]
        out.update(interior_only_p50_mm=1000 * float(np.median(d)), interior_only_p95_mm=1000 * float(np.quantile(d, 0.95)),
                   interior_only_max_mm=1000 * float(d.max()))
    return out
