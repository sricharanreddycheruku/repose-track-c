"""Skinning-weight transfer from a fitted SMPL-X body to a clothed mesh."""
import igl
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .geometry import (as_np, closest_on_mesh, face_normals, laplacian, smooth_normals, subdivide, unique_rows,
                       vertex_normals)

# Kinematic groups of the 55 SMPL-X joints. Contact between two groups is accidental
# (touching) rather than anatomical when the body points that touch are far apart on
# the body in its rest pose.
GROUPS = {
    "torso": [0, 3, 6, 9, 12, 13, 14, 15, 22, 23, 24],
    "l_arm": [16, 18, 20] + list(range(25, 40)),
    "r_arm": [17, 19, 21] + list(range(40, 55)),
    "l_leg": [1, 4, 7, 10],
    "r_leg": [2, 5, 8, 11],
}
GROUP_NAMES = list(GROUPS)


def joint_to_group():
    g = np.zeros(55, dtype=np.int64)
    for gi, name in enumerate(GROUP_NAMES):
        g[GROUPS[name]] = gi
    return g


def body_vertex_groups(W_body):
    return joint_to_group()[as_np(W_body).argmax(1)]


def rest_vertices(body, W_body):
    """Body vertices taken back to the rest pose by inverting their skinning transforms."""
    T = (as_np(W_body) @ as_np(body.G).reshape(-1, 16)).reshape(-1, 4, 4)
    return np.einsum("nab,nb->na", np.linalg.inv(T[:, :3, :3]), as_np(body.verts) - T[:, :3, 3])


def body_face_groups(W_body, F_body):
    """Majority kinematic group of each body triangle."""
    g = body_vertex_groups(W_body)[F_body]
    return np.array([np.bincount(r, minlength=len(GROUP_NAMES)).argmax() for r in g])


# --------------------------------------------------------------------------- baseline
def knn_weights(X, V_body, W_body, k=3):
    """ECON avatarizer transfer: Gaussian-weighted k nearest body vertices."""
    d, idx = cKDTree(as_np(V_body)).query(as_np(X), k=k)
    d, idx = d.reshape(len(d), -1), idx.reshape(len(idx), -1)
    w = np.exp(-(d ** 2))
    w /= w.sum(1, keepdims=True)
    W = (as_np(W_body)[idx] * w[..., None]).sum(1)
    return W / W.sum(1, keepdims=True)


# ------------------------------------------------------------------ confidence gating
def gated_weights(X, F, V_body, F_body, W_body, V_rest=None, tau_d=0.05, tau_n=0.5,
                  contact=True, delta_c=0.02, rest_margin=0.03):
    """Barycentric weights from the closest body point, with a confidence mask.

    A vertex is confident when it lies within tau_d of the body, its normal agrees
    with the body normal (cos > tau_n), and (if ``contact``) it is not ambiguous
    between two kinematic groups that only touch by accident. Contact is accidental
    when the closest points on the two groups are more than ``rest_margin`` further
    apart on the rest-pose body (``V_rest``) than in the current pose.
    """
    X, V_body, W_body = as_np(X), as_np(V_body), as_np(W_body)
    d, fid, bary, C = closest_on_mesh(X, V_body, F_body)
    W = np.einsum("nk,nkj->nj", bary, W_body[F_body[fid]])
    n_x = smooth_normals(X, F)
    n_b = face_normals(V_body, F_body)[fid]
    conf = (d < tau_d) & ((n_x * n_b).sum(1) > tau_n)

    info = {"dist": d, "fid": fid, "bary": bary, "closest": C, "gate": conf.copy()}
    if contact:
        grp_f = body_face_groups(W_body, F_body)
        ng = len(GROUP_NAMES)
        # distance to each group's surface, counting only surfaces facing the same way
        # as the vertex: at a contact the opposing surface faces the other way.
        dg = np.full((len(X), ng), np.inf)
        d_any = np.full_like(dg, np.inf)
        P = np.zeros((len(X), ng, 3))
        P_rest = np.zeros((len(X), ng, 3))
        for gi in range(ng):
            sub = F_body[grp_f == gi]
            if len(sub):
                dgi, fgi, bgi, P[:, gi] = closest_on_mesh(X, V_body, sub)
                P_rest[:, gi] = np.einsum("nk,nka->na", bgi, V_rest[sub[fgi]])
                facing = (n_x * face_normals(V_body, sub)[fgi]).sum(1) > 0
                d_any[:, gi] = dgi
                dg[:, gi] = np.where(facing, dgi, np.inf)
        # orientation only decides between surfaces at similar distance (folds, thin
        # parts like ears or fingers keep their plain nearest group)
        none = dg.min(1) > d_any.min(1) + tau_d
        dg[none] = d_any[none]
        order = np.argsort(dg, 1)
        best, second = order[:, 0], order[:, 1]
        i = np.arange(len(X))
        db, ds = dg[i, best], dg[i, second]
        amb = (ds - db < delta_c) & (ds < tau_d) & accidental(P, P_rest, i, best, second, rest_margin)
        conf &= ~amb
        info.update(group=best, ambiguous=amb, P=P, P_rest=P_rest, dgrp=d_any)
    else:
        info.update(group=joint_to_group()[W.argmax(1)], ambiguous=np.zeros(len(X), bool))
    return W, conf, info


def accidental(P, P_rest, v, ga, gb, margin):
    """Contact of groups ga, gb at vertices v is accidental when their closest body
    points are more than ``margin`` further apart in the rest pose than when posed."""
    return np.linalg.norm(P_rest[v, ga] - P_rest[v, gb], axis=-1) > \
        np.linalg.norm(P[v, ga] - P[v, gb], axis=-1) + margin


# ------------------------------------------------------------------ harmonic inpainting
def inpaint(V, F, W_known, known, fallback=None, order=1, nonneg=False):
    """Harmonic extension of known weights: minimise tr(W^T L W) s.t. W_k fixed.

    With non-negative (intrinsic Delaunay) edge weights the solution is a convex
    combination of known rows, so rows stay non-negative and sum to one.
    Components without any known vertex keep the ``fallback`` weights. ``nonneg``: negative conductances
    of the operator (which intrinsic Delaunay can leave at boundaries) are set to zero first.
    ``order=2`` minimises tr(W^T L M^-1 L W) instead (biharmonic): the weights meet the known
    region with a continuous slope; rows are clamped at 0 and renormalised.
    """
    W = W_known.copy()
    unknown = ~known
    if unknown.sum() == 0:
        return W
    L, M = laplacian(V, F)
    if nonneg:
        L = nonneg_conductance(L)
    n_comp, label = connected_components(L != 0, directed=False)
    if order == 2:
        L = (L @ sp.diags(1.0 / np.asarray(M.diagonal()).clip(1e-12)) @ L).tocsr()
    has_known = np.zeros(n_comp, bool)
    has_known[np.unique(label[known])] = True
    solvable = unknown & has_known[label]
    orphan = unknown & ~has_known[label]
    u, k = np.where(solvable)[0], np.where(known)[0]
    if len(u):
        Luu = L[u][:, u].tocsc()
        rhs = -(L[u][:, k] @ W_known[k])
        solve = spla.factorized(Luu + 1e-10 * sp.eye(len(u), format="csc"))
        W[u] = np.stack([solve(rhs[:, j]) for j in range(W.shape[1])], 1)
    if orphan.any() and fallback is not None:
        W[orphan] = fallback[orphan]
    W = np.clip(W, 0, None)
    empty = W.sum(1) < 1e-8
    if empty.any() and fallback is not None:
        W[empty] = fallback[empty]
    return W / W.sum(1, keepdims=True).clip(1e-12)


# ------------------------------------------------------------------ bridge cutting
def cut_bridges(V, F, group, P, P_rest, close, rest_margin=0.03):
    """Drop faces that join two kinematic groups at an accidental contact, then close holes.

    Bridges are faces close to the body whose corners lie in two groups that, seen
    from most corners, only touch by accident (anatomical joints are close on the
    rest-pose body, loose cloth is far from the body). Holes are capped per group, so
    the two sides are not joined again.
    """
    V = as_np(V)
    g = group[F]
    bridge = (g.min(1) != g.max(1)) & close[F].all(1)
    ci = np.where(bridge)[0]
    if len(ci):
        ga, gb = g[ci].min(1, keepdims=True), g[ci].max(1, keepdims=True)
        bridge[ci] = accidental(P, P_rest, F[ci], ga, gb, rest_margin).sum(1) >= 2
    return remove_bridges(V, F, group, bridge)


def remove_bridges(V, F, group, bridge, strip=True):
    """Delete the ``bridge`` faces, clean pinched vertices and small islands left by the cut, and cap
    the new holes per group. ``strip``: also delete every face touching a bridge vertex (the 1-ring strip)."""
    V = as_np(V)
    if not bridge.any():
        return V, F, np.zeros(len(V), bool), group
    # boundary of the input: holes it already had (open scans) are not ours to close
    E0 = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    e0, c0 = unique_rows(E0, return_counts=True)
    open0 = np.zeros(len(V), bool)
    open0[e0[c0 == 1].ravel()] = True
    if strip:   # remove the whole strip (1-rings of its vertices), then clean pinched vertices
        gone = np.zeros(len(V), bool)
        gone[F[bridge].ravel()] = True
        keep = ~gone[F].any(1)
    else:
        keep = ~bridge
    for _ in range(20):
        E = np.sort(np.concatenate([F[keep][:, [0, 1]], F[keep][:, [1, 2]], F[keep][:, [2, 0]]]), 1)
        e, cnt = unique_rows(E, return_counts=True)
        nb = np.bincount(e[cnt == 1].ravel(), minlength=len(V))
        bad = (nb > 2) | np.isin(np.arange(len(V)), e[cnt > 2].ravel())
        if not bad.any():
            break
        keep &= ~bad[F].any(1)
    # drop small islands left by the cut (pieces that were separate before are kept)
    touched = np.zeros(len(V), bool)
    touched[F[~keep].ravel()] = True
    Fk = F[keep]
    _, lab = connected_components(sp.csr_matrix(
        (np.ones(3 * len(Fk)), (np.repeat(np.arange(len(Fk)), 3), Fk.ravel())), shape=(len(Fk), len(V))
    ) @ sp.csr_matrix((np.ones(3 * len(Fk)), (Fk.ravel(), np.repeat(np.arange(len(Fk)), 3))),
                      shape=(len(V), len(Fk))), directed=False)
    size = np.bincount(lab)
    cut_piece = np.bincount(lab, weights=touched[Fk].any(1).astype(float), minlength=len(size)) > 0
    Fk = Fk[(size[lab] >= 0.01 * len(Fk)) | ~cut_piece[lab]]
    return fill_holes(V, Fk, group, skip=open0)


def supported_bridges(F, info, tau_near=0.03, rest_margin=0.03):
    """Faces that are a supported false bridge.

    A face qualifies when its corners carry exactly two groups a != b (it crosses from one side to the
    other; ``remove_bridges`` then deletes these faces and the faces sharing a vertex with them, so the
    boundary loops of the two sides share no vertex), every corner lies within ``tau_near`` of the posed body surface of both groups
    (max(D_a, D_b) <= tau_near, D_g the distance to the faces of group g), and at two corners or more
    the contact of a and b is accidental (``accidental``: the closest points on a and b, taken to the
    rest pose by their barycentric coordinates, are more than ``rest_margin`` further apart there).
    """
    g = info["group"][F]
    a, b = g.min(1, keepdims=True), g.max(1, keepdims=True)
    two = (a[:, 0] != b[:, 0]) & ((g == a) | (g == b)).all(1)
    D = info["dgrp"]
    near = (np.maximum(D[F, a], D[F, b]) <= tau_near).all(1)
    acc = accidental(info["P"], info["P_rest"], F, a, b, rest_margin).sum(1) >= 2
    return two & near & acc


def part_contact_bridges(F, info, close, V_rest, F_body, t_eucl=0.02, t_geo=0.30):
    """Body-part cutting after the self-contact definition of Mueller et al. (CVPR 2021, Def. 3.1).

    A face whose corners carry two groups a != b and lie within the gate of the body is cut when, at two
    corners or more, its closest points on a and b are in contact: closer than ``t_eucl`` in the posed body
    and further than ``t_geo`` apart along the rest-pose body (edge-graph geodesic between their nearest
    rest vertices). No ambiguity margin or proximity of the cloth itself is required.
    """
    g = info["group"][F]
    a, b = g.min(1, keepdims=True), g.max(1, keepdims=True)
    two = (a[:, 0] != b[:, 0]) & ((g == a) | (g == b)).all(1) & close[F].all(1)
    ci = np.where(two)[0]
    out = np.zeros(len(F), bool)
    if not len(ci):
        return out
    P, R = info["P"], info["P_rest"]
    v, ga, gb = F[ci], a[ci], b[ci]
    eucl = np.linalg.norm(P[v, ga] - P[v, gb], axis=-1) < t_eucl
    tree = cKDTree(V_rest)
    ia, ib = tree.query(R[v, ga])[1], tree.query(R[v, gb])[1]
    E = unique_rows(np.sort(np.concatenate([F_body[:, [0, 1]], F_body[:, [1, 2]], F_body[:, [2, 0]]]), 1))
    w = np.linalg.norm(V_rest[E[:, 0]] - V_rest[E[:, 1]], axis=1)
    G = sp.coo_matrix((w, (E[:, 0], E[:, 1])), shape=(len(V_rest),) * 2).tocsr()
    src, inv = np.unique(ia[eucl], return_inverse=True)
    geo = np.zeros(ia.shape)
    if len(src):
        D = dijkstra(G, directed=False, indices=src, limit=t_geo * 1.01)
        geo[eucl] = D[inv, ib[eucl]]
    out[ci] = (eucl & (geo > t_geo)).sum(1) >= 2
    return out


def own_group_closest(X, group, V_body, F_body, W_body):
    """Closest point of every row of X on the body faces of its own group (dist, fid, bary, point)."""
    grp_f = body_face_groups(W_body, F_body)
    d, fid, bary, C = closest_on_mesh(X, V_body, F_body)
    for gi in np.unique(group):
        idx, faces = np.where(group == gi)[0], np.where(grp_f == gi)[0]
        if len(faces):
            d[idx], f, bary[idx], C[idx] = closest_on_mesh(X[idx], V_body, F_body[faces])
            fid[idx] = faces[f]
    return d, fid, bary, C


def nonneg_conductance(L):
    """The Laplacian with its negative conductances (positive off-diagonal entries) set to zero."""
    L = sp.csr_matrix(L)
    off = (L - sp.diags(L.diagonal())).tocsr()
    off.data = np.minimum(off.data, 0.0)
    off.eliminate_zeros()
    return (off - sp.diags(np.asarray(off.sum(1)).ravel())).tocsr()


def abd_weights(X, F, V_body, F_body, W_body, dist=0.05, angle=30.0, smooth_iters=10, alpha=0.2):
    """Robust skin weight transfer of Abdrashitov et al. (SIGGRAPH Asia 2023 Technical Communications), as in
    their released code: a vertex is matched when its closest body point is within ``dist`` times the bounding
    box diagonal of X and the vertex normals (body normal interpolated at that point) differ by at most
    ``angle`` degrees; the rest minimise tr(W^T Q W), Q = -L + L M^-1 L (L = 2 x cotangent matrix, M Voronoi
    mass), with matched rows fixed and no bounds; then the optional smoothing of their demo (``smooth_iters``
    steps w <- (1 - alpha) w + alpha mean(neighbours) on unmatched vertices and those within the distance
    threshold of one). Components with no matched vertex keep the closest-point weights (their solve has
    no data there). Returns (W, matched)."""
    X, V_body, W_body = as_np(X), as_np(V_body), as_np(W_body)
    F = np.ascontiguousarray(F, dtype=np.int64)
    thr = dist * igl.bounding_box_diagonal(X)
    d, fid, bary, _ = closest_on_mesh(X, V_body, F_body)
    W0 = np.einsum("nk,nkj->nj", bary, W_body[F_body[fid]])
    nb = np.einsum("nk,nka->na", bary, igl.per_vertex_normals(V_body, F_body)[F_body[fid]])
    nb /= np.linalg.norm(nb, axis=1, keepdims=True).clip(1e-12)
    nx = igl.per_vertex_normals(X, F)
    cos = np.nan_to_num((nx * nb).sum(1), nan=-1.0)
    matched = (d <= thr) & (np.degrees(np.arccos(np.clip(cos, -1, 1))) <= angle)
    L = 2 * igl.cotmatrix(X, F)
    graph = _vertex_adjacency(F, len(X))
    if not np.isfinite(L.data).all():
        # zero-area faces give undefined cotangents (and masses): drop those entries, rebuild the diagonal
        off = (L - sp.diags(L.diagonal())).tocsr()
        off.data = np.nan_to_num(off.data, nan=0.0, posinf=0.0, neginf=0.0)
        L = off - sp.diags(np.asarray(off.sum(1)).ravel())
        graph = off != 0  # parts joined only through dropped entries get no data from each other
    m = np.asarray(igl.massmatrix(X, F, igl.MASSMATRIX_TYPE_VORONOI).diagonal())
    bad = ~np.isfinite(m) | (m <= 0)
    m[bad] = np.median(m[~bad]) if (~bad).any() else 1.0
    m = m.clip(1e-12)
    Q = (-L + L @ sp.diags(1.0 / m) @ L).tocsr()
    _, label = connected_components(graph, directed=False)
    seeded = np.isin(label, np.unique(label[matched]))
    W = W0.copy()
    # vertices left without any finite conductance (all faces degenerate) keep their closest-point weights
    empty = np.asarray(abs(Q).sum(1)).ravel() == 0
    u, k = np.where(~matched & seeded & ~empty)[0], np.where(matched | empty)[0]
    if len(u):
        solve = spla.factorized(Q[u][:, u].tocsc())
        rhs = -(Q[u][:, k] @ W0[k])
        W[u] = np.stack([solve(rhs[:, j]) for j in range(W.shape[1])], 1)
    if smooth_iters and (~matched).any():
        region = cKDTree(X[~matched]).query(X, distance_upper_bound=thr)[0] <= thr
        A = _vertex_adjacency(F, len(X))
        A = sp.diags(1.0 / np.asarray(A.sum(1)).ravel().clip(1)) @ A
        for _ in range(smooth_iters):
            W[region] = (1 - alpha) * W[region] + alpha * (A @ W)[region]
    return W, matched


def _runs(loop, g):
    """Split a closed loop into maximal runs of equal group (cyclic)."""
    lg = g[loop]
    change = np.where(lg != np.roll(lg, 1))[0]
    if len(change) == 0:
        return [loop]
    loop = np.roll(loop, -change[0])
    cuts = np.where(g[loop][1:] != g[loop][:-1])[0] + 1
    return np.split(loop, cuts)


def fill_holes(V, F, group=None, max_loop=2000, rings=2, skip=None):
    """Close boundary loops with caps of concentric rings around their centroids.

    The rings give a cap enough vertices to be bent onto the body afterwards (a plain fan
    would span straight through it when the loop wraps around a limb or the torso).

    A loop spanning several groups (left by a cut) first gets one cap per group, made
    of that group's vertices in loop order; whatever stays open (where the cut stops)
    is then fanned like any other hole. Loops through ``skip`` vertices stay open.
    Returns new vertices/faces, a mask of the added vertices and the extended groups.
    """
    V = np.asarray(V, dtype=np.float64)
    F = np.ascontiguousarray(F, dtype=np.int64)
    g = np.zeros(len(V), np.int64) if group is None else np.asarray(group)
    newV, newG, newF = [], [], [F]

    def close(ring, gi):
        if len(ring) < 3:
            return
        if len(ring) == 3:
            newF.append(ring[None])
            return
        center = V[ring].mean(0)
        outer = ring
        for t in np.arange(1, rings + 1) / (rings + 1):
            inner = len(V) + len(newV) + np.arange(len(ring))
            newV.extend((1 - t) * V[ring] + t * center)
            newG.extend([gi] * len(ring))
            newF.append(np.stack([outer, inner, np.roll(outer, -1)], 1))
            newF.append(np.stack([np.roll(outer, -1), inner, np.roll(inner, -1)], 1))
            outer = inner
        c = len(V) + len(newV)
        newV.append(center)
        newG.append(gi)
        newF.append(np.stack([outer, np.full(len(ring), c), np.roll(outer, -1)], 1))

    for split in (True, False):
        for loop in igl.all_boundary_loop(np.concatenate(newF, 0)):
            loop = np.asarray(loop)
            if len(loop) < 3 or len(loop) > max_loop or (skip is not None and skip[loop].any()):
                continue
            runs = _runs(loop, g)
            if not split or len(runs) == 1:
                close(loop, np.bincount(g[loop]).argmax())
            else:
                for gi in np.unique(g[loop]):
                    close(np.concatenate([r for r in runs if g[r[0]] == gi]), gi)
    V2 = np.concatenate([V] + ([np.stack(newV)] if newV else []), 0)
    G2 = np.concatenate([g, np.asarray(newG, np.int64)])
    patch = np.arange(len(V2)) >= len(V)
    # orient fans consistently with the rest of the mesh
    F2, _ = igl.bfs_orient(np.concatenate(newF, 0))
    return V2, F2, patch, G2


def conform_caps(X, F, patch, group, dist, V_body, F_body, W_body, iters=5, eps=0.002, max_offset=0.05):
    """Lay the caps of cut contacts on the body part they belong to.

    A cap stands for cloth that was hidden by the contact, so it should follow its own
    part of the body at the clearance of the cloth around it, instead of cutting across
    it. Cap vertices are smoothed (boundary fixed) and projected onto the body faces of
    their group, offset along the body normal by the median distance of the cap boundary.
    """
    X = X.copy()
    grp_f = body_face_groups(W_body, F_body)
    vn_b = vertex_normals(V_body, F_body)
    n = len(X)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    A = sp.diags(1.0 / np.asarray(A.sum(1)).ravel().clip(1)) @ A
    boundary = ~patch & (np.asarray(A[:, patch].sum(1)).ravel() > 0)
    for gi in np.unique(group[patch]):
        idx = np.where(patch & (group == gi))[0]
        faces = np.where(grp_f == gi)[0]
        rim = boundary & (group == gi)
        if len(faces) == 0 or not rim.any():
            continue
        offset = float(np.clip(np.median(dist[rim[:len(dist)]]) if rim[:len(dist)].any() else eps, eps, max_offset))
        for _ in range(iters):
            X[idx] = (A[idx] @ X)
            _, fid, bary, C = closest_on_mesh(X[idx], V_body, F_body[faces])
            nrm = np.einsum("nk,nka->na", bary, vn_b[F_body[faces][fid]])
            X[idx] = C + offset * nrm / np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-12)
    return X


def reanchor(X, W, info, V_body, F_body, W_body, sel):
    """Anchor the selected vertices on body faces of their own group (from W)."""
    grp_f = body_face_groups(W_body, F_body)
    gv = joint_to_group()[W.argmax(1)]
    for gi in range(len(GROUP_NAMES)):
        idx = np.where(sel & (gv == gi))[0]
        faces = np.where(grp_f == gi)[0]
        if len(idx) == 0 or len(faces) == 0:
            continue
        d, fid, bary, C = closest_on_mesh(X[idx], V_body, F_body[faces])
        info["dist"][idx], info["fid"][idx] = d, faces[fid]
        info["bary"][idx], info["closest"][idx] = bary, C
        info["group"][idx] = gi


# ------------------------------------------------------------------ held objects
HANDS = {20: [20] + list(range(25, 40)), 21: [21] + list(range(40, 55))}   # wrist joint -> hand joints


PARTS_HANDS = {j: (j - 2, h) for j, h in HANDS.items()}   # cut joint -> (parent joint, part joints)
PARTS_FEET = {7: (4, [7, 10]), 8: (5, [8, 11])}            # ankles: the cut is the ankle plane, normal knee -> ankle


def replace_hands(X, F, V_body, F_body, W_body, J_body, **kw):
    return replace_parts(X, F, V_body, F_body, W_body, J_body, PARTS_HANDS, **kw)


def replace_parts(X, F, V_body, F_body, W_body, J_body, parts, margin=0.02, min_frac=0.01, rings=4, reach=0.3,
                  overlap=0.03, sleeve=0.0, band=(0.03, 0.08), sectors=8, support=5):
    """Swap reconstructed hands (or feet) for the fitted body's, as ECON's avatarizer does for the hands.

    Single-image reconstructions blur fingers into webbed blobs and can leave detached
    surface around the hands. Both meshes are cut at the wrist plane (through the wrist
    joint, normal along the forearm); ``parts`` maps the cut joint to its parent joint and the
    joints beyond the cut. A reconstructed vertex past that plane is removed when
    its closest body point lies on that arm and no other body part is within ``margin`` of
    that distance (so clothing a hand rests on is kept). Fragments under ``min_frac`` of the
    faces are dropped, the cut edge is pulled onto the body with a weight falling linearly
    to zero over ``rings`` rings, and the body's faces from ``overlap`` before the plane on are
    appended, so they close the gap under the cut edge.

    With ``sleeve`` > 0 the taper keeps the sleeve's thickness: the cut edge still lands on the body,
    but further rings aim at the body plus the sleeve's offset from it, measured as the median distance
    to the body of the kept surface ``band`` (m) before the plane, per angular sector around the
    forearm (``sectors``; sectors with fewer than ``support`` vertices keep the plain taper), capped at
    ``sleeve`` and faded out towards the cut edge.
    """
    X, V_body, J_body = as_np(X), as_np(V_body), as_np(J_body)
    F, F_body = np.asarray(F, np.int64), np.asarray(F_body, np.int64)
    part = np.asarray(W_body).argmax(1)
    d, fid, _, _ = closest_on_mesh(X, V_body, F_body)
    lab = np.zeros(len(X), bool)
    bv = np.zeros(len(V_body), bool)
    for j, (parent, hand) in parts.items():
        arm = np.isin(part, [parent] + hand)
        af = arm[F_body].all(1)
        n = J_body[j] - J_body[parent]
        n /= np.linalg.norm(n)
        bv |= arm & ((V_body - J_body[j]) @ n > -overlap)
        cand = af[fid] & ((X - J_body[j]) @ n > 0) & (np.linalg.norm(X - J_body[j], axis=1) < reach)
        if cand.any():
            d_other = closest_on_mesh(X[cand], V_body, F_body[~af])[0]
            cand[np.flatnonzero(cand)[d_other < d[cand] + margin]] = False
        lab |= cand
    open0 = _boundary_vertices(F, len(X))
    F = F[~lab[F].any(1)]
    A = _vertex_adjacency(F, len(X))
    _, comp = connected_components(A, directed=False)
    size = np.bincount(comp[F[:, 0]], minlength=comp.max() + 1)
    F = F[size[comp[F[:, 0]]] >= min_frac * len(F)]
    A = _vertex_adjacency(F, len(X))
    # taper the new cut edge onto the wrist over a few rings, so it closes on the inserted hand
    seam = _boundary_vertices(F, len(X)) & ~open0
    w, front = seam.astype(np.float64), seam
    for r in range(1, rings):
        front = (A @ front.astype(np.float64) > 0) & (w == 0)
        w[front] = 1 - r / rings
    if w.any():
        C = closest_on_mesh(X[w > 0], V_body, F_body)[3]
        if sleeve > 0:
            C = C + _sleeve_offset(X, F, w, C, d, part[F_body[fid, 0]], J_body, parts, sleeve, band, sectors, support)
        X = X.copy()
        X[w > 0] += w[w > 0, None] * (C - X[w > 0])
    used = np.unique(F)
    remap = np.full(len(X), -1, np.int64)
    remap[used] = np.arange(len(used))
    Fh = F_body[bv[F_body].all(1)]
    uh = np.unique(Fh)
    rh = np.full(len(V_body), -1, np.int64)
    rh[uh] = np.arange(len(uh)) + len(used)
    return np.concatenate([X[used], V_body[uh]]), np.concatenate([remap[F], rh[Fh]])


def _sleeve_offset(X, F, w, C, d, near, J_body, parts, cap, band, sectors, support):
    """Offsets added to the taper targets C (rows of X[w > 0]) so the taper keeps the sleeve's thickness.
    d: distance of every vertex of X to the body; near: body part of its closest body point."""
    sel = np.flatnonzero(w > 0)
    out = np.zeros((len(sel), 3))
    kept = np.zeros(len(X), bool)
    kept[np.unique(F)] = True
    for j, (parent, hand) in parts.items():
        n = J_body[j] - J_body[parent]
        n /= np.linalg.norm(n)
        u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        R = X - J_body[j]
        sec = (((np.arctan2(R @ v, R @ u) + np.pi) / (2 * np.pi) * sectors).astype(int)) % sectors
        arm = np.isin(near, [parent] + hand)
        s = R @ n
        ring = kept & arm & (s > -band[1]) & (s < -band[0])
        off = np.zeros(sectors)
        for k in range(sectors):
            m = ring & (sec == k)
            if m.sum() >= support:
                off[k] = min(np.median(d[m]), cap)
        t = arm[sel]
        out_dir = X[sel[t]] - C[t]
        out_dir /= np.linalg.norm(out_dir, axis=1, keepdims=True).clip(1e-9)
        out[t] = (off[sec[sel[t]]] * (1 - w[sel[t]]))[:, None] * out_dir
    return out


def _boundary_vertices(F, n):
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0), 1)
    E, c = unique_rows(E, return_counts=True)
    out = np.zeros(n, bool)
    out[E[c == 1].ravel()] = True
    return out


def _vertex_adjacency(F, n):
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0)
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    return ((A + A.T) > 0).astype(np.float64)


def find_held(X, F, info, V_body, W_body, d_out=0.05, r_hand=0.05, frac_hand=0.3, min_verts=150,
              max_width=0.2, max_torso=0.5, min_reach=0.1, min_elong=2.0):
    """Surface components that stick out of the body and are held in a hand.

    A component is the set of vertices more than ``d_out`` from the body, connected through
    faces. Its attachment ring is the set of nearer vertices adjacent to it. The component is
    held when at least ``frac_hand`` of the ring lies within ``r_hand`` of a hand, it is thin
    (second principal extent at most ``max_width``, so skirts and coats do not qualify), elongated
    (first principal extent at least ``min_elong`` times the second, so a reconstructed hand that
    sits off the fitted body does not qualify), and at most ``max_torso`` of the ring belongs to
    the torso group (so it does not hang from the torso). It must also reach more than
    ``min_reach`` past that hand, which rules out mittens and the loose surface around
    reconstructed fingers. Returns a list of (vertex mask, wrist joint).
    """
    X, V_body, W_body = as_np(X), as_np(V_body), as_np(W_body)
    n = len(X)
    out = info["dist"] > d_out
    keep = out[F].all(1)
    if not keep.any():
        return []
    Fk = F[keep]
    A = sp.coo_matrix((np.ones(3 * len(Fk)), (Fk.ravel(), Fk[:, [1, 2, 0]].ravel())), shape=(n, n))
    n_comp, lab = connected_components(A, directed=False)
    size = np.bincount(lab[out], minlength=n_comp)
    group = info.get("group")
    trees = {j: cKDTree(V_body[W_body[:, J].sum(1) > 0.5]) for j, J in HANDS.items()}
    held = []
    for c in np.where(size >= min_verts)[0]:
        mem = (lab == c) & out
        ring = np.zeros(n, bool)
        ring[F[mem[F].any(1)].ravel()] = True
        ring &= ~out
        if not ring.any():
            continue
        P = X[mem] - X[mem].mean(0)
        ext = np.ptp(P @ np.linalg.svd(P, full_matrices=False)[2].T, 0)
        if ext[1] > max_width or ext[0] < min_elong * ext[1]:
            continue
        if group is not None and np.mean(group[ring] == 0) > max_torso:
            continue
        frac = {j: float((t.query(X[ring])[0] < r_hand).mean()) for j, t in trees.items()}
        j = max(frac, key=frac.get)
        if frac[j] >= frac_hand and trees[j].query(X[mem])[0].max() > min_reach:
            held.append((mem, j))
    return held


def hold_weights(W, F, held, rings=3):
    """Bind held components rigidly to their wrist joint, with a ``rings``-ring linear blend outside.

    Returns the new weights and the blend field beta in [0, 1] (1 on the object).
    """
    W = W.copy()
    beta = np.zeros(len(W))
    A = _vertex_adjacency(F, len(W))
    for mem, joint in held:
        b = np.zeros(len(W))
        b[mem] = 1.0
        reach = mem.copy()
        for r in range(1, rings + 1):
            nxt = (A @ reach.astype(np.float64) > 0) & ~reach
            b[nxt] = 1.0 - r / (rings + 1)
            reach |= nxt
        onehot = np.zeros(W.shape[1])
        onehot[joint] = 1.0
        W = (1 - b[:, None]) * W + b[:, None] * onehot
        beta = np.maximum(beta, b)
    return W, beta


def skin(X, F, body, W_body, method="ours", tau_d=0.05, tau_n=0.5, contact=True,
         cut=True, delta_c=0.02, rest_margin=0.03, cap_edge=0.0, order=1, rule="r19", veto=True, tau_near=0.03):
    """Skinning weights for a clothed mesh posed like ``body``.

    method: "knn" (ECON avatarizer transfer), "nearest" (closest body point, no
            gating), "abd" (``abd_weights``, Abdrashitov et al. 2023) or "ours" (confidence gating +
            harmonic inpainting, optionally with contact handling).
    Returns (X, F, W, info); X/F may change when bridges are cut. With ``cap_edge`` > 0 the caps
    are split to that edge length before they are laid on the body, so their triangles follow
    the limb instead of cutting chords through it. ``order`` is passed to ``inpaint``.

    Contact handling has three outcomes. A vertex whose gate passes and that is not ambiguous keeps its
    attachment (known in the inpainting). An ambiguous vertex (two groups within ``delta_c`` of each other,
    the second within ``tau_d``, accidental contact) keeps its place in the mesh but its attachment is
    withheld: it becomes unknown (``veto``). A face judged a false bridge is cut (``cut``) and the holes are
    capped per group. ``rule`` picks the bridge test: "r19" (``cut_bridges``, the 1-ring strip of faces whose
    corners are near the body, in two groups, accidental at two corners), "r26" (``supported_bridges``: only
    crossing faces with both groups within ``tau_near`` of every corner, and their 1-ring) or "parts"
    (``part_contact_bridges``, after Mueller et al. 2021); "mincut*" (``contact_cut.RULES``) hand the whole
    contact decision to ``contact_cut.skin_cut`` (``veto`` and ``cut`` do not apply). With "r26" and "parts" the weights are solved with
    non-negative conductances, and after a cut cap vertices are known, with the weights of the closest point
    on their own group (same side); with "r19" caps are unknown and re-anchored afterwards. The solve always
    runs on the mesh used for posing (after the cut and caps).
    Unknown vertices in a component without any known vertex keep the closest-body-point weights.
    """
    V_body, F_body = as_np(body.verts), body.faces
    X = as_np(X)
    if method == "knn":
        return X, F, knn_weights(X, V_body, W_body), {}
    if method == "abd":
        _, _, info = gated_weights(X, F, V_body, F_body, W_body, contact=False, tau_d=tau_d, tau_n=tau_n)
        W, info["confident"] = abd_weights(X, F, V_body, F_body, W_body)
        return X, F, W, info

    contact = contact and method == "ours"
    if contact and rule.startswith("mincut"):     # minimum s-t cut in the contact zones (contact_cut.py)
        from .contact_cut import RULES, skin_cut
        return skin_cut(X, F, body, W_body, tau_d=tau_d, tau_n=tau_n, delta_c=delta_c, rest_margin=rest_margin,
                        cap_edge=cap_edge, order=order, **{"tau_near": tau_near, **RULES[rule]})
    V_rest = rest_vertices(body, W_body) if contact else None
    W, conf, info = gated_weights(X, F, V_body, F_body, W_body, V_rest, tau_d, tau_n,
                                  contact=contact, delta_c=delta_c, rest_margin=rest_margin)
    if method == "nearest":
        return X, F, W, info
    if contact and not veto:
        conf = info["gate"].copy()
        info["ambiguous"] = np.zeros(len(X), bool)

    same_side = contact and cut and rule != "r19"
    if contact and cut:
        if rule == "r19":
            X2, F2, patch, G2 = cut_bridges(X, F, info["group"], info["P"], info["P_rest"],
                                             info["dist"] < tau_d, rest_margin)
        else:
            if rule == "r26":
                bridge = supported_bridges(F, info, tau_near, rest_margin)
            elif rule == "parts":
                bridge = part_contact_bridges(F, info, info["dist"] < tau_d, V_rest, F_body)
            else:
                raise ValueError(f"unknown contact rule {rule}")
            info["n_bridge"], info["bridge"] = int(bridge.sum()), F[bridge]
            X2, F2, patch, G2 = remove_bridges(X, F, info["group"], bridge)
        if patch.any() or len(F2) != len(F):
            n0 = len(X)
            if patch.any() and cap_edge > 0:
                X2, F2, par = subdivide(X2, F2, cap_edge)
                patch, G2 = np.resize(patch, len(X2)), np.resize(G2, len(X2))
                for k, (a, b) in enumerate(par, len(X2) - len(par)):
                    patch[k] = patch[a] or patch[b]
                    G2[k] = G2[a] if patch[a] else G2[b]
            if patch.any():
                X2 = conform_caps(X2, F2, patch, G2, info["dist"], V_body, F_body, W_body)
            if same_side:
                new = own_group_closest(X2[n0:], G2[n0:], V_body, F_body, W_body)
                for key, val in zip(("dist", "fid", "bary", "closest"), new):
                    info[key] = np.concatenate([info[key], val], 0)
                info["ambiguous"] = np.concatenate([info["ambiguous"], np.zeros(len(X2) - n0, bool)])
                conf = np.concatenate([conf, np.ones(len(X2) - n0, bool)])
            else:
                conf = np.concatenate([conf, np.zeros(len(X2) - n0, bool)])
                for key in ("dist", "fid", "bary", "closest", "ambiguous"):
                    info[key] = recompute_info(info, key, X2, n0, V_body, F_body)
            info["group"] = G2
            W_new = (W_body[F_body[info["fid"][n0:]]] * info["bary"][n0:, :, None]).sum(1)
            W = np.concatenate([W, W_new], 0)
            info["patch"] = patch
            X, F = X2, F2
    fallback = W.copy()
    W = inpaint(X, F, W, conf, fallback=fallback, order=order, nonneg=contact and rule != "r19")
    if contact and info["ambiguous"].any():
        reanchor(X, W, info, V_body, F_body, W_body, info["ambiguous"])
    info["confident"] = conf
    return X, F, W, info


def recompute_info(info, key, X2, n0, V_body, F_body):
    old = info[key]
    if len(X2) == n0:
        return old
    d, fid, bary, C = closest_on_mesh(X2[n0:], V_body, F_body)
    extra = {"dist": d, "fid": fid, "bary": bary, "closest": C,
             "ambiguous": np.ones(len(X2) - n0, bool)}[key]
    return np.concatenate([old, extra], 0)
