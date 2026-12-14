"""Contact topology as a minimum s-t vertex cut.

Zone of a part pair (a, b): shell vertices within ``tau_near`` of the posed body surface of both parts where their
contact is accidental (the closest body points are more than ``rest_margin`` further apart at rest than posed).
For every connected component K of a zone, the region R is K plus its 1-ring; the terminals are the 1-ring vertices
whose nearest part is a (sources) or b (sinks). Vertices of K cost the mean length of their edges, every other vertex
and every edge is uncuttable. A link between two 1-ring vertices counts only where the a-b contact is accidental at
both ends (shell spanning the contact without being squeezed by it, like a skirt panel); at an anatomical junction
(the armpit end of a fused band) it says nothing about the band and is left out. One max-flow per component gives
three outcomes:

  * finite cut: the minimum vertex separator C of the terminals inside K (a false bridge). The faces with a corner in
    C are deleted and the holes capped per part and side, so the two sides are joined only through anatomical
    junctions;
  * infinite cut (the terminals are joined by accidental-contact shell outside K) or a missing side: the topology
    is kept;
  * outside every zone: the gated closest-point attachment is trusted.

Zone vertices are withheld (unknowns of the weight solve, re-anchored afterwards). The weights are solved on the mesh
after the cut with non-negative conductances, so every unknown row is a convex combination of the known rows of its
own component; components without a known vertex keep their own-group closest-body weights.

Variants (``RULES``): the contact may be called accidental from the rest-pose geodesic between the two closest body
points (``t_geo``, after Mueller et al. 2021) instead of their rest-pose distance; rim links may be dropped; and a
finite cut may delete the whole bridge band (faces with a corner in the zone component touching both parts) instead of
the separator faces only. Every deleted face still has a corner in the zone.
"""
import igl
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra, maximum_flow
from scipy.spatial import cKDTree

from .geometry import as_np, closest_on_mesh, face_normals, smooth_normals, subdivide, unique_rows
from .skinning import (conform_caps, gated_weights, inpaint, joint_to_group, own_group_closest,
                       reanchor, rest_vertices)

# Nine parts: the torso and, per limb, the proximal and the distal segment (forearm with hand, shin with foot).
PARTS9 = {0: [0, 3, 6, 9, 12, 13, 14, 15, 22, 23, 24], 1: [16], 2: [18, 20] + list(range(25, 40)),
          3: [17], 4: [19, 21] + list(range(40, 55)), 5: [1], 6: [4, 7, 10], 7: [2], 8: [5, 8, 11]}
PART9_TO_GROUP = np.array([0, 1, 1, 2, 2, 3, 3, 4, 4])
UNIT = 1e-4                                       # capacities are integers in units of 0.1 mm
# contact rule -> skin_cut options (R27B: mincut, mincut9; R28B: geodesic evidence, 5 / 10 cm proximity, band)
RULES = {"mincut": {}, "mincut9": {"parts": 9},
         "mincut_geo": {"t_geo": 0.30, "tau_near": 0.05, "band": True},
         "mincut_geob": {"t_geo": 0.30, "tau_near": 0.05, "band": True, "links": False},
         "mincut_geo20": {"t_geo": 0.20, "tau_near": 0.05, "band": True, "links": False},
         "mincut_geo20w": {"t_geo": 0.20, "tau_near": 0.10, "band": True, "links": False}}


def joint_parts(parts):
    """Part of each of the 55 joints: the five kinematic groups or the nine parts."""
    if parts == 5:
        return joint_to_group()
    j = np.zeros(55, np.int64)
    for p, joints in PARTS9.items():
        j[joints] = p
    return j


def part_info(X, F, V_body, F_body, W_body, V_rest, jpart, tau_d=0.05):
    """Per vertex and part: distance D to the posed body faces of the part, closest point P and its rest-pose
    image R; and the nearest part among faces facing the same way as the vertex (as in ``gated_weights``)."""
    X, V_body, W_body = as_np(X), as_np(V_body), as_np(W_body)
    g = jpart[W_body.argmax(1)][F_body]
    fpart = np.where((g[:, 0] == g[:, 1]) | (g[:, 0] == g[:, 2]), g[:, 0],
                     np.where(g[:, 1] == g[:, 2], g[:, 1], g.min(1)))
    n, npart = len(X), int(jpart.max()) + 1
    n_x = smooth_normals(X, F)
    D = np.full((n, npart), np.inf)
    Dfacing = np.full((n, npart), np.inf)
    P, R = np.zeros((n, npart, 3)), np.zeros((n, npart, 3))
    for p in range(npart):
        sub = F_body[fpart == p]
        if len(sub):
            d, f, bary, P[:, p] = closest_on_mesh(X, V_body, sub)
            R[:, p] = np.einsum("nk,nka->na", bary, V_rest[sub[f]])
            D[:, p] = d
            Dfacing[:, p] = np.where((n_x * face_normals(V_body, sub)[f]).sum(1) > 0, d, np.inf)
    none = Dfacing.min(1) > D.min(1) + tau_d
    Dfacing[none] = D[none]
    return {"group": Dfacing.argmin(1), "D": D, "P": P, "R": R}


def geodesic_test(V_rest, F_body, R, t_geo):
    """acc(a, b, idx): the rest-pose geodesic between the closest points of parts a and b (R, rest images) of the
    vertices idx is at least t_geo (edge graph of the rest body, between their nearest body vertices)."""
    E = unique_rows(np.sort(np.concatenate([F_body[:, [0, 1]], F_body[:, [1, 2]], F_body[:, [2, 0]]]), 1))
    G = sp.coo_matrix((np.linalg.norm(V_rest[E[:, 0]] - V_rest[E[:, 1]], axis=1), (E[:, 0], E[:, 1])),
                      shape=(len(V_rest),) * 2).tocsr()
    tree = cKDTree(V_rest)

    def acc(a, b, idx):
        ia, ib = tree.query(R[idx, a])[1], tree.query(R[idx, b])[1]
        out = np.ones(len(idx), bool)
        src, inv = np.unique(ia, return_inverse=True)
        for s in range(0, len(src), 256):
            D = dijkstra(G, directed=False, indices=src[s:s + 256], limit=t_geo)
            sel = (inv >= s) & (inv < s + 256)
            out[sel] = D[inv[sel] - s, ib[sel]] >= t_geo          # beyond the limit: inf
        return out
    return acc


def adjacency(F, n):
    E = unique_rows(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1))
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n))
    return (A + A.T).tocsr()


def region_graph(A, nodes, weak):
    """A restricted to ``nodes`` (index array), without the edges whose two ends are both ``weak`` (mask over nodes)."""
    B = A[nodes][:, nodes].tocoo()
    keep = ~(weak[B.row] & weak[B.col])
    return sp.csr_matrix((B.data[keep], (B.row[keep], B.col[keep])), shape=B.shape)


def min_vertex_cut(A, K, N, S, T, cap, weak=None):
    """Minimum-capacity set C of vertices of K separating S from T in the graph A restricted to K + N, where an edge
    between two ``weak`` vertices of N (mask over N) is no link.

    ``cap``: integer capacities of K. Returns None when S and T are joined without passing through K (no finite
    separator exists), else the boolean mask of C over K and the source side (mask over K + N: reachable from S
    after the cut)."""
    weak = np.zeros(len(N), bool) if weak is None else weak
    _, lab = connected_components(region_graph(A, N, weak), directed=False)
    inS, inT = np.isin(N, S), np.isin(N, T)
    if np.intersect1d(lab[inS], lab[inT]).size:
        return None
    R = np.concatenate([K, N])
    m, k = len(R), len(K)
    inf = int(cap.sum()) + 1
    c = np.r_[cap, np.full(len(N), inf)]
    AR = sp.triu(region_graph(A, R, np.r_[np.zeros(k, bool), weak]), 1).tocoo()
    u, v = AR.row, AR.col
    s, t = 2 * m, 2 * m + 1
    loc = np.arange(k, m)
    rows = np.r_[2 * np.arange(m), 2 * u + 1, 2 * v + 1, np.full(inS.sum(), s), 2 * loc[inT] + 1]
    cols = np.r_[2 * np.arange(m) + 1, 2 * v, 2 * u, 2 * loc[inS], np.full(inT.sum(), t)]
    vals = np.r_[c, np.full(2 * len(u) + inS.sum() + inT.sum(), inf)].astype(np.int32)
    G = sp.csr_matrix((vals, (rows, cols)), shape=(2 * m + 2, 2 * m + 2))
    res = maximum_flow(G, s, t)
    flow = getattr(res, "flow", None)
    if flow is None:
        flow = res.residual
    resid = (G.astype(np.int64) - sp.csr_matrix(flow).astype(np.int64)).tocsr()
    resid.data[resid.data < 0] = 0
    resid.eliminate_zeros()
    seen = np.zeros(2 * m + 2, bool)
    seen[breadth_first_order(resid, s, directed=True, return_predecessors=False)] = True
    cut = seen[2 * np.arange(k)] & ~seen[2 * np.arange(k) + 1]
    assert int(cap[cut].sum()) == int(res.flow_value)
    return cut, seen[2 * np.arange(m) + 1]


def zone_cut(X, F, pinfo, tau_near=0.03, rest_margin=0.03, links=True, band=False):
    """Zones, cut vertices, a side label (equal labels: the same side of every cut region holding the vertex; 0
    outside all) and one record per zone component (pair, size, terminals, outcome, cut value; with ``band``, the
    bridge band of a cut component: faces with a corner in it whose corners carry both parts).

    The contact is accidental where the closest points are ``rest_margin`` further apart at rest than posed, or,
    when ``pinfo`` holds a geodesic test "geo" (``geodesic_test``), where that test holds. Without ``links`` no rim
    edge counts as a link."""
    n = len(X)
    used = np.zeros(n, bool)
    used[F.ravel()] = True
    A = adjacency(F, n)
    deg = np.asarray(A.sum(1)).ravel().clip(1)
    Ac = A.tocoo()
    length = np.bincount(Ac.row, np.linalg.norm(X[Ac.row] - X[Ac.col], axis=1), n) / deg
    cap_all = np.maximum(np.rint(length / UNIT), 1).astype(np.int64)
    D, P, R, grp = pinfo["D"], pinfo["P"], pinfo["R"], pinfo["group"]
    geo = pinfo.get("geo")
    zones = {}
    for a in range(D.shape[1]):
        for b in range(a + 1, D.shape[1]):
            near = used & (np.maximum(D[:, a], D[:, b]) <= tau_near)
            if geo is None:
                acc = np.linalg.norm(R[:, a] - R[:, b], axis=1) > np.linalg.norm(P[:, a] - P[:, b], axis=1) + rest_margin
                done = np.ones(n, bool)
            else:
                acc, done = np.zeros(n, bool), near.copy()
                if near.any():
                    acc[near] = geo(a, b, np.where(near)[0])
            Z = near & acc
            if Z.any():
                zones[a, b] = Z, acc, done
    zone = np.zeros(n, bool)
    for Z, _, _ in zones.values():
        zone |= Z
    cut, side, recs = np.zeros(n, bool), np.zeros(n, np.int64), []
    for (a, b), (Z, acc, done) in zones.items():
        zi = np.where(Z)[0]
        _, lab = connected_components(A[zi][:, zi], directed=False)
        for c in range(lab.max() + 1):
            K = zi[lab == c]
            N = np.setdiff1d(A[K].indices, K)
            N = N[~Z[N]]
            S, T = N[grp[N] == a], N[grp[N] == b]
            # a rim link is evidence that a and b are really joined only between shell vertices of a or b that
            # span the accidental contact without being squeezed by any (a skirt panel); not at an anatomical
            # junction (the armpit end of a fused band), not through other zones or other parts
            new = N[~done[N]]
            if len(new):
                acc[new], done[new] = geo(a, b, new), True
            weak = ~acc[N] | zone[N] | ((grp[N] != a) & (grp[N] != b)) | (not links)
            rec = {"pair": (a, b), "size": len(K), "K": K, "N": N, "S": S, "T": T, "weak": N[weak],
                   "outcome": "kept", "value": 0.0}
            if len(S) and len(T):
                out = min_vertex_cut(A, K, N, S, T, cap_all[K], weak)
                if out is None:
                    rec["outcome"] = "joined"
                else:
                    C, src = out
                    rec.update(outcome="cut", value=float(cap_all[K][C].sum() * UNIT), cut=K[C])
                    cut[K[C]] = True
                    if band:
                        inK = np.zeros(n, bool)
                        inK[K] = True
                        gf = grp[F]
                        rec["band"] = np.where(inK[F].any(1) & (gf == a).any(1) & (gf == b).any(1))[0]
                    bit = np.zeros(n, np.int64)
                    bit[np.r_[K, N][src]] = 1
                    side = np.unique(np.c_[side, bit], axis=0, return_inverse=True)[1].ravel()
            recs.append(rec)
    return zone, cut, side, recs


def leaks(F, recs, n, patch):
    """Cut components whose source and sink terminals are still joined in the final mesh F by a path inside the
    region (minus the cut) and the caps, rim links between weak vertices (anatomical junctions) excluded as in the
    cut. Must be 0 (the cut separates them and every cap closes one side's loop)."""
    A = adjacency(F, n)
    bad = 0
    for r in recs:
        if r["outcome"] != "cut":
            continue
        reg = np.union1d(np.setdiff1d(np.r_[r["K"], r["N"]], r["cut"]), np.where(patch)[0])
        _, lab = connected_components(region_graph(A, reg, np.isin(reg, r["weak"])), directed=False)
        bad += bool(np.intersect1d(lab[np.isin(reg, r["S"])], lab[np.isin(reg, r["T"])]).size)
    return bad


def cap_sides(V, F, label, skip, rings=2, max_loop=2000):
    """Close every new boundary loop with one cap per label (part and side of the cut), made of that label's loop
    vertices in loop order, as concentric rings around their centroid (as ``skinning.fill_holes``). The gaps left
    between caps of different labels stay open, so a cap never joins the two sides of a cut."""
    newV, newL, newF = [], [], [F]
    for loop in igl.all_boundary_loop(F):
        loop = np.asarray(loop)
        if len(loop) < 3 or len(loop) > max_loop or skip[loop].any():
            continue
        for l in np.unique(label[loop]):
            ring = loop[label[loop] == l]
            if len(ring) < 3:
                continue
            if len(ring) == 3:
                newF.append(ring[None])
                continue
            center, outer = V[ring].mean(0), ring
            for t in np.arange(1, rings + 1) / (rings + 1):
                inner = len(V) + len(newV) + np.arange(len(ring))
                newV.extend((1 - t) * V[ring] + t * center)
                newL.extend([l] * len(ring))
                newF.append(np.stack([outer, inner, np.roll(outer, -1)], 1))
                newF.append(np.stack([np.roll(outer, -1), inner, np.roll(inner, -1)], 1))
                outer = inner
            newV.append(center)
            newL.append(l)
            newF.append(np.stack([outer, np.full(len(ring), len(V) + len(newV) - 1), np.roll(outer, -1)], 1))
    V2 = np.concatenate([V] + ([np.stack(newV)] if newV else []), 0)
    L2 = np.concatenate([label, np.asarray(newL, np.int64)])
    F2, _ = igl.bfs_orient(np.concatenate(newF, 0))
    return V2, F2, np.arange(len(V2)) >= len(V), L2


def skin_cut(X, F, body, W_body, parts=5, tau_d=0.05, tau_n=0.5, delta_c=0.02, rest_margin=0.03, tau_near=0.03,
             cap_edge=0.0, order=1, t_geo=None, links=True, band=False):
    """Skinning weights with the min-cut contact rule; same outputs as ``skinning.skin`` (X, F, W, info).
    ``t_geo``: geodesic evidence of accidental contact (``geodesic_test``); ``links``, ``band``: see ``zone_cut``."""
    V_body, F_body, W_body = as_np(body.verts), body.faces, as_np(W_body)
    X = as_np(X)
    F = np.asarray(F, np.int64)
    n0 = len(X)
    V_rest = rest_vertices(body, W_body)
    W, _, info = gated_weights(X, F, V_body, F_body, W_body, V_rest, tau_d, tau_n, contact=True,
                               delta_c=delta_c, rest_margin=rest_margin)
    conf = info["gate"].copy()
    if parts == 5:
        pinfo = {"group": info["group"], "D": info["dgrp"], "P": info["P"], "R": info["P_rest"]}
    else:
        pinfo = part_info(X, F, V_body, F_body, W_body, V_rest, joint_parts(parts), tau_d)
    if t_geo:
        pinfo["geo"] = geodesic_test(V_rest, np.asarray(F_body, np.int64), pinfo["R"], t_geo)
    zone, cut, side, recs = zone_cut(X, F, pinfo, tau_near, rest_margin, links, band)
    gone = cut[F].any(1)
    for r in recs:
        gone[r.get("band", [])] = True
    info.update(zone=zone, cut_verts=cut, n_bridge=int(gone.sum()), bridge=F[gone],
                deleted_outside_zone=int((gone & ~zone[F].any(1)).sum()),
                zone_outcomes={o: sum(r["outcome"] == o for r in recs) for o in ("cut", "joined", "kept")})
    group = info["group"]
    if gone.any():
        E0 = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
        e0, c0 = unique_rows(E0, return_counts=True)
        open0 = np.zeros(n0, bool)
        open0[e0[c0 == 1].ravel()] = True
        pair, lab = np.unique(np.c_[pinfo["group"], side], axis=0, return_inverse=True)
        X2, F2, patch, L2 = cap_sides(X, F[~gone], lab.ravel(), open0)   # caps per part and side
        L2 = pair[L2, 0]
        if patch.any() and cap_edge > 0:
            X2, F2, par = subdivide(X2, F2, cap_edge)
            patch, L2 = np.resize(patch, len(X2)), np.resize(L2, len(X2))
            for k, (a, b) in enumerate(par, len(X2) - len(par)):
                patch[k] = patch[a] or patch[b]
                L2[k] = L2[a] if patch[a] else L2[b]
        G2 = L2 if parts == 5 else PART9_TO_GROUP[L2]
        G2[:n0] = group
        if patch.any():
            X2 = conform_caps(X2, F2, patch, G2, info["dist"], V_body, F_body, W_body)
        new = own_group_closest(X2[n0:], G2[n0:], V_body, F_body, W_body)
        for key, val in zip(("dist", "fid", "bary", "closest"), new):
            info[key] = np.concatenate([info[key], val], 0)
        W = np.concatenate([W, np.einsum("nk,nkj->nj", new[2], W_body[F_body[new[1]]])], 0)
        conf = np.concatenate([conf, np.ones(len(X2) - n0, bool)])
        info["group"], info["patch"] = G2, patch
        X, F = X2, F2
        info["leaks"] = leaks(F, recs, len(X), patch)
    else:
        info["leaks"] = 0
    withheld = np.zeros(len(X), bool)
    withheld[:n0] = zone
    conf &= ~withheld
    info["ambiguous"] = withheld
    _, fid, bary, _ = own_group_closest(X, info["group"], V_body, F_body, W_body)
    fallback = np.einsum("nk,nkj->nj", bary, W_body[F_body[fid]])
    W = inpaint(X, F, W, conf, fallback=fallback, order=order, nonneg=True)
    if withheld.any():
        reanchor(X, W, info, V_body, F_body, W_body, withheld)
    info["confident"] = conf
    return X, F, W, info
