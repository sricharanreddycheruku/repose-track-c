"""Rig source meshes with Make-It-Animatable (Guo et al., CVPR 2025; github.com/jasongzy/Make-It-Animatable).

Runs the stages of the authors' demo (app.py: prepare_input, preprocess, infer, vis) with the demo's default
settings: no finger bones, weight post-processing on, no normal input. Run with MIA's own environment:

    python scripts/rig_mia.py --mia <Make-It-Animatable checkout> --meshes <dir of .obj> --out <dir>

Writes <name>.npz per mesh: ``weights`` (V, 52) over the Mixamo bones for the mesh's vertices in file order
(rows sum to 1), ``joints`` (52, 3) bone heads in the mesh's frame, ``parents`` (52,), ``names`` and ``time``.
"""
import argparse
import os
import os.path as osp
import sys
import time
from glob import glob

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mia", required=True)
    ap.add_argument("--meshes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meshes, out = osp.abspath(a.meshes), osp.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, osp.abspath(a.mia))
    import app
    app.init_models()
    for k in ("state", "output_joints_coarse", "output_normed_input", "output_sample", "output_joints", "output_bw",
              "output_rest_lbs"):     # UI components the demo stages return their outputs under
        setattr(app, k, object())
    app.gr.Info = app.gr.Warning = print      # no UI to show messages in
    names = app.BONES_IDX_DICT.keys()
    parents = np.asarray(app.KINEMATIC_TREE.parent_indices)
    for path in sorted(glob(osp.join(meshes, "*.obj"))):
        name = osp.basename(path)[:-4]
        dst = osp.join(out, name + ".npz")
        if osp.exists(dst):
            continue
        t = time.time()
        db = app.DB()
        app.prepare_input(path, db=db, export_temp=True)
        V0 = np.array(db.mesh.vertices)      # trimesh may merge duplicate vertices on load
        app.preprocess(db)
        app.infer(False, db)
        app.vis(True, "LeftArm", True, db)
        J = db.global_transform.inverse().transform_points(torch.from_numpy(db.joints).float()[None])[0].numpy()
        W = np.asarray(db.bw, np.float64)
        W = W / W.sum(1, keepdims=True)
        X = trimesh.load(path, process=False).vertices
        W = W[cKDTree(V0).query(X)[1]]
        np.savez(dst, weights=W.astype(np.float32), joints=J, parents=parents, names=np.array(list(names)),
                 time=time.time() - t)
        print("done", name, f"{time.time() - t:.1f}s", flush=True)
        app.clear(db)


if __name__ == "__main__":
    main()
