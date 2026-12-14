"""Score Make-It-Animatable (rig_mia.py) as a re-posing baseline with the protocols of eval_cape.py,
eval_4ddress.py and eval_wild.py.

MIA predicts a Mixamo skeleton (52 bones) and skinning weights for the source mesh. Every Mixamo bone has
an SMPL-X joint of the same name. The rig is posed with the change of each joint's world rotation between
the source and target SMPL-X bodies (the bodies ours is driven by), by forward kinematics over MIA's own
joint positions, then linear blend skinning with MIA's weights. MIA is trained on upright characters facing
+z, so it rigs each mesh in the rest frame of the source body's pelvis (y up, facing +z). Pairs, frames, alignment and metrics are
the protocol script's own evaluate function. Two rows, as for ECON's avatarizer: "mia" with MIA's
skeleton and "mia_bodyJ" with MIA's weights on the joints of the fitted body.

    python scripts/eval_mia.py export --econ <out>/econ --smplx <models> --out <dir>    # meshes for rig_mia.py
    MIA_SET=cape MIA_RIG=<rig_mia.py outputs> python <repo>/scripts/eval_mia.py eval <eval_cape.py eval args>
    MIA_SET=4ddress MIA_RIG=<...> python <repo>/scripts/eval_mia.py eval <eval_4ddress.py eval args>
    MIA_SET=wild MIA_RIG=<...> python scripts/eval_mia.py <eval_wild.py args>
"""
import importlib
import os
import os.path as osp
import sys
from glob import glob

import numpy as np
import torch
import trimesh

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from repose import econ_io as E  # noqa: E402

SMPLX_OF = {"Hips": 0, "Spine": 3, "Spine1": 6, "Spine2": 9, "Neck": 12, "Head": 15}
for _s, _side in (("Left", 0), ("Right", 1)):
    SMPLX_OF.update({f"{_s}Shoulder": 13 + _side, f"{_s}Arm": 16 + _side, f"{_s}ForeArm": 18 + _side,
                     f"{_s}Hand": 20 + _side, f"{_s}UpLeg": 1 + _side, f"{_s}Leg": 4 + _side,
                     f"{_s}Foot": 7 + _side, f"{_s}ToeBase": 10 + _side})
    for _k, _f in enumerate(("Index", "Middle", "Pinky", "Ring", "Thumb")):    # SMPL-X hand joint order
        for _i in range(3):
            SMPLX_OF[f"{_s}Hand{_f}{_i + 1}"] = 25 + 15 * _side + 3 * _k + _i

_rig = {}


def load_rig():
    if not _rig:
        name = sys.argv[sys.argv.index("--name") + 1]
        r = np.load(osp.join(os.environ["MIA_RIG"], name + ".npz"))
        _rig.update(W=r["weights"].astype(np.float64), J=r["joints"].astype(np.float64), parents=r["parents"],
                    idx=[SMPLX_OF[str(n).split(":")[-1]] for n in r["names"]])
    return _rig


def pose_rig(X, src, tgt, body_joints=False):
    """X posed from src to tgt with MIA's weights and skeleton (or the body's joints); also the weights on
    SMPL-X joints."""
    r = load_rig()
    assert len(r["W"]) == len(X)
    D = (tgt.G @ torch.linalg.inv(src.G)).double().numpy()[r["idx"]]
    G0 = src.G[0].double().numpy()
    R, J = D[:, :3, :3], r["J"] @ G0[:3, :3].T + G0[:3, 3]      # joints from the pelvis frame to the body frame
    if body_joints:
        J = src.joints.double().numpy()[r["idx"]]
    Jn = np.empty_like(J)
    for b, pa in enumerate(r["parents"]):
        assert pa < b
        Jn[b] = R[b] @ J[b] + D[b, :3, 3] if pa < 0 else Jn[pa] + R[pa] @ (J[b] - J[pa])
    t = Jn - np.einsum("bij,bj->bi", R, J)          # bone b: x -> R_b x + t_b
    M = (r["W"] @ R.reshape(-1, 9)).reshape(-1, 3, 3)
    Y = np.einsum("vij,vj->vi", M, X) + r["W"] @ t
    W55 = np.zeros((len(X), 55))
    W55[:, r["idx"]] = r["W"]
    return Y, W55


def repose(X, F, src, tgt, W, cfg):
    Y, W55 = pose_rig(np.asarray(X, np.float64), src, tgt, cfg == "bodyJ")
    return Y, F, {"X": X, "weights": W55}


def export(econ, smplx, out):
    os.makedirs(out, exist_ok=True)
    for path in sorted(glob(osp.join(econ, "obj", "*_0_full.obj"))):
        name = osp.basename(path)[:-len("_0_full.obj")]
        if not osp.exists(osp.join(out, name + ".obj")):
            X, F, p = E.load_reconstruction(osp.join(econ, "obj"), name)
            G0 = E.source_body(E.model_for(p, smplx), p).G[0].double().numpy()
            trimesh.Trimesh((X - G0[:3, 3]) @ G0[:3, :3], F, process=False).export(osp.join(out, name + ".obj"))


def main():
    if sys.argv[1] == "export":
        return export(*(sys.argv[sys.argv.index(k) + 1] for k in ("--econ", "--smplx", "--out")))
    mod = importlib.import_module({"cape": "eval_cape", "4ddress": "eval_4ddress", "wild": "eval_wild"}[
        os.environ["MIA_SET"]])
    mod.PRESETS, mod.repose, mod.__file__ = {"mia": None, "mia_bodyJ": "bodyJ"}, repose, osp.abspath(__file__)
    if "--methods" not in sys.argv:
        sys.argv += ["--methods", *mod.PRESETS]
    mod.main()


if __name__ == "__main__":
    main()
