"""Stage 1 body refinement: fit SMPL-X to each image and write it where ECON expects it.

Run from the ECON root with the econ environment active:
    python <repo>/scripts/refine_body.py --images <dir> --out <out> --mhmr <dir from run_mhmr.py> \
        --terms silhouette,joint,normal --steps 150 --w_pose 1.0 --w_shape 0.01

``<out>/econ/obj/<name>_smpl_00.{obj,npy}`` is exactly what apps/infer.py writes after its own body
fit, so ECON run with ``force_smpl_optim: False`` (configs/econ_refined.yaml) reconstructs from it, and
the evaluation scripts read it like any other fit. ``--mhmr none`` keeps ECON's start (PIXIE) and
only changes the optimisation. ``--steps 0`` writes the initialisation alone. Overlays of the body on
the input crop go to ``<out>/bodyfit_png``. Images with an existing fit are skipped.
"""
import argparse
import json
import logging
import os
import os.path as osp
import sys
import time
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("lightning").setLevel(logging.ERROR)
logging.getLogger("trimesh").setLevel(logging.ERROR)

import numpy as np
import torch
import torchvision
import trimesh

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, ".")
from repose import bodyfit as BF  # noqa: E402

# output frames of the loop relative to the regressor's camera frame (x right, y down, z forward);
# the one with the smallest landmark residual is used
CONVENTIONS = {"cam": (1, 1, 1), "xz": (-1, 1, -1), "yz": (1, -1, -1), "xy": (-1, -1, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mhmr", default="none", help="folder of run_mhmr.py outputs, or none")
    ap.add_argument("--terms", default="silhouette,joint,normal")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--w_pose", type=float, default=1.0)
    ap.add_argument("--w_shape", type=float, default=0.01)
    ap.add_argument("--w_sil", type=float, default=1.0)
    ap.add_argument("--w_joint", type=float, default=1.0)
    ap.add_argument("--w_normal", type=float, default=1.0)
    ap.add_argument("--sil_mode", default="abs", choices=["abs", "inside"],
                    help="abs: ECON's symmetric silhouette; inside: only body pixels outside the person mask")
    ap.add_argument("--shape_to_init", type=int, default=0, help="shape prior towards the initial estimate")
    ap.add_argument("--freeze_shape", type=int, default=0, help="hold the shape at the initial estimate (not optimised)")
    ap.add_argument("--learn_scale", type=int, default=1, help="also optimise the camera scale")
    ap.add_argument("--cfg", default="./configs/econ.yaml")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--normal_every", type=int, default=1, help="rerun the normal network every k steps")
    ap.add_argument("--early_stop", type=float, default=0.0, help="stop when the loss falls < e over 10 steps")
    ap.add_argument("--fast_raster", type=int, default=1, help="coarse-to-fine rasterisation in the fitting loop (0: test every face)")
    ap.add_argument("--names", default="", help="comma-separated subset of image names")
    a = ap.parse_args()

    from apps.Normal import Normal
    from lib.common.config import cfg
    from lib.dataset.mesh_util import SMPLX
    from lib.dataset.TestDataset import TestDataset
    from lib.net.geometry import rot6d_to_rotmat, rotation_matrix_to_angle_axis

    cfg.merge_from_file(a.cfg)
    cfg.merge_from_file("./lib/pymafx/configs/pymafx_config.yaml")
    dev = torch.device(f"cuda:{a.gpu}")
    cfg.merge_from_list(["test_gpus", [a.gpu], "mcube_res", 512, "clean_mesh", True, "test_mode", True,
                         "batch_size", 1])
    cfg.freeze()
    normal_net = Normal.load_from_checkpoint(cfg=cfg, checkpoint_path=cfg.normal_path, map_location=dev,
                                             strict=False).to(dev)
    normal_net.netG.eval()
    econ_smpl = SMPLX()
    pairs = torch.as_tensor(np.asarray(econ_smpl.ghum_smpl_pairs)).long()
    dataset = TestDataset({"image_dir": a.images, "seg_dir": None, "use_seg": True, "hps_type": cfg.bni.hps_type,
                           "vol_res": cfg.vol_res, "single": True}, dev)
    ids45 = dataset.smpl_data.smpl_joint_ids_45_pixie
    if a.fast_raster:
        BF.fast_raster(dataset.render)
    terms = tuple(t for t in a.terms.split(",") if t)
    obj_dir, png_dir = osp.join(a.out, "econ", "obj"), osp.join(a.out, "bodyfit_png")
    os.makedirs(obj_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)
    only = set(filter(None, a.names.split(",")))
    log = {}

    for data in dataset:
        name = data["name"]
        if only and name not in only:
            continue
        path = osp.join(obj_dir, f"{name}_smpl_00.npy")
        if osp.exists(path):
            continue
        exp = data["exp"].to(dev)
        jaw, lh, rh = (data[k].to(dev) for k in ("jaw_pose", "left_hand_pose", "right_hand_pose"))

        def smpl_forward(betas, pose, orient):
            return dataset.smpl_model(shape_params=betas, expression_params=exp, body_pose=pose,
                                      global_pose=orient, jaw_pose=jaw, left_hand_pose=lh,
                                      right_hand_pose=rh)

        orient6, pose6 = data["global_orient"].to(dev), data["body_pose"].to(dev)
        betas = data["betas"].to(dev)
        scale, trans = data["scale"].to(dev), data["trans"].to(dev)
        info = {"init": "pixie"}
        lmk = data["landmark"]
        if a.mhmr != "none" and osp.exists(osp.join(a.mhmr, name + ".npz")):
            m = np.load(osp.join(a.mhmr, name + ".npz"))
            rv = torch.as_tensor(m["rotvec"], dtype=torch.float32)
            R = BF.rotvec_to_rotmat(rv)                       # (53, 3, 3), camera frame
            nb = betas.shape[-1]
            b = torch.zeros(1, nb, device=dev)
            k = min(nb, m["shape"].size)
            b[0, :k] = torch.as_tensor(m["shape"].reshape(-1)[:k], dtype=torch.float32)
            best = None
            for tag, sg in CONVENTIONS.items():
                o6 = BF.to_rot6d(BF.change_frame(R[0:1], sg)).view(1, 1, 6).to(dev)
                p6 = BF.to_rot6d(R[1:22]).view(1, 21, 6).to(dev)
                with torch.no_grad():
                    _, _, J = smpl_forward(b, rot6d_to_rotmat(p6.view(-1, 6)).view(1, 21, 3, 3),
                                           rot6d_to_rotmat(o6.view(-1, 6)).view(1, 1, 3, 3))
                J = (J * torch.tensor([1.0, 1.0, -1.0], device=dev))[0, ids45][pairs[:, 1]].cpu()
                L, w = lmk[0, pairs[:, 0], :2], lmk[0, pairs[:, 0], -1]
                s, t = BF.ortho_fit(J, L, w)
                res = float(((((J[:, :2] + t) * s + 1) * 0.5 - L).norm(dim=1) * w).sum() / w.sum())
                if best is None or res < best[0]:
                    best = (res, tag, o6, p6, s, t)
            res, tag, orient6, pose6, s, t = best
            betas = b
            scale = s.view(1, 1, 1).to(dev)
            trans = torch.cat([t, torch.zeros(1)]).view(1, 1, 3).to(dev)
            info = {"init": "mhmr", "convention": tag, "landmark_residual": res}
        fit = BF.Fit(orient6, pose6, betas, trans, scale, learn_scale=bool(a.learn_scale), learn_shape=not a.freeze_shape)
        hist, timer = [], {}
        t_fit = time.time()
        if a.steps and terms:
            stage = max(a.steps * 3 // 4, 1)
            for steps, lr in ((stage, a.lr), (a.steps - stage, a.lr * 0.2)):
                if steps <= 0:
                    continue
                _, _, h = BF.run(data, fit, smpl_forward, dataset.render_normal,
                                 lambda: dataset.render.get_image(type="mask"), normal_net, pairs, ids45,
                                 rot6d_to_rotmat, terms=terms, steps=steps, lr=lr, w_pose=a.w_pose,
                                 w_shape=a.w_shape, weights={"silhouette": a.w_sil, "joint": a.w_joint, "normal": a.w_normal}, thresholds=(cfg.cloth_overlap_thres, cfg.body_overlap_thres),
                                 device=dev, sil_mode=a.sil_mode, shape_to_init=bool(a.shape_to_init),
                                 normal_every=a.normal_every, early_stop=a.early_stop, timer=timer)
                hist += h
        info["fit_seconds"], info["steps_run"] = time.time() - t_fit, len(hist)
        info["stage_seconds"] = timer
        info["scale"] = [float(scale), float(fit.scale)]
        info["n_landmarks"] = int((lmk[0, pairs[:, 0], -1] > 0.5).sum())
        info["final"] = hist[-1] if hist else None
        info["first"] = hist[0] if hist else None
        log[name] = info

        n_body, n_pose = fit.pose.shape[:2]
        with torch.no_grad():
            orient = rot6d_to_rotmat(fit.orient.view(-1, 6)).view(n_body, 1, 3, 3)
            pose = rot6d_to_rotmat(fit.pose.view(-1, 6)).view(n_body, n_pose, 3, 3)
            verts, _, _ = smpl_forward(fit.betas, pose, orient)
            verts = (verts + fit.trans) * fit.scale
            faces = data["smpl_faces"]
            tn_f, _ = dataset.render_normal(verts * torch.tensor([1.0, -1.0, -1.0], device=dev), faces)
            mask_f, _ = dataset.render.get_image(type="mask")
        crop = data["img_crop"][:, :3].to(dev)
        body = (mask_f > 0.5).unsqueeze(1).float()
        edge = body * (1 - torch.nn.functional.avg_pool2d(body, 5, 1, 2).eq(1).float())
        gt = data["img_mask"].to(dev).unsqueeze(1).float()
        gt_edge = gt * (1 - torch.nn.functional.avg_pool2d(gt, 5, 1, 2).eq(1).float())
        over = crop.clone()
        over[:, 0] = torch.where(edge[:, 0] > 0, torch.ones_like(over[:, 0]), over[:, 0])
        over[:, 1] = torch.where(edge[:, 0] > 0, torch.zeros_like(over[:, 1]), over[:, 1])
        over[:, 2] = torch.where(edge[:, 0] > 0, torch.zeros_like(over[:, 2]), over[:, 2])
        over[:, 2] = torch.where(gt_edge[:, 0] > 0, torch.ones_like(over[:, 2]), over[:, 2])
        torchvision.utils.save_image(torch.cat([crop, over, (tn_f.detach() + 1) * 0.5], dim=3),
                                     osp.join(png_dir, f"{name}.png"))

        obj = trimesh.Trimesh((verts[0] * torch.tensor([1.0, -1.0, -1.0], device=dev)).cpu(),
                              faces[0].cpu(), process=False, maintains_order=True)
        obj.export(osp.join(obj_dir, f"{name}_smpl_00.obj"))
        np.save(path, {
            "betas": fit.betas[0].detach().cpu().unsqueeze(0),
            "body_pose": rotation_matrix_to_angle_axis(pose[0].detach()).cpu().unsqueeze(0),
            "global_orient": rotation_matrix_to_angle_axis(orient[0].detach()).cpu().unsqueeze(0),
            "transl": fit.trans[0].detach().cpu(),
            "expression": data["exp"][0].cpu().unsqueeze(0),
            "jaw_pose": rotation_matrix_to_angle_axis(data["jaw_pose"][0]).cpu().unsqueeze(0),
            "left_hand_pose": rotation_matrix_to_angle_axis(data["left_hand_pose"][0]).cpu().unsqueeze(0),
            "right_hand_pose": rotation_matrix_to_angle_axis(data["right_hand_pose"][0]).cpu().unsqueeze(0),
            "scale": fit.scale[0].detach().cpu(),
        }, allow_pickle=True)
        print(name, json.dumps(info), flush=True)
        torch.cuda.empty_cache()
    with open(osp.join(a.out, "bodyfit_log.json"), "a") as f:
        f.write(json.dumps(log) + "\n")


if __name__ == "__main__":
    main()
