"""LHM (Qiu et al., ICCV 2025) as an extra single-image animatable baseline for Track C.

LHM predicts 3D Gaussians attached to 40k points on the canonical SMPL-X surface and drives them
with SMPL-X skinning. It has no mesh, so the geometry used for our metrics is extracted as follows:
the canonical Gaussian centres (query point + predicted offset, neutral SMPL-X pose) are meshed once
per subject with screened Poisson reconstruction (normals from a local plane fit, oriented with the
SMPL-X vertex normals; low-density and far-from-Gaussian parts are trimmed). Every mesh vertex is
then carried to a pose by the k nearest Gaussians, using LHM's own per-Gaussian skinning transforms
(posed centre + rotation of the Gaussian's LBS matrix). One topology per subject gives the vertex
correspondence between source and re-posed meshes that the metrics need.

Inputs are the same as for the other methods: the single input image and the SMPL-X shape of ECON's
fit (betas, expression); the target poses are the ones eval_cape.py / eval_wild.py use.

1. pack the inputs (sem8, econ environment, from the ECON root):
    python <repo>/scripts/run_lhm.py export-cape --data <dir with cape_release> --econ <out>/econ \
        --smplx <ECON>/data/smpl_related/models --pairs <repo>/results/cape_pairs.json \
        --images <cape images> --out <pack dir>
    python <repo>/scripts/run_lhm.py export-4dd --data <4D-DRESS> --econ <out>/econ \
        --smplx <ECON>/data/smpl_related/models --pairs <4D-DRESS work/pairs.json> \
        --images <4D-DRESS input_img dir> --out <pack dir>
    python <repo>/scripts/run_lhm.py export-wild --images <dir> --econ <out>/econ --smplx <...> \
        --motion <ECON>/examples/motions/rasputin_smplx.pkl --out <pack dir>
2. run LHM (GPU box, lhm environment, from the LHM checkout with pretrained_models/):
    python <repo>/scripts/run_lhm.py infer --pack <pack dir> --out <mesh dir> --weights <LHM-500M folder>
   writes <name>.npz: faces, cano (canonical mesh), src (mesh in the source pose), m_<tag> (meshes in
   the packed target poses), body_* (LHM's own SMPL-X body in the same poses).
3. scripts/eval_lhm.py scores the meshes.
"""
import argparse
import importlib.util
import json
import os
import os.path as osp
import shutil
import sys
import time
import traceback
from glob import glob

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, osp.dirname(HERE))
sys.path.insert(0, HERE)


# ---------------------------------------------------------------------------------------------
# packing (needs ECON's environment and, for CAPE, the licensed data)

def _pack(path, name, p, src_pose, image, **poses):
    betas = np.asarray(p["betas"], np.float32).reshape(-1)[:10]
    np.savez(osp.join(path, f"{name}.npz"), betas=betas,
             expression=np.asarray(p["expression"], np.float32).reshape(-1),
             src_pose=np.asarray(src_pose, np.float32),
             **{k: np.asarray(v, np.float32) for k, v in poses.items()})
    shutil.copy(image, osp.join(path, name + osp.splitext(image)[1]))


def export_cape(a):
    from eval_cape import GroundTruth, smpl_pose_to_smplx
    from repose import body as B
    from repose import econ_io as E
    os.makedirs(a.out, exist_ok=True)
    for job in json.load(open(a.pairs)):
        name = job["name"]
        p = E.load_params(osp.join(a.econ, "obj"), name)
        src_pose = B.full_pose_from_params(p).reshape(55, 3)
        gt = GroundTruth(a.data, a.smplx, job["subject"])
        poses = []
        for frame in job["targets"]:
            _, _, gt_pose = gt(job["take"], frame)
            poses.append(smpl_pose_to_smplx(gt_pose, src_pose).numpy())
        _pack(a.out, name, p, src_pose.numpy(), osp.join(a.images, f"{name}.png"),
              poses_tgt=np.stack(poses), frames_tgt=np.asarray(job["targets"]))
        print("packed", name, flush=True)


def export_4dd(a):
    from eval_4ddress import gt_pose, take_dir
    from eval_lhm import fourdd_target_pose
    from repose import body as B
    from repose import econ_io as E
    os.makedirs(a.out, exist_ok=True)
    for job in json.load(open(a.pairs)):
        name = job["name"]
        p = E.load_params(osp.join(a.econ, "obj"), name)
        src_pose = B.full_pose_from_params(p).reshape(55, 3)
        seq = take_dir(a.data, job["subject"], job["outfit"], job["take"])
        poses = [fourdd_target_pose(*gt_pose(seq, f), src_pose).numpy() for f in job["targets"]]
        _pack(a.out, name, p, src_pose.numpy(), osp.join(a.images, f"{name}.png"),
              poses_tgt=np.stack(poses), frames_tgt=np.asarray(job["targets"]))
        print("packed", name, flush=True)


def export_wild(a):
    from eval_wild import motion_poses
    from repose import body as B
    from repose import econ_io as E
    os.makedirs(a.out, exist_ok=True)
    for path in sorted(glob(osp.join(a.images, "*"))):
        name = osp.splitext(osp.basename(path))[0]
        if not osp.exists(osp.join(a.econ, "obj", f"{name}_0_full.obj")):
            continue
        p = E.load_params(osp.join(a.econ, "obj"), name)
        src_pose = B.full_pose_from_params(p).reshape(55, 3)
        packs = {}
        for n in (16, 4):          # 16 frames for eval_wild.py, 4 for eval_wild_identity.py
            frames, poses = motion_poses(a.motion, n)
            out = []
            for pose in poses:
                pose = pose.clone()
                pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
                out.append(pose.numpy())
            packs[f"poses_{n}"], packs[f"frames_{n}"] = np.stack(out), np.asarray(frames)
        _pack(a.out, name, p, src_pose.numpy(), path, **packs)
        print("packed", name, flush=True)


# ---------------------------------------------------------------------------------------------
# LHM inference (LHM environment)

def stub_missing_rasterizers():
    """The Gaussian rasterizers are only needed to render images; geometry does not use them."""
    import types
    for mod, names in (("diff_gaussian_rasterization", ("GaussianRasterizationSettings", "GaussianRasterizer")),
                       ("gsplat", ("rasterization",)),
                       ("gsplat.rendering", ("rasterization",))):
        try:
            importlib.import_module(mod)
        except Exception:
            m = types.ModuleType(mod)
            for n in names:
                setattr(m, n, None)
            sys.modules[mod] = m


def stub_pytorch3d_ext():
    """Exact torch replacement for pytorch3d's compiled k-NN, for hosts where the prebuilt
    extension cannot load (older glibc). Other compiled ops raise when called."""
    import types
    try:
        importlib.import_module("pytorch3d._C")
        return
    except Exception:
        pass
    import torch

    def knn_points_idx(p1, p2, lengths1, lengths2, norm, K, version=-1):
        N, P1, _ = p1.shape
        idx = torch.zeros(N, P1, K, dtype=torch.int64, device=p1.device)
        dists = torch.zeros(N, P1, K, dtype=p1.dtype, device=p1.device)
        for n in range(N):
            q, r = p1[n, :int(lengths1[n])], p2[n, :int(lengths2[n])]
            for s in range(0, len(q), 4096):
                d = torch.cdist(q[s:s + 4096], r, p=float(norm))
                d = d.pow(2) if norm == 2 else d
                v, i = d.topk(min(K, r.shape[0]), dim=1, largest=False)
                dists[n, s:s + len(v), :v.shape[1]], idx[n, s:s + len(v), :i.shape[1]] = v, i
        return idx, dists

    m = types.ModuleType("pytorch3d._C")
    m.knn_points_idx = knn_points_idx
    m.MAX_UINT = 2 ** 32 - 1

    def missing(name):
        if name.startswith("__"):
            raise AttributeError(name)

        def fail(*args, **kwargs):
            raise RuntimeError(f"pytorch3d._C.{name} is not available on this host")
        return fail
    m.__getattr__ = missing
    sys.modules["pytorch3d._C"] = m
    importlib.import_module("pytorch3d")._C = m


def load_lhm(root, weights):
    os.chdir(root)
    sys.path.insert(0, root)
    stub_missing_rasterizers()
    stub_pytorch3d_ext()
    for name, t in (("bool", bool), ("int", int), ("float", float), ("complex", complex),
                    ("object", object), ("unicode", str), ("str", str)):
        if name not in np.__dict__:
            setattr(np, name, t)            # aliases chumpy imports (SMPL-X/FLAME pickles)
    from accelerate import PartialState
    PartialState()                          # LHM logs through accelerate, which needs its state
    from LHM.models import model_dict
    from LHM.utils.face_detector import FaceDetector
    from LHM.utils.hf_hub import wrap_model_hub
    import torch
    model = wrap_model_hub(model_dict["human_lrm_sapdino_bh_sd3_5"]).from_pretrained(weights)
    model.to("cuda", torch.float32)
    model.eval()
    face = FaceDetector("./pretrained_models/gagatracker/vgghead/vgg_heads_l.trcd", device="cuda")
    spec = importlib.util.spec_from_file_location("lhm_infer_utils", osp.join(root, "LHM/runners/infer/utils.py"))
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return model, face, utils


def preprocess(image_path, utils, source_size=1024, aspect_standard=5.0 / 3):
    """LHM's own input preparation (LHM/runners/infer/human_lrm.py: infer_preprocess_image), with
    rembg for the person mask, which is the fallback LHM itself uses when SAM2 is missing."""
    import cv2
    import torch
    from PIL import Image
    from rembg import new_session, remove
    img = Image.open(image_path).convert("RGB")
    mask = np.asarray(remove(img, session=new_session("u2net"), only_mask=True)).astype(np.uint8)
    ys, xs = np.where(mask > 127)
    h0, w0 = mask.shape
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    pad = 0.05 * max(x1 - x0, y1 - y0)
    box = [int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(w0, x1 + pad)), int(min(h0, y1 + pad))]
    rgb = np.asarray(img)[box[1]:box[3], box[0]:box[2]]
    mask = mask[box[1]:box[3], box[0]:box[2]]
    h, w = mask.shape
    scale_ratio = (h / w) / aspect_standard
    target_w = int(min(w * scale_ratio, h))
    if target_w - w > 0:
        o = (target_w - w) // 2
        rgb = np.pad(rgb, ((0, 0), (o, o), (0, 0)), constant_values=255)
        mask = np.pad(mask, ((0, 0), (o, o)), constant_values=0)
    else:
        o = max(0, int(w * aspect_standard - h))
        rgb = np.pad(rgb, ((o, 0), (0, 0), (0, 0)), constant_values=255)
        mask = np.pad(mask, ((o, 0), (0, 0)), constant_values=0)
    rgb, mask = rgb / 255.0, (mask / 255.0 > 0.5).astype(np.float32)
    rgb = rgb * mask[:, :, None] + (1 - mask[:, :, None])
    rgb = utils.resize_image_keepaspect_np(rgb, 896)
    mask = utils.resize_image_keepaspect_np(mask, 896)
    rgb, mask, _, _ = utils.center_crop_according_to_mask(rgb, mask, aspect_standard, [1.0, 1.0])
    size, _, _ = utils.calc_new_tgt_size_by_aspect(cur_hw=rgb.shape[:2], aspect_standard=aspect_standard,
                                                  tgt_size=source_size, multiply=14)
    rgb = cv2.resize(rgb, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0)


def head_crop(image_path, face, size=112):
    import cv2
    import torch
    from PIL import Image
    try:
        rgb = torch.from_numpy(np.array(Image.open(image_path).convert("RGB"))).permute(2, 0, 1)
        b = face(rgb)
        head = rgb[:, int(b[1]):int(b[3]), int(b[0]):int(b[2])].permute(1, 2, 0).numpy()
        head = cv2.resize(head, (size, size), interpolation=cv2.INTER_AREA)
    except Exception:
        head = np.zeros((size, size, 3), np.uint8)       # LHM's own fallback
    return torch.from_numpy(head / 255.0).float().permute(2, 0, 1).unsqueeze(0)


def lhm_params(poses, betas, expression, device):
    """(Nv, 55, 3) axis-angle poses in ECON's SMPL-X layout as LHM's smplx_data (no translation)."""
    import torch
    P = torch.as_tensor(poses, dtype=torch.float32, device=device)
    n = len(P)
    expr = torch.zeros(n, 100, device=device)
    e = torch.as_tensor(expression, dtype=torch.float32, device=device).reshape(-1)[:100]
    expr[:, :len(e)] = e
    return {"root_pose": P[:, 0], "body_pose": P[:, 1:22], "jaw_pose": P[:, 22], "leye_pose": P[:, 23],
            "reye_pose": P[:, 24], "lhand_pose": P[:, 25:40], "rhand_pose": P[:, 40:55], "expr": expr,
            "trans": torch.zeros(n, 3, device=device),
            "betas": torch.as_tensor(betas, dtype=torch.float32, device=device).reshape(1, -1)}


def drive(renderer, gs, query, neutral_mat, data):
    """Posed Gaussian centres (Nv, N, 3) and the rotation of each Gaussian's neutral-to-posed LBS
    matrix (Nv, N, 3, 3); the same call chain as GS3DRenderer.animate_gs_model."""
    import torch
    n = data["body_pose"].shape[0]
    with torch.autocast(device_type="cuda", dtype=torch.float32):
        centres = (query + gs.offset_xyz).unsqueeze(0).repeat(n, 1, 1)
        q = query.unsqueeze(0).repeat(n, 1, 1)
        tm = neutral_mat.unsqueeze(0).repeat(n, 1, 1, 1)
        posed, mat = renderer.smplx_model.transform_to_posed_verts_from_neutral_pose(
            centres, dict(data, transform_mat_neutral_pose=neutral_mat), q, tm, device=query.device)
    return posed, mat[:, :, :3, :3]


def poisson_mesh(C, body_V, body_F, depth, trim, far):
    """Mesh the neutral-pose Gaussian centres; returns vertices, faces (numpy)."""
    import open3d as o3d
    import trimesh
    from scipy.spatial import cKDTree
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(C))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(30))
    n = np.asarray(pc.normals)
    bn = trimesh.Trimesh(body_V, body_F, process=False).vertex_normals
    _, j = cKDTree(body_V).query(C)
    n = n * np.where((n * bn[j]).sum(1) < 0, -1.0, 1.0)[:, None]
    pc.normals = o3d.utility.Vector3dVector(n)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth)
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, trim))
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    d = cKDTree(C).query(V)[0]
    F = F[(d[F] < far).all(1)]                      # drop surface that is not supported by Gaussians
    m = trimesh.Trimesh(V, F, process=False)
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)          # keep the large pieces (stray fragments are noise)
    parts = [q for q in parts if len(q.faces) > 0.01 * len(m.faces)]
    m = trimesh.util.concatenate(parts)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def carry(V, C, posed, rot, k=4):
    """Move neutral-pose vertices V with the k nearest Gaussians: x' = P_j + R_j (x - C_j)."""
    from scipy.spatial import cKDTree
    d, j = cKDTree(C).query(V, k=k)
    w = 1.0 / (d + 1e-4)
    w /= w.sum(1, keepdims=True)
    out = np.zeros((len(posed), len(V), 3))
    for i in range(len(posed)):
        off = np.einsum("nkab,nkb->nka", rot[i][j], V[:, None] - C[j])
        out[i] = (w[..., None] * (posed[i][j] + off)).sum(1)
    return out


def infer(a):
    import torch
    model, face, utils = load_lhm(a.lhm, a.weights)
    os.makedirs(a.out, exist_ok=True)
    renderer = model.renderer
    dev = torch.device("cuda")
    names = sorted(osp.basename(f)[:-4] for f in glob(osp.join(a.pack, "*.npz")))
    todo = [n for n in names if not osp.exists(osp.join(a.out, n + ".npz"))]
    print(f"{len(names)} packs, {len(todo)} to run", flush=True)
    for name in todo:
        try:
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            d = np.load(osp.join(a.pack, name + ".npz"))
            image_path = [f for f in glob(osp.join(a.pack, name + ".*")) if not f.endswith(".npz")][0]
            image = preprocess(image_path, utils).to(dev)
            head = head_crop(image_path, face).to(dev)
            cano = lhm_params(np.zeros((1, 55, 3)), d["betas"], d["expression"], dev)
            with torch.no_grad():
                gs_list, query_list, neutral_mat = model.infer_single_view(
                    image.unsqueeze(0), head.unsqueeze(0), None, None, None, None, None,
                    smplx_params={k: (v[None] if k != "betas" else v) for k, v in cano.items()})
                gs, query = gs_list[0], query_list[0]
                t_net = time.time() - t0
                # neutral-pose body (query frame) for the normal orientation
                _, body0, _ = renderer.smplx_model.get_query_points({"betas": cano["betas"]}, device=dev)
                body_F = np.asarray(renderer.smplx_model.smplx_layer.faces, np.int64)
                C = (query + gs.offset_xyz).cpu().numpy().astype(np.float64)
                V0, F = poisson_mesh(C, body0[0].cpu().numpy().astype(np.float64), body_F, a.depth, a.trim, a.far)
                out = {"faces": F.astype(np.int32), "cano": V0.astype(np.float32)}
                sets = {"src": d["src_pose"][None]}
                sets.update({k[len("poses_"):]: d[k] for k in d.files if k.startswith("poses_")})
                for tag, poses in sets.items():
                    data = lhm_params(poses, d["betas"], d["expression"], dev)
                    posed, rot = drive(renderer, gs, query, neutral_mat[0], data)
                    pts = carry(V0, C, posed.cpu().numpy().astype(np.float64), rot.cpu().numpy().astype(np.float64))
                    key = "src" if tag == "src" else f"m_{tag}"
                    out[key] = (pts[0] if tag == "src" else pts).astype(np.float32)
                    # LHM's own SMPL-X body in the same poses, to check the pose convention
                    layer = renderer.smplx_model.smplx_layer
                    P = torch.as_tensor(poses, dtype=torch.float32, device=dev)
                    bodies = layer(global_orient=P[:, 0], body_pose=P[:, 1:22].reshape(len(P), -1),
                                   left_hand_pose=P[:, 25:40].reshape(len(P), -1),
                                   right_hand_pose=P[:, 40:55].reshape(len(P), -1), jaw_pose=P[:, 22],
                                   leye_pose=P[:, 23], reye_pose=P[:, 24], expression=data["expr"],
                                   betas=data["betas"].repeat(len(P), 1)).vertices
                    out["body_src" if tag == "src" else f"body_{tag}"] = (
                        bodies[0] if tag == "src" else bodies).cpu().numpy().astype(np.float32)
            out["meta"] = np.asarray([len(C), len(V0), len(F), t_net, time.time() - t0,
                                      torch.cuda.max_memory_allocated() / 2 ** 30])
            np.savez_compressed(osp.join(a.out, name + ".npz.tmp.npz"), **out)
            os.replace(osp.join(a.out, name + ".npz.tmp.npz"), osp.join(a.out, name + ".npz"))
            print(f"{name}: {len(C)} gaussians, mesh {len(V0)}v/{len(F)}f, net {t_net:.1f}s, total "
                  f"{time.time() - t0:.1f}s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
        except Exception:
            print(name, "FAILED\n" + traceback.format_exc(), flush=True)
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("export-cape", "export-4dd", "export-wild"):
        p = sub.add_parser(cmd)
        p.add_argument("--econ", required=True, help="ECON output folder containing obj/")
        p.add_argument("--smplx", required=True)
        p.add_argument("--images", required=True)
        p.add_argument("--out", required=True)
        if cmd != "export-wild":
            p.add_argument("--data", required=True)
            p.add_argument("--pairs", required=True)
        else:
            p.add_argument("--motion", required=True)
    p = sub.add_parser("infer")
    p.add_argument("--pack", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--weights", required=True, help="folder with config.json and model.safetensors")
    p.add_argument("--lhm", default=osp.expanduser("~/3dcv/LHM-main"), help="LHM checkout with pretrained_models/")
    p.add_argument("--depth", type=int, default=8, help="Poisson octree depth")
    p.add_argument("--trim", type=float, default=0.03, help="fraction of lowest-density Poisson vertices removed")
    p.add_argument("--far", type=float, default=0.025, help="max distance (m) from a mesh vertex to a Gaussian")
    a = ap.parse_args()
    {"export-cape": export_cape, "export-4dd": export_4dd, "export-wild": export_wild, "infer": infer}[a.cmd](a)


if __name__ == "__main__":
    main()
