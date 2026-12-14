"""Confirmatory 4D-DRESS set: takes of the Clothing_Recon benchmark from subjects not used elsewhere, converted to the
take layout eval_4ddress.py reads (basic_info.pkl, SMPLX/mesh-f*_smplx.{pkl,ply}, Meshes_pkl/mesh-f*.pkl).

The benchmark holds a few frames per take, each with its camera image (input_img/), scan and registered SMPL-X (json). The source
is the first frame of the take (its image is the input), the targets are the other frames (all if at most --targets,
else --targets spread evenly).

    python scripts/prep_4ddress_bench.py --zips <dir with Clothing_Recon_{inner,outer}.zip> --out <dir> \
        --exclude 00122 00123 00134 00190
writes <out>/data/<subject>/<Inner|Outer>/<take>/..., <out>/images/<name>.png and <out>/pairs.json.
"""
import argparse
import io
import json
import os
import os.path as osp
import pickle
import zipfile
from collections import defaultdict

import numpy as np
import trimesh


def load_obj(z, path):
    m = trimesh.load(io.BytesIO(z.read(path)), file_type="obj", process=False, maintain_order=True)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(list(m.geometry.values()))
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--targets", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(osp.join(a.out, "images"), exist_ok=True)
    pairs = []
    for outfit in ("Inner", "Outer"):
        z = zipfile.ZipFile(osp.join(a.zips, f"Clothing_Recon_{outfit.lower()}.zip"))
        top = f"{outfit.lower()}/{outfit.lower()}_mesh/"
        takes = defaultdict(list)
        for d in sorted({x[len(top):].split("/")[0] for x in z.namelist() if x.startswith(top) and x.count("/") > 2}):
            _, subj, take, frame = d.split("_")
            if subj not in a.exclude:
                takes[(subj, take)].append((frame, top + d + "/" + d))
        for (subj, take), frames in sorted(takes.items()):
            frames.sort(key=lambda f: int(f[0]))
            if len(frames) < 2:
                continue
            rest = frames[1:]
            if len(rest) > a.targets:
                rest = [rest[i] for i in np.linspace(0, len(rest) - 1, a.targets).round().astype(int)]
            seq = osp.join(a.out, "data", subj, outfit, take)
            for sub in ("SMPLX", "Meshes_pkl"):
                os.makedirs(osp.join(seq, sub), exist_ok=True)
            for frame, base in [frames[0]] + rest:
                p = json.loads(z.read(base + "_smplx.json"))
                with open(osp.join(seq, "SMPLX", f"mesh-f{frame}_smplx.pkl"), "wb") as f:
                    pickle.dump({**{k: np.asarray(v, np.float32) for k, v in p.items() if k != "gender"}, "gender": p["gender"]}, f)
                Vb, Fb = load_obj(z, base + "_smplx.obj")
                trimesh.Trimesh(Vb, Fb, process=False).export(osp.join(seq, "SMPLX", f"mesh-f{frame}_smplx.ply"))
                V, F = load_obj(z, base + ".obj")
                with open(osp.join(seq, "Meshes_pkl", f"mesh-f{frame}.pkl"), "wb") as f:
                    pickle.dump({"vertices": V, "faces": F}, f)
            with open(osp.join(seq, "basic_info.pkl"), "wb") as f:
                pickle.dump({"scan_frames": [fr for fr, _ in [frames[0]] + rest]}, f)
            src = frames[0][0]
            name = f"{subj}_{outfit}_{take}_f{src}"
            # the camera image is in input_img/; <frame>/<frame>.png next to the scan is its texture atlas
            with open(osp.join(a.out, "images", f"{name}.png"), "wb") as f:
                f.write(z.read(f"{outfit.lower()}/input_img/{osp.basename(frames[0][1])}.png"))
            pairs.append({"name": name, "subject": subj, "outfit": outfit, "take": take, "source": src,
                          "targets": [fr for fr, _ in rest]})
            print(name, len(rest), "targets", len(Vb), "body vertices", flush=True)
    with open(osp.join(a.out, "pairs.json"), "w") as f:
        json.dump(pairs, f, indent=1)
    print(len(pairs), "takes,", len({p["subject"] for p in pairs}), "subjects,", sum(len(p["targets"]) for p in pairs), "pairs")


if __name__ == "__main__":
    main()
