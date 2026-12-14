"""R26D sequence mode: per-k_t table (k_t = phys_temporal in {0,1,3,6}) from eval_motion.py result folders.

    python scripts/kt_report.py --s2 DIR [DIR ...] --s4 DIR [DIR ...] --out results/motion_kt

Per stride and method: target error (CAPE sequences), jitter, penetration, stretch, volume (mean over frames) and the lag of the cloth
behind its body anchors (mean over sequences, in frames of the evaluated sequence; positive = cloth behind).
"""
import argparse
import glob
import json
import os

import numpy as np

METH = ["seq_k0", "seq_k1", "seq_k3", "seq_k6"]
COLS = [("target_chamfer", "Chamfer (cm)"), ("target_p2s", "P2S (cm)"), ("jitter", "Jitter"), ("penetration_vtx", "Vtx pen. (%)"),
        ("penetration", "Area pen. (%)"), ("stretch", "Stretch (%)"), ("volume", "Vol. (%)")]


def load(dirs):
    return [json.load(open(f)) for d in dirs for f in sorted(glob.glob(os.path.join(d, "*.json")))]


def table(runs, kind):
    rs = [r for r in runs if kind is None or r["kind"] == kind]
    out = {}
    for m in METH:
        rows = [x for r in rs for x in r["rows"] if x["method"] == m]
        e = {"frames": len(rows), "sequences": len(rs)}
        for c, _ in COLS:
            v = [x[c] for x in rows if c in x]
            e[c] = float(np.mean(v)) if v else None
        for c in ("lag_xcorr", "lag_xcorr_median", "lag_reversal"):
            v = [r["lag"][m][c] for r in rs if r.get("lag", {}).get(m)]
            e[c] = float(np.mean(v)) if v else None
        out[m] = e
    return out


def fmt(v, p=3):
    return "-" if v is None else f"{v:.{p}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", nargs="+", required=True)
    ap.add_argument("--s4", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res, lines = {}, ["# R26D sequence mode: k_t = phys_temporal in {0, 1, 3, 6} (preset ours_ab3_f5)", ""]
    for stride, dirs in ((2, a.s2), (4, a.s4)):
        runs = load(dirs)
        res[f"stride{stride}"] = {}
        for kind, label in (("cape", "CAPE sequences (ground truth available)"), ("wild", "wild sequences (no ground truth)")):
            t = table(runs, kind)
            res[f"stride{stride}"][kind] = t
            n = t[METH[0]]
            lines += [f"## stride {stride}, {label}: {n['sequences']} sequences, {n['frames']} frames per k_t", "",
                      "| k_t | " + " | ".join(h for c, h in COLS if kind == "cape" or not c.startswith("target")) + " | lag xcorr | lag xcorr (median) | lag reversal |",
                      "|---|" + "---|" * (len([c for c, _ in COLS if kind == "cape" or not c.startswith("target")]) + 3)]
            for m in METH:
                e = t[m]
                lines.append(f"| {m[5:]} | " + " | ".join(fmt(e[c]) for c, _ in COLS if kind == "cape" or not c.startswith("target")) +
                             f" | {fmt(e['lag_xcorr'], 4)} | {fmt(e['lag_xcorr_median'], 4)} | {fmt(e['lag_reversal'], 4)} |")
            lines.append("")
    lines.append("Lag is in frames of the evaluated sequence (stride 2 or 4 source frames per step); positive = cloth behind the body.")
    json.dump(res, open(os.path.join(a.out, "kt_table.json"), "w"), indent=1)
    open(os.path.join(a.out, "kt_table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
