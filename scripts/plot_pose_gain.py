"""Relative error change of ours against a baseline, binned by the pose change between source and target.

    python scripts/plot_pose_gain.py --results results --out results/figures/gain_vs_pose.png
"""
import argparse
import json
import os.path as osp
from glob import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

PANELS = [  # folder, baseline, metric, title
    ("4ddress_oracle", "lbs_knn", "chamfer", "4D-DRESS oracle: Chamfer vs kNN + LBS"),
    ("cape", "econ_avatar_bodyJ", "chamfer", "CAPE: Chamfer vs avatarizer (body joints)"),
    ("cape", "econ_avatar_bodyJ", "chamfer_joint", "CAPE: Chamfer near joints vs avatarizer (body joints)"),
]


def pairs(folder, base, metric, ours="ours"):
    pose, gain = [], []
    for p in sorted(glob(osp.join(folder, "*.json"))):
        rows = json.load(open(p))["rows"]
        by = {(r["method"], r["frame"]): r for r in rows}
        for (m, f), r in by.items():
            if m == ours and (base, f) in by:
                b = by[(base, f)][metric]
                pose.append(r["pose_deg"])
                gain.append(100 * (r[metric] - b) / b)
    return np.array(pose), np.array(gain)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/figures/gain_vs_pose.png")
    a = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), constrained_layout=True)
    summary = {}
    for ax, (folder, base, metric, title) in zip(axes, PANELS):
        pose, gain = pairs(osp.join(a.results, folder), base, metric)
        edges = np.percentile(pose, [0, 100 / 3, 200 / 3, 100])
        idx = np.clip(np.digitize(pose, edges[1:-1]), 0, 2)
        mean = [gain[idx == k].mean() for k in range(3)]
        sem = [gain[idx == k].std(ddof=1) / np.sqrt((idx == k).sum()) for k in range(3)]
        rho, p = spearmanr(pose, gain)
        labels = [f"{edges[k]:.0f}-{edges[k + 1]:.0f}" for k in range(3)]
        ax.bar(range(3), mean, yerr=1.96 * np.array(sem), width=0.6, color="#3b6fb6", capsize=3,
               error_kw={"elinewidth": 1, "ecolor": "#555555"})
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_xticks(range(3), [f"{lab}\n{v:+.1f}%" for lab, v in zip(labels, mean)])
        ax.set_xlabel("pose change (deg)")
        ax.set_title(f"{title}\nSpearman {rho:+.2f}, p = {p:.1g}, n = {len(pose)}", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        summary[f"{folder}/{base}/{metric}"] = {"bins_deg": labels, "mean_gain_pct": mean, "spearman": rho, "p": p,
                                                "pairs": int(len(pose))}
    axes[0].set_ylabel("error change of ours (%)")
    fig.savefig(a.out, dpi=200)
    with open(osp.splitext(a.out)[0] + ".json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
