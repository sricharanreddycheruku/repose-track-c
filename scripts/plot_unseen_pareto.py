"""Per-person change of ours against ECON's body-joint avatarizer, alone and with our source-penetration step, on
the 28 further 4D-DRESS people (round 18 rule B): Chamfer change against cloth-penetration change.

    python scripts/plot_unseen_pareto.py --rule results/r18_rule_b.json --out results/figures/unseen_pareto.png
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = [("econ_avatar_bodyJ", "vs avatarizer, body joints", "#2a78c2", "o"),
          ("econ_avatar_bodyJ_clear", "vs avatarizer + our step", "#d9822b", "s")]
XMIN = -0.25    # one person (00185) lies far left; drawn at the edge with its value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="results/r18_rule_b.json")
    ap.add_argument("--out", default="results/figures/unseen_pareto.png")
    a = ap.parse_args()
    d = json.load(open(a.rule))
    fig, ax = plt.subplots(figsize=(4.2, 2.8), dpi=200)
    ax.axhline(0, color="#999", lw=0.8)
    ax.axvline(0, color="#999", lw=0.8)
    for base, lab, col, mk in SERIES:
        ch, pen = d[f"chamfer ours - {base}"]["per_subject"], d[f"penetration_cloth ours - {base}"]["per_subject"]
        people = sorted(ch)
        x, y = np.array([ch[p] for p in people]), np.array([pen[p] for p in people])
        lower = int((x < 0).sum())
        ax.scatter(np.maximum(x, XMIN), y, s=18, c=col, marker=mk, edgecolors="white", linewidths=0.5,
                   label=f"{lab} (Chamfer lower {lower}/28)")
        for xi, yi in zip(x, y):
            if xi < XMIN:
                ax.annotate(f"{xi:.2f}", (XMIN, yi), xytext=(4, -3), textcoords="offset points", fontsize=6)
    ax.set_xlim(XMIN - 0.01, 0.07)
    ax.set_xlabel("Chamfer change, ours $-$ baseline (cm)", fontsize=7)
    ax.set_ylabel("Cloth pen. change (points)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
