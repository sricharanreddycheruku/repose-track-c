"""R26E: verdict of fast=True against fast=False on a set of DEV runs (rules in R26E_RULES.md).

    python scripts/speed_report.py --rows 4dd_dev=DIR wild_dev=DIR --cmp 'DIR/cmp_4dd_*.json' ... --bench 'DIR/bench_*.json' --out results/speed

rows: run.py output folders with the methods ours_e1k, ours_e1k_fast, ours_e1k_pert; cmp: vertex checks (cmp.py); bench: timings (bench.py).
"""
import argparse
import glob
import json
import os
import statistics as st

SKIP = {"frame", "time", "pose_deg", "align_body_cm", "method"}


def means(folder):
    acc = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        for r in json.load(open(f))["rows"]:
            for k, v in r.items():
                if k not in SKIP and isinstance(v, (int, float)):
                    acc.setdefault(r["method"], {}).setdefault(k, []).append(v)
    return {m: {k: sum(v) / len(v) for k, v in d.items()} for m, d in acc.items()}, {m: len(next(iter(d.values()))) for m, d in acc.items()}


def rel(a, b):
    return 100.0 * (a - b) / max(abs(b), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--cmp", nargs="*", default=[])
    ap.add_argument("--bench", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {"rules": "R26E_RULES.md", "metrics": {}, "vertex": {}, "timing": {}}
    lines = ["# R26E: fast=True vs fast=False (preset ours_e1k, DEV)", ""]
    ok_b = True
    for spec in a.rows:
        name, folder = spec.split("=")
        m, n = means(folder)
        res["metrics"][name] = {"rows": n, "mean": m, "rel_pct": {}}
        lines += [f"## Metrics, {name} (mean over {n.get('ours_e1k')} rows; relative difference to the CPU path, %)", "",
                  "| metric | CPU | fast | fast vs CPU % | noise floor % |", "|---|---|---|---|---|"]
        for k in sorted(m["ours_e1k"]):
            c, f, p = m["ours_e1k"][k], m["ours_e1k_fast"][k], m["ours_e1k_pert"][k]
            res["metrics"][name]["rel_pct"][k] = dict(fast=rel(f, c), noise=rel(p, c))
            ok_b &= abs(rel(f, c)) < 0.5
            lines.append(f"| {k} | {c:.5g} | {f:.5g} | {rel(f, c):+.3f} | {rel(p, c):+.3f} |")
        lines.append("")
    res["pass_b"] = bool(ok_b)
    rows = [r for pat in a.cmp for f in sorted(glob.glob(pat)) for r in json.load(open(f))]
    if rows:
        sets = {}
        for r in rows:
            sets.setdefault("wild" if len(r["item"]) == 32 else "4dd", []).append(r)
        ok_a2 = True
        lines += ["## Vertex differences after the cloth stage (m)", "",
                  "| set | frames | refine max | fast max | noise max | fast frac>1e-4 | noise frac>1e-4 | fast p99 | noise p99 |", "|---|---|---|---|---|---|---|---|---|"]
        for s, rs in sets.items():
            mean = lambda k: sum(r[k] for r in rs) / len(rs)
            v = dict(frames=len(rs), refine_max=max(r["refine_max"] for r in rs), fast_max=max(r["fast_max"] for r in rs),
                     noise_max=max(r["noise_max"] for r in rs), fast_frac=mean("fast_frac"), noise_frac=mean("noise_frac"),
                     fast_p99=mean("fast_p99"), noise_p99=mean("noise_p99"))
            v["a1"] = v["fast_max"] <= 1e-4
            v["a2"] = v["refine_max"] <= 1e-5 and v["fast_frac"] <= 2 * v["noise_frac"] and v["fast_p99"] <= 2 * v["noise_p99"] and v["fast_max"] <= 2 * v["noise_max"]
            ok_a2 &= v["a2"]
            res["vertex"][s] = v
            lines.append(f"| {s} | {v['frames']} | {v['refine_max']:.1e} | {v['fast_max']:.1e} | {v['noise_max']:.1e} | {v['fast_frac']:.4f} | {v['noise_frac']:.4f} | {v['fast_p99']:.1e} | {v['noise_p99']:.1e} |")
        res["pass_a1"] = all(v["a1"] for v in res["vertex"].values())
        res["pass_a2"] = bool(ok_a2)
        lines.append("")
    bs = [json.load(open(f)) for pat in a.bench for f in sorted(glob.glob(pat))]
    if bs:
        lines += ["## Warm time per frame (s, median of 3, same box, alternating)", "", "| set | item | box load | verts | CPU | fast | speed-up |", "|---|---|---|---|---|---|---|"]
        ok_d = True
        for s in sorted({b["set"] for b in bs}):
            sb = [b for b in bs if b["set"] == s]
            for b in sb:
                lines.append(f"| {s} | {b['item'][:14]} | {b['load'][0]:.0f} | {b['verts']} | {b['cpu_median']:.2f} | {b['fast_median']:.2f} | {b['speedup']:.2f} |")
            sp = st.median(b["speedup"] for b in sb)
            res["timing"][s] = dict(items=len(sb), cpu_median=st.median(b["cpu_median"] for b in sb), fast_median=st.median(b["fast_median"] for b in sb),
                                    speedup_median=sp, speedup_min=min(b["speedup"] for b in sb), per_item={b["item"]: b for b in sb})
            ok_d &= sp >= 2.0
        res["pass_d"] = bool(ok_d)
        lines.append("")
        lines += [f"{s}: median speed-up {t['speedup_median']:.2f}x (smallest item {t['speedup_min']:.2f}x), CPU {t['cpu_median']:.2f} s, fast {t['fast_median']:.2f} s per frame" for s, t in res["timing"].items()]
    lines += ["", f"(a1) literal 1e-4 m on all vertices: {res.get('pass_a1')}   (a2) calibrated: {res.get('pass_a2')}   (b) metrics < 0.5%: {res['pass_b']}   (d) speed >= 2x: {res.get('pass_d')}",
              "(c) pytest: run separately."]
    json.dump(res, open(os.path.join(a.out, "timing.json"), "w"), indent=1)
    open(os.path.join(a.out, "timing.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
