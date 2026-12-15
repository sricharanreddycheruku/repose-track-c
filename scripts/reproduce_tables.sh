#!/usr/bin/env bash
# Rebuild every result table, the significance tests and the JSON-only figures from results/.
# Needs numpy, scipy and matplotlib only (no GPU, no datasets).
set -euo pipefail
cd "$(dirname "$0")/.."
R=results
python3 scripts/make_tables.py --wild $R/wild --wild_time $R/wild_time --phys_wild $R/wild --wild2d $R/wild_2d.json \
    --identity $R/wild_identity.json --compute $R/wild_compute.jsonl --dress $R/4ddress --dress_all $R/4ddress $R/4ddress_ext $R/4ddress_ext2 \
    --cape $R/cape --phys_cape $R/cape --lhm_cape $R/lhm_cape --lhm_dress $R/lhm_4dd --oracle $R/4ddress_oracle --motion $R/motion $R/motion_clear $R/motion_temporal $R/motion_temporal2 $R/motion_temporal3 $R/motion_anchor $R/motion_near $R/i20/motion=_i20 \
    --jitter_diag $R/jitter_diag --clear_cape $R/r18_a_cape --clear_dress $R/r18_a_4dd $R/r18_a_4dd_ext $R/r18_a_4dd_ext2 \
    --mia_wild $R/mia_wild --mia_cape $R/mia_cape --mia_dress $R/mia_4dd $R/mia_4dd_ext $R/mia_4dd_ext2 \
    --c1_wild $R/r10_wild --new_wild $R/r14_wild --new_wild40 $R/r14_wild40 --new_cape $R/r14_cape --new_dress $R/r14_4dd $R/r14_4dd_ext $R/r14_4dd_ext2 --c1_wild40 $R/r10_wild40 --c1_cape $R/r10_cape --c1_dress $R/r10_4dd $R/r10_4dd_ext $R/r10_4dd_ext2 \
    --out $R/tables
python3 scripts/stats.py --ours ours --out $R/tables
python3 scripts/plot_pose_gain.py --results $R --out $R/figures/gain_vs_pose.png
python3 scripts/by_person.py --results $R --out $R/tables
python3 scripts/by_person.py --cape --results $R/r29 --dirs cape cape_ext --n 75 --prefix cape10_by_person --out $R/tables
python3 scripts/ablation.py --results $R --out $R/tables
python3 scripts/rule_a.py --results $R --out $R/r18_rule_a.json
python3 scripts/rule_b.py --runs $R/r18_b_4ddc --pairs $R/r18_b_4ddc_pairs.json --out $R/r18_rule_b.json
python3 scripts/make_twobytwo.py --results $R --out $R/tables
python3 scripts/plot_unseen_pareto.py --rule $R/r18_rule_b.json --out $R/figures/unseen_pareto.png
python3 scripts/gt_pen_table.py --results $R/r29 --out $R/tables
python3 scripts/cape10_table.py --results $R/r29 --out $R/tables
python3 scripts/cloth_vtx.py --results $R/r30 --out $R/tables --json $R/cloth_vtx.json
