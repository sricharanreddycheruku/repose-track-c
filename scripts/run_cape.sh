#!/bin/bash
# Ground-truth Track C evaluation on CAPE, end to end, in one unattended run:
#   1. pick sequences and frames, render the source images (results/cape_pairs.json)
#   2. Stage 1 (scripts/stage1.sh: refined body fit when MHMR_DIR is set) + avatarizer for every source image
#   3. re-posing evaluation of all methods against the registered meshes (results/cape/*.json)
#   4. tables (results/tables/cape_*)
#   bash scripts/run_cape.sh <ECON root> <dir with cape_release> <work_dir>
# Run with the econ environment active. Finished steps are skipped on a re-run. The last line is
# ALL_DONE or FAILED.
set -u
ECON=$(realpath "$1"); DATA=$(realpath "$2"); WORK=$(realpath -m "$3")
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RES="$REPO/results"
SMPL="$ECON/data/smpl_related/models"
mkdir -p "$WORK" "$RES"
fail() { echo "FAILED: $1"; exit 1; }
step() { echo "[$(date '+%F %T')] $1"; }

step "prepare"
if [ ! -e "$RES/cape_pairs.json" ]; then
  (cd "$REPO" && python scripts/eval_cape.py prepare --data "$DATA" --smplx "$SMPL" --images "$WORK/images" \
      --pairs "$RES/cape_pairs.json") || fail "prepare"
fi

step "ECON batch"
bash "$REPO/scripts/stage1.sh" "$ECON" "$WORK/images" "$WORK" "$WORK/cape_compute.jsonl" || fail "ECON batch"

step "re-posing evaluation"
(cd "$ECON" && python "$REPO/scripts/eval_cape.py" eval --data "$DATA" --econ "$WORK/econ" --smplx "$SMPL" \
    --pairs "$RES/cape_pairs.json" --out "$RES/cape" --normals --workers 3) || fail "re-posing evaluation"

step "tables"
(cd "$REPO" && python scripts/make_tables.py --cape "$RES/cape" --out "$RES/tables") || fail "tables"

n_seq=$(python -c "import json; print(len(json.load(open('$RES/cape_pairs.json'))))"); n_eval=$(ls "$RES/cape"/*.json | wc -l)
[ "$n_eval" -eq "$n_seq" ] || fail "only $n_eval of $n_seq sequences evaluated"
step "ALL_DONE"
echo ALL_DONE
