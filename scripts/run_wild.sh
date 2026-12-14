#!/bin/bash
# Whole in-the-wild Track C evaluation, end to end, in one unattended run:
#   1. Stage 1 (scripts/stage1.sh: refined body fit when MHMR_DIR is set) + avatarizer for every image
#   2. re-posing evaluation of all methods on motion frames (results/wild/*.json)
#   3. silhouette IoU and 2D joint error against the input images (results/wild_2d.json)
#   4. face identity similarity of re-posed renders (results/wild_identity.json)
#   5. tables (results/tables)
#   bash scripts/run_wild.sh <ECON root> <image_dir> <work_dir>
# Run with the econ environment active. Finished steps are skipped on a re-run, so an
# interrupted run can simply be started again. The last line is ALL_DONE or FAILED.
set -u
ECON=$(realpath "$1"); IN=$(realpath "$2"); WORK=$(realpath -m "$3")
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RES="$REPO/results"
mkdir -p "$WORK" "$RES"
fail() { echo "FAILED: $1"; exit 1; }
step() { echo "[$(date '+%F %T')] $1"; }

step "ECON batch"
bash "$REPO/scripts/stage1.sh" "$ECON" "$IN" "$WORK" "$WORK/wild_compute.jsonl" || fail "ECON batch"
cp "$WORK/wild_compute.jsonl" "$RES/wild_compute.jsonl" || fail "compute log"

step "re-posing evaluation"
(cd "$REPO" && python scripts/eval_wild.py --econ "$WORK/econ" --smplx "$ECON/data/smpl_related/models" \
    --motion "$ECON/examples/motions/rasputin_smplx.pkl" --out "$RES/wild" --frames 16 --workers 8) \
    || fail "re-posing evaluation"

step "2D evaluation"
if [ ! -e "$RES/wild_2d.json" ]; then
  (cd "$ECON" && python "$REPO/scripts/eval_wild_2d.py" --images "$IN" --econ "$WORK/econ" \
      --smplx data/smpl_related/models --out "$RES/wild_2d.json") || fail "2D evaluation"
fi

step "identity evaluation"
if [ ! -e "$RES/wild_identity.json" ]; then
  (cd "$ECON" && python "$REPO/scripts/eval_wild_identity.py" --images "$IN" --econ "$WORK/econ" \
      --smplx data/smpl_related/models --motion examples/motions/rasputin_smplx.pkl \
      --out "$RES/wild_identity.json" --renders "$WORK/identity_renders" --frames 4) || fail "identity evaluation"
fi

step "tables"
(cd "$REPO" && python scripts/make_tables.py --wild "$RES/wild" --wild2d "$RES/wild_2d.json" \
    --identity "$RES/wild_identity.json" \
    --compute "$RES/wild_compute.jsonl" --out "$RES/tables") || fail "tables"

n_img=$(ls "$IN" | wc -l); n_eval=$(ls "$RES/wild"/*.json | wc -l)
[ "$n_eval" -eq "$n_img" ] || fail "only $n_eval of $n_img subjects evaluated"
step "ALL_DONE"
echo ALL_DONE
