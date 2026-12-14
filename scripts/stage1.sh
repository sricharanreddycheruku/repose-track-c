#!/bin/bash
# Stage 1 for a folder of images. With MHMR_DIR set to a Multi-HMR checkout (the main setting),
# the body is Multi-HMR refined to ECON's silhouette, 2D joints and normals, and ECON reconstructs
# from that body; without it, ECON uses its own body fit (PIXIE).
#   [MHMR_DIR=<multi-hmr checkout>] bash scripts/stage1.sh <ECON root> <image_dir> <work_dir> <log.jsonl>
# Run with the econ environment active. Images already done are skipped by every step.
set -u
ECON=$(realpath "$1"); IN=$(realpath "$2"); WORK=$(realpath -m "$3"); LOG=$(realpath -m "$4")
REPO="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$WORK"
if [ -n "${MHMR_DIR:-}" ]; then
  (cd "$MHMR_DIR" && python "$REPO/scripts/run_mhmr.py" --images "$IN" --out "$WORK/mhmr" \
      --ckpt "${MHMR_CKPT:-models/multiHMR/multiHMR_896_L.pt}") || exit 1
  (cd "$ECON" && python "$REPO/scripts/refine_body.py" --images "$IN" --out "$WORK" --mhmr "$WORK/mhmr" \
      --cfg "$REPO/configs/econ_paper.yaml") || exit 1
  (cd "$ECON" && ECON_CFG="$REPO/configs/econ_refined.yaml" bash "$REPO/scripts/run_econ_batch.sh" "$IN" "$WORK" "$LOG")
else
  (cd "$ECON" && bash "$REPO/scripts/run_econ_batch.sh" "$IN" "$WORK" "$LOG")
fi
