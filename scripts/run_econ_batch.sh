#!/bin/bash
# Run ECON (Stage 1 baseline) and its avatarizer on every image of a folder, one process per
# image, logging wall time, peak GPU memory and peak RAM to a JSON-lines file.
#   bash scripts/run_econ_batch.sh <image_dir> <out_dir> <log.jsonl>
# Run from the ECON root with the econ environment active. ECON's avatarizer reads
# ./results/econ, so <out_dir>/econ is linked there.
set -u
IN=$(realpath "$1"); OUT=$(realpath -m "$2"); LOG=$(realpath -m "$3")
REPO="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$OUT/econ" "$(dirname "$LOG")" results
[ -L results/econ ] && rm results/econ
[ -e results/econ ] && { echo "results/econ exists and is not a link"; exit 1; }
ln -s "$OUT/econ" results/econ
TMP=$(mktemp -d)
# Shared GPU: wait until enough memory is free before starting an image.
wait_gpu() {
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt "${MIN_FREE_MIB:-8000}" ]; do
    sleep 60
  done
}
for img in "$IN"/*.{jpg,jpeg,png}; do
  [ -e "$img" ] || continue
  name=$(basename "${img%.*}")
  if [ -e "$OUT/econ/cache/$name/econ.pt" ]; then echo "skip $name"; continue; fi
  rm -rf "$TMP/in"; mkdir -p "$TMP/in"; cp "$img" "$TMP/in/"
  for attempt in 1 2; do
    wait_gpu
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$TMP/smi" &
    SMI=$!
    # ECON sometimes hangs at exit after writing its outputs; the timeout ends such a process.
    /usr/bin/time -f "%e %M" -o "$TMP/time" timeout -k 30 "${ECON_TIMEOUT:-1200}" python "$REPO/scripts/run_econ.py" \
      -cfg "${ECON_CFG:-$REPO/configs/econ_paper.yaml}" -in_dir "$TMP/in" -out_dir "$OUT" > "$TMP/infer.log" 2>&1
    read wall rss < <(tail -1 "$TMP/time")
    /usr/bin/time -f "%e %M" -o "$TMP/time2" timeout -k 30 "${ECON_TIMEOUT:-1200}" python -m apps.avatarizer -n "$name" > "$TMP/avatar.log" 2>&1
    read wall2 rss2 < <(tail -1 "$TMP/time2")
    kill $SMI; wait $SMI 2>/dev/null
    [ -e "$OUT/econ/cache/$name/econ.pt" ] && break
  done
  base=$(head -1 "$TMP/smi")
  smi=$(sort -n "$TMP/smi" | tail -1)
  torch=$(grep -o "PEAK_TORCH_MIB [0-9]*" "$TMP/infer.log" | awk '{print $2}')
  ok=false; [ -e "$OUT/econ/obj/${name}_0_full.obj" ] && ok=true
  okav=false; [ -e "$OUT/econ/cache/$name/econ.pt" ] && okav=true
  echo "{\"name\": \"$name\", \"ok\": $ok, \"avatar_ok\": $okav, \"infer_s\": $wall, \"avatar_s\": $wall2, \"peak_torch_mib\": ${torch:-null}, \"peak_smi_mib\": $smi, \"idle_smi_mib\": $base, \"max_rss_mib\": $((rss / 1024))}" >> "$LOG"
  cp "$TMP/infer.log" "$OUT/econ/${name}_infer.log"
  echo "done $name ok=$ok avatar=$okav ${wall}s"
done
rm -rf "$TMP"
echo BATCH_DONE
