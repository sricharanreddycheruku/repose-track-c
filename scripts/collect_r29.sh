#!/bin/bash
# Pull the GT-body penetration jsons of every box into results/r29/<set>/ (run from the repo root on the laptop).
#   bash scripts/collect_r29.sh [boxes...]       default: gpu4 gpu5 gpu6 gpu7 gpu1
# Each box writes ~/3dcv/r29/out/<set>/<name>.json; the same name is never overwritten by a later box.
set -u
boxes=${*:-gpu4 gpu5 gpu6 gpu7 gpu1}
for b in $boxes; do
  for s in cape 4dd 4dd_ext 4dd_ext2 4ddc; do
    mkdir -p results/r29/$s
    rsync -a --ignore-existing --include='*.json' --exclude='*' "$b:3dcv/r29/out/$s/" results/r29/$s/ 2>/dev/null
  done
done
for s in cape 4dd 4dd_ext 4dd_ext2 4ddc; do echo "$s $(ls results/r29/$s/*.json 2>/dev/null | wc -l)"; done
