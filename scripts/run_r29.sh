#!/bin/bash
# GT-body penetration runs on a box: every line "<set> <name>" of the item file runs once into
# <out>/<set>/<name>.json with --gt_pen. Sets: cape, 4dd, 4dd_ext, 4dd_ext2, 4ddc (the 28 further people).
# Finished json are skipped, so a restart resumes; a second pass retries failures.
#   bash scripts/run_r29.sh <out dir> <workers> <item file> "<methods>"      (run from the repo copy on the box)
umask 077; export TMPDIR=$HOME/3dcv/tmp PYTHONNOUSERSITE=1
H=$HOME/3dcv; R=$(cd "$(dirname "$0")/.." && pwd)
if [ -d ~/miniconda3/envs/econ ]; then source ~/miniconda3/etc/profile.d/conda.sh; conda activate econ; else source $H/envs/econ/bin/activate; fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
OUT=$1; NW=$2; ITEMS=$3; export M="$4" OUT H R D=$H/4ddress
one() {
  set=$1; n=$2; O=$OUT/$set; mkdir -p $O; [ -e $O/$n.json ] && exit 0
  case $set in
    cape) cd $H/ECON && nice -n 10 python $R/scripts/eval_cape.py eval --data $H/data/cape --econ $H/a1/bf/cape_full/econ \
            --smplx data/smpl_related/models --pairs $R/results/cape_pairs.json --out $O --name $n --methods $M --gt_pen;;
    4dd|4dd_ext|4dd_ext2)
          e=ref/econ; p=work/pairs.json; [ $set = 4dd_ext ] && { e=ext/ref/econ; p=ext/pairs.json; }; [ $set = 4dd_ext2 ] && { e=ext2/ref/econ; p=ext2/pairs.json; }
          cd $H/ECON && nice -n 10 python $R/scripts/eval_4ddress.py eval --data $D/data --econ $D/$e --smplx data/smpl_related/models \
            --pairs $D/$p --out $O --name $n --methods $M --gt_pen;;
    4ddc) cd $H/ECON && nice -n 10 python $R/scripts/eval_4ddress.py eval --data $H/r18/conf/data --econ $H/r18/conf/ref/econ \
            --smplx data/smpl_related/models --pairs $H/r18/conf/pairs.json --out $O --name $n --methods $M --gt_pen;;
  esac > /dev/null 2>> $OUT/err.log && echo "[$(date "+%T")] done $set $n" || echo "[$(date "+%T")] FAILED $set $n"
}
export -f one
mkdir -p $OUT
echo "[$(date "+%F %T")] start: $(wc -l < $ITEMS) items, $NW workers, methods $M"
for pass in 1 2; do xargs -P $NW -L 1 bash -c 'one "$@"' _ < $ITEMS; done
for s in $(cut -d' ' -f1 $ITEMS | sort -u); do echo "R29A_DONE $s $(ls $OUT/$s/*.json 2>/dev/null | wc -l) of $(grep -c "^$s " $ITEMS)"; done
