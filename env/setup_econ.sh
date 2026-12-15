#!/bin/bash
# Builds the "econ" conda environment used for the ECON baseline and the repose pipeline.
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
ECON_DIR=${ECON_DIR:-$HOME/3dcv/ECON}
# ECON_PY: Python version, default 3.10. The reported results were produced in the Python 3.8 environment
# (ECON_PY=3.8, pins in constraints.txt). The PyPI index no longer lists mediapipe < 0.10.15 (checked 2026-12-14),
# so for 3.8 the original 0.10.11 wheel is installed by URL and checksum (built on Kaggle on 2026-12-15);
# 0.10.15 has wheels only for Python 3.10-3.12. Python 3.10 uses
# constraints.txt with mediapipe 0.10.15, protobuf 4.25.9 and opencv 4.10.0.84 (as in the gpu24 environment).
PY=${ECON_PY:-3.10}; CONS="$HERE/constraints.txt"
MP="https://files.pythonhosted.org/packages/db/de/ae16706867bd39de74fe81bb85c597f700248c90511e94230f6db5afa879/mediapipe-0.10.11-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl#sha256=83fdc8efa821fe0aa24bc7a4469fd1a08531b651a4fffc8be0796e43c6c657b2"
if [ "$PY" != "3.8" ]; then
  MP=mediapipe==0.10.15; CONS="${TMPDIR:-/tmp}/econ_cons_$$.txt"
  # opencv 5.x needs numpy >= 2 on Python >= 3.9; 4.10.0.84 as in the gpu24 environment
  sed -e "s/^mediapipe==.*/$MP/" -e 's/^protobuf==.*/protobuf==4.25.9/' -e '/^dataclasses==/d' \
    -e 's/^\(opencv-[a-z-]*python[a-z-]*\)==.*/\1==4.10.0.84/' \
    "$HERE/constraints.txt" > "$CONS"
fi
conda create -y -n econ -c pytorch3d -c pytorch -c nvidia -c conda-forge --override-channels \
  python=$PY pytorch=1.13.0 torchvision=0.14.0 pytorch-cuda=11.6 pytorch3d=0.7.2 mkl=2024.0 \
  fvcore iopath pyembree cupy cython ffmpeg eigen
conda activate econ
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__)"
grep -v '^mediapipe' "$ECON_DIR/requirements.txt" > "${TMPDIR:-/tmp}/econ_req_$$.txt"
if [ "$PY" != "3.8" ]; then
  # chumpy 0.70 is an sdist whose setup.py imports pip: build it without build isolation (current pip, 12-11)
  pip install -c "$CONS" setuptools wheel
  pip install -c "$CONS" --no-build-isolation chumpy
fi
pip install -c "$CONS" -r "${TMPDIR:-/tmp}/econ_req_$$.txt"
# mediapipe 0.10.11 is the last release ECON's code runs with on Python 3.8; its jax
# dependency is only used by model-maker tasks and has no Python 3.8 wheel (--no-deps).
pip install -c "$CONS" absl-py attrs flatbuffers matplotlib opencv-contrib-python sounddevice protobuf
pip install --no-deps "$MP"
pip install -c "$CONS" libigl==2.5.1 robust_laplacian potpourri3d smplx==0.1.28 pytest
cd "$ECON_DIR/lib/common/libmesh" && python setup.py build_ext --inplace
cd "$ECON_DIR/lib/common/libvoxelize" && python setup.py build_ext --inplace
python -c "import torch, pytorch3d; print(torch.__version__, torch.cuda.is_available(), pytorch3d.__version__)"
echo SETUP_DONE
