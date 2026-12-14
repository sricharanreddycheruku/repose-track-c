#!/bin/bash
# Builds the "econ" conda environment used for the ECON baseline and the repose pipeline.
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
ECON_DIR=${ECON_DIR:-$HOME/3dcv/ECON}
conda create -y -n econ -c pytorch3d -c pytorch -c nvidia -c conda-forge --override-channels \
  python=3.8 pytorch=1.13.0 torchvision=0.14.0 pytorch-cuda=11.6 pytorch3d=0.7.2 mkl=2024.0 \
  fvcore iopath pyembree cupy cython ffmpeg eigen
conda activate econ
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__)"
grep -v '^mediapipe' "$ECON_DIR/requirements.txt" > /tmp/econ_req_$$.txt
pip install -c "$HERE/constraints.txt" -r /tmp/econ_req_$$.txt
# mediapipe 0.10.11 is the last release ECON's code runs with on Python 3.8; its jax
# dependency is only used by model-maker tasks and has no Python 3.8 wheel.
pip install -c "$HERE/constraints.txt" absl-py attrs flatbuffers matplotlib opencv-contrib-python sounddevice protobuf
pip install --no-deps mediapipe==0.10.11
pip install -c "$HERE/constraints.txt" libigl==2.5.1 robust_laplacian potpourri3d smplx==0.1.28 pytest
cd "$ECON_DIR/lib/common/libmesh" && python setup.py build_ext --inplace
cd "$ECON_DIR/lib/common/libvoxelize" && python setup.py build_ext --inplace
python -c "import torch, pytorch3d; print(torch.__version__, torch.cuda.is_available(), pytorch3d.__version__)"
echo SETUP_DONE
