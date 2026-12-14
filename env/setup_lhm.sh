#!/bin/bash
# Builds the "lhm" conda environment and downloads LHM (code, LHM-500M weights, prior models)
# for the LHM baseline (scripts/run_lhm.py infer). Everything goes to $LHM_ROOT.
set -e
LHM_ROOT=${LHM_ROOT:-$HOME/3dcv/lhm}
mkdir -p "$LHM_ROOT/w500" && cd "$LHM_ROOT"
curl -sL -o lhm.zip https://github.com/aigc3d/LHM/archive/refs/heads/main.zip
python3 -c "import zipfile; zipfile.ZipFile('lhm.zip').extractall('.')"
for f in config.json model.safetensors; do
  curl -sL -C - -o "w500/$f" "https://huggingface.co/3DAIGC/LHM-500M/resolve/main/$f"
done
curl -sL -o prior.tar https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/data/for_lingteng/LHM/LHM_prior_model.tar
tar -xf prior.tar -C LHM-main && rm prior.tar

source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -p "$LHM_ROOT/env" python=3.10
conda activate "$LHM_ROOT/env"
pip install torch==2.3.0 torchvision==0.18.0 xformers==0.0.26.post1 --index-url https://download.pytorch.org/whl/cu121
pip install einops roma accelerate smplx diffusers==0.32.0 transformers==4.41.2 huggingface_hub==0.23.2 \
  lpips jaxtyping==0.2.38 megfile omegaconf==2.3.0 plyfile trimesh==4.4.9 timm==1.0.15 \
  opencv-python-headless rembg==2.0.63 onnxruntime loguru safetensors scipy scikit-image kornia==0.7.2 \
  pyyaml numpy==1.26.4 tqdm matplotlib open3d==0.18.0 typeguard==2.13.3 imageio imageio-ffmpeg \
  kiui==0.2.14 xatlas pygltflib decord==0.6.0
pip install --no-build-isolation chumpy
pip install --extra-index-url https://miropsota.github.io/torch_packages_builder pytorch3d==0.7.8+pt2.3.0cu121
python -c "import torch, pytorch3d; print(torch.__version__, torch.cuda.is_available())"
echo SETUP_DONE
