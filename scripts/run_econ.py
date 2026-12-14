"""Run ECON inference (apps.infer) unchanged, without the optional Sapiens normal model.

ECON's apps/sapiens.py downloads ~10 GB of Sapiens weights at import time even when
``sapiens.use`` is False. We register a stub module so the original ECON pipeline
(the one reported in the paper) runs without that download.

Usage (from the ECON root):
    python /path/to/repo/scripts/run_econ.py -cfg /path/to/repo/configs/econ_paper.yaml \
        -in_dir <images> -out_dir <out>
"""
import atexit
import os
import runpy
import sys
import types

sys.path.insert(0, os.getcwd())


def _report_memory():
    import torch
    if torch.cuda.is_available():
        print(f"PEAK_TORCH_MIB {torch.cuda.max_memory_reserved() / 2**20:.0f}", flush=True)


atexit.register(_report_memory)
stub = types.ModuleType("apps.sapiens")


class ImageProcessor:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("Sapiens is disabled; set sapiens.use: False in the config")


stub.ImageProcessor = ImageProcessor
sys.modules["apps.sapiens"] = stub
sys.argv[0] = "apps.infer"
runpy.run_module("apps.infer", run_name="__main__", alter_sys=True)
