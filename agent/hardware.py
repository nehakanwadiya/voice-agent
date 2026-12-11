"""Which accelerator this computer has, so every model picks the right device.

Order: an NVIDIA GPU (CUDA), then Apple's GPU (Metal, on Apple Silicon Macs),
then the CPU. Set FORCE_CPU=1 to test the CPU path on a computer with a GPU.
"""
import os
import platform
from functools import lru_cache


@lru_cache(maxsize=None)
def accelerator() -> str:
    if os.environ.get("FORCE_CPU") == "1":
        return "cpu"
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:
        pass
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "metal"
    return "cpu"
