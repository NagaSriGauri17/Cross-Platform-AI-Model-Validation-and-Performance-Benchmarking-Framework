import platform
import subprocess

import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch
import torchvision


def _sh(cmd, default="unknown"):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
        return out or default
    except Exception:
        return default


def collect():
    return {
        "os": platform.platform(),
        "macos_version": platform.mac_ver()[0] or "n/a",
        "chip": _sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "ort_providers": ort.get_available_providers(),
        "mps_available": torch.backends.mps.is_available(),
        "git_commit": _sh(["git", "rev-parse", "--short", "HEAD"], "not a git repo"),
    }
