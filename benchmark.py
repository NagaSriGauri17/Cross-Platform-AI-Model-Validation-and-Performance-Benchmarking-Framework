import json
import os
import platform
import numpy as np
import psutil
import torch
import onnxruntime as ort
import yaml
from src.model_loader import load_model
from src.inference_engine import TorchRunner
from src.runner_factory import build_runners
from src.benchmark_engine import bench, rss_mb

ONNX_PATH = "models/resnet50.onnx"
WARMUP, ITERS, REPEATS = 10, 50, 3

cfg = yaml.safe_load(open("configs/validation_config.yaml"))
model, _, _ = load_model()
runners = {"torch_cpu": TorchRunner(model, "cpu"), **build_runners(cfg, model, ONNX_PATH)}

rng = np.random.default_rng(0)
rows = []
print(f"{'backend':16s} {'bs':>3s} {'mean_ms':>9s} {'p95_ms':>9s} {'img/s med':>10s} {'img/s min':>10s} {'img/s max':>10s} {'dRSS_MB':>8s}")
for bs in cfg["data"]["batch_sizes"]:
    x = rng.standard_normal((bs, 3, 224, 224)).astype(np.float32)
    for name, r in runners.items():
        rss0 = rss_mb()
        runs = [bench(lambda: r(x), bs, WARMUP, ITERS) for _ in range(REPEATS)]
        d_rss = rss_mb() - rss0
        tp = [u["throughput_img_s"] for u in runs]
        row = {
            "backend": name, "batch_size": bs,
            "mean_ms": float(np.median([u["mean_ms"] for u in runs])),
            "p95_ms": float(np.median([u["p95_ms"] for u in runs])),
            "throughput_median": float(np.median(tp)),
            "throughput_min": float(min(tp)), "throughput_max": float(max(tp)),
            "rss_delta_mb": float(d_rss), "repeats": runs,
        }
        rows.append(row)
        print(f"{name:16s} {bs:3d} {row['mean_ms']:9.1f} {row['p95_ms']:9.1f} "
              f"{row['throughput_median']:10.1f} {row['throughput_min']:10.1f} {row['throughput_max']:10.1f} {d_rss:8.0f}")

env = {
    "platform": platform.platform(), "machine": platform.machine(),
    "python": platform.python_version(), "torch": torch.__version__,
    "onnxruntime": ort.__version__, "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
    "warmup": WARMUP, "iters": ITERS, "repeats": REPEATS,
    "timing": "end-to-end per call incl. host<->device copies",
}
os.makedirs("reports", exist_ok=True)
json.dump({"environment": env, "results": rows}, open("reports/benchmark_results.json", "w"), indent=2)
print("\nSaved reports/benchmark_results.json")
