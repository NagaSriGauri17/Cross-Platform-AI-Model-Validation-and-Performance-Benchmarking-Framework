import copy
import os

import numpy as np
import torch

from src.data_generator import golden_inputs
from src.inference_engine import ORTRunner
from src.model_exporter import export_onnx
from src.model_loader import load_model
from src.validation_engine import compare

ATOL = 2e-4
SCALES = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
KEEP = 1e-2  # kept as models/resnet50_perturbed.onnx for the pytest demo

model, preprocess, _ = load_model()
x, _ = golden_inputs(preprocess)
golden = np.load("tests/golden/resnet50_logits.npz")["logits"]

print("Noise = Gaussian, std = scale * std(conv1.weight), added to conv1 only, then re-exported.\n")
print(f"{'scale':>8s} {'max_abs_err':>12s} {'mean_abs_err':>13s} {'top1':>6s}  verdict (atol={ATOL:g})")
for s in SCALES:
    m2 = copy.deepcopy(model)
    w = m2.conv1.weight.data
    g = torch.Generator().manual_seed(0)
    w += torch.randn(w.shape, generator=g) * w.std() * s
    path = "models/resnet50_perturbed.onnx" if s == KEEP else "models/_tmp.onnx"
    export_onnx(m2, path)
    r = compare(golden, ORTRunner(path)(x), ATOL)
    verdict = "PASS (not detected)" if r["within_tolerance"] else "FAIL (detected)"
    print(f"{s:8.0e} {r['max_abs_err']:12.2e} {r['mean_abs_err']:13.2e} {r['top1_agreement']:6.2f}  {verdict}")
if os.path.exists("models/_tmp.onnx"):
    os.remove("models/_tmp.onnx")
