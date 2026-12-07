import glob
import time
import numpy as np
import torch
import onnxruntime as ort
from PIL import Image
from src.model_loader import load_model
from src.inference_engine import TorchRunner, ORTRunner
from src.validation_engine import compare

ONNX_PATH = "models/resnet50.onnx"
WNIDS = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
         "n03394916", "n03417042", "n03425413", "n03445777", "n03888257"]

model, preprocess, cats = load_model()

# Inputs: preprocess ONCE, feed the same tensors to every backend
files = [sorted(glob.glob(f"datasets/imagenette2-320/val/{w}/*.JPEG"))[0] for w in WNIDS]
real = np.stack([preprocess(Image.open(f).convert("RGB")).numpy() for f in files]).astype(np.float32)
rand = np.random.default_rng(0).standard_normal((4, 3, 224, 224)).astype(np.float32)
inputs = {"real_images_x10": real, "random_x4": rand}
print("Available ORT providers:", ort.get_available_providers())
print("MPS available:", torch.backends.mps.is_available())

builders = {
    "torch_cpu": lambda: TorchRunner(model, "cpu"),
    "ort_cpu": lambda: ORTRunner(ONNX_PATH),
    "ort_coreml_gpu": lambda: ORTRunner(ONNX_PATH, "CoreMLExecutionProvider",
        {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}),
    "ort_coreml_all": lambda: ORTRunner(ONNX_PATH, "CoreMLExecutionProvider",
        {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
    "torch_mps": lambda: TorchRunner(model, "mps"),
}

runners = {}
for name, build in builders.items():
    try:
        t = time.perf_counter()
        runners[name] = build()
        print(f"[load ok] {name:16s} {time.perf_counter() - t:5.1f}s  active={runners[name].active}")
    except Exception as e:
        print(f"[load FAIL] {name}: {type(e).__name__}: {str(e)[:200]}")

ref = runners["torch_cpu"]
for in_name, x in inputs.items():
    print(f"\n=== Input set: {in_name}  shape={x.shape} ===")
    ref_out = ref(x)
    print(f"{'backend':16s} {'max_abs':>10s} {'mean_abs':>10s} {'top1':>6s} {'top5':>6s}")
    for name, r in runners.items():
        if name == "torch_cpu":
            continue
        try:
            m = compare(ref_out, r(x))
            if not m["shape_match"]:
                print(f"{name:16s} SHAPE MISMATCH {m}")
            else:
                print(f"{name:16s} {m['max_abs_err']:10.2e} {m['mean_abs_err']:10.2e} "
                      f"{m['top1_agreement']:6.2f} {m['top5_overlap']:6.2f}")
        except Exception as e:
            print(f"{name:16s} RUN FAIL: {type(e).__name__}: {str(e)[:200]}")
