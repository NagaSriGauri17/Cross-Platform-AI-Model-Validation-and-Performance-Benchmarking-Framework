import glob
import yaml
import numpy as np
from PIL import Image
from src.model_loader import load_model
from src.inference_engine import TorchRunner, ORTRunner
from src.validation_engine import compare

ONNX_PATH = "models/resnet50.onnx"
WNIDS = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
         "n03394916", "n03417042", "n03425413", "n03445777", "n03888257"]

cfg = yaml.safe_load(open("configs/validation_config.yaml"))
model, preprocess, cats = load_model()

# Same preprocessed tensors for every backend (deterministic: sorted, first N per class)
n = cfg["data"]["images_per_class"]
files = [f for w in WNIDS for f in sorted(glob.glob(f"datasets/imagenette2-320/val/{w}/*.JPEG"))[:n]]
real = np.stack([preprocess(Image.open(f).convert("RGB")).numpy() for f in files]).astype(np.float32)
rand = np.random.default_rng(cfg["data"]["random_seed"]).standard_normal((32, 3, 224, 224)).astype(np.float32)
datasets = {f"real_{len(real)}": real, "random_32": rand}
print(f"Loaded {len(real)} real images and 32 random tensors\n")

def build(spec):
    if spec["kind"] == "ort":
        return ORTRunner(ONNX_PATH, spec["provider"], spec.get("options"))
    return TorchRunner(model, spec["device"])

ref_runner = TorchRunner(model, "cpu")
runners = {}
for name, spec in cfg["backends"].items():
    try:
        runners[name] = build(spec)
    except Exception as e:
        print(f"[load FAIL] {name}: {type(e).__name__}: {str(e)[:150]}")

def run_chunked(runner, x, bs):
    return np.concatenate([runner(x[i:i + bs]) for i in range(0, len(x), bs)])

total = failed = 0
for ds_name, x in datasets.items():
    for bs in cfg["data"]["batch_sizes"]:
        ref_out = run_chunked(ref_runner, x, bs)
        print(f"=== {ds_name}  batch_size={bs} ===")
        print(f"{'backend':16s} {'max_abs':>10s} {'mean_abs':>10s} {'top1':>6s} {'top5':>6s}  result")
        for name, r in runners.items():
            spec = cfg["backends"][name]
            total += 1
            try:
                m = compare(ref_out, run_chunked(r, x, bs), spec["atol"], spec["rtol"])
                ok = m["shape_match"] and m["finite"] and m["within_tolerance"]
                failed += (not ok)
                print(f"{name:16s} {m['max_abs_err']:10.2e} {m['mean_abs_err']:10.2e} "
                      f"{m['top1_agreement']:6.2f} {m['top5_overlap']:6.2f}  {'PASS' if ok else 'FAIL'}")
            except Exception as e:
                failed += 1
                print(f"{name:16s} RUN FAIL: {type(e).__name__}: {str(e)[:150]}")
        print()

print(f"SUMMARY: {total - failed}/{total} checks passed, {failed} failed")
