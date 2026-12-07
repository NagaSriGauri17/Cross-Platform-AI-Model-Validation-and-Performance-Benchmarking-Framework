import yaml
import numpy as np
from src.model_loader import load_model
from src.inference_engine import TorchRunner
from src.runner_factory import build_runners
from src.validation_engine import compare
from src.data_generator import synthetic_images, invalid_inputs

ONNX_PATH = "models/resnet50.onnx"
cfg = yaml.safe_load(open("configs/validation_config.yaml"))
model, preprocess, cats = load_model()
ref = TorchRunner(model, "cpu")
runners = build_runners(cfg, model, ONNX_PATH)

print("\nPART 1: synthetic edge-case images (max abs err vs torch_cpu; ok = within tolerance)")
names = list(runners)
print(f"{'image':18s} {'reference top-1':20s} " + " ".join(f"{n[:14]:>14s}" for n in names))
bad = 0
for img_name, img in synthetic_images().items():
    x = preprocess(img.convert("RGB")).unsqueeze(0).numpy().astype(np.float32)
    ref_out = ref(x)
    cells = []
    for n, r in runners.items():
        try:
            m = compare(ref_out, r(x), cfg["backends"][n]["atol"])
            ok = m["shape_match"] and m["finite"] and m["within_tolerance"]
            bad += (not ok)
            cells.append(f"{m['max_abs_err']:.1e} {'ok' if ok else 'XX'}")
        except Exception as e:
            bad += 1
            cells.append("ERROR")
    print(f"{img_name:18s} {cats[int(ref_out.argmax())][:20]:20s} " + " ".join(f"{c:>14s}" for c in cells))
print(f"Edge-image checks outside tolerance or erroring: {bad}")

print("\nPART 2: invalid inputs (observed behaviour per backend)")
all_runners = {"torch_cpu": ref, **runners}
for in_name, x in invalid_inputs().items():
    print(f"\n== {in_name}  shape={x.shape} dtype={x.dtype}")
    for n, r in all_runners.items():
        try:
            out = r(x)
            print(f"  {n:16s} returned shape={out.shape} all_finite={bool(np.isfinite(out).all())}")
        except Exception as e:
            msg = " ".join(str(e).split())[:90]
            print(f"  {n:16s} raised {type(e).__name__}: {msg}")
