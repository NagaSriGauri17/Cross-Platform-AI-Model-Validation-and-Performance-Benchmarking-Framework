# Proves the validation can FAIL: inject a classic bug (ONNX path skips normalization).
import glob
import numpy as np
from PIL import Image
from src.model_loader import load_model
from src.inference_engine import TorchRunner, ORTRunner
from src.validation_engine import compare

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

model, preprocess, cats = load_model()
files = sorted(glob.glob("datasets/imagenette2-320/val/*/*.JPEG"))[::40]
x_good = np.stack([preprocess(Image.open(f).convert("RGB")).numpy() for f in files]).astype(np.float32)
x_bad = (x_good * STD + MEAN).astype(np.float32)  # un-normalized = the injected bug

ref_out = TorchRunner(model, "cpu")(x_good)
ort_out = ORTRunner("models/resnet50.onnx")(x_bad)
m = compare(ref_out, ort_out, atol=2e-4)
print(f"{len(files)} images, correct preprocessing on torch, normalization skipped on ONNX")
print(f"max_abs_err={m['max_abs_err']:.3e}  top1_agreement={m['top1_agreement']:.2f}  "
      f"top5_overlap={m['top5_overlap']:.2f}")
print("Result:", "PASS (BAD: bug was NOT caught)" if m["within_tolerance"] else "FAIL (GOOD: bug caught)")
