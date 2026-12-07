import os
import collections
import numpy as np
import onnx
import onnxruntime as ort
import torch
from src.model_loader import load_model
from src.model_exporter import export_onnx

os.makedirs("models", exist_ok=True)
PATH = "models/resnet50.onnx"

model, preprocess, cats = load_model()
used = export_onnx(model, PATH)
print("\nExporter used:", used)
print("onnx.checker: PASSED")

m = onnx.load(PATH)
print("\nONNX opset:", [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
print("Inputs :", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print("Outputs:", [(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])

ops = collections.Counter(n.op_type for n in m.graph.node)
print("\nOperators used:")
for op, n in ops.most_common():
    print(f"  {op}: {n}")

size_mb = sum(os.path.getsize(os.path.join("models", f)) for f in os.listdir("models")) / 1e6
print(f"\nFiles in models/ total: {size_mb:.1f} MB")

# Quick sanity check (the full comparison is built in Phase 4)
x = np.random.default_rng(0).standard_normal((2, 3, 224, 224)).astype(np.float32)
sess = ort.InferenceSession(PATH, providers=["CPUExecutionProvider"])
out_onnx = sess.run(None, {"input": x})[0]
with torch.inference_mode():
    out_torch = model(torch.from_numpy(x)).numpy()
print("\nSanity check (batch of 2 random tensors, CPU):")
print("  output shape:", out_onnx.shape)
print("  max abs diff:", float(np.abs(out_onnx - out_torch).max()))
print("  top-1 agree :", bool((out_onnx.argmax(1) == out_torch.argmax(1)).all()))
