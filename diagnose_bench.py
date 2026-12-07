import os
import numpy as np
import onnxruntime as ort
from src.model_loader import load_model
from src.inference_engine import TorchRunner
from src.benchmark_engine import bench

model, _, _ = load_model()
ref = TorchRunner(model, "cpu")
rng = np.random.default_rng(0)

print("A) torch_cpu by batch size (16 and 8 each measured twice, in mixed order)")
for bs in [16, 8, 16, 12, 24, 32, 8]:
    x = rng.standard_normal((bs, 3, 224, 224)).astype(np.float32)
    r = bench(lambda: ref(x), bs, warmup=3, iters=10)
    print(f"  bs={bs:2d}  {r['mean_ms']:8.1f} ms  {r['throughput_img_s']:7.1f} img/s")

print(f"\nB) ort_cpu, batch 8, by intra_op_num_threads (cpu_count={os.cpu_count()})")
x = rng.standard_normal((8, 3, 224, 224)).astype(np.float32)
for t in [0, 2, 4, os.cpu_count()]:
    so = ort.SessionOptions()
    if t:
        so.intra_op_num_threads = t
    s = ort.InferenceSession("models/resnet50.onnx", so, providers=["CPUExecutionProvider"])
    r = bench(lambda: s.run(None, {"input": x}), 8, warmup=3, iters=10)
    print(f"  threads={'default' if t == 0 else t:>7}  {r['mean_ms']:8.1f} ms  {r['throughput_img_s']:7.1f} img/s")
