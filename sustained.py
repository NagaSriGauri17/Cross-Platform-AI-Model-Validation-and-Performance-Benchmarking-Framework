# Sustained load: does throughput drop over time on a fanless MacBook Air?
import time
import numpy as np
from src.inference_engine import ORTRunner

BS, DURATION, WINDOW = 8, 120, 15
r = ORTRunner("models/resnet50.onnx")
x = np.random.default_rng(0).standard_normal((BS, 3, 224, 224)).astype(np.float32)
for _ in range(10):
    r(x)
start = win_start = time.perf_counter()
n = 0
while True:
    r(x)
    n += BS
    now = time.perf_counter()
    if now - win_start >= WINDOW:
        print(f"t={now - start:5.0f}s  {n / (now - win_start):7.1f} img/s")
        n, win_start = 0, now
    if now - start >= DURATION:
        break
