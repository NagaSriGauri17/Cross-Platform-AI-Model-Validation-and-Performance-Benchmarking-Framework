import time
import numpy as np
import psutil


def bench(fn, batch, warmup=10, iters=50):
    """Time fn() after warm-up. Returns latency stats in ms and throughput in images/s."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000.0)
    a = np.array(times)
    return {
        "mean_ms": float(a.mean()),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "std_ms": float(a.std()),
        "throughput_img_s": float(batch / (a.mean() / 1000.0)),
    }


def rss_mb():
    return psutil.Process().memory_info().rss / 1e6
