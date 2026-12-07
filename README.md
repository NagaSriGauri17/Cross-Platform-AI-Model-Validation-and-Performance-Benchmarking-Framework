# Cross-Platform AI Model Validation and Performance Benchmarking Framework

A Python framework that validates a PyTorch model after conversion to ONNX: it compares outputs across inference backends, probes unusual and invalid inputs, benchmarks latency and throughput, runs automated regression tests, and writes JSON and HTML reports.

Reference model: torchvision ResNet-50 (IMAGENET1K_V2 weights). Stack: Python, PyTorch, ONNX, ONNX Runtime, NumPy, Pytest, Jinja2, CoreML and Apple MPS.

## What it validates

Backends (all compared against the PyTorch CPU FP32 reference, on logits rather than softmax):

| Backend | Description |
|---|---|
| torch_cpu | Reference |
| ort_cpu | ONNX Runtime, CPU provider |
| ort_coreml_cpu / ort_coreml_gpu / ort_coreml_all | ONNX Runtime CoreML provider, compute units CPUOnly / CPUAndGPU / ALL (as requested) |
| torch_mps | PyTorch on the Apple GPU |

Checks: output shape, dtype and finiteness, max/mean absolute error, relative error, top-1 agreement, top-5 overlap, tolerance pass/fail, batch sizes 1/4/8/16 (including partial last batches), 12 synthetic edge-case images, 6 kinds of invalid input, a golden-file regression test, and benchmarks.

## Scope (read this first)

This is software-level validation on one machine: Apple M4 MacBook Air, macOS. It does **not** cover Linux, NVIDIA CUDA, AMD ROCm/HIP, or physical board-level validation. No claims about those are made here.

## Environment (from the generated report)

Apple M4, 10 logical cores, 17.2 GB RAM, macOS 27.2.1, Python 3.11.15, torch 2.15.0, torchvision 0.29.2, onnx 1.23.2, onnxruntime 1.32.0, numpy 2.4.6. Exact versions are pinned in requirements.txt.

## Results

**Dataset:** Imagenette 320px validation split (3,925 images, 10 ImageNet classes) plus generated edge cases and seeded random tensors. Folder-to-class mapping was checked by printing the class names.

**Baseline accuracy** (sanity check only, not the goal of the project): ResNet-50 top-1 on the 10 Imagenette classes = 3422/3925 = 0.872.

**ONNX export:** legacy exporter (dynamo=False), opset 17, dynamic batch axis, fixed 224x224. onnx.checker passes. 53 Conv, 49 Relu, 16 Add, 1 MaxPool, 1 GlobalAveragePool, 1 Flatten, 1 Gemm. File size 102.1 MB.

**Numerical agreement:** every backend matched the reference on all checks. Worst observed max absolute logit error was 7.9e-05 (100 real images, batch sizes 1-16, 5 backends) and 6.7e-05 on the 12 edge-case images, with top-1 and top-5 agreement of 1.00. The pass tolerance is atol = 2e-4, chosen as roughly 2.5x the worst observed error. It was set from measurements, not derived from a specification.

**Tests:** 145 Pytest tests pass (conversion, shapes, outputs per backend and batch, edge cases, backend loading, regression).

**Performance** (end-to-end per call including host/device copies; 10 warm-up runs, 50 timed runs, median of 3 repeats; images/s):

| Backend | bs 1 | bs 4 | bs 8 | bs 16 |
|---|---|---|---|---|
| torch_cpu | 74.4 | 70.3 | 72.5 | 11.3 |
| ort_cpu | 62.1 | 39.3 | 42.6 | 38.9 |
| ort_coreml_cpu | 95.2 | 101.9 | 99.0 | 93.0 |
| ort_coreml_gpu | 175.8 | 218.1 | 222.7 | 199.2 |
| ort_coreml_all | 172.8 | 217.9 | 218.2 | 199.1 |
| torch_mps | 73.2 | 124.3 | 136.2 | 129.5 |

## Findings

1. **Top-1 agreement alone missed an injected bug.** With normalization skipped on the ONNX path only, top-1 agreement was still 0.96, but max logit error was 2.77 (tolerance 2e-4) and top-5 overlap fell to 0.75. Comparing logits caught it.
2. **CoreML partially falls back to CPU.** ONNX Runtime reported 121 of 122 graph nodes supported by CoreML, split into 2 partitions. Registering the provider does not mean every operator ran on Apple hardware.
3. **CoreML compute units.** CPUAndGPU and ALL gave identical numerics and throughput within about 2%, while CPUOnly differed slightly. Whether the Neural Engine was used was not determined, so results are described as "requested", not "ran on".
4. **Input handling differs by backend.** A 128x128 input is accepted by PyTorch (CPU and MPS) but rejected by all ONNX Runtime backends, because only the batch axis is dynamic. NaN input produced NaN logits on some backends and finite values on others. An empty batch returns (0, 1000) on CPU paths but raises an error on all CoreML backends.
5. **Reproducible slowdown in PyTorch CPU.** Throughput dropped from about 73 img/s at batch 12 to about 12.5 img/s at batches 16, 24 and 32 on this machine, reproducibly and independent of run order. The cause was not investigated.
6. **ONNX Runtime CPU was slower than PyTorch CPU** at batch sizes 1 to 16 here (e.g. 42.6 vs 72.5 img/s at batch 8). Changing the thread count did not close the gap. The cause was not determined.
7. **Throughput drift under sustained load.** ort_cpu at batch 8 for 2 minutes slid from 43.9 to 40.2 img/s (about 8%). This is consistent with thermal throttling on a fanless laptop, but temperature was not measured.

## Regression detection

<<FILL IN AFTER RUNNING demo_regression.py AND THE PYTEST STEP: the table of noise scale vs max error vs verdict, which tests failed, and the PASS/FAIL report screenshots in reports/examples/>>

## How to run

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    # download Imagenette 320px into datasets/ (see datasets/README.md)
    python export_model.py      # PyTorch -> ONNX
    python make_golden.py       # create regression golden file (once)
    pytest -q                   # automated tests
    python benchmark.py         # performance (optional)
    python main.py              # JSON + HTML report in reports/

## Limitations

- Single machine; benchmark numbers are not comparable to other hardware.
- Tolerances were derived from observed errors on this machine.
- One model (ResNet-50). The runner and config structure are intended to take other models, but that was not tested.
- Memory measurements were taken but are not reported because they were dominated by one-time allocation.
