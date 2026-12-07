import collections
import datetime
import glob
import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from PIL import Image

from src.env_info import collect
from src.inference_engine import TorchRunner
from src.model_loader import load_model
from src.report_generator import write_reports
from src.runner_factory import build_runners
from src.validation_engine import compare

ONNX_PATH = os.environ.get("ONNX_PATH", "models/resnet50.onnx")
WNIDS = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
         "n03394916", "n03417042", "n03425413", "n03445777", "n03888257"]
IMAGES_PER_CLASS = 4


def run_pytest():
    os.makedirs("reports", exist_ok=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "--junitxml=reports/junit.xml"], capture_output=True, text=True)
    cases = []
    for tc in ET.parse("reports/junit.xml").iter("testcase"):
        outcome, msg = "passed", ""
        for child in tc:
            if child.tag in ("failure", "error"):
                outcome, msg = "failed", " ".join((child.get("message") or "").split())[:400]
            elif child.tag == "skipped":
                outcome, msg = "skipped", (child.get("message") or "")[:200]
        cases.append({"file": tc.get("classname", "").split(".")[-1] + ".py",
                      "name": tc.get("name"), "outcome": outcome, "message": msg})
    by_file = collections.defaultdict(lambda: {"passed": 0, "failed": 0, "skipped": 0})
    for c in cases:
        by_file[c["file"]][c["outcome"]] += 1
    count = lambda o: sum(1 for c in cases if c["outcome"] == o)
    return {"total": len(cases), "passed": count("passed"), "failed": count("failed"),
            "skipped": count("skipped"), "by_file": dict(sorted(by_file.items())),
            "failures": [c for c in cases if c["outcome"] == "failed"]}


def chunked(runner, x, bs):
    return np.concatenate([runner(x[i:i + bs]) for i in range(0, len(x), bs)])


def run_validation(cfg, model, preprocess):
    files = [f for w in WNIDS
             for f in sorted(glob.glob(f"datasets/imagenette2-320/val/{w}/*.JPEG"))[:IMAGES_PER_CLASS]]
    x = np.stack([preprocess(Image.open(f).convert("RGB")).numpy() for f in files]).astype(np.float32)
    ref = TorchRunner(model, "cpu")
    runners = build_runners(cfg, model, ONNX_PATH)
    rows = []
    for bs in cfg["data"]["batch_sizes"]:
        ref_out = chunked(ref, x, bs)
        for name, r in runners.items():
            atol = cfg["backends"][name]["atol"]
            row = {"backend": name, "batch_size": bs, "atol": atol, "max_abs_err": None,
                   "mean_abs_err": None, "top1_agreement": None, "top5_overlap": None}
            try:
                m = compare(ref_out, chunked(r, x, bs), atol)
                ok = (m["shape_match"] and m["finite"] and m["within_tolerance"]
                      and m["top1_agreement"] == 1.0)
                row.update({k: m[k] for k in ("max_abs_err", "mean_abs_err", "top1_agreement", "top5_overlap")})
                row["status"] = "PASS" if ok else "FAIL"
            except Exception as e:
                row["status"], row["error"] = "ERROR", str(e)[:200]
            rows.append(row)
    return {
        "note": f"{len(x)} real Imagenette validation images ({IMAGES_PER_CLASS} per class), logits compared. "
                "Pass = shape OK, finite, max abs error <= atol, top-1 agreement 1.0.",
        "rows": rows,
        "passed": sum(r["status"] == "PASS" for r in rows),
        "total": len(rows),
        "load_failures": [n for n in cfg["backends"] if n not in runners],
    }


def main():
    cfg = yaml.safe_load(open("configs/validation_config.yaml"))
    model, preprocess, _ = load_model()

    print("1/3 running pytest suite ...")
    tests = run_pytest()
    print(f"    {tests['passed']} passed, {tests['failed']} failed, {tests['skipped']} skipped")
    print("2/3 running numerical validation ...")
    validation = run_validation(cfg, model, preprocess)
    print(f"    {validation['passed']}/{validation['total']} checks passed")

    benchmark = None
    if os.path.exists("reports/benchmark_results.json"):
        benchmark = json.load(open("reports/benchmark_results.json"))

    overall = "PASS" if (tests["failed"] == 0 and validation["passed"] == validation["total"]
                         and not validation["load_failures"]) else "FAIL"
    report = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "overall": overall,
        "environment": collect(),
        "model": {
            "weights": "torchvision ResNet50 IMAGENET1K_V2",
            "onnx_file": ONNX_PATH,
            "onnx_size_mb": round(os.path.getsize(ONNX_PATH) / 1e6, 1),
            "onnx_sha256_prefix": hashlib.sha256(open(ONNX_PATH, "rb").read()).hexdigest()[:16],
        },
        "tests": tests, "validation": validation, "benchmark": benchmark,
    }
    print("3/3 writing reports ...")
    write_reports(report)
    print(f"Overall: {overall}\nWrote reports/validation_report.json and reports/validation_report.html")


if __name__ == "__main__":
    main()
