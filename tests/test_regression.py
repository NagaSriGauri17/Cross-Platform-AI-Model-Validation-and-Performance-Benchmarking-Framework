import os

import numpy as np
import pytest

from src.data_generator import golden_inputs
from src.validation_engine import compare

GOLDEN = "tests/golden/resnet50_logits.npz"
pytestmark = pytest.mark.skipif(
    not os.path.exists(GOLDEN), reason="golden file missing: run `python make_golden.py`")


@pytest.fixture(scope="module")
def golden(preprocess):
    g = np.load(GOLDEN)
    x, files = golden_inputs(preprocess)
    assert [str(f) for f in g["files"]] == files, "golden input list changed"
    return x, g["logits"]


def test_onnx_cpu_matches_golden(golden, get_runner, cfg):
    x, ref = golden
    m = compare(ref, get_runner("ort_cpu")(x), cfg["backends"]["ort_cpu"]["atol"])
    assert m["shape_match"] and m["finite"] and m["within_tolerance"], m
    assert m["top1_agreement"] == 1.0, m
