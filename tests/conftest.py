import glob
import os

import numpy as np
import onnxruntime as ort
import pytest
import torch
import yaml
from PIL import Image

from src.inference_engine import TorchRunner
from src.model_loader import load_model
from src.runner_factory import build_runners

ONNX_PATH = os.environ.get("ONNX_PATH", "models/resnet50.onnx")
CONFIG_PATH = "configs/validation_config.yaml"
WNIDS = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
         "n03394916", "n03417042", "n03425413", "n03445777", "n03888257"]


def backend_available(spec):
    if spec["kind"] == "torch" and spec.get("device") == "mps":
        return torch.backends.mps.is_available()
    if spec["kind"] == "ort":
        return spec["provider"] in ort.get_available_providers()
    return True


def pytest_generate_tests(metafunc):
    """Any test that takes a `backend` argument runs once per backend in the config."""
    if "backend" in metafunc.fixturenames:
        names = list(yaml.safe_load(open(CONFIG_PATH))["backends"])
        metafunc.parametrize("backend", names)


@pytest.fixture(scope="session")
def cfg():
    return yaml.safe_load(open(CONFIG_PATH))


@pytest.fixture(scope="session")
def model_bundle():
    return load_model()


@pytest.fixture(scope="session")
def model(model_bundle):
    return model_bundle[0]


@pytest.fixture(scope="session")
def preprocess(model_bundle):
    return model_bundle[1]


@pytest.fixture(scope="session")
def ref_runner(model):
    return TorchRunner(model, "cpu")


@pytest.fixture(scope="session")
def runners(cfg, model):
    sub = dict(cfg)
    sub["backends"] = {n: s for n, s in cfg["backends"].items() if backend_available(s)}
    return build_runners(sub, model, ONNX_PATH)


@pytest.fixture
def get_runner(runners, cfg):
    def _get(name):
        if not backend_available(cfg["backends"][name]):
            pytest.skip(f"{name}: provider/device not available on this machine")
        assert name in runners, f"{name} is available on this machine but failed to load"
        return runners[name]
    return _get


@pytest.fixture(scope="session")
def real_images(preprocess):
    files = []
    for w in WNIDS:
        files += sorted(glob.glob(f"datasets/imagenette2-320/val/{w}/*.JPEG"))[:2]
    assert len(files) == 20, "Imagenette validation images not found under datasets/"
    return np.stack([preprocess(Image.open(f).convert("RGB")).numpy() for f in files]).astype(np.float32)


@pytest.fixture(scope="session")
def random_inputs():
    return np.random.default_rng(0).standard_normal((8, 3, 224, 224)).astype(np.float32)
