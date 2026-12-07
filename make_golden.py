import os
import sys
import platform
import numpy as np
import torch
from src.model_loader import load_model
from src.inference_engine import TorchRunner
from src.data_generator import golden_inputs

PATH = "tests/golden/resnet50_logits.npz"
if os.path.exists(PATH) and "--force" not in sys.argv:
    sys.exit(f"{PATH} already exists. Golden files are never overwritten implicitly; pass --force to regenerate.")

model, preprocess, _ = load_model()
x, files = golden_inputs(preprocess)
logits = TorchRunner(model, "cpu")(x)
os.makedirs("tests/golden", exist_ok=True)
np.savez(PATH, logits=logits, files=np.array(files),
         torch_version=torch.__version__, platform=platform.platform())
print(f"Saved {PATH}: logits shape {logits.shape}, torch {torch.__version__}")
