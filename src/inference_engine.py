import copy
import numpy as np
import onnxruntime as ort
import torch


class TorchRunner:
    def __init__(self, model, device="cpu"):
        self.device = device
        # deepcopy: Module.to() moves in place, so each runner needs its own model
        self.model = copy.deepcopy(model).to(device).eval()
        self.active = [f"torch:{device}"]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            out = self.model(torch.from_numpy(x).to(self.device))
        if self.device == "mps":
            torch.mps.synchronize()
        return out.cpu().numpy()


class ORTRunner:
    def __init__(self, onnx_path, provider="CPUExecutionProvider", options=None):
        providers = [(provider, options or {})]
        if provider != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")  # fallback for unsupported ops
        self.sess = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.active = self.sess.get_providers()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.input_name: x})[0]
