from src.inference_engine import TorchRunner, ORTRunner


def build_runners(cfg, model, onnx_path):
    runners = {}
    for name, spec in cfg["backends"].items():
        try:
            if spec["kind"] == "ort":
                runners[name] = ORTRunner(onnx_path, spec["provider"], spec.get("options"))
            else:
                runners[name] = TorchRunner(model, spec["device"])
        except Exception as e:
            print(f"[load FAIL] {name}: {type(e).__name__}: {str(e)[:150]}")
    return runners
