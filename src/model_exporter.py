import torch
import onnx


def export_onnx(model, path, opset=17):
    """Export a PyTorch model to ONNX. Returns the exporter that worked."""
    model = model.cpu().eval()
    dummy = torch.randn(1, 3, 224, 224)
    kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        opset_version=opset,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    used = None
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kwargs)
        used = "legacy (dynamo=False)"
    except Exception as e:
        print(f"Legacy exporter failed: {type(e).__name__}: {str(e)[:200]}")
        print("Falling back to dynamo exporter...")
        torch.onnx.export(model, dummy, path, dynamo=True, **kwargs)
        used = "dynamo (dynamo=True)"
    onnx.checker.check_model(path)  # path form also handles large/external-data models
    return used
