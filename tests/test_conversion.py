import os

import onnx

PATH = os.environ.get("ONNX_PATH", "models/resnet50.onnx")


def dims(t):
    return [d.dim_param or d.dim_value for d in t.type.tensor_type.shape.dim]


def test_onnx_file_exists():
    assert os.path.exists(PATH)


def test_onnx_checker_passes():
    onnx.checker.check_model(PATH)


def test_input_output_spec():
    m = onnx.load(PATH)
    assert m.graph.input[0].name == "input" and m.graph.output[0].name == "logits"
    assert dims(m.graph.input[0]) == ["batch", 3, 224, 224]
    assert dims(m.graph.output[0]) == ["batch", 1000]


def test_expected_operators_present():
    ops = {n.op_type for n in onnx.load(PATH).graph.node}
    assert {"Conv", "Relu", "Add", "MaxPool", "GlobalAveragePool", "Gemm"} <= ops
