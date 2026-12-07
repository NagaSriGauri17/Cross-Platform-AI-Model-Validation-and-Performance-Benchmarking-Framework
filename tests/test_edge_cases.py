import numpy as np
import pytest

from src.data_generator import invalid_inputs, synthetic_images
from src.validation_engine import compare

SYNTH = synthetic_images()
INVALID = invalid_inputs()


@pytest.mark.parametrize("img_name", list(SYNTH))
def test_synthetic_image_matches_reference(backend, img_name, get_runner, ref_runner, preprocess, cfg):
    x = preprocess(SYNTH[img_name].convert("RGB")).unsqueeze(0).numpy().astype(np.float32)
    m = compare(ref_runner(x), get_runner(backend)(x), cfg["backends"][backend]["atol"])
    assert m["shape_match"] and m["finite"] and m["within_tolerance"], m


# The exception TYPE differs between backends (RuntimeError, TypeError, ValueError,
# ONNX Runtime InvalidArgument), so we only require a controlled error with a message.
@pytest.mark.parametrize("bad", ["float64_dtype", "one_channel", "missing_batch_dim_3d"])
def test_invalid_input_raises_controlled_error(backend, bad, get_runner):
    with pytest.raises(Exception) as err:
        get_runner(backend)(INVALID[bad])
    assert str(err.value).strip()


def test_wrong_spatial_size_behaviour(backend, get_runner, cfg):
    """Documented divergence: ONNX has fixed H/W (only batch is dynamic), PyTorch accepts 128x128."""
    x, r = INVALID["wrong_size_128x128"], get_runner(backend)
    if cfg["backends"][backend]["kind"] == "ort":
        with pytest.raises(Exception, match="(?i)invalid dimensions"):
            r(x)
    else:
        assert r(x).shape == (1, 1000)


def test_empty_batch_behaviour(backend, get_runner, cfg):
    """Observed: CoreML provider rejects a zero-element dynamic input; CPU paths return (0, 1000)."""
    x, r = INVALID["empty_batch"], get_runner(backend)
    if "CoreML" in cfg["backends"][backend].get("provider", ""):
        with pytest.raises(Exception, match="(?i)non-zero status|zero elements"):
            r(x)
    else:
        assert r(x).shape == (0, 1000)


def test_nan_input_is_flagged(backend, get_runner, ref_runner, cfg):
    """Backends disagree on NaN input (some return NaN, some finite values); validation must flag it."""
    x = INVALID["nan_filled"]
    m = compare(ref_runner(x), get_runner(backend)(x), cfg["backends"][backend]["atol"])
    assert not (m["finite"] and m["within_tolerance"]), m
