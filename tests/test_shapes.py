import numpy as np
import pytest


@pytest.mark.parametrize("batch", [1, 4, 8, 16])
def test_output_shape_dtype_finite(backend, batch, get_runner, real_images):
    out = get_runner(backend)(real_images[:batch])
    assert out.shape == (batch, 1000)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
