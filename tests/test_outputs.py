import pytest

from src.validation_engine import compare


@pytest.mark.parametrize("batch", [1, 4, 8, 16])
def test_real_images_match_reference(backend, batch, get_runner, ref_runner, real_images, cfg):
    x = real_images[:batch]
    m = compare(ref_runner(x), get_runner(backend)(x), cfg["backends"][backend]["atol"])
    assert m["shape_match"] and m["finite"], m
    assert m["within_tolerance"], m
    assert m["top1_agreement"] == 1.0, m


def test_random_tensors_match_reference(backend, get_runner, ref_runner, random_inputs, cfg):
    m = compare(ref_runner(random_inputs), get_runner(backend)(random_inputs),
                cfg["backends"][backend]["atol"])
    assert m["shape_match"] and m["finite"] and m["within_tolerance"], m
