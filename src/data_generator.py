import numpy as np
from PIL import Image, ImageFilter


def synthetic_images():
    """Deterministic edge-case images (PIL), generated in code."""
    rng = np.random.default_rng(0)
    h = w = 256

    def rnd(shape, hi=256):
        return rng.integers(0, hi, size=shape, dtype=np.uint8)

    def img(a):
        return Image.fromarray(np.asarray(a).astype(np.uint8))

    grad = np.tile(np.linspace(0, 255, w), (h, 1))
    yy, xx = np.indices((h, w))
    checker = (((yy // 16) + (xx // 16)) % 2) * 255

    out = {
        "black": img(np.zeros((h, w, 3))),
        "white": img(np.full((h, w, 3), 255)),
        "uniform_noise": img(rnd((h, w, 3))),
        "gradient": img(np.stack([grad] * 3, axis=-1)),
        "checkerboard": img(np.stack([checker] * 3, axis=-1)),
        "heavy_blur": img(rnd((h, w, 3))).filter(ImageFilter.GaussianBlur(12)),
        "very_dark": img(rnd((h, w, 3), 8)),
        "extreme_contrast": img(rnd((h, w, 3), 2) * 255),
        "grayscale_mode_L": img(rnd((h, w))),
        "rgba_with_alpha": img(rnd((h, w, 4))),
        "tiny_8x8": img(rnd((8, 8, 3))),
        "large_4000x3000": img(rnd((3000, 4000, 3))),
    }
    return out


def invalid_inputs():
    """Malformed tensors. Expected behaviour: a controlled error, never a crash."""
    rng = np.random.default_rng(1)
    good = lambda *s: rng.standard_normal(s).astype(np.float32)
    return {
        "float64_dtype": good(1, 3, 224, 224).astype(np.float64),
        "wrong_size_128x128": good(1, 3, 128, 128),
        "one_channel": good(1, 1, 224, 224),
        "nan_filled": np.full((1, 3, 224, 224), np.nan, dtype=np.float32),
        "empty_batch": np.zeros((0, 3, 224, 224), dtype=np.float32),
        "missing_batch_dim_3d": good(3, 224, 224),
    }


def golden_inputs(preprocess, n_random=8, seed=123):
    """Fixed inputs for the regression golden file:
    first Imagenette val image of each class + seeded random tensors."""
    import glob
    wnids = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
             "n03394916", "n03417042", "n03425413", "n03445777", "n03888257"]
    files = [sorted(glob.glob(f"datasets/imagenette2-320/val/{w}/*.JPEG"))[0] for w in wnids]
    real = np.stack([preprocess(Image.open(f).convert("RGB")).numpy() for f in files]).astype(np.float32)
    rand = np.random.default_rng(seed).standard_normal((n_random, 3, 224, 224)).astype(np.float32)
    return np.concatenate([real, rand]), files
