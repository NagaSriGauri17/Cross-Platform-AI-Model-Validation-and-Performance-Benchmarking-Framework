import numpy as np


def compare(ref: np.ndarray, test: np.ndarray, atol=None, rtol=None) -> dict:
    """Compare two logit arrays [N, classes]. `ref` is the reference.
    Pass rule: max absolute error <= atol. (rtol is accepted but unused:
    relative error is reported, but near-zero logits make it a poor pass criterion.)"""
    if ref.shape != test.shape:
        return {"shape_match": False, "ref_shape": ref.shape, "test_shape": test.shape}
    diff = np.abs(ref - test)
    rel = diff / np.maximum(np.abs(ref), 1e-8)
    top5_ref = np.argsort(-ref, axis=1)[:, :5]
    top5_test = np.argsort(-test, axis=1)[:, :5]
    top5 = np.mean([len(set(a) & set(b)) / 5 for a, b in zip(top5_ref, top5_test)])
    result = {
        "shape_match": True,
        "finite": bool(np.isfinite(test).all()),
        "max_abs_err": float(diff.max()),
        "mean_abs_err": float(diff.mean()),
        "max_rel_err": float(rel.max()),
        "top1_agreement": float((ref.argmax(1) == test.argmax(1)).mean()),
        "top5_overlap": float(top5),
    }
    if atol is not None:
        result["within_tolerance"] = bool(diff.max() <= atol)
    return result
