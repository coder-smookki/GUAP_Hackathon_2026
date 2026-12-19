"""Finiteness-checked fitting and prediction.

NumPy builds that use Apple Accelerate raise spurious "encountered in matmul"
warnings with finite results. These helpers verify that inputs, fitted
coefficients and outputs are finite, and only then silence that one warning
text locally; no warning filter is changed globally.
"""
from __future__ import annotations

import warnings

import numpy as np

MATMUL_WARNING = r".*encountered in matmul"


def assert_finite(*arrays, name: str = "array") -> None:
    """Raise ValueError if any array holds NaN or infinity."""
    for i, a in enumerate(arrays):
        if not np.isfinite(np.asarray(a, dtype=float)).all():
            raise ValueError(f"{name}[{i}] is not finite")


def _estimators(model):
    """Yield the model and, for pipelines, every step."""
    yield model
    for _, step in getattr(model, "steps", []):
        yield step


def assert_model_finite(model) -> None:
    """Check coef_, intercept_, mean_ and scale_ of a fitted model or pipeline."""
    for est in _estimators(model):
        for attr in ("coef_", "intercept_", "mean_", "scale_"):
            v = getattr(est, attr, None)
            if v is not None:
                assert_finite(v, name=f"{type(est).__name__}.{attr}")


def fit_checked(model, X, y, **fit_params):
    """Fit after checking X, then verify fitted parameters."""
    assert_finite(X, name="X")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MATMUL_WARNING, category=RuntimeWarning)
        model.fit(X, y, **fit_params)
    assert_model_finite(model)
    return model


def call_checked(fn, X):
    """Call a prediction method after checking X and verify a numeric output."""
    assert_finite(X, name="X")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MATMUL_WARNING, category=RuntimeWarning)
        out = fn(X)
    if np.asarray(out).dtype.kind in "fc":
        assert_finite(out, name=f"{getattr(fn, '__name__', 'output')}")
    return out
