"""The reading rule of the butter width follow-up (plan item SP5)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
import run_butter_width as R  # noqa: E402


def _o(factor):
    """One crossing with a large width: the error at fraction f is `factor[f]` times that of 0."""
    base = np.array([1.0, 1.1, 0.9, 1.0])
    fr = [0.0, 0.25, 0.5, 0.75, 1.0]
    errors = {"0->1|0": {str(f): list(base * (1.0 if f == 0 else factor[f])) for f in fr}}
    cos = {"0->1": {str(f): [0.98 + 0.001 * f] for f in fr}}
    return {"fractions": fr, "errors": errors, "cosines": cos,
            "fitted_width_nm": {"0->1": 12.0}}


def test_reading():
    v = R.read(_o({0.25: 1.0, 0.5: 1.2, 0.75: 2.0, 1.0: 3.0}))
    assert v["by_fraction"]["0.25"]["verdict"] == "does nothing"
    assert v["by_fraction"]["1.0"]["verdict"] == "hurts"
    assert v["cause_a"] and v["cause_b"]
    v = R.read(_o({0.25: 0.5, 0.5: 0.5, 0.75: 0.5, 1.0: 0.5}))
    assert v["by_fraction"]["1.0"]["verdict"] == "helps" and not v["cause_a"]


def test_cosine_of_equal_rows_is_one():
    A = np.random.default_rng(0).normal(size=(5, 40))
    assert abs(R._cosine_rows(A, A, 1.0) - 1.0) < 1e-12
