"""The parts of benchmarks/run_transfer_parts.py, on made-up spectra."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
T = pytest.importorskip("run_transfer_parts")


def test_formula_and_its_inverse_agree():
    e = T.residual_from(float(T.predicted_error([40], 0.3, 1.0, 60)[0]), 40, 1.0, 60)
    assert e == pytest.approx(0.3)
    assert T.residual_from(0.01, 2, 1.0, 60) == 0.0
    big = T.predicted_error([1e9], 0.3, 1.0, 10 ** 9)[0]
    assert big == pytest.approx(0.3, rel=1e-6)


def test_formula_matches_a_simulation_of_centred_batches():
    rng = np.random.default_rng(0)
    n_fit, m, e = 30, 5, 0.4
    total = 0.0
    for _ in range(20000):
        y_fit, y = rng.normal(size=n_fit), rng.normal(size=m)
        eps = e * rng.normal(size=m)
        total += np.mean((y_fit.mean() - y.mean() + eps - eps.mean()) ** 2)
    assert np.sqrt(total / 20000) == pytest.approx(
        float(T.predicted_error([m], e, 1.0, n_fit)[0]), rel=0.02)


def test_centred_batch_removes_an_offset_of_the_target():
    rng = np.random.default_rng(1)
    w = rng.normal(size=6)
    X = rng.normal(size=(200, 6))
    y = X @ w
    fit = {"width": 0.0, "w": w, "b": 0.0, "form": "plain", "step": 1.0}
    mean_fit = X.mean(axis=0)
    Xt = X + 5.0                                    # the target instrument adds an offset
    whole = T.centred_batches(fit, mean_fit, Xt, y, 200, 1, rng)
    assert whole < 1e-9
    small = T.centred_batches(fit, mean_fit, Xt, y, 4, 200, rng)
    assert small == pytest.approx(np.std(y) * np.sqrt(1 / 4 - 1 / 200), rel=0.15)


def test_glass_corrections_and_rows():
    gt = np.array([[0.1, 0.2, 0.4], [0.1, 0.2, 0.4]])
    gs = 0.05 + 1.2 * gt
    c = T.glass_corrections(gs, gt)
    assert c["c0"] == pytest.approx(0.05) and c["c1"] == pytest.approx(1.2)
    assert np.allclose(c["difference"], gs[0] - gt[0])
    Xt = np.array([[0.5, 0.6, 0.7]])
    zero = np.zeros(3)
    assert np.allclose(T.glass_rows("glass offset and gain", Xt, c, zero, zero), 0.05 + 1.2 * Xt)
    assert np.allclose(T.glass_rows("glass difference", Xt, c, zero, zero), Xt + c["difference"])
    assert np.allclose(T.glass_rows("as measured", Xt, c, zero, zero), Xt)
    assert np.allclose(T.glass_rows("each instrument centred", Xt, c, zero + 1, zero), 1.0)
    assert T.cosine(np.array([1.0, 0.0]), np.array([2.0, 0.0])) == pytest.approx(1.0)
