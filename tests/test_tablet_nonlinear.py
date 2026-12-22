"""The parts of benchmarks/run_tablet_nonlinear.py, on synthetic data."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
import run_tablet_nonlinear as T  # noqa: E402


def test_stray_light_bends_only_high_absorbance():
    A = np.array([[0.5, 3.0, 6.0]])
    B = T.stray_light(A, 1e-4)
    assert abs(B[0, 0] - 0.5) < 1e-3
    assert 0.03 < A[0, 1] - B[0, 1] < 0.06
    assert B[0, 2] < 4.01                      # the ceiling is -log10(share)
    assert np.allclose(T.stray_light(A, 0.0), A)


def test_slopes_are_differences_over_the_step():
    A = np.array([[1.0, 3.0, 6.0]])
    assert np.allclose(T.described(A, 2.0, "slope"), [[1.0, 1.5]])
    assert np.allclose(T.described(A, 2.0, "plain"), A)


def test_ridge_path_equals_a_direct_solution():
    rng = np.random.default_rng(0)
    F = rng.normal(size=(40, 6))
    Y = F @ rng.normal(size=(6, 2)) + 0.1 * rng.normal(size=(40, 2)) + 3.0
    tr, te = np.arange(30), np.arange(30, 40)
    P = T.ridge_path(F @ F.T, Y, tr, te, ridges=(1e-2,))[0]
    Fc = F[tr] - F[tr].mean(axis=0)
    lam = 1e-2 * np.trace(Fc @ Fc.T) / len(tr)
    w = np.linalg.solve(Fc.T @ Fc + lam * np.eye(6), Fc.T @ (Y[tr] - Y[tr].mean(axis=0)))
    assert np.allclose(P, (F[te] - F[tr].mean(axis=0)) @ w + Y[tr].mean(axis=0))


def test_gaussian_layer_uses_the_median_of_the_training_rows():
    rng = np.random.default_rng(1)
    F = rng.normal(size=(12, 3))
    train = np.arange(8)
    G = T.gaussian_layer(F @ F.T, train, 2.0)
    d2 = ((F[:, None, :] - F[None, :, :]) ** 2).sum(axis=2)
    med = np.median(d2[np.ix_(train, train)][np.triu_indices(8, 1)])
    assert np.allclose(G, np.exp(-d2 / (4.0 * med)))
    assert np.allclose(np.diag(G), 1.0)


def test_pls_path_gives_the_model_of_every_size():
    from sklearn.cross_decomposition import PLSRegression

    rng = np.random.default_rng(2)
    F = rng.normal(size=(50, 8))
    y = F[:, 0] - 2 * F[:, 1] + 0.05 * rng.normal(size=50)
    tr, te = np.arange(35), np.arange(35, 50)
    P = T.pls_path(F, y, tr, te, 4)
    for k in (1, 3):
        direct = PLSRegression(n_components=k, scale=False).fit(F[tr], y[tr]).predict(F[te])
        assert np.allclose(P[k - 1], np.ravel(direct), atol=1e-8)


def test_corrected_interval_is_wider_than_the_plain_one():
    d = np.array([-0.02, 0.01, -0.03, 0.00, -0.01, -0.02, 0.02, -0.04, -0.01, 0.00])
    mean, lo, hi = T.corrected_interval(d, 0.25)
    plain = 2.262 * d.std(ddof=1) / np.sqrt(len(d))
    assert mean == pytest.approx(d.mean())
    assert (hi - lo) / 2 == pytest.approx(plain * np.sqrt(1 + 0.25 * len(d)), rel=1e-3)
    assert T.verdict(-0.03, -0.01) == "gain" and T.verdict(-0.01, 0.01) == "equal"
    assert T.verdict(0.01, 0.02) == "loss"


def test_the_gaussian_layer_wins_on_a_bent_target_and_not_on_a_linear_one():
    rng = np.random.default_rng(3)
    n = 300
    A = rng.normal(size=(n, 4))
    linear = A @ rng.normal(size=4)
    bent = np.sin(1.5 * A[:, 0]) * 3 + A[:, 1] ** 2
    Y = np.column_stack([linear, bent]) + 0.05 * rng.normal(size=(n, 2))
    rows = {f: T.described(A, 1.0, f) for f in T.FORMS}
    kernels = {f: F @ F.T for f, F in rows.items()}
    te = np.arange(0, n, 3)
    tr = np.setdiff1d(np.arange(n), te)
    folds = T.inner_folds(len(tr), 4, rng)
    lin = T.kernel_models(kernels, Y, tr, te, folds, (0.0,))
    gau = T.kernel_models(kernels, Y, tr, te, folds, T.LENGTHS)
    err = lambda m, j: T.rmse(m[j]["prediction"], Y[te, j])          # noqa: E731
    assert err(gau, 1) < 0.8 * err(lin, 1)
    assert err(gau, 0) < 1.5 * err(lin, 0) and err(lin, 0) < 0.2
    assert lin[0]["rows"] == "plain"
