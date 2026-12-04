"""Tests for the pieces of benchmarks/run_gauss_view.py that do not need the cached features."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

import run_gauss_view as G  # noqa: E402


def _cosine_kernel(n=60, d=8, seed=0):
    rs = np.random.RandomState(seed)
    X = rs.randn(n, d)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X @ X.T, X


def test_sizes_used_only_up_to_half_of_the_pool():
    assert G.sizes_for(802) == [100, 300]
    assert G.sizes_for(2399) == [100, 300, 1000]
    assert G.sizes_for(1999) == [100, 300]
    assert G.sizes_for(150) == []


def test_split_is_fixed_disjoint_and_complete():
    test, pool = G.split_rows(1002)
    again_test, _ = G.split_rows(1002)
    assert np.array_equal(test, again_test)
    assert len(test) == 200 and len(pool) == 802
    assert not set(test) & set(pool)
    assert sorted(np.concatenate([test, pool])) == list(range(1002))


def test_gauss_of_has_unit_diagonal_and_is_positive_semidefinite():
    K, _ = _cosine_kernel()
    Gm = G.gauss_of(K, 2.0)
    assert np.allclose(np.diag(Gm), 1.0)
    assert np.linalg.eigvalsh(0.5 * (Gm + Gm.T)).min() > -1e-10
    assert Gm.max() <= 1.0 + 1e-12


def test_gauss_of_matches_the_distance_in_the_feature_space():
    K, X = _cosine_kernel()
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    assert np.allclose(G.gauss_of(K, 1.5), np.exp(-1.5 * d2))


def test_paired_interval_contains_the_mean_and_has_the_right_sign():
    d = np.full(200, -0.1) + 0.01 * np.random.RandomState(1).randn(200)
    p = G.paired(d)
    assert p["low"] <= p["mean"] <= p["high"]
    assert p["high"] < 0 and p["n"] == 200


def test_fit_three_beats_linear_on_a_curved_target():
    K, X = _cosine_kernel(n=300, d=6, seed=3)
    rs = np.random.RandomState(4)
    w = rs.randn(6)
    y = np.sin(3.0 * X @ w) + 0.02 * rs.randn(len(X))       # not linear in the features
    lab, test = np.arange(0, 150), np.arange(150, 300)
    pred, info = G.fit_three(K[np.ix_(lab, lab)], K[np.ix_(test, lab)], y[lab])
    err = {m: float(np.abs(pred[m] - y[test]).mean()) for m in G.MODELS}
    assert err["searched layer"] < err["linear"]
    assert err["mixed view"] < err["linear"]
    assert 0.0 <= info["mixed view"]["gauss_share"] <= 1.0
    assert info["searched layer"]["gamma"] in G.GAMMAS


def test_fit_three_mixed_view_ignores_the_gaussian_on_a_linear_target():
    K, X = _cosine_kernel(n=300, d=6, seed=5)
    rs = np.random.RandomState(6)
    y = X @ rs.randn(6) + 0.01 * rs.randn(len(X))
    lab, test = np.arange(0, 150), np.arange(150, 300)
    pred, info = G.fit_three(K[np.ix_(lab, lab)], K[np.ix_(test, lab)], y[lab])
    err = {m: float(np.abs(pred[m] - y[test]).mean()) for m in G.MODELS}
    assert err["mixed view"] < 1.3 * err["linear"] + 1e-3


def test_gate_counts_sets_and_averages():
    def rec(mixed_rel, layer_rel, high):
        s = {"mixed_minus_linear": {"high": high}, "mixed_vs_linear_relative": mixed_rel,
             "layer_vs_linear_relative": layer_rel,
             "mixed_vs_layer_relative": (1 + mixed_rel) / (1 + layer_rel) - 1}
        return {"sizes": {"100": s}}

    good = [rec(-0.10, -0.11, -0.01) for _ in range(8)]     # 1.1 % behind the searched layer
    assert G.gate(good)["gate_met"]
    few = [rec(-0.10, -0.11, -0.01) for _ in range(5)] + [rec(0.0, -0.1, 0.01) for _ in range(3)]
    g = G.gate(few)
    assert g["below_zero"] == 5 and not g["a"] and not g["gate_met"]
    weak = [rec(-0.01, -0.01, -0.001) for _ in range(8)]
    assert not G.gate(weak)["b"]
    worse = [rec(-0.05, -0.20, -0.01) for _ in range(8)]
    assert not G.gate(worse)["c"]


def test_primary_is_the_largest_size():
    r = {"sizes": {"100": {"x": 1}, "1000": {"x": 3}, "300": {"x": 2}}}
    assert G.primary(r)["x"] == 3
