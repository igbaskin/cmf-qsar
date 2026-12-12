"""The kernel-layer benchmark: the layers, the cheap references and the ways to decide.

What has to hold: the Gaussian and arc-cosine blocks are the ones the program builds; the
program's own mixed layer is reproduced by the benchmark's blocks; a nearest-neighbour model gives
the label of the nearest molecule and nothing else; the evidence rule can never be better than the
best layer of its case; and the policy table is computed from the stored cases as it says.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

import run_kernel_layer as KL  # noqa: E402
from cmfqsar.model import CMFModel, mix_apply, mixed_layer_weights  # noqa: E402


def _kernel(n=40, seed=0):
    """A cosine-normalised kernel of random points, and labels that depend on them."""
    rs = np.random.RandomState(seed)
    X = rs.normal(size=(n, 6))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    K = X @ X.T
    y = X[:, 0] * 2.0 + 0.3 * rs.normal(size=n)
    return K, y


def test_gauss_block_is_exp_of_the_squared_distance():
    K, _ = _kernel()
    d = np.diag(K)
    G = KL.gauss_block(K, d, d, 0.7)
    assert np.allclose(np.diag(G), 1.0)
    i, j = 3, 11
    assert G[i, j] == pytest.approx(np.exp(-0.7 * (K[i, i] + K[j, j] - 2 * K[i, j])))


def test_arccos_block_matches_the_model_layer():
    """The benchmark's arc-cosine block is the one ``CMFModel.apply_layer`` applies."""
    K, _ = _kernel()
    d = np.diag(K)
    model = CMFModel.__new__(CMFModel)
    model.kernel_layer = "arccos1"
    model.params = {}
    assert np.allclose(KL.arccos_block(K, d, d), model.apply_layer(K, d, d))


def test_arccos_keeps_the_diagonal():
    K, _ = _kernel()
    d = np.diag(K) * 3.0
    A = KL.arccos_block(K * 3.0, d, d)
    assert np.allclose(np.diag(A), d)


def test_mixed_arm_is_the_program_mixed_layer():
    K, y = _kernel()
    d = np.diag(K)
    tr, te = np.arange(30), np.arange(30, 40)
    arms = KL.arm_blocks(K[np.ix_(tr, tr)], K[np.ix_(te, tr)], d[tr], d[te], y[tr])
    w_lin, w_gauss, g = mixed_layer_weights(K[np.ix_(tr, tr)], y[tr])
    assert np.allclose(arms[KL.MIXED]["ll"], mix_apply(K[np.ix_(tr, tr)], d[tr], d[tr],
                                                       w_lin, w_gauss, g))
    assert np.allclose(arms[KL.MIXED]["tl"], mix_apply(K[np.ix_(te, tr)], d[te], d[tr],
                                                       w_lin, w_gauss, g))
    assert set(arms) == set(KL.ARMS)


def test_the_gaussian_arm_searches_a_width_of_the_grid():
    K, y = _kernel()
    d = np.diag(K)
    arms = KL.arm_blocks(K[:30, :30], K[30:, :30], d[:30], d[30:], y[:30])
    assert arms[KL.GAUSS]["chose"]["width multiplier"] in KL.GAMMAS


def test_one_nearest_neighbour_gives_the_nearest_label():
    D = np.array([[0.5, 0.1, 0.9], [0.2, 0.8, 0.3]])
    y = np.array([10.0, 20.0, 30.0])
    assert np.allclose(KL.knn_predict(D, y, 1), [20.0, 10.0])
    assert np.allclose(KL.knn_predict(D, y, 2), [15.0, 20.0])
    assert np.allclose(KL.knn_predict(D, y, 99), [20.0, 20.0])


def test_k_nearest_neighbours_pick_k_inside_the_training_part():
    K, y = _kernel(60)
    D = KL.squared_distance(K, np.diag(K), np.diag(K))
    k = KL.knn_choose_k(D, y)
    assert k in KL.KS


def test_a_smooth_label_is_better_with_more_neighbours_than_one():
    """The check that makes the reference fair: k chosen by the training part is not worse
    than one neighbour on a label with noise."""
    K, y = _kernel(120, seed=4)
    d = np.diag(K)
    tr, te = np.arange(90), np.arange(90, 120)
    D_ll = KL.squared_distance(K[np.ix_(tr, tr)], d[tr], d[tr])
    D_tl = KL.squared_distance(K[np.ix_(te, tr)], d[te], d[tr])
    k = KL.knn_choose_k(D_ll, y[tr])
    e1 = np.abs(KL.knn_predict(D_tl, y[tr], 1) - y[te]).mean()
    ek = np.abs(KL.knn_predict(D_tl, y[tr], k) - y[te]).mean()
    assert ek <= e1 + 1e-9


def test_the_references_return_one_prediction_per_test_row():
    K, y = _kernel()
    d = np.diag(K)
    C = KL.unit_diag(K + 0.5)
    dc = np.diag(C)
    tr, te = np.arange(30), np.arange(30, 40)
    refs, chose = KL.reference_predictions(K[np.ix_(tr, tr)], K[np.ix_(te, tr)], d[tr], d[te],
                                           y[tr], C[np.ix_(tr, tr)], C[np.ix_(te, tr)],
                                           dc[tr], dc[te])
    assert set(refs) == set(KL.REFS)
    assert all(v.shape == (10,) and np.all(np.isfinite(v)) for v in refs.values())
    assert chose[KL.KNN]["neighbours"] in KL.KS


def test_cross_validation_scores_every_arm_and_the_rule():
    K, y = _kernel(50, seed=2)
    C = KL.unit_diag(K + 0.3)
    r = KL.cross_validate(K, C, y, folds=5, repeats=1)
    for m in list(KL.ARMS) + list(KL.REFS) + [KL.RULE_EVIDENCE]:
        assert np.isfinite(r["mae"][m]) and np.isfinite(r["q2"][m])
    assert sum(r["evidence_wins"].values()) == 5      # one choice per fold
    assert len(r["per_sample"][KL.MIXED]) == len(y)


def _case(mae, group=KL.GROUP_HOSTS):
    return {"case": "x", "group": group, "n": 10, "mae": mae}


def test_policy_loss_is_zero_for_the_best_layer_and_counts_the_excess():
    mae = {KL.LINEAR: 1.2, KL.GAUSS: 1.0, KL.MIXED: 1.1, KL.ARCCOS: 1.0,
           KL.RULE_EVIDENCE: 1.1}
    loss = KL.policy_loss(_case(mae))
    assert loss[KL.RULE_GAUSS] == pytest.approx(0.0)
    assert loss[KL.RULE_LINEAR] == pytest.approx(20.0)
    assert loss[KL.RULE_MIXED] == pytest.approx(10.0)
    assert loss[KL.RULE_EVIDENCE] == pytest.approx(10.0)
    assert loss["arc-cosine"] == pytest.approx(0.0)


def test_no_rule_is_better_than_the_best_layer():
    """An excess below zero would mean a rule beat every layer it chooses among, which the
    evidence rule cannot do when it picks one of the four."""
    mae = {KL.LINEAR: 1.0, KL.GAUSS: 1.1, KL.MIXED: 1.2, KL.ARCCOS: 1.3, KL.RULE_EVIDENCE: 1.2}
    assert min(KL.policy_loss(_case(mae)).values()) >= -1e-12


def test_policies_group_the_cases():
    a = _case({KL.LINEAR: 1.0, KL.GAUSS: 1.0, KL.MIXED: 1.0, KL.ARCCOS: 1.0,
               KL.RULE_EVIDENCE: 1.0})
    b = _case({KL.LINEAR: 2.0, KL.GAUSS: 1.0, KL.MIXED: 1.0, KL.ARCCOS: 1.0,
               KL.RULE_EVIDENCE: 1.0}, group=KL.GROUP_MANY)
    p = KL.policies([a, b])
    assert p["all cases"]["cases"] == 2
    assert p["all cases"]["mean_excess_percent"][KL.RULE_LINEAR] == pytest.approx(50.0)
    assert p[KL.GROUP_MANY]["mean_excess_percent"][KL.RULE_LINEAR] == pytest.approx(100.0)
    assert KL.GROUP_FEW not in p


def test_width_counts_cover_the_grid():
    c = KL.width_counts([0.5, 0.5, 2.0])
    assert c["0.5"] == 2 and c["2"] == 1 and sum(c.values()) == 3
    assert set(c) == {f"{g:g}" for g in KL.GAMMAS}


def test_the_widest_grid_contains_the_searched_one():
    assert set(KL.GAMMAS) < set(KL.WIDE_GAMMAS)
    assert min(KL.WIDE_GAMMAS) < min(KL.GAMMAS) and max(KL.WIDE_GAMMAS) > max(KL.GAMMAS)
