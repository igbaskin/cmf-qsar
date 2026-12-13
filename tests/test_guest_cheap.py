"""The cheap models for a table of guests: descriptors, folds of whole clusters, and the report.

What has to hold: a fold made of clusters never splits a cluster and covers every guest once; the
ridge regression finds a linear signal and takes its ridge from the grid; the nearest-neighbour
rule returns the mean of the k most similar guests; the descriptors are the seven that the table
names; two identical arms have a zero difference in the cluster bootstrap; and the report is
computed from the stored numbers as it says.
"""
import os
import sys

import numpy as np
import pytest
from rdkit import Chem

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

import run_guest_cheap as GC  # noqa: E402

SMILES = ["CCO", "CCCO", "CCCCO", "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "C1CCCCC1", "CC1CCCCC1",
          "CC(=O)O", "CCC(=O)O", "CCCC(=O)O", "NCCN", "NCCCN", "OCCO", "C12(CC3CC(C1)CC(C3)C2)"]


def _mols():
    return [Chem.AddHs(Chem.MolFromSmiles(s)) for s in SMILES]


def test_descriptors_have_the_seven_columns_and_count_heavy_atoms():
    D = GC.descriptors(_mols())
    assert D.shape == (len(SMILES), len(GC.DESCRIPTORS))
    assert D[0, 0] == 3 and D[3, 0] == 6          # ethanol, benzene: hydrogens are not counted
    assert D[3, 4] == 1                           # one ring in benzene


def test_clusters_put_identical_guests_together():
    lab = GC.clusters(_mols() + _mols())
    n = len(SMILES)
    assert np.array_equal(lab[:n], lab[n:])


def test_cluster_folds_keep_clusters_whole_and_cover_every_guest_once():
    lab = np.repeat(np.arange(12), 5)
    folds = GC.cluster_folds(lab, 4, seed=1)
    rows = np.concatenate(folds)
    assert sorted(rows.tolist()) == list(range(len(lab)))
    for f in folds:
        for g in np.unique(lab[f]):
            assert set(np.where(lab == g)[0]) <= set(f.tolist())


def test_random_folds_partition_the_guests():
    folds = GC.random_folds(37, 10, seed=0)
    assert sorted(np.concatenate(folds).tolist()) == list(range(37))


def test_ridge_finds_a_linear_signal_and_takes_its_ridge_from_the_grid():
    rs = np.random.RandomState(0)
    X = rs.normal(size=(80, 3))
    y = 2.0 * X[:, 0] - X[:, 1] + 0.05 * rs.normal(size=80)
    p, lam = GC.ridge_predict(X, y, np.arange(60), np.arange(60, 80))
    assert lam in GC.RIDGES
    assert np.corrcoef(p, y[60:])[0, 1] > 0.99


def test_knn_returns_the_mean_of_the_nearest_training_guests():
    rs = np.random.RandomState(1)
    X = rs.normal(size=(30, 4))
    K = X @ X.T
    C = GC.cosine(K)
    y = rs.normal(size=30)
    tr, te = np.arange(20), np.arange(20, 30)
    p, k = GC.knn_predict(C, y, tr, te)
    assert k in GC.KS or k == min(GC.KS[-1], len(tr) - 1)
    i = 3
    near = tr[np.argsort(-C[te[i], tr])[:k]]
    assert p[i] == pytest.approx(y[near].mean())


def test_the_fast_evidence_is_the_evidence_of_the_program():
    from cmfqsar.evidence import log_evidence
    rs = np.random.RandomState(3)
    X = rs.normal(size=(35, 6))
    K = X @ X.T / 6 + 0.1 * np.eye(35)
    y = X[:, 0] + 0.3 * rs.normal(size=35)
    fast = GC.evidence_over_ridges(K, y, GC.LAMS)
    slow = [log_evidence(K, y, float(lam)) for lam in GC.LAMS]
    assert np.allclose(fast, slow, rtol=1e-8, atol=1e-8)


def test_predict_arms_returns_every_arm_with_the_right_length():
    rs = np.random.RandomState(2)
    X = rs.normal(size=(40, 5))
    K = X @ X.T + 6 * np.eye(40)
    D = rs.normal(size=(40, 7)) + 5
    y = X[:, 0] + 0.1 * rs.normal(size=40)
    out, chose = GC.predict_arms(K, K, D, y, np.arange(30), np.arange(30, 40))
    assert set(out) == set(GC.ARMS)
    assert all(len(v) == 10 for v in out.values())
    assert np.allclose(out["mean"], y[:30].mean())


def _host(n=40, seed=0):
    rs = np.random.RandomState(seed)
    lab = np.repeat(np.arange(n // 4), 4)
    a = rs.random(n)
    sq = {arm: list(a) for arm in GC.ARMS}
    sq["field"] = list(a * 0.5)
    q2 = {arm: 0.1 for arm in GC.ARMS}
    mode = {"q2": q2, "rmse": {arm: 1.0 for arm in GC.ARMS}, "sq": sq, "chose": {}}
    return {"host": "x", "n": n, "labels": lab.tolist(), "modes": {"random": mode, "cluster": mode},
            "group_out": [{"group": "g", "guests": 9, "rmse": {arm: 1.0 for arm in GC.ARMS}}]}


def test_cluster_bootstrap_of_identical_arms_is_zero():
    d = _host()
    m, lo, hi = GC.cluster_bootstrap(d, "cluster", "size", "descriptors")
    assert (m, lo, hi) == (0.0, 0.0, 0.0)


def test_cluster_bootstrap_sees_a_better_arm():
    d = _host()
    m, lo, hi = GC.cluster_bootstrap(d, "cluster", "field", "size")
    assert m < 0 and hi < 0 and lo <= m <= hi


def test_report_is_written_from_the_stored_numbers(tmp_path):
    import json
    with open(tmp_path / "heldout_x.json", "w") as fh:
        json.dump(_host(), fh)
    # the report reads the hosts by name, so give it one it knows
    os.replace(tmp_path / "heldout_x.json", tmp_path / "heldout_beta.json")
    text = GC.report(str(tmp_path), write=True)
    assert "q2" in text and "| x | 40 |" in text
    assert (tmp_path / "table.md").exists()
