"""Tests of the cheap references of tutorial 35 (benchmarks/run_compas_delta.py)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

D = pytest.importorskip("run_compas_delta")


def test_the_paired_difference_and_its_interval():
    rng = np.random.RandomState(0)
    a = rng.normal(0.0, 0.01, 500)
    b = a + np.sign(a) * 0.002                       # b is worse by 2 meV on every molecule
    d = D.paired(a, b)
    assert d["mean"] == pytest.approx(-0.002)
    assert d["lo"] <= d["mean"] <= d["hi"]
    assert d["hi"] < 0
    same = D.paired(a, a)
    assert same["mean"] == same["lo"] == same["hi"] == 0.0


def test_the_ridge_reference_recovers_a_linear_remainder():
    rng = np.random.RandomState(1)
    X = rng.normal(size=(300, 4))
    y = X @ np.array([0.01, -0.02, 0.0, 0.005]) + 0.003
    tr, te = np.arange(240), np.arange(240, 300)
    pred, settings = D.ridge_counts(D.standardise(X, tr), y, tr, te, seed=0)
    assert np.max(np.abs(pred - y[te])) < 1e-3
    assert settings["ridge"] in D.RIDGES


def test_the_stored_table_is_the_report(tmp_path):
    if not os.path.isfile(D.path("references.json")):
        pytest.skip("no stored result")
    if not os.path.isfile(D.RC.results_path(D.SET, f"fields_{D.GROUPS}")):
        pytest.skip("no stored field result")
    with open(D.path("table.md"), encoding="utf-8") as fh:
        stored = fh.read()
    assert D.report(str(tmp_path / "table.md")) == stored
