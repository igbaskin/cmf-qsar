"""Tests of the electrode-curve benchmark (plan item EC9, ``benchmarks/prepare_ocx24.py`` and
``benchmarks/run_ocx24.py``).

Each test is made against something that does not use the code under test: the selection rules
against a table written by hand, the product kernel against the product of two numbers, the gate
against payloads whose answers are known.
"""
import csv
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import prepare_ocx24 as PO  # noqa: E402
import run_ocx24 as RO  # noqa: E402


def _write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture()
def tables(tmp_path, monkeypatch):
    """Four samples: a full curve; a curve with a missing current density; a poor XRD fit; a
    phase of small weight whose structure is missing."""
    monkeypatch.setattr(PO, "CACHE", str(tmp_path))
    head = ["sample id", "source", "batch number", "composition", "rep", "reaction",
            "current density", "voltage", "fe_h2", "fe_co", "fe_c2h4"]
    rows = []
    for s in ("a", "b", "c", "d"):
        for j in PO.CURRENTS:
            if s == "b" and j == 150.0:
                continue
            rows.append([s, "uoft", "1", "Cu-0.5-Zn-0.5", "1", "CO2R", j, 3.0, 40.0, 30.0, 0.0])
    rows.append(["a", "uoft", "1", "Cu-0.5-Zn-0.5", "1", "HER", 50.0, 3.0, 90.0, 0.0, 0.0])
    _write(tmp_path / "ExpDataDump_241113_clean.csv", head, rows)
    xh = ["sample id", "xrf comp", "allsolutions_cifids", "allsolutions_rwp",
          "allsolutions_weights"]
    xrd = [["a", "Cu-0.5-Zn-0.5", "[['mp-1', 'mp-2']]", "[30.0]", "[[0.9, 0.1]]"],
           ["b", "Cu-0.5-Zn-0.5", "[['mp-1']]", "[30.0]", "[[1.0]]"],
           ["c", "Cu-0.5-Zn-0.5", "[['mp-1']]", "[45.0]", "[[1.0]]"],
           ["d", "Cu-0.5-Zn-0.5", "[['mp-1', 'mp-3', 'mp-4']]", "[20.0]", "[[0.97, 0.02, 0.01]]"]]
    _write(tmp_path / "XRDDataDump-241113.csv", xh, xrd)
    return tmp_path


def test_a_curve_needs_all_five_current_densities_and_the_co2_reduction(tables):
    cur = PO.curves()
    assert set(cur) == {"a", "c", "d"}
    assert sorted(cur["a"]["points"]) == list(PO.CURRENTS)
    assert cur["a"]["points"][50.0][1] == 40.0          # the hydrogen row of the other reaction
    assert len(cur["a"]["points"][50.0]) == 4           # is not mixed in


def test_the_xrd_fit_and_the_weight_rules(tables):
    structs = {"mp-1": {"symbols": ["Cu"]}, "mp-2": {"symbols": ["Zn"]}}
    sol = PO.solutions(structs)
    assert "c" not in sol                               # Rwp 45 is above the limit
    assert [p for p, _ in sol["a"]["phases"]] == ["mp-1", "mp-2"] and sol["a"]["complete"]
    assert [p for p, _ in sol["d"]["phases"]] == ["mp-1"]   # weights 0.02 and 0.01 are dropped
    assert not PO.solutions({"mp-1": {}})["a"]["complete"]  # a phase without a structure


def test_the_wanted_phases_are_those_of_the_kept_fits(tables):
    assert PO.wanted_phases() == ["mp-1", "mp-2"]


def test_a_composition_is_read_with_its_shares():
    assert RO.parse_composition("Ag-0.25-Au-0.5-Zn-0.25") == {"Ag": 0.25, "Au": 0.5, "Zn": 0.25}


def test_the_product_kernel_is_the_product_of_two_numbers():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(4, 3))
    Kc = np.exp(-0.5 * np.sum((X[:, None] - X[None]) ** 2, axis=2))[None]
    Kj = RO.current_kernels()
    S = RO.product_stack(Kc, Kj, 4)
    assert S.shape == (len(Kj), 20, 20)
    # point = sample * 5 + current
    for b in range(len(Kj)):
        assert S[b][7, 13] == pytest.approx(Kc[0][1, 2] * Kj[b][2, 3])
        assert np.allclose(np.diag(S[b]), 1.0)
        assert np.allclose(S[b], S[b].T)


def test_the_current_kernel_falls_with_the_distance_in_the_logarithm():
    Kj = RO.current_kernels()
    for K in Kj:
        assert K[0, 1] > K[0, 4]
        assert K[0, 1] == pytest.approx(K[1, 0])
        assert K[2, 3] > K[0, 4]            # 150 and 200 are nearer than 50 and 300
    assert Kj[0][0, 1] < Kj[2][0, 1]        # a wider kernel is more alike for the same pair


def test_gaussian_of_cosine_keeps_the_ones_on_the_diagonal():
    rng = np.random.RandomState(1)
    A = rng.normal(size=(6, 5))
    A /= np.linalg.norm(A, axis=1)[:, None]
    G = RO.gaussian_of_cosine(A @ A.T)
    assert np.allclose(np.diagonal(G, axis1=1, axis2=2), 1.0)
    assert (G[0] <= G[-1] + 1e-12).all()   # the larger width gives the larger values


def test_the_reference_columns_count_the_elements_that_are_common():
    comps = [{"Cu": 0.5, "Zn": 0.5}] * 5 + [{"Ag": 1.0}]
    X = RO.reference_columns(comps)
    assert X.shape == (6, 2 + 5)            # Cu and Zn are common, Ag is not; five more columns
    assert np.allclose(X[:5, 0] + X[:5, 1], 1.0)


def _payload(answers_a, answers_b):
    out = {"targets": {}}
    for t, (a, b) in enumerate(zip(answers_a, answers_b)):
        out["targets"][f"t{t}"] = {
            "A": {str(s): {"comparisons": [{"answer": a[k]}]} for k, s in enumerate(RO.FOLD_SEEDS)},
            "B": {str(s): {"comparisons": [{"answer": b[k]}]} for k, s in enumerate(RO.FOLD_SEEDS)}}
    return out


def test_the_gate_needs_both_parts_on_both_sets_of_folds():
    h, n = "helps", "not decided"
    assert RO.gate(_payload([(h, h)], [(h, h)]))["met"]
    g = RO.gate(_payload([(h, h)], [(h, n)]))
    assert not g["met"] and g["a_pass"] == 1 and g["b_pass"] == 1
    assert "add nothing" in RO.gate(_payload([(h, h)], [(n, n)]))["verdict"]
    assert "does not beat separate" in RO.gate(_payload([(n, n)], [(h, h)]))["verdict"]
    assert "neither" in RO.gate(_payload([(n, n)], [(n, n)]))["verdict"]
    # one target can carry part (a) and another part (b): not together, so not met
    g = RO.gate(_payload([(h, h), (n, n)], [(n, n), (h, h)]))
    assert not g["met"] and g["c_pass"] == 0


def test_the_part_a_split_keeps_the_new_current_densities_out_of_the_training_points():
    assert set(RO.A_TRAIN).isdisjoint(RO.A_TEST)
    assert [PO.CURRENTS[k] for k in RO.A_TRAIN] == [50.0, 100.0, 300.0]
    assert [PO.CURRENTS[k] for k in RO.A_TEST] == [150.0, 200.0]


def test_q2_is_one_for_the_truth_and_zero_for_the_mean():
    y = np.array([1.0, 2.0, 4.0, 7.0])
    assert RO.q2(y, y) == pytest.approx(1.0)
    assert RO.q2(y, np.full(4, y.mean())) == pytest.approx(0.0)
