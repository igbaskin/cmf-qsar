"""Tests of the row-length check of tutorial 36 (benchmarks/run_rowlength_choice.py)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

C = pytest.importorskip("run_rowlength_choice")


def _settings(rng, n=40):
    X = np.abs(rng.normal(size=(n, 12)))
    X[: n // 2] *= 3.0                       # two sizes, so the row lengths differ
    return {"a": (X, 4, None)}


def test_the_union_family_holds_both_kernels():
    fams, lengths = C.families(_settings(np.random.RandomState(0)))
    assert set(fams) == set(C.ARMS)
    assert set(fams[C.ARM_CHOSEN]) == {"divided, a", "kept, a"}
    assert np.allclose(np.diag(fams[C.ARM_OUT]["a"]), 1.0)          # cosine kernel
    assert np.isclose(np.mean(np.diag(fams[C.ARM_KEPT]["a"])), 1.0)  # mean diagonal 1
    assert np.ptp(lengths["a"]) > 0


def test_the_ridge_edges_are_counted():
    chosen = [{"setting": "x", "lam": C.WIDE_LAMS[0]}, {"setting": "x", "lam": 1.0},
              {"setting": "x", "lam": C.WIDE_LAMS[-1]}]
    assert C.edge_counts(chosen) == {"folds": 3, "at_low": 1, "at_high": 1}


def test_the_losses_are_against_the_better_arm():
    def case(series, out, kept, chosen, r):
        p = {"diff": kept - out, "low": kept - out - 0.01, "high": kept - out + 0.01}
        return {"series": series, "q2": {C.ARM_OUT: out, C.ARM_KEPT: kept, C.ARM_CHOSEN: chosen},
                "rule_q2": kept if r >= C.RULE_THRESHOLD else out, "kept_minus_divided": p}
    rows = [case("sac", 0.5, 0.4, 0.45, 0.6), case("hops", 0.5, 0.7, 0.7, 0.6)]
    pol = C.policies(rows)
    always = pol["all cases"]["always divide (the default)"]
    assert always["mean_loss"] == pytest.approx(0.1)
    assert always["largest_loss"] == pytest.approx(0.2)
    assert pol["sac (139 catalysts)"]["chosen inside the training part"]["mean_loss"] == \
        pytest.approx(0.05)


def test_the_stored_table_is_the_report(tmp_path):
    if not os.path.isfile(C.path("hops.json")):
        pytest.skip("no stored result")
    with open(C.path("table.md"), encoding="utf-8") as fh:
        stored = fh.read()
    assert C.report(str(tmp_path / "table.md")) == stored
