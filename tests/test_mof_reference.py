"""Tests of the cheap references of tutorial 34 (benchmarks/run_mof_reference.py)."""
import csv
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import run_mof_reference as R  # noqa: E402


def test_the_linear_reference_uses_the_family_folds():
    rng = np.random.RandomState(0)
    x = rng.normal(size=(60, 1))
    y = 2.0 * x[:, 0] + 1.0
    groups = [f"g{i // 3}" for i in range(60)]
    exact = R.linear_cv(x, y, groups)
    assert exact["q2_mean"] == pytest.approx(1.0)
    mean = R.linear_cv(None, y, groups)
    assert mean["q2_mean"] < 0.0                      # the mean of another block is no model
    # no family is on both sides of a fold
    blocks = R.MU.group_folds(groups, R.MU.FOLDS, R.MU.SEED)
    for te in blocks:
        assert len({groups[i] for i in te} & {groups[i] for i in np.setdiff1d(range(60), te)}) == 0


def test_the_stored_table_and_files_agree(tmp_path):
    path = os.path.join(R.RESULTS, "reference.json")
    if not os.path.isfile(path):
        pytest.skip("no stored result")
    with open(os.path.join(R.RESULTS, "table.md"), encoding="utf-8") as fh:
        stored = fh.read()
    assert R.report(str(tmp_path / "table.md")) == stored
    with open(R.GEOMETRY_CSV, encoding="utf-8") as fh:
        geo = list(csv.DictReader(fh))
    with open(os.path.join(R.RESULTS, "heldout.csv"), encoding="utf-8") as fh:
        pred = list(csv.DictReader(fh))
    assert [r["name"] for r in geo] == [r["name"] for r in pred]
    assert set(pred[0]) == {"name", *R.SAVED}
    d = R.RG.jload(path)
    assert d["frameworks"] == len(geo)
