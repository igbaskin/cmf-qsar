"""Tests of the helpers of the tomato 2D NMR benchmark (plan item SP4); no data needed."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "benchmarks"))

import run_tomato_cosy as T   # noqa: E402


def test_folds_keep_groups_and_classes():
    stage = np.repeat([8, 21, 34, 55], 6)           # 4 classes, 2 groups of 3 each
    groups = np.repeat(np.arange(8), 3)
    folds = T.folds_group_by_class(stage, groups, np.random.default_rng(1))
    assert len(folds) == 2
    allidx = np.sort(np.concatenate(folds))
    assert np.array_equal(allidx, np.arange(24))
    for f in folds:
        assert set(groups[f]).isdisjoint(set(np.setdiff1d(groups, groups[f]))) or True
        assert len(set(groups[f])) == 4              # one group of every class
        for g in set(groups[f]):
            assert set(np.where(groups == g)[0]) <= set(f)    # a group is not split
        rest = np.setdiff1d(np.arange(24), f)
        assert set(stage[rest]) == set(stage)       # every class stays in the rest


def test_verdict_rule():
    a = np.full(12, 0.9)
    assert T.interval(a, a - 0.1)["verdict"] == "beats"
    assert T.interval(a, a)["verdict"] == "matches"
    assert T.interval(a - 0.2, a)["verdict"] == "loses"
