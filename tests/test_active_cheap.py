"""The cheap rules for finding an active: what each one picks, and how the report counts.

What has to hold: the k-nearest-neighbour score is the mean activity of the most similar
molecules made and nothing else; the oracle always takes the best molecule left; a rule never
makes a molecule twice; the starting set holds no hit; the budget follows run_active.py; and the
paired difference is the mean of the run-by-run differences.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

import run_active_cheap as AC  # noqa: E402


def _kernel(n=50, seed=0):
    rs = np.random.RandomState(seed)
    X = rs.normal(size=(n, 5))
    K = X @ X.T
    y = X[:, 0] + 0.2 * rs.normal(size=n)
    return K, y


def test_cosine_has_a_unit_diagonal():
    K, _ = _kernel()
    assert np.allclose(np.diag(AC.cosine(K)), 1.0)


def test_knn_score_is_the_mean_of_the_most_similar_made():
    K, y = _kernel()
    C = AC.cosine(K)
    have = np.arange(10)
    pool = np.arange(10, 20)
    s = AC.knn_score(C, y, have, pool, 3)
    i = 4
    near = have[np.argsort(-C[pool[i], have])[:3]]
    assert s[i] == pytest.approx(np.mean(y[near]))


def test_knn_with_more_neighbours_than_molecules_made_uses_all():
    K, y = _kernel()
    C = AC.cosine(K)
    s = AC.knn_score(C, y, np.arange(2), np.arange(2, 6), 10)
    assert np.allclose(s, np.mean(y[:2]))


def test_the_oracle_takes_the_best_left_in_order():
    K, y = _kernel()
    start = list(range(5))
    have = AC.cheap_rule("oracle", K, y, start, 6)
    made = have[5:]
    left = [i for i in range(len(y)) if i not in start]
    assert made == sorted(left, key=lambda i: -y[i])[:6]


@pytest.mark.parametrize("kind", ["knn", "nearbest", "oracle"])
def test_a_rule_never_makes_a_molecule_twice(kind):
    K, y = _kernel()
    have = AC.cheap_rule(kind, K, y, list(range(8)), 15)
    assert len(have) == 8 + 15
    assert len(set(have)) == len(have)


def test_the_same_seed_gives_the_same_molecules():
    K, y = _kernel()
    a = AC.cheap_rule("knn", K, y, list(range(8)), 10, seed=3)
    b = AC.cheap_rule("knn", K, y, list(range(8)), 10, seed=3)
    assert a == b


def test_an_unknown_rule_is_refused():
    K, y = _kernel()
    with pytest.raises(ValueError):
        AC.cheap_rule("nope", K, y, [0, 1, 2], 2)


def test_the_starting_set_holds_no_hit_and_is_the_same_each_time():
    n = 100
    hits = set(range(5))
    for rep in range(10):
        s = AC.starting_set(n, hits, rep, 20)
        assert len(s) == 20 and not (set(s) & hits)
        assert s == AC.starting_set(n, hits, rep, 20)


def test_the_budget_follows_run_active():
    assert AC.budget(66, 20) == 11
    assert AC.budget(361, 20) == 40
    assert AC.budget(30, 20) == 5


def test_summarise_counts_the_first_hit_after_the_start():
    y = np.array([1.0, 2.0, 3.0, 9.0, 4.0, 5.0])
    out = AC.summarise([0, 1, 2, 4, 3], y, {3}, 3, 2)
    assert out["steps_to_hit"] == 2 and out["hit"]
    assert out["best"] == 9.0 and out["best_possible"] == 9.0
    assert out["best_curve"] == [3.0, 4.0, 9.0]


def test_summarise_without_a_hit():
    y = np.array([1.0, 2.0, 3.0, 9.0])
    out = AC.summarise([0, 1, 2], y, {3}, 2, 1)
    assert out["steps_to_hit"] is None and not out["hit"]


def _data():
    def row(rule, repeat, best, hit):
        return {"repeat": repeat, "start": AC.START, "rule": rule, "best": best,
                "best_possible": 10.0, "steps_to_hit": 1 if hit else None, "hit": hit,
                "best_curve": [best]}
    rows = []
    for rep, (a, b) in enumerate([(8.0, 9.0), (7.0, 9.0), (9.0, 9.0)]):
        rows += [row("random", rep, a, a > 8), row("ucb", rep, b, True)]
    return [{"set": "X", "n": 100, "repeats": 3, "rows": rows}]


def test_paired_is_the_mean_of_the_run_differences():
    data = _data()
    m, lo, hi = AC.paired(data, "ucb", "random", AC.fraction)
    assert m == pytest.approx(np.mean([0.1, 0.2, 0.0]))
    assert lo <= m <= hi


def test_paired_of_a_rule_with_itself_is_zero():
    m, lo, hi = AC.paired(_data(), "ucb", "ucb", AC.fraction)
    assert (m, lo, hi) == (0.0, 0.0, 0.0)


def test_summary_counts_runs_and_hits():
    s = AC.summary_of(_data(), "random")
    assert s["runs"] == 3
    assert s["hit"] == pytest.approx(1 / 3)
    assert s["fraction"] == pytest.approx(np.mean([0.8, 0.7, 0.9]))


def test_the_grids_contain_their_defaults():
    assert AC.DEFAULT_BETA in AC.BETAS
    assert AC.DEFAULT_K in AC.KS
    assert AC.DEFAULT_ALPHA in AC.ALPHAS
    assert AC.START in AC.STARTS
