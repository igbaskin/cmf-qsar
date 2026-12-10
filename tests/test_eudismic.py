"""How large is the difference between two enantiomers (item MC3, the eudismic ratio).

No test needs the download.  The molecules are embedded here and the potencies are made up.
"""
import os
import sys

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

from cmfqsar.model import krr_fit  # noqa: E402

import run_enantiomers as E  # noqa: E402
import run_eudismic as Q  # noqa: E402

#: four chiral molecules, each used as a pair with its own mirror image
PARENTS = ("CC(C)NC[C@H](O)COc1cccc2ccccc12",      # propranolol
           "C[C@H](O)C(=O)O",                      # lactic acid
           "C[C@@H](N)Cc1ccccc1",                  # amphetamine
           "OC(=O)[C@@H](C)c1ccc(CC(C)C)cc1")      # ibuprofen


def _reflected(mol):
    """The same conformation, mirrored: the structure the builder makes for the second member."""
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for i, p in enumerate(np.array(conf.GetPositions()) * np.array([1.0, 1.0, -1.0])):
        conf.SetAtomPosition(i, [float(v) for v in p])
    Chem.AssignStereochemistryFrom3D(m)
    return m


def _target(values=(1.2, -0.4, 0.9, 0.0), parents=PARENTS, seed=5):
    """One target: a pair per parent, the first member better by `values` log units."""
    mols, names, y, pair, member = [], [], [], [], []
    for k, (smi, diff) in enumerate(zip(parents, values)):
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        p = AllChem.ETKDGv3()
        p.randomSeed = seed + k
        assert AllChem.EmbedMolecule(m, p) == 0
        Chem.SanitizeMol(m)
        base = 7.0 + 0.1 * k
        for which, mol, value in (("first", m, base + 0.5 * diff),
                                  ("second", _reflected(m), base - 0.5 * diff)):
            mols.append(mol)
            names.append(f"p{k}-{which}")
            y.append(value)
            pair.append(f"P{k}")
            member.append(which)
    return {"mols": mols, "names": names, "y": np.array(y, float), "pair": pair,
            "member": member, "group": [f"t:{p}" for p in pair],
            "centres": [E.stereocentres(m) for m in mols], "target": "t",
            "assay": [""] * len(mols)}


@pytest.fixture(scope="module")
def table():
    return Q.pair_table(_target())


# --------------------------------------------------------------------------- #
# A pair is the sample, and its handedness vector changes sign with its members
# --------------------------------------------------------------------------- #
def test_a_pair_carries_one_two_point_row_and_one_handedness_vector(table):
    assert len(table["pairs"]) == 4
    assert table["hand"].shape[0] == 4 and table["hand"].shape[1] > 0
    assert np.allclose(table["difference"], [1.2, -0.4, 0.9, 0.0])
    assert np.allclose(table["index"], [1.2, 0.4, 0.9, 0.0])
    # the counts belong to the pair: the two members are mirror images and have the same ones
    assert table["counts"].shape == (4, 3)
    assert np.all(table["counts"][:, 1] >= 1.0)                 # every parent has a stereocentre


def test_exchanging_the_two_members_negates_the_handedness_vector_and_nothing_else():
    d = _target()
    t = Q.pair_table(d)
    s = Q.pair_table(Q.swap_members(d, t["pairs"]))
    assert np.allclose(s["hand"], -t["hand"])
    assert np.allclose(s["difference"], -t["difference"])
    assert np.allclose(s["index"], t["index"])
    assert np.allclose(s["counts"], t["counts"])
    assert s["groups"] == t["groups"]
    # the two-point kernel of the pairs does not move at all
    for a, b in zip(Q.two_point_kernels(t), Q.two_point_kernels(s)):
        assert np.allclose(a, b)


def test_the_two_members_of_a_pair_have_identical_two_point_rows(table):
    assert E.blindness(table["mf"], table["n_fields"], table["pairs"]) == 0.0


# --------------------------------------------------------------------------- #
# The kernel between two pairs
# --------------------------------------------------------------------------- #
def test_the_handedness_product_is_a_kernel_and_the_unit_form_has_ones_on_its_diagonal(table):
    for unit in (False, True):
        G = Q.hand_gram(table["hand"], unit)
        assert np.allclose(G, G.T)
        assert np.min(np.linalg.eigvalsh(G)) > -1e-9             # positive semi-definite
        if unit:
            assert np.allclose(np.diag(G), 1.0)
    assert Q.hand_gram(np.zeros((3, 0)), True).shape == (3, 3)
    assert not np.any(Q.hand_gram(np.zeros((3, 0)), True))       # no centre: no handedness


def test_the_pair_kernel_is_the_product_of_two_kernels_and_is_still_a_kernel(table):
    two = Q.two_point_kernels(table)
    got = dict(((l[0], l[1], l[2]), K) for l, K in Q.signed_kernels(table))
    for g, K in enumerate(two):
        for unit in Q.NORMALISATIONS:
            mine = got[("the pair model", g, unit)]
            assert np.allclose(mine, K * Q.hand_gram(table["hand"], unit))
            assert np.min(np.linalg.eigvalsh(mine)) > -1e-9      # Schur: a product of kernels
    assert ("the handedness product alone", 0, True) in got


def test_exchanging_one_pair_flips_its_row_of_the_pair_kernel(table):
    K = dict((l, M) for l, M in Q.signed_kernels(table))[("the pair model", 0, False)]
    flip = np.ones(len(K))
    flip[2] = -1.0
    mirror = K * np.outer(flip, flip)
    assert np.allclose(mirror[2, [0, 1, 3]], -K[2, [0, 1, 3]])
    assert mirror[2, 2] == pytest.approx(K[2, 2])                # a pair against itself


def test_the_index_kernel_is_the_plain_pair_kernel_plus_a_block_that_does_not_change_sign():
    d = _target()
    t = Q.pair_table(d)
    s = Q.pair_table(Q.swap_members(d, t["pairs"]))
    mine = dict((l, K) for l, K in Q.index_kernels(t))
    theirs = dict((l, K) for l, K in Q.index_kernels(s))
    for label, K in mine.items():
        assert np.allclose(K, theirs[label])                     # the index is blind to the order
    for g, K in enumerate(Q.two_point_kernels(t)):
        assert np.allclose(mine[("the two-point kernel of the pair", g, False)], K)
        assert ("with the handedness lengths beside it", g, False) in mine


def test_a_gaussian_kernel_on_the_counts_falls_with_the_distance():
    counts = np.array([[10.0, 1.0, 2.0], [10.0, 1.0, 2.0], [40.0, 3.0, 9.0]])
    got = dict((l[1], K) for l, K in Q.gaussian_kernels(counts, widths=(1.0,)))[0]
    assert np.allclose(np.diag(got), 1.0)
    assert got[0, 1] == pytest.approx(1.0)                       # the same counts
    assert got[0, 2] < got[0, 1]
    narrow = dict((l[1], K) for l, K in Q.gaussian_kernels(counts, widths=(0.25,)))[0]
    assert narrow[0, 2] < got[0, 2]                              # a narrower width separates more


# --------------------------------------------------------------------------- #
# Why the model without a constant term stays antisymmetric
# --------------------------------------------------------------------------- #
def test_a_fit_without_a_constant_term_flips_with_the_test_pair_and_not_with_a_training_pair():
    rng = np.random.RandomState(0)
    A = rng.normal(size=(8, 5))
    K = A @ A.T + 1e-6 * np.eye(8)
    y = rng.normal(size=8)
    tr, te = np.arange(6), np.arange(6, 8)
    a, b = krr_fit(K[np.ix_(tr, tr)], y[tr], 0.1, False)
    assert b == 0.0
    base = K[np.ix_(te, tr)] @ a
    # exchanging the members of a held-out pair negates its kernel row: the prediction negates
    assert np.allclose(-(K[np.ix_(te, tr)] * -1.0) @ a, base)
    flipped = K.copy()
    flipped[te[0], :] *= -1.0
    flipped[:, te[0]] *= -1.0
    got = flipped[np.ix_(te, tr)] @ a
    assert got[0] == pytest.approx(-base[0]) and got[1] == pytest.approx(base[1])
    # exchanging the members of a *training* pair negates its row and its measured difference,
    # so its weight negates too and every prediction stays where it was
    sign = np.ones(8)
    sign[1] = -1.0
    K2 = K * np.outer(sign, sign)
    a2, _b = krr_fit(K2[np.ix_(tr, tr)], y[tr] * sign[tr], 0.1, False)
    assert np.allclose(a2, a * sign[tr])
    assert np.allclose(K2[np.ix_(te, tr)] @ a2, base)


# --------------------------------------------------------------------------- #
# The references
# --------------------------------------------------------------------------- #
def test_the_rule_predicts_the_training_mean_with_the_sign_of_the_r_member():
    t = {"difference": np.array([1.0, 2.0, -1.0, 0.6]),
         "codes": [({"lowest": "R"}, {"lowest": "S"}),      # R member better by 1.0
                   ({"lowest": "R"}, {"lowest": "S"}),      # R member better by 2.0
                   ({"lowest": "S"}, {"lowest": "R"}),      # R member better by 1.0
                   ({"lowest": None}, {"lowest": "S"})]}    # no code: nothing to learn from
    groups = ["a", "b", "c", "d"]
    got = Q.rule_difference(t, "lowest", groups, folds=4, seed=0)
    # each pair is predicted from the other three; the fourth teaches nothing and is predicted 0
    assert got[3] == 0.0
    assert got[0] == pytest.approx(1.5)                      # mean of 2.0 and 1.0
    assert got[2] == pytest.approx(-1.5)                     # the S member is first here
    tied = {"difference": np.array([1.0, -1.0]),
            "codes": [({"lowest": "R"}, {"lowest": "S"}), ({"lowest": "R"}, {"lowest": "S"})]}
    assert np.allclose(Q.rule_difference(tied, "lowest", ["a", "b"], folds=2, seed=0), [-1.0, 1.0])


def test_the_median_and_the_linear_regression_are_fitted_on_the_training_part_only():
    y = np.array([0.1, 0.2, 0.3, 4.0])
    groups = ["a", "b", "c", "d"]
    med = Q.median_of_training(y, groups, folds=4, seed=0)
    assert np.all(np.isfinite(med))
    assert med[3] == pytest.approx(0.2)                      # the median of 0.1, 0.2, 0.3
    assert med[0] == pytest.approx(0.3)                      # the median of 0.2, 0.3, 4.0
    # the regression needs more training pairs than it has coefficients, so eight pairs in four
    # folds; with four pairs in four folds it has three and returns nothing rather than a fit
    wide = np.arange(1.0, 9.0)
    counts = np.column_stack([wide, np.zeros(8), np.zeros(8)])
    eight = [f"g{i}" for i in range(8)]
    exact = Q.linear_counts(counts, 2.0 * wide, eight, folds=4, seed=0)
    assert np.allclose(exact, 2.0 * wide)                    # a line is read off the rest
    thin = Q.linear_counts(counts[:4], 2.0 * wide[:4], groups, folds=4, seed=0)
    assert not np.any(np.isfinite(thin))


def test_the_error_of_predicting_zero_is_the_mean_index(table):
    assert Q.mae(np.zeros(4), table["difference"]) == pytest.approx(float(np.mean(table["index"])))
    assert np.isnan(Q.mae(np.array([np.nan]), np.array([1.0])))


# --------------------------------------------------------------------------- #
# Pooling, the interval and the gate
# --------------------------------------------------------------------------- #
def _rows(errors, scaffolds, field="signed"):
    return [{"target": "t", "scaffold": s, "index": 1.0, "difference": 1.0,
             "signed": e if field == "signed" else {}, "index_error": {} if field == "signed" else e,
             "predicted": {}} for e, s in zip(errors, scaffolds)]


def test_the_pooled_error_is_the_mean_over_the_pairs_and_skips_what_was_not_predicted():
    rows = _rows([{"m": 0.2}, {"m": 0.4}, {"m": float("nan")}], ["a", "b", "c"])
    got = Q.pooled(rows, "signed", ("m",))
    assert got["m"]["pairs"] == 2 and got["m"]["error"] == pytest.approx(0.3)


def test_the_interval_is_drawn_over_the_scaffolds_and_not_over_the_pairs():
    # the same twenty differences, once as twenty scaffolds and once as two
    errors = [{"m": 0.0, "r": 0.2} for _ in range(10)] + [{"m": 0.2, "r": 0.0} for _ in range(10)]
    many = Q.scaffold_bootstrap(_rows(errors, [f"s{i}" for i in range(20)]), "signed", "m", "r")
    few = Q.scaffold_bootstrap(_rows(errors, ["s0"] * 10 + ["s1"] * 10), "signed", "m", "r")
    assert many["mean"] == pytest.approx(0.0) and few["mean"] == pytest.approx(0.0)
    # two scaffolds cannot say as much as twenty: the interval must be wider, not narrower
    assert (few["high"] - few["low"]) > (many["high"] - many["low"])
    assert Q.scaffold_bootstrap([], "signed", "m", "r")["mean"] != \
        Q.scaffold_bootstrap([], "signed", "m", "r")["mean"]          # not a number, with no pair


def test_a_part_of_the_gate_is_met_only_when_every_interval_is_below_zero():
    ahead = [{"the pair model": 0.1, "zero for every pair": 0.9,
              "the rule, centre of lowest rank": 0.9} for _ in range(30)]
    rows = _rows(ahead, [f"s{i}" for i in range(30)])
    for r in rows:
        r["index_error"] = {"the two-point kernel of the pair": 0.5,
                            "the median of the training pairs": 0.5,
                            "linear regression on three counts": 0.5,
                            "a Gaussian kernel on three counts": 0.5}
    got = Q.verdict(rows, draws=400)
    assert got["the signed difference"]["met"] is True
    # the index model only matches its references, so that part is not met
    assert got["the index"]["met"] is False
    assert got["the signed difference"]["margins"]["zero for every pair"]["high"] < 0.0


def test_the_correlation_is_not_a_number_when_a_model_predicts_one_value():
    rows = [{"difference": d, "predicted": {m: p for m in Q.SIGNED}}
            for d, p in ((1.0, 0.5), (2.0, 1.0), (-1.0, -0.5))]
    got = Q.correlation(rows)
    assert got["the pair model"] == pytest.approx(1.0)
    flat = [{"difference": d, "predicted": {m: 0.0 for m in Q.SIGNED}}
            for d in (1.0, 2.0, -1.0)]
    assert np.isnan(Q.correlation(flat)["zero for every pair"])


# --------------------------------------------------------------------------- #
# The secondary run: whole pairs held out instead of whole scaffolds
# --------------------------------------------------------------------------- #
#: four acids of one scaffold, so that the two units to hold out differ
ONE_SCAFFOLD = ("C[C@H](O)C(=O)O", "CC[C@H](O)C(=O)O", "CCC[C@H](O)C(=O)O",
                "CCCC[C@H](O)C(=O)O")


def test_holding_out_whole_pairs_gives_each_pair_its_own_group():
    d = _target(values=(1.0, -1.0, 0.5, -0.5), parents=ONE_SCAFFOLD)
    # all four pairs share one scaffold, so the main run holds out all four together
    assert len(set(Q.pair_table(d)["groups"])) == 1
    scaffolds = Q.target_run(d, repeats=1, folds=2)
    assert len({r["scaffold"] for r in scaffolds["rows"]}) == 1
    pairs = Q.target_run(d, repeats=1, folds=2, unit="pairs")
    assert len({r["scaffold"] for r in pairs["rows"]}) == 4
    assert pairs["pairs"] == 4 and pairs["scaffolds"] == 4
