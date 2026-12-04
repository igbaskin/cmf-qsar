"""The flow-matching generator of plan item ND13: its pure parts, and its GPU parts where they run.

What has to hold: a guided move is as long as it is said to be, centred, and does nothing for a
zero or a non-finite gradient; a molecule built from arrays is the molecule or None; and, where
FlowMol3 can run (Python 3.10 with CUDA and DGL, see ``benchmarks/flowmol_env.sh``), the same seed
gives the same molecule, a guided sample starts with the unguided one, a guide that refuses leaves
the sample alone, and the gradient carried back through the steps equals a finite difference.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cmfqsar import flowgen as FG  # noqa: E402

needs_flowmol = pytest.mark.skipif(not FG.available(), reason="FlowMol3 and CUDA are not available here")


# --------------------------------------------------------------------------- pure parts
def test_a_guided_move_has_the_stated_length_and_is_centred():
    rs = np.random.RandomState(0)
    x1 = rs.normal(size=(9, 3))
    grad = rs.normal(size=(9, 3)) + np.array([5.0, -2.0, 1.0])          # with a common shift
    new = FG.moved_endpoint(x1, grad, t=0.6, scale=1.5)
    d = new - x1
    assert np.allclose(d.mean(axis=0), 0.0, atol=1e-12)                 # centred
    assert np.sqrt(np.mean(np.sum(d * d, axis=1))) == pytest.approx(1.5 * (1 - 0.6))
    g = grad - grad.mean(axis=0)
    assert np.allclose(d / np.linalg.norm(d), g / np.linalg.norm(g))    # along the gradient


def test_a_zero_or_non_finite_gradient_leaves_the_end_point_alone():
    x1 = np.arange(12, dtype=float).reshape(4, 3)
    assert np.array_equal(FG.moved_endpoint(x1, np.zeros((4, 3)), 0.5, 1.0), x1)
    assert np.array_equal(FG.moved_endpoint(x1, np.ones((4, 3)), 0.5, 1.0), x1)   # centred to zero
    bad = np.ones((4, 3))
    bad[0, 0] = np.nan
    assert np.array_equal(FG.moved_endpoint(x1, bad, 0.5, 1.0), x1)


def test_the_move_is_zero_at_the_end_of_the_path():
    x1 = np.zeros((3, 3))
    assert np.array_equal(FG.moved_endpoint(x1, np.eye(3), 1.0, 1.0), x1)


def test_a_molecule_is_built_from_arrays():
    from rdkit import Chem
    pos = np.array([[0.0, 0, 0], [1.5, 0, 0], [2.2, 1.2, 0], [-0.4, 1.0, 0], [-0.4, -0.5, 0.9],
                    [-0.4, -0.5, -0.9], [1.9, -0.5, 0.9], [1.9, -0.5, -0.9], [3.1, 1.2, 0.0]])
    symbols = ["C", "C", "O", "H", "H", "H", "H", "H", "H"]
    bonds = [(0, 1, 1), (1, 2, 1), (0, 3, 1), (0, 4, 1), (0, 5, 1), (1, 6, 1), (1, 7, 1), (2, 8, 1)]
    mol = FG.molecule_from_arrays(pos, symbols, [0] * 9, bonds)
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == "CCO"
    assert np.allclose(mol.GetConformer().GetPositions(), pos)
    # a carbon with five bonds is refused
    too_many = bonds + [(0, 2, 1)]
    assert FG.molecule_from_arrays(pos, symbols, [0] * 9, too_many + [(0, 6, 1)]) is None


def test_the_largest_piece_is_taken():
    pos = np.array([[0.0, 0, 0], [1.5, 0, 0], [3.0, 0, 0], [10.0, 0, 0], [11.5, 0, 0]])
    mol = FG.molecule_from_arrays(pos, ["C", "C", "C", "N", "N"], [0] * 5,
                                  [(0, 1, 1), (1, 2, 1), (3, 4, 3)], sanitize=False)
    piece, n = FG.largest_piece(mol)
    assert n == 2 and piece.GetNumAtoms() == 3


# --------------------------------------------------------------------------- the generator
@pytest.fixture(scope="module")
def gen():
    return FG.FlowMolGenerator()


@needs_flowmol
def test_one_seed_gives_one_molecule(gen):
    a = gen.sample(7, n_atoms=34)
    b = gen.sample(7, n_atoms=34)
    assert a.symbols == b.symbols and a.bonds == b.bonds
    assert np.allclose(a.positions, b.positions, atol=1e-4)
    assert a.guided == 0 and a.mol is not None


@needs_flowmol
def test_a_guide_acts_late_and_a_refusing_guide_changes_nothing(gen):
    calls = []

    def move_up(mol):
        calls.append(mol.GetNumAtoms())
        return np.tile([0.0, 0.0, 1.0], (mol.GetNumAtoms(), 1)) * np.linspace(0.5, 1.5, mol.GetNumAtoms())[:, None]

    plain = gen.sample(11, n_atoms=34)
    guided = gen.sample(11, n_atoms=34, guide=move_up, scale=1.0, start=0.5)
    assert guided.guided == len(calls) and 100 < guided.guided < 140   # the steps with t of 0.5 or more
    assert guided.skipped == 0
    refused = gen.sample(11, n_atoms=34, guide=lambda mol: None, scale=1.0, start=0.5)
    assert refused.skipped > 100 and refused.guided == 0
    assert np.allclose(refused.positions, plain.positions, atol=1e-4)


@needs_flowmol
def test_the_gradient_carried_back_equals_a_finite_difference(gen):
    torch = gen.torch
    n = 30
    prior = gen.draw_prior(5, n)
    s = gen.sample(5, n_atoms=n, prior=prior, record=True)
    rs = np.random.RandomState(1)
    G = np.zeros((n, 3))
    G[s.kept] = rs.normal(size=(len(s.kept), 3))
    d = gen.pull_back(prior, s.record, G)
    assert np.abs(gen._replay_final - s.x_final).max() < 1e-4          # the replay is the sample
    u = rs.normal(size=(n, 3))
    u /= np.linalg.norm(u)
    eps = 1e-3
    vals = []
    for sign in (1, -1):
        p2 = dict(prior)
        p2["x_0"] = prior["x_0"] + sign * eps * torch.as_tensor(u, dtype=prior["x_0"].dtype,
                                                                device=prior["x_0"].device)
        gen.pull_back(p2, s.record, G)
        vals.append(float((G * gen._replay_final).sum()))
    assert float((d * u).sum()) == pytest.approx((vals[0] - vals[1]) / (2 * eps), rel=0.1, abs=0.02)
