"""A machine-learned potential as a source of geometries and charges (plan item ND5)."""
import importlib.util
import os
import sys

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from cmfqsar import mlip as ML

HAS_MODEL = importlib.util.find_spec("fairchem") is not None


def _rotation(seed=0):
    q, _r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q if np.linalg.det(q) > 0 else -q


def _cloud(n=12, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 3)) * 2.0


def _ethanol():
    m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(m, randomSeed=7)
    return m


# ------------------------------------------------------------------ geometry

def test_superpose_recovers_a_rotated_and_moved_copy():
    P = _cloud()
    moved = P @ _rotation(3).T + np.array([4.0, -2.0, 7.0])
    fitted, rmsd = ML.superpose(moved, P)
    assert rmsd < 1e-9
    assert np.allclose(fitted, P, atol=1e-9)


def test_superpose_fits_all_atoms_but_measures_the_masked_ones():
    P = _cloud()
    moved = P @ _rotation(1).T + 3.0
    moved[-3:] += 5.0                                  # three atoms are somewhere else
    mask = np.ones(len(P), bool)
    mask[-3:] = False
    fitted, rmsd = ML.superpose(moved, P, mask)
    assert rmsd < 1e-9                                  # the masked atoms fit exactly
    assert np.abs(fitted[-3:] - P[-3:]).max() > 1.0     # the others follow the same rigid move


def test_superpose_never_returns_a_mirror_image():
    P = _cloud()
    mirror = P * np.array([1.0, 1.0, -1.0])
    _fitted, rmsd = ML.superpose(mirror, P)
    assert rmsd > 0.5                                   # a mirror image cannot be matched by a rotation


def test_superpose_checks_its_input():
    with pytest.raises(ValueError):
        ML.superpose(np.zeros((5, 3)), np.zeros((6, 3)))
    with pytest.raises(ValueError):
        ML.superpose(np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        ML.superpose(_cloud(), _cloud(), np.array([True, True] + [False] * 10))


def test_with_geometry_replaces_the_coordinates_of_a_copy():
    m = _ethanol()
    new = np.array(m.GetConformer().GetPositions()) + 1.5
    m2 = ML.with_geometry(m, new)
    assert np.allclose(m2.GetConformer().GetPositions(), new)
    assert not np.allclose(m.GetConformer().GetPositions(), new)      # the original is unchanged
    with pytest.raises(ValueError):
        ML.with_geometry(m, new[:-1])


# ------------------------------------------------------------------ charges

def test_conserve_charge_sums_to_the_formal_charge():
    q = np.array([0.3, -0.1, 0.05, -0.4])
    for total in (0.0, -1.0, 2.0):
        assert ML.conserve_charge(q, total).sum() == pytest.approx(total)
    assert np.allclose(np.diff(ML.conserve_charge(q)), np.diff(q))       # one shift for all atoms
    assert ML.conserve_charge(np.array([])).size == 0


def _atoms_with_known_charges(n=400, d=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w = rng.normal(size=d) * 0.05
    return X, X @ w + 0.02, w


def test_charge_head_recovers_a_linear_relation():
    X, y, _w = _atoms_with_known_charges()
    head = ML.ChargeHead(lam=1e-6).fit(X[:300], y[:300])
    assert np.abs(head.raw(X[300:]) - y[300:]).max() < 1e-3


def test_charge_head_prediction_sums_to_the_total_and_follows_the_atoms():
    X, y, _w = _atoms_with_known_charges()
    head = ML.ChargeHead(lam=1e-6).fit(X, y)
    q = head.predict(X[:6], total=-1.0)
    assert q.sum() == pytest.approx(-1.0)
    assert np.allclose(np.diff(q), np.diff(y[:6]), atol=1e-3)


def test_charge_head_ignores_a_feature_that_never_changes():
    X, y, _w = _atoms_with_known_charges()
    X = np.c_[X, np.full(len(X), 5.0)]
    head = ML.ChargeHead(lam=1e-6).fit(X, y)
    assert np.isfinite(head.coef_).all()
    assert abs(head.coef_[-1]) < 1e-9


def test_charge_head_refuses_unfitted_or_tiny_input(tmp_path):
    with pytest.raises(RuntimeError):
        ML.ChargeHead().raw(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        ML.ChargeHead().fit(np.zeros((5, 3)), np.zeros(5))
    with pytest.raises(ValueError):
        ML.ChargeHead().fit(np.zeros((20, 3)), np.zeros(19))


def test_charge_head_survives_a_round_trip_through_a_file(tmp_path):
    X, y, _w = _atoms_with_known_charges()
    head = ML.ChargeHead(lam=0.01).fit(X, y)
    path = str(tmp_path / "head.npz")
    head.save(path)
    again = ML.ChargeHead.load(path)
    assert again.lam == head.lam and again.n_atoms_ == head.n_atoms_
    assert np.allclose(again.raw(X), head.raw(X))


def test_annotated_charges_reach_the_atom_property_list():
    m = _ethanol()
    q = np.linspace(-0.2, 0.2, m.GetNumAtoms())
    m2 = ML.annotate_charges(m, q)
    got = np.array(m2.GetProp("atom.dprop." + ML.PROP).split(), float)
    assert np.allclose(got, q, atol=1e-5)
    assert ML.PROP == "q_uma"


# ------------------------------------------------------------------ the model side

def test_the_file_loads_on_its_own_without_the_package():
    path = os.path.join(os.path.dirname(ML.__file__), "mlip.py")
    spec = importlib.util.spec_from_file_location("mlip_alone", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod            # a dataclass looks its module up here
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    assert mod.MAX_STEPS == ML.MAX_STEPS
    assert hasattr(mod._pretrained(), "invariant_features")


@pytest.mark.skipif(not HAS_MODEL, reason="fairchem-core is not installed here")
def test_one_forward_pass_gives_features_for_every_atom():
    mol = {"numbers": [8, 1, 1], "positions": [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]}
    out = ML.relax_molecules([mol], max_steps=0)[0]
    assert out["error"] == ""
    assert out["features_start"].shape == (3, 384)
    assert np.allclose(out["positions"], mol["positions"])


def test_the_fixed_settings_of_the_relaxation_are_those_the_benchmark_states():
    assert (ML.FMAX, ML.MAX_STEPS, ML.MAX_MOVE) == (0.05, 150, 0.1)
