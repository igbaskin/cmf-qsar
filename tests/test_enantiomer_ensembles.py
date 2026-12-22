"""Enantiomer pairs with conformer ensembles (the open point of item MC3).

No test needs the download.  The molecules are embedded here.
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

from cmfqsar.fields import FieldSet, build_fields  # noqa: E402

import run_chirality as C  # noqa: E402
import run_enantiomer_ensembles as R  # noqa: E402
import run_enantiomers as E  # noqa: E402

PROPRANOLOL = "CC(C)NC[C@H](O)COc1cccc2ccccc12"
MIRROR = np.array([1.0, 1.0, -1.0])


@pytest.fixture(scope="module")
def molecule():
    mol = Chem.AddHs(Chem.MolFromSmiles(PROPRANOLOL))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    fs = FieldSet.create(physchem=C.FIELDS, alpha=C.ALPHA, charge_model="gasteiger")
    return mol, build_fields(mol, fs, "propranolol"), len(fs.specs), E.stereocentres(mol)


def test_new_conformations_keep_the_configuration(molecule):
    mol, _mf, _n, centres = molecule
    assert len(centres) == 1
    confs = R.conformations(mol, centres, n=6)
    assert 2 <= len(confs) <= 7
    assert np.allclose(confs[0], mol.GetConformer().GetPositions())
    assert np.abs(confs[1] - confs[0]).max() > 0.1          # a new conformation, not a copy
    for coords in confs:
        probe = Chem.Mol(mol)
        probe.GetConformer().SetPositions(coords)
        assert R.configuration(probe, probe.GetConformer().GetId(), centres) \
            == R.configuration(mol, mol.GetConformer().GetId(), centres)


def test_the_reflection_has_the_negative_channels(molecule):
    mol, mf, n_fields, centres = molecule
    for coords in R.conformations(mol, centres, n=3):
        centre, shape = R.blocks_of(mf, coords, centres, n_fields)
        centre_m, shape_m = R.blocks_of(mf, coords * MIRROR, centres, n_fields)
        assert np.abs(centre).max() > 0 and np.abs(shape).max() > 0
        assert np.allclose(centre_m, -centre, atol=1e-12)
        assert np.allclose(shape_m, -shape, rtol=1e-9, atol=1e-12)


def test_the_centre_block_is_the_one_of_the_published_run(molecule):
    mol, mf, n_fields, centres = molecule
    centre, _shape = R.blocks_of(mf, mf.coords, centres, n_fields)
    old = E.stereo_rows([mf], [mol], [centres], "stereocentres only", n_fields)[0]
    assert np.allclose(centre, old)


def test_the_centre_channels_do_not_follow_the_conformation(molecule):
    mol, mf, n_fields, centres = molecule
    confs = R.conformations(mol, centres, n=4)
    a = R.blocks_of(mf, confs[0], centres, n_fields)
    b = R.blocks_of(mf, confs[1], centres, n_fields)
    assert R.cosine(a[0], b[0]) > 0.95
    assert R.cosine(a[1], b[1]) < R.cosine(a[0], b[0])


def test_scores_and_the_interval_of_a_difference():
    rows = [{"variants": {"x": {"r": {"differences": [[0.3, 1.5], [-0.2, 1.2], [0.0, -2.0],
                                                    [0.4, 0.2]]}}}}]
    s, want = R.scores(rows, "x", "r")
    assert list(s) == [1.0, 0.0, 0.5] and list(want) == [1.5, 1.2, -2.0]
    d = R.difference([1, 1, 0, 1, 1, 0, 1, 1], [0, 1, 0, 0, 1, 0, 0, 1], draws=500)
    assert d["mean"] == pytest.approx(0.375)
    assert d["low"] <= d["mean"] <= d["high"]
    assert R.standard(np.array([[1.0, 2.0], [1.0, 4.0]])).shape == (2, 1)
