"""Tests of the template scorer for peptide mimetics (plan item MC10, ``cmfqsar/mimetic.py``).

Each test is made against something independent of the code under test: the masked overlap
against a sum on a grid, a pose against the same molecule with its coordinates moved, a
recovered pose against the pose that was used to hide it.
"""
import os

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

from cmfqsar import mimetic as M
from cmfqsar.cofields import _centres_and_widths, evaluate_gaussians
from cmfqsar.fields import FieldSet, build_fields

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDB = os.path.join(ROOT, "examples", "xiap_mimetics", "template.pdb")
AVPI = "C[C@H](N)C(=O)N[C@@H](C(C)C)C(=O)N1CCC[C@H]1C(=O)N[C@@H]([C@@H](C)CC)C=O"


@pytest.fixture(scope="module")
def fieldset():
    return FieldSet.create(physchem=["electrostatic", "steric", "hydrophobic", "hba", "hbd"],
                           alpha=0.3, charge_model="gasteiger")


@pytest.fixture(scope="module")
def templates(fieldset):
    return M.templates_from_pdb(PDB, AVPI, fieldset)


def _frame_of(template, coords=None):
    mf = template.fields
    if coords is not None:
        mf = build_fields(_mol_with(template, coords), template.fieldset, "moved")
    return M.make_frame(mf, template.fieldset)


def _mol_with(template, coords):
    """The template molecule with other coordinates, rebuilt from its own MOL block."""
    mol = Chem.MolFromMolBlock(template.fields.molblock, removeHs=False)
    conf = mol.GetConformer()
    for i, xyz in enumerate(coords):
        conf.SetAtomPosition(i, [float(v) for v in xyz])
    return mol


def test_mask_leaves_out_the_backbone():
    names = ["N", "CA", "C", "O", "CB", "N", "CA", "C", "O", "CB", "CG1", "N", "CA", "C", "O", "CB",
             "CG", "CD"]
    res = [1] * 5 + [2] * 6 + [3] * 7
    sym = [n[0] for n in names]
    picked = M.mask_atoms_of_peptide(names, res, 1, sym)
    chosen = [(names[i], res[i]) for i in picked]
    assert ("N", 1) in chosen                      # the N-terminal nitrogen
    assert ("N", 2) not in chosen and ("CA", 1) not in chosen and ("O", 2) not in chosen
    assert ("CB", 1) in chosen and ("CG1", 2) in chosen
    assert ("N", 3) in chosen                      # proline: the nitrogen is part of the ring


def test_template_has_the_expected_mask(templates):
    t = templates["masked"]
    assert len(t.mask_atoms) == 13
    assert len(templates["whole"].mask_atoms) == 27
    assert np.isclose(np.max(M._values_at(t.mask_centres, t.mask_centres, t.mask_weights,
                                          np.full(13, t.mask_width))), 1.0)


def test_masked_overlap_against_a_grid(templates):
    """INT T(r) m(r) T(r) dr from the closed form equals the sum on a fine grid."""
    t = templates["masked"]
    f = 1                                            # the steric field: largest and smooth
    spec = t.fieldset.specs[f]
    c, w, s = _centres_and_widths(t.fields, spec, f)
    lo, hi = t.fields.coords.min(0) - 6.0, t.fields.coords.max(0) + 6.0
    step = 0.35
    axes = [np.arange(a, b, step) for a, b in zip(lo, hi)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    x = evaluate_gaussians(pts, c, w, s)
    m = evaluate_gaussians(pts, t.mask_centres, t.mask_weights, np.full(13, t.mask_width))
    grid = float(np.sum(x * x * m) * step ** 3)
    assert grid == pytest.approx(t.norm[f], rel=0.02)


def test_template_against_itself_is_one(templates):
    t = templates["masked"]
    fr = _frame_of(t)
    sc = M.score_pose(t, fr, np.eye(3), np.zeros(3))
    assert np.allclose(M.cosine_of(t, sc), 1.0, atol=0.05)
    assert np.isclose(M.cosine_of(t, sc)[1], 1.0, atol=1e-3)     # the steric field is exact


def test_a_pose_equals_the_moved_molecule(templates):
    """Turning a frame by the pose gives the same overlap as building the fields at the new place."""
    t = templates["masked"]
    rng = np.random.default_rng(3)
    rot = Rotation.from_rotvec(rng.normal(size=3) * 0.4).as_matrix()
    shift = rng.normal(size=3)
    fr = _frame_of(t)
    by_pose = M.score_pose(t, fr, rot, shift)
    cen = fr.centre()
    moved = M._moved(t.fields.coords, rot, shift, cen)
    fr2 = _frame_of(t, moved)
    direct = M.score_pose(t, fr2, np.eye(3), np.zeros(3))
    assert np.allclose(by_pose["cross"][1:3], direct["cross"][1:3], rtol=2e-3)
    assert np.allclose(by_pose["self"][1:3], direct["self"][1:3], rtol=2e-3)


def test_placement_recovers_a_hidden_pose(templates):
    t = templates["masked"]
    rng = np.random.default_rng(7)
    rot = Rotation.from_rotvec(rng.normal(size=3) * 1.0).as_matrix()
    cen = t.fields.coords.mean(0)
    moved = M._moved(t.fields.coords, rot, rng.normal(size=3) * 2.0, cen)
    fr = _frame_of(t, moved)
    pl = M.place(t, fr, n_seeds=96, refine=4, maxiter=60)
    assert pl.cosine > 0.97


def test_an_alkane_is_further_from_the_template_than_the_peptide(templates):
    t = templates["masked"]
    hexane = M.score_molecule(t, Chem.MolFromSmiles("CCCCCCCCCCCC"), "alkane", n_conformers=4,
                              n_seeds=24, refine=1)
    peptide = M.score_molecule(t, Chem.MolFromSmiles(AVPI), "avpi", n_conformers=4, n_seeds=24,
                               refine=1)
    assert peptide.best.cosine > hexane.best.cosine + 0.05


def test_both_templates_are_scored_together(templates):
    out = M.score_molecule(templates, Chem.MolFromSmiles("CC(N)C(=O)NC(C(C)C)C=O"), "frag",
                           n_conformers=3, n_seeds=16, refine=1)
    assert set(out) == {"masked", "whole"}
    assert out["masked"].n_conformers == out["whole"].n_conformers


def test_boltzmann_weights():
    sc = M.MoleculeScore(name="x", best=None, cosines=np.array([0.9, 0.5]), coverages=np.zeros(2),
                         plain=np.zeros(2), energies=np.array([0.0, 5.0]), n_conformers=2)
    w = sc.weights()
    assert w.sum() == pytest.approx(1.0) and w[0] > 0.99
    assert sc.mean_cosine() == pytest.approx(0.9, abs=0.01)
    assert sc.share_near(0.8) > 0.99
    flat = M.MoleculeScore(name="x", best=None, cosines=np.array([0.9, 0.5]), coverages=np.zeros(2),
                           plain=np.zeros(2), energies=np.full(2, np.nan), n_conformers=2)
    assert flat.mean_cosine() == pytest.approx(0.7)
