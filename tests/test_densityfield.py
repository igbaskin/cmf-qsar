"""The density field of GFN2-xTB, plan item ND10 (cmfqsar/densityfield.py).

The tests that run xtb are skipped when xtb is not installed.
"""
import math
import os

import numpy as np
import pytest

from cmfqsar import densityfield as DF


def _have_xtb():
    try:
        from cmfqsar import xtb
        xtb.find_xtb()
        return True
    except Exception:
        return False


needs_xtb = pytest.mark.skipif(not _have_xtb(), reason="xtb is not installed")


def _two_s_functions(distance, a=0.8, b=0.5):
    """Two atoms, each with one s function of one primitive; no orbitals (not needed here)."""
    return DF.Orbitals(numbers=np.array([1, 1]),
                       coords=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, distance]]),
                       shells=[[(0, np.array([a]), np.array([1.0]))],
                               [(0, np.array([b]), np.array([1.0]))]],
                       energy=np.zeros(1), occupation=np.zeros(1), coefficients=np.zeros((2, 1)))


def test_the_overlap_of_two_s_functions_is_the_closed_form_and_the_functions_are_normalised():
    a, b, r = 0.8, 0.5, 1.7
    S, D, atom = DF.integrals(_two_s_functions(r, a, b))
    assert np.allclose(np.diag(S), 1.0)
    expected = (2 * math.sqrt(a * b) / (a + b)) ** 1.5 * math.exp(-a * b / (a + b) * r * r)
    assert S[0, 1] == pytest.approx(expected, rel=1e-12)
    assert list(atom) == [0, 1]
    # the dipole integral of a normalised s function on its own centre is its centre
    assert D[2][0, 0] == pytest.approx(0.0, abs=1e-12)
    assert D[2][1, 1] == pytest.approx(r, rel=1e-12)


def test_the_numba_and_the_python_integrals_agree_for_p_and_d_functions():
    orb = DF.Orbitals(numbers=np.array([16, 8]),
                      coords=np.array([[0.1, -0.2, 0.0], [1.0, 0.7, -1.1]]),
                      shells=[[(0, np.array([1.2, 0.3]), np.array([0.6, 0.5])),
                               (1, np.array([0.9, 0.25]), np.array([0.7, 0.4])),
                               (2, np.array([0.8]), np.array([1.0]))],
                              [(0, np.array([2.0]), np.array([1.0])),
                               (1, np.array([1.5, 0.4]), np.array([0.5, 0.6]))]],
                      energy=np.zeros(1), occupation=np.zeros(1), coefficients=np.zeros((14, 1)))
    S1, D1, _ = DF.integrals(orb, use_numba=True)
    S2, D2, _ = DF.integrals(orb, use_numba=False)
    assert np.allclose(S1, S2, atol=1e-13) and np.allclose(D1, D2, atol=1e-13)
    assert np.allclose(np.diag(S1), 1.0) and np.allclose(S1, S1.T)
    # two different p functions on one atom do not overlap
    assert abs(S1[1, 2]) < 1e-13 and abs(S1[1, 3]) < 1e-13


def test_a_basis_file_with_spherical_functions_is_refused():
    text = "[Molden Format]\n[Atoms] AU\nH 1 1 0 0 0\n[5D]\n[GTO]\n1 0\n s 1 1.0\n 1.0 1.0\n\n[MO]\n"
    with pytest.raises(ValueError, match="spherical"):
        DF.read_molden(text)


def _populations(smiles, name):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    import tempfile
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    AllChem.MMFFOptimizeMolecule(mol)
    with tempfile.TemporaryDirectory() as d:
        pop = DF.populations_of(mol, name, d)
        charges = None
        path = os.path.join(d, "charges")
        if os.path.exists(path):
            charges = np.loadtxt(path)
    return mol, pop, charges


@needs_xtb
@pytest.mark.parametrize("smiles", ["c1ccccc1O", "Clc1ccc(S(=O)(=O)N)cc1"])
def test_the_mulliken_charges_and_the_dipole_are_those_of_xtb(smiles, tmp_path):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    import subprocess
    from cmfqsar import orca as QO, xtb as QX
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    AllChem.MMFFOptimizeMolecule(mol)
    pop = DF.populations_of(mol, "m", str(tmp_path))
    # a second run of xtb in another folder, to read what xtb says about the same geometry
    other = tmp_path / "ref"
    other.mkdir()
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    (other / "geom.xyz").write_text(QO.xyz_block(syms, mol.GetConformer().GetPositions(), "m"))
    out = subprocess.run([QX.find_xtb(), "geom.xyz", "--gfn", "2"], cwd=str(other),
                         capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    charges = np.loadtxt(other / "charges")
    assert np.max(np.abs(pop.mulliken - charges)) < 5e-5
    assert pop.electrons == pytest.approx(float(sum(DF.VALENCE[int(z)] for z in pop.numbers)),
                                          abs=1e-6)
    line = [ln for ln in out.splitlines() if ln.strip().startswith("full:")][0].split()
    full = np.array([float(v) for v in line[1:4]])
    assert np.allclose(pop.total_dipole, full, atol=2e-3)


@needs_xtb
def test_the_sites_hold_the_charge_of_the_molecule_and_the_dipoles_hold_the_atomic_dipoles(tmp_path):
    mol, pop, _ = _populations("OC(=O)c1ccccc1N", "m")
    plain = DF.molecule_sites(mol, pop)
    n_atoms, n_bonds = mol.GetNumAtoms(), mol.GetNumBonds()
    assert len(plain.charges) == n_atoms + n_bonds
    assert plain.charges.sum() == pytest.approx(0.0, abs=1e-6)
    assert plain.kind.count("atom") == n_atoms and plain.kind.count("bond") == n_bonds
    # an atom with half of its bonds is its Mulliken charge
    half = plain.charges[:n_atoms].copy()
    bond_share = np.zeros(n_atoms)
    for b, q in zip(mol.GetBonds(), plain.charges[n_atoms:]):
        bond_share[b.GetBeginAtomIdx()] += 0.5 * q
        bond_share[b.GetEndAtomIdx()] += 0.5 * q
    assert np.allclose(half + bond_share, pop.mulliken, atol=1e-8)
    with_dipoles = DF.molecule_sites(mol, pop, dipoles=True)
    assert with_dipoles.charges.sum() == pytest.approx(0.0, abs=1e-6)
    for a in range(n_atoms):
        rows = np.flatnonzero((np.array(with_dipoles.kind) == "dipole") & (with_dipoles.atom == a))
        if not len(rows):
            continue
        d = (with_dipoles.charges[rows, None] * (with_dipoles.coords[rows] - pop.coords[a])).sum(axis=0)
        assert np.allclose(d, pop.dipole[a], atol=1e-8)


@needs_xtb
def test_without_bond_sites_the_atom_charges_are_the_mulliken_charges(tmp_path):
    mol, pop, _ = _populations("CCO", "m")
    s = DF.sites(pop, [])
    assert len(s.charges) == mol.GetNumAtoms()
    assert np.allclose(s.charges, pop.mulliken, atol=1e-8)


@needs_xtb
def test_a_second_call_reads_the_stored_populations(tmp_path):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles("CC=O"))
    AllChem.EmbedMolecule(mol, randomSeed=2)
    first = DF.populations_of(mol, "m", str(tmp_path))
    assert (tmp_path / "populations.npz").exists() and not (tmp_path / "molden.input").exists()
    second = DF.populations_of(mol, "m", str(tmp_path))
    assert np.array_equal(first.onsite, second.onsite)
