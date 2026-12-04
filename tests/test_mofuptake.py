"""Tests of the methane-uptake benchmark of plan item NT10 and of its preparation script."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

ase = pytest.importorskip("ase")
pytest.importorskip("pymatgen.core")

import prepare_mofuptake as PM  # noqa: E402
import run_mofuptake as RM  # noqa: E402

CIF = """data_toy
_cell_length_a 10.0
_cell_length_b 12.0
_cell_length_c 11.0
_cell_angle_alpha 90.0
_cell_angle_beta 90.0
_cell_angle_gamma 90.0
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Zn1 Zn 0.00000 0.00000 0.00000
O1 O 0.12500(3) 0.12500 0.12500
C1 C 0.50000 0.50000 0.50000
H1 H 0.55000 0.50000 0.50000
O2_a O 0.50000 0.00000 0.50000
"""


def write(tmp_path, text, name="toy.cif"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_the_reader_takes_cell_atoms_and_elements(tmp_path):
    a = PM.read_cif(write(tmp_path, CIF))
    assert a.get_chemical_symbols() == ["Zn", "O", "C", "H", "O"]
    assert np.allclose(a.cell.lengths(), [10.0, 12.0, 11.0])
    assert np.allclose(a.get_scaled_positions()[1], [0.125, 0.125, 0.125])
    assert all(a.pbc)


def test_the_reader_refuses_a_file_with_symmetry_operations(tmp_path):
    text = CIF.replace("x,y,z\n", "x,y,z\n-x,-y,-z\n")
    with pytest.raises(ValueError, match="not in P1"):
        PM.read_cif(write(tmp_path, text))
    with pytest.raises(ValueError, match="no atoms"):
        PM.read_cif(write(tmp_path, CIF.split("loop_\n_atom_site_label")[0], "empty.cif"))


def test_the_family_of_a_name():
    assert PM.family("JIVSAJ01_clean") == PM.family("JIVSAJ_clean") == "JIVS"
    assert PM.family("ABEXEM_clean") == PM.family("ABEXOW_clean") == "ABEX"
    assert PM.family("ic403175w_si_002_clean") == "ic403175w"
    assert PM.family("ic403175w_si_007_clean") == "ic403175w"
    assert PM.family("1499489-acs.cgd.6b01265_1499490_clean") == "1499489"


def test_the_folds_keep_a_family_whole_and_cover_everything():
    rng = np.random.RandomState(1)
    groups = np.array([f"g{i}" for i in rng.randint(0, 120, 400)])
    blocks = RM.group_folds(groups, 5, 0)
    assert sorted(np.concatenate(blocks).tolist()) == list(range(400))
    owner = {}
    for b, idx in enumerate(blocks):
        for g in np.unique(groups[idx]):
            assert owner.setdefault(g, b) == b
    sizes = [len(b) for b in blocks]
    assert max(sizes) - min(sizes) <= max(np.unique(groups, return_counts=True)[1])
    other = RM.group_folds(groups, 5, 1)
    assert any(not np.array_equal(a, b) for a, b in zip(blocks, other))


def test_the_gaussian_kernels_and_the_shares():
    X = np.array([[1.0, 10.0], [2.0, np.nan], [3.0, 30.0], [4.0, 20.0]])
    Z = RM.standardise(X)
    assert np.all(np.isfinite(Z)) and abs(Z[:, 0].mean()) < 1e-12
    K = RM.gaussian_kernels(X, widths=(0.5, 2.0))
    assert K.shape == (2, 4, 4)
    assert np.allclose(K, K.transpose(0, 2, 1)) and np.allclose(np.diagonal(K, axis1=1, axis2=2), 1)
    assert np.all(K[1] >= K[0] - 1e-12)                  # a wider window sees more similarity
    S, keys = RM.shares([{"C": 6, "O": 2}, {"C": 3, "Zn": 1}, {"C": 1, "O": 1}], minimum=2)
    assert keys == ["C", "O"]
    assert np.allclose(S[0], [0.75, 0.25]) and np.allclose(S[1], [0.75, 0.0])


def test_the_three_answers_of_the_gate():
    assert RM.answer({"mean": 0.03, "lo": 0.01, "hi": 0.05}) == "helps"
    assert RM.answer({"mean": 0.0, "lo": -0.01, "hi": 0.015}) == "does not help"
    assert RM.answer({"mean": 0.0, "lo": -0.05, "hi": 0.05}) == "not decided"
    assert RM.answer({"mean": 0.0, "lo": 0.0, "hi": 0.015}) == "does not help"


def toy_framework():
    """Two cages in a cell, built from a simple lattice of oxygens, zinc and carbon."""
    from ase import Atoms

    cell = 9.0
    pos, sym = [], []
    for i in range(3):
        for j in range(3):
            for k in range(3):
                if (i + j + k) % 2 == 0:
                    pos.append([i * cell / 3, j * cell / 3, k * cell / 3])
                    sym.append("O" if (i + j) % 2 == 0 else "Zn")
    return Atoms(sym, positions=pos, cell=[cell] * 3, pbc=True)


def test_a_supercell_a_rotation_and_a_shift_change_no_descriptor():
    """The invariance asked for in plan item NT12, for the descriptors of this item."""
    from cmfqsar import frameworks as FW
    from cmfqsar import periodic

    a = toy_framework()
    fs = periodic.inorganic_fieldset(elements=[], physchem=periodic.INORGANIC_FIELDS,
                                     charge_model="electronegativity", alpha=1.0)
    spec = periodic.PeriodicSpec(r_max=PM.R_MAX, step=0.5, sigma=0.5, taper=PM.TAPER,
                                 background=True)

    def rows(x):
        cf = periodic.crystal_fields(x, fs, "toy")
        return periodic.periodic_feature_matrix([cf], spec, n_fields=cf.weights.shape[1])[0]

    sup = a.repeat((2, 1, 2))
    rot = a.copy()
    rot.rotate(41.0, (1, 2, 3), rotate_cell=True)
    rot.translate((0.7, -0.3, 1.1))
    rot.wrap()
    base = rows(a)
    assert np.allclose(base, rows(sup), rtol=1e-8, atol=1e-10)
    assert np.allclose(base, rows(rot), rtol=1e-8, atol=1e-10)
    g0 = PM.geometry(a, FW.find_pores(a, spacing=0.6, min_radius=1.0))
    g1 = PM.geometry(sup, FW.find_pores(sup, spacing=0.6, min_radius=1.0))
    for key in ("mass_density", "atoms_per_volume", "largest_pore"):
        assert g1[key] == pytest.approx(g0[key], rel=2e-2), key
    for key in ("free_share", "reachable_share"):
        assert g1[key] == pytest.approx(g0[key], abs=3e-2), key


def test_the_prepared_table_is_in_the_repository():
    path = os.path.join(ROOT, "examples", "mof_uptake", "mof_uptake.csv")
    rows = PM.read_table()
    assert len(rows) == 5890
    assert set(rows[0]) == {"name", "group", "uptake", "atoms", "cell_volume", "mass_density",
                            "formula"}
    assert os.path.isfile(os.path.join(ROOT, "examples", "mof_uptake", "checksums.txt"))
    assert os.path.isfile(path)
    names = PM.subset(rows)
    assert len(names) == PM.SUBSET == len(set(names))
    assert all(int(r["atoms"]) <= PM.MAX_ATOMS for r in rows if r["name"] in set(names))


def test_the_fast_evidence_is_the_evidence():
    """One eigendecomposition for every ridge gives the numbers of `log_evidence`."""
    from cmfqsar.evidence import log_evidence

    rng = np.random.RandomState(3)
    A = rng.randn(80, 25)
    K = A @ A.T / 25 + 0.05 * np.eye(80)
    y = A[:, 0] + 0.3 * rng.randn(80) + 2.0
    lams = (1e-4, 1e-2, 0.1, 1.0, 10.0)
    fast = RM.evidence_surface(K, y, lams)
    slow = [log_evidence(K, y, lam, fit_bias=True) for lam in lams]
    assert np.allclose(fast, slow, rtol=1e-8, atol=1e-8)
    tr = np.arange(60)
    w, lam = RM.select_width(np.stack([K, 0.5 * K + 0.5 * np.eye(80)]), y, tr)
    assert w in (0, 1) and lam in RM.RG.LAMS
