"""Tests of the cluster-energy benchmark of plan item NT12 and of its preparation script."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

ase = pytest.importorskip("ase")

import prepare_clusters as PC  # noqa: E402
import run_clusters as RC  # noqa: E402

FEW = os.path.join(ROOT, "examples", "cluster_energies", "few.xyz")


def clusters():
    from ase.io import read
    out = []
    for a in read(FEW, index=":"):
        a.cell[:] = 0.0
        a.pbc = False
        out.append(a)
    return out


def test_the_few_clusters_are_the_ones_asked_for():
    cs = clusters()
    assert [len(a) for a in cs] == [13, 13, 38, 20, 7, 55]
    assert [a.get_chemical_symbols()[0] for a in cs] == ["Au", "Au", "Cu", "Pt", "Ag", "Ni"]
    with open(FEW, encoding="utf-8") as fh:
        text = fh.read()
    for cid in PC.FEW:
        assert cid in text


def test_the_one_line_form_of_the_table_is_read():
    sym, pos = PC.parse_xyz("3;Energy = -1.0 eV;Au 0 0 0;Au 2.5 0 0;Au 1.25 2.1 0")
    assert sym == ["Au"] * 3 and pos.shape == (3, 3)
    assert np.allclose(pos[1], [2.5, 0, 0])


def _moved(a, seed=0):
    """The same cluster rotated, shifted and with its atoms in another order."""
    rng = np.random.RandomState(seed)
    b = a.copy()
    b.rotate(37.0, (1, 2, 3), center=(0, 0, 0))
    b.translate((3.1, -4.2, 5.3))
    perm = rng.permutation(len(b))
    return b[perm]


def test_a_rotation_a_shift_and_a_new_atom_order_change_no_count_and_no_row():
    """The invariance asked for in plan item NT12, for the clusters of this item."""
    for a in clusters():
        b = _moved(a)
        ca = PC.counts(a.get_chemical_symbols()[0], a.positions)
        cb = PC.counts(b.get_chemical_symbols()[0], b.positions)
        assert ca["coordination"] == cb["coordination"]
        for k in ("n", "mean_coordination", "bond_ratio", "gyration_ratio", "asphericity"):
            assert cb[k] == pytest.approx(ca[k], rel=1e-9, abs=1e-12), k
        ra = PC.field_rows(a)
        rb = PC.field_rows(b)
        for x, y in zip(ra, rb):
            assert np.allclose(x, y, rtol=1e-8, atol=1e-10)


def test_a_cluster_in_a_large_box_gives_the_rows_of_the_open_cluster():
    """The database stores clusters in a box of 30 A; the open treatment must not depend on it."""
    a = clusters()[0]
    boxed = a.copy()
    boxed.set_cell([60.0, 60.0, 60.0])
    boxed.center()
    boxed.pbc = True
    for x, y in zip(PC.field_rows(a), PC.field_rows(boxed)):
        assert x.shape == y.shape
        assert np.allclose(x, y, rtol=1e-6, atol=1e-9)


def test_the_counts_know_a_planar_cluster_from_a_compact_one():
    cs = clusters()
    gold13, copper38 = cs[0], cs[2]
    c = PC.counts("Au", gold13.positions)
    d = PC.counts("Cu", copper38.positions)
    assert c["mean_coordination"] < 4.5                    # the lowest gold cluster of 13 is flat
    assert c["asphericity"] > 0.3
    assert d["mean_coordination"] > 6.0                    # a compact copper cluster
    assert d["asphericity"] < c["asphericity"]


def _records(sizes):
    out = []
    for el, n, k in sizes:
        for r in range(1, k + 1):
            out.append({"cluster_id": f"{el}/{n}/{r}", "element_symbol": el, "n_atoms": str(n)})
    return out


def test_the_subset_keeps_the_lowest_and_at_most_nine_more():
    recs = _records([("Cu", 10, 30), ("Au", 10, 4), ("Pt", 12, 10)])
    sub = PC.subset(recs)
    ids = [r["cluster_id"] for r in sub]
    assert "Cu/10/1" in ids and "Au/10/1" in ids and "Pt/12/1" in ids
    assert sum(i.startswith("Cu/10/") for i in ids) == 10
    assert sum(i.startswith("Au/10/") for i in ids) == 4
    assert sum(i.startswith("Pt/12/") for i in ids) == 10
    assert [r["cluster_id"] for r in PC.subset(recs)] == ids       # drawn the same way again


def test_the_prepared_table_is_in_the_repository():
    rows = PC.read_table()
    assert len(rows) == 2963
    assert set(rows[0]) == {"cluster_id", "element", "n_atoms", "rank", "energy_dft",
                            "energy_relative", "homo_lumo_gap", "magnetic_moment"}
    systems = {}
    for r in rows:
        systems.setdefault((r["element"], int(r["n_atoms"])), []).append(r)
    assert len(systems) == 318
    assert {k[0] for k in systems} == set(PC.METALS)
    for rs in systems.values():
        assert len(rs) <= 1 + PC.EXTRA
        low = [r for r in rs if int(r["rank"]) == 1]
        assert len(low) == 1 and float(low[0]["energy_relative"]) == 0.0
        e = {int(r["rank"]): float(r["energy_dft"]) for r in rs}
        assert e[1] == min(e.values())
    assert os.path.isfile(os.path.join(ROOT, "examples", "cluster_energies", "checksums.txt"))


def test_the_ranking_measures_on_a_toy_case():
    y = np.array([0.0, 1.0, 2.0, 3.0, 0.0, 2.0, 1.0, 5.0])
    system = np.array(["a"] * 4 + ["b"] * 4)
    good = RC.ranking(y, y + 0.1, system)
    assert good["lowest_found"] == 1.0 and good["spearman"] == pytest.approx(1.0)
    assert good["lowest_chance"] == pytest.approx(0.25)
    bad = RC.ranking(y, -y, system)
    assert bad["spearman"] < -0.8
    flat = RC.ranking(y, np.zeros(8), system)              # no way to tell the clusters apart
    assert flat["lowest_found"] == pytest.approx(0.25)     # the chance level, whatever the order
    assert RC.ranking(y, np.zeros(8)[::-1] + 1e-12 * np.arange(8), system)["lowest_found"] \
        == pytest.approx(0.25)


def test_the_interval_over_groups_and_the_three_answers_of_the_gate():
    rng = np.random.RandomState(0)
    groups = np.repeat([f"g{i}" for i in range(20)], 10)
    y = rng.randn(200)
    good, bad = y + 0.1 * rng.randn(200), y + 1.0 * rng.randn(200)
    d = RC.grouped_difference(y, good, bad, groups)
    assert d["lo"] > 0 and RC.answer(d) == "helps"
    same = RC.grouped_difference(y, good, good, groups)
    assert same["mean"] == 0.0 and RC.answer(same) == "does not help"
    assert RC.answer({"mean": 0.0, "lo": -0.05, "hi": 0.05}) == "not decided"
    assert RC.answer({"mean": -0.4, "lo": -0.5, "hi": -0.3}) == "is worse"


def test_the_kernels_of_the_references():
    el = np.array(["Au", "Au", "Cu", "Cu"])
    n = np.array([4, 8, 4, 8])
    M = RC.metal_kernel(el)
    assert M[0, 1] == 1 and M[0, 2] == 0
    S = RC.size_kernel(el, n)
    assert S[0, 2] == 0 and np.allclose(S, S.T)
    assert np.all(np.linalg.eigvalsh(S) > -1e-12)
