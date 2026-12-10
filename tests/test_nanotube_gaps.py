"""Tests of the nanotube transition benchmark of plan item NT12 and of its table.

The table itself (``examples/nanotube_gaps/transitions.csv``) was read out of a PDF, so the tests
check it against rules that do not depend on the reading: the chiral indices and the geometry
derived from them, the rule that marks a metallic tube, and the index a metallic tube may carry.
"""
import io
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

ase = pytest.importorskip("ase")

import prepare_nanotube_gaps as PN  # noqa: E402
import run_nanotube_gaps as RN  # noqa: E402


def rows():
    return RN.load_rows()


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #

def test_the_table_holds_the_measured_transitions_the_item_uses():
    rs = rows()
    assert len(rs) == 437
    assert len(RN.species_of(rs)) == 187
    assert sorted({r["source"] for r in rs}) == ["fluorescence", "rayleigh"]
    assert all(0.5 < r["energy_ev"] < 3.5 for r in rs)


def test_a_metallic_tube_is_the_one_the_rule_names():
    for r in rows():
        metallic = (r["n"] - r["m"]) % 3 == 0
        assert (r["character"] == "metallic") == metallic
        assert (r["p"] in PN.METALLIC_P) == metallic
        if r["branch"] != "single":
            assert r["branch"] in ("lower", "upper")
            assert metallic                        # only a metallic tube splits a transition


def test_the_geometry_columns_follow_from_the_chiral_indices():
    for r in rows():
        assert abs(r["diameter_nm"] - PN.diameter(r["n"], r["m"])) < 5e-5
        assert abs(r["chiral_angle_deg"] - PN.chiral_angle(r["n"], r["m"])) < 5e-3
        assert r["atoms_per_cell"] == PN.atoms_per_cell(r["n"], r["m"])


def test_the_energy_rises_with_the_index_over_the_diameter():
    rs = rows()
    x = np.array([r["p"] / r["diameter_nm"] for r in rs])
    y = np.array([r["energy_ev"] for r in rs])
    assert np.corrcoef(x, y)[0, 1] > 0.9


# --------------------------------------------------------------------------- #
# The tube builder
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("n,m", [(6, 0), (5, 5), (10, 5), (8, 4), (11, 3), (12, 4)])
def test_the_rolled_tube_is_the_one_ase_builds(n, m):
    from ase.build import nanotube
    mine = PN.build_tube(n, m)
    ref = nanotube(n, m, length=1, bond=PN.BOND)
    assert len(mine) == len(ref) == PN.atoms_per_cell(n, m)
    assert abs(float(mine.cell[2, 2]) - float(ref.cell[2, 2])) < 1e-9
    assert list(mine.pbc) == [False, False, True]
    F = RN.channels([mine, ref], 8.0)
    assert RN.relative(F[0], F[1]) < 1e-9


def test_a_tube_too_large_for_ase_is_still_built():
    from ase.build import nanotube
    with pytest.raises(RuntimeError):
        nanotube(33, 25, length=1, bond=PN.BOND)
    t = PN.build_tube(33, 25)
    assert len(t) == PN.atoms_per_cell(33, 25) == 10156
    d = t.get_all_distances(mic=True)
    np.fill_diagonal(d, 9.9)
    assert 1.40 < d.min() < 1.44                   # the bond length, so no atom sits on another
    radius = np.hypot(t.positions[:, 0], t.positions[:, 1])
    assert abs(0.2 * radius.mean() - PN.diameter(33, 25)) < 1e-6   # PN.diameter is in nm


# --------------------------------------------------------------------------- #
# The invariances the plan item asks for
# --------------------------------------------------------------------------- #

def test_three_cells_of_a_tube_give_the_channels_of_one_cell():
    one, three = PN.build_tube(8, 4), PN.build_tube(8, 4, length=3)
    assert len(three) == 3 * len(one)
    F = RN.channels([one, three], 12.0)
    assert RN.relative(F[0], F[1]) < 1e-10


def test_a_turned_and_shifted_tube_gives_the_same_channels():
    t = PN.build_tube(10, 5)
    moved = t.copy()
    moved.rotate(37.0, "z")
    moved.rotate(11.0, "x", rotate_cell=True)
    moved.positions += np.array([1.3, -2.1, 0.7])
    F = RN.channels([t, moved], 12.0)
    assert RN.relative(F[0], F[1]) < 1e-10


def test_a_tube_in_a_box_is_not_the_same_as_a_chain():
    chain = PN.build_tube(10, 0)
    boxed = chain.copy()
    boxed.cell[0, 0] = boxed.cell[1, 1] = 20.0
    boxed.center(axis=(0, 1))
    boxed.pbc = (True, True, True)
    F = RN.channels([chain, boxed], 12.0)
    assert RN.relative(F[0], F[1]) > 1.0           # the images of the neighbouring tubes count


# --------------------------------------------------------------------------- #
# The folds
# --------------------------------------------------------------------------- #

def test_the_folds_keep_every_tube_whole():
    rs = rows()
    groups = np.array(["(%d,%d)" % (r["n"], r["m"]) for r in rs])
    blocks = RN.RM.group_folds(groups, RN.FOLDS, RN.SEED)
    assert len(blocks) == RN.FOLDS
    assert sorted(np.concatenate(blocks)) == list(range(len(rs)))
    for block in blocks:
        inside = set(groups[block])
        outside = set(groups[np.setdiff1d(np.arange(len(rs)), block)])
        assert not (inside & outside)


def test_the_diameter_bands_are_blocks_of_about_equal_count():
    rs = rows()
    d = np.array([r["diameter_nm"] for r in rs])
    bands = RN.diameter_bands(d)
    counts = [int(np.sum(bands == "band %d" % k)) for k in range(RN.BANDS)]
    assert sum(counts) == len(rs)
    assert max(counts) - min(counts) <= 1
    highest = [d[bands == "band %d" % k].max() for k in range(RN.BANDS)]
    assert highest == sorted(highest)              # the bands are ordered by diameter


def test_an_exact_tie_scores_at_the_floor():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    tie = np.full(4, y.mean())
    g = RN.grouped_difference(y, tie, tie, ["a", "a", "b", "b"])
    assert abs(g["mean"]) < 1e-12
    assert RN.answer(g) == "does not help"
