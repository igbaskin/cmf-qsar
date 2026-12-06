"""Tests of the bilayer descriptors of plan item M16 (``benchmarks/prepare_bilayers.py``).

Each test is made against something independent of the code under test: a bilayer whose layers
are too far apart to see each other, a cell that is chosen differently, a shift that maps the
grid of the plane onto itself, and the table that the selection rules describe.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import prepare_bilayers as PB  # noqa: E402
import run_bilayers as RB  # noqa: E402
from cmfqsar import periodic  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(PB.EXAMPLES, "structures.extxyz")),
                                reason="run prepare_bilayers.py --table first")


@pytest.fixture(scope="module")
def few():
    from ase.io import read
    return read(os.path.join(PB.EXAMPLES, "structures.extxyz"), index=":40:7")


def _rows(atoms):
    fs = PB.field_set()
    plain, height = PB.specs()
    upper, gap, cut = PB.split_layers(atoms)
    cf = periodic.crystal_fields(atoms, fs, "x")
    return {"plain": periodic.periodic_autocorrelation(cf, plain),
            "height": periodic.periodic_autocorrelation(cf, height),
            "cross": PB.cross_rows(cf, upper, plain), "plane": PB.plane_rows(cf, atoms, cut)}


def _apart(atoms, extra):
    """The same bilayer with the upper layer moved up by `extra` angstrom (the cell is open
    along the normal, so this only widens the gap)."""
    out = atoms.copy()
    upper, _, _ = PB.split_layers(out)
    pos = out.get_positions()
    n = periodic.layer_normal(out.get_cell()[:], out.get_pbc())
    pos[upper] += extra * n
    out.set_positions(pos)
    return out


def test_the_layers_are_equal_halves(few):
    for a in few:
        upper, gap, cut = PB.split_layers(a)
        assert upper.sum() == len(a) - upper.sum()
        assert gap >= PB.GAP_MIN


def test_layers_that_are_far_apart_have_no_cross_term(few):
    """Beyond the cutoff nothing is shared between the layers: the cross rows are zero."""
    a = _apart(few[0], 20.0)
    assert np.allclose(_rows(a)["cross"], 0.0, atol=1e-8)
    assert np.abs(_rows(few[0])["cross"]).max() > 1e-3


def test_cross_term_is_the_bilayer_minus_the_layers(few):
    """The cross rows plus the rows of each layer alone give back the rows of the bilayer."""
    a = few[1]
    fs = PB.field_set()
    plain, _ = PB.specs()
    upper, _, _ = PB.split_layers(a)
    cf = periodic.crystal_fields(a, fs, "x")
    up, lo = PB.part(cf, upper), PB.part(cf, ~upper)
    whole = periodic.periodic_autocorrelation(cf, plain) * cf.n_atoms
    summed = (periodic.periodic_autocorrelation(up, plain) * up.n_atoms
              + periodic.periodic_autocorrelation(lo, plain) * lo.n_atoms
              + PB.cross_rows(cf, upper, plain) * cf.n_atoms)
    assert np.allclose(whole, summed, atol=1e-9)
    # the layers keep the weights they have inside the bilayer
    assert np.allclose(up.weights, cf.weights[upper])


def test_the_two_faces_are_the_same(few):
    """Turning the bilayer upside down changes none of the four descriptions."""
    a = few[2]
    b = a.copy()
    pos = b.get_positions()
    pos[:, 2] = -pos[:, 2]
    b.set_positions(pos)
    ra, rb = _rows(a), _rows(b)
    for k in ra:
        assert np.allclose(ra[k], rb[k], rtol=1e-6, atol=1e-8), k


def test_a_larger_cell_gives_the_same_rows(few):
    """A 2 x 1 supercell is the same bilayer: the per-atom rows do not change."""
    a = few[3]
    b = a.repeat((2, 1, 1))
    ra, rb = _rows(a), _rows(b)
    for k in ("plain", "height", "cross"):
        assert np.allclose(ra[k], rb[k], rtol=1e-5, atol=1e-7), k


def test_plane_statistics_do_not_change_under_a_grid_step(few):
    """A shift by one step of the grid of the plane maps the grid onto itself."""
    a = few[4]
    b = a.copy()
    b.translate(a.cell[0] / PB.PLANE_GRID)
    b.wrap()
    assert np.allclose(_rows(a)["plane"], _rows(b)["plane"], rtol=1e-6, atol=1e-8)


def test_plane_rows_see_the_stacking(few):
    """Two stackings of one monolayer have different plane statistics."""
    recs = PB.read_table()
    from ase.io import read
    atoms = read(os.path.join(PB.EXAMPLES, "structures.extxyz"), index=":12")
    same = [i for i, r in enumerate(recs[:12]) if r["monolayer"] == recs[0]["monolayer"]]
    assert len(same) >= 2
    p0, p1 = _rows(atoms[same[0]])["plane"], _rows(atoms[same[1]])["plane"]
    assert np.abs(p0 - p1).max() > 1e-4


def test_the_table_follows_the_rules():
    recs = PB.read_table()
    be = np.array([float(r["binding_energy"]) for r in recs])
    d = np.array([float(r["distance"]) for r in recs])
    assert be.min() > 0 and be.max() <= PB.BE_MAX
    assert d.min() >= PB.D_MIN and d.max() <= PB.D_MAX
    counts = {}
    for r in recs:
        counts[r["monolayer"]] = counts.get(r["monolayer"], 0) + 1
    assert min(counts.values()) >= PB.MIN_STACKINGS and len(counts) == PB.N_MONOLAYERS


def test_stacking_effect_has_zero_mean_in_every_monolayer():
    y = np.array([5.0, 7.0, 3.0, 10.0, 20.0])
    mono = np.array(["a", "a", "a", "b", "b"])
    e = RB.stacking_effect(y, mono)
    assert np.allclose(e, [0.0, 2.0, -2.0, -5.0, 5.0])
