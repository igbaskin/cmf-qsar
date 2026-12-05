"""Tests of plan item BT13, part (b): the phases of the battery film and the hop model.

They check the preparation of the hops (one hop for every orbit of the space group, a supercell
with a vacancy at each end), the invariance of the description of a hop under a rotation, and the
reading of the gate. The calculations with VASP are not repeated here.
"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

pytest.importorskip("ase")
pytest.importorskip("spglib")

import prepare_film_phases as PF  # noqa: E402
import run_film_phases as RF  # noqa: E402

PHASES = os.path.join(ROOT, "examples", "sei_phases", "phases.json")
JOBS = os.path.join(ROOT, "examples", "sei_phases", "jobs.json")


@pytest.fixture(scope="module")
def phases():
    with open(PHASES, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def jobs():
    with open(JOBS, encoding="utf-8") as fh:
        return json.load(fh)


def test_the_three_phases_and_their_hops(phases):
    assert list(phases) == ["LiF", "Li2O", "Li2CO3"]
    assert [len(p["hops"]) for p in phases.values()] == [1, 1, 3]
    lengths = [h["length"] for p in phases.values() for h in p["hops"]]
    assert lengths == pytest.approx([2.8874, 2.3269, 2.6639, 2.988, 3.0842], abs=1e-3)
    assert phases["Li2CO3"]["symbols"].count("Li") == 4
    for p in phases.values():
        assert p["supercell_width"] >= PF.MIN_WIDTH


def test_one_hop_for_every_orbit_of_the_space_group(phases):
    """Recomputed from the structures: the hops that the file lists are the distinct ones."""
    for name, p in phases.items():
        atoms = PF.atoms_of(p)
        hops = PF.distinct_hops(atoms)
        assert [h["length"] for h in hops] == [h["length"] for h in p["hops"]], name


def test_a_symmetric_cell_has_one_hop_in_each_direction_class():
    """A rock-salt cell has twelve nearest lithium neighbours; they are one orbit."""
    from ase import Atoms
    a = 4.0
    cell = np.array([[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]])
    lif = Atoms("LiF", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=cell, pbc=True)
    assert len(PF.distinct_hops(lif)) == 1


def test_the_end_states_have_a_vacancy_each_and_a_moved_atom(jobs):
    assert len(jobs) == 5
    for name, job in jobs.items():
        init, fin = PF.atoms_of(job["initial"]), PF.atoms_of(job["final"])
        assert len(init) == len(fin)
        assert init.get_chemical_symbols().count("Li") == fin.get_chemical_symbols().count("Li")
        from ase.geometry import find_mic
        _, d = find_mic(fin.positions - init.positions, init.cell, pbc=True)
        assert (d > 1e-6).sum() == 1, name                    # one atom moved
        assert d.max() == pytest.approx(job["hop"]["length"], abs=0.02), name
        assert job["charge"] == -1
        assert np.allclose(init.cell[:], fin.cell[:])


def test_a_supercell_has_the_vacancy_one_lithium_short(phases):
    p = phases["Li2O"]
    atoms = PF.atoms_of(p)
    sc, P, width = PF.supercell(atoms)
    n_li = sc.get_chemical_symbols().count("Li")
    init, fin, moving, n = PF.end_states(atoms, p["hops"][0], sc)
    assert n == len(sc)
    assert init.get_chemical_symbols().count("Li") == n_li - 1
    assert fin.get_chemical_symbols().count("Li") == n_li - 1


def test_the_hop_names_follow_the_jobs(phases, jobs):
    assert RF.hop_names(phases) == list(jobs)


def test_the_description_of_a_hop_does_not_change_when_the_crystal_turns(phases):
    """A rotation of the whole crystal and of its hop gives the same row."""
    from ase import Atoms
    from cmfqsar.localenv import local_features
    import run_nebdft as N
    from cmfqsar.hops import HopSet, Hop
    from cmfqsar.periodic import oxidation_states
    from run_hops import fieldset_for

    p = phases["LiF"]
    ox = oxidation_states(list(p["symbols"]))
    rows = []
    fs = None
    for angle in (0.0, 41.0):
        a = Atoms(symbols=p["symbols"], positions=np.asarray(p["positions"], float),
                  cell=np.asarray(p["cell"], float), pbc=True)
        a.rotate(angle, (1, 2, 3), rotate_cell=True)
        a.set_array("oxi_states", np.array([float(ox[s]) for s in p["symbols"]]))
        cell, pos = a.cell[:].copy(), a.get_positions()
        h = p["hops"][0]
        shift = np.asarray(h["offset"], int) @ cell
        hop = Hop(0, h["a"], h["b"], tuple(h["offset"]), start=pos[h["a"]].copy(),
                  vector=pos[h["b"]] + shift - pos[h["a"]], shift=shift, y=0.0)
        hs = HopSet([a], ["x"], [hop], "Li")
        if fs is None:
            from cmfqsar.periodic import inorganic_fieldset
            fs = inorganic_fieldset(["F", "Li"], charge_model="file")
        t = hs.targets()
        envs = hs.environments(hs.crystals(fs), rows=t.atom, rho=N.RHO, r_max=N.R_MAX)
        rows.append(local_features(envs))
    assert rows[0].shape == rows[1].shape
    assert np.allclose(rows[0], rows[1], rtol=1e-5, atol=1e-8)


def test_the_three_answers_of_the_gate():
    assert RF.answer([0.4, -1.2, 1.9, 0.8]) == "inside the domain"
    assert RF.answer([0.4, 3.5, 0.2]) == "outside the domain"
    assert RF.answer([2.5, 0.3, 0.2]) == "not decided"
    assert RF.answer([1.9, 1.9, 1.9, 1.9]) == "not decided"          # rms above 1.5
    assert RF.answer([]) == "no barrier"


def test_the_comparison_leaves_out_a_band_that_did_not_converge():
    pred = {"hops": ["a_0", "b_0", "c_0"],
            "arms": {"fields": {"predicted": [1.0, 0.5, 0.8], "sd": [0.2, 0.2, 0.2]}}}
    ok = {"initial": {"converged": True}, "final": {"converged": True}, "band": {"converged": True}}
    bad = {"initial": {"converged": True}, "final": {"converged": True}, "band": {"converged": False}}
    bars = {"a_0": dict(ok, barrier=1.2), "b_0": dict(bad, barrier=0.9)}
    out = RF.compare(pred, bars)
    assert out["used"] == ["a_0"]
    assert out["left_out"] == ["b_0", "c_0"]
    assert out["arms"]["fields"]["z"] == pytest.approx([1.0])
    assert out["arms"]["fields"]["mae"] == pytest.approx(0.2)


def test_the_folds_hold_out_whole_groups():
    groups = np.repeat(np.arange(30), 4)
    folds = RF.folds_of(groups, 10, np.random.default_rng(0))
    assert sorted(np.concatenate(folds)) == list(range(120))
    for f in folds:
        others = np.setdiff1d(np.arange(120), f)
        assert not set(groups[f]) & set(groups[others])
