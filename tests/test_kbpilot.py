"""Tests for benchmarks/run_kbpilot.py: the thermodynamic factor from number fluctuations.

Two exact limits fix the definition. Independent ions give a factor of 1, whatever the solvent.
Ions that sit in pairs, each cation with one anion, give 1/2, because the pairs are then the
neutral species.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "benchmarks"))

import run_kbpilot as KB                                                      # noqa: E402

SIDE = 50.0


def _box(frames=400, pairs=False, n_ion=60, solvents=(300, 200), seed=1):
    rng = np.random.default_rng(seed)
    names = ["LI"] * n_ion + ["ANI"] * n_ion
    for i, n in enumerate(solvents):
        names += [f"S{i}"] * n
    out = np.empty((frames, len(names), 3))
    for f in range(frames):
        x = rng.uniform(0.0, SIDE, (len(names), 3))
        if pairs:
            x[n_ion:2 * n_ion] = np.mod(x[:n_ion] + rng.normal(0.0, 0.05, (n_ion, 3)), SIDE)
        out[f] = x
    return out, names


def _gamma(centres, names, share=0.25):
    species, order = KB.species_of(names)
    counts = KB.cube_counts(centres, species, len(order), SIDE, share, origins=60, stride=1)
    return KB.block_error(counts, (share * SIDE) ** 3)


def test_independent_ions_give_a_factor_of_one():
    centres, names = _box()
    res = _gamma(centres, names)
    assert res["gamma"] == pytest.approx(1.0, abs=0.12)


def test_ions_in_pairs_give_a_factor_of_one_half():
    centres, names = _box(pairs=True)
    res = _gamma(centres, names)
    assert res["gamma"] == pytest.approx(0.5, abs=0.08)


def test_the_species_are_the_cation_the_anion_and_the_sorted_solvents():
    species, order = KB.species_of(["EMC", "LI", "ANI", "EC", "EC"])
    assert order == ["LI", "ANI", "EC", "EMC"]
    assert species.tolist() == [3, 0, 1, 2, 2]


def test_a_cube_counts_every_molecule_once_and_wraps_around_the_box():
    centres = np.array([[[1.0, 1.0, 1.0], [49.0, 1.0, 1.0], [25.0, 25.0, 25.0]]])
    species = np.array([0, 0, 1])
    counts = KB.cube_counts(centres, species, 2, SIDE, 0.5, origins=500, stride=1)
    assert counts.shape == (1, 500, 2)
    assert counts.sum(axis=2).max() <= 3
    # the mean count in a cube that is an eighth of the box is an eighth of the molecules
    assert counts[0, :, 0].mean() == pytest.approx(2 / 8, abs=0.06)


def test_the_loader_wraps_the_unwrapped_centres(tmp_path):
    path = str(tmp_path / "centres.npz")
    c = np.array([[[-3.0, 120.0, 55.0]]])
    np.savez(path, centres=c, names=np.array(["LI"]), side=SIDE)
    centres, names, side = KB.load_box(path)
    assert side == SIDE and names == ["LI"]
    assert centres[0, 0] == pytest.approx([47.0, 20.0, 5.0])


# ---------------------------------------------------------------- the closed box, corrected


def _closed(centres, names):
    return KB.closed_box_factors(centres, names, SIDE, blocks=4)


def _pair_box(frames=300, n_ion=100, solvents=(300, 200), seed=2, separation=3.0):
    """Ions in pairs at a fixed distance, solvent at random."""
    rng = np.random.default_rng(seed)
    names = ["LI"] * n_ion + ["ANI"] * n_ion
    for i, n in enumerate(solvents):
        names += [f"S{i}"] * n
    out = np.empty((frames, len(names), 3))
    for f in range(frames):
        x = rng.uniform(0.0, SIDE, (len(names), 3))
        v = rng.normal(size=(n_ion, 3))
        v *= separation / np.linalg.norm(v, axis=1, keepdims=True)
        x[n_ion:2 * n_ion] = np.mod(x[:n_ion] + v, SIDE)
        out[f] = x
    return out, names


def test_the_open_matrix_is_recovered_from_a_known_law():
    b_inf = np.array([[0.30, -0.02], [-0.02, 0.50]])
    c = np.array([[0.4, 0.1], [0.1, -0.2]])
    shares = (0.2, 0.25, 0.3, 0.35)
    mats = [(1 - s ** 3) * b_inf + c / (s * SIDE) for s in shares]
    got = KB.open_matrix(shares, mats, SIDE)
    assert got == pytest.approx(b_inf, abs=1e-12)


def test_the_factor_from_a_matrix_equals_the_factor_from_counts():
    rng = np.random.default_rng(4)
    counts = rng.poisson([3.0, 3.0, 20.0, 12.0], size=(5000, 4)).astype(float)
    volume = 1000.0
    z = np.column_stack([0.5 * (counts[:, 0] + counts[:, 1]), counts[:, 2:]])
    got = KB.thermodynamic_factor_from_matrix(
        np.cov(z, rowvar=False, bias=True) / volume, z.mean(axis=0) / volume)
    assert got == pytest.approx(KB.thermodynamic_factor(counts, volume), rel=1e-9)


def test_points_at_random_in_a_closed_box_give_one_after_the_correction():
    # the rule: within 5 % of 1
    centres, names = _box(frames=300, n_ion=100, seed=5)
    res = _closed(centres, names)
    assert res["A"]["gamma"] == pytest.approx(1.0, rel=0.05)
    assert res["B"]["gamma"] == pytest.approx(1.0, rel=0.05)


def test_ions_in_pairs_come_closer_to_one_half_after_the_correction():
    # the rule asks for less (closer than the cube of 1/4, or equal to it within the scatter).
    # With enough frames the corrected value is stricter than that: it is within 0.06 of 1/2,
    # and the uncorrected cube of 1/4 is about 0.1 above it.
    centres, names = _pair_box(frames=1500, n_ion=150)
    res = _closed(centres, names)
    plain = _gamma(centres, names, share=0.25)
    assert abs(res["A"]["gamma"] - 0.5) < abs(plain["gamma"] - 0.5)
    assert res["A"]["gamma"] == pytest.approx(0.5, abs=0.06)
    assert res["B"]["gamma"] == pytest.approx(0.5, abs=0.06)


def _fake_boxes(a_factor, b_over_a=1.0, spread=1.0):
    """Boxes of the series whose corrected factor is `a_factor` times the measured one. The
    second start of every concentration differs by the factor `spread`."""
    import run_diffusion as RD
    measured = {"c0p1": 0.54, "c0p5": 1.35, "c1p1": 2.37, "c1p5": 2.92, "c2p0": 3.81,
                "c3p0": 6.74}
    molarity = {"c0p1": 0.1, "c0p5": 0.49, "c1p1": 1.13, "c1p5": 1.48, "c2p0": 1.98,
                "c3p0": 2.97}
    boxes = {}
    for key, names in RD.CONCENTRATION_RUNS.items():
        for k, name in enumerate(names):
            g = measured[key] * a_factor * (spread if k else 1.0)
            boxes[name] = {"molarity": molarity[key], "measured_factor": measured[key],
                           "A": {"gamma": g, "se": 0.1}, "B": {"gamma": g * b_over_a,
                                                               "se": 0.1}}
    return boxes


def test_the_reading_has_three_outcomes():
    # level reached and windows agree: outcome (a)
    assert KB.closed_reading(_fake_boxes(1.1))["outcome"] == "a"
    # level far too low and windows agree: outcome (b)
    assert KB.closed_reading(_fake_boxes(0.4))["outcome"] == "b"
    # the windows disagree: outcome (c), whatever the level
    assert KB.closed_reading(_fake_boxes(1.1, b_over_a=1.6))["outcome"] == "c"
    # the two starts scatter by more than 0.25 in the logarithm: outcome (c)
    assert KB.closed_reading(_fake_boxes(1.1, spread=2.0))["outcome"] == "c"
    assert KB.closed_reading({}) == {}


def test_the_level_is_judged_from_1_mol_per_litre_and_by_concentration():
    res = KB.closed_reading(_fake_boxes(0.8))
    assert sorted(v["molarity"] for v in res["ratios"].values()) == pytest.approx(
        [1.13, 1.48, 1.98, 2.97])
    assert res["level"] == pytest.approx(0.8)
