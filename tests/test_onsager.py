"""Tests for benchmarks/run_onsager.py: the transference number from collective displacements.

Three exact cases fix the definition. Independent ions give the self-diffusion ratio. Ions that
move as pairs carry no current, so the number is undefined. And a motion that is common to every
molecule changes nothing, because the coordinates are taken relative to the solvent.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "benchmarks"))

import run_onsager as ON                                                     # noqa: E402

FRAMES = 3000
DT = 1.0


def _walks(n, sigma, rng):
    return np.cumsum(rng.normal(0.0, sigma, (FRAMES, n, 3)), axis=1 * 0)


def _box(dp=1.0, dm=3.0, n_ion=150, n_solvent=60, pairs=False, seed=3):
    """Cations and anions that walk independently (or as pairs) among solvent molecules that
    stay where they are. Variance of one step is 2 D dt per axis."""
    rng = np.random.default_rng(seed)
    cat = _walks(n_ion, np.sqrt(2 * dp * DT), rng)
    ani = cat.copy() if pairs else _walks(n_ion, np.sqrt(2 * dm * DT), rng)
    solv = np.zeros((FRAMES, n_solvent, 3)) + rng.uniform(0, 50, (1, n_solvent, 3))
    centres = np.concatenate([cat, ani, solv], axis=1)
    names = ["LI"] * n_ion + ["ANI"] * n_ion + ["S"] * n_solvent
    masses = np.concatenate([np.full(n_ion, 7.0), np.full(n_ion, 145.0),
                             np.full(n_solvent, 90.0)])
    return centres, names, masses


def test_independent_ions_give_the_self_diffusion_ratio():
    """One box gives one sample of a collective displacement, so a single box is noisy whatever
    the number of ions; the mean over many boxes is the ratio of the self-diffusion coefficients."""
    values = []
    for seed in range(24):
        centres, names, masses = _box(dp=1.0, dm=3.0, n_ion=20, seed=seed)
        y_c, y_a, n_c, n_a = ON.collective_trajectories(centres, names, masses, "LI", "ANI")
        res = ON.transference(y_c, y_a, DT, window=(50.0, 300.0))
        assert n_c == n_a == 20
        values.append(res["t"])
    assert np.nanmean(values) == pytest.approx(1.0 / 4.0, abs=0.04)
    assert np.nanstd(values) > 0.02, "a single box is not precise: that is why the pilot looks"


def test_ions_that_move_as_pairs_carry_no_current():
    centres, names, masses = _box(pairs=True)
    y_c, y_a, _, _ = ON.collective_trajectories(centres, names, masses, "LI", "ANI")
    res = ON.transference(y_c, y_a, DT, window=(50.0, 300.0))
    assert res["L_charge"] < 1e-6 * res["L_pp"] or np.isnan(res["t"])


def test_a_motion_common_to_every_molecule_changes_nothing():
    centres, names, masses = _box(n_ion=40)
    rng = np.random.default_rng(11)
    drift = np.cumsum(rng.normal(0, 2.0, (FRAMES, 1, 3)), axis=0)
    a = ON.collective_trajectories(centres, names, masses, "LI", "ANI")
    b = ON.collective_trajectories(centres + drift, names, masses, "LI", "ANI")
    assert np.allclose(a[0], b[0], atol=1e-6) and np.allclose(a[1], b[1], atol=1e-6)


def test_the_solvent_is_the_frame():
    """A solvent that moves while the ions stay put shows up as an opposite motion of both ions
    relative to it, in the same direction for both, so it carries no current."""
    rng = np.random.default_rng(5)
    n_ion, n_solv = 30, 30
    solv_walk = np.cumsum(rng.normal(0.0, 1.0, (FRAMES, 1, 3)), axis=0)
    solv = np.zeros((FRAMES, n_solv, 3)) + solv_walk
    ions = np.zeros((FRAMES, 2 * n_ion, 3))
    centres = np.concatenate([ions, solv], axis=1)
    names = ["LI"] * n_ion + ["ANI"] * n_ion + ["S"] * n_solv
    y_c, y_a, _, _ = ON.collective_trajectories(centres, names, np.ones(60 + 0), "LI", "ANI") \
        if False else ON.collective_trajectories(centres, names, np.ones(len(names)), "LI",
                                                 "ANI")
    assert np.allclose(y_c, y_a)                      # the same shift, so no charge moves
    assert np.allclose(y_c, -n_ion * solv_walk[:, 0, :])


def test_a_run_without_ions_or_solvent_is_refused():
    centres = np.zeros((10, 3, 3))
    with pytest.raises(ON.T.TransportError):
        ON.collective_trajectories(centres, ["S", "S", "S"], np.ones(3), "LI", "ANI")
    with pytest.raises(ON.T.TransportError):
        ON.collective_trajectories(centres, ["LI", "ANI", "LI"], np.ones(3), "LI", "ANI")


def test_the_scatter_of_one_start_is_the_root_mean_square_difference_over_root_two():
    names = [n for v in ON.RD.CONCENTRATION_RUNS.values() for n in v]
    series = {}
    for i, n in enumerate(names):
        series[n] = {"t": 0.30 + (0.1 if i % 2 else 0.0)}
    sc = ON.start_scatter(series)
    assert sc["pairs"] == 6
    assert sc["scatter"] == pytest.approx(0.1 / np.sqrt(2.0))


def test_the_pilot_reads_a_usable_scatter_of_a_twentieth():
    assert ON.USABLE_SCATTER == 0.05 and ON.BLOCKS == 5


# ------------------------------------------------------------- the boxes of 30 ns (item BT10)


def _long_boxes(t, se=0.02, measured=None, own=None, pair_shift=0.0):
    """The boxes of 30 ns with the numbers `t` (one per concentration), and the 20 ns boxes at the
    two concentrations that have them, shifted by `pair_shift`."""
    import run_diffusion as RD
    measured = measured if measured is not None else [0.37, 0.30, 0.20, 0.15, 0.13, 0.11]
    own = own if own is not None else [0.42] * 6
    boxes = {}
    for key, tt, m, s in zip(RD.CONCENTRATIONS, t, measured, own):
        boxes[RD.TRANSFERENCE_RUNS[key]] = {"t": tt, "se": se, "measured_t": m, "t_self": s,
                                            "run": RD.TRANSFERENCE_RUNS[key], "molarity": 1.0}
    for key, name in RD.LONG_RUNS.items():
        base = boxes[RD.TRANSFERENCE_RUNS[key]]
        boxes[name] = dict(base, t=base["t"] + pair_shift, run=name)
    return boxes


def test_the_six_long_boxes_are_the_series_for_30_ns_with_the_second_start():
    import run_diffusion as RD
    assert len(RD.TRANSFERENCE_NAMES) == 6 and len(set(RD.TRANSFERENCE_NAMES)) == 6
    for key, name in RD.TRANSFERENCE_RUNS.items():
        run, base = RD.RUNS[name], RD.RUNS[f"conc_{key}"]
        assert run["molality"] == base["molality"]
        changed = {k for k in run["settings"] if run["settings"][k] != base["settings"].get(k)}
        assert changed == {"seed", "production_ps", "sample_ps"}
        assert run["settings"]["seed"] == 2 and run["settings"]["production_ps"] == 30000.0
        assert RD.run_dir(name, "x") != RD.run_dir(f"conc_{key}_seed2", "x")
    # the two boxes of 20 ns are at the two concentrations that get a second long start
    assert set(RD.LONG_RUNS) <= set(RD.TRANSFERENCE_RUNS)


def test_the_rule_for_the_long_boxes_has_the_constants_that_were_fixed_first():
    assert (ON.LONG_BLOCK_ERROR, ON.LONG_START_SCATTER) == (0.05, 0.05)
    assert (ON.LEVEL_SHIFT, ON.LEVEL_RANK) == (0.13, 0.83)


def test_precise_numbers_on_the_measured_level_are_outcome_a():
    measured = [0.37, 0.30, 0.20, 0.15, 0.13, 0.11]
    t = [m + 0.02 for m in measured]
    r = ON.long_reading(_long_boxes(t, measured=measured, pair_shift=0.03))
    assert r["outcome"] == "a" and r["precise"] and r["level"]


def test_precise_numbers_that_do_not_fall_with_the_concentration_are_outcome_b():
    r = ON.long_reading(_long_boxes([0.37, 0.36, 0.37, 0.35, 0.36, 0.37]))
    assert r["precise"] and not r["level"] and r["outcome"] == "b"


def test_numbers_with_a_large_error_or_scatter_are_outcome_c_even_on_the_level():
    measured = [0.37, 0.30, 0.20, 0.15, 0.13, 0.11]
    big_error = ON.long_reading(_long_boxes(measured, se=0.08, measured=measured))
    assert big_error["outcome"] == "c"
    scattered = ON.long_reading(_long_boxes(measured, measured=measured, pair_shift=0.2))
    assert scattered["outcome"] == "c" and scattered["scatter"] > ON.LONG_START_SCATTER


def test_the_reading_waits_for_all_six_boxes_and_two_pairs():
    import run_diffusion as RD
    boxes = _long_boxes([0.3] * 6)
    del boxes[RD.TRANSFERENCE_NAMES[0]]
    assert ON.long_reading(boxes)["outcome"] == "incomplete"
    boxes = _long_boxes([0.3] * 6)
    del boxes[list(RD.LONG_RUNS.values())[0]]
    assert ON.long_reading(boxes)["outcome"] == "incomplete"
