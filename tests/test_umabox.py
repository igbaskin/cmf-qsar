"""The arithmetic of the small UMA box (benchmarks/run_umabox.py); no simulation is run."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
import run_umabox as R                                                      # noqa: E402


def test_contact_counts_use_the_nearest_image():
    numbers = np.array([3, 15, 8, 8])
    side = 20.0
    frame = np.array([[0.5, 0.0, 0.0],        # Li
                      [19.0, 0.0, 0.0],       # P: 1.5 from Li through the wall
                      [2.5, 0.0, 0.0],        # O: 2.0 from Li
                      [10.0, 0.0, 0.0]])      # O: far
    n_pair, n_o = R.contact_counts(frame[None], numbers, side)
    assert n_pair.tolist() == [1] and n_o.tolist() == [1]


def test_slopes_recover_a_known_dependence():
    rng = np.random.default_rng(0)
    n_pair = rng.integers(0, 6, 4000)
    n_o = 32 - n_pair + rng.integers(-1, 2, 4000)
    delta = np.vstack([5.0 + 0.3 * n_pair - 0.1 * n_o + rng.normal(0, 0.5, 4000),
                       1.0 - 0.2 * n_pair + rng.normal(0, 0.5, 4000)])
    b, c = R.slopes(delta, n_pair, n_o)
    assert abs(b[0] - 0.3) < 0.03 and abs(c[0] + 0.1) < 0.03
    assert abs(b[1] + 0.2) < 0.03 and abs(c[1]) < 0.03


def test_crossing_interpolates_and_reports_no_sign_change():
    assert abs(R.crossing([0.5, 0.6, 0.7], [-0.2, -0.1, 0.1]) - 0.65) < 1e-12
    assert np.isnan(R.crossing([0.5, 0.6, 0.7], [0.1, 0.2, 0.3]))


def test_first_peak_finds_the_shell_distance():
    numbers = np.array([3, 8, 8, 8])
    frame = np.array([[0.0, 0.0, 0.0], [2.01, 0.0, 0.0], [0.0, 2.01, 0.0], [0.0, 0.0, 2.9]])
    assert abs(R.first_peak(frame[None], numbers, 30.0) - 2.01) < 0.02
