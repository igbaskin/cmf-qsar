"""The diffusion coefficient from a conductivity and the ratio of another electrolyte (item BT9)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
import run_measured_route as R  # noqa: E402


def kappa(c, T):
    return 1e-3 * c


def other():
    return {"kappa": lambda c, T: 2e-3 * c, "D": lambda c, T: 3e-10 * (1 + c / 1000.0) * T / 300.0}


def test_same_concentration_and_temperature_is_a_scaling_by_the_conductivities():
    f = R.predicted("cT", kappa, other())
    assert f(1500.0, 280.0) == pytest.approx(other()["D"](1500.0, 280.0) * 0.5)


def test_ideal_solution_is_the_nernst_einstein_value():
    f = R.predicted("ne", kappa, other())
    expected = 0.42 * kappa(1000.0, 298.15) * R.GAS * 298.15 / (R.FARADAY ** 2 * 1000.0)
    assert f(1000.0, 298.15) == pytest.approx(expected)


def test_one_number_is_read_at_one_mole_per_litre_and_room_temperature():
    f, g = R.predicted("const", kappa, other()), R.predicted("cT", kappa, other())
    assert f(1000.0, R.ROOM) == pytest.approx(g(1000.0, R.ROOM))
    assert f(2000.0, R.ROOM) != pytest.approx(g(2000.0, R.ROOM))


def test_tolerated_needs_every_point_inside():
    assert R.inside([0.7, 1.5], R.ROOM_LIMITS)
    assert not R.inside([0.7, 1.7], R.ROOM_LIMITS)
