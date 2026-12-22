"""The mean spherical approximation for a 1:1 electrolyte (cmfqsar/msa.py)."""
import os
import sys

import numpy as np
from dataclasses import replace

import pytest

from cmfqsar import msa as M

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))

T = 298.15
LB = M.bjerrum_length(18.5, T)
FREE = M.Ions(4.5e-10, 1.05e-9, 0.6e-9, 0.0, 0.0, LB, 1.0e-3)


def test_dilute_limits():
    """At high dilution the theory gives the limiting laws of Debye, Hueckel and Onsager."""
    c = 1e-4
    kappa, gamma = M.screening(c, LB, FREE.sigma)
    assert gamma == pytest.approx(kappa / 2.0, rel=1e-2)
    assert M.ln_gamma_charge(c, LB, FREE.sigma) == pytest.approx(-LB * kappa / 2.0, rel=1e-2)
    assert M.relaxation(c, LB, FREE.sigma) == pytest.approx(
        -LB * kappa * (2.0 - np.sqrt(2.0)) / 6.0, rel=1e-2)
    p = M.properties(c, T, FREE)
    assert p["transference"] == pytest.approx(0.3, abs=2e-3)
    assert p["diffusivity"] == pytest.approx(2 * 4.5e-10 * 1.05e-9 / 1.5e-9, rel=1e-2)
    assert p["thermodynamic_factor"] == pytest.approx(1.0, abs=5e-3)
    ideal = M.FARADAY ** 2 * c * 1.5e-9 / (M.GAS * T)
    assert p["conductivity"] == pytest.approx(ideal, rel=1e-2)


def test_conductivity_has_a_maximum_and_pairs_lower_it():
    thick = M.Ions(4.5e-10, 1.05e-9, 0.6e-9, 0.0, 0.8e-3, LB, 1.0e-3)
    k = [M.properties(c, T, thick)["conductivity"] for c in (200.0, 1000.0, 3000.0)]
    assert k[1] > k[0] and k[1] > k[2]
    paired = M.Ions(4.5e-10, 1.05e-9, 0.6e-9, 0.05, 0.8e-3, LB, 1.0e-3)
    a = M.properties(1000.0, T, paired)
    assert 0.0 < a["free_fraction"] < 1.0
    assert a["conductivity"] < k[1]


def test_all_pairs_diffuse_as_one_sphere():
    """With nearly all salt in pairs the thermodynamic factor is 1/2 and the salt diffuses as
    the pair."""
    paired = M.Ions(4.5e-10, 1.05e-9, 0.3e-9, 1e6, 0.0, LB, 1.0e-3)
    p = M.properties(1.0, T, paired)
    d_pair = (4.5e-10 ** -3 + 1.05e-9 ** -3) ** (-1.0 / 3.0)
    assert p["free_fraction"] < 0.01
    assert p["thermodynamic_factor"] == pytest.approx(0.5, abs=0.02)
    assert p["diffusivity"] == pytest.approx(d_pair, rel=0.05)


def test_a_thinner_solvent_scales_conductivity_and_diffusion():
    base = M.Ions(4.5e-10, 1.05e-9, 0.6e-9, 0.002, 0.5e-3, LB, 1.0e-3)
    a, b = M.properties(1000.0, T, base), M.properties(1000.0, T, base.scaled(2.0))
    assert b["conductivity"] == pytest.approx(2.0 * a["conductivity"], rel=1e-9)
    assert b["diffusivity"] == pytest.approx(2.0 * a["diffusivity"], rel=1e-9)
    assert b["transference"] == pytest.approx(a["transference"], abs=1e-12)


def test_fit_reproduces_values_made_by_the_theory():
    truth = M.Ions(3.6e-10, 9.0e-10, 0.55e-9, 0.003, 0.6e-3, LB, 1.2e-3)
    cs = [250.0 * i for i in range(1, 9)]
    measured = {name: {c: M.properties(c, T, truth)[name] for c in cs}
                for name in ("conductivity", "diffusivity", "transference",
                             "thermodynamic_factor")}
    cost, found = M.fit(T, measured, starts=4, seed=1)[0]
    assert cost < 1e-3
    for c in (500.0, 1500.0):
        a, b = M.properties(c, T, found), M.properties(c, T, truth)
        assert a["diffusivity"] == pytest.approx(b["diffusivity"], rel=0.03)
        assert a["conductivity"] == pytest.approx(b["conductivity"], rel=0.03)


def test_transfer_fits_only_the_named_quantities():
    R = pytest.importorskip("run_msa_transport")
    source = M.Ions(3.6e-10, 9.0e-10, 0.55e-9, 0.003, 0.6e-3, LB, 1.2e-3)
    target = M.Ions(7.2e-10, 1.8e-9, 0.55e-9, 0.003, 0.9e-3, LB, 0.6e-3)
    kappa = {c: M.properties(c, T, target)["conductivity"] for c in (250.0, 1000.0, 2000.0)}
    cost, got = R.transfer(source, T, kappa, with_association=False)
    assert cost < 1e-6
    assert got.sigma == source.sigma and got.association == source.association
    assert got.viscosity_b == pytest.approx(0.9e-3, rel=0.02)
    assert got.d_cation == pytest.approx(7.2e-10, rel=0.02)
    assert R.factor([0.8, 1.1]) == pytest.approx(1.25)
    assert not R.inside([0.5, 1.0], R.ROOM_LIMITS)


def test_ions_are_placed_in_a_solvent_with_set_values():
    R = pytest.importorskip("run_msa_solvent")
    for which in "AB":                      # the line passes near the four measured points
        for kelvin, value in zip(R.VISCOSITY_AT, R.VISCOSITY[which]):
            assert R.viscosity(which, kelvin) == pytest.approx(value, rel=0.02)
    assert R.viscosity("A", 263.15) > R.viscosity("A", 283.15)
    source = M.Ions(3.6e-10, 9.0e-10, 0.55e-9, 0.003, 0.6e-3, LB, 1.2e-3)
    target = replace(source.scaled(2.0), bjerrum=0.8 * LB, viscosity_b=0.9e-3)
    kappa = {c: M.properties(c, T, target)["conductivity"] for c in (250.0, 1000.0, 2000.0)}
    cost, got = R.transfer(source, 0.8 * LB, 0.6e-3, T, kappa, with_association=False)
    assert cost < 1e-6
    assert got.bjerrum == 0.8 * LB and got.eta0 == pytest.approx(0.6e-3)
    assert got.d_cation == pytest.approx(7.2e-10) and got.sigma == source.sigma
    assert got.viscosity_b == pytest.approx(0.9e-3, rel=0.02)
