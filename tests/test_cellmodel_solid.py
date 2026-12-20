"""The solid-state cell of ``cmfqsar.cellmodel`` and the benchmark
``benchmarks/run_cellmodel_solid.py`` (plan item MS9 with a solid electrolyte).

No test needs a download. The tests that run a cell model are skipped when PyBaMM is not
installed, and the test of the stored table is skipped when the benchmark has not been run.
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import run_cellmodel as RC  # noqa: E402
import run_cellmodel_solid as S  # noqa: E402
from cmfqsar import cellmodel as CM  # noqa: E402


# --------------------------------------------------------------------------- #
# The cell itself
# --------------------------------------------------------------------------- #
def test_the_solid_electrolyte_is_a_single_ion_conductor_in_a_dense_layer():
    pytest.importorskip("pybamm")
    p = CM.solid_state_parameters(0.2)
    assert p["Cation transference number"] == 1.0
    assert p["Electrolyte conductivity [S.m-1]"] == 0.2
    assert p["Separator porosity"] == 1.0
    assert p["Separator thickness [m]"] == CM.SOLID_SEPARATOR_THICKNESS
    for name in CM.SOLID_METAL_ENTRIES:
        assert name in p
    # the positive electrode is the published one, with its pores as the solid electrolyte
    published = CM.published_parameters()
    for name in ("Positive electrode porosity", "Positive electrode thickness [m]",
                 "Positive particle diffusivity [m2.s-1]"):
        assert p[name] == published[name]


def test_the_design_of_the_layers_can_be_changed_and_wrong_values_are_refused():
    pytest.importorskip("pybamm")
    p = CM.solid_state_parameters(0.2, separator_thickness=1e-4, separator_fraction=0.9,
                                  electrolyte_fraction=0.3)
    assert p["Separator thickness [m]"] == 1e-4 and p["Separator porosity"] == 0.9
    assert p["Positive electrode porosity"] == 0.3
    with pytest.raises(ValueError, match="above zero"):
        CM.solid_state_parameters(0.0)
    with pytest.raises(ValueError, match="at most 1"):
        CM.solid_state_parameters(0.2, separator_fraction=1.2)
    with pytest.raises(ValueError, match="can fill at most"):
        CM.solid_state_parameters(0.2, electrolyte_fraction=0.9)
    with pytest.raises(ValueError, match="either a parameter set or the conductivity"):
        CM.run_solid_cell()


def test_the_lithium_concentration_stays_uniform_and_salt_diffusion_changes_nothing():
    pytest.importorskip("pybamm")
    p = CM.solid_state_parameters(0.1)
    base = CM.run_solid_cell(rate=2.0, parameters=p)
    assert base.ok and base.at_cutoff and base.started
    lo, hi = base.concentration
    assert (hi - lo) / hi < S.NULL_TOLERANCE
    name = "Electrolyte diffusivity [m2.s-1]"
    faster = CM.run_solid_cell({name: lambda *a, _f=p[name]: 10.0 * _f(*a)}, rate=2.0,
                               parameters=p)
    assert abs(faster.final - base.final) < S.NULL_TOLERANCE
    # the same cell with a transference number below 1 does respond to it: the audit can fail
    liquid = CM.run_solid_cell({"Cation transference number": 0.3}, rate=2.0, parameters=p)
    lo, hi = liquid.concentration
    assert (hi - lo) / hi > 0.01


def test_a_voltage_curve_shifted_by_a_volt_or_more_is_not_run():
    pytest.importorskip("pybamm")
    from cmfqsar.interfaces import CellParameter
    p = CM.solid_state_parameters(1.2)
    assert 0.25 < CM.lithium_at_full_charge(p) < 0.35
    shift = CellParameter(name="Positive electrode OCP [V]", value=0.0, kind="shift")
    # shifted up: the electrode is full at the upper voltage limit, nothing to discharge
    up = CM.run_solid_cell({shift.name: shift.apply(p[shift.name], 1.5622)}, parameters=p)
    assert not up.ok and not up.started and "full of lithium" in up.message
    assert S.capacity_of(up) == (0.0, "no discharge")
    # shifted far down: less than no lithium, which the cell model refuses
    down = CM.run_solid_cell({shift.name: shift.apply(p[shift.name], -2.0)}, parameters=p)
    assert not down.ok and down.started and down.message.startswith("refused")
    assert S.capacity_of(down)[1] == "refused"
    with pytest.raises(KeyError, match="no entry called"):
        CM.run_solid_cell({"No such entry": 1.0}, parameters=p)


def test_the_interface_resistances_are_entries_of_the_set_and_zero_by_default():
    pytest.importorskip("pybamm")
    p = CM.solid_state_parameters(0.2)
    assert p[CM.SOLID_METAL_RESISTANCE] == 0.0 and p[CM.SOLID_PARTICLE_RESISTANCE] == 0.0
    q, options = CM._with_interfaces(p)
    assert options == CM.SOLID_OPTIONS                       # the cell model is left as it is
    p = CM.solid_state_parameters(0.2, metal_resistance=10 * CM.OHM_CM2,
                                  particle_resistance=100 * CM.OHM_CM2)
    q, options = CM._with_interfaces(p)
    area = p["Electrode width [m]"] * p["Electrode height [m]"]
    assert q["Contact resistance [Ohm]"] == pytest.approx(1e-3 / area)
    assert q["SEI resistivity [Ohm.m]"] * q["Initial SEI thickness [m]"] == pytest.approx(1e-2)
    assert options["contact resistance"] == "true"
    assert options["SEI"] == ("none", "constant")
    assert options["working electrode"] == "positive"
    assert p["Contact resistance [Ohm]"] == 0                # the set given is not changed
    with pytest.raises(ValueError, match="zero or above"):
        CM.solid_state_parameters(0.2, metal_resistance=-1.0)
    # the particle surface per cell area: 3 * 0.665 / 5.22e-6 m * 75.6e-6 m
    assert CM.particle_area_ratio(p) == pytest.approx(28.893, abs=1e-3)


def test_a_resistance_at_the_lithium_metal_lowers_the_voltage_by_ohms_law():
    pytest.importorskip("pybamm")
    p = CM.solid_state_parameters(1.2)
    base = CM.run_solid_cell(parameters=p)
    assert base.energy == pytest.approx(base.final * base.mean_voltage)
    assert 3.5 < base.mean_voltage < 3.8
    current = p["Nominal cell capacity [A.h]"] / (p["Electrode width [m]"]
                                                  * p["Electrode height [m]"])
    run = CM.run_solid_cell({CM.SOLID_METAL_RESISTANCE: 10 * CM.OHM_CM2}, parameters=p)
    assert run.ok and run.final == pytest.approx(base.final, abs=1e-3)
    assert base.mean_voltage - run.mean_voltage == pytest.approx(current * 1e-3, abs=1e-3)
    assert run.energy < base.energy
    # a resistance through the set itself is the same cell as one through the overrides
    same = CM.run_solid_cell(parameters=CM.solid_state_parameters(
        1.2, metal_resistance=10 * CM.OHM_CM2))
    assert same.energy == pytest.approx(run.energy, rel=1e-9)
    # a very large resistance: the voltage is below its limit at once
    dead = CM.run_solid_cell({CM.SOLID_METAL_RESISTANCE: 1000 * CM.OHM_CM2}, parameters=p)
    assert not dead.started and S.discharge_of(dead)["energy"] == 0.0


def test_a_resistance_at_the_particles_acts_through_the_particle_surface():
    pytest.importorskip("pybamm")
    p = CM.solid_state_parameters(1.2)
    base = CM.run_solid_cell(parameters=p)
    current = p["Nominal cell capacity [A.h]"] / (p["Electrode width [m]"]
                                                  * p["Electrode height [m]"])
    run = CM.run_solid_cell({CM.SOLID_PARTICLE_RESISTANCE: 100 * CM.OHM_CM2}, parameters=p)
    fall = base.mean_voltage - run.mean_voltage
    assert fall == pytest.approx(current * 1e-2 / CM.particle_area_ratio(p), rel=0.1)
    # the same resistance at the lithium metal costs about 29 times more voltage
    metal = CM.run_solid_cell({CM.SOLID_METAL_RESISTANCE: 100 * CM.OHM_CM2}, parameters=p)
    assert 20.0 < (base.mean_voltage - metal.mean_voltage) / fall < 40.0
    # both together: the falls add
    both = CM.run_solid_cell({CM.SOLID_PARTICLE_RESISTANCE: 100 * CM.OHM_CM2,
                              CM.SOLID_METAL_RESISTANCE: 10 * CM.OHM_CM2}, parameters=p)
    assert base.mean_voltage - both.mean_voltage == pytest.approx(
        fall + current * 1e-3, abs=2e-3)


def test_the_growth_law_and_its_inverse():
    # the parabolic law: four times the time, twice the growth
    assert CM.grown_resistance(2.0, 3.0, 0.0) == 2.0
    assert CM.grown_resistance(2.0, 3.0, 4.0) == pytest.approx(8.0)
    assert CM.grown_resistance(2.0, 3.0, 16.0) == pytest.approx(14.0)
    assert CM.grown_resistance(0.0, 3.0, 4.0, exponent=1.0) == pytest.approx(12.0)   # linear
    assert np.allclose(CM.grown_resistance(0.0, 1.0, [1.0, 9.0]), [1.0, 3.0])
    assert CM.hours_to_resistance(14.0, 2.0, 3.0) == pytest.approx(16.0)
    assert CM.hours_to_resistance(1.0, 2.0, 3.0) == 0.0             # there from the start
    assert CM.hours_to_resistance(5.0, 2.0, 0.0) == float("inf")    # it does not grow
    for bad in (dict(start=-1.0, constant=1.0, hours=1.0), dict(start=0.0, constant=-1.0, hours=1.0),
                dict(start=0.0, constant=1.0, hours=-1.0),
                dict(start=0.0, constant=1.0, hours=1.0, exponent=0.0)):
        with pytest.raises(ValueError):
            CM.grown_resistance(**bad)
    assert CM.cycle_hours(1.0) == 2.0 and CM.cycle_hours(2.0) == 1.0
    # cycle n starts after n - 1 cycles. The resistance reaches 10 after 100 hours, which is
    # the start of cycle 51 at two hours per cycle: cycle 50 is the last one below it
    assert CM.cycles_to_resistance(10.0, 0.0, 1.0, rate=1.0) == 50
    assert CM.grown_resistance(0.0, 1.0, 49 * 2.0) < 10.0 <= CM.grown_resistance(0.0, 1.0, 50 * 2.0)
    assert CM.cycles_to_resistance(10.0, 0.0, 1.0, rate=2.0) == 100
    assert CM.cycles_to_resistance(10.5, 0.0, 1.0, rate=1.0) == 56      # 110.25 hours
    assert CM.cycles_to_resistance(10.0, 12.0, 1.0) == 0.0
    assert CM.cycles_to_resistance(10.0, 0.0, 0.0) == float("inf")


def test_a_cell_whose_interface_grows_loses_voltage_with_the_root_of_the_time():
    pytest.importorskip("pybamm")
    p = CM.solid_state_parameters(1.2, metal_resistance=5 * CM.OHM_CM2)
    c = CM.cycle_solid_cell(p, [1, 101, 401], metal_growth=1 * CM.OHM_CM2)
    assert list(c.hours) == [0.0, 200.0, 800.0]
    assert np.allclose(c.metal_resistance / CM.OHM_CM2, [5.0, 5.0 + 200 ** 0.5, 5.0 + 800 ** 0.5])
    assert np.allclose(c.particle_resistance, 0.0)
    assert c.ended == ["voltage limit"] * 3
    assert (c.voltage[0] - c.voltage[2]) / (c.voltage[0] - c.voltage[1]) == pytest.approx(2.0,
                                                                                         abs=0.01)
    assert c.energy[0] > c.energy[1] > c.energy[2]
    assert c.retention()[0] == 1.0 and 0.9 < c.retention()[2] < 1.0
    assert np.allclose(c.retention("capacity"), 1.0, atol=1e-3)
    # the first cycle is the cell of the parameter set
    assert c.energy[0] == pytest.approx(CM.run_solid_cell(parameters=p).energy, rel=1e-9)
    # without growth every cycle is that cell
    still = CM.cycle_solid_cell(p, [1, 500])
    assert still.energy[0] == still.energy[1]
    # an interface that has grown very far gives no discharge
    dead = CM.cycle_solid_cell(p, [1, 1000], metal_growth=30 * CM.OHM_CM2)
    assert dead.ended[1] == "no discharge" and dead.energy[1] == 0.0
    assert dead.retention()[1] == 0.0
    with pytest.raises(ValueError, match="from 1"):
        CM.cycle_solid_cell(p, [0, 1])


def test_the_lithium_in_the_layers_and_in_the_metal_of_the_charged_cell():
    pytest.importorskip("pybamm")
    p = CM.solid_state_parameters(0.2)
    area = p["Electrode width [m]"] * p["Electrode height [m]"]
    # 100 ohm cm2 at 2e5 ohm m is 50 nm; 2 mol of lithium per 9.585e-5 m3
    by_hand = 2.0 / 9.585e-5 * area * 50e-9 * CM.FARADAY / 3600.0
    assert CM.lithium_in_layers(p, 100 * CM.OHM_CM2, 0.0) == pytest.approx(by_hand, rel=1e-9)
    # the layer on the particles has their surface, and the two layers add
    on_particles = CM.lithium_in_layers(p, 0.0, 100 * CM.OHM_CM2)
    assert on_particles == pytest.approx(by_hand * CM.particle_area_ratio(p))
    assert CM.lithium_in_layers(p, 1e-2, 1e-2) == pytest.approx(by_hand + on_particles)
    # ten times the resistivity is a tenth of the thickness; twice the lithium is twice
    assert CM.lithium_in_layers(p, 1e-2, 0.0, layer_resistivity=2e6) == pytest.approx(by_hand / 10)
    assert CM.lithium_in_layers(p, 1e-2, 0.0, layer_lithium=2 * 2.0 / 9.585e-5) == \
        pytest.approx(2 * by_hand)
    with pytest.raises(ValueError):
        CM.lithium_in_layers(p, 1e-2, 0.0, layer_resistivity=0.0)
    # the charged cell: what the charge took out of a full positive electrode
    sites = 63104.0 * 0.665 * 75.6e-6 * area * CM.FARADAY / 3600.0
    charged = CM.lithium_after_charge(p)
    assert charged == pytest.approx((1.0 - CM.lithium_at_full_charge(p)) * sites)
    assert 6.0 < charged < 6.2
    # one micrometre of lithium foil: its volume over the molar volume of lithium
    foil = CM.lithium_after_charge(p, 1e-6) - charged
    assert foil == pytest.approx(1e-6 * area / 1.3e-5 * CM.FARADAY / 3600.0)
    with pytest.raises(ValueError):
        CM.lithium_after_charge(p, -1e-6)


def test_a_discharge_ends_when_the_lithium_metal_is_used_up():
    pytest.importorskip("pybamm")
    p = CM.solid_state_parameters(1.2)
    full = CM.run_solid_cell(parameters=p)
    enough = CM.run_solid_cell(parameters=p, lithium=full.final + 0.1)
    assert not enough.lithium_limited and enough.final == pytest.approx(full.final, rel=1e-9)
    short = CM.run_solid_cell(parameters=p, lithium=4.0)
    assert short.ok and short.lithium_limited and not short.at_cutoff
    assert short.final == pytest.approx(4.0, abs=1e-6)
    assert 0.0 < short.energy < full.energy
    assert short.mean_voltage > full.mean_voltage           # the low end of the curve is cut
    none = CM.run_solid_cell(parameters=p, lithium=0.0)
    assert not none.ok and not none.started and "no lithium" in none.message


def test_a_layer_on_the_particles_that_grows_uses_up_the_lithium():
    pytest.importorskip("pybamm")
    p = CM.solid_state_parameters(1.2)
    grow = dict(particle_growth=30 * CM.OHM_CM2)
    plain = CM.cycle_solid_cell(p, [1, 3000], **grow)
    assert np.all(np.isnan(plain.lithium)) and plain.ended == ["voltage limit"] * 2
    c = CM.cycle_solid_cell(p, [1, 3000], metal_thickness=0.0, **grow)
    assert c.consumed[0] == 0.0 and c.lithium[0] == pytest.approx(CM.lithium_after_charge(p))
    assert c.consumed[1] == pytest.approx(
        CM.lithium_in_layers(p, 0.0, c.particle_resistance[1]))
    assert c.lithium[1] == pytest.approx(c.lithium[0] - c.consumed[1])
    assert c.ended == ["voltage limit", "lithium used up"]
    assert c.capacity[1] == pytest.approx(c.lithium[1], abs=1e-6)
    assert c.energy[1] < plain.energy[1]
    # a layer without lithium is the cell that does not follow the lithium
    empty = CM.cycle_solid_cell(p, [1, 3000], metal_thickness=0.0, layer_lithium=0.0, **grow)
    assert np.allclose(empty.energy, plain.energy, rtol=1e-12)
    # a lithium foil of 20 micrometres covers the loss
    foil = CM.cycle_solid_cell(p, [3000], metal_thickness=20e-6, **grow)
    assert foil.ended == ["voltage limit"] and foil.energy[0] == pytest.approx(plain.energy[1])
    # the layers of the new cell are not counted
    old = CM.solid_state_parameters(1.2, particle_resistance=500 * CM.OHM_CM2)
    assert CM.cycle_solid_cell(old, [1], metal_thickness=0.0).consumed[0] == 0.0


def test_an_electrolyte_that_conducts_too_little_gives_no_discharge_and_not_a_failure():
    pytest.importorskip("pybamm")
    run = CM.run_solid_cell(conductivity=1e-4)
    assert not run.ok and not run.started
    assert S.capacity_of(run) == (0.0, "no discharge")
    good = CM.run_solid_cell(conductivity=1.0)
    capacity, how = S.capacity_of(good)
    assert how == "voltage limit" and capacity > 5.0
    # more conductivity never gives less capacity
    middle = S.capacity_of(CM.run_solid_cell(conductivity=0.01))[0]
    assert 0.0 < middle < capacity


# --------------------------------------------------------------------------- #
# The pieces of the benchmark that need no cell model
# --------------------------------------------------------------------------- #
def _fake(ok=True, started=True, final=5.0, termination="event: Voltage < 2.5 [V]",
          message=""):
    run = CM.CellRun(capacity=np.array([final]) if ok else np.zeros(0), cycles=1, ok=ok,
                     message=message, termination=termination if ok else "", started=started)
    return run


def test_the_capacity_of_a_run_has_three_cases():
    assert S.capacity_of(_fake()) == (5.0, "voltage limit")
    assert S.capacity_of(_fake(ok=False, started=False)) == (0.0, "no discharge")
    capacity, how = S.capacity_of(_fake(ok=False, message="SolverError: gave up"))
    assert np.isnan(capacity) and how == "SolverError: gave up"
    capacity, how = S.capacity_of(_fake(ok=False, message="refused: not a state"))
    assert np.isnan(capacity) and how == "refused"
    # a discharge that ended for another reason than the voltage limit has no capacity
    capacity, _ = S.capacity_of(_fake(termination="final time"))
    assert np.isnan(capacity)


def test_a_conductivity_below_one_that_gave_no_discharge_is_not_run(monkeypatch):
    seen = []

    def fake_run(conductivity, rate, overrides=None, parameters=None):
        seen.append(conductivity)
        return _fake(final=4.0)

    monkeypatch.setattr(S, "one_run", fake_run)
    assert S.capacity_at(1e-20, 1.0, None, dead_below=1e-3) == (0.0, "no discharge")
    assert S.capacity_at(1e-3, 1.0, None, dead_below=1e-3) == (0.0, "no discharge")
    assert seen == []
    assert S.capacity_at(0.5, 1.0, None, dead_below=1e-3) == (4.0, "voltage limit")
    assert S.capacity_at(0.5, 1.0, None) == (4.0, "voltage limit") and seen == [0.5, 0.5]


def test_the_resistance_that_loses_a_share_is_read_between_two_points():
    grid = (1.0, 10.0, 100.0, 1000.0)
    # 2 %, 4 %, 8 % lost: 5 % is a quarter of the way from 10 to 100
    value, how = S.resistance_for_loss(grid, [98.0, 96.0, 92.0, 0.0], 100.0, 0.05)
    assert how == "crossed" and value == pytest.approx(32.5)
    # lost at the first point already: read from no resistance and no loss
    value, how = S.resistance_for_loss(grid, [90.0, 80.0, 70.0, 60.0], 100.0, 0.05)
    assert how == "crossed" and value == pytest.approx(0.5)
    # never lost inside the scan
    assert S.resistance_for_loss(grid, [99.9, 99.8, 99.5, 99.0], 100.0, 0.05) == (1000.0, "open")
    # a failed run before the limit
    assert S.resistance_for_loss(grid, [99.0, float("nan"), 50.0, 0.0], 100.0, 0.05) == \
        (10.0, "failed")
    # a cell with no discharge has lost everything
    value, how = S.resistance_for_loss(grid, [99.0, 99.0, 0.0, 0.0], 100.0, 0.05)
    assert how == "crossed" and 10.0 < value < 100.0


def test_the_resistance_at_a_share_of_the_energy_is_found_by_halving():
    # the energy falls in proportion to the resistance and is gone at 400
    def energy(r):
        return max(0.0, 20.0 * (1.0 - r / 400.0))

    value, how = S.resistance_at_share(energy, 20.0, 0.95)
    assert how == "found" and value == pytest.approx(20.0, rel=1e-5)
    assert energy(value) < 0.95 * 20.0 <= energy(value * (1 - 1e-5))   # the upper end
    value, how = S.resistance_at_share(energy, 20.0, 0.80)
    assert how == "found" and value == pytest.approx(80.0, rel=1e-5)
    assert S.resistance_at_share(energy, 20.0, 0.95, low=1.0, high=10.0) == (10.0, "open")
    assert S.resistance_at_share(energy, 20.0, 0.95, low=50.0, high=100.0) == (50.0, "at once")
    value, how = S.resistance_at_share(lambda r: float("nan"), 20.0, 0.95)
    assert how == "failed" and np.isnan(value)


def test_the_cycle_life_follows_from_the_resistance_and_the_growth_constant():
    # 10 ohm cm2 with a constant of 1: 100 hours, 50 cycles at 1C and 100 at 2C
    assert S.life_in_cycles((10.0, "found"), 1.0, 1.0) == 50
    assert S.life_in_cycles((10.0, "found"), 1.0, 2.0) == 100
    assert S.life_in_cycles((10.0, "found"), 10.0, 1.0) == 1        # reached within one hour
    assert S.life_in_cycles((1e5, "open"), 1.0, 1.0) == float("inf")
    assert S.life_in_cycles((float("nan"), "failed"), 1.0, 1.0) is None
    assert S._life(50.0) == "50" and S._life(None) == "failed"
    assert S._life(float("inf")) == "no limit found"
    assert S._life(S.GROWTH_MOST + 1.0) == f"above {S.GROWTH_MOST}"
    assert S.GROWTH_SHARES == (0.95, 0.80) and 1.0 in S.GROWTH_CONSTANTS


def test_the_last_cycle_that_keeps_a_share_is_found_by_halving():
    asked = []

    def kept(n):
        asked.append(n)
        return n <= 137

    assert S.last_cycle_with(kept, most=10000) == 137
    assert len(asked) < 20                                  # 2 ends and at most 14 halvings
    assert S.last_cycle_with(lambda n: False) == 0.0
    assert S.last_cycle_with(lambda n: True, most=50) == float("inf")
    assert S.last_cycle_with(lambda n: n <= 1, most=50) == 1
    assert S.last_cycle_with(lambda n: n <= 49, most=50) == 49
    assert S._life(float("inf"), True) == f"above {S.GROWTH_MOST}"
    assert S.LITHIUM_FOILS[0] == 0.0 and set(S.LITHIUM_SHOWN) <= set(S.LITHIUM_CONSTANTS)


def test_the_discharge_of_a_run_has_its_energy_and_a_dead_cell_has_none():
    run = _fake(final=5.0)
    run.energy = 18.0
    out = S.discharge_of(run)
    assert out == {"capacity": 5.0, "energy": 18.0, "voltage": 3.6, "ended": "voltage limit"}
    dead = S.discharge_of(_fake(ok=False, started=False))
    assert dead["capacity"] == 0.0 and dead["energy"] == 0.0 and np.isnan(dead["voltage"])
    failed = S.discharge_of(_fake(ok=False, message="SolverError"))
    assert np.isnan(failed["capacity"]) and np.isnan(failed["energy"])
    assert len(S.INTERFACES) == 2 and S.INTERFACE_GRID[0] == 1.0
    assert {name for _, name in S.INTERFACES} == {CM.SOLID_METAL_RESISTANCE,
                                                  CM.SOLID_PARTICLE_RESISTANCE}


def _record(tmp_path):
    record = {
        "structures": [
            {"structure": "a", "compound": "Fast (Li10X)", "measured": {"sigma": 0.01,
                                                                       "what": "bulk"},
             "log10_sigma_point": -3.0, "log10_sigma_interval": [-6.0, -2.5, 1.0],
             "log10_sigma_bond_valence": -4.0},
            {"structure": "b", "compound": "Slow (Li7Y)", "measured": {"sigma": 0.001},
             "log10_sigma_point": -9.0, "log10_sigma_interval": [-20.0, -8.0, 0.0],
             "log10_sigma_bond_valence": -2.0},
            {"structure": "c", "compound": "No measurement", "log10_sigma_point": -5.0},
        ],
        "comparison": {"rows": [
            {"structure": "a", "others_mean_minus_measured": -1.0},
            {"structure": "b", "others_mean_minus_measured": 1.0}]},
    }
    path = tmp_path / "conductivity.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return str(path)


def test_the_solid_electrolytes_are_read_in_siemens_per_metre(tmp_path):
    cells = S.electrolytes(_record(tmp_path))
    assert [c["key"] for c in cells] == ["b", "a"]                # by measured conductivity
    slow, fast = cells
    assert fast["measured"] == pytest.approx(1.0)                 # 0.01 S/cm
    assert fast["point"] == pytest.approx(0.1)
    assert fast["interval"] == pytest.approx([1e-4, 1e3])
    assert fast["median"] == pytest.approx(100.0 * 10.0 ** -2.5)
    assert fast["bond_valence"] == pytest.approx(0.01)
    # the mean of the others is one decade below the fast one and one above the slow one
    assert fast["others"] == pytest.approx(0.1) and slow["others"] == pytest.approx(1.0)
    assert fast["what"] == "bulk" and slow["what"] == ""
    assert S.short_name(fast["compound"]) == "Fast"
    with pytest.raises(SystemExit, match="run_conductivity.py"):
        S.electrolytes(str(tmp_path / "missing.json"))


def test_the_scan_has_eight_inputs_and_its_two_readings():
    keys = [s["key"] for s in S.SCAN_INPUTS]
    assert len(keys) == 8 and len(set(keys)) == 8
    assert len({s["name"] for s in S.SCAN_INPUTS}) == 8
    by = {s["key"]: s for s in S.SCAN_INPUTS}
    cell = {"measured": 1.0, "others": 0.1}
    assert S.scan_levels(by["conductivity"], cell)["a"] == (0.5, 2.0)
    assert S.scan_levels(by["ocp_positive"], cell)["a"] == (-0.05, 0.05)
    # reading B of the conductivity is the distance to the mean of the others, both ways
    assert S.scan_levels(by["conductivity"], cell)["b"] == pytest.approx((0.1, 10.0))
    assert S.scan_levels(by["conductivity"], {"measured": 0.1, "others": 1.0})["b"] == \
        pytest.approx((0.1, 10.0))
    lo, hi = S.scan_levels(by["bruggeman_positive"], cell)["b"]
    assert hi == pytest.approx(1.91 / 1.5) and lo == pytest.approx(1.5 / 1.91)
    assert S.scan_levels(by["exchange_metal"], cell)["b"] == (1.0 / RC.EXCHANGE_SPREAD,
                                                              RC.EXCHANGE_SPREAD)
    assert S.scan_levels(by["separator_thickness"], cell)["b"] is None


def test_the_largest_change_is_a_share_and_a_failed_run_gives_no_number():
    rec = {"a": {"capacity": [4.0, 5.5]}, "b": {"capacity": [0.0, 5.0]}}
    assert S.largest_change(rec, 5.0, "a") == pytest.approx(0.2)
    assert S.largest_change(rec, 5.0, "b") == pytest.approx(1.0)   # the cell delivers nothing
    assert np.isnan(S.largest_change({"a": {"capacity": [4.0, float("nan")]}}, 5.0, "a"))
    assert np.isnan(S.largest_change(rec, 5.0, "c"))


def test_draws_with_no_discharge_count_as_zero_and_failed_draws_are_left_out():
    caps = [5.0, 0.0, 0.0, float("nan"), 4.0]
    ended = ["voltage limit", "no discharge", "no discharge", "SolverError", "voltage limit"]
    out = S.summarise_draws(caps, ended)
    assert out["draws"] == 5 and out["failed"] == pytest.approx(0.2)
    assert out["refused"] == 0.0
    ended[3] = "refused"
    assert S.summarise_draws(caps, ended)["refused"] == pytest.approx(0.2)
    assert out["no_discharge"] == pytest.approx(0.4)
    assert out["median"] == pytest.approx(2.0)
    assert out["interval"][0] == pytest.approx(0.0) and out["interval"][1] < 5.0
    assert out["variance"] == pytest.approx(np.var([5.0, 0.0, 0.0, 4.0]))
    empty = S.summarise_draws([float("nan")], ["failed"])
    assert np.isnan(empty["median"]) and np.isnan(empty["interval"][0])


def test_the_barrier_deviation_for_an_interval_width_is_read_from_the_table_of_ms8():
    table = [{"barrier_sd": 0.5, "width": 20.0}, {"barrier_sd": 0.05, "width": 2.0},
             {"barrier_sd": 0.025, "width": 1.0}]
    assert S.barrier_sd_for(2.0, table) == pytest.approx(0.05)
    assert 0.025 < S.barrier_sd_for(1.5, table) < 0.05
    assert S.barrier_sd_for(0.5, table) is None                   # narrower than the table
    assert S.barrier_sd_for(30.0, table) is None


def test_the_channels_of_the_positive_electrode_leave_out_the_liquid_conductivity(tmp_path):
    assert "Electrolyte conductivity [S.m-1]" not in S.CHANNEL_NAMES
    assert len(S.CHANNEL_NAMES) == 4
    with pytest.raises(SystemExit, match="run_cellmodel.py"):
        S.read_channels(str(tmp_path))


def test_one_parameter_is_drawn_and_the_cell_is_run_per_draw(monkeypatch):
    from cmfqsar.interfaces import CellParameter
    seen = []

    def fake_run(conductivity, rate, overrides=None, parameters=None):
        value = overrides["x"]
        seen.append(value)
        return _fake(final=float(value)) if value > 0.5 else _fake(ok=False, started=False)

    monkeypatch.setattr(S, "one_run", fake_run)
    parameter = CellParameter(name="x", value=1.0, sd=0.5, kind="scale",
                              distribution="lognormal")
    out = S.draw_channel(parameter, 1.0, 1.0, draws=50, seed=1, parameters={"x": 1.0})
    assert out["draws"] == 50 and len(seen) == 50
    assert out["no_discharge"] == pytest.approx(np.mean(np.array(seen) <= 0.5))
    assert out["failed"] == 0.0
    again = S.draw_channel(parameter, 1.0, 1.0, draws=50, seed=1, parameters={"x": 1.0})
    assert again == out                                            # the same seed, the same draws


def test_a_stage_whose_file_is_there_is_not_run_again(tmp_path, monkeypatch):
    calls = []
    for name in ("reference", "scan", "conductivity", "interfaces", "growth", "lithium"):
        monkeypatch.setattr(S, f"stage_{name}", lambda results, _n=name: calls.append(_n))
    monkeypatch.setattr(S, "stage_channels", lambda results, draws: calls.append("channels"))
    (tmp_path / "scan.json").write_text("{}", encoding="utf-8")
    assert S.run(str(tmp_path), stages=("reference", "scan", "channels")) is None
    assert calls == ["reference", "channels"]
    S.run(str(tmp_path), stages=("scan",), force=True)
    assert calls[-1] == "scan"
    with pytest.raises(SystemExit, match="have not been run"):
        S.summarise(str(tmp_path))


def test_the_stored_result_gives_its_table_and_its_six_expectations():
    res = S.read(S.RESULTS, "cellmodel_solid.json")
    if res is None:
        pytest.skip("the benchmark has not been run")
    assert len(res["expectations"]) == 6
    again = S.expectations(res["reference"], res["scan"], res["conductivity"])
    assert [e["held"] for e in again] == [e["held"] for e in res["expectations"]]
    assert res["expectations"][0]["held"]                         # the audit of the model
    assert len(res["interface_expectations"]) == 6
    again = S.interface_expectations(res["interfaces"])
    assert [e["held"] for e in again] == [e["held"] for e in res["interface_expectations"]]
    # Ohm's law at the lithium metal and through the particle surface
    assert res["interface_expectations"][1]["held"] and res["interface_expectations"][2]["held"]
    assert len(res["growth_expectations"]) == 7
    again = S.growth_expectations(res["growth"], res["interfaces"])
    assert [e["held"] for e in again] == [e["held"] for e in res["growth_expectations"]]
    # the discharges at the end of each cycle life confirm it
    assert res["growth_expectations"][6]["held"]
    # the reading of the scan: wrong by 16 % at first, and close after the correction
    assert not res["growth_expectations"][2]["held"]
    assert res["growth_expectations"][2]["after_correction"] < 0.02
    assert len(res["lithium_expectations"]) == 7
    again = S.lithium_expectations(res["lithium"])
    assert [e["held"] for e in again] == [e["held"] for e in res["lithium_expectations"]]
    # the two audits of the lithium balance
    assert res["lithium_expectations"][0]["held"] and res["lithium_expectations"][1]["held"]
    text = "\n".join(S.table_lines(res))
    for heading in ("## The expectations, written before the first run",
                    "## The cells at their measured conductivities",
                    "## Which inputs the capacity depends on most",
                    "## The conductivity that is predicted, and the one that the cell needs",
                    "## The parameters of the positive electrode, drawn from their deviations",
                    "## A resistance at each interface of the solid electrolyte",
                    "## The interface resistances grow on cycling",
                    "## The lithium that the growing layers consume",
                    "## What this benchmark does not show"):
        assert heading in text
    assert "constructed, not measured" in text
    assert "| failed |" not in text                                   # every run gave an answer
    assert len(res["reference"]["electrolytes"]) == 3
