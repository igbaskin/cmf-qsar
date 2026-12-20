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
    for name in ("reference", "scan", "conductivity"):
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
    text = "\n".join(S.table_lines(res))
    for heading in ("## The expectations, written before the first run",
                    "## The cells at their measured conductivities",
                    "## Which inputs the capacity depends on most",
                    "## The conductivity that is predicted, and the one that the cell needs",
                    "## The parameters of the positive electrode, drawn from their deviations",
                    "## What this benchmark does not show"):
        assert heading in text
    assert "constructed, not measured" in text
    assert "| failed |" not in text                                   # every run gave an answer
    assert len(res["reference"]["electrolytes"]) == 3
