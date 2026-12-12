"""Which inputs of the cell limit its capacity (the scan stage of benchmarks/run_cellmodel.py).

No test needs a download. The test that runs a cell model is skipped when PyBaMM is not
installed.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import run_cellmodel as R  # noqa: E402


def spec_of(key):
    return next(s for s in R.SCAN_INPUTS if s["key"] == key)


def test_the_scan_has_the_twelve_inputs_with_distinct_keys_and_names():
    keys = [s["key"] for s in R.SCAN_INPUTS]
    names = [s["name"] for s in R.SCAN_INPUTS]
    assert len(keys) == 12 and len(set(keys)) == 12 and len(set(names)) == 12


def test_the_constants_of_the_scan_are_the_ones_that_were_fixed_first():
    assert R.SCAN_FACTOR == 2.0 and R.SCAN_SHIFT == 0.05
    assert R.SCAN_LABEL_DEVIATION == 0.54 and R.SCAN_THERMODYNAMIC_RATIO == 0.49
    assert R.SCAN_TRANSFERENCE_ERROR == 0.106 and R.SCAN_ACTIVATION_SPREAD == 18000.0
    assert R.SCAN_BRUGGEMAN_RATIO == pytest.approx(1.91 / 1.5)
    assert max(R.TOLERANCE_SHARES) == 0.05


def test_reading_a_multiplies_and_divides_a_factor_and_shifts_a_shift():
    lo, hi = R.scan_levels(spec_of("conductivity"), 263.15)["a"]
    assert (lo, hi) == (0.5, 2.0)
    lo, hi = R.scan_levels(spec_of("transference"), 263.15)["a"]
    assert (lo, hi) == (-0.05, 0.05)
    lo, hi = R.scan_levels(spec_of("ocp_positive"), 263.15)["a"]
    assert (lo, hi) == (-0.05, 0.05)


def test_reading_b_is_there_only_for_an_input_with_a_stated_deviation():
    assert R.scan_levels(spec_of("conductivity"), 263.15)["b"] is None
    assert R.scan_levels(spec_of("particle_positive"), 263.15)["b"] is None
    lo, hi = R.scan_levels(spec_of("salt_diffusion"), 263.15)["b"]
    assert hi == pytest.approx(np.exp(0.54)) and lo == pytest.approx(np.exp(-0.54))
    lo, hi = R.scan_levels(spec_of("transference"), 263.15)["b"]
    assert (lo, hi) == (-0.106, 0.106)


def test_an_activation_energy_changes_nothing_where_the_laws_are_anchored():
    lo, hi = R.scan_levels(spec_of("exchange_positive"), R.ROOM)["b"]
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    lo, hi = R.scan_levels(spec_of("exchange_positive"), 263.15)["b"]
    assert hi > 2.0 and lo == pytest.approx(1.0 / hi)


def test_the_share_of_a_change_is_not_a_number_without_a_usable_run():
    assert R.scan_share(4.0, 3.0) == pytest.approx(-0.25)
    assert np.isnan(R.scan_share(4.0, float("nan")))
    assert np.isnan(R.scan_share(float("nan"), 3.0))
    assert np.isnan(R.scan_share(0.0, 3.0))


def test_the_largest_change_is_read_over_both_runs_and_refuses_a_missing_one():
    rec = {"a": {"capacity": [3.0, 4.4]}}
    assert R._scan_largest(rec, 4.0, "a") == pytest.approx(0.25)
    assert np.isnan(R._scan_largest({"a": {"capacity": [3.0, float("nan")]}}, 4.0, "a"))
    assert np.isnan(R._scan_largest(rec, 4.0, "b"))


def test_the_stage_is_in_the_list_before_the_last_one():
    assert "scan" in R.STAGES and R.STAGES[-1] == "finish"
    assert R.STAGES.index("scan") > R.STAGES.index("exchange")


def test_the_input_names_are_entries_of_the_published_set():
    pytest.importorskip("pybamm")
    from cmfqsar import cellmodel as CM

    p = CM.published_parameters(R.BASE)
    four = CM.measured_electrolyte()
    for s in R.SCAN_INPUTS:
        assert s["name"] in p or s["name"] in four, s["name"]


def test_a_run_of_one_input_moves_the_capacity_the_way_the_cell_says():
    """A smaller salt diffusion coefficient gives a smaller capacity in a cold, fast discharge."""
    pytest.importorskip("pybamm")
    from cmfqsar import cellmodel as CM
    from cmfqsar.interfaces import CellParameter

    p = CM.published_parameters(R.BASE)
    four = CM.measured_electrolyte()
    name = R.DIFFUSIVITY
    common = dict(cycles=1, base=R.BASE, kind="DFN", cycle=CM.discharge(1.5),
                  temperature=263.15, parameters=p, details=True)
    base = CM.run_cell(four, **common).final
    parameter = CellParameter(name=name, value=1.0, kind="scale")
    low = CM.run_cell({**four, name: parameter.apply(four[name], 0.5)}, **common).final
    high = CM.run_cell({**four, name: parameter.apply(four[name], 2.0)}, **common).final
    assert low < base < high
