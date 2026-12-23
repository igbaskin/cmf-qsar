"""The cheap references for the cell: rank agreement, voltage change, visibility, and the report.

What has to hold: the rank correlation is 1 for equal order and -1 for reverse order, handles ties
and not-a-number entries; the top-3 overlap counts shared inputs; the voltage change of a curve
against itself is zero and equals a constant offset for a shifted curve; the spread is the range
of the three cells; an input is visible by the capacity limit or by the spread; the levels of a
change are inverse factors or opposite shifts; and the scan made here at size 2 gives the stored
reading A of the scan for one input.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

import run_cell_cheap as CC  # noqa: E402
import run_cellmodel as RC  # noqa: E402


def test_rank_correlation_of_equal_and_reverse_order():
    a = [1.0, 2.0, 3.0, 4.0]
    assert CC.rank_correlation(a, [10, 20, 30, 40]) == pytest.approx(1.0)
    assert CC.rank_correlation(a, [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_rank_correlation_skips_entries_that_are_not_numbers_and_constant_lists():
    a = [1.0, 2.0, np.nan, 4.0, 5.0]
    b = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert CC.rank_correlation(a, b) == pytest.approx(1.0)
    assert np.isnan(CC.rank_correlation([1, 1, 1, 1], [1, 2, 3, 4]))
    assert np.isnan(CC.rank_correlation([1.0, 2.0], [2.0, 1.0]))


def test_ties_share_the_mean_rank():
    r = CC.rank_correlation([1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0])
    assert 0.9 < r < 1.0


def test_top_overlap_counts_shared_inputs_and_ranks_missing_last():
    a = [9, 8, 7, 1, 0, 0]
    assert CC.top_overlap(a, [9, 8, 7, 0, 0, 0]) == 3
    assert CC.top_overlap(a, [0, 0, 7, 9, 8, 6]) == 1
    assert CC.top_overlap([np.nan, 5, 4, 3], [9, 5, 4, 3]) == 2


def test_voltage_change_of_a_curve_against_itself_is_zero_and_an_offset_is_the_offset():
    cap = np.linspace(0.0, 5.0, 300)
    volt = 4.1 - 0.3 * cap / 5.0
    assert CC.voltage_change(cap, volt, cap, volt) == pytest.approx(0.0, abs=1e-12)
    assert CC.voltage_change(cap, volt, cap, volt - 0.02) == pytest.approx(0.02, abs=1e-9)


def test_voltage_change_is_not_a_number_for_a_discharge_that_is_too_short():
    cap = np.linspace(0.0, 5.0, 300)
    short = np.linspace(0.0, 0.3, 50)
    assert np.isnan(CC.voltage_change(cap, 4.0 - cap / 5, short, 4.0 - short / 5))
    assert np.isnan(CC.voltage_change(None, None, cap, cap))


def test_spread_of_the_cells_is_their_range():
    assert CC.spread_of_cells([0.070, 0.0698, 0.0712]) == pytest.approx(0.0014)
    assert np.isnan(CC.spread_of_cells([np.nan]))


def test_visible_by_capacity_or_by_voltage_not_by_neither():
    assert CC.is_visible([0.06, 0.0], [0.001, 0.001], spread=0.01)
    assert CC.is_visible([0.0, 0.0], [0.02, 0.0], spread=0.01)
    assert not CC.is_visible([0.01, -0.02], [0.004, 0.005], spread=0.01)
    assert not CC.is_visible([np.nan, np.nan], [np.nan, np.nan], spread=0.01)
    assert CC.is_visible([-0.9, np.nan], [np.nan, np.nan], spread=0.01)


def test_seen_level_has_three_steps():
    assert CC.seen_level([0.0], [0.05], spread=0.01, model_error=0.03) == "model"
    assert CC.seen_level([0.0], [0.02], spread=0.01, model_error=0.03) == "cells"
    assert CC.seen_level([0.0], [0.005], spread=0.01, model_error=0.03) == "no"
    assert CC.seen_level([0.2], [0.0], spread=0.01, model_error=0.03) == "model"


def test_levels_are_inverse_factors_or_opposite_shifts():
    scale = {"kind": "scale"}
    shift = {"kind": "shift"}
    lo, hi = CC.levels(scale, CC.SIZES["2"])
    assert lo * hi == pytest.approx(1.0) and hi == 2.0
    lo, hi = CC.levels(shift, CC.SIZES["2"])
    assert lo == -hi == -0.05


def test_the_sizes_run_from_small_to_large_and_hold_reading_a():
    sizes = [CC.SIZES[k][0] for k in ("1.1", "1.3", "2", "4")]
    assert sizes == sorted(sizes)
    assert CC.SIZES["2"] == (RC.SCAN_FACTOR, RC.SCAN_SHIFT)


def test_largest_share_is_not_a_number_when_one_run_failed():
    assert CC.largest_share(5.0, [4.0, 5.5]) == pytest.approx(0.2)
    assert np.isnan(CC.largest_share(5.0, [4.0, float("nan")]))


def test_stated_levels_have_one_for_the_exchange_current_at_room_temperature():
    spec = next(s for s in RC.SCAN_INPUTS if s["key"] == "exchange_positive")
    lo, hi = CC.stated_levels(spec)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    spec = next(s for s in RC.SCAN_INPUTS if s["key"] == "particle_positive")
    assert CC.stated_levels(spec) is None


def test_the_scan_made_here_gives_the_stored_reading_a_for_one_input():
    pytest.importorskip("pybamm")      # the cell model; not a requirement of the package
    from cmfqsar import cellmodel as CM

    p = CM.published_parameters(RC.BASE)
    four = CM.measured_electrolyte()
    t, r = RC.SCAN_FOCUS
    base, capacity = CC._runner(RC.STRESS_MODEL, t, r, p, four)
    spec = next(s for s in RC.SCAN_INPUTS if s["key"] == "transference")
    caps = [capacity(spec, v) for v in CC.levels(spec, CC.SIZES["2"])]
    stored = CC.stored_scan(RC.RESULTS, t, r)
    keys = [s["key"] for s in RC.SCAN_INPUTS]
    assert base == pytest.approx(stored["base"], abs=1e-9)
    assert CC.largest_share(base, caps) == pytest.approx(stored["a"][keys.index("transference")],
                                                         abs=1e-9)


def test_the_report_is_made_from_the_stored_numbers_and_is_the_table():
    here = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "results", "cell_cheap")
    if not os.path.isfile(os.path.join(here, "visible.json")):
        pytest.skip("the benchmark has not been run")
    text = CC.report(here)
    with open(os.path.join(here, "table.md"), encoding="utf-8") as fh:
        stored = fh.read()
    assert text.strip() == stored.strip()
    assert "Part 1" in text and "Part 2" in text
