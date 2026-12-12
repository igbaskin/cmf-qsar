"""The cell against measured discharges (the measured stage of benchmarks/run_cellmodel.py).

No test needs a download: the measured file is written by the test itself, in the layout of the
Zenodo record. The test that runs a cell model is skipped when PyBaMM is not installed.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import run_cellmodel as R  # noqa: E402


def write_file(folder, name, capacity=4.9, current=5.0, steps=True):
    """A file in the layout of the record: a header block, a row of names, a rest step, a
    discharge at 0.5 A (not the one wanted) and a discharge at `current`."""
    head = ("Name:,LG_M50_validation.038,,,,,,,,,,,,,\nChannel:,38,,,,,,,,,,,,,\n,,,,,,,,,,,,,,\n"
            "Rec,Cycle P,Cycle C,Step,Test Time [s],Step Time [s],Capacity [Ah],Energy [Wh],"
            "Current [A],Voltage [V],Md,ES,DPT Time,Temperature Cell [degC],"
            "Temperature Chamber [degC]\n")
    rows = []
    rec = 1

    def add(step, n, cap_end, cur, v0, v1, temp):
        nonlocal rec
        for i in range(n):
            f = i / max(n - 1, 1)
            rows.append(f"{rec},1,1,{step},{rec},{rec},{cap_end * f:.5f},0,{cur},"
                        f"{v0 + (v1 - v0) * f:.4f},CC_DCHG,0,0,{temp + 10 * f:.1f},27.0")
            rec += 1
    add(1, 60, 0.0, 0.0, 4.19, 4.19, 27.0)
    add(2, 80, 4.99, 0.5, 4.17, 2.5, 27.0)
    if steps:
        add(3, 100, capacity, current, 4.03, 2.5, 27.0)
    path = os.path.join(folder, name)
    with open(path, "w", newline="") as fh:
        fh.write(head + "\n".join(rows) + "\n")
    return path


def test_the_rule_is_the_one_that_was_fixed_first():
    assert R.MEASURED_CAPACITY_SHARE == 0.05 and R.MEASURED_VOLTAGE_LIMIT == 0.080
    assert R.MEASURED_CURRENT == 5.0 and R.MEASURED_RATE == 1.0
    assert R.MEASURED_FILES == ("LGM50_cell02.csv", "LGM50_cell03.csv", "LGM50_cell04.csv")
    assert R.MEASURED_CAPACITY_SHARE == max(R.TOLERANCE_SHARES)


def test_the_stage_comes_after_the_scan_and_before_the_end():
    stages = list(R.STAGES)
    assert stages.index("scan") < stages.index("measured") < stages.index("finish")


def test_the_discharge_at_the_one_hour_rate_is_found_and_the_slower_one_is_left_out(tmp_path):
    for name in R.MEASURED_FILES:
        write_file(str(tmp_path), name, capacity=4.93)
    found = R.measured_discharges(str(tmp_path))
    assert len(found) == 3
    for d in found:
        assert d["capacity"][-1] == pytest.approx(4.93)
        assert d["voltage"][-1] == pytest.approx(2.5)
        assert d["cell_temperature_max"] == pytest.approx(37.0)


def test_a_file_without_the_discharge_stops_the_stage(tmp_path):
    names = R.MEASURED_FILES
    write_file(str(tmp_path), names[0], steps=False)
    with pytest.raises(SystemExit):
        R.measured_discharges(str(tmp_path), names[:1])


def test_a_missing_file_says_where_to_download_it(tmp_path):
    with pytest.raises(SystemExit) as why:
        R.measured_discharges(str(tmp_path))
    assert "4032561" in str(why.value)


def measured_pair():
    cap = np.linspace(0.0, 4.9, 200)
    volt = 4.1 - 0.4 * cap / 4.9 - 1.1 * (cap / 4.9) ** 6
    return [{"capacity": cap, "voltage": volt}, {"capacity": cap, "voltage": volt}]


def test_the_same_curve_gives_no_voltage_difference_and_works():
    m = measured_pair()
    r = R.judge_discharge(m[0]["capacity"], m[0]["voltage"], m)
    assert r["rms"] == pytest.approx(0.0, abs=1e-12) and r["share"] == pytest.approx(0.0)
    assert r["works"]


def test_a_voltage_that_is_100_mV_too_high_does_not_work_and_80_mV_does():
    m = measured_pair()
    high = R.judge_discharge(m[0]["capacity"], m[0]["voltage"] + 0.100, m)
    assert high["rms"] == pytest.approx(0.100) and high["mean"] == pytest.approx(0.100)
    assert not high["works"]
    edge = R.judge_discharge(m[0]["capacity"], m[0]["voltage"] + 0.079, m)
    assert edge["works"]


def test_a_capacity_6_percent_too_small_does_not_work():
    m = measured_pair()
    scaled = m[0]["capacity"] * 0.94
    r = R.judge_discharge(scaled, m[0]["voltage"], m)
    assert r["share"] == pytest.approx(-0.06) and not r["works"]
    r = R.judge_discharge(m[0]["capacity"] * 0.96, m[0]["voltage"], m)
    assert r["share"] == pytest.approx(-0.04)


def test_a_discharge_shorter_than_half_an_ampere_hour_has_no_voltage_to_compare():
    m = measured_pair()
    short = np.linspace(0.0, 0.45, 50)
    r = R.judge_discharge(short, np.linspace(4.1, 2.5, 50), m)
    assert not r["works"] and np.isnan(r["rms"]) and r["share"] < -0.9


def test_a_run_that_failed_does_not_work():
    r = R.judge_discharge(None, None, measured_pair())
    assert not r["works"] and np.isnan(r["capacity"])


def test_the_program_electrolyte_has_six_increasing_concentrations_and_positive_values():
    e = R.program_electrolyte()
    c = e["concentration"]
    assert len(c) == 6 and np.all(np.diff(c) > 0) and 90 < c[0] < 110 and 2900 < c[-1] < 3000
    for key in ("transference", "thermodynamic_factor", "salt_ideal", "salt_diffusion"):
        assert len(e[key]) == 6 and np.all(e[key] > 0)
    assert np.allclose(e["salt_diffusion"], e["salt_ideal"] * e["thermodynamic_factor"])


def test_the_program_inputs_are_seven_in_the_order_they_are_added_up():
    pytest.importorskip("pybamm")
    from cmfqsar import cellmodel as CM
    p = CM.published_parameters(R.BASE)
    inputs = R.program_inputs(p, CM.measured_electrolyte())
    assert [g for _, g, _ in inputs] == ["electrolyte"] * 4 + ["tortuosity", "voltage", "particles"]
    names = [n for _, _, o in inputs for n in o]
    assert len(names) == 7 and len(set(names)) == 7 and all(n in p for n in names)


def test_the_published_set_at_the_one_hour_rate_ends_at_the_voltage_limit():
    pytest.importorskip("pybamm")
    from cmfqsar import cellmodel as CM
    p = CM.published_parameters(R.BASE)
    capacity, voltage, ended = R.solve_discharge(p, {})
    assert capacity[0] == pytest.approx(0.0, abs=1e-9) and 4.5 < capacity[-1] < 5.3
    assert voltage[-1] < 2.51 and "Voltage" in ended


def test_a_stored_result_is_read_back_and_a_missing_one_is_not_made_up(tmp_path):
    assert R.read_measured(str(tmp_path)) is None
