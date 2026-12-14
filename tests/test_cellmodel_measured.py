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


def write_file(folder, name, capacity=4.9, current=5.0, steps=True, first_v0=4.17):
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
    add(2, 80, 4.99, 0.5, first_v0, 2.5, 27.0)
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


def test_the_four_rates_are_c_over_10_c_over_2_1c_and_1_5c_and_the_one_hour_rate_is_one_of_them():
    assert R.MEASURED_RATES == (0.1, 0.5, 1.0, 1.5)
    assert R.MEASURED_RATE in R.MEASURED_RATES
    assert [R.rate_name(r) for r in R.MEASURED_RATES] == ["C/10", "C/2", "1C", "1.5C"]


def test_the_stage_comes_after_the_scan_and_before_the_end():
    stages = list(R.STAGES)
    assert stages.index("scan") < stages.index("measured") < stages.index("heat")
    assert stages.index("heat") < stages.index("temperature") < stages.index("voltage")
    assert stages.index("voltage") < stages.index("transfer") < stages.index("finish")


def test_the_discharge_at_the_one_hour_rate_is_found_and_the_slower_one_is_left_out(tmp_path):
    for name in R.MEASURED_FILES:
        write_file(str(tmp_path), name, capacity=4.93)
    found = R.measured_discharges(str(tmp_path))
    assert len(found) == 3
    for d in found:
        assert d["capacity"][-1] == pytest.approx(4.93)
        assert d["voltage"][-1] == pytest.approx(2.5)
        assert d["cell_temperature_max"] == pytest.approx(37.0)


def test_the_discharge_at_another_rate_is_found_by_its_current(tmp_path):
    for name in R.MEASURED_FILES:
        write_file(str(tmp_path), name, capacity=4.7, current=7.5)
    found = R.measured_discharges(str(tmp_path), current=R.MEASURED_CURRENT * 1.5)
    assert len(found) == 3 and found[0]["capacity"][-1] == pytest.approx(4.7)
    with pytest.raises(SystemExit):
        R.measured_discharges(str(tmp_path), current=R.MEASURED_CURRENT)


def test_a_short_discharge_of_the_empty_cell_at_the_same_current_is_left_out(tmp_path):
    for name in R.MEASURED_FILES:
        write_file(str(tmp_path), name, capacity=5.0, current=0.5, first_v0=3.1)
    found = R.measured_discharges(str(tmp_path), current=0.5)
    assert len(found) == 3 and found[0]["capacity"][-1] == pytest.approx(5.0)
    assert R.MEASURED_FULL == 3.8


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


def test_the_table_has_one_section_per_rate_with_the_rule_and_the_measured_capacity():
    run = {"label": "the published set", "group": "reference", "inputs": [], "ended": "x",
           "capacity": 4.99, "share": 0.01, "rms": 0.05, "mean": 0.04, "rms_each": [0.05],
           "works": True}
    failed = dict(run, label="and the shift", capacity=3.4, share=-0.3, rms=float("nan"),
                  mean=float("nan"), works=False)
    cells = [{"file": "a.csv", "capacity": 4.93, "cell_temperature_max": 43.2}]
    m = {"record": "https://zenodo.org/records/4032561", "temperature": 298.15, "model": "DFN",
         "rule": {"capacity_share": 0.05, "voltage_limit": 0.08}, "program": {},
         "rates": [{"rate": r, "current": 5.0 * r, "measured": cells, "measured_capacity": 4.93,
                    "runs": [run, failed]} for r in (0.1, 1.5)]}
    text = "\n".join(R.measured_lines(m))
    assert "#### At C/10" in text and "#### At 1.5C" in text
    assert "within 5 % of the measured one" in text and "at most 80 mV" in text
    assert text.count("| the published set |") == 2 and "| 43 |" in text
    assert "| and the shift | 3.400 | -30.0 | none | none | no |" in text


def test_the_air_and_the_start_of_the_cell_come_from_the_measured_discharges():
    found = [{"chamber_temperature": 27.0, "cell_temperature_start": 27.4},
             {"chamber_temperature": 27.2, "cell_temperature_start": 27.8}]
    heat = R.heat_of(found)
    assert heat["ambient"] == pytest.approx(27.1 + 273.15)
    assert heat["initial"] == pytest.approx(27.6 + 273.15)


def test_the_temperatures_of_a_measured_discharge_are_read(tmp_path):
    for name in R.MEASURED_FILES:
        write_file(str(tmp_path), name, capacity=4.93)
    d = R.measured_discharges(str(tmp_path))[0]
    assert d["cell_temperature_start"] == pytest.approx(27.0)
    assert d["chamber_temperature"] == pytest.approx(27.0)


def test_the_heat_table_shows_the_voltage_without_heat_next_to_the_one_with_heat():
    run = {"label": "the published set", "group": "reference", "inputs": [], "ended": "x",
           "capacity": 4.99, "share": 0.01, "rms": 0.060, "mean": 0.05, "rms_each": [0.06],
           "works": True, "cell_temperature_max": 318.15}
    cells = [{"file": "a.csv", "capacity": 4.93, "cell_temperature_max": 43.2}]
    rate = {"rate": 1.0, "current": 5.0, "heat": {"ambient": 300.15, "initial": 300.65},
            "measured": cells, "measured_capacity": 4.93, "runs": [run]}
    h = {"record": "r", "model": "DFN", "thermal": "lumped", "heat_transfer": 10.0,
         "rule": {"capacity_share": 0.05, "voltage_limit": 0.08}, "rates": [rate]}
    plain = {"rates": [{"rate": 1.0, "runs": [dict(run, rms=0.051)]}]}
    text = "\n".join(R.heat_lines(h, plain))
    assert "#### With heat at 1C" in text and "| 27.0 | 27.5 | 43 | 45 |" in text
    assert "| the published set | 4.990 | +1.0 | 60 | +50 | 51 | yes |" in text
    assert "|  |" not in text
    alone = "\n".join(R.heat_lines(h))
    assert "| 60 | +50 | none | yes |" in alone


def test_a_stored_heat_result_is_read_back_and_a_missing_one_is_not_made_up(tmp_path):
    assert R.read_heat(str(tmp_path)) is None


def test_with_heat_the_cell_warms_and_the_capacity_is_still_near_the_one_without_heat():
    pytest.importorskip("pybamm")
    from cmfqsar import cellmodel as CM
    p = CM.published_parameters(R.BASE)
    details = {}
    heat = {"ambient": 300.15, "initial": 300.15}
    capacity, voltage, ended = R.solve_discharge(p, {}, 1.0, heat=heat, details=details)
    assert details["cell_temperature_max"] > 300.15 + 5.0
    cold, _, _ = R.solve_discharge(p, {}, 1.0, temperature=300.15)
    assert abs(capacity[-1] - cold[-1]) < 0.1 and "Voltage" in ended


def test_a_curve_with_the_measured_dependence_is_unchanged_at_298_K_and_follows_it_elsewhere():
    pybamm = pytest.importorskip("pybamm")
    c = np.array([100.0, 1000.0, 3000.0])
    values = np.array([1.0, 2.0, 3.0])

    def measured(c_e, T):
        return (T - 250.0) / 50.0 * (1.0 + 0.0 * c_e)       # 1.0 at 300 K

    same = R.concentration_curve(c, values, measured, 300.0)
    plain = R.concentration_curve(c, values)
    x = pybamm.Scalar(1000.0)
    def value(f, T):
        return float(np.ravel(f(x, pybamm.Scalar(T)).evaluate())[0])
    assert value(same, 300.0) == pytest.approx(value(plain, 300.0))
    assert value(same, 325.0) == pytest.approx(1.5 * value(plain, 300.0))
    assert value(plain, 325.0) == pytest.approx(value(plain, 300.0))
    assert value(same, 300.0) == pytest.approx(2.0)


def test_the_program_inputs_have_the_dependence_only_when_it_is_asked_for():
    pybamm = pytest.importorskip("pybamm")
    from cmfqsar import cellmodel as CM
    p = CM.published_parameters(R.BASE)
    four = CM.measured_electrolyte()
    c = pybamm.Scalar(1000.0)

    def at(inputs, name, T):
        f = next(o[name] for _, _, o in inputs if name in o)
        return float(np.ravel(f(c, pybamm.Scalar(T)).evaluate())[0])
    plain = R.program_inputs(p, four)
    dep = R.program_inputs(p, four, temperature_dependence=True)
    for name in (R.DIFFUSIVITY, R.THERMODYNAMIC, R.TRANSFERENCE):
        assert at(plain, name, 298.15) == pytest.approx(at(plain, name, 318.15))
        assert at(dep, name, 298.15) == pytest.approx(at(plain, name, 298.15), rel=1e-9)
    assert at(dep, R.DIFFUSIVITY, 318.15) > 1.2 * at(dep, R.DIFFUSIVITY, 298.15)


def test_the_table_of_the_temperature_stage_names_the_dependence():
    run = {"label": "the published set", "group": "reference", "inputs": [], "ended": "x",
           "capacity": 4.99, "share": 0.01, "rms": 0.085, "mean": 0.05, "rms_each": [0.06],
           "works": False, "cell_temperature_max": 318.15}
    cells = [{"file": "a.csv", "capacity": 4.93, "cell_temperature_max": 43.2}]
    rate = {"rate": 1.0, "current": 5.0, "heat": {"ambient": 300.15, "initial": 300.65},
            "measured": cells, "measured_capacity": 4.93, "runs": [run]}
    h = {"record": "r", "model": "DFN", "thermal": "lumped", "heat_transfer": 10.0,
         "temperature_dependence": True,
         "rule": {"capacity_share": 0.05, "voltage_limit": 0.08}, "rates": [rate]}
    before = {"rates": [{"rate": 1.0, "runs": [dict(run, rms=0.074, works=True)]}]}
    text = "\n".join(R.heat_lines(h, before))
    assert "temperature dependence of the measured electrolyte" in text
    assert "| the published set | 4.990 | +1.0 | 85 | +50 | 74 | no |" in text


def test_the_voltage_stage_leaves_out_the_shift_and_keeps_it_in_the_last_row():
    inputs = [("conductivity", "electrolyte", {"a": 1}), ("exponent", "tortuosity", {"b": 2}),
              ("shift", "voltage", {"c": 3}), ("particles", "particles", {"d": 4})]
    sets = R.voltage_sets(inputs)
    assert [list(o) for _, o in sets] == [[], ["a", "b"], ["a", "b", "d"], ["a", "b", "c", "d"]]
    assert "measured curve" in sets[2][0] and "shift" in sets[3][0]


def test_the_voltage_table_has_one_table_per_rate_and_condition():
    run = {"label": "every input but the voltage", "capacity": 0.61, "share": -0.88,
           "rms": float("nan"), "works": False}
    v = {"rates": [{"rate": r, "isothermal": [run], "heat": [run]} for r in (0.1, 1.5)]}
    text = "\n".join(R.voltage_lines(v))
    assert "#### At C/10, at 298 K" in text and "#### At 1.5C, with heat" in text
    assert text.count("| every input but the voltage | 0.610 | -88.0 | none | no |") == 4


def test_the_best_coefficient_has_the_smallest_squared_difference_and_a_failed_run_is_skipped():
    def entry(h, model):
        return {"coefficient": h, "rates": [{"rate": 1.0, "model": m, "measured": 40.0}
                                            for m in model]}
    grid = [entry(10, [30.0, 33.0]), entry(6, [39.0, 41.0]), entry(4, [float("nan"), 40.0])]
    assert R.best_transfer(grid)["coefficient"] == 6


def test_the_transfer_table_names_the_fitted_coefficient_and_lists_the_grid():
    rate = lambda m: {"rate": 1.0, "model": m, "measured": 40.0, "rms": 0.05}
    t = {"published_coefficient": 10.0, "fitted_coefficient": 6.0,
         "grid": [{"coefficient": 10.0, "rates": [rate(30.0)]},
                  {"coefficient": 6.0, "rates": [rate(39.0)]}], "rates": []}
    text = "\n".join(R.transfer_lines(t))
    assert "is 6 W/m2/K" in text and "| 10 | 100.0 | 30.0 |" in text and "| 6 | 1.0 | 39.0 |" in text
