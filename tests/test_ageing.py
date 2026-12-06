"""Tests of the ageing tolerance stage of plan item BT13 (``benchmarks/run_ageing.py``).

Each test is made against something that does not use the code under test: a cycle written out,
a number worked by hand, or a payload whose answer is known.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import run_ageing as A  # noqa: E402


def test_one_cycle_is_a_discharge_a_charge_and_a_hold():
    assert A.cycle_for(1.5) == ("Discharge at 1.5C until 2.5 V", "Charge at 1C until 4.2 V",
                                "Hold at 4.2 V until 50 mA")


def test_the_conditions_are_those_of_the_stress_stage_that_can_be_run():
    assert len(A.CONDITIONS) == 7
    assert sorted({t for t, _ in A.CONDITIONS}) == [253.15, 263.15, 298.15]
    assert A.CHECK_CONDITION in A.CONDITIONS


def test_every_parameter_has_its_centre_among_its_values_and_a_known_film():
    keys = [s["key"] for s in A.SPECS]
    assert len(keys) == len(set(keys))
    for s in A.SPECS:
        assert A.centre_of(s) in s["values"], s["key"]
        assert list(s["values"]) == sorted(s["values"])
        assert s["film"] in A.FILMS
        assert s["part"] in ("a", "b", "-")
        assert s["kind"] in ("scale", "shift")


def test_the_names_are_entries_of_the_published_set():
    pybamm = pytest.importorskip("pybamm")
    p = pybamm.ParameterValues(A.BASE)
    for s in A.SPECS:
        assert s["name"] in p, s["name"]


def test_the_loss_is_the_first_capacity_minus_the_last():
    ok = SimpleNamespace(ok=True, at_cutoff=True, capacity=np.array([5.0, 4.9, 4.8]))
    assert A.lost_capacity(ok) == pytest.approx(0.2)
    assert np.isnan(A.lost_capacity(SimpleNamespace(ok=False, at_cutoff=True,
                                                    capacity=np.array([5.0, 4.0]))))
    assert np.isnan(A.lost_capacity(SimpleNamespace(ok=True, at_cutoff=False,
                                                    capacity=np.array([5.0, 4.0]))))
    assert np.isnan(A.lost_capacity(SimpleNamespace(ok=True, at_cutoff=True,
                                                    capacity=np.array([5.0]))))


def test_a_factor_of_ten_is_59_millielectronvolts_at_room_temperature():
    # kT at 298.15 K is 25.69 meV, and ln 10 is 2.3026
    assert A.energy_of_factor(10.0) == pytest.approx(0.05916, abs=1e-4)
    assert A.energy_of_factor(1.0) == 0.0


def test_the_nearer_end_of_a_range():
    scale = {"kind": "scale"}
    r = {"low": 0.25, "high": 3.0, "low_ends": "crossed", "high_ends": "open"}
    assert A.nearer(scale, r) == (pytest.approx(3.0), "open")       # 1/0.25 = 4, 3/1 = 3
    shift = {"kind": "shift"}
    r = {"low": -0.01, "high": 0.02, "low_ends": "crossed", "high_ends": "refused"}
    assert A.nearer(shift, r) == (pytest.approx(0.01), "crossed")


def test_the_answers_follow_the_stated_thresholds():
    barrier = {"kind": "scale", "model": "barrier"}
    assert A.verdict(barrier, 12.0) == "a published value is enough"
    assert A.verdict(barrier, 5.0) == "the model is not accurate enough"   # 41 meV < 0.212 eV
    potential = {"kind": "shift", "model": "potential"}
    assert A.verdict(potential, 0.5) == "the model is accurate enough"
    assert A.verdict(potential, 0.02) == "the model is not accurate enough"
    rate = {"kind": "scale", "model": "rate"}
    assert A.verdict(rate, 2.0).startswith("a published value is not enough")
    assert A.verdict(rate, 50.0) == "a published value is enough"


def _job(spec, low, high, ends=("crossed", "crossed"), loss=0.1, flat=False):
    values = list(spec["values"])
    lost = [loss] * len(values) if flat else [loss * (1 + 0.1 * i) for i in range(len(values))]
    r = {"centre": A.centre_of(spec), "low": low, "high": high, "low_ends": ends[0],
         "high_ends": ends[1]}
    return {"values": values, "lost": lost, "published_loss": loss, "published_first": 5.0,
            "ranges": {f"{s:g}": r for s in A.SHARES}}


def test_the_gate_needs_all_three_parts():
    jobs = {}
    for t, r in A.CONDITIONS:
        for s in A.SPECS:
            if s.get("cold_only") and t == A.ROOM:
                continue
            if s["kind"] == "scale":
                jobs[(t, r, s["key"])] = _job(s, 0.5, 2.0)
            else:
                jobs[(t, r, s["key"])] = _job(s, -0.01, 0.01)
    out = A.summarise(jobs)
    assert out["met"]
    assert out["specs"]["solvent:resistivity"]["worst"]["nearer"] == pytest.approx(2.0)
    # a parameter that does not change the loss is a fault of the set-up
    jobs2 = dict(jobs)
    for t, r in A.CONDITIONS:
        jobs2[(t, r, "solvent:volume")] = _job(A.spec_by_key("solvent:volume"), 0.5, 2.0,
                                               flat=True)
    out = A.summarise(jobs2)
    assert not out["met"] and not out["parts"]["every_parameter_read"]
    # a range that is open on its nearer side at room temperature does not close part (b)
    jobs3 = {k: dict(v) for k, v in jobs.items()}
    for s in A.SPECS:
        if s["part"] == "b":
            jobs3[(A.ROOM, 1.0, s["key"])] = _job(s, 0.5, 2.0, ends=("open", "open"))
    out = A.summarise(jobs3)
    assert not out["met"] and not out["parts"]["closed_at_room"]["b"]


def test_the_table_is_written_from_stored_jobs(tmp_path):
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    import json
    for t, r in A.CONDITIONS:
        for s in A.SPECS:
            if s.get("cold_only") and t == A.ROOM:
                continue
            e = _job(s, 0.5, 2.0) if s["kind"] == "scale" else _job(s, -0.01, 0.01)
            e.update({"temperature": t, "rate": r, "key": s["key"], "film": s["film"]})
            with open(jobs_dir / os.path.basename(A.job_path(t, r, s["key"])), "w") as fh:
                json.dump(e, fh)
    path = A.write_table(str(tmp_path))
    text = open(path, encoding="utf-8").read()
    assert "Gate of the tolerance stage of item BT13: met" in text
    assert "resistivity of the film" in text
