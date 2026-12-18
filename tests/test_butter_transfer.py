"""Tests of the reading rule of the butter benchmark (plan item SP5); no data needed."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "benchmarks"))

import run_butter_transfer as B   # noqa: E402


def _iv(mean, half=0.01):
    return {"mean": mean, "low": mean - half, "high": mean + half}


def test_where():
    assert B._where(_iv(-0.5)) == "below"
    assert B._where(_iv(0.5)) == "above"
    assert B._where(_iv(0.0)) == "within"


def _case(ratio, width=8.0, below=False):
    iv = _iv(-0.5) if below else _iv(0.5)
    return {"ours": 1.0, "widths_fitted": ratio, "ratio": ratio, "difference": iv,
            "fitted_width_nm": width}


def _result(step):
    gate = {f"{i}|p": {"ours_minus_pls_with_pds": _iv(0.0),
                       "ours_minus_pls_as_measured": _iv(-0.5)} for i in range(60)}
    return {"gate": gate, "step": {f"k{i}|p": c for i, c in enumerate(step)},
            "property_sd": [1.0]}


def test_step_verdicts():
    helps = B.verdicts(_result([_case(0.8, below=True)] * 10))
    assert helps["part_b"] == "helps" and helps["part_a_supported"]
    hurts = B.verdicts(_result([_case(3.0)] * 10))
    assert hurts["part_b"] == "hurts"
    nothing = B.verdicts(_result([_case(1.0)] * 10))
    assert nothing["part_b"] == "does nothing"
    small = B.verdicts(_result([_case(1.0, width=2.0)] * 10))
    assert small["cells_big_width"] == 0
