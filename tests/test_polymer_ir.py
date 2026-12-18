"""The verdict rule and the interval of the polymer infrared benchmark (plan item SP1, half b)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
import run_polymer_ir as R  # noqa: E402


def _o(sc_mean, sc_high, add_high):
    return {"differences": {
        "spectrum_minus_composition": {"mean": sc_mean, "low": -9.0, "high": sc_high},
        "spectrum_with_fingerprint_minus_fingerprint": {"mean": 0.0, "low": -9.0,
                                                        "high": add_high}}}


def test_verdicts():
    assert R.verdicts(_o(-5.0, -1.0, 2.0))["spectrum_vs_composition"] == "beats"
    v = R.verdicts(_o(1.1, 7.0, 4.0))
    assert v["spectrum_vs_composition"] == "reaches" and v["gate_met"] and not v["adds"]
    v = R.verdicts(_o(8.0, 15.0, 4.0))
    assert v["spectrum_vs_composition"] == "does not reach" and not v["gate_met"]
    assert R.verdicts(_o(8.0, 15.0, -1.0))["adds"]


def test_interval_holds_the_mean():
    a = np.arange(20.0)
    r = R.interval(a, a - 2.0)
    assert abs(r["mean"] - 2.0) < 1e-12 and r["low"] == r["high"] == 2.0
