"""The reading rule of the polymer properties follow-up (plan item SP1, half b)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
import run_polymer_props as R  # noqa: E402


def _s(mean_hi, sc_mean, sc_hi, add_hi, mae):
    return {"mae": mae, "differences": {
        "spectrum_minus_mean": {"mean": -0.1, "low": -0.2, "high": mean_hi},
        "spectrum_minus_composition": {"mean": sc_mean, "low": -0.2, "high": sc_hi},
        "spectrum_with_fingerprint_minus_fingerprint": {"mean": 0.0, "low": -0.2,
                                                        "high": add_hi}}}


def test_reading():
    mae = {"mean": 1.0, "spectrum": 0.7, "fingerprint": 0.6, "composition": 0.8}
    r = R.reading(_s(-0.01, 0.01, 0.1, 0.05, mae))
    assert r["carries"] and r["versus_composition"] == "reaches" and not r["adds"]
    assert r["best_single"] == "fingerprint"
    assert R.reading(_s(0.02, 0.09, 0.2, -0.01, mae))["versus_composition"] == "does not reach"
    assert R.reading(_s(0.02, -0.1, -0.01, -0.01, mae))["versus_composition"] == "beats"
