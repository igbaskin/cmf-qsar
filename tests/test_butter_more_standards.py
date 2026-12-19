"""More transfer standards must not change the settings of the module of rule L (plan item SP5)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
import run_butter_rule_l as R  # noqa: E402
import run_butter_more_standards as M  # noqa: E402


def test_counts_are_set_only_inside_the_context():
    before = R.COUNTS, R.VARIANTS
    with M.my_counts():
        assert R.COUNTS == (8, 16, 24, 32, 48)
        assert "48|out" in R.VARIANTS
    assert (R.COUNTS, R.VARIANTS) == before
