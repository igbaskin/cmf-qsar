"""The choice of the fraction by the error on the standards, four variants (plan item SP5)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
import run_butter_rule_l as R  # noqa: E402


def test_each_variant_uses_its_own_score():
    o = {"fractions": [0.0, 0.25], "errors": {"0->1|0": {"0.0": [1.0, 1.0], "0.25": [0.5, 2.0]}},
         "std": {"0->1|0": {"8|in": {"0.0": [2.0, 1.0], "0.25": [1.0, 2.0]},
                            "8|out": {"0.0": [1.0, 1.0], "0.25": [3.0, 3.0]}}}}
    assert list(R.chosen(o, "0->1|0", "8|in")) == [0.5, 1.0]
    assert list(R.chosen(o, "0->1|0", "8|out")) == [1.0, 1.0]
