"""The choice of the fraction of the fitted width by transfer standards (plan item SP5)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
import run_butter_standards as R  # noqa: E402


def _o():
    fr = [0.0, 0.25, 0.5]
    err = {"0->1|0": {"0.0": [1.0, 1.0], "0.25": [0.5, 2.0], "0.5": [3.0, 3.0]}}
    return {"fractions": fr, "errors": err,
            "std_cos": {"0->1": {"0.0": [0.9, 0.9], "0.25": [0.8, 0.99], "0.5": [0.95, 0.5]}},
            "std_error": {"0->1|0": {"0.0": [2.0, 2.0], "0.25": [1.0, 3.0], "0.5": [5.0, 1.0]}}}


def test_rules_pick_by_their_own_score_only():
    o = _o()
    e, pick = R.chosen(o, "0->1|0", "S")        # highest cosine: fraction 0.5, then 0.25
    assert list(pick) == [2, 1] and list(e) == [3.0, 2.0]
    e, pick = R.chosen(o, "0->1|0", "L")        # lowest error on the standards
    assert list(pick) == [1, 2] and list(e) == [0.5, 3.0]
    e, pick = R.chosen(o, "0->1|0", "limit")    # lowest test error
    assert list(e) == [0.5, 1.0]


def test_a_tie_picks_the_smaller_fraction():
    o = _o()
    o["std_error"]["0->1|0"] = {"0.0": [1.0, 1.0], "0.25": [1.0, 1.0], "0.5": [1.0, 1.0]}
    assert list(R.chosen(o, "0->1|0", "L")[1]) == [0, 0]
