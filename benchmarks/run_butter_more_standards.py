#!/usr/bin/env python
"""
Rule L with more transfer standards (plan item SP5, fourth follow-up).

The question
------------
`run_butter_rule_l.py` found that rule L (choose the fraction of the fitted width for which the
model predicts the property of the transfer standards best from their target spectra) helps with 8
standards (ratio 0.857, 52 % of the cells below 0) and with 16 (0.840, 70 %), when the model has
seen the standards.  It did not help when the standards were held out of the model.  Here the number
of standards is 8, 16, 24, 32 and 48 (the Kennard-Stone rule continued, so each smaller set is the
start of the next).  The fit set has 66 butters, so with 48 standards held out only 18 remain to fit
the model.  The fractions are the same as before (0, 0.25, 0.5, 0.75, 1).

The code of `run_butter_rule_l.py` is reused; only the numbers of standards change.  New splits are
used: 40 splits with the seed 20261220 (the earlier runs used 20261218 and 20261219).

Control: with the seed and the 20 splits of the first run, f = 0 has to be within 1 % of the variant
"ours" of `run_butter_transfer.py` in at least 55 of 60 cells, and rule L with 8 standards "in" has to
repeat the ratio 0.868 of the first run within 0.005.  (The variants "out" use a random stream that
depends on the numbers of standards, so they are not repeated.)

READING RULE AND EXPECTATIONS (written before the first run)
------------------------------------------------------------
Same reading as before, in the cells with a fitted width of 8 nm or more and in all 60 cells: "helps"
when the mean ratio (error at the chosen fraction over error at f = 0) is below 0.95 and at least
half of the cells have a 95 % bootstrap interval of the difference (over the splits) below 0; "hurts"
above 1.05; "does nothing" otherwise.
  1. "In": the ratio does not rise with more standards; with 48 it is not lower than with 16 by more
     than 0.03 (the gain levels off).
  2. "In" helps at every number of standards from 16 on.
  3. "Out" does not help at any number of standards.
  4. "Out" improves with more standards up to 24 or 32, and then worsens at 48, because the model has
     only 18 butters left.  (Weak expectation: the sign may not show.)
  5. The control holds.

Result of the run
-----------------
Expectations 1, 2, 3 and 5 held; 4 held in part.  In the 50 cells with a large width, with the model
that has seen the standards, the ratio is 0.855, 0.842, 0.836, 0.833 and 0.831 for 8, 16, 24, 32 and 48
standards, and every number of standards helps.  The gain levels off from 16 standards.  With the
standards held out of the model the ratio is 1.080, 1.014, 1.027, 1.083 and 1.490: it never helps.

Usage
-----
    python benchmarks/run_butter_more_standards.py            # about 12 minutes, then the table
    python benchmarks/run_butter_more_standards.py --report
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import run_butter_transfer as B                    # noqa: E402
import run_butter_rule_l as R                      # noqa: E402

RESULTS = os.path.join(HERE, "results", "butter_more_standards")
COUNTS = (8, 16, 24, 32, 48)
SEED_NEW = 20261220
REPEATS_NEW = 40
SEED_OLD = B.SEED
REPEATS_OLD = 20

VARIANTS = tuple(f"{n}|{m}" for n in COUNTS for m in ("in", "out"))


@contextlib.contextmanager
def my_counts():
    """The functions of run_butter_rule_l read its COUNTS and VARIANTS; set them for one call only."""
    old = R.COUNTS, R.VARIANTS
    R.COUNTS, R.VARIANTS = COUNTS, VARIANTS
    try:
        yield
    finally:
        R.COUNTS, R.VARIANTS = old


def run(seed: int, repeats: int, name: str) -> dict:
    with my_counts():
        return R.run(seed, repeats, name, results=RESULTS)


def report(results: str = RESULTS) -> str:
    def load(n):
        with open(os.path.join(results, f"butter_rule_l_{n}.json"), encoding="utf-8") as fh:
            return json.load(fh)
    new, old = load("new"), load("old")
    with my_counts():
        vn, vo = R.read(new, SEED_NEW), R.read(old, SEED_OLD)
    ctl = R.control(old)
    same = abs(vo["variants"]["8|in"]["big"]["ratio"] - 0.868) <= 0.005
    L = ["# Rule L with more transfer standards (SP5, fourth follow-up)", "",
         f"New splits: {new['repeats']} splits (seed {new['seed']}) of 66 butters to fit and 33 to "
         f"test; {vn['cells_big_width']} of 60 cells have a fitted width of {R.BIG_WIDTH:g} nm or "
         "more. Ratio = mean error at the fraction that the standards choose over the mean error "
         "with no broadening; below 1 is better. \"Seen\" means the model of the source instrument "
         "was fitted on all 66 fit butters, so it has seen the standards; \"held out\" means it "
         "was fitted without them.", "",
         "## Ratio to no broadening, new splits", "",
         "| Standards | Model | Ratio, cells with a large width | Cells with an interval below 0 | "
         "Reading | Ratio, all 60 cells |", "|---|---|---|---|---|---|"]
    for n in COUNTS:
        for m, label in (("in", "seen"), ("out", "held out")):
            v = f"{n}|{m}"
            b, a = vn["variants"][v]["big"], vn["variants"][v]["all"]
            L.append(f"| {n} | {label} | {b['ratio']:.3f} | {100 * b['share_below']:.0f} % | "
                     f"{b['verdict']} | {a['ratio']:.3f} |")
    L += ["", "## The splits of the first run (control)", "",
          "| Standards | Model | Ratio, cells with a large width | Cells with an interval below 0 |",
          "|---|---|---|---|"]
    for n in COUNTS:
        for m, label in (("in", "seen"), ("out", "held out")):
            b = vo["variants"][f"{n}|{m}"]["big"]
            L.append(f"| {n} | {label} | {b['ratio']:.3f} | {100 * b['share_below']:.0f} % |")
    L += ["", "## Control", "",
          f"With the splits of the first run, the error with no broadening is within 1 % of the "
          f"variant \"ours\" of the first test in {ctl['cells_within_1_percent']} of {ctl['cells']} "
          f"cells ({R.CONTROL_NEEDED} are needed), and the ratio for 8 standards that the model has "
          f"seen is {vo['variants']['8|in']['big']['ratio']:.3f} (first run 0.868): "
          f"{'held' if ctl['cells_within_1_percent'] >= R.CONTROL_NEEDED and same else 'not held'}.",
          "", f"Run time {new['seconds'] + old['seconds']:.0f} s.", ""]
    text = "\n".join(L)
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    if not a.report:
        run(SEED_NEW, REPEATS_NEW, "new")
        run(SEED_OLD, REPEATS_OLD, "old")
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
