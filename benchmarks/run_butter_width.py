#!/usr/bin/env python
"""
Why matching the fitted widths hurts on the butter set (plan item SP5, follow-up).

The test of `run_butter_transfer.py` found that the step "fit the difference in width and
broaden the finer instrument by it" hurts: in the 50 cells with a fitted width of 8 nm or more
the error is 3.6 times that of the variant without the step.  This script asks why.  It does
not change that result; it adds the reading of two causes.

Two causes are tried
--------------------
  A. The fitted width is too large.  The width is found on the mean spectra of the fit and the
     test samples by the best correlation of the slopes, and the two instruments also differ in
     the shape of their response, not only in its width.  Test: broaden by a fraction f of the
     fitted width, f = 0 (no step: the variant "shift fitted, each instrument centred"), 0.25,
     0.5, 0.75 and 1 (the step as it was tested).
  B. The step makes the spectra more alike but the model does not gain from it.  Test: for
     every f the mean cosine of the slopes of the same butter on the two instruments, after the
     shift and the broadening.  If the cosine rises with f while the error rises too, then the
     two spectra of a butter are more alike and the prediction is worse, so the mismatch of
     the spectra is not the main limit.

Data, splits, properties, the kernel on the slopes and its settings are those of
`run_butter_transfer.py` (66 butters to fit, 33 to test, 20 splits, 12 crossings of four
instruments, 5 properties, 60 cells).  The splits and the folds are the same as those of that run
(the same seed and the same draws), so the control is strict: the mean error of f = 0 has to
equal the mean error of the variant "ours" of that run (within 1 % in at least 55 of the 60
cells).

READING RULE AND EXPECTATIONS (written before the first run)
------------------------------------------------------------
The error of a cell is the root mean square error of the 33 test butters, one value per split.
A fraction f is compared with f = 0 in the cells with a fitted width of 8 nm or more (the
fitted width at f = 1, read from the table of that run: 50 cells).  The ratio is the mean error
at f over the mean error at f = 0.
  * "helps": the mean ratio over those cells is below 0.95 and at least half of the cells have
    an interval of the difference (95 % bootstrap over the splits) below 0;
  * "hurts": the mean ratio is above 1.05;
  * "does nothing": otherwise.
Cause A is found when some f below 1 does not hurt (ratio at most 1.05) and the ratio at f = 1
is above 1.05.  Cause B is found when the mean cosine at f = 1 is higher than at f = 0 while
the ratio at f = 1 is above 1.05.

Expectations (written down now; the run decides):
  1. The ratio rises with f (0.25 < 0.5 < 0.75 < 1) in the cells with a large fitted width.
  2. The ratio at f = 0.25 is within 0.95 to 1.05: a small step does nothing.
  3. No f helps.  Matching does not improve on centring and shifting alone on this set.
  4. The cosine of the slopes rises with f up to 0.75 or 1 (cause B is found).
  5. The control holds (at least 55 of 60 cells within 1 %).

Found after the first full run (the rule above was not changed, only the control): the control
was first written with new splits and a limit of 5 % in 50 cells.  It failed (13 of 60 cells),
because the mean over 20 splits of 33 butters differs by 25 % between two sets of splits
(median ratio 1.02, 10th to 90th percentile 0.76 to 1.26).  The splits of the first test are
now repeated exactly, and the folds are those of the models "ours" (the first draw of folds
of that run; the step of the fitted widths there used the second draw), which makes the
control strict.  The numbers of that run were
(ratio by fraction 0.975, 1.269, 1.943, 3.066); they are replaced by the run below.

Usage
-----
    python benchmarks/run_butter_width.py            # about 25 minutes, then the table
    python benchmarks/run_butter_width.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar import spectrum as SP            # noqa: E402
import run_calibration_transfer as RCT        # noqa: E402
import run_spectra_measured as M              # noqa: E402
import run_butter_transfer as B               # noqa: E402

RESULTS = os.path.join(HERE, "results", "butter_width")
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEED = B.SEED
REPEATS = 20
BIG_WIDTH = 8.0
CONTROL_NEEDED = 55


def log(msg: str) -> None:
    print(msg, flush=True)


def _cosine_rows(A: np.ndarray, Bm: np.ndarray, step: float) -> float:
    """The mean over the rows of the cosine of the slopes of two sets of curves."""
    ga, gb = np.gradient(A, step, axis=1), np.gradient(Bm, step, axis=1)
    num = (ga * gb).sum(axis=1)
    den = np.linalg.norm(ga, axis=1) * np.linalg.norm(gb, axis=1)
    return float(np.mean(num / den))


def one_split(S, Y, x, fit_idx, test_idx, folds) -> dict:
    """Errors and cosines for every crossing, property and fraction of the fitted width."""
    step = float(x[1] - x[0])
    k = len(S)
    out = {"error": {}, "cosine": {}, "width": {}}
    cache: dict = {}
    for a in range(k):
        for b in range(k):
            if a == b:
                continue
            key = f"{a}->{b}"
            Xs, Xt = S[a][fit_idx], S[b][test_idx]
            shift = SP.fit_shift(Xs.mean(axis=0), Xt.mean(axis=0), x, RCT.MAX_SHIFT)
            shifted = SP.shifted(Xt, x, -shift)
            signed, _ = SP.fit_width(Xs.mean(axis=0), shifted.mean(axis=0), x,
                                     RCT.TRIED_WIDTHS)
            out["width"][key] = signed
            Xs_test = S[a][test_idx]
            for f in FRACTIONS:
                w = f * signed
                moved = shifted - shifted.mean(axis=0) + Xs.mean(axis=0)
                if w > 0:
                    Xs_use, Xt_use = SP.smoothed(Xs, step, w), moved
                    Xs_same, Xt_same = SP.smoothed(Xs_test, step, w), shifted
                elif w < 0:
                    Xs_use, Xt_use = Xs, SP.smoothed(moved, step, -w)
                    Xs_same, Xt_same = Xs_test, SP.smoothed(shifted, step, -w)
                else:
                    Xs_use, Xt_use = Xs, moved
                    Xs_same, Xt_same = Xs_test, shifted
                Xt_use = Xt_use - Xt_use.mean(axis=0) + Xs_use.mean(axis=0)
                out["cosine"].setdefault(key, {})[f] = _cosine_rows(Xs_same, Xt_same, step)
                for p in range(Y.shape[1]):
                    ck = (a, p, round(w, 6))
                    if ck not in cache:
                        cache[ck] = RCT.fitted(Xs_use, Y[fit_idx, p], step, "slope", "kernel",
                                               folds, RCT.WIDTHS)
                    e = RCT.rmse(RCT.predict(cache[ck], Xt_use), Y[test_idx, p])
                    out["error"].setdefault(key, {}).setdefault(p, {})[f] = e
    return out


def run(results: str = RESULTS, repeats: int = REPEATS) -> dict:
    t0 = time.time()
    d = B.load()
    x, S, Y = d["x"], d["S"], d["Y"]
    n = S.shape[1]
    rng = np.random.default_rng(SEED)
    errors: dict = {}
    cosines: dict = {}
    widths: dict = {}
    for r in range(repeats):
        order = rng.permutation(n)
        fit_idx, test_idx = np.sort(order[:B.FIT]), np.sort(order[B.FIT:])
        # the folds of the models "ours" in run_butter_transfer (its first draw of folds); its
        # second draw, for the step of the fitted widths, is made and not used
        folds = [np.sort(f) for f in np.array_split(rng.permutation(len(fit_idx)), RCT.FOLDS)]
        rng.permutation(len(fit_idx))
        one = one_split(S, Y, x, fit_idx, test_idx, folds)
        for key, by_p in one["error"].items():
            for p, by_f in by_p.items():
                for f, e in by_f.items():
                    errors.setdefault(f"{key}|{p}", {}).setdefault(str(f), []).append(e)
            for f, c in one["cosine"][key].items():
                cosines.setdefault(key, {}).setdefault(str(f), []).append(c)
            widths.setdefault(key, []).append(one["width"][key])
        log(f"  split {r + 1} of {repeats}, {time.time() - t0:.0f} s")
    out = {"repeats": repeats, "fractions": list(FRACTIONS), "properties": list(B.PROPERTIES),
           "property_sd": [float(v) for v in Y.std(axis=0)],
           "errors": errors, "cosines": cosines,
           "fitted_width_nm": {k: float(np.mean(v)) for k, v in widths.items()},
           "seconds": round(time.time() - t0, 1)}
    # the control: f = 0 against the variant "ours" of the stored result of run_butter_transfer
    stored = os.path.join(B.RESULTS, "butter_transfer.json")
    if os.path.isfile(stored):
        with open(stored, encoding="utf-8") as fh:
            ref = json.load(fh)
        ok = 0
        for cell, by_f in errors.items():
            key, p = cell.split("|")
            ours = ref["gate"][f"{key}|{B.PROPERTIES[int(p)]}"]["ours"]
            ok += abs(np.mean(by_f["0.0"]) - ours) <= 0.01 * ours
        out["control"] = {"cells_within_5_percent": int(ok), "cells": len(errors)}
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "butter_width.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


def _where(iv: dict) -> str:
    return "below" if iv["high"] < 0 else "above" if iv["low"] > 0 else "within"


def read(o: dict) -> dict:
    """The ratio and the verdict for every fraction, over the cells with a large width."""
    big = [c for c in o["errors"] if abs(o["fitted_width_nm"][c.split("|")[0]]) >= BIG_WIDTH]
    res = {}
    for f in o["fractions"][1:]:
        ratios, below = [], 0
        for c in big:
            base = np.array(o["errors"][c]["0.0"])
            new = np.array(o["errors"][c][str(f)])
            ratios.append(new.mean() / base.mean())
            below += _where(M.mean_difference(new, base, seed=SEED)) == "below"
        ratio = float(np.mean(ratios))
        share = below / len(big) if big else 0.0
        verdict = "helps" if ratio < 0.95 and share >= 0.5 else \
            "hurts" if ratio > 1.05 else "does nothing"
        res[str(f)] = {"ratio": ratio, "share_below": share, "verdict": verdict}
    cos = {str(f): float(np.mean([np.mean(o["cosines"][k][str(f)]) for k in o["cosines"]]))
           for f in o["fractions"]}
    cos_big = {str(f): float(np.mean([np.mean(o["cosines"][k][str(f)]) for k in o["cosines"]
                                      if abs(o["fitted_width_nm"][k]) >= BIG_WIDTH]))
               for f in o["fractions"]}
    last = res[str(o["fractions"][-1])]
    cause_a = any(v["ratio"] <= 1.05 for f, v in res.items() if float(f) < 1.0) \
        and last["ratio"] > 1.05
    cause_b = cos_big["1.0"] > cos_big["0.0"] and last["ratio"] > 1.05
    return {"cells_big_width": len(big), "by_fraction": res, "cosine": cos,
            "cosine_big_width": cos_big, "cause_a": bool(cause_a), "cause_b": bool(cause_b)}


def report(results: str = RESULTS) -> str:
    with open(os.path.join(results, "butter_width.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    v = read(o)
    L = ["# Matching the fitted widths on the butter set: a fraction of the width (SP5, follow-up)",
         "", f"{o['repeats']} splits of 66 butters to fit and 33 to test, 12 crossings of four "
         f"instruments, 5 properties. The fitted width is read in {v['cells_big_width']} cells of "
         f"{len(o['errors'])} with a width of {BIG_WIDTH:g} nm or more.", "",
         "## Error of the step against no step, in the cells with a large fitted width", "",
         "| Fraction of the fitted width | Mean ratio of the error to that of no step | "
         "Cells with an interval below 0 | Reading |", "|---|---|---|---|"]
    for f, r in v["by_fraction"].items():
        L.append(f"| {float(f):g} | {r['ratio']:.3f} | {100 * r['share_below']:.0f} % | "
                 f"{r['verdict']} |")
    L += ["", "## Likeness of the same butter on the two instruments", "",
          "Mean cosine of the slopes, after the shift and the broadening.", "",
          "| Fraction of the fitted width | All 12 crossings | Crossings with a large fitted width |",
          "|---|---|---|"]
    for f in o["fractions"]:
        L.append(f"| {f:g} | {v['cosine'][str(f)]:.4f} | {v['cosine_big_width'][str(f)]:.4f} |")
    c = o.get("control")
    L += ["", "## Control", "",
          (f"The error with no step is within 1 % of the variant \"ours\" of the first test in "
           f"{c['cells_within_5_percent']} of {c['cells']} cells ({CONTROL_NEEDED} are needed): "
           f"{'held' if c['cells_within_5_percent'] >= CONTROL_NEEDED else 'not held'}.")
          if c else "The first test was not found, so no control was made.", "",
          "## Causes", "",
          f"A, the fitted width is too large: {'found' if v['cause_a'] else 'not found'}. "
          f"B, the spectra become more alike but the prediction does not improve: "
          f"{'found' if v['cause_b'] else 'not found'}.", "", f"Run time {o['seconds']:.0f} s.", ""]
    text = "\n".join(L)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    a = ap.parse_args(argv)
    if not a.report:
        run(repeats=a.repeats)
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
