#!/usr/bin/env python
"""
Rule L on new splits, with 16 standards and without the optimism (plan item SP5, third
follow-up).

The question
------------
`run_butter_standards.py` found that rule L (choose the fraction of the fitted width for which the
model predicts the property of the 8 transfer standards best from their target spectra) lowers the
mean error by 13 % (ratio 0.868) in the 50 cells with a fitted width of 8 nm or more, but only 44 %
of the cells had an interval below 0, and half were asked.  It was run on one set of splits and it
was optimistic, because the 8 standards belong to the fit set and the model had seen their source
spectra.  Three changes are tried, with the same fractions (0, 0.25, 0.5, 0.75, 1):

  * new splits: 40 splits with the seed 20261219 (the first run used 20 splits with 20261218);
  * 8 and 16 standards (the 16 are the rule of Kennard and Stone continued; the first 8 are the
    standards of the first run);
  * "in" (the model of the source instrument is fitted on all 66 fit butters, as before) and
    "out" (the model is fitted without the standards, so that they are new samples for it; the
    fraction is then chosen by honest errors of the standards).  The model used for the test butters
    is the one fitted on all 66 butters in both cases.

Control: the same code, with the seed and the 20 splits of the first run, has to give f = 0 within
1 % of the variant "ours" of `run_butter_transfer.py` in at least 55 of 60 cells, and to repeat the
ratio of rule L with 8 standards "in" of the first run (0.868) within 0.005.

READING RULE AND EXPECTATIONS (written before the first run)
------------------------------------------------------------
For each of the four variants (8 or 16 standards, in or out) the test error at the chosen fraction
is compared with f = 0 cell by cell, in the cells with a fitted width of 8 nm or more (read from
this run) and in all 60 cells.  Same reading as before: "helps" when the mean ratio is below 0.95
and at least half of the cells have an interval of the difference (95 % bootstrap over the splits)
below 0; "hurts" above 1.05; "does nothing" otherwise.
  1. On the new splits, 8 standards "in" lowers the mean ratio below 0.95 again, but fewer than half
     of the cells are below: it does nothing by the rule, as before.
  2. "Out" is worse than "in": its ratio is higher for 8 and for 16 standards.
  3. 16 standards are better than 8: a lower ratio, for "in" and for "out".
  4. No variant helps.
  5. The control holds.

Usage
-----
    python benchmarks/run_butter_rule_l.py            # about 10 minutes, then the table
    python benchmarks/run_butter_rule_l.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar import spectrum as SP            # noqa: E402
import run_calibration_transfer as RCT        # noqa: E402
import run_spectra_measured as M              # noqa: E402
import run_butter_transfer as B               # noqa: E402
import run_butter_standards as S1             # noqa: E402

RESULTS = os.path.join(HERE, "results", "butter_rule_l")
FRACTIONS = S1.FRACTIONS
SEED_NEW = 20261219
SEED_OLD = B.SEED
REPEATS_NEW = 40
REPEATS_OLD = 20
BIG_WIDTH = S1.BIG_WIDTH
CONTROL_NEEDED = 55
COUNTS = (8, 16)
VARIANTS = tuple(f"{n}|{m}" for n in COUNTS for m in ("in", "out"))


def log(msg: str) -> None:
    print(msg, flush=True)


def one_split(S, Y, x, fit_idx, test_idx, folds, rng_out) -> dict:
    """Test errors and the errors of the standards, for every crossing, property and fraction."""
    step = float(x[1] - x[0])
    k = len(S)
    out = {"error": {}, "std": {}, "width": {}}
    cache: dict = {}
    for a in range(k):
        order = RCT.kennard_stone(S[a][fit_idx], max(COUNTS))
        for b in range(k):
            if a == b:
                continue
            key = f"{a}->{b}"
            Xs, Xt = S[a][fit_idx], S[b][test_idx]
            shift = SP.fit_shift(Xs.mean(axis=0), Xt.mean(axis=0), x, RCT.MAX_SHIFT)
            shifted = SP.shifted(Xt, x, -shift)
            signed, _ = SP.fit_width(Xs.mean(axis=0), shifted.mean(axis=0), x, RCT.TRIED_WIDTHS)
            out["width"][key] = signed
            for f in FRACTIONS:
                w = f * signed
                moved = shifted - shifted.mean(axis=0) + Xs.mean(axis=0)
                if w > 0:
                    Xs_use, Xt_use = SP.smoothed(Xs, step, w), moved
                elif w < 0:
                    Xs_use, Xt_use = Xs, SP.smoothed(moved, step, -w)
                else:
                    Xs_use, Xt_use = Xs, moved
                c = Xs_use.mean(axis=0) - Xt_use.mean(axis=0)
                Xt_use = Xt_use + c
                for p in range(Y.shape[1]):
                    ck = (a, p, round(w, 6))
                    if ck not in cache:
                        cache[ck] = RCT.fitted(Xs_use, Y[fit_idx, p], step, "slope", "kernel",
                                               folds, RCT.WIDTHS)
                    out["error"].setdefault(key, {}).setdefault(p, {}).setdefault(
                        f, RCT.rmse(RCT.predict(cache[ck], Xt_use), Y[test_idx, p]))
                for n in COUNTS:
                    pos = order[:n]                            # positions in the fit set
                    std = fit_idx[pos]
                    t_std = SP.shifted(S[b][std], x, -shift) - shifted.mean(axis=0) \
                        + Xs.mean(axis=0)
                    if w < 0:
                        t_std = SP.smoothed(t_std, step, -w)
                    t_std = t_std + c
                    keep = np.setdiff1d(np.arange(len(fit_idx)), pos)
                    sub = [np.sort(g) for g in np.array_split(rng_out.permutation(len(keep)),
                                                              RCT.FOLDS)]
                    for p in range(Y.shape[1]):
                        e_in = RCT.rmse(RCT.predict(cache[(a, p, round(w, 6))], t_std),
                                        Y[std, p])
                        ok = (a, p, round(w, 6), n)
                        if ok not in cache:
                            cache[ok] = RCT.fitted(Xs_use[keep], Y[fit_idx[keep], p], step,
                                                   "slope", "kernel", sub, RCT.WIDTHS)
                        e_out = RCT.rmse(RCT.predict(cache[ok], t_std), Y[std, p])
                        d = out["std"].setdefault(key, {}).setdefault(p, {}).setdefault(f, {})
                        d[f"{n}|in"], d[f"{n}|out"] = e_in, e_out
    return out


def run(seed: int, repeats: int, name: str, results: str = RESULTS) -> dict:
    t0 = time.time()
    d = B.load()
    x, S, Y = d["x"], d["S"], d["Y"]
    n = S.shape[1]
    rng = np.random.default_rng(seed)
    rng_out = np.random.default_rng(seed + 1000)
    errors: dict = {}
    std: dict = {}
    widths: dict = {}
    for r in range(repeats):
        order = rng.permutation(n)
        fit_idx, test_idx = np.sort(order[:B.FIT]), np.sort(order[B.FIT:])
        folds = [np.sort(f) for f in np.array_split(rng.permutation(len(fit_idx)), RCT.FOLDS)]
        rng.permutation(len(fit_idx))
        one = one_split(S, Y, x, fit_idx, test_idx, folds, rng_out)
        for key, by_p in one["error"].items():
            for p, by_f in by_p.items():
                cell = f"{key}|{p}"
                for f, e in by_f.items():
                    errors.setdefault(cell, {}).setdefault(str(f), []).append(e)
                    for v, val in one["std"][key][p][f].items():
                        std.setdefault(cell, {}).setdefault(v, {}).setdefault(
                            str(f), []).append(val)
            widths.setdefault(key, []).append(one["width"][key])
        log(f"  {name}: split {r + 1} of {repeats}, {time.time() - t0:.0f} s")
    out = {"seed": seed, "repeats": repeats, "fractions": list(FRACTIONS),
           "properties": list(B.PROPERTIES), "errors": errors, "std": std,
           "fitted_width_nm": {k: float(np.mean(v)) for k, v in widths.items()},
           "seconds": round(time.time() - t0, 1)}
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, f"butter_rule_l_{name}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


def chosen(o: dict, cell: str, variant: str) -> np.ndarray:
    """The test error per split at the fraction that the standards pick (first minimum)."""
    fr = [str(f) for f in o["fractions"]]
    err = np.array([o["errors"][cell][f] for f in fr])
    score = np.array([o["std"][cell][variant][f] for f in fr])
    return err[np.argmin(score, axis=0), np.arange(err.shape[1])]


def read(o: dict, seed: int = SEED_NEW) -> dict:
    cells = list(o["errors"])
    big = [c for c in cells if abs(o["fitted_width_nm"][c.split("|")[0]]) >= BIG_WIDTH]
    res = {}
    for v in VARIANTS:
        sets = {}
        for name, group in (("big", big), ("all", cells)):
            ratios, below = [], 0
            for c in group:
                base = np.array(o["errors"][c]["0.0"])
                new = chosen(o, c, v)
                ratios.append(new.mean() / base.mean())
                below += M.mean_difference(new, base, seed=seed)["high"] < 0
            ratio, share = float(np.mean(ratios)), below / len(group)
            sets[name] = {"ratio": ratio, "share_below": share,
                          "verdict": "helps" if ratio < 0.95 and share >= 0.5 else
                          "hurts" if ratio > 1.05 else "does nothing"}
        res[v] = sets
    return {"cells_big_width": len(big), "variants": res}


def control(o_old: dict) -> dict:
    with open(os.path.join(B.RESULTS, "butter_transfer.json"), encoding="utf-8") as fh:
        ref = json.load(fh)
    ok = 0
    for cell, by_f in o_old["errors"].items():
        key, p = cell.split("|")
        ours = ref["gate"][f"{key}|{B.PROPERTIES[int(p)]}"]["ours"]
        ok += abs(np.mean(by_f["0.0"]) - ours) <= 0.01 * ours
    return {"cells_within_1_percent": int(ok), "cells": len(o_old["errors"])}


def report(results: str = RESULTS) -> str:
    def load(n):
        with open(os.path.join(results, f"butter_rule_l_{n}.json"), encoding="utf-8") as fh:
            return json.load(fh)
    new, old = load("new"), load("old")
    vn, vo = read(new), read(old, SEED_OLD)
    ctl = control(old)
    same = abs(vo["variants"]["8|in"]["big"]["ratio"] - 0.868) <= 0.005
    names = {"8|in": "8 standards, model has seen them", "8|out": "8 standards, held out of the model",
             "16|in": "16 standards, model has seen them",
             "16|out": "16 standards, held out of the model"}
    L = ["# Rule L on new splits, with 16 standards and without the optimism (SP5, third "
         "follow-up)", "",
         f"New splits: {new['repeats']} splits (seed {new['seed']}) of 66 butters to fit and 33 to "
         f"test; {vn['cells_big_width']} of 60 cells have a fitted width of {BIG_WIDTH:g} nm or "
         "more. Ratio = mean error at the fraction that the standards choose over the mean error "
         "with no broadening; below 1 is better.", "",
         "## Ratio to no broadening, new splits", "",
         "| Standards | Ratio, cells with a large width | Cells with an interval below 0 | "
         "Reading | Ratio, all 60 cells |", "|---|---|---|---|---|"]
    for v in VARIANTS:
        b, a = vn["variants"][v]["big"], vn["variants"][v]["all"]
        L.append(f"| {names[v]} | {b['ratio']:.3f} | {100 * b['share_below']:.0f} % | "
                 f"{b['verdict']} | {a['ratio']:.3f} |")
    L += ["", "## The splits of the first run (control)", "",
          "| Standards | Ratio, cells with a large width | Cells with an interval below 0 |",
          "|---|---|---|"]
    for v in VARIANTS:
        b = vo["variants"][v]["big"]
        L.append(f"| {names[v]} | {b['ratio']:.3f} | {100 * b['share_below']:.0f} % |")
    L += ["", "## Control", "",
          f"With the splits of the first run, the error with no broadening is within 1 % of the "
          f"variant \"ours\" of the first test in {ctl['cells_within_1_percent']} of {ctl['cells']} "
          f"cells ({CONTROL_NEEDED} are needed), and the ratio for 8 standards that the model has "
          f"seen is {vo['variants']['8|in']['big']['ratio']:.3f} (first run 0.868): "
          f"{'held' if ctl['cells_within_1_percent'] >= CONTROL_NEEDED and same else 'not held'}.",
          "", f"Run time {new['seconds'] + old['seconds']:.0f} s.", ""]
    text = "\n".join(L)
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
