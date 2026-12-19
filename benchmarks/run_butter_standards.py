#!/usr/bin/env python
"""
Can 8 transfer standards choose the fraction of the fitted width on the butter set? (plan item
SP5, second follow-up)

The question
------------
`run_butter_width.py` found that broadening the finer instrument by the whole fitted width
hurts, and that a quarter of it does nothing.  The fitted width comes from the mean spectra alone.
With a few transfer standards (samples measured on both instruments, here the 8 that the rule of
Kennard and Stone picks from the fit samples, as for PDS in `run_butter_transfer.py`) the fraction
f of the fitted width could be chosen for every pair of instruments.  Two rules are tried, both
with f from {0, 0.25, 0.5, 0.75, 1}:

  S  (spectra only).  Choose the f for which the mean cosine of the slopes of the 8 standards on
     the two instruments is highest, after the shift and the broadening.  No property is used.
  L  (with property values).  Choose the f for which the model fitted on the source instrument
     predicts the property of the 8 standards best (root mean square error), from their spectra on
     the target instrument after the shift and the broadening.  The standards are samples of the
     fit set, so the model has seen their source spectra (the third follow-up also tries the
     model without them).

Data, splits, folds, models and the control are those of `run_butter_width.py` (the same
seed and the same draws): 66 butters to fit, 33 to test, 20 splits, 12 crossings, 5 properties,
60 cells.  The test butters are never used by a rule.  The best f for each split chosen with
the test errors (the "limit") is also shown, to give the most that any rule could reach with this
grid; it is not a method.

READING RULE AND EXPECTATIONS (written before the first run)
------------------------------------------------------------
A chosen error is the error at the f that the rule picks, split by split.  It is compared with f = 0
(no broadening) cell by cell, in the cells with a fitted width of 8 nm or more (50 cells; the
fitted width of that run) and in all 60 cells:
  * "helps": the mean ratio (rule over f = 0) is below 0.95 and at least half of the cells have an
    interval of the difference (95 % bootstrap over the splits) below 0;
  * "hurts": the mean ratio is above 1.05;
  * "does nothing": otherwise.
The claim of the follow-up is that standards choose the fraction well: it holds for a rule that
helps, or that does nothing while the fixed f = 1 hurts.  The rule is "safe" when its ratio is at
most 1.05 in the 50 cells.

Expectations (written down now; the run decides):
  1. The rule S picks f = 0.25 or 0.5 in most of the cells (the cosine peaks there in the first
     follow-up), and is safe in the 50 cells.
  2. No rule helps: the ratio of S and of L is between 0.95 and 1.05 in the 50 cells.
  3. The rule L is worse than S (noisier): its mean ratio in the 50 cells is higher than that of S.
  4. The limit (best f per split, chosen with the test errors) is below 0.95: the grid has room, but
     8 standards cannot find it.
  5. The control holds (at least 55 of 60 cells within 1 %).

Result of the run (the rule above was not changed): rule S hurts (ratio 2.28), because the
cosine of the slopes of the standards does not follow the prediction error (it prefers a width of
0.5 of the fitted one, which raises the error by 24 %).  Rule L has a ratio of 0.87 but only 44 %
of the cells have an interval below 0, so by the rule it does nothing.  Expectations 1, 2 (the ratio
band) and 3 failed; 4 and 5 held.

Usage
-----
    python benchmarks/run_butter_standards.py            # about 25 minutes, then the table
    python benchmarks/run_butter_standards.py --report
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
import run_butter_width as W                  # noqa: E402

RESULTS = os.path.join(HERE, "results", "butter_standards")
FRACTIONS = W.FRACTIONS
SEED = B.SEED
REPEATS = W.REPEATS
BIG_WIDTH = W.BIG_WIDTH
CONTROL_NEEDED = W.CONTROL_NEEDED
RULES = ("S", "L")


def log(msg: str) -> None:
    print(msg, flush=True)


def one_split(S, Y, x, fit_idx, test_idx, folds) -> dict:
    """Test errors, and the standards' cosines and errors, for every crossing and fraction."""
    step = float(x[1] - x[0])
    k = len(S)
    out = {"error": {}, "std_cos": {}, "std_error": {}, "width": {}}
    cache: dict = {}
    for a in range(k):
        std = fit_idx[RCT.kennard_stone(S[a][fit_idx], RCT.N_STANDARDS)]
        for b in range(k):
            if a == b:
                continue
            key = f"{a}->{b}"
            Xs, Xt = S[a][fit_idx], S[b][test_idx]
            shift = SP.fit_shift(Xs.mean(axis=0), Xt.mean(axis=0), x, RCT.MAX_SHIFT)
            shifted = SP.shifted(Xt, x, -shift)
            shifted_std = SP.shifted(S[b][std], x, -shift)
            signed, _ = SP.fit_width(Xs.mean(axis=0), shifted.mean(axis=0), x, RCT.TRIED_WIDTHS)
            out["width"][key] = signed
            for f in FRACTIONS:
                w = f * signed
                moved = shifted - shifted.mean(axis=0) + Xs.mean(axis=0)
                moved_std = shifted_std - shifted.mean(axis=0) + Xs.mean(axis=0)
                if w > 0:
                    Xs_use, Xt_use = SP.smoothed(Xs, step, w), moved
                    Xs_std = SP.smoothed(S[a][std], step, w)
                elif w < 0:
                    Xs_use, Xt_use = Xs, SP.smoothed(moved, step, -w)
                    Xs_std = S[a][std]
                    moved_std = SP.smoothed(moved_std, step, -w)
                else:
                    Xs_use, Xt_use, Xs_std = Xs, moved, S[a][std]
                c = Xs_use.mean(axis=0) - Xt_use.mean(axis=0)
                Xt_use = Xt_use + c
                Xt_std = moved_std + c
                ga, gb = np.gradient(Xs_std, step, axis=1), np.gradient(Xt_std, step, axis=1)
                cos = (ga * gb).sum(axis=1) / (np.linalg.norm(ga, axis=1)
                                                 * np.linalg.norm(gb, axis=1))
                out["std_cos"].setdefault(key, {})[f] = float(np.mean(cos))
                for p in range(Y.shape[1]):
                    ck = (a, p, round(w, 6))
                    if ck not in cache:
                        cache[ck] = RCT.fitted(Xs_use, Y[fit_idx, p], step, "slope", "kernel",
                                               folds, RCT.WIDTHS)
                    out["error"].setdefault(key, {}).setdefault(p, {})[f] = RCT.rmse(
                        RCT.predict(cache[ck], Xt_use), Y[test_idx, p])
                    out["std_error"].setdefault(key, {}).setdefault(p, {})[f] = RCT.rmse(
                        RCT.predict(cache[ck], Xt_std), Y[std, p])
    return out


def run(results: str = RESULTS, repeats: int = REPEATS) -> dict:
    t0 = time.time()
    d = B.load()
    x, S, Y = d["x"], d["S"], d["Y"]
    n = S.shape[1]
    rng = np.random.default_rng(SEED)
    errors: dict = {}
    std_error: dict = {}
    std_cos: dict = {}
    widths: dict = {}
    for r in range(repeats):
        order = rng.permutation(n)
        fit_idx, test_idx = np.sort(order[:B.FIT]), np.sort(order[B.FIT:])
        folds = [np.sort(f) for f in np.array_split(rng.permutation(len(fit_idx)), RCT.FOLDS)]
        rng.permutation(len(fit_idx))
        one = one_split(S, Y, x, fit_idx, test_idx, folds)
        for key, by_p in one["error"].items():
            for p, by_f in by_p.items():
                for f in by_f:
                    errors.setdefault(f"{key}|{p}", {}).setdefault(str(f), []).append(
                        by_f[f])
                    std_error.setdefault(f"{key}|{p}", {}).setdefault(str(f), []).append(
                        one["std_error"][key][p][f])
            for f, c in one["std_cos"][key].items():
                std_cos.setdefault(key, {}).setdefault(str(f), []).append(c)
            widths.setdefault(key, []).append(one["width"][key])
        log(f"  split {r + 1} of {repeats}, {time.time() - t0:.0f} s")
    out = {"repeats": repeats, "fractions": list(FRACTIONS), "properties": list(B.PROPERTIES),
           "property_sd": [float(v) for v in Y.std(axis=0)], "errors": errors,
           "std_error": std_error, "std_cos": std_cos,
           "fitted_width_nm": {k: float(np.mean(v)) for k, v in widths.items()},
           "seconds": round(time.time() - t0, 1)}
    stored = os.path.join(B.RESULTS, "butter_transfer.json")
    if os.path.isfile(stored):
        with open(stored, encoding="utf-8") as fh:
            ref = json.load(fh)
        ok = 0
        for cell, by_f in errors.items():
            key, p = cell.split("|")
            ours = ref["gate"][f"{key}|{B.PROPERTIES[int(p)]}"]["ours"]
            ok += abs(np.mean(by_f["0.0"]) - ours) <= 0.01 * ours
        out["control"] = {"cells_within_1_percent": int(ok), "cells": len(errors)}
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "butter_standards.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


def chosen(o: dict, cell: str, rule: str) -> tuple:
    """The test error per split and the chosen fractions, for one rule ('S', 'L' or 'limit')."""
    fr = [str(f) for f in o["fractions"]]
    n = len(o["errors"][cell][fr[0]])
    key = cell.split("|")[0]
    err = np.array([o["errors"][cell][f] for f in fr])                  # fractions x splits
    if rule == "S":
        score = -np.array([o["std_cos"][key][f] for f in fr])
    elif rule == "L":
        score = np.array([o["std_error"][cell][f] for f in fr])
    else:
        score = err
    pick = np.argmin(score, axis=0)                                     # first minimum: smaller f
    return err[pick, np.arange(n)], pick


def read(o: dict) -> dict:
    """Ratio to f = 0 and the verdict for every rule, over the large-width and all cells."""
    cells = list(o["errors"])
    big = [c for c in cells if abs(o["fitted_width_nm"][c.split("|")[0]]) >= BIG_WIDTH]
    res: dict = {}
    for rule in RULES + ("limit",):
        sets = {}
        for name, group in (("big", big), ("all", cells)):
            ratios, below = [], 0
            for c in group:
                base = np.array(o["errors"][c]["0.0"])
                new, _ = chosen(o, c, rule)
                ratios.append(new.mean() / base.mean())
                iv = M.mean_difference(new, base, seed=SEED)
                below += iv["high"] < 0
            ratio = float(np.mean(ratios))
            share = below / len(group)
            sets[name] = {"ratio": ratio, "share_below": share,
                          "verdict": "helps" if ratio < 0.95 and share >= 0.5 else
                          "hurts" if ratio > 1.05 else "does nothing"}
        picks = np.concatenate([chosen(o, c, rule)[1] for c in big])
        sets["picked"] = {str(f): float(np.mean(picks == i))
                          for i, f in enumerate(o["fractions"])}
        res[rule] = sets
    fixed = {}
    for f in o["fractions"][1:]:
        fixed[str(f)] = float(np.mean([np.mean(o["errors"][c][str(f)])
                                       / np.mean(o["errors"][c]["0.0"]) for c in big]))
    pds = None
    stored = os.path.join(B.RESULTS, "butter_transfer.json")
    if os.path.isfile(stored):
        with open(stored, encoding="utf-8") as fh:
            ref = json.load(fh)
        row = {"S": [], "L": [], "ours": []}
        for c in cells:
            key, p = c.split("|")
            g = ref["gate"][f"{key}|{B.PROPERTIES[int(p)]}"]
            for rule in RULES:
                row[rule].append(float(chosen(o, c, rule)[0].mean()) / g["pls_with_pds"])
            row["ours"].append(g["ours"] / g["pls_with_pds"])
        pds = {k: {"ratio": float(np.mean(v)), "cells_lower": int(np.sum(np.array(v) < 1.0))}
               for k, v in row.items()}
    return {"cells_big_width": len(big), "rules": res, "fixed": fixed, "against_pds": pds}


def report(results: str = RESULTS) -> str:
    with open(os.path.join(results, "butter_standards.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    v = read(o)
    names = {"S": "S: cosine of the slopes of the 8 standards (no property)",
             "L": "L: error on the 8 standards (with their property values)",
             "limit": "Limit: best fraction per split from the test errors (not a method)"}
    L = ["# Choosing the fraction of the fitted width with 8 transfer standards (SP5, second "
         "follow-up)", "",
         f"{o['repeats']} splits of 66 butters to fit and 33 to test, 12 crossings of four "
         f"instruments, 5 properties, 60 cells. {v['cells_big_width']} cells have a fitted width of "
         f"{BIG_WIDTH:g} nm or more. Ratio = mean error of the choice over the mean error with "
         "no broadening (fraction 0); below 1 is better.", "",
         "## Ratio to no broadening", "",
         "| Choice of the fraction | Ratio, cells with a large width | Cells with an interval "
         "below 0 | Reading | Ratio, all 60 cells |", "|---|---|---|---|---|"]
    for rule in RULES + ("limit",):
        b, a = v["rules"][rule]["big"], v["rules"][rule]["all"]
        L.append(f"| {names[rule]} | {b['ratio']:.3f} | {100 * b['share_below']:.0f} % | "
                 f"{b['verdict']} | {a['ratio']:.3f} |")
    for f, r in v["fixed"].items():
        L.append(f"| Fixed fraction {float(f):g} | {r:.3f} | | | |")
    L += ["", "## Share of the choices that fall on each fraction (cells with a large width)", "",
          "| Choice | " + " | ".join(f"{f:g}" for f in o["fractions"]) + " |",
          "|---|" + "---|" * len(o["fractions"])]
    for rule in RULES + ("limit",):
        L.append(f"| {names[rule].split(':')[0]} | " + " | ".join(
            f"{100 * v['rules'][rule]['picked'][str(f)]:.0f} %" for f in o["fractions"]) + " |")
    if v["against_pds"]:
        pds = v["against_pds"]
        L += ["", "## Against PLS with piecewise direct standardisation on the same 8 standards",
              "", "Mean over the 60 cells of the mean error of the choice over that of PDS "
              "(below 1 is better), and the number of cells where the mean error is lower. "
              "These are plain means with no interval.", "",
              "| Method | Mean ratio to PDS | Cells with a lower mean error |", "|---|---|---|",
              f"| Ours, fraction 0 (first test) | {pds['ours']['ratio']:.3f} | "
              f"{pds['ours']['cells_lower']} of 60 |",
              f"| Ours, fraction chosen by rule S | {pds['S']['ratio']:.3f} | "
              f"{pds['S']['cells_lower']} of 60 |",
              f"| Ours, fraction chosen by rule L | {pds['L']['ratio']:.3f} | "
              f"{pds['L']['cells_lower']} of 60 |"]
    c = o.get("control")
    L += ["", "## Control", "",
          (f"The error with no broadening is within 1 % of the variant \"ours\" of the first test "
           f"in {c['cells_within_1_percent']} of {c['cells']} cells ({CONTROL_NEEDED} are "
           f"needed): {'held' if c['cells_within_1_percent'] >= CONTROL_NEEDED else 'not held'}.")
          if c else "The first test was not found, so no control was made.", "",
          f"Run time {o['seconds']:.0f} s.", ""]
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
