#!/usr/bin/env python
"""
Calibration transfer between a benchtop and three handheld near-infrared instruments (plan
item SP5, a real pair that differs in resolution).

The data
--------
The Padua butter set (Serva, Segato, Berzaghi and Cozzi, University of Padua, CC BY 4.0): 99
butters measured on a benchtop instrument (FOSS DS2500) and on three handheld instruments
(Aurora, JDSU and ISC), 1102-1600 nm on one grid of 2 nm, with moisture, fat and the fatty
acids measured by wet chemistry.  The file `Butter database.xlsx` is not part of the
repository; put it, as `Butter_database.xlsx`, into `benchmarks/cache/butter_nir/`
(https://researchdata.cab.unipd.it/1890/).

Why this set
------------
The corn and tablet sets of `run_calibration_transfer.py` were measured at the same
resolution, so the claim of plan item SP5 (that spectra of two instruments with different
resolution can be made to match by broadening, with the width fitted from the mean spectra
and no transfer standard) could be tested only on a simulated coarser instrument.  The grid
is the same here, but the optical bandwidth of a handheld instrument is not that of a
benchtop one.

What is run
-----------
All the models, variants and the reference of `run_calibration_transfer.py` are used as they
are (`one_split`, 12 crossings of four instruments, without the simulated part), on 20
random splits (66 butters to fit, 33 to test).  One variant is new: *widths fitted*.  The
difference in resolution of two instruments is fitted from their mean spectra with
`cmfqsar.spectrum.fit_width` (after the shift is removed and the means are put together); the
source spectra are broadened by the fitted width when the target is the coarser one, and the
target spectra when the source is the coarser one, so that both end at one width.  No
transfer standard and no property enters.

READING RULE AND EXPECTATIONS (written before the first run)
------------------------------------------------------------
The error is the root mean square error divided by the standard deviation of the property.
Five properties: moisture, fat, C16:0, C18:1 and the sum of the saturated fatty acids
(chosen before any run, for being the main ones).  A cell is one crossing (source ->
target, 12 of them) and one property: 60 cells.

"Ours" is the kernel ridge model on the slopes of the spectra, with the shift fitted and each
instrument centred (the standards-free route of the plan).  "Widths fitted" is ours with the
step above added.  The references are PLS on the plain spectra as measured, and PLS with
piecewise direct standardisation on 8 transfer standards (the better of its two forms).

A cell is "below" a reference when the 95 % bootstrap interval (over the splits) of the
difference in error (first minus second) lies below 0, "above" when it lies above 0, and
"within" otherwise.

Claim of the item, read in two parts:
  (a) ours against PLS with PDS on 8 standards: it is supported when ours is below or within
      in at least 40 of the 60 cells;
  (b) widths fitted against ours: the step helps when, over the cells whose crossing has a
      fitted width of 8 nm or more, the mean ratio of the errors (widths fitted / ours) is
      below 0.95 and at least half of those cells are below; it does nothing when the mean
      ratio is between 0.95 and 1.05; it hurts above 1.05.

Expectations:
  1. The fitted widths differ between the benchtop and the handhelds (at least 4 nm for the
     handheld that is coarsest) and are small (under 4 nm) between the handhelds.
  2. Within one instrument the error of moisture and fat is 0.6 or less.
  3. Crossing as measured is at least twice the error within the source.
  4. Centring each instrument at least halves the error of the crossing as measured.
  5. (a) is not supported: as in the corn set, about half of the cells are below or within.
  6. (b): the step helps only when the fitted width is large; with the 66 butters of a fit,
     the gain is smaller than 5 % on the whole.

Found after the first full run (nothing else was changed, and every other number of that run
stands): the width of the new step was fitted on mean spectra that had been centred, so the two
means were equal and the fitted width was zero in all 12 crossings; the step did nothing, and
part (b) was not tested.  The width is now fitted before the centring.  The same run also showed
that expectation 2 failed (see the table): the models do not predict fat and the fatty acids
within one instrument.

Usage
-----
    python benchmarks/run_butter_transfer.py            # about 30 minutes, then the table
    python benchmarks/run_butter_transfer.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar import spectrum as SP            # noqa: E402
import run_calibration_transfer as RCT        # noqa: E402
import run_spectra_measured as M              # noqa: E402

CACHE = os.path.join(HERE, "cache", "butter_nir", "Butter_database.xlsx")
RESULTS = os.path.join(HERE, "results", "butter_transfer")
INSTRUMENTS = ("DS2500", "Aurora", "ISC", "JDSU")
LABELS = {"DS2500": "benchtop DS2500", "Aurora": "handheld Aurora", "ISC": "handheld ISC",
          "JDSU": "handheld JDSU"}
PROPERTIES = ("Moisture (%)", "Fat (%)", "C16:0 (%)", "C18:1 (%)", "S SFA (%)")
FIT = 66
REPEATS = 20
SEED = 20261218
WIDTH_STEP = "widths fitted"
BIG_WIDTH = 8.0                  # nm: the fitted width from which (b) is read
NEEDED = 40


def log(msg: str) -> None:
    print(msg, flush=True)


def load(path: str = CACHE) -> dict:
    """The four instruments on one grid, matched by sample ID, and the properties."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets = {}
    for name in INSTRUMENTS + ("Chemichal",):
        rows = list(wb[name].iter_rows(values_only=True))
        sheets[name] = rows
    ids = [r[0] for r in sheets["Chemichal"][1:]]
    x = np.array([float(v) for v in sheets["DS2500"][0][1:]])
    spectra = []
    for name in INSTRUMENTS:
        head = sheets[name][0]
        if np.any(np.array([float(v) for v in head[1:]]) != x):
            raise ValueError(f"{name}: another wavelength grid")
        by_id = {r[0]: [float(v) for v in r[1:]] for r in sheets[name][1:]}
        spectra.append(np.array([by_id[i] for i in ids]))
    head = list(sheets["Chemichal"][0])
    cols = [head.index(p) for p in PROPERTIES]
    Y = np.array([[float(r[c]) for c in cols] for r in sheets["Chemichal"][1:]])
    return {"x": x, "S": np.array(spectra), "Y": Y, "ids": ids}


def widths_fitted(S: np.ndarray, Y: np.ndarray, x: np.ndarray, fit_idx: np.ndarray,
                  test_idx: np.ndarray, folds) -> dict:
    """The new step for kernel ridge on the slopes, for every crossing and property.

    The fitted shift is removed and the target is centred on the source (as in the variant
    "shift fitted, each instrument centred"); the width difference of the two mean spectra is
    fitted, and the coarser instrument is left as it is while the finer one is broadened by
    that width.  Returns {crossing: {property index: error}} and the fitted widths."""
    step = float(x[1] - x[0])
    k = len(S)
    out: dict = {"error": {}, "width": {}}
    cache: dict = {}
    for a in range(k):
        for b in range(k):
            if a == b:
                continue
            Xs, Xt = S[a][fit_idx], S[b][test_idx]
            shift = SP.fit_shift(Xs.mean(axis=0), Xt.mean(axis=0), x, RCT.MAX_SHIFT)
            shifted = SP.shifted(Xt, x, -shift)
            # the width is fitted before the centring: after it the two mean spectra are equal
            signed, _ = SP.fit_width(Xs.mean(axis=0), shifted.mean(axis=0), x,
                                     RCT.TRIED_WIDTHS)
            moved = shifted - shifted.mean(axis=0) + Xs.mean(axis=0)
            key = f"{a}->{b}"
            out["width"][key] = signed
            if signed > 0:                  # the target is the coarser one: broaden the source
                Xs_use, Xt_use = SP.smoothed(Xs, step, signed), moved
            elif signed < 0:                # the source is the coarser one: broaden the target
                Xs_use, Xt_use = Xs, SP.smoothed(moved, step, -signed)
            else:
                Xs_use, Xt_use = Xs, moved
            Xt_use = Xt_use - Xt_use.mean(axis=0) + Xs_use.mean(axis=0)
            for p in range(Y.shape[1]):
                ck = (a, p, round(signed, 6))
                if ck not in cache:
                    cache[ck] = RCT.fitted(Xs_use, Y[fit_idx, p], step, "slope", "kernel",
                                           folds, RCT.WIDTHS)
                f = cache[ck]
                out["error"].setdefault(key, {})[p] = RCT.rmse(RCT.predict(f, Xt_use),
                                                               Y[test_idx, p])
    return out


def run(results: str = RESULTS, repeats: int = REPEATS) -> dict:
    t0 = time.time()
    d = load()
    x, S, Y = d["x"], d["S"], d["Y"]
    n = S.shape[1]
    out = {"samples": n, "points": len(x), "range_nm": [float(x[0]), float(x[-1])],
           "instruments": list(INSTRUMENTS), "properties": list(PROPERTIES),
           "property_sd": [float(v) for v in Y.std(axis=0)], "fit": FIT, "test": n - FIT,
           "repeats": repeats, "difference": {}}
    for a in range(len(S)):
        for b in range(a + 1, len(S)):
            out["difference"][f"{a}->{b}"] = RCT.difference(S[a], S[b], x)
    rng = np.random.default_rng(SEED)
    lists: dict = {}
    widths: dict = {}
    extra: dict = {}
    for r in range(repeats):
        order = rng.permutation(n)
        fit_idx, test_idx = np.sort(order[:FIT]), np.sort(order[FIT:])
        one = RCT.one_split(S, Y, x, fit_idx, test_idx, rng, coarser=())
        folds = [np.sort(f) for f in np.array_split(rng.permutation(len(fit_idx)), RCT.FOLDS)]
        w = widths_fitted(S, Y, x, fit_idx, test_idx, folds)
        for key, by_p in w["error"].items():
            for p, e in by_p.items():
                one["crossing"][key][p]["kernel"]["slope"][WIDTH_STEP] = e
        for key, v in w["width"].items():
            widths.setdefault(key, []).append(v)
        RCT._collect(lists, {k: v for k, v in one.items() if k in ("within", "crossing")})
        log(f"  split {r + 1} of {repeats}, {time.time() - t0:.0f} s")
    out["gate"] = RCT.gate(lists["crossing"], PROPERTIES)
    out["within_comparison"] = RCT.within_comparison(lists["within"], PROPERTIES)
    out["fitted_width_nm"] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v))}
                              for k, v in widths.items()}
    # the new step against ours, for every crossing and property
    step = {}
    for key, by_p in lists["crossing"].items():
        for p, name in enumerate(PROPERTIES):
            node = by_p[str(p)]["kernel"]["slope"]
            ours = np.array(node[RCT.OURS[2]])
            new = np.array(node[WIDTH_STEP])
            iv = M.mean_difference(new, ours, seed=SEED)
            step[f"{key}|{name}"] = {
                "ours": float(ours.mean()), "widths_fitted": float(new.mean()),
                "ratio": float(new.mean() / ours.mean()), "difference": iv,
                "fitted_width_nm": out["fitted_width_nm"][key]["mean"]}
    out["step"] = step
    out["crossing_summary"] = RCT._summarise(lists["crossing"])
    out["within_summary"] = RCT._summarise(lists["within"])
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "butter_transfer.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


# --------------------------------------------------------------------------- #
def _where(iv: dict) -> str:
    return "below" if iv["high"] < 0 else "above" if iv["low"] > 0 else "within"


def verdicts(o: dict) -> dict:
    """The two parts of the claim, read by the rule of the module text."""
    sd = o["property_sd"]
    count = {"below": 0, "within": 0, "above": 0}
    plain = {"below": 0, "within": 0, "above": 0}
    for key, g in o["gate"].items():
        pds = g["ours_minus_pls_with_pds"]
        count[_where(pds)] += 1
        plain[_where(g["ours_minus_pls_as_measured"])] += 1
    big = [v for v in o["step"].values() if abs(v["fitted_width_nm"]) >= BIG_WIDTH]
    ratio_big = float(np.mean([v["ratio"] for v in big])) if big else float("nan")
    below_big = float(np.mean([_where(v["difference"]) == "below" for v in big])) if big else 0.0
    ratio_all = float(np.mean([v["ratio"] for v in o["step"].values()]))
    if big and ratio_big < 0.95 and below_big >= 0.5:
        part_b = "helps"
    elif big and ratio_big > 1.05:
        part_b = "hurts"
    else:
        part_b = "does nothing" if big else "no crossing has a fitted width of 8 nm or more"
    return {"pds": count, "plain": plain, "part_a_supported":
            count["below"] + count["within"] >= NEEDED, "cells_big_width": len(big),
            "ratio_big": ratio_big, "share_below_big": below_big, "ratio_all": ratio_all,
            "part_b": part_b}


def report(results: str = RESULTS) -> str:
    with open(os.path.join(results, "butter_transfer.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    names = [LABELS[i] for i in o["instruments"]]
    sd = o["property_sd"]
    v = verdicts(o)
    L = ["# Butter: calibration transfer between a benchtop and three handheld instruments (SP5)",
         "", f"{o['samples']} butters, {o['fit']} to fit and {o['test']} to test in every one of "
         f"{o['repeats']} splits; {o['points']} points, {o['range_nm'][0]:.0f} to "
         f"{o['range_nm'][1]:.0f} nm. Errors are the root mean square error divided by the "
         "standard deviation of the property.", "",
         "## What differs between two instruments (fitted on the mean spectra)", "",
         "| Pair | Shift of the axis (nm) | Difference in width (nm) | "
         "Difference per sample, rms | After the mean difference | "
         "After offset, gain and slope per sample |", "|---|---|---|---|---|---|"]
    for key, d in o["difference"].items():
        a, b = (int(i) for i in key.split("->"))
        L.append(f"| {names[a]} and {names[b]} | {d['shift_nm']:.2f} | "
                 f"{d['width_difference_nm']:.1f} | {d['difference']:.4f} | "
                 f"{d['after_the_mean_difference']:.4f} | "
                 f"{d['after_offset_gain_and_slope_per_sample']:.4f} |")
    L += ["", "A positive width means that the second instrument is the coarser one.", "",
          "## Within one instrument (kernel ridge on the slopes, as measured)", "",
          "| Instrument | " + " | ".join(o["properties"]) + " |",
          "|---|" + "---|" * len(o["properties"])]
    for a, name in enumerate(names):
        cells = []
        for p, prop in enumerate(o["properties"]):
            w = o["within_comparison"][f"{a}|{prop}"]
            cells.append(f"{w['kernel_slope']:.3f}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "## Crossing, averaged over the 12 crossings (error / sd)", "",
          "| Property | PLS as measured | Ours: centred, shift fitted | Ours with widths "
          "fitted | PLS with PDS, 8 standards | PLS with PDS, 16 standards |",
          "|---|---|---|---|---|---|"]
    for p, prop in enumerate(o["properties"]):
        keys = [k for k in o["gate"] if k.endswith("|" + prop)]
        steps = [s for k, s in o["step"].items() if k.endswith("|" + prop)]
        L.append(f"| {prop} | {np.mean([o['gate'][k]['pls_as_measured'] for k in keys]) / sd[p]:.3f}"
                 f" | {np.mean([o['gate'][k]['ours'] for k in keys]) / sd[p]:.3f} | "
                 f"{np.mean([s['widths_fitted'] for s in steps]) / sd[p]:.3f} | "
                 f"{np.mean([o['gate'][k]['pls_with_pds'] for k in keys]) / sd[p]:.3f} | "
                 f"{np.mean([o['gate'][k]['pls_with_pds_more_standards'] for k in keys]) / sd[p]:.3f} |")
    L += ["", "## Fitted difference in width for every crossing (nm, mean over the splits)", "",
          "| Source to target | Width |", "|---|---|"]
    for key, w in o["fitted_width_nm"].items():
        a, b = (int(i) for i in key.split("->"))
        L.append(f"| {names[a]} to {names[b]} | {w['mean']:+.1f} (sd {w['sd']:.1f}) |")
    L += ["", "## The two parts of the claim", "",
          f"(a) Ours against PLS with PDS on 8 standards, 60 cells: {v['pds']['below']} below, "
          f"{v['pds']['within']} within, {v['pds']['above']} above; "
          f"{NEEDED} or more below or within are needed: "
          f"{'supported' if v['part_a_supported'] else 'not supported'}.",
          f"Against PLS as measured: {v['plain']['below']} below, {v['plain']['within']} within, "
          f"{v['plain']['above']} above.", "",
          f"(b) Widths fitted against ours: {v['cells_big_width']} cells have a fitted width of "
          f"{BIG_WIDTH:g} nm or more; the mean ratio of the errors there is "
          f"{v['ratio_big']:.3f} and {100 * v['share_below_big']:.0f} % of those cells are "
          f"below; over all 60 cells the mean ratio is {v['ratio_all']:.3f}. The step "
          f"{v['part_b']}.", "", f"Run time {o['seconds']:.0f} s.", ""]
    text = "\n".join(L)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--report", action="store_true", help="only write the table")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    a = ap.parse_args(argv)
    if not a.report:
        run(repeats=a.repeats)
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
