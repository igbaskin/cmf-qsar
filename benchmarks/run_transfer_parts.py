#!/usr/bin/env python
"""
Two open parts of calibration transfer (plan item SP5): the number of target samples that the
centring needs, and the glass standards of the corn set.

Background
----------
A model fitted on the spectra of one instrument (the source) reads the spectra of another (the
target).  ``benchmarks/run_calibration_transfer.py`` found that the repair without transfer
standards is to centre each instrument: the mean spectrum of the target samples is replaced by
the mean spectrum of the fit samples.  It also found that this step has a cost, because it
assumes that the two groups of samples have the same mean property.  Two parts were left open.

Part A.  The cost of the centring against the number of target samples
----------------------------------------------------------------------
A batch of ``m`` target samples is centred with its own mean spectrum and then predicted.
If the model is otherwise right, the error of a sample of the batch is the difference of the
mean property of the fit samples and of the batch, plus the residual of the sample minus the
mean residual of the batch.  So the squared error is expected to be

    E(m)^2 = (1 - 1/m) e^2 + s^2 (1/m + 1/n_fit)

with ``s`` the standard deviation of the property, ``n_fit`` the number of fit samples and
``e`` the residual error of the transferred model.  ``e`` is not known; it is taken from the
measured error at the largest ``m``, and the formula is then tested at every smaller ``m``.

Sets: the corn set (80 samples, three instruments, four properties; 40 samples to fit, 40 as
the target; m = 2, 5, 10, 20, 40) and the tablet set (655 tablets, two instruments, the assay,
600 to 1600 nm; 155 to fit, 500 as the target; m = 2, 5, 10, 20, 40, 80, 160, 320, 500).  The
model is kernel ridge regression on the slopes of the spectra, the route of the earlier
benchmark.  Twenty splits; for every m below the largest, twenty random batches per split.
The reference is PLS on the plain spectra with piecewise direct standardisation (PDS) from 8
transfer standards, which are samples measured on both instruments.

Part B.  The glass standards of the corn set
--------------------------------------------
The corn file holds spectra of glass standards on every instrument (3 on m5, 4 on mp5 and on
mp6).  The file does not say which glass is which, so the mean glass spectrum of an instrument
is used.  Two corrections of the target spectra are made from the glass alone, with no corn
sample measured on both instruments:

``glass difference``       the target spectrum plus the mean glass of the source minus the mean
                           glass of the target.
``glass offset and gain``  the target spectrum times ``c1`` plus ``c0``, with ``c0`` and ``c1``
                           from the least-squares line of the source glass against the target
                           glass over the wavelengths.

They are compared with the spectra as measured, with the mean difference of 8 corn standards,
and with the centring.  60 corn samples to fit and 20 as the target, as in the earlier
benchmark; kernel ridge on the slopes and PLS on the plain spectra; twenty splits.

Reading rule (written before the first fit)
-------------------------------------------
Errors are root-mean-square errors divided by the standard deviation of the property, and are
means over the twenty splits.  A cell is one ordered pair of instruments and one property.

Part A.
- *The formula holds* in a cell if the predicted error is within 10 % of the measured error
  at every m below the largest.  The formula holds on a set if it holds in at least 80 % of
  the cells.
- *The number of samples needed* in a cell is the smallest m at which the measured error is
  within 5 % of the error at the largest m.
- *The centring reaches PDS* in a cell at a given m if its error is not above the error of PLS
  with PDS from 8 standards.

Part B.
- *The glass helps* in a cell if the glass difference gives a lower error than the spectra as
  measured.  *The glass replaces corn standards* in a cell if its error is at most 1.1 times
  the error with the mean difference of 8 corn standards.  Each is said of the corn set if it
  is true in at least 16 of the 24 cells, for the kernel on the slopes.

Expectations (written before the first fit)
-------------------------------------------
1. The formula holds on both sets.
2. Corn: the number of samples needed is 40 (the largest) in more than half of the cells,
   because 1/m is still large at 20.  Tablets: it is 80 or less in both cells.
3. Tablets: the centring does not reach PDS at any m.  Corn: it reaches PDS at m = 40 in at
   least half of the cells.
4. The glass helps (16 of 24 cells or more) for the kernel on the slopes.
5. The glass does not replace corn standards: glass is another material, and the earlier
   benchmark found that the difference of two instruments on corn is mostly a difference of
   the mean spectrum, which depends on how the sample is presented.
6. The glass offset and gain is worse than the glass difference in more than half of the
   cells: the line is fitted at the absorbance of glass (0.04 to 0.44) and used at the
   absorbance of corn (up to 0.88).

Result of the run (24 December 2026)
-----------------------------------
Part A.  The formula holds in every cell of both sets (24 of 24 and 2 of 2).  Mean error of
the corn cells for m = 2, 5, 10, 20, 40: measured 0.807, 0.656, 0.592, 0.557, 0.539; formula
0.809, 0.654, 0.592, 0.557, 0.539.  Tablets for m = 2 to 500: measured 0.775, 0.535, 0.464,
0.404, 0.374, 0.359, 0.349, 0.344, 0.343; formula 0.749, 0.542, 0.452, 0.400, 0.371, 0.356,
0.348, 0.344, 0.343.  Samples needed (within 5 % of the largest batch): corn 20 in 12 cells,
40 in 6, 10 or 5 in 6; tablets 160 and 80.  The centring reaches PLS with PDS from 8 standards
(corn 0.584, tablets 0.406 on these splits) in 19 of 24 corn cells, in most of them from 5 to
20 samples, and never for the protein in 4 of 6 pairs; on the tablets from 80 and from 20.

Part B.  The glass difference has the direction of the mean corn difference (cosine 0.986 to
0.998) and is 1.3 to 1.4 times as large for the pairs with m5.  Mean error of the kernel on the
slopes: as measured 2.109, glass difference 1.855, glass offset and gain 2.114, 8 corn
standards 0.498, centred 0.531.  The glass difference is below as measured in 13 of 24 cells
(16 asked) and within 1.1 times the corn standards in 0 of 24.  So the glass standards neither
help by the rule nor replace corn standards.

Expectations: 1 held.  2 failed (corn: 40 in 6 of 24 cells; tablets: 160 in one cell).
3: the tablet part failed (the centring reaches PDS), the corn part held (19 of 24).
4 failed.  5 held.  6 held (13 of 24).

Usage
-----
    python benchmarks/prepare_calibration_transfer.py             # the sets, once
    python benchmarks/run_transfer_parts.py
    python benchmarks/run_transfer_parts.py --report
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

import prepare_calibration_transfer as PREP  # noqa: E402
import run_calibration_transfer as CT        # noqa: E402

RESULTS = os.path.join(HERE, "results", "transfer_parts")
SEED = 20261224
REPEATS = 20
DRAWS = 20
N_STANDARDS = 8
OURS = ("kernel", "slope")
REFERENCE = ("pls", "plain")
PART_A = {"corn": {"fit": 40, "m": (2, 5, 10, 20, 40)},
          "tablets": {"fit": 155, "m": (2, 5, 10, 20, 40, 80, 160, 320, 500)}}
GLASS_FIT = 60
GLASS_VARIANTS = ("as measured", "glass difference", "glass offset and gain",
                  "mean difference of 8 corn standards", "each instrument centred")
TOLERANCE, NEAR, SHARE, REPLACE = 0.10, 0.05, 0.80, 1.10


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Part A
# --------------------------------------------------------------------------- #
def predicted_error(m: Sequence[float], e: float, s: float, n_fit: int) -> np.ndarray:
    """The expected error of a centred batch of `m` samples (the formula of the docstring)."""
    m = np.asarray(m, float)
    return np.sqrt((1.0 - 1.0 / m) * e ** 2 + s ** 2 * (1.0 / m + 1.0 / n_fit))


def residual_from(error: float, m: float, s: float, n_fit: int) -> float:
    """The residual error ``e`` that gives `error` at batch size `m` (the formula inverted);
    0 if the formula cannot give so small an error."""
    e2 = (error ** 2 - s ** 2 * (1.0 / m + 1.0 / n_fit)) / (1.0 - 1.0 / m)
    return float(np.sqrt(max(e2, 0.0)))


def centred_batches(fit: dict, mean_fit: np.ndarray, Xt: np.ndarray, y: np.ndarray, m: int,
                    draws: int, rng) -> float:
    """The error of batches of `m` target samples, each centred with its own mean spectrum."""
    n = len(y)
    if m >= n:
        return CT.rmse(CT.predict(fit, Xt - Xt.mean(axis=0) + mean_fit), y)
    total = 0.0
    for _ in range(draws):
        i = rng.choice(n, m, replace=False)
        p = CT.predict(fit, Xt[i] - Xt[i].mean(axis=0) + mean_fit)
        total += float(np.mean((p - y[i]) ** 2))
    return float(np.sqrt(total / draws))


def pds_error(fit: dict, S_a: np.ndarray, S_b: np.ndarray, Y: np.ndarray, fit_idx: np.ndarray,
              test_idx: np.ndarray, n_standards: int = N_STANDARDS) -> float:
    """The error of a model of instrument a on the test spectra of instrument b after PDS
    from `n_standards` fit samples (chosen by the rule of Kennard and Stone)."""
    std = fit_idx[CT.kennard_stone(S_a[fit_idx], n_standards)]
    loo = CT.pds_leave_one_out(S_a[std], S_b[std])
    half, rank = CT.pds_chosen(fit, Y[std], loo)
    pds = CT.pds_fit(S_a[std], S_b[std], half, rank)
    return CT.rmse(CT.predict(fit, CT.pds_apply(pds, S_b[test_idx])), Y[test_idx])


def part_a_set(which: str, repeats: int = REPEATS, draws: int = DRAWS) -> dict:
    d = PREP.load(which)
    spec = CT.SETS[which]
    x, S = CT.cut(d, *spec["range"])
    names = [str(n) for n in d["property_names"]]
    Y = d["properties"][:, [names.index(p) for p in spec["properties"]]]
    sd = Y.std(axis=0)
    n, k, step = S.shape[1], len(S), float(x[1] - x[0])
    n_fit, ms = PART_A[which]["fit"], PART_A[which]["m"]
    rng = np.random.default_rng(SEED + (0 if which == "corn" else 1))
    cells: Dict[str, dict] = {}
    t0 = time.time()
    for r in range(repeats):
        order = rng.permutation(n)
        fit_idx, test_idx = np.sort(order[:n_fit]), np.sort(order[n_fit:])
        folds = [np.sort(f) for f in np.array_split(rng.permutation(n_fit), CT.FOLDS)]
        for a in range(k):
            for p in range(Y.shape[1]):
                ours = CT.fitted(S[a][fit_idx], Y[fit_idx, p], step, OURS[1], OURS[0], folds)
                ref = CT.fitted(S[a][fit_idx], Y[fit_idx, p], step, REFERENCE[1],
                                REFERENCE[0], folds)
                mean_fit = S[a][fit_idx].mean(axis=0)
                for b in range(k):
                    if a == b:
                        continue
                    c = cells.setdefault(f"{a}->{b}|{p}", {"centred": {m: [] for m in ms},
                                                           "as measured": [], "pds": []})
                    y = Y[test_idx, p]
                    Xt = S[b][test_idx]
                    for m in ms:
                        c["centred"][m].append(
                            centred_batches(ours, mean_fit, Xt, y, m, draws, rng) / sd[p])
                    c["as measured"].append(CT.rmse(CT.predict(ours, Xt), y) / sd[p])
                    c["pds"].append(pds_error(ref, S[a], S[b], Y[:, p], fit_idx, test_idx)
                                    / sd[p])
        log(f"  part A, {which}: split {r + 1} of {repeats}, {time.time() - t0:.0f} s")
    out = {"fit": n_fit, "target": n - n_fit, "m": list(ms), "cells": {},
           "instruments": [str(i) for i in d["instruments"]],
           "properties": list(spec["properties"])}
    for key, c in cells.items():
        measured = [float(np.mean(c["centred"][m])) for m in ms]
        e = residual_from(measured[-1], ms[-1], 1.0, n_fit)
        formula = [float(v) for v in predicted_error(ms, e, 1.0, n_fit)]
        ratio = [f / v for f, v in zip(formula, measured)]
        pds = float(np.mean(c["pds"]))
        out["cells"][key] = {
            "measured": measured, "formula": formula, "residual": e,
            "holds": bool(all(abs(q - 1.0) <= TOLERANCE for q in ratio[:-1])),
            "needed": int(next(m for m, v in zip(ms, measured)
                               if v <= (1.0 + NEAR) * measured[-1])),
            "as_measured": float(np.mean(c["as measured"])), "pds": pds,
            "reaches_pds_at": next((int(m) for m, v in zip(ms, measured) if v <= pds), None)}
    held = [c["holds"] for c in out["cells"].values()]
    out["formula_holds_share"] = float(np.mean(held))
    out["formula_holds"] = bool(np.mean(held) >= SHARE)
    return out


# --------------------------------------------------------------------------- #
# Part B
# --------------------------------------------------------------------------- #
def glass_corrections(glass_source: np.ndarray, glass_target: np.ndarray) -> dict:
    """What the glass standards of two instruments give: the difference of the mean glass
    spectra, and the line ``source = c0 + c1 * target`` over the wavelengths."""
    gs, gt = glass_source.mean(axis=0), glass_target.mean(axis=0)
    c1, c0 = np.polyfit(gt, gs, 1)
    return {"difference": gs - gt, "c0": float(c0), "c1": float(c1)}


def glass_rows(variant: str, Xt: np.ndarray, corr: dict, mean_fit: np.ndarray,
               standards_difference: np.ndarray) -> np.ndarray:
    """The target spectra as the model reads them under one of :data:`GLASS_VARIANTS`."""
    if variant == "glass difference":
        return Xt + corr["difference"]
    if variant == "glass offset and gain":
        return corr["c0"] + corr["c1"] * Xt
    if variant == "mean difference of 8 corn standards":
        return Xt + standards_difference
    if variant == "each instrument centred":
        return Xt - Xt.mean(axis=0) + mean_fit
    return Xt


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def part_b(repeats: int = REPEATS) -> dict:
    d = PREP.load("corn")
    spec = CT.SETS["corn"]
    keep = (d["wavelength"] >= spec["range"][0]) & (d["wavelength"] <= spec["range"][1])
    x, S = d["wavelength"][keep], d["spectra"][:, :, keep]
    names = [str(n) for n in d["property_names"]]
    Y = d["properties"][:, [names.index(p) for p in spec["properties"]]]
    sd = Y.std(axis=0)
    inst = [str(i) for i in d["instruments"]]
    glass = [d[f"standards_{i}"][:, keep] for i in inst]
    n, k, step = S.shape[1], len(S), float(x[1] - x[0])
    out = {"fit": GLASS_FIT, "target": n - GLASS_FIT, "instruments": inst,
           "properties": list(spec["properties"]), "glass": {}, "cells": {}}
    for a in range(k):
        for b in range(k):
            if a != b:
                corr = glass_corrections(glass[a], glass[b])
                corn = (S[a] - S[b]).mean(axis=0)
                out["glass"][f"{a}->{b}"] = {
                    "c0": corr["c0"], "c1": corr["c1"],
                    "cosine_with_the_corn_difference": cosine(corr["difference"], corn),
                    "rms_glass_difference": float(np.sqrt(np.mean(corr["difference"] ** 2))),
                    "rms_corn_difference": float(np.sqrt(np.mean(corn ** 2)))}
    rng = np.random.default_rng(SEED + 2)
    lists: Dict[str, dict] = {}
    t0 = time.time()
    for r in range(repeats):
        order = rng.permutation(n)
        fit_idx, test_idx = np.sort(order[:GLASS_FIT]), np.sort(order[GLASS_FIT:])
        folds = [np.sort(f) for f in np.array_split(rng.permutation(GLASS_FIT), CT.FOLDS)]
        for a in range(k):
            mean_fit = S[a][fit_idx].mean(axis=0)
            std = fit_idx[CT.kennard_stone(S[a][fit_idx], N_STANDARDS)]
            for p in range(Y.shape[1]):
                fits = {model: CT.fitted(S[a][fit_idx], Y[fit_idx, p], step, form, model, folds)
                        for model, form in (OURS, REFERENCE)}
                for b in range(k):
                    if a == b:
                        continue
                    corr = glass_corrections(glass[a], glass[b])
                    diff = (S[a][std] - S[b][std]).mean(axis=0)
                    cell = lists.setdefault(f"{a}->{b}|{p}", {})
                    for model, f in fits.items():
                        for variant in GLASS_VARIANTS:
                            rows = glass_rows(variant, S[b][test_idx], corr, mean_fit, diff)
                            cell.setdefault(model, {}).setdefault(variant, []).append(
                                CT.rmse(CT.predict(f, rows), Y[test_idx, p]) / sd[p])
        log(f"  part B: split {r + 1} of {repeats}, {time.time() - t0:.0f} s")
    for key, cell in lists.items():
        out["cells"][key] = {model: {v: float(np.mean(e)) for v, e in by.items()}
                             for model, by in cell.items()}
    out["counts"] = {}
    for model in (OURS[0], REFERENCE[0]):
        c = [cell[model] for cell in out["cells"].values()]
        out["counts"][model] = {
            "cells": len(c),
            "glass_helps": int(sum(v["glass difference"] < v["as measured"] for v in c)),
            "glass_replaces": int(sum(
                v["glass difference"] <= REPLACE * v["mean difference of 8 corn standards"]
                for v in c)),
            "gain_worse_than_difference": int(sum(
                v["glass offset and gain"] > v["glass difference"] for v in c)),
            "mean": {v: float(np.mean([q[v] for q in c])) for v in GLASS_VARIANTS}}
    return out


# --------------------------------------------------------------------------- #
# The run and the report
# --------------------------------------------------------------------------- #
def run(results: str = RESULTS, repeats: int = REPEATS) -> dict:
    out = {"repeats": repeats, "draws": DRAWS,
           "part_a": {which: part_a_set(which, repeats) for which in PART_A},
           "part_b": part_b(repeats)}
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "transfer_parts.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def _cell_name(key: str, s: dict) -> Tuple[str, str]:
    pair, p = key.split("|")
    a, b = pair.split("->")
    return f"{s['instruments'][int(a)]} to {s['instruments'][int(b)]}", s["properties"][int(p)]


def report(results: str = RESULTS) -> str:
    with open(os.path.join(results, "transfer_parts.json"), encoding="utf-8") as fh:
        r = json.load(fh)
    L = ["# Two open parts of calibration transfer", "",
         f"Errors are root-mean-square errors divided by the standard deviation of the "
         f"property, means over {r['repeats']} splits.", "",
         "## Part A. The centring against the number of target samples", ""]
    for which, s in r["part_a"].items():
        ms = s["m"]
        cells = s["cells"]
        L += [f"### {which.capitalize()}: {s['fit']} samples to fit, {s['target']} as the target",
              "",
              "Mean over the cells (ordered pairs of instruments and properties).", "",
              "| target samples in a batch, m | " + " | ".join(str(m) for m in ms) + " |",
              "|---|" + "---|" * len(ms),
              "| measured error of the centred batch | " + " | ".join(
                  f"{np.mean([c['measured'][i] for c in cells.values()]):.3f}"
                  for i in range(len(ms))) + " |",
              "| error from the formula | " + " | ".join(
                  f"{np.mean([c['formula'][i] for c in cells.values()]):.3f}"
                  for i in range(len(ms))) + " |", "",
              f"As measured, not centred: {np.mean([c['as_measured'] for c in cells.values()]):.3f}. "
              f"PLS with PDS from 8 standards: {np.mean([c['pds'] for c in cells.values()]):.3f}.",
              "",
              "| instruments | property | residual error e | formula within 10 % at every "
              "smaller m | samples needed | PLS with PDS | m at which the centring reaches PDS |",
              "|---|---|---|---|---|---|---|"]
        for key, c in cells.items():
            pair, prop = _cell_name(key, s)
            reach = c["reaches_pds_at"]
            L.append(f"| {pair} | {prop} | {c['residual']:.3f} | "
                     f"{'yes' if c['holds'] else 'no'} | {c['needed']} | {c['pds']:.3f} | "
                     f"{reach if reach is not None else 'never'} |")
        L += ["", f"The formula holds in {100 * s['formula_holds_share']:.0f} % of the cells "
                  f"(80 % asked): {'holds' if s['formula_holds'] else 'does not hold'} on "
                  f"this set.", ""]
    b = r["part_b"]
    L += ["## Part B. The glass standards of the corn set", "",
          f"{b['fit']} samples to fit, {b['target']} as the target.", "",
          "| instruments | cosine of the glass difference with the mean corn difference | "
          "size of the glass difference (rms) | size of the corn difference (rms) | "
          "line of the glasses: offset, gain |",
          "|---|---|---|---|---|"]
    for pair, g in b["glass"].items():
        a, c = pair.split("->")
        L.append(f"| {b['instruments'][int(a)]} to {b['instruments'][int(c)]} | "
                 f"{g['cosine_with_the_corn_difference']:+.3f} | "
                 f"{g['rms_glass_difference']:.4f} | {g['rms_corn_difference']:.4f} | "
                 f"{g['c0']:+.4f}, {g['c1']:.4f} |")
    names = {"kernel": "kernel ridge on the slopes", "pls": "PLS on the plain spectra"}
    L += ["", "Mean error over the 24 cells.", "",
          "| model | " + " | ".join(GLASS_VARIANTS) + " |",
          "|---|" + "---|" * len(GLASS_VARIANTS)]
    for model, c in b["counts"].items():
        L.append(f"| {names[model]} | " +
                 " | ".join(f"{c['mean'][v]:.3f}" for v in GLASS_VARIANTS) + " |")
    L += ["", "| model | cells where the glass difference is below as measured | cells where "
              "it is within 1.1 times the corn standards | cells where offset and gain is "
              "worse than the difference |", "|---|---|---|---|"]
    for model, c in b["counts"].items():
        L.append(f"| {names[model]} | {c['glass_helps']} of {c['cells']} | "
                 f"{c['glass_replaces']} of {c['cells']} | "
                 f"{c['gain_worse_than_difference']} of {c['cells']} |")
    k = b["counts"]["kernel"]
    L += ["", f"The glass helps (16 cells asked): {'yes' if k['glass_helps'] >= 16 else 'no'}. "
              f"The glass replaces corn standards (16 cells asked): "
              f"{'yes' if k['glass_replaces'] >= 16 else 'no'}."]
    text = "\n".join(L) + "\n"
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--report", action="store_true", help="print the table of a stored run")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    args = ap.parse_args(argv)
    if not args.report:
        run(repeats=args.repeats)
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
