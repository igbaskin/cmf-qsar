#!/usr/bin/env python
"""
Is a catalytic curve a thing to model as a whole? Plan item EC9, on the electrodes of the Open
Catalyst Experiments 2024 (OCx24).

Question
--------
A catalyst is a curve, not a number: the voltage and the product shares are measured at five
current densities (50, 100, 150, 200 and 300 mA per cm2). Item EC9 proposes one model for the whole
curve: a product kernel over catalysts and over the current density. Two things have to be true
for that to be worth building.

* The product kernel has to model the curve better than separate models for each current
  density (part A).
* The kernel over catalysts has to gain from the crystal structure of the film, over a
  reference that knows only the composition (part B).

The set (``prepare_ocx24.py``)
------------------------------
56 electrodes of 52 compositions. Each electrode has a curve and an X-ray diffraction (XRD) fit to
known crystal phases with Rwp below 40. The set is small because the structures of 136 other
electrodes could not be fetched (the databases COD and OQMD did not answer). The gate below is
therefore read on a small set, and the intervals are wide.
The potential is not controlled in this experiment; the current is. The "curve" is the voltage and
the Faradaic efficiency (the share of the charge that went to a product) against the current
density. The efficiency of ethylene is not used: it is 0.8 on average (standard deviation 3.4), so
almost all electrodes make none.

Targets
-------
**voltage** (full cell, V), **efficiency of hydrogen** and **efficiency of carbon monoxide**
(both in per cent). Three targets, so the multiplicity is three.

The folds
---------
Every fold holds out whole compositions with all their electrodes: five folds, repeated three
times. The second set of folds uses another random seed. Intervals resample compositions.

The models
----------
Every model is a Gaussian kernel ridge regression whose kernel is the product of a kernel over
catalysts and a kernel over log current density (three widths). The width of each kernel and the
ridge are chosen by the evidence on the training points.

* **composition (reference)** -- the kernel over catalysts is a Gaussian kernel on the measured
  (XRF) composition: the shares of the elements that occur in at least 5 electrodes, the mean and
  the spread of the Pauling electronegativity, the mean covalent radius, the mean atomic number and
  the number of elements. This is the reference: it knows the two or three metals and nothing about
  their structure.
* **fields** -- the periodic autocorrelation of the fitted phases (the fields of item M1:
  electrostatic, steric, electronegativity; distance channels up to 8 A), the rows of the phases
  weighted by their weights in the XRD fit, a cosine kernel turned into Gaussian kernels of
  several widths.
* **composition + fields** -- the average of the two kernels over catalysts.
* **mean curve** -- the mean of the training electrodes at each current density.

Part A: a new current density
-----------------------------
All models are fitted on the electrodes of the training folds at 50, 100 and 300 mA per cm2 and
tested on the held-out compositions at 150 and 200. The comparison is the product kernel over
catalysts and current density, against separate models fitted at 100 and at 300, whose predictions
are interpolated linearly in the logarithm of the current density. Both use the composition kernel
over catalysts, so that part A is independent of part B. The measure is q² (the cross-validated
share of the variance that a model explains) on the pooled test points.

Part B: a new catalyst
----------------------
The models are fitted on all five current densities of the training electrodes and tested on all
five of the held-out compositions. The comparison is composition + fields against composition.
Fields alone against composition and composition against the mean curve are reported.

The gate, fixed before the first score
---------------------------------------
Differences of q² with 95 % intervals from a bootstrap over compositions. A difference *helps* if
its interval lies wholly above zero, *does not help* if it lies wholly inside plus or minus 0.02,
is *worse* if it lies wholly below minus 0.02, and is *not decided* otherwise. For each target:

* (a) the product kernel against the interpolated separate models (part A): helps.
* (b) composition + fields against composition (part B): helps.
* (c) (a) and (b) hold again on the second set of folds.

The gate is met if there is one target for which (a), (b) and (c) hold. Then a product kernel over
catalysts and the current density earns a place in the program, and the fields of the crystal
structure earn a place in it. If (a) holds somewhere and (b) does not, the finding is that the
curve is modelled as a whole but the fields add nothing to the composition. If (b) holds and (a)
does not, the fields add but one model for the whole curve does not beat separate models. If
neither holds, the finding is that this set shows neither. The report says how many targets pass
each part.

Usage
-----
    python benchmarks/prepare_ocx24.py --fetch --table --features
    python benchmarks/run_ocx24.py            # the kernels, the folds and the table
    python benchmarks/run_ocx24.py --report   # rebuild the table from the stored result
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar import periodic  # noqa: E402
from cmfqsar.invariant import autocorrelation_kernel, channel_scale  # noqa: E402

import prepare_ocx24 as PO  # noqa: E402
import run_clusters as RCL  # noqa: E402
import run_gridfields as RG  # noqa: E402
import run_mofuptake as RM  # noqa: E402
import run_resolution as RS  # noqa: E402

RESULTS = os.path.join(HERE, "results", "ocx24")
MARGIN = 0.02
TARGETS = ("voltage", "efficiency of hydrogen", "efficiency of carbon monoxide")
COLUMNS = {"voltage": "voltage", "efficiency of hydrogen": "fe_h2",
           "efficiency of carbon monoxide": "fe_co"}
FOLD_SEEDS = (0, 100)
CURRENTS = PO.CURRENTS
A_TRAIN = (0, 1, 4)            # 50, 100 and 300 mA per cm2
A_TEST = (2, 3)                # 150 and 200
J_WIDTHS = (0.25, 0.5, 1.0)    # on the logarithm of the current density, scaled to 0..1
MIN_PRESENT = 5
N_FIELDS = 3


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


# --------------------------------------------------------------------------- #
# Data and kernels
# --------------------------------------------------------------------------- #

def parse_composition(text: str) -> Dict[str, float]:
    tok = text.split("-")
    out: Dict[str, float] = {}
    for k in range(0, len(tok) - 1, 2):
        out[tok[k]] = out.get(tok[k], 0.0) + float(tok[k + 1])
    return out


def load():
    """The samples, the curves (samples x current densities x targets) and the phases."""
    with open(os.path.join(PO.EXAMPLE, "curves.csv"), newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    ids: List[str] = []
    for r in rows:
        if r["sample"] not in ids:
            ids.append(r["sample"])
    pos = {s: i for i, s in enumerate(ids)}
    Y = {t: np.zeros((len(ids), len(CURRENTS))) for t in TARGETS}
    info = {}
    for r in rows:
        i, k = pos[r["sample"]], CURRENTS.index(float(r["current_density"]))
        for t in TARGETS:
            Y[t][i, k] = float(r[COLUMNS[t]])
        info[r["sample"]] = {"composition": r["composition"], "xrf": r["xrf_composition"]}
    with open(os.path.join(PO.EXAMPLE, "phases.csv"), newline="", encoding="utf-8") as fh:
        phases = list(csv.DictReader(fh))
    return ids, Y, info, phases


def field_rows(ids, phases) -> np.ndarray:
    """One row per sample: the rows of its phases, weighted by their weights in the XRD fit."""
    z = np.load(PO.FEATURES)
    index = {p: i for i, p in enumerate(z["ids"])}
    out = np.zeros((len(ids), z["rows"].shape[1]))
    for r in phases:
        out[ids.index(r["sample"])] += float(r["weight"]) * z["rows"][index[r["phase"]]]
    return out


def reference_columns(xrf: List[Dict[str, float]]) -> np.ndarray:
    from ase.data import atomic_numbers, covalent_radii
    seen: Dict[str, int] = {}
    for c in xrf:
        for e in c:
            seen[e] = seen.get(e, 0) + 1
    keep = sorted(e for e, n in seen.items() if n >= MIN_PRESENT)
    rows = []
    for c in xrf:
        tot = sum(c.values())
        f = {e: v / tot for e, v in c.items()}
        chi = np.array([periodic.electronegativity(e) for e in f], float)
        w = np.array(list(f.values()))
        rad = np.array([covalent_radii[atomic_numbers[e]] for e in f])
        zz = np.array([atomic_numbers[e] for e in f], float)
        mean_chi = float(np.sum(w * chi))
        rows.append([f.get(e, 0.0) for e in keep] + [
            mean_chi, float(np.sqrt(np.sum(w * (chi - mean_chi) ** 2))),
            float(np.sum(w * rad)), float(np.sum(w * zz)), float(len(f))])
    return np.array(rows)


def field_kernel(F: np.ndarray) -> np.ndarray:
    spec = periodic.PeriodicSpec(r_max=PO.R_MAX, step=1.0, sigma=PO.SIGMA, taper=PO.TAPER)
    blocks = periodic.periodic_block_sizes(spec, N_FIELDS)
    sc = channel_scale(F, spec.n_bins, blocks=blocks)
    return autocorrelation_kernel(F, scale=sc, n_bins=spec.n_bins, blocks=blocks, normalize=True)


def gaussian_of_cosine(K: np.ndarray, widths=RM.WIDTHS) -> np.ndarray:
    """Gaussian kernels of the distance that a cosine kernel (diagonal 1) implies."""
    d2 = np.maximum(2.0 - 2.0 * K, 0.0)
    off = d2[~np.eye(len(K), dtype=bool)]
    s = float(off.mean())
    return np.stack([np.exp(-d2 / (2.0 * w * w * s)) for w in widths])


def current_kernels() -> np.ndarray:
    x = np.log(np.array(CURRENTS) / CURRENTS[0])
    x = x / x.max()
    d2 = (x[:, None] - x[None, :]) ** 2
    return np.stack([np.exp(-d2 / (2.0 * w * w)) for w in J_WIDTHS])


def product_stack(Kc: np.ndarray, Kj: np.ndarray, n_samples: int) -> np.ndarray:
    """All products of a width of the catalyst kernel and a width of the current kernel, on the
    points (sample-major: point = sample * 5 + current)."""
    s = np.repeat(np.arange(n_samples), len(CURRENTS))
    j = np.tile(np.arange(len(CURRENTS)), n_samples)
    return np.stack([Kc[a][np.ix_(s, s)] * Kj[b][np.ix_(j, j)]
                     for a in range(Kc.shape[0]) for b in range(Kj.shape[0])])


def fit_predict(stack: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    w, lam = RM.select_width(stack, y, tr)
    return RS.predict(stack[w], y, tr, te, lam)


def q2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #

def run() -> Dict[str, object]:
    t0 = time.time()
    ids, Y, info, phases = load()
    n = len(ids)
    comp = np.array([info[s]["composition"] for s in ids])
    F = field_rows(ids, phases)
    Kf = field_kernel(F)
    X = reference_columns([parse_composition(info[s]["xrf"]) for s in ids])
    Kr = RM.gaussian_kernels(X)
    Kfg = gaussian_of_cosine(Kf)
    Krf = 0.5 * (Kr + Kfg)
    Kj = current_kernels()
    corr = _kernel_correlation(Kr[1], Kfg[1])
    log(f"{n} samples, {len(set(comp))} compositions; kernel correlation of fields with "
        f"composition {corr:+.3f}")
    stacks = {"composition": product_stack(Kr, Kj, n), "fields": product_stack(Kfg, Kj, n),
              "composition + fields": product_stack(Krf, Kj, n)}
    point_sample = np.repeat(np.arange(n), len(CURRENTS))
    point_j = np.tile(np.arange(len(CURRENTS)), n)
    out = {"samples": n, "compositions": int(len(set(comp))), "kernel_correlation": corr,
           "targets": {}, "fold_seeds": list(FOLD_SEEDS), "margin": MARGIN}
    for tname in TARGETS:
        y = Y[tname].reshape(-1)
        entry = {"y_mean": float(y.mean()), "y_sd": float(y.std()), "B": {}, "A": {}}
        for seed in FOLD_SEEDS:
            pb = {m: np.zeros((RM.REPEATS, len(y))) for m in
                  ("mean curve", "composition", "fields", "composition + fields")}
            pa = {m: np.full((RM.REPEATS, len(y)), np.nan) for m in
                  ("product kernel", "separate models", "mean curve",
                   "product kernel, composition + fields", "separate models, composition + fields")}
            for rep in range(RM.REPEATS):
                for te_s in RM.group_folds(comp, RM.FOLDS, seed + rep):
                    tr_s = np.setdiff1d(np.arange(n), te_s)
                    tr = np.flatnonzero(np.isin(point_sample, tr_s))
                    te = np.flatnonzero(np.isin(point_sample, te_s))
                    means = np.array([y[tr][point_j[tr] == k].mean() for k in range(5)])
                    pb["mean curve"][rep, te] = means[point_j[te]]
                    for m in ("composition", "fields", "composition + fields"):
                        pb[m][rep, te] = fit_predict(stacks[m], y, tr, te)
                    # part A
                    trA = tr[np.isin(point_j[tr], A_TRAIN)]
                    teA = te[np.isin(point_j[te], A_TEST)]
                    pa["product kernel"][rep, teA] = fit_predict(stacks["composition"], y, trA, teA)
                    pa["product kernel, composition + fields"][rep, teA] = fit_predict(
                        stacks["composition + fields"], y, trA, teA)
                    lj = np.log(np.array(CURRENTS))
                    for label, Kc in (("separate models", Kr),
                                      ("separate models, composition + fields", Krf)):
                        p = {}
                        for k in (1, 4):
                            p[k] = fit_predict(Kc, Y[tname][:, k], tr_s, te_s)
                        for k in A_TEST:
                            wgt = (lj[k] - lj[1]) / (lj[4] - lj[1])
                            val = p[1] + wgt * (p[4] - p[1])
                            pa[label][rep, te_s * len(CURRENTS) + k] = val
                    mk = [Y[tname][tr_s, k].mean() for k in range(5)]
                    for k in A_TEST:
                        wgt = (lj[k] - lj[1]) / (lj[4] - lj[1])
                        pa["mean curve"][rep, te_s * len(CURRENTS) + k] = mk[1] + wgt * (mk[4] - mk[1])
            avg_b = {m: v.mean(axis=0) for m, v in pb.items()}
            with warnings.catch_warnings():        # points that are never in a test block
                warnings.simplefilter("ignore", RuntimeWarning)
                avg_a = {m: np.nanmean(v, axis=0) for m, v in pa.items()}
            testA = np.isin(point_j, A_TEST)
            rowsB = {m: {"q2": q2(y, p), "rmse": float(np.sqrt(np.mean((y - p) ** 2)))}
                     for m, p in avg_b.items()}
            rowsA = {m: {"q2": q2(y[testA], p[testA]),
                         "rmse": float(np.sqrt(np.mean((y[testA] - p[testA]) ** 2)))}
                     for m, p in avg_a.items()}
            grp = comp[point_sample]
            cmpB = [_cmp(y, avg_b, a, b, grp) for a, b in PAIRS_B]
            cmpA = [_cmp(y[testA], {m: p[testA] for m, p in avg_a.items()}, a, b, grp[testA])
                    for a, b in PAIRS_A]
            entry["B"][str(seed)] = {"models": rowsB, "comparisons": cmpB}
            entry["A"][str(seed)] = {"models": rowsA, "comparisons": cmpA}
            log(f"folds {seed}  {tname:30s} B: composition {rowsB['composition']['q2']:+.3f} "
                f"fields {rowsB['fields']['q2']:+.3f} both {rowsB['composition + fields']['q2']:+.3f}"
                f" | A: product {rowsA['product kernel']['q2']:+.3f} separate "
                f"{rowsA['separate models']['q2']:+.3f} ({time.time() - t0:.0f} s)")
        out["targets"][tname] = entry
    out["gate"] = gate(out)
    out["seconds"] = round(time.time() - t0, 1)
    RG.jdump(out, os.path.join(RESULTS, "ocx24.json"))
    return out


def _kernel_correlation(a: np.ndarray, b: np.ndarray) -> float:
    i, j = np.triu_indices(a.shape[0], 1)
    return float(np.corrcoef(a[i, j], b[i, j])[0, 1])


def _cmp(y, preds, a, b, groups) -> dict:
    g = RCL.grouped_difference(y, preds[a], preds[b], groups)
    return {"model": a, "against": b, **g, "answer": RCL.answer(g, MARGIN)}


PAIRS_B = [("composition + fields", "composition"), ("fields", "composition"),
           ("composition", "mean curve")]
PAIRS_A = [("product kernel", "separate models"),
           ("product kernel, composition + fields", "separate models, composition + fields"),
           ("product kernel", "mean curve")]


def gate(payload: dict) -> dict:
    cells = []
    for tname, e in payload["targets"].items():
        a = [e["A"][str(s)]["comparisons"][0]["answer"] for s in FOLD_SEEDS]
        b = [e["B"][str(s)]["comparisons"][0]["answer"] for s in FOLD_SEEDS]
        cells.append({"target": tname, "a": a, "b": b, "a_first": a[0] == "helps",
                      "b_first": b[0] == "helps",
                      "c": all(v == "helps" for v in a + b)})
    a_pass = sum(c["a_first"] for c in cells)
    b_pass = sum(c["b_first"] for c in cells)
    met = any(c["c"] for c in cells)
    if met:
        verdict = "met"
    elif a_pass and not b_pass:
        verdict = "the curve is modelled as a whole, but the fields add nothing to the composition"
    elif b_pass and not a_pass:
        verdict = "the fields add, but one model for the whole curve does not beat separate models"
    elif a_pass and b_pass:
        verdict = "both parts hold for some targets but not together on both sets of folds"
    else:
        verdict = "this set shows neither: no gain from one model of the curve, none from the fields"
    return {"cells": cells, "met": met, "verdict": verdict, "a_pass": a_pass, "b_pass": b_pass,
            "c_pass": sum(c["c"] for c in cells), "tries": len(cells)}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def _iv(r: dict) -> str:
    digits = 4 if max(abs(r["mean"]), abs(r["lo"]), abs(r["hi"])) < 0.01 else 3
    return f"{r['mean']:+.{digits}f} [{r['lo']:+.{digits}f}, {r['hi']:+.{digits}f}]"


def report(path: Optional[str] = None) -> str:
    path = path or os.path.join(RESULTS, "ocx24.json")
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    L: List[str] = []
    L.append("# A catalytic curve as one object: electrodes of the Open Catalyst Experiments 2024 "
             "(plan item EC9)\n")
    L.append(f"{d['samples']} electrodes of {d['compositions']} compositions, each with the voltage "
             "and the Faradaic efficiencies at 50, 100, 150, 200 and 300 mA per cm2 and an X-ray "
             "diffraction fit to known crystal phases. The set is small, because the structures "
             "of 136 other electrodes could not be fetched. Every fold holds out whole "
             "compositions. The measure is q² (the cross-validated share of the variance that a "
             "model explains); intervals (95 %) resample compositions.\n")
    L.append(f"Correlation of the kernel of the fields with the kernel of the composition: "
             f"{d['kernel_correlation']:+.3f}.\n")
    first = str(d["fold_seeds"][0])
    for tname, e in d["targets"].items():
        L.append(f"## Target: {tname}\n")
        L.append("Part B, a new catalyst (all five current densities known for the others):\n")
        L.append("| Model | q² | Root mean squared error |\n|---|---:|---:|")
        for m, r in e["B"][first]["models"].items():
            L.append(f"| {m} | {r['q2']:+.3f} | {r['rmse']:.3f} |")
        L.append("")
        L.append("Part A, a new current density (150 and 200; fitted at 50, 100 and 300):\n")
        L.append("| Model | q² | Root mean squared error |\n|---|---:|---:|")
        for m, r in e["A"][first]["models"].items():
            L.append(f"| {m} | {r['q2']:+.3f} | {r['rmse']:.3f} |")
        L.append("")
        L.append("| Part | Comparison | Folds | Difference in q² (95 % interval) | Answer |\n"
                 "|---|---|---|---|---|")
        for part in ("A", "B"):
            for s in d["fold_seeds"]:
                for r in e[part][str(s)]["comparisons"]:
                    L.append(f"| {part} | {r['model']} against {r['against']} | set "
                             f"{d['fold_seeds'].index(s) + 1} | {_iv(r)} | {r['answer']} |")
        L.append("")
    g = d["gate"]
    L.append("## The gate\n")
    L.append("| Target | (a) one model of the curve beats separate models (folds 1, 2) | "
             "(b) fields add to the composition (folds 1, 2) | (c) all four hold |\n|---|---|---|---|")
    for c in g["cells"]:
        L.append(f"| {c['target']} | {', '.join(c['a'])} | {', '.join(c['b'])} | "
                 f"{'yes' if c['c'] else 'no'} |")
    L.append("")
    L.append(f"Parts passed, of {g['tries']} targets: (a) {g['a_pass']}, (b) {g['b_pass']}, "
             f"(a), (b) and (c) together {g['c_pass']}.\n")
    L.append(f"**Gate of item EC9: {'met' if g['met'] else 'not met'}.** Finding: {g['verdict']}.\n")
    L.append("Rule: a difference helps if its interval lies wholly above zero, does not help if "
             "it lies inside plus or minus 0.02, and is worse if it lies wholly below minus 0.02; "
             "otherwise it is not decided.\n")
    return "\n".join(L)


def write_table(path: Optional[str] = None) -> str:
    text = report(path)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "table.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--report", action="store_true", help="rebuild the table from the result")
    a = ap.parse_args(argv)
    if not a.report:
        run()
    write_table()
    return 0


if __name__ == "__main__":
    sys.exit(main())
