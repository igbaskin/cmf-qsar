#!/usr/bin/env python
"""
Is an interface between two phases an object of its own? Plan item M16, on the van der Waals
Bilayer Database (BiDB).

Question
--------
A bilayer is two copies of one two-dimensional material laid on each other. The plane between them
and its normal are known from the structure. Does a description that knows the plane predict the
interlayer binding energy better than (a) the two layers and the geometry alone, which is the
reference of rule 1, and (b) the periodic cell as it stands, which has no knowledge of the plane?
If it does, the interface earns a class of its own in the program. If it does not, the finding is
written into the plan with its table and nothing is added to the code.

The set (``prepare_bilayers.py``)
---------------------------------
4,171 bilayers made from 350 monolayers, at least 4 bilayers (stackings) for each monolayer, with
the binding energy of the ground-state calculation (meV per square angstrom; 0 to 100). Licence of
the data: CC BY-SA 4.0 (see ``examples/vdw_bilayers``). This is the one set of the plan that could
be confirmed. The grain-boundary set of Zheng et al. (2020) is served by the Materials Project
API, which needs a key; the web site that carried it is no longer served. The set of the work of
separation at a solid-electrolyte contact was not found. So the gate below is read on one set.

Targets
-------
* **binding energy** -- the value itself. It varies between materials and between the stackings
  of one material; the table gives both spreads.
* **stacking effect** -- the binding energy minus the mean binding energy of the bilayers made
  from the same monolayer. The two layers are the same in all of these bilayers, so a description
  of the layers alone cannot predict it, except through the geometry (the distance between the
  layers). This is the interface question in its plainest form: how the layers are laid on each
  other.

The folds
---------
Every fold holds out whole monolayers, with all their bilayers: five folds, repeated three times.
A second set of folds (a different random seed) is used for part (c) of the gate. The intervals
resample whole monolayers.

The descriptions
----------------
* **reference** (rule 1) -- the two phases and the geometry: atoms per layer, area per atom,
  layer thickness, the number of elements, mean, smallest and largest atomic number, mean and
  spread of the electronegativity, mean covalent radius, the distance between the layers, and the
  band gap and the energy above the hull of the monolayer. A Gaussian kernel on the standardised
  columns. This is a strong reference because the distance between the layers is already
  a result of the calculation.
* **(i) plain cell** -- the periodic autocorrelation of the fields of item M1 (electrostatic,
  steric, electronegativity) of the cell as it stands: distance channels up to 8 A. It does not
  know where the plane is.
* **(ii) declared normal** -- the same fields resolved by the in-plane distance and the heights of
  both atoms above the mean plane (item M1): the height of each atom along the normal enters.
* **(iii) difference field** -- the pairs of atoms that lie in different layers only: the
  autocorrelation of the bilayer minus that of each layer alone in the same cell. This is exactly
  what the interface adds to the two layers.
* **(iv) field on the dividing surface** -- seven numbers for each field on the plane in the middle
  of the gap. Tried last, because item EC3 found that fields read at a few places lose to fields
  read everywhere.
* Each of (i) to (iv) is also used **added to the reference** (the average of the two kernels),
  the way every earlier item does it. The kernels of (i) to (iii) are cosine kernels, which divide
  out the length of each row (item M15). A second reading of (i) to (iii) keeps the length (a
  linear kernel) and is reported next to them.

Each model chooses the kernel width and the ridge by the evidence on its training block.

The gate, fixed before the first score
--------------------------------------
Differences of q² (the cross-validated share of the variance that the model explains) with 95 %
intervals from a bootstrap over monolayers. A difference *helps* if its interval lies wholly above
zero, *does not help* if it lies wholly inside plus or minus 0.02, is *worse* if it lies wholly
below minus 0.02, and is *not decided* otherwise. For each target and each of (ii) and (iii):

* (a) reference + X beats the reference: the difference helps.
* (b) reference + X beats reference + (i), the plain cell: the difference helps. A gain that (i)
  already has is a gain of the periodic kernel and not of an interface object.
* (c) (a) and (b) both hold again on the second set of folds.

The gate is met if there is one target and one X for which (a), (b) and (c) hold. Then the
interface earns a class: a cell with a declared normal and plane, its two layers, and the derived
difference and profile fields. If (a) holds somewhere but (b) and (c) hold nowhere, the finding is
that an interface is a periodic cell and the kernel already sees it. If (a) holds nowhere, the
finding is that an interface is a frame plus a difference, the reference already says so, and
nothing is added to the code. Two targets and two descriptions make four tries for one gate; the
report says how many of them pass each part.

Reported but not part of the gate: every description alone, (iv) added to the reference, the
cosine against the linear kernels, the correlation of the kernels (ii), (iii) and (iv) with the
kernel (i) (it predicts whether a new description can gain anything), and the share of the
monolayers whose strongest-bound stacking the model names (chance: the mean of 1 over the number of
stackings).

Usage
-----
    python benchmarks/prepare_bilayers.py --fetch --table --features
    python benchmarks/run_bilayers.py            # the kernels, the folds and the table
    python benchmarks/run_bilayers.py --report   # rebuild the table from the stored result
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar import periodic  # noqa: E402
from cmfqsar.invariant import autocorrelation_kernel, channel_scale  # noqa: E402

import prepare_bilayers as PB  # noqa: E402
import run_clusters as RCL  # noqa: E402
import run_gridfields as RG  # noqa: E402
import run_mofuptake as RM  # noqa: E402

RESULTS = os.path.join(HERE, "results", "bilayers")
MARGIN = 0.02
TARGETS = ("binding energy", "stacking effect")
FOLD_SEEDS = (0, 100)               # the first and the second set of folds
N_FIELDS = 3


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------------- #
# Data and kernels
# --------------------------------------------------------------------------- #

def load():
    recs = PB.read_table()
    z = np.load(PB.FEATURES)
    if [str(i) for i in z["ids"]] != [r["bilayer"] for r in recs]:
        raise SystemExit("the cached descriptors belong to another table: run "
                         "prepare_bilayers.py --features")
    with open(PB.META, encoding="utf-8") as fh:
        meta = json.load(fh)
    y = np.array([float(r["binding_energy"]) for r in recs])
    mono = np.array([r["monolayer"] for r in recs])
    return recs, z, meta, y, mono


def stacking_effect(y: np.ndarray, mono: np.ndarray) -> np.ndarray:
    """The value minus the mean of the bilayers of the same monolayer."""
    out = np.empty_like(y)
    for m in np.unique(mono):
        i = mono == m
        out[i] = y[i] - y[i].mean()
    return out


def field_kernel(F: np.ndarray, spec, normalize: bool = True) -> np.ndarray:
    """The kernel of the autocorrelation rows: a cosine kernel (the program's default), or the
    linear kernel with the row length kept, divided by its mean diagonal."""
    blocks = periodic.periodic_block_sizes(spec, N_FIELDS)
    sc = channel_scale(F, spec.n_bins, blocks=blocks)
    K = autocorrelation_kernel(F, scale=sc, n_bins=spec.n_bins, blocks=blocks, normalize=normalize)
    if not normalize:
        K = K / float(np.mean(np.diag(K)))
    return K


def kernel_correlation(a: np.ndarray, b: np.ndarray, n_pairs: int = 400000, seed: int = 0) -> float:
    """Pearson correlation of the entries of two kernels over random pairs of different samples."""
    rng = np.random.RandomState(seed)
    n = a.shape[0]
    i = rng.randint(0, n, n_pairs)
    j = rng.randint(0, n, n_pairs)
    keep = i != j
    return float(np.corrcoef(a[i[keep], j[keep]], b[i[keep], j[keep]])[0, 1])


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #

def model_list(z, specs):
    """(name, label list, builder) for every model; a builder returns the stack of kernels, so
    that one model's kernels are in memory at a time."""
    plain, height = specs
    w = [f"width {x:g}" for x in RM.WIDTHS]
    ref = lambda: RM.gaussian_kernels(z["reference"])                       # noqa: E731
    pl = lambda: RM.gaussian_kernels(z["plane"])                            # noqa: E731
    K_i = lambda n=True: field_kernel(z["plain"], plain, n)[None]           # noqa: E731
    K_ii = lambda n=True: field_kernel(z["height"], height, n)[None]        # noqa: E731
    K_iii = lambda n=True: field_kernel(z["cross"], plain, n)[None]         # noqa: E731
    one = ["cosine"]
    return [
        ("reference", w, ref),
        ("(i) plain cell", one, K_i),
        ("(ii) declared normal", one, K_ii),
        ("(iii) difference field", one, K_iii),
        ("(iv) field on the dividing surface", w, pl),
        ("reference + (i)", [f"{a}, cosine" for a in w], lambda: RM.pair_sums(ref(), K_i())),
        ("reference + (ii)", [f"{a}, cosine" for a in w], lambda: RM.pair_sums(ref(), K_ii())),
        ("reference + (iii)", [f"{a}, cosine" for a in w], lambda: RM.pair_sums(ref(), K_iii())),
        ("reference + (iv)", [f"{a}, {b}" for a in w for b in w],
         lambda: RM.pair_sums(ref(), pl())),
        ("(i) plain cell, row length kept", one, lambda: K_i(False)),
        ("(ii) declared normal, row length kept", one, lambda: K_ii(False)),
        ("(iii) difference field, row length kept", one, lambda: K_iii(False)),
    ]


def run() -> Dict[str, object]:
    t0 = time.time()
    recs, z, meta, y1, mono = load()
    y2 = stacking_effect(y1, mono)
    n_stack = {m: int((mono == m).sum()) for m in np.unique(mono)}
    log(f"{len(recs)} bilayers, {len(n_stack)} monolayers, "
        f"{min(n_stack.values())} to {max(n_stack.values())} stackings each")
    specs = PB.specs()
    targets = {TARGETS[0]: y1, TARGETS[1]: y2}
    # the between and within spread of the binding energy
    means = np.array([y1[mono == m].mean() for m in np.unique(mono)])
    spread = {"between": float(means.std()), "within": float(y2.std())}
    corr = {}
    kernels_i = field_kernel(z["plain"], specs[0])
    for name, F, sp in (("(ii) declared normal", z["height"], specs[1]),
                        ("(iii) difference field", z["cross"], specs[0])):
        corr[name] = kernel_correlation(kernels_i, field_kernel(F, sp))
    Kp = RM.gaussian_kernels(z["plane"])[1]
    corr["(iv) field on the dividing surface"] = kernel_correlation(kernels_i, Kp)
    del kernels_i, Kp
    log("kernel correlations with the plain cell: "
        + ", ".join(f"{k} {v:+.3f}" for k, v in corr.items()))
    out = {t: {str(s): {} for s in FOLD_SEEDS} for t in targets}
    for s in FOLD_SEEDS:
        RM.SEED = s
        for mname, labels, build in model_list(z, specs):
            stack = build()
            for tname, y in targets.items():
                r = RM.cross_validate({mname: ("one", stack)}, y, {mname: labels}, mono)[mname]
                out[tname][str(s)][mname] = r
                log(f"folds {s}  {tname:16s} {mname:42s} q2 {r['q2_mean']:+.3f} "
                    f"RMSE {r['rmse_mean']:.3f} ({time.time() - t0:.0f} s)")
            del stack
    payload = {"bilayers": len(recs), "monolayers": len(n_stack), "targets": {},
               "spread": spread, "kernel_correlation": corr, "margin": MARGIN,
               "folds": RM.FOLDS, "repeats": RM.REPEATS, "fold_seeds": list(FOLD_SEEDS),
               "stackings": [min(n_stack.values()), max(n_stack.values())]}
    for tname, y in targets.items():
        entry = {"y_mean": float(y.mean()), "y_sd": float(y.std()), "models": {}, "comparisons": {},
                 "ranking": {}}
        for s in FOLD_SEEDS:
            res = out[tname][str(s)]
            entry["models"][str(s)] = RG.strip(res)
            entry["ranking"][str(s)] = {m: RCL.ranking(-y, -r["_pred"], mono)
                                        for m, r in res.items()}
            rows = []
            for a, b in PAIRS:
                g = RCL.grouped_difference(y, res[a]["_pred"], res[b]["_pred"], mono)
                rows.append({"model": a, "against": b, **g, "answer": RCL.answer(g, MARGIN)})
            entry["comparisons"][str(s)] = rows
        payload["targets"][tname] = entry
    payload["gate"] = gate(payload)
    payload["seconds"] = round(time.time() - t0, 1)
    RG.jdump(payload, os.path.join(RESULTS, "bilayers.json"))
    return payload


#: the comparisons: a model, and what it is measured against
PAIRS = [("reference + (ii)", "reference"), ("reference + (iii)", "reference"),
         ("reference + (iv)", "reference"), ("reference + (i)", "reference"),
         ("reference + (ii)", "reference + (i)"), ("reference + (iii)", "reference + (i)"),
         ("(ii) declared normal", "(i) plain cell"), ("(iii) difference field", "(i) plain cell"),
         ("(i) plain cell", "reference")]


def _row(entry: dict, seed: int, model: str, against: str) -> dict:
    return next(r for r in entry["comparisons"][str(seed)]
                if r["model"] == model and r["against"] == against)


def gate(payload: dict) -> dict:
    """The three parts, for every target and every description, and the verdict."""
    cells = []
    for tname, entry in payload["targets"].items():
        for x in ("(ii)", "(iii)"):
            m = f"reference + {x}"
            a = [_row(entry, s, m, "reference")["answer"] for s in FOLD_SEEDS]
            b = [_row(entry, s, m, "reference + (i)")["answer"] for s in FOLD_SEEDS]
            cells.append({"target": tname, "description": x, "a": a, "b": b,
                          "a_first": a[0] == "helps", "b_first": b[0] == "helps",
                          "c": all(v == "helps" for v in a + b)})
    met = any(c["c"] for c in cells)
    some_a = any(c["a_first"] for c in cells)
    if met:
        verdict = "met"
    elif some_a:
        verdict = "an interface is a periodic cell and the kernel already sees it"
    else:
        verdict = "an interface is a frame plus a difference; the reference already says so"
    return {"cells": cells, "met": met, "verdict": verdict,
            "a_pass": sum(c["a_first"] for c in cells), "b_pass": sum(c["b_first"] for c in cells),
            "c_pass": sum(c["c"] for c in cells), "tries": len(cells)}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def _iv(r: dict) -> str:
    digits = 4 if max(abs(r["mean"]), abs(r["lo"]), abs(r["hi"])) < 0.01 else 3
    return f"{r['mean']:+.{digits}f} [{r['lo']:+.{digits}f}, {r['hi']:+.{digits}f}]"


def report(path: Optional[str] = None) -> str:
    path = path or os.path.join(RESULTS, "bilayers.json")
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    L: List[str] = []
    L.append("# Is an interface an object of its own? Bilayers of two-dimensional materials "
             "(plan item M16)\n")
    L.append(f"{d['bilayers']:,} bilayers of {d['monolayers']} monolayers from the van der Waals "
             f"Bilayer Database ({d['stackings'][0]} to {d['stackings'][1]} stackings of each "
             "monolayer). The label is the interlayer binding energy in meV per square angstrom. "
             "Every fold holds out whole monolayers. The measure is q² (the cross-validated share "
             "of the variance that a model explains); intervals (95 %) resample monolayers.\n")
    L.append(f"The binding energy varies between materials (standard deviation of the monolayer "
             f"means {d['spread']['between']:.2f}) and between the stackings of one material "
             f"(standard deviation {d['spread']['within']:.2f}).\n")
    first = str(d["fold_seeds"][0])
    for tname, e in d["targets"].items():
        L.append(f"## Target: {tname}\n")
        L.append("| Description | q² | Root mean squared error | Monolayers whose strongest-bound "
                 "stacking is named (chance) |\n|---|---:|---:|---:|")
        for m, r in e["models"][first].items():
            rk = e["ranking"][first][m]
            L.append(f"| {m} | {r['q2_mean']:+.3f} | {r['rmse_mean']:.3f} | "
                     f"{rk['lowest_found']:.2f} ({rk['lowest_chance']:.2f}) |")
        L.append("")
        L.append("| Comparison | Folds | Difference in q² (95 % interval) | Answer |\n|---|---|---|---|")
        for s in d["fold_seeds"]:
            for r in e["comparisons"][str(s)]:
                L.append(f"| {r['model']} against {r['against']} | set {d['fold_seeds'].index(s) + 1} "
                         f"| {_iv(r)} | {r['answer']} |")
        L.append("")
    L.append("## Kernel correlation with the plain cell\n")
    L.append("| Description | Correlation of the kernel entries with description (i) |\n|---|---:|")
    for k, v in d["kernel_correlation"].items():
        L.append(f"| {k} | {v:+.3f} |")
    L.append("")
    g = d["gate"]
    L.append("## The gate\n")
    L.append("| Target | Description added to the reference | (a) beats the reference "
             "(folds 1, 2) | (b) beats the plain cell (folds 1, 2) | (c) all four hold |\n"
             "|---|---|---|---|---|")
    for c in g["cells"]:
        L.append(f"| {c['target']} | {c['description']} | {', '.join(c['a'])} | "
                 f"{', '.join(c['b'])} | {'yes' if c['c'] else 'no'} |")
    L.append("")
    L.append(f"Parts passed, of {g['tries']} tries: (a) {g['a_pass']}, (b) {g['b_pass']}, "
             f"(a), (b) and (c) together {g['c_pass']}.\n")
    L.append(f"**Gate of item M16: {'met' if g['met'] else 'not met'}.** Finding: {g['verdict']}.\n")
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
