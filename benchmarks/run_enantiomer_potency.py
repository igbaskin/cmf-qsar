#!/usr/bin/env python
"""
Do handedness channels improve the potency itself?  The first part of the gate of item MC3.

The question
------------
The gate of MC3 has two parts.  The second is met: the handedness channels name the better
enantiomer of a pair more often than chance.  The first is not: on a set that holds
enantiomeric pairs, the channels should improve the prediction of the potency itself.
run_enantiomers.py measured it with one kind of channels (the centre channels of
`cmfqsar/stereo.py`, read at every centre) and one set of folds: the median q2 over 51 targets
moved from -0.018 to -0.023.

Two results since then leave the question open again:
  * the centre channels read the handedness at the stereocentres and nowhere else, so the
    block of "every centre" carries columns that are noise for this task;
  * the handedness channels of the whole shape (`cmfqsar.invariant.chirality`, item C5) are
    above chance on these pairs (run_enantiomer_ensembles.py: 55.2 %), which was not expected.
So the potency is fitted again with the blocks that were not tried, and with repeated folds.

The models
----------
The 51 targets with at least 15 pairs, each fitted on its own.  The potency (pAffinity) of
every molecule is the target value.  Kernel ridge regression on the two-point kernel with a
handedness block beside it that carries half of the squared norm, exactly as in
run_enantiomers.py: the same three distance grids, the same six regularisations, the same
nested choice inside the training part.  Whole scaffolds are held out (the main rule); whole
pairs are held out as the second rule.  Ten folds, repeated with five fold seeds (0 to 4).

  two-point                         no handedness block: the reference
  centres at every centre           the published variant; with seed 0 a control of this script
  centres at the stereocentres
  shape                             two radial shells, 20 columns, the stored conformation
  centres at the stereocentres and shape, side by side, each with the same share

READING RULE AND EXPECTATIONS (written before any fit of this script was run)
---------------------------------------------------------------------------
For each target and variant, q2 is the mean over the five fold seeds.  The number that is read
is the change of q2 against the two-point kernel, averaged over the 51 targets, with whole
scaffolds held out.  A handedness block gains when this mean change is above zero and its
interval is clear of zero.  The interval is a bootstrap over the targets (4,000 draws); four
blocks are compared, so it is the 98.75 % interval.  The first part of the gate is met when at
least one block gains.
  1. The control reproduces the stored q2 of every target for the two-point kernel and for the
     centres at every centre (fold seed 0).
  2. No block gains: the first part of the gate stays not met.
  3. The centres at the stereocentres lower q2 less than the centres at every centre: their
     mean change is nearer to zero.
  4. The shape block lowers q2: its mean change is below zero.
  5. With whole pairs held out no block gains either.
  6. The reason is in the reference: the two-point kernel does not predict the potency of a new
     scaffold on these sets (median q2 below 0.1), so half of the kernel norm given to another
     block cannot be recovered from a difference inside a pair.
  7. The models of the potency with the centres at the stereocentres still name the better
     enantiomer above chance: the share over all pairs is above 50 % and its interval is clear
     of 50 %.

Result (22 December 2026; 7,594 molecules of 3,797 pairs, 51 targets, 12 minutes)
---------------------------------------------------------------------------------
No block gains.  The first part of the gate stays not met.  All seven expectations held.
  * The control reproduces the stored q2 of every target (largest difference zero).
  * Whole scaffolds held out, mean change of q2 against the two-point kernel: centres at every
    centre -0.052 (-0.101 to -0.012), centres at the stereocentres -0.039 (-0.093 to +0.009),
    shape -0.030 (-0.063 to +0.004), centres at the stereocentres and shape -0.027 (-0.072 to
    +0.014).  q2 is higher on 19, 20, 20 and 23 of 51 targets.
  * The reference: median q2 +0.032 with whole scaffolds held out (five fold seeds; -0.018
    with the one seed of the first measurement) and +0.173 with whole pairs held out.
  * Whole pairs held out: -0.034, -0.009, -0.026 and -0.007; every interval holds zero.
  * The same models name the better enantiomer above chance: 53.4 % of all pairs and 59.1 %
    of those that differ by a log unit or more (centres at the stereocentres, scaffolds held
    out); 53.7 % and 60.1 % with the shape block beside them.
So a block that reads the difference inside a pair costs more in the potency than it gives.

Usage
-----
    python benchmarks/run_enantiomer_potency.py           # 12 minutes
    python benchmarks/run_enantiomer_potency.py --report
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar.invariant import chirality  # noqa: E402
from cmfqsar.model import r2_score  # noqa: E402

import run_enantiomer_ensembles as R  # noqa: E402
import run_enantiomers as E  # noqa: E402

RESULTS = os.path.join(HERE, "results", "enantiomer_potency")
STORED = os.path.join(E.RESULTS, "enantiomers.json")
SEEDS = (0, 1, 2, 3, 4)
TWO, EVERY, STEREO, SHAPE, BOTH = ("two-point", "centres at every centre",
                                   "centres at the stereocentres", "shape",
                                   "centres at the stereocentres and shape")
VARIANTS = (TWO, EVERY, STEREO, SHAPE, BOTH)
BLOCKS = (EVERY, STEREO, SHAPE, BOTH)
MAIN, SECOND = "scaffolds held out", "pairs held out"
DRAWS = 4000
LEVEL = 100.0 * (1.0 - 0.05 / len(BLOCKS))
MARGINS = ("margin 0.0", "margin 1.0")
#: the names of the two stored variants of run_enantiomers.py that the control is read against
STORED_NAMES = {TWO: "two-point", EVERY: "stereo centres (C7)"}


def blocks_of(d, mf, n_fields):
    """The handedness block of every variant, for the molecules of one target."""
    every = E.stereo_rows(mf, d["mols"], d["centres"], "every centre", n_fields)
    stereo = E.stereo_rows(mf, d["mols"], d["centres"], "stereocentres only", n_fields)
    shape = np.vstack([chirality(m, R.SHAPE) for m in mf])
    a, b = R.standard(stereo), R.standard(shape)
    both = (np.hstack([a / np.sqrt(a.shape[1]), b / np.sqrt(b.shape[1])])
            if a.shape[1] and b.shape[1] else (a if a.shape[1] else b))
    return {TWO: np.zeros((len(mf), 0)), EVERY: every, STEREO: stereo, SHAPE: shape, BOTH: both}


def target_run(d, seeds=SEEDS, folds=E.FOLDS):
    pairs = E.pair_index(d)
    mf, n_fields = E.fields_of(d)
    y = np.asarray(d["y"], float)
    scaffolds = E.scaffold_groups(d["mols"])
    E.check_groups(scaffolds, pairs)
    E.check_groups(list(d["group"]), pairs)
    row = {"target": d["target"], "pairs": len(pairs), "molecules": int(len(y)),
           "spread": float(np.std(y)), "variants": {}}
    for name, block in blocks_of(d, mf, n_fields).items():
        ks = E.kernels_with(mf, n_fields, block)
        row["variants"][name] = {}
        for rule, kind in E.GROUPINGS.items():
            groups = list(d["group"]) if kind == "pair" else scaffolds
            got = {"q2": [], "sse": [], "n": [], "right": {m: [] for m in MARGINS},
                   "of": {m: [] for m in MARGINS}}
            for seed in seeds:
                pred, _chosen = E.nested(ks, y, groups, folds=folds, seed=seed)
                ok = np.isfinite(pred)
                got["q2"].append(float(r2_score(y[ok], pred[ok])) if ok.sum() > 2
                                 else float("nan"))
                got["sse"].append(float(np.sum((y[ok] - pred[ok]) ** 2)))
                got["n"].append(int(ok.sum()))
                rank = E.ranking(pred, y, pairs, margins=(0.0, 1.0))
                for m in MARGINS:
                    got["right"][m].append(float(rank[m]["share"] * rank[m]["pairs"])
                                           if rank[m]["pairs"] else 0.0)
                    got["of"][m].append(int(rank[m]["pairs"]))
            row["variants"][name][rule] = got
        q = row["variants"][name][MAIN]["q2"]
        print(f"  {name:42s} q2 {np.mean(q):+.3f} (seed 0: {q[0]:+.3f})", flush=True)
    return row


def run(results=RESULTS, data=E.DATA, seeds=SEEDS):
    os.makedirs(results, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(data, "*.sdf")))
    if not paths:
        raise SystemExit(f"no sets in {data}; run examples/make_enantiomer_examples.py first")
    t0 = time.time()
    sets, _whole = E.gather(paths)
    out = {"seeds": list(seeds), "folds": E.FOLDS, "targets": []}
    for d in sets:
        if len(E.pair_index(d)) < E.MIN_PAIRS_PER_TARGET:
            continue
        print(f"{d['target']} ({len(E.pair_index(d))} pairs, {time.time() - t0:.0f} s):",
              flush=True)
        out["targets"].append(target_run(d, seeds=seeds))
    out["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(results, "enantiomer_potency.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


# --------------------------------------------------------------------------- #
# Reading the result
# --------------------------------------------------------------------------- #
def interval(values, draws=DRAWS, seed=0, level=LEVEL):
    """The mean of `values` and its bootstrap interval."""
    v = np.asarray(values, float)
    rng = np.random.RandomState(seed)
    boot = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(draws)]
    tail = (100.0 - level) / 2.0
    return {"mean": float(v.mean()), "low": float(np.percentile(boot, tail)),
            "high": float(np.percentile(boot, 100.0 - tail))}


def read(o: dict) -> dict:
    rows = o["targets"]
    out = {"rules": {}}
    for rule in (MAIN, SECOND):
        q = {name: np.array([np.mean(row["variants"][name][rule]["q2"]) for row in rows])
             for name in VARIANTS}
        got = {}
        for name in VARIANTS:
            v = [row["variants"][name][rule] for row in rows]
            rmse = float(np.mean([np.sqrt(sum(x["sse"][s] for x in v) / sum(x["n"][s] for x in v))
                                  for s in range(len(o["seeds"]))]))
            share = {}
            for m in MARGINS:
                right = float(np.mean([sum(x["right"][m][s] for x in v)
                                       for s in range(len(o["seeds"]))]))
                of = int(sum(x["of"][m][0] for x in v))
                share[m] = {"right": right, "pairs": of, "share": right / of,
                            "interval": E.wilson(right, of)}
            got[name] = {"median": float(np.median(q[name])), "mean": float(np.mean(q[name])),
                         "rmse": rmse, "named": share}
            if name != TWO:
                change = q[name] - q[TWO]
                got[name]["change"] = interval(change)
                got[name]["better"] = int(np.sum(change > 0))
                got[name]["median_change"] = float(np.median(change))
        out["rules"][rule] = got
    gains = {rule: [name for name in BLOCKS if out["rules"][rule][name]["change"]["low"] > 0.0]
             for rule in (MAIN, SECOND)}
    out["gains"] = gains
    control = None
    if os.path.exists(STORED):
        with open(STORED, encoding="utf-8") as fh:
            old = {row["target"]: row["q2"] for row in json.load(fh)["targets"]}
        seen = [abs(row["variants"][name][MAIN]["q2"][0] - old[row["target"]][stored])
                for row in rows if row["target"] in old
                for name, stored in STORED_NAMES.items()]
        control = max(seen) if len(seen) == len(STORED_NAMES) * len(old) else None
    out["control"] = control
    main = out["rules"][MAIN]
    named = main[STEREO]["named"]["margin 0.0"]
    out["expectations"] = {
        "1": None if control is None else bool(control < 1e-9),
        "2": not gains[MAIN],
        "3": bool(abs(main[STEREO]["change"]["mean"]) < abs(main[EVERY]["change"]["mean"])),
        "4": bool(main[SHAPE]["change"]["mean"] < 0.0),
        "5": not gains[SECOND],
        "6": bool(main[TWO]["median"] < 0.1),
        "7": bool(named["share"] > 0.5 and named["interval"][0] > 0.5)}
    return out


def report(results=RESULTS) -> str:
    with open(os.path.join(results, "enantiomer_potency.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    r = read(o)
    rows = o["targets"]
    L = ["# Handedness channels and the potency itself (MC3)", "",
         f"{sum(row['molecules'] for row in rows)} molecules of "
         f"{sum(row['pairs'] for row in rows)} pairs of mirror images over {len(rows)} targets, "
         "each target fitted on its own. The target value is the potency (pAffinity) of each "
         "molecule. Kernel ridge regression on the two-point kernel, with a handedness block "
         f"beside it. Ten folds, repeated with {len(o['seeds'])} fold seeds; the q2 of a target "
         "is the mean over the seeds. q2 is 1 minus the squared error divided by the variance; "
         "0 is the level of predicting the mean.", ""]
    for rule in (MAIN, SECOND):
        g = r["rules"][rule]
        L += [f"## The potency, {rule}", "",
              "| Handedness block | Median q2 over the targets | Mean q2 over the targets | "
              f"Mean change of q2 against the first row ({LEVEL:.2f} % interval) | Median "
              "change of q2 | Targets where q2 is higher, of "
              f"{len(rows)} | Error over all molecules, log units | Better enantiomer named, "
              "all pairs, % | Better enantiomer named, pairs that differ by at least one log "
              "unit, % |", "|---|---|---|---|---|---|---|---|---|"]
        for name in VARIANTS:
            v = g[name]
            c = v.get("change")
            change = "" if c is None else (f"{c['mean']:+.3f} ({c['low']:+.3f} to "
                                           f"{c['high']:+.3f})")
            L.append(f"| {name[0].upper() + name[1:]} | {v['median']:+.3f} | {v['mean']:+.3f} | "
                     f"{change} | " + ("" if c is None else f"{v['median_change']:+.3f}") + " | "
                     + ("" if c is None else str(v["better"])) + f" | {v['rmse']:.3f} | "
                     f"{100 * v['named']['margin 0.0']['share']:.1f} | "
                     f"{100 * v['named']['margin 1.0']['share']:.1f} |")
        L.append("")
    L += ["The error over all molecules is the root of the mean squared error of every held-out "
          "molecule of every target, averaged over the fold seeds.", "",
          "## The reading rule", ""]
    for rule in (MAIN, SECOND):
        L.append(f"With {rule.replace(' held out', '')} held out: "
                 + ("these blocks gain: " + ", ".join(r["gains"][rule]) + "."
                    if r["gains"][rule] else "no handedness block gains."))
    L += ["", "The first part of the gate of MC3 is "
          + ("met." if r["gains"][MAIN] else "not met."), "",
          "## The expectations written before the run", ""]
    text = {"1": "the control reproduces the stored q2 of every target"
                 + ("" if r["control"] is None else f" (largest difference {r['control']:.1e})"),
            "2": "no block gains with whole scaffolds held out",
            "3": "the centres at the stereocentres lower q2 less than the centres at every centre",
            "4": "the shape block lowers q2",
            "5": "no block gains with whole pairs held out",
            "6": "the two-point kernel does not predict the potency of a new scaffold (median q2 "
                 "below 0.1)",
            "7": "the potency models with the centres at the stereocentres name the better "
                 "enantiomer above chance"}
    for k, held in r["expectations"].items():
        L.append(f"{k}. {text[k]}: " + ("not run" if held is None else "held" if held
                                         else "did not hold"))
    L += ["", f"Run time {o['seconds'] / 60:.0f} minutes.", ""]
    out = "\n".join(L)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    if not a.report:
        run()
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
