#!/usr/bin/env python
"""
How much of the kernel should the handedness block carry?  The last limit of item MC3.

The question
------------
run_enantiomer_potency.py measured whether a handedness block improves the potency itself, and
found that none of four blocks does.  One limit of that measurement was stated with the result:
the block always carried half of the squared norm of the description.  Half is a large share
for channels that describe one difference inside a pair, and a block that is too large can
lower q2 even when its columns hold real information.  So the share is now offered to the model
as a choice, made inside the training part of every fold, exactly as the distance grid and the
regularisation already are.

If the share 0 is chosen in most folds, the model is saying that it does not want the block at
any size, and the first part of the gate of MC3 can be closed as not met with no size left
untried.  If a small share is chosen and q2 rises, the earlier result was an effect of the size
alone and the gate is met.

The models
----------
The same 51 targets with at least 15 pairs, each fitted on its own, and the same potency
(pAffinity) as the target value.  Kernel ridge regression on the two-point kernel with a
handedness block beside it.  The share of the squared norm that the block carries is now one of
0, 0.1, 0.25 and 0.5, where 0 is the two-point kernel alone and 0.5 is the fixed share of the
earlier runs.  The share, the distance grid (three) and the regularisation (six) are chosen
together inside the training part by cross-validation, so the choice never sees the fold being
predicted.  Whole scaffolds are held out (the main rule) and whole pairs as the second rule;
ten folds, repeated with five fold seeds.

  two-point                                  no handedness block: the reference
  centres at the stereocentres, share chosen  the centre channels of `cmfqsar/stereo.py` (C7)
  shape, share chosen                         the handedness channels of the whole shape (C5)
  centres and shape, share chosen             the two side by side, each with half of the block

The rows for the fixed share of one half are not fitted again.  They are read from
`results/enantiomer_potency/enantiomer_potency.json`, which holds exactly these blocks on
exactly these targets and folds.

READING RULE AND EXPECTATIONS (written before any fit of this script was run)
---------------------------------------------------------------------------
For each target and variant, q2 is the mean over the five fold seeds.  The number that is read
is the change of q2 against the two-point kernel, averaged over the 51 targets, with whole
scaffolds held out.  A block gains when this mean change is above zero and its interval is
clear of zero.  The interval is a bootstrap over the targets (4,000 draws); three blocks are
compared, so it is the 98.33 % interval.  The first part of the gate of MC3 is met when at
least one block gains.  When no block gains and every interval holds zero, the size of the
block is no longer a limit of the result: the model was free to choose any of four sizes and
gained nothing.
  1. The control reproduces the stored q2 of the two-point kernel for every target (fold seed 0).
  2. The share 0 is the most frequent choice over all folds, for every block.
  3. No block gains: the first part of the gate stays not met.
  4. Choosing the share is better than the fixed half: for every block the mean change of q2 is
     nearer to zero than the stored value for the fixed half.
  5. Every interval of the mean change holds zero, so the chosen share neither gains nor loses.
  6. With whole pairs held out no block gains either.
  7. The models name the better enantiomer less often than those with the fixed half, because
     the block is dropped in most folds; the share falls towards 50 %.

Result (22 December 2026; 7,594 molecules of 3,797 pairs, 51 targets, 110 minutes)
----------------------------------------------------------------------------------
No block gains.  The first part of the gate of MC3 stays not met, and the size of the block is
no longer a limit: the model was free to choose among four sizes and gained nothing at any of
them.  All seven expectations held.
  * Share 0 is the most frequent choice: 48.0 % of the folds for the centres at the
    stereocentres, 57.5 % for the shape, 52.2 % for the two side by side.  Share 0.5 is still
    chosen in 21 to 23 % of the folds, so the choice is not a refusal of the block everywhere.
  * Whole scaffolds held out, mean change of q2 against the two-point kernel, share chosen:
    centres at the stereocentres -0.003 (-0.026 to +0.022), shape -0.013 (-0.036 to +0.004),
    the two side by side -0.014 (-0.053 to +0.010).  Every interval holds zero.
  * Choosing the share removes most of the loss of the fixed half (-0.039, -0.030 and -0.027 on
    the same targets and folds) but turns none of it into a gain.
  * Whole pairs held out: +0.003 (-0.015 to +0.022), -0.004 (-0.014 to +0.008) and +0.001
    (-0.011 to +0.014).  Level with the two-point kernel, and no gain.
  * The better enantiomer is named less often than with the fixed half, as expected: 57.3 %
    against 59.1 % (centres at the stereocentres), 52.9 % against 55.3 % (shape) and 57.3 %
    against 60.1 % (the two side by side), of the pairs that differ by a log unit or more.
  * The control reproduces the stored q2 of the two-point kernel of every target exactly.
So the model treats the handedness block as something it can take or leave: it keeps a part of
it in about half of the folds, and q2 ends where the two-point kernel already was.

Usage
-----
    python benchmarks/run_enantiomer_share.py           # 110 minutes
    python benchmarks/run_enantiomer_share.py --report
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

from cmfqsar.invariant import (autocorrelation_kernel, block_sizes,  # noqa: E402
                               channel_scale, feature_matrix)
from cmfqsar.model import r2_score  # noqa: E402

import run_chirality as C  # noqa: E402
import run_enantiomer_potency as P  # noqa: E402
import run_enantiomers as E  # noqa: E402

RESULTS = os.path.join(HERE, "results", "enantiomer_share")
#: the result of the fixed share of one half, read rather than fitted again
STORED = os.path.join(P.RESULTS, "enantiomer_potency.json")
#: the shares of the squared norm offered to the model; 0 is the two-point kernel alone
SHARES = (0.0, 0.1, 0.25, 0.5)
FIXED = 0.5
SEEDS = P.SEEDS
TWO = P.TWO
#: the blocks whose share is chosen, named as in run_enantiomer_potency.py
BLOCKS = (P.STEREO, P.SHAPE, P.BOTH)
VARIANTS = (TWO,) + BLOCKS
MAIN, SECOND = P.MAIN, P.SECOND
MARGINS = P.MARGINS
DRAWS = P.DRAWS
LEVEL = 100.0 * (1.0 - 0.05 / len(BLOCKS))
#: the margin at which the share named is reported in the table, in log units
LAST = MARGINS[-1]
#: the name of the two-point variant in the stored file of run_enantiomers.py
STORED_TWO = P.STORED_NAMES[TWO]


def block_scale(n_fields_columns: int, n_block_columns: int, share: float) -> float:
    """The factor that gives the handedness block `share` of the squared norm of a row.

    The field part of a row has `n_fields_columns` columns, each already scaled to a spread of
    about one, so its squared norm is about `n_fields_columns`.  The block has
    `n_block_columns` columns of spread one.  Multiplying the block by this factor makes its
    squared norm `n_fields_columns * share / (1 - share)`, which is `share` of the total.  At
    share 0.5 the factor is `sqrt(n_fields_columns / n_block_columns)`, the fixed value of
    `run_enantiomers.kernels_with`.
    """
    if share <= 0.0 or not n_block_columns:
        return 0.0
    return float(np.sqrt(n_fields_columns / n_block_columns * share / (1.0 - share)))


def kernels_for_shares(mf, n_fields, S, shares=SHARES):
    """One kernel for every distance grid and every share of the handedness block.

    The list is passed to `run_enantiomers.nested`, which already chooses among a list of
    kernels inside the training part.  The share is therefore chosen on the same terms as the
    grid and the regularisation, and never on the fold being predicted.  `labels` says which
    grid and which share each kernel belongs to.
    """
    S = np.asarray(S, float)
    sd = np.std(S, axis=0) if len(S) else np.zeros(S.shape[1])
    keep = sd > 1e-12
    S = S[:, keep] / sd[keep] if keep.any() else np.zeros((len(mf), 0))
    out, labels = [], []
    for g, spec in enumerate(C._specs(0)):
        X = feature_matrix(mf, spec, n_fields=n_fields)
        scale = channel_scale(X, spec.n_bins, blocks=block_sizes(spec, n_fields))
        Xs = X * scale
        for share in shares:
            f = block_scale(Xs.shape[1], S.shape[1], float(share))
            Z = np.hstack([Xs, S * f]) if f else Xs
            out.append(autocorrelation_kernel(Z, scale=np.ones(Z.shape[1]),
                                              n_bins=Z.shape[1], blocks=[Z.shape[1]]))
            labels.append({"grid": g, "share": float(share)})
    return out, labels


def target_run(d, seeds=SEEDS, folds=E.FOLDS, shares=SHARES):
    pairs = E.pair_index(d)
    mf, n_fields = E.fields_of(d)
    y = np.asarray(d["y"], float)
    scaffolds = E.scaffold_groups(d["mols"])
    E.check_groups(scaffolds, pairs)
    E.check_groups(list(d["group"]), pairs)
    blocks = P.blocks_of(d, mf, n_fields)
    row = {"target": d["target"], "pairs": len(pairs), "molecules": int(len(y)),
           "variants": {}}
    for name in VARIANTS:
        if name == TWO:
            ks, labels = kernels_for_shares(mf, n_fields, blocks[TWO], shares=(0.0,))
        else:
            ks, labels = kernels_for_shares(mf, n_fields, blocks[name], shares=shares)
        row["variants"][name] = {"columns": int(blocks[name].shape[1])}
        for rule, kind in E.GROUPINGS.items():
            groups = list(d["group"]) if kind == "pair" else scaffolds
            got = {"q2": [], "sse": [], "n": [], "shares": [],
                   "right": {m: [] for m in MARGINS}, "of": {m: [] for m in MARGINS}}
            for seed in seeds:
                pred, chosen = E.nested(ks, y, groups, folds=folds, seed=seed)
                ok = np.isfinite(pred)
                got["q2"].append(float(r2_score(y[ok], pred[ok])) if ok.sum() > 2
                                 else float("nan"))
                got["sse"].append(float(np.sum((y[ok] - pred[ok]) ** 2)))
                got["n"].append(int(ok.sum()))
                got["shares"].append([labels[c["grid"]]["share"] for c in chosen])
                rank = E.ranking(pred, y, pairs, margins=(0.0, 1.0))
                for m in MARGINS:
                    got["right"][m].append(float(rank[m]["share"] * rank[m]["pairs"])
                                           if rank[m]["pairs"] else 0.0)
                    got["of"][m].append(int(rank[m]["pairs"]))
            row["variants"][name][rule] = got
        q = row["variants"][name][MAIN]["q2"]
        picked = [s for seed in row["variants"][name][MAIN]["shares"] for s in seed]
        print(f"  {name:42s} q2 {np.mean(q):+.3f}  share 0 in "
              f"{100 * np.mean(np.asarray(picked) == 0.0):.0f} % of the folds", flush=True)
    return row


def run(results=RESULTS, data=E.DATA, seeds=SEEDS, shares=SHARES):
    os.makedirs(results, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(data, "*.sdf")))
    if not paths:
        raise SystemExit(f"no sets in {data}; run examples/make_enantiomer_examples.py first")
    t0 = time.time()
    sets, _whole = E.gather(paths)
    out = {"seeds": list(seeds), "folds": E.FOLDS, "shares": list(shares), "targets": []}
    for d in sets:
        if len(E.pair_index(d)) < E.MIN_PAIRS_PER_TARGET:
            continue
        print(f"{d['target']} ({len(E.pair_index(d))} pairs, {time.time() - t0:.0f} s):",
              flush=True)
        out["targets"].append(target_run(d, seeds=seeds, shares=shares))
    out["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(results, "enantiomer_share.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


# --------------------------------------------------------------------------- #
# Reading the result
# --------------------------------------------------------------------------- #
def summary(rows, name, rule, seeds):
    """Median and mean q2, the error over all molecules, and the share named, for one variant."""
    v = [row["variants"][name][rule] for row in rows]
    q = np.array([np.mean(x["q2"]) for x in v])
    rmse = float(np.mean([np.sqrt(sum(x["sse"][s] for x in v) / sum(x["n"][s] for x in v))
                          for s in range(seeds)]))
    named = {}
    for m in MARGINS:
        right = float(np.mean([sum(x["right"][m][s] for x in v) for s in range(seeds)]))
        of = int(sum(x["of"][m][0] for x in v))
        named[m] = {"right": right, "pairs": of, "share": right / of,
                    "interval": E.wilson(right, of)}
    return {"median": float(np.median(q)), "mean": float(np.mean(q)), "rmse": rmse,
            "named": named, "q2": q}


def chosen_shares(rows, name, rule, shares=SHARES):
    """How often each share was chosen, over every fold of every target and fold seed."""
    picked = [s for row in rows for seed in row["variants"][name][rule]["shares"] for s in seed]
    picked = np.asarray(picked, float)
    return {f"{share:g}": float(np.mean(picked == share)) for share in shares}


def stored_changes(path=STORED):
    """The mean change of q2 of the fixed share of one half, from the earlier run."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        o = json.load(fh)
    rows = o["targets"]
    out = {"targets": {}, "rules": {}}
    for rule in (MAIN, SECOND):
        two = np.array([np.mean(row["variants"][TWO][rule]["q2"]) for row in rows])
        got = {TWO: {"median": float(np.median(two)), "mean": float(np.mean(two))}}
        for name in BLOCKS:
            q = np.array([np.mean(row["variants"][name][rule]["q2"]) for row in rows])
            got[name] = {"median": float(np.median(q)), "mean": float(np.mean(q)),
                         "change": P.interval(q - two, level=LEVEL),
                         "better": int(np.sum(q - two > 0))}
            v = [row["variants"][name][rule] for row in rows]
            for m in MARGINS:
                right = float(np.mean([sum(x["right"][m][s] for x in v)
                                       for s in range(len(o["seeds"]))]))
                of = int(sum(x["of"][m][0] for x in v))
                got[name].setdefault("named", {})[m] = {"share": right / of}
        out["rules"][rule] = got
    out["targets"] = {row["target"]: float(row["variants"][TWO][MAIN]["q2"][0]) for row in rows}
    return out


def read(o: dict) -> dict:
    rows = o["targets"]
    seeds = len(o["seeds"])
    shares = tuple(o.get("shares", SHARES))
    old = stored_changes()
    out = {"rules": {}, "chosen": {}}
    for rule in (MAIN, SECOND):
        base = summary(rows, TWO, rule, seeds)
        got = {TWO: base}
        for name in BLOCKS:
            s = summary(rows, name, rule, seeds)
            change = s["q2"] - base["q2"]
            s["change"] = P.interval(change, level=LEVEL)
            s["better"] = int(np.sum(change > 0))
            s["median_change"] = float(np.median(change))
            got[name] = s
        for v in got.values():
            v.pop("q2", None)
        out["rules"][rule] = got
        out["chosen"][rule] = {name: chosen_shares(rows, name, rule, shares) for name in BLOCKS}
    gains = {rule: [name for name in BLOCKS if out["rules"][rule][name]["change"]["low"] > 0.0]
             for rule in (MAIN, SECOND)}
    out["gains"] = gains
    out["stored"] = None if old is None else old["rules"]
    control = None
    if old is not None:
        seen = [abs(row["variants"][TWO][MAIN]["q2"][0] - old["targets"][row["target"]])
                for row in rows if row["target"] in old["targets"]]
        control = max(seen) if len(seen) == len(rows) else None
    out["control"] = control
    main = out["rules"][MAIN]
    zero = {name: out["chosen"][MAIN][name]["0"] for name in BLOCKS}
    out["expectations"] = {
        "1": None if control is None else bool(control < 1e-9),
        "2": bool(all(z == max(out["chosen"][MAIN][name].values())
                      for name, z in zero.items())),
        "3": not gains[MAIN],
        "4": None if old is None else bool(all(
            abs(main[name]["change"]["mean"])
            < abs(old["rules"][MAIN][name]["change"]["mean"]) for name in BLOCKS)),
        "5": bool(all(main[name]["change"]["low"] <= 0.0 <= main[name]["change"]["high"]
                      for name in BLOCKS)),
        "6": not gains[SECOND],
        "7": None if old is None else bool(all(
            main[name]["named"][LAST]["share"] <= old["rules"][MAIN][name]["named"][LAST]["share"]
            for name in BLOCKS))}
    return out


def report(results=RESULTS) -> str:
    with open(os.path.join(results, "enantiomer_share.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    r = read(o)
    rows = o["targets"]
    shares = tuple(o.get("shares", SHARES))
    L = ["# The size of the handedness block, chosen inside the training part (MC3)", "",
         f"{sum(row['molecules'] for row in rows)} molecules of "
         f"{sum(row['pairs'] for row in rows)} pairs of mirror images over {len(rows)} targets, "
         "each target fitted on its own. The target value is the potency (pAffinity) of each "
         "molecule. Kernel ridge regression on the two-point kernel with a handedness block "
         "beside it. The share of the squared norm carried by the block is one of "
         + ", ".join(f"{s:g}" for s in shares)
         + ", chosen inside the training part of every fold together with the distance grid and "
         "the regularisation. Share 0 is the two-point kernel alone; share 0.5 is the fixed "
         f"share of the earlier runs. Ten folds, repeated with {len(o['seeds'])} fold seeds.", ""]
    for rule in (MAIN, SECOND):
        g = r["rules"][rule]
        s = None if r["stored"] is None else r["stored"][rule]
        L += [f"## The potency, {rule}", "",
              "| Handedness block | Size of the block | Median q2 over the targets | Mean q2 "
              f"over the targets | Mean change of q2 against the two-point kernel ({LEVEL:.2f} % "
              f"interval) | Targets where q2 is higher, of {len(rows)} | Error over all "
              "molecules, log units | Better enantiomer named, pairs that differ by at least "
              "one log unit, % |", "|---|---|---|---|---|---|---|---|"]
        v = g[TWO]
        L.append(f"| None (the reference) | none | {v['median']:+.3f} | {v['mean']:+.3f} | | | "
                 f"{v['rmse']:.3f} | {100 * v['named'][LAST]['share']:.1f} |")
        for name in BLOCKS:
            for size, w in (("fixed at one half", None if s is None else s[name]),
                            ("chosen in training", g[name])):
                if w is None:
                    continue
                c = w["change"]
                named = 100 * w["named"][LAST]["share"]
                L.append(f"| {name[0].upper() + name[1:]} | {size} | {w['median']:+.3f} | "
                         f"{w['mean']:+.3f} | {c['mean']:+.3f} ({c['low']:+.3f} to "
                         f"{c['high']:+.3f}) | {w['better']} | "
                         + (f"{w['rmse']:.3f}" if "rmse" in w else "") + f" | {named:.1f} |")
        L.append("")
    L += ["The rows for the fixed share of one half are the earlier measurement "
          "(`run_enantiomer_potency.py`) on the same targets, folds and fold seeds, read from "
          "its result file and not fitted again; it reports no error over all molecules for "
          "them here.", "",
          "## Which size the model chose", "",
          "Share of all folds, over every target and fold seed. A fold that chose share 0 used "
          "no handedness block at all.", "",
          "| Handedness block | " + " | ".join(f"Share {s:g} chosen, % of the folds"
                                               for s in shares) + " |",
          "|---|" + "---|" * len(shares)]
    for name in BLOCKS:
        c = r["chosen"][MAIN][name]
        L.append(f"| {name[0].upper() + name[1:]} | "
                 + " | ".join(f"{100 * c[f'{s:g}']:.1f}" for s in shares) + " |")
    L += ["", "The table above is for whole scaffolds held out.", "",
          "## The reading rule", ""]
    for rule in (MAIN, SECOND):
        L.append(f"With {rule.replace(' held out', '')} held out: "
                 + ("these blocks gain: " + ", ".join(r["gains"][rule]) + "."
                    if r["gains"][rule] else "no handedness block gains."))
    L += ["", "The first part of the gate of MC3 is "
          + ("met." if r["gains"][MAIN] else "not met."), ""]
    if not r["gains"][MAIN] and r["expectations"]["5"]:
        L += ["The size of the block is no longer a limit of this result. The model was free to "
              "choose among " + ", ".join(f"{s:g}" for s in shares)
              + " inside the training part and gained nothing at any of them.", ""]
    L += ["## The expectations written before the run", ""]
    text = {"1": "the control reproduces the stored q2 of the two-point kernel for every target"
                 + ("" if r["control"] is None else f" (largest difference {r['control']:.1e})"),
            "2": "the share 0 is the most frequent choice for every block",
            "3": "no block gains with whole scaffolds held out",
            "4": "choosing the share is better than the fixed half for every block",
            "5": "every interval of the mean change holds zero",
            "6": "no block gains with whole pairs held out",
            "7": "the better enantiomer is named less often than with the fixed half"}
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
