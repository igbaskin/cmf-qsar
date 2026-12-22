#!/usr/bin/env python
"""
Enantiomer pairs with conformer ensembles: the open point of plan item MC3.

The question
------------
run_enantiomers.py reads each member of a pair in one conformation.  The second member is the
exact reflection of the first.  The plan left one point open: a receptor may select different
conformations of the two enantiomers, and one conformation cannot show which shapes a molecule
can take.  Here each member is a set of conformations, and the handedness channels are the mean
over the set.

Two kinds of handedness channels exist in this program:

  centres  the channels of `cmfqsar/stereo.py` (item C7): at every stereocentre, the signed
           volume of the three bonds to the neighbours of highest weight.  They are a sum over
           atoms.  The bond directions at a centre hardly change with the conformation.
  shape    the signed three-point channels of `cmfqsar/invariant.py` (item C5): the signed
           volume of three field-weighted vectors of the whole molecule, in two radial shells.
           They depend on the conformation.  On single conformations they carried nothing
           that transfers between molecules (run_chirality.py).

The ensembles
-------------
The first member of a pair: its stored conformation and up to ten more from the distance
geometry of RDKit (ETKDG, a fixed seed that is not zero, not optimised, equal weights).  A new
conformation is kept only when the configuration read from its coordinates is that of the
stored one.  The second member: the reflections of the same conformations.  So the channels of
the second member are the exact negatives of those of the first, as on one conformation.

What stays the same as in run_enantiomers.py
--------------------------------------------
The 51 targets with at least 15 pairs, each fitted on its own; the two-point kernel of the
stored conformation; the handedness block beside it with half of the squared norm; the folds,
the regularisation grid and the nested choice; whole scaffolds held out (the main rule) and
whole pairs held out (the second rule).  Only the handedness block changes.  The model without
that block must name the better enantiomer in exactly 50.0 % of the pairs.

The variants of the handedness block
------------------------------------
  centres, one conformation     the published result; a control of this script
  centres, ensemble mean
  shape, one conformation
  shape, ensemble mean
  centres (one conformation) and shape (ensemble mean) side by side
  none

READING RULE AND EXPECTATIONS (written before any fit of this script was run)
---------------------------------------------------------------------------
The number that is read: the share of the pairs that differ by at least one log unit whose
better enantiomer is named, with whole scaffolds held out, counted over all targets.  Conformer
ensembles add to MC3 when one of the three ensemble variants is above "centres, one
conformation" and the interval of the difference is clear of zero.  The interval comes from a
bootstrap over the pairs (4,000 draws).  Three comparisons are made, so it is the 98.3 %
interval.
  1. The control reproduces the stored result: 676 of 1,144 pairs (59.1 %).
  2. "centres, ensemble mean" is within one point of the control: the channels at a centre
     hardly depend on the conformation.  The median cosine between the centre channels of two
     conformations of one molecule is above 0.95.
  3. "shape, one conformation" is at chance: its interval holds 50 %.
  4. "shape, ensemble mean" is at chance as well: its interval holds 50 %.
  5. The shape channels of two single conformations of one molecule agree poorly (median cosine
     below 0.5), and the means of two halves of an ensemble agree better than that.
  6. The side-by-side variant is not above the control: the interval of the difference holds
     zero.
  7. The model without a handedness block names exactly 50.0 % in every target, under both
     fold rules.
  8. With whole pairs held out the verdict of the rule is the same.
If 2, 4 and 6 hold, the open point of MC3 is closed for the channels that this program has:
conformations do not change what they read.

Added after the first run (22 December 2026)
--------------------------------------------
The first run gave the side-by-side variant 61.5 % against 59.1 % for the control.  That gain
could come from the shape channels themselves and not from the ensemble.  One variant was
added to separate the two: centres and shape side by side, both of one conformation.  It and
the three comparisons made with it are not part of the reading rule.  The run was repeated
with it; every number of the first run came out the same.

Result (22 December 2026; 3,797 pairs, 1,144 of them differ by at least one log unit)
--------------------------------------------------------------------------------------
Conformer ensembles do not add with whole scaffolds held out.  Expectations 1, 2, 5, 6 and 7
held; 3, 4 and 8 did not.
  * The control reproduces the stored result (59.1 %).  The centre channels as an ensemble
    mean give 59.0 %: the median cosine between two conformations is 1.000.
  * The shape channels are above chance, which was not expected: 55.2 % (52.3 to 58.0) on one
    conformation and 56.1 % (53.2 to 59.0) as an ensemble mean.  Two single conformations of
    one molecule agree with a median cosine of 0.08, the means of two halves of an ensemble
    with 0.39.
  * Side by side with the ensemble shape: 61.5 %, +2.4 points over the control (-0.9 to +5.6),
    so the rule is not met.  With whole pairs held out: 64.9 %, +4.4 (+1.1 to +7.8), so the
    rule is met there, and the two fold rules give different verdicts.
  * The added variant: the gain belongs to the shape channels more than to the ensemble.
    Side by side with the shape of one conformation gives 60.2 % (scaffolds) and 63.8 %
    (pairs); the ensemble adds +1.3 (-1.8 to +4.5) and +1.1 (-1.9 to +4.3) to that.
  * Without a handedness block: exactly 50.0 % in every target.

Usage
-----
    python benchmarks/run_enantiomer_ensembles.py           # about 30 minutes
    python benchmarks/run_enantiomer_ensembles.py --report
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402

from cmfqsar.invariant import AutocorrelationSpec, chirality  # noqa: E402
from cmfqsar.model import r2_score  # noqa: E402
from cmfqsar.stereo import StereoSpec, centre_channels  # noqa: E402

import run_enantiomers as E  # noqa: E402

RDLogger.DisableLog("rdApp.*")

RESULTS = os.path.join(HERE, "results", "enantiomer_ensembles")
STORED = os.path.join(E.RESULTS, "enantiomers.json")
CONFORMERS = 10
EMBED_SEED = 20261222                 # not zero: RDKit takes zero as "no seed"
#: the shells of the shape channels: the middle distance grid of run_chirality.py, two shells
SHAPE = AutocorrelationSpec(sigma=0.75, step=0.75, d_max=12.0, chirality=True,
                            chirality_shells=2)
ONE, C_ENS, S_ONE, S_ENS, BOTH = ("centres, one conformation", "centres, ensemble mean",
                                  "shape, one conformation", "shape, ensemble mean",
                                  "centres (one conformation) and shape (ensemble mean)")
#: added after the first run was read (see "Added after the first run" in the docstring)
BOTH_ONE = "centres and shape, both of one conformation"
VARIANTS = (ONE, C_ENS, S_ONE, S_ENS, BOTH, BOTH_ONE)
COMPARED = (C_ENS, S_ENS, BOTH)       # the three comparisons of the reading rule
MAIN, SECOND = "scaffolds held out", "pairs held out"
MARGIN = 1.0
DRAWS = 4000
LEVEL = 100.0 * (1.0 - 0.05 / len(COMPARED))


def configuration(mol, conf_id, atoms):
    """The configuration codes of `atoms`, read from the coordinates of one conformation."""
    probe = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(probe, confId=conf_id)
    return tuple(probe.GetAtomWithIdx(a).GetProp("_CIPCode")
                 if probe.GetAtomWithIdx(a).HasProp("_CIPCode") else "" for a in sorted(atoms))


def conformations(mol, centres, n=CONFORMERS, seed=EMBED_SEED):
    """Coordinates of the stored conformation and of up to `n` new ones with its configuration."""
    stored = mol.GetConformer().GetPositions()
    work = Chem.Mol(mol)
    first = work.GetConformer().GetId()
    want = configuration(work, first, centres)
    try:
        ids = list(AllChem.EmbedMultipleConfs(work, n, randomSeed=seed, clearConfs=False))
    except Exception:
        ids = []
    out = [np.asarray(stored, float)]
    for cid in ids:
        if cid != first and configuration(work, cid, centres) == want:
            out.append(np.asarray(work.GetConformer(cid).GetPositions(), float))
    return out


def blocks_of(m, coords, centres, n_fields):
    """(centre channels at the stereocentres, shape channels) of one conformation."""
    at = replace(m, coords=np.asarray(coords, float))
    centre = np.zeros(n_fields * n_fields)
    for atom, part in centre_channels(at, StereoSpec(), n_fields=n_fields):
        if atom in centres:
            centre += part
    return centre, chirality(at, SHAPE)


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-12 and nb > 1e-12 else float("nan")


def handedness(d, mf, n_fields, pairs):
    """The handedness blocks of every molecule of one target, and how stable they are."""
    n = len(mf)
    width_c, width_s = n_fields * n_fields, len(chirality(mf[pairs[0][0]], SHAPE))
    S = {ONE: np.zeros((n, width_c)), C_ENS: np.zeros((n, width_c)),
         S_ONE: np.zeros((n, width_s)), S_ENS: np.zeros((n, width_s))}
    stable = {"centres single": [], "centres halves": [], "shape single": [], "shape halves": []}
    sizes = []
    mirror = np.array([1.0, 1.0, -1.0])
    worst = 0.0
    for i, j in pairs:
        first, second = d["mols"][i], d["mols"][j]
        gap = np.abs(first.GetConformer().GetPositions() * mirror
                     - second.GetConformer().GetPositions()).max()
        if first.GetNumAtoms() != second.GetNumAtoms() or gap > 1e-3:
            raise SystemExit("a second member is not the reflection of the first in z")
        confs = conformations(first, d["centres"][i])
        sizes.append(len(confs))
        got = [blocks_of(mf[i], c, d["centres"][i], n_fields) for c in confs]
        mirrored = [blocks_of(mf[j], c * mirror, d["centres"][j], n_fields) for c in confs]
        for (ONE_KEY, ENS_KEY), k in (((ONE, C_ENS), 0), ((S_ONE, S_ENS), 1)):
            S[ONE_KEY][i], S[ONE_KEY][j] = got[0][k], mirrored[0][k]
            S[ENS_KEY][i] = np.mean([g[k] for g in got], axis=0)
            S[ENS_KEY][j] = np.mean([g[k] for g in mirrored], axis=0)
            worst = max(worst, float(np.abs(S[ENS_KEY][i] + S[ENS_KEY][j]).max())
                        / (float(np.abs(S[ENS_KEY][i]).max()) or 1.0))
            name = "centres" if k == 0 else "shape"
            if len(got) >= 3:
                stable[name + " single"].append(cosine(got[1][k], got[2][k]))
            if len(got) >= 1 + CONFORMERS:
                half = CONFORMERS // 2
                stable[name + " halves"].append(cosine(
                    np.mean([g[k] for g in got[1:1 + half]], axis=0),
                    np.mean([g[k] for g in got[1 + half:1 + 2 * half]], axis=0)))
    S[BOTH] = None                         # joined after each block is put on its own scale
    return S, stable, sizes, worst


def standard(S):
    """Columns divided by their spread; columns without spread are dropped."""
    sd = np.std(S, axis=0)
    keep = sd > 1e-12
    return S[:, keep] / sd[keep]


def target_run(d, folds=E.FOLDS, seed=E.SEED):
    pairs = E.pair_index(d)
    mf, n_fields = E.fields_of(d)
    y = E.centred(d["y"], pairs)
    scaffolds = E.scaffold_groups(d["mols"])
    E.check_groups(scaffolds, pairs)
    E.check_groups(list(d["group"]), pairs)
    S, stable, sizes, worst = handedness(d, mf, n_fields, pairs)
    # side by side: each block on its own scale and with the same share of the squared norm
    a = standard(S[ONE])
    for key, shape in ((BOTH, S_ENS), (BOTH_ONE, S_ONE)):
        b = standard(S[shape])
        if a.shape[1] and b.shape[1]:
            S[key] = np.hstack([a / np.sqrt(a.shape[1]), b / np.sqrt(b.shape[1])])
        else:
            S[key] = a if a.shape[1] else b
    row = {"set": d["target"], "pairs": len(pairs),
           "conformations per member, mean": float(np.mean(sizes)),
           "members with the stored conformation only": int(np.sum(np.asarray(sizes) == 1)),
           "largest sum of the two members' ensemble channels, relative": worst,
           "stability": {k: [v for v in vals if np.isfinite(v)] for k, vals in stable.items()},
           "variants": {}}
    for name in VARIANTS + (E.NONE,):
        block = np.zeros((len(mf), 0)) if name == E.NONE else S[name]
        ks = E.kernels_with(mf, n_fields, block)
        row["variants"][name] = {"columns": int(block.shape[1])}
        for rule, kind in E.GROUPINGS.items():
            groups = list(d["group"]) if kind == "pair" else scaffolds
            pred, _chosen = E.nested(ks, y, groups, folds=folds, seed=seed)
            ok = np.isfinite(pred)
            row["variants"][name][rule] = {
                "q2": float(r2_score(y[ok], pred[ok])) if ok.sum() > 2 else float("nan"),
                "ranking": E.ranking(pred, d["y"], pairs),
                "differences": E.differences(pred, d["y"], pairs)}
        r = row["variants"][name][MAIN]["ranking"]["margin 0.0"]
        print(f"  {name:55s} {100 * r['share']:.1f} % of {r['pairs']}", flush=True)
    return row


def run(results=RESULTS, data=E.DATA, folds=E.FOLDS, seed=E.SEED):
    os.makedirs(results, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(data, "*.sdf")))
    if not paths:
        raise SystemExit(f"no sets in {data}; run examples/make_enantiomer_examples.py first")
    t0 = time.time()
    sets, _whole = E.gather(paths)
    out = {"conformers": CONFORMERS, "embed_seed": EMBED_SEED, "folds": folds, "seed": seed,
           "targets": []}
    for d in sets:
        if len(E.pair_index(d)) < E.MIN_PAIRS_PER_TARGET:
            continue
        print(f"{d['target']} ({len(E.pair_index(d))} pairs, {time.time() - t0:.0f} s):",
              flush=True)
        out["targets"].append(target_run(d, folds=folds, seed=seed))
    out["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(results, "enantiomer_ensembles.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


# --------------------------------------------------------------------------- #
# Reading the result
# --------------------------------------------------------------------------- #
def scores(rows, name, rule, margin=MARGIN):
    """1, 0 or 0.5 for every held-out pair that differs by at least `margin`, in a fixed
    order, and the measured differences that the order is checked with."""
    got = np.array([v for row in rows for v in row["variants"][name][rule]["differences"]])
    use = np.abs(got[:, 1]) >= margin
    pred, want = got[use, 0], got[use, 1]
    s = np.where(np.abs(pred) <= E.TIE, 0.5, (np.sign(pred) == np.sign(want)).astype(float))
    return s, want


def difference(a, b, draws=DRAWS, seed=0, level=LEVEL):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.RandomState(seed)
    boot = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(draws)]
    tail = (100.0 - level) / 2.0
    return {"mean": float(d.mean()), "low": float(np.percentile(boot, tail)),
            "high": float(np.percentile(boot, 100.0 - tail))}


def read(o: dict) -> dict:
    rows = o["targets"]
    out = {"shares": {}, "differences": {}, "expectations": {}}
    for rule in (MAIN, SECOND):
        base, want = scores(rows, ONE, rule)
        out["shares"][rule] = {}
        out["differences"][rule] = {}
        for name in VARIANTS + (E.NONE,):
            s, w = scores(rows, name, rule)
            if not np.array_equal(w, want):
                raise SystemExit("the pairs of two variants are not in the same order")
            right = float(s.sum())
            out["shares"][rule][name] = {
                "right": right, "pairs": int(len(s)), "share": right / len(s),
                "interval": E.wilson(right, len(s)),
                "all pairs": E.pooled_ranking(rows, name, rule)["margin 0.0"]}
            if name in COMPARED:
                out["differences"][rule][name] = difference(s, base)
        if BOTH_ONE in rows[0]["variants"]:
            pairs_of = lambda a, b: difference(scores(rows, a, rule)[0],      # noqa: E731
                                               scores(rows, b, rule)[0], level=95.0)
            out.setdefault("added", {})[rule] = {
                "side by side: ensemble shape minus one-conformation shape":
                    pairs_of(BOTH, BOTH_ONE),
                "shape alone: ensemble minus one conformation": pairs_of(S_ENS, S_ONE),
                "side by side with one-conformation shape minus the control":
                    pairs_of(BOTH_ONE, ONE)}
    adds = {rule: any(v["low"] > 0.0 for v in out["differences"][rule].values())
            for rule in (MAIN, SECOND)}
    out["adds"] = adds
    stable = {k: float(np.median([v for row in rows for v in row["stability"][k]]))
              for k in rows[0]["stability"]}
    out["stability"] = stable
    sh = out["shares"][MAIN]
    holds = lambda name: sh[name]["interval"][0] <= 0.5 <= sh[name]["interval"][1]  # noqa: E731
    exact = all(abs(row["variants"][E.NONE][rule]["ranking"][f"margin {m:.1f}"]["share"] - 0.5)
                < 1e-12 for row in rows for rule in (MAIN, SECOND) for m in E.MARGINS
                if row["variants"][E.NONE][rule]["ranking"][f"margin {m:.1f}"]["pairs"])
    stored = None
    if os.path.exists(STORED):
        with open(STORED, encoding="utf-8") as fh:
            old = json.load(fh)
        r = E.pooled_ranking(old["difference"], "stereocentres only", MAIN)[f"margin {MARGIN:.1f}"]
        stored = {"right": r["share"] * r["pairs"], "pairs": r["pairs"]}
    out["stored"] = stored
    d = out["differences"][MAIN]
    out["expectations"] = {
        "1": None if stored is None else bool(abs(stored["right"] - sh[ONE]["right"]) < 1e-6
                                              and stored["pairs"] == sh[ONE]["pairs"]),
        "2": bool(abs(sh[C_ENS]["share"] - sh[ONE]["share"]) <= 0.01
                  and stable["centres single"] > 0.95),
        "3": bool(holds(S_ONE)), "4": bool(holds(S_ENS)),
        "5": bool(stable["shape single"] < 0.5
                  and stable["shape halves"] > stable["shape single"]),
        "6": bool(d[BOTH]["low"] <= 0.0), "7": bool(exact),
        "8": bool(adds[MAIN] == adds[SECOND])}
    return out


def report(results=RESULTS) -> str:
    with open(os.path.join(results, "enantiomer_ensembles.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    r = read(o)
    rows = o["targets"]
    pairs = sum(row["pairs"] for row in rows)
    mean_size = float(np.sum([row["conformations per member, mean"] * row["pairs"]
                              for row in rows]) / pairs)
    alone = sum(row["members with the stored conformation only"] for row in rows)
    worst = max(row["largest sum of the two members' ensemble channels, relative"]
                for row in rows)
    L = ["# Enantiomer pairs with conformer ensembles (MC3)", "",
         f"{pairs} pairs of mirror images over {len(rows)} targets, each target fitted on its "
         "own. A member of a pair is its stored conformation and up to "
         f"{o['conformers']} more (mean {mean_size:.1f} conformations per member; {alone} "
         "members have the stored one only). The second member is the reflection of every "
         "conformation of the first, so its handedness channels are the exact negatives "
         f"(largest relative sum of the two: {worst:.1e}). Only the handedness block of the "
         "model changes between the rows; the two-point kernel is that of the stored "
         "conformation.", ""]
    width = {name: rows[0]["variants"][name]["columns"] for name in rows[0]["variants"]}
    for name in (BOTH, BOTH_ONE):          # the stored number is after empty columns are dropped
        if name in width:
            width[name] = width[ONE] + width[S_ENS]
    for rule in (MAIN, SECOND):
        L += [f"## Share of pairs whose better enantiomer is named, {rule}", "",
              "| Handedness block | Columns | Pairs that differ by at least one log unit: "
              "share named, % | 95 % interval, % | Named of pairs | All pairs: share named, % | "
              f"Difference to the first row, points ({LEVEL:.1f} % interval) |",
              "|---|---|---|---|---|---|---|"]
        for name in VARIANTS + (E.NONE,):
            s = r["shares"][rule][name]
            d = r["differences"][rule].get(name)
            diff = "" if d is None else (f"{100 * d['mean']:+.1f} ({100 * d['low']:+.1f} to "
                                         f"{100 * d['high']:+.1f})")
            if name not in rows[0]["variants"]:
                continue
            L.append(f"| {name} | {width[name]} | "
                     f"{100 * s['share']:.1f} | {100 * s['interval'][0]:.1f} to "
                     f"{100 * s['interval'][1]:.1f} | {s['right']:g} of {s['pairs']} | "
                     f"{100 * s['all pairs']['share']:.1f} | {diff} |")
        L.append("")
    if "added" in r:
        L += ["## Added after the first run: does the gain come from the ensemble?", "",
              "The first run showed a gain of the side-by-side variant. It could come from the "
              "shape channels themselves and not from the ensemble. These comparisons were not "
              "part of the reading rule. Difference of the share among the pairs that differ by "
              "at least one log unit, in points, with a 95 % interval.", "",
              "| Comparison | " + " | ".join(rule.capitalize() for rule in (MAIN, SECOND)) + " |",
              "|---|---|---|"]
        for key in r["added"][MAIN]:
            cells = [r["added"][rule][key] for rule in (MAIN, SECOND)]
            L.append(f"| {key[0].upper() + key[1:]} | " + " | ".join(
                f"{100 * d['mean']:+.1f} ({100 * d['low']:+.1f} to {100 * d['high']:+.1f})"
                for d in cells) + " |")
        L.append("")
    st = r["stability"]
    L += ["## How much the channels of one molecule change with the conformation", "",
          "Median cosine between the channels of one first member, over all pairs. 1 means "
          "that the conformation changes nothing.", "",
          "| Channels | Two single new conformations | Means of two halves of the ensemble "
          "(five conformations each) |", "|---|---|---|",
          f"| centres | {st['centres single']:.3f} | {st['centres halves']:.3f} |",
          f"| shape | {st['shape single']:.3f} | {st['shape halves']:.3f} |", "",
          "## The reading rule", "",
          "Conformer ensembles " + ("add" if r["adds"][MAIN] else "do not add")
          + " to the naming of the better enantiomer with whole scaffolds held out, and "
          + ("add" if r["adds"][SECOND] else "do not add") + " with whole pairs held out.", "",
          "## The expectations written before the run", ""]
    text = {"1": "the control reproduces the stored result"
                 + ("" if r["stored"] is None else
                    f" ({r['stored']['right']:g} of {r['stored']['pairs']} stored)"),
            "2": "the centre channels as an ensemble mean are within one point of the control, "
                 "and two conformations agree above 0.95",
            "3": "the shape channels of one conformation are at chance",
            "4": "the shape channels as an ensemble mean are at chance",
            "5": "two single conformations agree poorly in the shape channels (below 0.5), and "
                 "the halves of an ensemble agree better",
            "6": "centres and shape side by side are not above the control",
            "7": "without a handedness block exactly 50.0 % in every target",
            "8": "the verdict is the same with whole pairs held out"}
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
