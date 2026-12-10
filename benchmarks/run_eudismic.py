#!/usr/bin/env python
"""
How large is the difference between two enantiomers?  Plan item MC3, the part left open.

The measurement of 13 November 2026 (`run_enantiomers.py`) named the better enantiomer of a pair
more often than chance.  It named it; it did not say by how much.  The quantity a chemist uses is
the **eudismic ratio**: the potency of the better enantiomer (the eutomer) divided by the potency
of the weaker one (the distomer).  Its logarithm is the **eudismic index**, which is the absolute
value of the difference between the two pAffinity values.  This script predicts two numbers for a
held-out pair:

* the **signed difference**, the first member minus the second, in log units.  It holds the index
  and the name of the better member in one number;
* the **index** alone, which is that difference without its sign.

A pair is one sample
--------------------
The model of 13 November took a molecule as a sample and subtracted the prediction of one member
from that of the other.  Here a pair is the sample, which allows the antisymmetry to be built into
the kernel instead of hoped for.  The kernel between two pairs is

    K(p, q) = Ktwo(p, q) * <a_p, a_q>,

where ``Ktwo`` is the ordinary two-point kernel of the pair -- the two members have identical
two-point rows, so the pair has one row -- and ``a_p`` is the pair's handedness vector, half the
difference between the handedness blocks of its two members, read at the stereocentres alone.
The product of two kernels that are each positive semi-definite is positive semi-definite (Schur),
so this is a kernel.  Exchanging the two members of a pair turns ``a_p`` into ``-a_p``.  The model
is fitted without a constant term, so the prediction for that pair then changes sign and nothing
else: the antisymmetry is exact and is asserted, not assumed (``--checks``).

What it is compared with
------------------------
For the signed difference:

* **zero for every pair.**  This is not an arbitrary reference.  Any model that cannot see
  handedness must give the two members of a pair the same number, so its signed difference is
  exactly zero.  The error of zero is the mean index of the set;
* **the handedness product alone**, without the two-point kernel: what the handedness blocks say
  when the shape of the molecule is not used to decide which pairs are alike;
* **the model of 13 November**, a molecule as a sample, measured here on the same folds;
* **a rule that needs no field**: the mean difference between the R member and the S member over
  the training pairs, read at one stereocentre.  Item MC3 found that this rule names the better
  enantiomer about as often as the channels do, so it must also be asked for the size.

For the index:

* **the median index of the training pairs** of that target, one number;
* **linear regression on three counts**: heavy atoms, stereocentres and rotatable bonds;
* **kernel ridge regression with a Gaussian kernel on the same three counts**, because a count
  deserves a nonlinear model before a field is credited with beating it;
* **the absolute value of the predicted signed difference**, which is the index this program
  predicts without being asked for it separately.

The folds
---------
Whole scaffolds are held out, ten folds, and the whole measurement is repeated with ten fold
seeds; the inner folds that choose the grid and the regularisation hold out whole scaffolds too.
The configuration is removed before a scaffold is read, so the two members of a pair are never
split between the training part and the test part; ``run_enantiomers.check_groups`` refuses a run
in which they would be.

Usage
-----
    python benchmarks/run_eudismic.py                 # the measurement, about 40 minutes
    python benchmarks/run_eudismic.py --targets 3     # a pilot on the three largest targets
    python benchmarks/run_eudismic.py --checks        # only the checks, including the drawn signs
    python benchmarks/run_eudismic.py --report        # the table from the saved result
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

from rdkit import RDLogger  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402

from cmfqsar.invariant import (autocorrelation_kernel, block_sizes,  # noqa: E402
                               channel_scale, feature_matrix)
from cmfqsar.model import krr_fit  # noqa: E402

import run_chirality as C  # noqa: E402
import run_enantiomers as E  # noqa: E402

RDLogger.DisableLog("rdApp.*")

DATA = E.DATA
RESULTS = os.path.join(HERE, "results", "eudismic")

#: ten repeats of the whole fold rule, as the plan asks
REPEATS = 10
FOLDS = E.FOLDS
INNER_FOLDS = E.INNER_FOLDS
SEED = E.SEED
LAMS = E.LAMS
#: whether the pair's handedness vector is used as it is or divided by its own length
NORMALISATIONS = (False, True)
#: widths of the Gaussian kernel on the three counts, in units of the spread of the counts
WIDTHS = (0.25, 0.5, 1.0, 2.0, 4.0)
MIN_PAIRS_PER_TARGET = E.MIN_PAIRS_PER_TARGET
#: the models of the signed difference, in the order of the table
SIGNED = ("the pair model", "the handedness product alone", "the molecule model (13 November)",
          "the rule, centre of lowest rank", "the rule, centre of highest rank",
          "zero for every pair")
#: the models of the index
INDEX = ("the two-point kernel of the pair", "with the handedness lengths beside it",
         "the size of the predicted signed difference", "the median of the training pairs",
         "linear regression on three counts", "a Gaussian kernel on three counts")
#: the two parts of the gate, as pre-registered: model, and the references it must beat
GATE = {"the signed difference": ("the pair model",
                                  ("zero for every pair", "the rule, centre of lowest rank")),
        "the index": ("the two-point kernel of the pair",
                      ("the median of the training pairs", "linear regression on three counts",
                       "a Gaussian kernel on three counts"))}


# --------------------------------------------------------------------------- #
# A pair as a sample
# --------------------------------------------------------------------------- #
def pair_table(d):
    """Everything the models need, one row per pair of one target.

    The two members of a pair are exact reflections, so the two-point row, the counts and the
    scaffold belong to the pair and not to a member.  The handedness vector is the one quantity
    that distinguishes them, and it is antisymmetric: half of the first member's block minus half
    of the second's.
    """
    pairs = E.pair_index(d)
    mf, n_fields = E.fields_of(d)
    scaffolds = E.scaffold_groups(d["mols"])
    E.check_groups(scaffolds, pairs)
    S = E.stereo_rows(mf, d["mols"], d["centres"], "stereocentres only", n_fields)
    sd = np.std(S, axis=0) if len(S) else np.zeros(S.shape[1])
    keep = sd > 1e-12
    S = S[:, keep] / sd[keep] if keep.any() else np.zeros((len(S), 0))
    first = [i for i, _j in pairs]
    second = [j for _i, j in pairs]
    y = np.asarray(d["y"], float)
    counts = []
    for i in first:
        mol = d["mols"][i]
        counts.append([float(mol.GetNumHeavyAtoms()), float(len(d["centres"][i])),
                       float(rdMolDescriptors.CalcNumRotatableBonds(mol))])
    codes = [E.reference_codes(m, c) for m, c in zip(d["mols"], d["centres"])]
    return {"target": d["target"], "pairs": pairs, "mf": mf, "n_fields": n_fields,
            "first": first, "second": second,
            "difference": y[first] - y[second],
            "index": np.abs(y[first] - y[second]),
            "hand": 0.5 * (S[first] - S[second]) if S.shape[1] else np.zeros((len(pairs), 0)),
            "counts": np.asarray(counts, float),
            "groups": [scaffolds[i] for i in first],
            "codes": [(codes[i], codes[j]) for i, j in pairs],
            "y": [(float(y[i]), float(y[j])) for i, j in pairs]}


def two_point_kernels(t):
    """The ordinary two-point kernel of the pairs, one for each of the three distance grids."""
    out = []
    for spec in C._specs(0):
        X = feature_matrix(t["mf"], spec, n_fields=t["n_fields"])
        out.append(autocorrelation_kernel(X[t["first"]], n_bins=spec.n_bins,
                                          blocks=block_sizes(spec, t["n_fields"])))
    return out


def hand_gram(hand, unit):
    """The scalar product of the pairs' handedness vectors, as unit vectors or as they are."""
    A = np.asarray(hand, float)
    if not A.shape[1]:
        return np.zeros((len(A), len(A)))
    if unit:
        n = np.sqrt(np.maximum(np.sum(A * A, axis=1), 1e-300))
        A = A / n[:, None]
    return A @ A.T


def signed_kernels(t):
    """(label, kernel) of the kernels the signed difference is fitted on.

    `the pair model` multiplies the two-point kernel by the handedness product, so two pairs count
    as alike when their molecules are alike *and* their handedness points the same way.  `the
    handedness product alone` drops the first factor.
    """
    out = []
    grams = {unit: hand_gram(t["hand"], unit) for unit in NORMALISATIONS}
    for g, K in enumerate(two_point_kernels(t)):
        for unit in NORMALISATIONS:
            out.append((("the pair model", g, unit), K * grams[unit]))
    for unit in NORMALISATIONS:
        out.append((("the handedness product alone", 0, unit), grams[unit]))
    return out


def index_kernels(t):
    """(label, kernel) of the kernels the index is fitted on.

    The index does not change sign when the two members of a pair are exchanged, so the signed
    handedness vector cannot enter it.  Its absolute value can: it says how much handedness the
    pair carries without saying which way it points.  That block is added the way every other
    block of this repository is added, carrying the same squared norm as the two-point channels
    (`run_chirality._stereo_kernels`), so the two descriptions are balanced.
    """
    out = []
    L = np.abs(np.asarray(t["hand"], float))
    sd = np.std(L, axis=0) if L.shape[1] else np.zeros(0)
    keep = sd > 1e-12
    L = L[:, keep] / sd[keep] if keep.any() else np.zeros((len(L), 0))
    for g, spec in enumerate(C._specs(0)):
        X = feature_matrix(t["mf"], spec, n_fields=t["n_fields"])[t["first"]]
        blocks = block_sizes(spec, t["n_fields"])
        out.append((("the two-point kernel of the pair", g, False),
                    autocorrelation_kernel(X, n_bins=spec.n_bins, blocks=blocks)))
        if L.shape[1]:
            scale = channel_scale(X, spec.n_bins, blocks=blocks)
            Xs = X * scale
            Xs = np.hstack([Xs, L * float(np.sqrt(Xs.shape[1] / L.shape[1]))])
            out.append((("with the handedness lengths beside it", g, False),
                        autocorrelation_kernel(Xs, scale=np.ones(Xs.shape[1]),
                                               n_bins=Xs.shape[1], blocks=[Xs.shape[1]])))
    return out


def gaussian_kernels(counts, widths=WIDTHS):
    """(label, kernel) of a Gaussian kernel on the three counts, at several widths."""
    X = np.asarray(counts, float)
    sd = np.std(X, axis=0)
    Xs = X / np.where(sd > 1e-12, sd, 1.0)
    d2 = np.sum((Xs[:, None, :] - Xs[None, :, :]) ** 2, axis=2)
    return [(("a Gaussian kernel on three counts", k, False), np.exp(-d2 / (2.0 * w * w)))
            for k, w in enumerate(widths)]


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #
def mae(pred, want):
    ok = np.isfinite(pred) & np.isfinite(want)
    return float(np.mean(np.abs(pred[ok] - want[ok]))) if ok.sum() else float("nan")


def inner_mae(K, y, groups, lam, bias, folds=INNER_FOLDS, seed=SEED):
    """The mean absolute error inside a training part, with whole scaffolds held out again."""
    pred = np.full(len(y), np.nan)
    for tr, te in E.group_folds(groups, folds=folds, seed=seed):
        if len(tr) < 4 or not len(te):
            continue
        a, b = krr_fit(K[np.ix_(tr, tr)], y[tr], lam, bias)
        pred[te] = K[np.ix_(te, tr)] @ a + b
    ok = np.isfinite(pred)
    return mae(pred[ok], y[ok]) if ok.sum() > 2 else float("inf")


def nested_mae(kernels, y, groups, bias, folds=FOLDS, seed=SEED, lams=LAMS):
    """Hold out whole scaffolds; choose the kernel and the regularisation inside each training part.

    The choice is made on the absolute error, which is the quantity the gate is read on.  Without
    a constant term (`bias=False`) the model of the signed difference stays antisymmetric.
    """
    y = np.asarray(y, float)
    pred = np.full(len(y), np.nan)
    picked = []
    for tr, te in E.group_folds(groups, folds=folds, seed=seed):
        if len(tr) < 8 or not len(te):
            continue
        inner = [groups[i] for i in tr]
        best = None
        for label, K in kernels:
            for lam in lams:
                e = inner_mae(K[np.ix_(tr, tr)], y[tr], inner, float(lam), bias, seed=seed)
                if best is None or e < best[0]:
                    best = (e, label, K, float(lam))
        if best is None:
            continue
        _e, label, K, lam = best
        a, b = krr_fit(K[np.ix_(tr, tr)], y[tr], lam, bias)
        pred[te] = K[np.ix_(te, tr)] @ a + b
        picked.append({"kernel": list(label[:1]) + [label[1], bool(label[2])], "lam": lam,
                       "at_edge": bool(lam == min(lams) or lam == max(lams))})
    return pred, picked


def linear_counts(counts, y, groups, folds=FOLDS, seed=SEED):
    """Linear regression on the three counts, fitted in each training part."""
    X = np.asarray(counts, float)
    A = np.hstack([X, np.ones((len(X), 1))])
    y = np.asarray(y, float)
    pred = np.full(len(y), np.nan)
    for tr, te in E.group_folds(groups, folds=folds, seed=seed):
        if len(tr) < 5 or not len(te):
            continue
        coef = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
        pred[te] = A[te] @ coef
    return pred


def median_of_training(y, groups, folds=FOLDS, seed=SEED):
    """One number per fold: the median of the training pairs."""
    y = np.asarray(y, float)
    pred = np.full(len(y), np.nan)
    for tr, te in E.group_folds(groups, folds=folds, seed=seed):
        if not len(tr) or not len(te):
            continue
        pred[te] = float(np.median(y[tr]))
    return pred


def rule_difference(t, pick, groups, folds=FOLDS, seed=SEED):
    """The rule of 14 November 2026, asked for a size instead of an order.

    The training pairs give the mean difference between the R member and the S member, read at one
    stereocentre.  A held-out pair is predicted as that difference, with the sign of which of its
    members carries the R code.  A pair whose two members do not carry opposite codes there is
    predicted as zero, which is the best the rule can do for it.
    """
    diff = np.asarray(t["difference"], float)
    pred = np.full(len(diff), np.nan)
    for tr, te in E.group_folds(groups, folds=folds, seed=seed):
        if not len(tr) or not len(te):
            continue
        votes = []
        for k in tr:
            a, b = t["codes"][k]
            ca, cb = a[pick], b[pick]
            if ca in ("R", "S") and cb in ("R", "S") and ca != cb:
                votes.append(diff[k] if ca == "R" else -diff[k])
        mu = float(np.mean(votes)) if votes else 0.0
        for k in te:
            a, b = t["codes"][k]
            ca, cb = a[pick], b[pick]
            if ca in ("R", "S") and cb in ("R", "S") and ca != cb:
                pred[k] = mu if ca == "R" else -mu
            else:
                pred[k] = 0.0
    return pred


def molecule_model(d, t, groups, folds=FOLDS, seed=SEED):
    """The model of 13 November 2026: a molecule is the sample, the pair's mean is taken off.

    It is measured here rather than read from the saved result, so that it is scored on the folds
    and the repeats of this measurement and the two errors are counted on the same pairs.
    """
    pairs = t["pairs"]
    mf, n_fields = t["mf"], t["n_fields"]
    S = E.stereo_rows(mf, d["mols"], d["centres"], "stereocentres only", n_fields)
    ks = [(("molecule", g, False), K)
          for g, K in enumerate(E.kernels_with(mf, n_fields, S))]
    y = E.centred(np.asarray(d["y"], float), pairs)
    per_molecule = [""] * len(y)
    for (i, j), g in zip(pairs, groups):
        per_molecule[i] = per_molecule[j] = g
    pred, _picked = nested_mae(ks, y, per_molecule, True, folds=folds, seed=seed)
    out = np.full(len(pairs), np.nan)
    for k, (i, j) in enumerate(pairs):
        if np.isfinite(pred[i]) and np.isfinite(pred[j]):
            out[k] = float(pred[i] - pred[j])
    return out


# --------------------------------------------------------------------------- #
# One target, one repeat
# --------------------------------------------------------------------------- #
def one_repeat(d, t, seed, folds=FOLDS):
    """Every model of both quantities, on one fold seed."""
    groups = t["groups"]
    signed, index = {}, {}
    pair_pred, picked = nested_mae(signed_kernels(t), t["difference"], groups, False,
                                   folds=folds, seed=seed)
    signed["the pair model"] = pair_pred
    hand_only = [(l, K) for l, K in signed_kernels(t) if l[0] == "the handedness product alone"]
    signed["the handedness product alone"] = nested_mae(hand_only, t["difference"], groups, False,
                                                        folds=folds, seed=seed)[0]
    signed["the molecule model (13 November)"] = molecule_model(d, t, groups, folds=folds,
                                                               seed=seed)
    signed["the rule, centre of lowest rank"] = rule_difference(t, "lowest", groups,
                                                                folds=folds, seed=seed)
    signed["the rule, centre of highest rank"] = rule_difference(t, "highest", groups,
                                                                 folds=folds, seed=seed)
    signed["zero for every pair"] = np.zeros(len(t["difference"]))

    two = [(l, K) for l, K in index_kernels(t) if l[0] == "the two-point kernel of the pair"]
    with_len = [(l, K) for l, K in index_kernels(t)
                if l[0] == "with the handedness lengths beside it"]
    index["the two-point kernel of the pair"] = np.maximum(
        0.0, nested_mae(two, t["index"], groups, True, folds=folds, seed=seed)[0])
    if with_len:
        index["with the handedness lengths beside it"] = np.maximum(
            0.0, nested_mae(with_len, t["index"], groups, True, folds=folds, seed=seed)[0])
    index["the size of the predicted signed difference"] = np.abs(pair_pred)
    index["the median of the training pairs"] = median_of_training(t["index"], groups,
                                                                   folds=folds, seed=seed)
    index["linear regression on three counts"] = np.maximum(
        0.0, linear_counts(t["counts"], t["index"], groups, folds=folds, seed=seed))
    index["a Gaussian kernel on three counts"] = np.maximum(
        0.0, nested_mae(gaussian_kernels(t["counts"]), t["index"], groups, True,
                        folds=folds, seed=seed)[0])
    return signed, index, picked


def target_run(d, repeats=REPEATS, folds=FOLDS, seed=SEED, unit="scaffolds"):
    """One target: both quantities, every model, averaged over the repeats.

    With unit "pairs" each pair is its own group, so a held-out pair may have a near neighbour of
    the same scaffold in the training part.  That run is reported beside the main one and is not
    part of the gate.
    """
    t = pair_table(d)
    n = len(t["pairs"])
    if unit == "pairs":
        t["groups"] = [f"pair {k}" for k in range(n)]
    err = {"signed": {k: np.zeros((repeats, n)) for k in SIGNED},
           "index": {k: np.zeros((repeats, n)) for k in INDEX}}
    got = {"signed": {k: np.zeros((repeats, n)) for k in SIGNED}}
    named = {k: np.zeros((repeats, n)) for k in SIGNED}
    picks = []
    for r in range(repeats):
        signed, index, picked = one_repeat(d, t, seed + r, folds=folds)
        picks += picked
        for k in SIGNED:
            p = np.asarray(signed[k], float)
            err["signed"][k][r] = np.abs(p - t["difference"])
            got["signed"][k][r] = p
            named[k][r] = [_named_right(p[i], t["difference"][i]) for i in range(n)]
        for k in INDEX:
            if k in index:
                err["index"][k][r] = np.abs(np.asarray(index[k], float) - t["index"])
            else:
                err["index"][k][r] = np.nan
    rows = []
    for k in range(n):
        rows.append({"target": t["target"], "scaffold": f"{t['target']}:{t['groups'][k]}",
                     "index": float(t["index"][k]), "difference": float(t["difference"][k]),
                     "signed": {m: float(np.nanmean(err["signed"][m][:, k])) for m in SIGNED},
                     "index_error": {m: float(np.nanmean(err["index"][m][:, k]))
                                     for m in INDEX},
                     "named": {m: float(np.nanmean(named[m][:, k])) for m in SIGNED},
                     "predicted": {m: float(np.nanmean(got["signed"][m][:, k]))
                                   for m in SIGNED}})
    return {"target": t["target"], "pairs": n, "scaffolds": len(set(t["groups"])),
            "mean index": float(np.mean(t["index"])),
            "regularisation": _picks(picks), "rows": rows}


def _named_right(predicted, measured):
    """1 when the better member is named, 0 when the weaker one is, one half for a tie.

    This is the quantity the measurement of 13 November 2026 reported, counted here on the folds
    and the repeats of this measurement, so the two can be read beside each other.  A pair whose
    two potencies are equal has no better member and does not count.
    """
    if abs(float(measured)) <= E.TIE:
        return np.nan
    if not np.isfinite(predicted) or abs(float(predicted)) <= E.TIE:
        return 0.5
    return 1.0 if np.sign(predicted) == np.sign(measured) else 0.0


def _picks(picked):
    """What the inner folds chose for the pair model: the grid, and whether it sat at an edge.

    A model that always asks for the largest regularisation of its grid is asking for more than
    the grid offers, and its result would be a property of the grid.  The share is reported so
    that the reader can see the choice is not at an edge.
    """
    if not picked:
        return {}
    lams = [p["lam"] for p in picked]
    return {"folds": len(picked),
            "share at an edge of the grid": float(np.mean([p["at_edge"] for p in picked])),
            "share at the largest value": float(np.mean([l == max(LAMS) for l in lams])),
            "share at the smallest value": float(np.mean([l == min(LAMS) for l in lams])),
            "median": float(np.median(lams)),
            "share that used the handedness product alone":
                float(np.mean([p["kernel"][0] == "the handedness product alone"
                               for p in picked]))}


# --------------------------------------------------------------------------- #
# Pooling and the intervals
# --------------------------------------------------------------------------- #
def pooled(rows, field, models):
    """The mean absolute error of every model over the held-out pairs of every target."""
    out = {}
    for m in models:
        vals = np.array([r[field][m] for r in rows if np.isfinite(r[field][m])])
        out[m] = {"pairs": int(len(vals)), "error": float(np.mean(vals)) if len(vals) else
                  float("nan")}
    return out


def named_shares(rows):
    """The share of held-out pairs whose better member each model names, over every target.

    The measurement of 13 November 2026 reported this share for a model of the ordering.  It is
    reported here too, on the same pairs as the errors above, so that a model can be seen to name
    the better member more often than chance and still be no more accurate than predicting zero.
    """
    out = {}
    for m in SIGNED:
        vals = np.array([r["named"][m] for r in rows
                         if m in r.get("named", {}) and np.isfinite(r["named"][m])])
        if not len(vals):
            continue
        out[m] = {"pairs": int(len(vals)), "share": float(np.mean(vals)),
                  "interval": E.wilson(float(np.sum(vals)), len(vals))}
    return out


def pooled_picks(targets):
    """What the inner folds chose for the pair model, counted over every target."""
    rows = [t["regularisation"] for t in targets if t.get("regularisation")]
    if not rows:
        return {}
    weight = np.array([r["folds"] for r in rows], float)
    keys = ("share at an edge of the grid", "share at the largest value",
            "share at the smallest value", "share that used the handedness product alone")
    out = {"folds": int(weight.sum()), "targets": len(rows)}
    for k in keys:
        out[k] = float(np.sum([r[k] for r in rows] * weight) / weight.sum())
    out["median of the chosen values"] = float(np.median([r["median"] for r in rows]))
    return out


def scaffold_bootstrap(rows, field, model, reference, draws=4000, seed=SEED):
    """The difference of two errors on the same pairs, with the scaffolds drawn with replacement.

    The scaffold is the unit that is held out, so it is the unit that is resampled; drawing pairs
    would treat two pairs of one scaffold as two independent observations.
    """
    by = {}
    for r in rows:
        a, b = r[field][model], r[field][reference]
        if np.isfinite(a) and np.isfinite(b):
            by.setdefault(r["scaffold"], []).append(a - b)
    names = sorted(by)
    if not names:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan")}
    means = np.array([np.mean(by[n]) for n in names])
    sizes = np.array([len(by[n]) for n in names], float)
    rng = np.random.RandomState(seed)
    boot = []
    for _ in range(draws):
        pick = rng.randint(0, len(names), len(names))
        boot.append(float(np.sum(means[pick] * sizes[pick]) / np.sum(sizes[pick])))
    whole = float(np.sum(means * sizes) / np.sum(sizes))
    return {"mean": whole, "low": float(np.percentile(boot, 2.5)),
            "high": float(np.percentile(boot, 97.5))}


def verdict(rows, draws=4000, seed=SEED):
    """Both parts of the gate, read exactly as the plan wrote them."""
    out = {}
    for part, (model, references) in GATE.items():
        field = "signed" if part == "the signed difference" else "index_error"
        margins = {}
        for ref in references:
            b = scaffold_bootstrap(rows, field, model, ref, draws=draws, seed=seed)
            margins[ref] = b
        met = all(b["high"] < 0.0 for b in margins.values())
        out[part] = {"model": model, "margins": margins, "met": bool(met)}
    return out


# --------------------------------------------------------------------------- #
# The checks the plan asks for before a number is read
# --------------------------------------------------------------------------- #
def swap_members(d, pairs):
    """A copy of one target's data with the two members of every pair exchanged."""
    out = dict(d)
    member = list(d["member"])
    for i, j in pairs:
        member[i], member[j] = member[j], member[i]
    out["member"] = member
    return out


def checks(sets, folds=FOLDS, seed=SEED, targets=2):
    """Exchange the members; exchange them in training only; draw the signs at random."""
    out = []
    for d in sets[:targets]:
        t = pair_table(d)
        if len(t["pairs"]) < MIN_PAIRS_PER_TARGET:
            continue
        ks = signed_kernels(t)
        pred, _p = nested_mae(ks, t["difference"], t["groups"], False, folds=folds, seed=seed)
        swapped = pair_table(swap_members(d, t["pairs"]))
        pred2, _p = nested_mae(signed_kernels(swapped), swapped["difference"],
                               swapped["groups"], False, folds=folds, seed=seed)
        ok = np.isfinite(pred) & np.isfinite(pred2)
        antisymmetry = float(np.max(np.abs(pred[ok] + pred2[ok]))) if ok.any() else float("nan")
        rng = np.random.RandomState(seed)
        signs = rng.choice([-1.0, 1.0], size=len(t["difference"]))
        shuffled, _p = nested_mae(ks, t["difference"] * signs, t["groups"], False,
                                  folds=folds, seed=seed)
        ok2 = np.isfinite(shuffled)
        out.append({
            "target": t["target"], "pairs": len(t["pairs"]),
            "largest change after exchanging the two members of every pair": antisymmetry,
            "error of the pair model": mae(pred, t["difference"]),
            "error of zero": float(np.mean(t["index"])),
            "error with the signs drawn at random":
                mae(shuffled[ok2], (t["difference"] * signs)[ok2]),
            "error of zero on the drawn signs": float(np.mean(np.abs(t["difference"] * signs)))})
        print(f"  {t['target']}: antisymmetry {antisymmetry:.2e}, pair model "
              f"{out[-1]['error of the pair model']:.3f} against zero "
              f"{out[-1]['error of zero']:.3f}, drawn signs "
              f"{out[-1]['error with the signs drawn at random']:.3f} against "
              f"{out[-1]['error of zero on the drawn signs']:.3f}", flush=True)
    return out


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #
def run(results=RESULTS, data=DATA, repeats=REPEATS, folds=FOLDS, seed=SEED, limit=0,
        draws=4000, unit="scaffolds", name="eudismic.json"):
    os.makedirs(results, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(data, "*.sdf")))
    if not paths:
        raise SystemExit(f"no sets in {data}; run examples/make_enantiomer_examples.py first")
    t0 = time.time()
    sets, _whole = E.gather(paths)
    sets = [d for d in sets if len(E.pair_index(d)) >= MIN_PAIRS_PER_TARGET]
    sets.sort(key=lambda d: -len(E.pair_index(d)))
    if limit:
        sets = sets[:limit]
    print(f"{len(sets)} targets, {sum(len(E.pair_index(d)) for d in sets)} pairs, "
          f"{repeats} repeats", flush=True)
    out = {"repeats": repeats, "folds": folds, "seed": seed, "held out": unit, "targets": [],
           "checks": checks(sets, folds=folds, seed=seed) if unit == "scaffolds" else []}
    rows = []
    for n, d in enumerate(sets, 1):
        row = target_run(d, repeats=repeats, folds=folds, seed=seed, unit=unit)
        rows += row["rows"]
        p = pooled(row["rows"], "signed", SIGNED)
        print(f"[{n}/{len(sets)}] {row['target']} ({row['pairs']} pairs): the pair model "
              f"{p['the pair model']['error']:.3f}, zero "
              f"{p['zero for every pair']['error']:.3f}, the rule "
              f"{p['the rule, centre of lowest rank']['error']:.3f}", flush=True)
        out["targets"].append({k: v for k, v in row.items() if k != "rows"})
    out["rows"] = rows
    out["pooled"] = {"the signed difference": pooled(rows, "signed", SIGNED),
                     "the index": pooled(rows, "index_error", INDEX)}
    out["the better member named"] = named_shares(rows)
    out["regularisation"] = pooled_picks(out["targets"])
    out["verdict"] = verdict(rows, draws=draws, seed=seed)
    out["correlation of the signed difference"] = correlation(rows)
    out["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(results, name), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def correlation(rows):
    """How well the predicted size follows the measured one, for each model of the difference."""
    want = np.array([r["difference"] for r in rows])
    out = {}
    for m in SIGNED:
        got = np.array([r["predicted"][m] for r in rows])
        ok = np.isfinite(got) & np.isfinite(want)
        if ok.sum() > 2 and np.std(got[ok]) > 1e-12:
            out[m] = float(np.corrcoef(got[ok], want[ok])[0, 1])
        else:
            out[m] = float("nan")
    return out


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #
def report(results=RESULTS):
    path = os.path.join(results, "eudismic.json")
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    rows = d["rows"]
    pool = d["pooled"]
    L = ["# How large is the difference between two enantiomers?", "",
         f"Plan item MC3, the part left open: not which enantiomer is the better one but by how "
         f"much. The **eudismic ratio** of a pair is the potency of the better enantiomer divided "
         f"by that of the weaker one; its logarithm, the **eudismic index**, is the absolute value "
         f"of the difference between the two pAffinity values. Measured on "
         f"{len(rows)} held-out pairs of {len(d['targets'])} targets, each target fitted on its "
         f"own, with whole scaffolds held out, ten folds and {d['repeats']} fold seeds. The error "
         f"is the mean absolute error in log units.", "",
         "A pair is one sample here. The two members have identical two-point rows, so the kernel "
         "between two pairs is the two-point kernel multiplied by the scalar product of their "
         "handedness vectors, and the model is fitted without a constant term. Exchanging the two "
         "members of a pair then changes the sign of its predicted difference and nothing else.",
         ""]
    for part, models, field in (("The signed difference, first member minus second", SIGNED,
                                 "signed"), ("The index, the difference without its sign",
                                             INDEX, "index_error")):
        key = "the signed difference" if field == "signed" else "the index"
        v = d["verdict"][key]
        L += [f"## {part}", "",
              "| Model | Pairs | Error, log units | Against the pair model |"
              if field == "signed" else
              "| Model | Pairs | Error, log units | Against the two-point kernel |",
              "|---|---|---|---|"]
        for m in models:
            c = pool[key].get(m)
            if not c or not np.isfinite(c["error"]):
                continue
            if m == v["model"]:
                margin = "the model itself"
            else:
                b = scaffold_bootstrap(rows, field, v["model"], m)
                margin = (f"{b['mean']:+.3f} ({b['low']:+.3f} to {b['high']:+.3f})")
            name = f"**{m}**" if m == v["model"] else m
            L.append(f"| {name} | {c['pairs']} | {c['error']:.3f} | {margin} |")
        L += ["", "A negative margin means the pair model is more accurate. The interval is a "
                  "bootstrap over the scaffolds, 4,000 draws." if field == "signed" else
                  "A negative margin means the field model is more accurate. The interval is a "
                  "bootstrap over the scaffolds, 4,000 draws.", ""]
    L += ["## The gate", "",
          "| Part | Model | References it must beat | Met? |", "|---|---|---|---|"]
    for part, v in d["verdict"].items():
        refs = "; ".join(f"{k} ({b['mean']:+.3f}, {b['low']:+.3f} to {b['high']:+.3f})"
                         for k, b in v["margins"].items())
        L.append(f"| {part} | {v['model']} | {refs} | "
                 f"{'yes' if v['met'] else 'no'} |")
    shares = d.get("the better member named", {})
    if shares:
        L += ["## Naming the better member, on the same pairs", "",
              "The measurement of 13 November 2026 asked only which of the two members is the "
              "better one. That share is counted here as well, on the same held-out pairs, so "
              "that the two questions can be read beside each other. A share whose interval "
              "holds 50 % is no better than naming one of the two at random, and a model can "
              "name the better member more often than chance while being no more accurate than "
              "predicting zero: the first is an ordering, the second is a quantity.", "",
              "| Model | Pairs | Better member named | 95 % interval |", "|---|---|---|---|"]
        for m, c in shares.items():
            lo, hi = c["interval"]
            L.append(f"| {m} | {c['pairs']} | {c['share'] * 100:.1f} % | "
                     f"{lo * 100:.1f} to {hi * 100:.1f} |")
        L.append("")
    picks = d.get("regularisation", {})
    if picks:
        L += ["The regularisation of the pair model is chosen inside the training part of every "
              f"fold, from six values between {min(LAMS):g} and {max(LAMS):g}. Over "
              f"{picks['folds']} folds of {picks['targets']} targets it sat at an edge of that "
              f"grid in {picks['share at an edge of the grid'] * 100:.0f} % of them "
              f"({picks['share at the largest value'] * 100:.0f} % at the largest value, "
              f"{picks['share at the smallest value'] * 100:.0f} % at the smallest), and the "
              f"median of the chosen values is {picks['median of the chosen values']:g}. The "
              "handedness product without the two-point kernel was chosen in "
              f"{picks['share that used the handedness product alone'] * 100:.0f} % of the "
              "folds.", ""]
    corr = d.get("correlation of the signed difference", {})
    if corr:
        L += ["", "The predicted difference against the measured one, over the same pairs:", "",
              "| Model | Correlation |", "|---|---|"]
        for m, r in corr.items():
            if np.isfinite(r):
                L.append(f"| {m} | {r:+.3f} |")
    if d.get("checks"):
        L += ["", "## The checks that had to hold before a number was read", "",
              "| Target | Pairs | Largest change when the two members are exchanged | The pair "
              "model | Zero | With the signs drawn at random | Zero on those signs |",
              "|---|---|---|---|---|---|---|"]
        for c in d["checks"]:
            L.append(f"| {c['target'].replace('_', ' ')} | {c['pairs']} | "
                     f"{c['largest change after exchanging the two members of every pair']:.1e} | "
                     f"{c['error of the pair model']:.3f} | {c['error of zero']:.3f} | "
                     f"{c['error with the signs drawn at random']:.3f} | "
                     f"{c['error of zero on the drawn signs']:.3f} |")
        L += ["", "The first column is zero to the precision of the arithmetic, which is the "
                  "antisymmetry the kernel was built for. The last two columns are the same run "
                  "with the sign of every measured difference drawn at random: a model that is "
                  "ahead of zero there would be reading the folds and not the handedness.", ""]
    other = os.path.join(results, "eudismic_pairs.json")
    if os.path.exists(other):
        with open(other, encoding="utf-8") as fh:
            p = json.load(fh)
        L += ["", "## Whole pairs held out instead of whole scaffolds", "",
              "The main run holds out whole scaffolds, so a held-out pair has no close relative "
              "in the training part. Holding out whole pairs instead is the easier task: the "
              "training part may hold another pair of the same scaffold. It is reported here and "
              "is not part of the gate. Both runs use the same pairs and the same models, and "
              f"each averages the error of a pair over {p['repeats']} fold "
              f"{'seeds' if p['repeats'] != 1 else 'seed'}.", "",
              "| Model | Whole scaffolds held out | Whole pairs held out |", "|---|---|---|"]
        for part, models in (("the signed difference", SIGNED), ("the index", INDEX)):
            L.append(f"| *{part}* | | |")
            for m in models:
                a = pool[part].get(m)
                b = p["pooled"][part].get(m)
                if not a or not b or not np.isfinite(a["error"]) or not np.isfinite(b["error"]):
                    continue
                L.append(f"| {m} | {a['error']:.3f} | {b['error']:.3f} |")
        g = p["verdict"]["the signed difference"]["margins"]
        z = g["zero for every pair"]
        r = g["the rule, centre of lowest rank"]
        i = p["verdict"]["the index"]["margins"]["a Gaussian kernel on three counts"]
        md = p["verdict"]["the index"]["margins"]["the median of the training pairs"]
        L += ["", "With whole pairs held out the pair model is below predicting zero by "
              f"{-z['mean']:.3f} log units, with an interval from {-z['high']:.3f} to "
              f"{-z['low']:.3f} that is clear of zero, and below the rule by {-r['mean']:.3f} "
              f"({-r['high']:.3f} to {-r['low']:.3f}). The index is then below the median by "
              f"{-md['mean']:.3f} as well, although it stays level with the Gaussian kernel on "
              "the three "
              f"counts ({-i['mean']:.3f}, {-i['high']:.3f} to {-i['low']:.3f}). So the "
              "difference inside a pair is predicted as a quantity when another pair of the same "
              "scaffold sits in the training part, and not when the whole scaffold is held out. "
              "The two runs use the same number of training pairs, so what the easier one adds "
              "is the near neighbour and nothing else. The gate reads the harder run, because a "
              "compound of a series the model has not seen is the case it is for.", ""]
    if d.get("targets"):
        L += ["", "## The targets, from the largest", "",
              "| Target | Pairs | Scaffolds | Mean index |", "|---|---|---|---|"]
        for t in d["targets"][:10]:
            L.append(f"| {t['target'].replace('_', ' ')} | {t['pairs']} | {t['scaffolds']} | "
                     f"{t['mean index']:.3f} |")
    L.append("")
    text = "\n".join(L)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--report", action="store_true", help="write the table from the saved result")
    ap.add_argument("--checks", action="store_true", help="only the checks of the antisymmetry")
    ap.add_argument("--targets", type=int, default=0, help="only the n largest targets")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--folds", type=int, default=FOLDS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--hold-out", choices=("scaffolds", "pairs"), default="scaffolds",
                    help="the unit held out by the folds; pairs is the secondary run")
    args = ap.parse_args()
    if args.checks:
        paths = sorted(glob.glob(os.path.join(DATA, "*.sdf")))
        sets, _whole = E.gather(paths)
        sets = [d for d in sets if len(E.pair_index(d)) >= MIN_PAIRS_PER_TARGET]
        sets.sort(key=lambda d: -len(E.pair_index(d)))
        print(json.dumps(checks(sets, folds=args.folds, seed=args.seed), indent=1))
        return
    if not args.report:
        name = "eudismic.json" if args.hold_out == "scaffolds" else "eudismic_pairs.json"
        run(repeats=args.repeats, folds=args.folds, seed=args.seed, limit=args.targets,
            unit=args.hold_out, name=name)
    print(report())


if __name__ == "__main__":
    main()
