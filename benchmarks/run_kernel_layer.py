#!/usr/bin/env python
"""
Which kernel layer: linear, Gaussian, both, or arc-cosine? And what do cheap models give?

Where the question comes from
-----------------------------
A CMF kernel is linear in the field: two molecules are compared by the overlap of their fields.
The program can put a function on top of that kernel (a *layer*, ``--kernel-layer``):

* ``linear`` -- the kernel itself, the default.
* ``gauss`` -- ``exp(-g d^2)``, where ``d^2`` is the squared distance between the two molecules
  in the field space. The width ``g`` is searched.
* ``mixed`` -- the sum of the linear kernel and a Gaussian one at the median width, with the two
  weights set by the evidence (the marginal likelihood) and no width searched. This is the form
  of plan item E11, built as an option on 4 December 2026.
* ``arccos1`` -- the degree-one arc-cosine kernel, the kernel of an infinitely wide neural
  network with one hidden layer. It has no parameter at all.

``benchmarks/run_gauss_view.py`` measured the first three on eight large sets with few labels and
found the mixed form as good as the searched one and about 9 % better than the linear kernel at
1,000 labels. Two questions it did not answer are the ones a user has:

1. **Is the gain worth having, next to cheap models?** A Gaussian layer makes the kernel more
   local, so the first thing to rule out is that it only reproduces what nearest neighbours
   already give. The second is whether the same trick helps a cheap descriptor kernel just as
   much, in which case it is a property of the nonlinearity and not of the fields.
2. **When should a user switch the layer on?** The answer here depends on how many molecules are
   measured, as the choice of row length does in ``run_rowlength_choice.py``.

The two kinds of case
---------------------
*Few labels, large sets* (needs the cached features of the logP, solubility, boiling-point and
vapour-pressure benchmarks). The eight sets, the fixed test fifth, the widths and the random
draws of ``run_gauss_view.py``, so that its stored numbers are reproduced as a control. Labelled
sizes 100, 300 and 1,000.

*Whole small sets* (needs nothing but the repository). The seven cyclodextrin guest tables of
``examples/cyclodextrin``, 43 to 1,162 guests of the same kind with one host each, measured by
ten-fold cross-validation repeated three times. The field kernel is the rotation-invariant
autocorrelation at the attenuation the stored cyclodextrin benchmark chose (alpha 0.1 on every
host), so that the layer is the only thing that differs.

What is fitted in a case
------------------------
Four arms, the four layers above; the ridge is chosen by the evidence inside the training part,
and so are the width of the Gaussian layer and the weights of the mixed layer. Four cheap
references:

* **nearest neighbour** -- the label of the nearest labelled molecule in the field space.
* **k nearest neighbours** -- the mean label of the k nearest, k chosen by cross-validation
  inside the training part.
* **counts** -- ridge regression on atom-type counts (the small sets) or on eight RDKit
  descriptors (the large sets), which use no field at all.
* **counts, mixed** -- the same count kernel with the mixed layer on top, which asks whether the
  nonlinear layer helps a cheap kernel as much as it helps a field kernel.

Four ways to decide, scored as the loss against the best layer of the case:

* always linear, always mixed, always Gaussian with the width searched;
* the layer of the highest evidence inside the training part. The program offers this choice
  (``--select evidence``) and refuses a cross-validated search of the mixed layer, because its
  weights come from the activities.

Usage
-----
    python benchmarks/run_kernel_layer.py --hosts        # the seven cyclodextrin tables
    python benchmarks/run_kernel_layer.py --labels       # the eight large sets, few labels
    python benchmarks/run_kernel_layer.py --width        # the fixed width and the fixed weights
    python benchmarks/run_kernel_layer.py --report       # rebuild table.md and summary.json
    python benchmarks/run_kernel_layer.py --quick        # two draws, one host, nothing written
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar.evidence import log_evidence  # noqa: E402
from cmfqsar.model import krr_fit, median_gamma_scale, mix_apply, mixed_layer_weights  # noqa: E402

RESULTS = os.path.join(HERE, "results", "kernel_layer")

#: the four layers
LINEAR = "linear"
GAUSS = "Gaussian, width searched"
MIXED = "mixed"
ARCCOS = "arc-cosine"
ARMS = (LINEAR, GAUSS, MIXED, ARCCOS)

#: the four cheap references
NN1 = "nearest neighbour"
KNN = "k nearest neighbours"
COUNTS = "counts"
COUNTS_MIXED = "counts, mixed"
REFS = (NN1, KNN, COUNTS, COUNTS_MIXED)

#: ways to decide, by the name used in the table
RULE_LINEAR = "always linear (the default)"
RULE_MIXED = "always mixed"
RULE_GAUSS = "always Gaussian, width searched"
RULE_EVIDENCE = "the layer of the highest evidence"
RULES = (RULE_LINEAR, RULE_MIXED, RULE_GAUSS, RULE_EVIDENCE)

#: multipliers of the median width for the searched Gaussian layer
GAMMAS = (0.25, 0.5, 1.0, 2.0, 4.0)
#: a wider grid, for the check of where the fixed width of the mixed layer sits
WIDE_GAMMAS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
#: the ridge grid; every kernel is scaled to a mean diagonal of one before it is used
LAMS = tuple(10.0 ** np.arange(-5.0, 1.01, 0.5))
#: the neighbour counts offered to the k-nearest-neighbour reference
KS = (1, 2, 3, 5, 10, 20, 50)
BOOTSTRAP = 2000

# the small sets
HOST_ALPHA = 0.1
HOST_FIELDS = ["electrostatic", "steric", "hydrophobic", "hba", "hbd"]
FOLDS = 10
REPEATS = 3


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def jdump(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)


def jload(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Kernels and layers
# --------------------------------------------------------------------------- #

def unit_diag(K: np.ndarray, mean_diagonal: Optional[float] = None) -> np.ndarray:
    """The kernel divided by its mean diagonal.

    The field kernels of the program are cosine-normalised, so this is needed only for the
    count kernel of the cheap reference, whose scale is otherwise arbitrary and would move the
    ridge grid under it.
    """
    K = np.asarray(K, float)
    m = float(np.mean(np.diag(K))) if mean_diagonal is None else float(mean_diagonal)
    return K / m if m > 1e-300 else K


def squared_distance(K: np.ndarray, diag_p: np.ndarray, diag_q: np.ndarray) -> np.ndarray:
    """``d^2 = K(x, x) + K(z, z) - 2 K(x, z)`` for a block of a kernel."""
    d2 = np.asarray(diag_p, float)[:, None] + np.asarray(diag_q, float)[None, :] - 2.0 * K
    return np.maximum(d2, 0.0)


def gauss_block(K: np.ndarray, diag_p: np.ndarray, diag_q: np.ndarray, g: float) -> np.ndarray:
    """``exp(-g d^2)``, the Gaussian layer."""
    return np.exp(-g * squared_distance(K, diag_p, diag_q))


def arccos_block(K: np.ndarray, diag_p: np.ndarray, diag_q: np.ndarray) -> np.ndarray:
    """The degree-one arc-cosine kernel of Cho and Saul (2009)."""
    npn = np.sqrt(np.maximum(np.asarray(diag_p, float), 1e-300))[:, None]
    nqn = np.sqrt(np.maximum(np.asarray(diag_q, float), 1e-300))[None, :]
    cos = np.clip(np.asarray(K, float) / (npn * nqn), -1.0, 1.0)
    th = np.arccos(cos)
    return (npn * nqn) / np.pi * (np.sin(th) + (np.pi - th) * cos)


def best_ridge(K: np.ndarray, y: np.ndarray,
               lams: Sequence[float] = LAMS) -> Tuple[float, float]:
    """The ridge of the highest evidence, and that evidence."""
    best, best_e = float(lams[0]), -np.inf
    for lam in lams:
        e = log_evidence(K, y, float(lam))
        if e > best_e:
            best, best_e = float(lam), float(e)
    return best, best_e


def predict(K_ll: np.ndarray, K_tl: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    a, b = krr_fit(K_ll, y, lam)
    return K_tl @ a + b


def arm_blocks(K_ll: np.ndarray, K_tl: np.ndarray, diag_l: np.ndarray, diag_t: np.ndarray,
               y_l: np.ndarray, gammas: Sequence[float] = GAMMAS) -> Dict[str, dict]:
    """The four layers of one training part, each as its two kernel blocks and what it chose.

    The blocks are the ones the program itself builds, with no further scaling: the field
    kernel is cosine-normalised, the Gaussian layer has a unit diagonal by construction, the
    arc-cosine layer keeps the diagonal of the kernel below it, and the weights of the mixed
    layer already keep its mean diagonal where equal weights would put it. One ridge grid
    therefore serves all four.
    """
    out: Dict[str, dict] = {}

    out[LINEAR] = {"ll": np.asarray(K_ll, float), "tl": np.asarray(K_tl, float), "chose": {}}

    best = None
    for gm in gammas:
        g = float(gm) * median_gamma_scale(K_ll)
        G_ll = gauss_block(K_ll, diag_l, diag_l, g)
        lam, e = best_ridge(G_ll, y_l)
        if best is None or e > best[0]:
            best = (e, float(gm), g, G_ll)
    _, gm, g, G_ll = best
    out[GAUSS] = {"ll": G_ll, "tl": gauss_block(K_tl, diag_t, diag_l, g),
                  "chose": {"width multiplier": gm}}

    w_lin, w_gauss, g_med = mixed_layer_weights(K_ll, y_l)
    share = w_gauss / max(w_lin * float(np.mean(diag_l)) + w_gauss, 1e-300)
    out[MIXED] = {"ll": mix_apply(K_ll, diag_l, diag_l, w_lin, w_gauss, g_med),
                  "tl": mix_apply(K_tl, diag_t, diag_l, w_lin, w_gauss, g_med),
                  "chose": {"share of the Gaussian part": float(share)}}

    out[ARCCOS] = {"ll": arccos_block(K_ll, diag_l, diag_l),
                   "tl": arccos_block(K_tl, diag_t, diag_l), "chose": {}}
    return out


def fit_arms(arms: Dict[str, dict], y_l: np.ndarray) -> Tuple[Dict[str, np.ndarray],
                                                              Dict[str, float], Dict[str, dict]]:
    """Predictions of every arm for the test rows, its evidence, and what it chose."""
    pred, evid, chose = {}, {}, {}
    for name, block in arms.items():
        lam, e = best_ridge(block["ll"], y_l)
        pred[name] = predict(block["ll"], block["tl"], y_l, lam)
        evid[name] = float(e)
        chose[name] = dict(block["chose"], ridge=lam)
    return pred, evid, chose


# --------------------------------------------------------------------------- #
# The cheap references
# --------------------------------------------------------------------------- #

def knn_predict(D_tl: np.ndarray, y_l: np.ndarray, k: int) -> np.ndarray:
    """The mean label of the k nearest labelled molecules."""
    k = max(1, min(int(k), D_tl.shape[1]))
    idx = np.argpartition(D_tl, k - 1, axis=1)[:, :k]
    return y_l[idx].mean(axis=1)


def knn_choose_k(D_ll: np.ndarray, y_l: np.ndarray, folds: int = 5, seed: int = 0) -> int:
    """Choose the number of neighbours by cross-validation inside the training part."""
    n = len(y_l)
    part = np.random.RandomState(seed).permutation(n) % min(folds, n)
    best, best_err = KS[0], np.inf
    for k in KS:
        if k > n - n // min(folds, n):
            continue
        err = []
        for f in range(min(folds, n)):
            te = np.where(part == f)[0]
            tr = np.where(part != f)[0]
            if len(te) == 0 or len(tr) == 0:
                continue
            err.append(np.abs(knn_predict(D_ll[np.ix_(te, tr)], y_l[tr], k) - y_l[te]))
        if not err:
            continue
        e = float(np.concatenate(err).mean())
        if e < best_err:
            best, best_err = int(k), e
    return best


def reference_predictions(K_ll: np.ndarray, K_tl: np.ndarray, diag_l: np.ndarray,
                          diag_t: np.ndarray, y_l: np.ndarray,
                          counts_ll: np.ndarray, counts_tl: np.ndarray,
                          counts_diag_l: np.ndarray,
                          counts_diag_t: np.ndarray) -> Tuple[Dict[str, np.ndarray], dict]:
    """Predictions of the four cheap references, and what they chose."""
    out, chose = {}, {}
    D_ll = squared_distance(K_ll, diag_l, diag_l)
    D_tl = squared_distance(K_tl, diag_t, diag_l)
    out[NN1] = knn_predict(D_tl, y_l, 1)
    k = knn_choose_k(D_ll, y_l)
    out[KNN] = knn_predict(D_tl, y_l, k)
    chose[KNN] = {"neighbours": int(k)}

    lam, _ = best_ridge(counts_ll, y_l)
    out[COUNTS] = predict(counts_ll, counts_tl, y_l, lam)
    chose[COUNTS] = {"ridge": lam}

    w_lin, w_gauss, g = mixed_layer_weights(counts_ll, y_l)
    M_ll = mix_apply(counts_ll, counts_diag_l, counts_diag_l, w_lin, w_gauss, g)
    M_tl = mix_apply(counts_tl, counts_diag_t, counts_diag_l, w_lin, w_gauss, g)
    lam, _ = best_ridge(M_ll, y_l)
    out[COUNTS_MIXED] = predict(M_ll, M_tl, y_l, lam)
    chose[COUNTS_MIXED] = {"ridge": lam,
                           "share of the Gaussian part":
                               float(w_gauss / max(w_lin * float(np.mean(counts_diag_l))
                                                   + w_gauss, 1e-300))}
    return out, chose


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #

def paired(d, seed: int = 0, draws: int = BOOTSTRAP) -> dict:
    """Mean and 95 % bootstrap interval of a vector of paired differences."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(d.mean()), "low": float(lo), "high": float(hi), "n": int(len(d))}


# --------------------------------------------------------------------------- #
# The small sets: the seven cyclodextrin tables
# --------------------------------------------------------------------------- #

def host_data(host: str, max_guests: int = 0):
    """The field kernel, the count kernel and the labels of one cyclodextrin table."""
    import run_cyclodextrin as CD
    from cmfqsar.chemotypes import count_kernel
    from cmfqsar.dataio import load_dataset
    from cmfqsar.fields import FieldSet, build_fields
    from cmfqsar.invariant import AutocorrelationSpec, autocorrelation_kernel, feature_matrix

    ds = load_dataset(os.path.join(CD.DATA, CD.HOSTS[host]))
    y = np.asarray(ds.activity, float)
    ok = np.isfinite(y)
    mols = [m for m, g in zip(ds.mols, ok) if g]
    names = [n for n, g in zip(ds.names, ok) if g]
    y = y[ok]
    if max_guests and len(mols) > max_guests:
        keep = np.linspace(0, len(mols) - 1, max_guests).astype(int)
        mols, names, y = [mols[i] for i in keep], [names[i] for i in keep], y[keep]
    fs = FieldSet.create(physchem=HOST_FIELDS, alpha=HOST_ALPHA, charge_model="gasteiger",
                         param_scheme="rdkit")
    mf = [build_fields(m, fs, n) for m, n in zip(mols, names)]
    spec = AutocorrelationSpec()
    K = autocorrelation_kernel(feature_matrix(mf, spec), n_bins=spec.n_bins)
    return K, unit_diag(count_kernel(mols, names)), y


def width_counts(values) -> Dict[str, int]:
    """How often each width multiplier of the grid was chosen."""
    return {f"{g:g}": int(sum(1 for v in values if abs(v - g) < 1e-9)) for g in GAMMAS}


def folds_of(n: int, folds: int, seed: int) -> List[np.ndarray]:
    """The test rows of every fold."""
    part = np.random.RandomState(seed).permutation(n) % min(folds, n)
    return [np.where(part == f)[0] for f in range(min(folds, n))]


def cross_validate(K: np.ndarray, C: np.ndarray, y: np.ndarray, folds: int = FOLDS,
                   repeats: int = REPEATS) -> dict:
    """Every arm and reference by repeated k-fold cross-validation.

    Everything a model chooses -- the ridge, the width of the Gaussian layer, the weights of the
    mixed layer, the number of neighbours -- is chosen inside the training part of the fold.
    """
    names = list(ARMS) + list(REFS)
    diag_K, diag_C = np.diag(K).copy(), np.diag(C).copy()
    err = {m: [] for m in names}            # absolute error per sample, repeats stacked
    q2 = {m: [] for m in names}
    evid_wins = {m: 0 for m in ARMS}
    chose: Dict[str, list] = {}
    for rep in range(repeats):
        pred = {m: np.full(len(y), np.nan) for m in names}
        rule = np.full(len(y), np.nan)
        for te in folds_of(len(y), folds, seed=rep):
            tr = np.setdiff1d(np.arange(len(y)), te)
            arms = arm_blocks(K[np.ix_(tr, tr)], K[np.ix_(te, tr)], diag_K[tr], diag_K[te], y[tr])
            p, evid, ch = fit_arms(arms, y[tr])
            refs, ch_ref = reference_predictions(
                K[np.ix_(tr, tr)], K[np.ix_(te, tr)], diag_K[tr], diag_K[te], y[tr],
                C[np.ix_(tr, tr)], C[np.ix_(te, tr)], diag_C[tr], diag_C[te])
            p.update(refs)
            for m in names:
                pred[m][te] = p[m]
            top = max(ARMS, key=lambda m: evid[m])
            evid_wins[top] += 1
            rule[te] = p[top]
            for m, v in list(ch.items()) + list(ch_ref.items()):
                for key, val in v.items():
                    chose.setdefault(f"{m}: {key}", []).append(val)
        var = float(np.var(y))
        for m in names:
            err[m].append(np.abs(pred[m] - y))
            q2[m].append(1.0 - float(np.mean((pred[m] - y) ** 2)) / var)
        err.setdefault(RULE_EVIDENCE, []).append(np.abs(rule - y))
        q2.setdefault(RULE_EVIDENCE, []).append(1.0 - float(np.mean((rule - y) ** 2)) / var)
    out = {"n": int(len(y)), "folds": int(folds), "repeats": int(repeats),
           "mae": {m: float(np.mean(err[m])) for m in err},
           "q2": {m: float(np.mean(q2[m])) for m in q2},
           "per_sample": {m: np.mean(err[m], axis=0).tolist() for m in err},
           "evidence_wins": {m: int(v) for m, v in evid_wins.items()},
           "chose": {k: float(np.mean(v)) for k, v in chose.items()},
           "width_counts": width_counts(chose.get(f"{GAUSS}: width multiplier", []))}
    per = {m: np.mean(err[m], axis=0) for m in err}
    out["differences"] = {
        f"{MIXED} minus {LINEAR}": paired(per[MIXED] - per[LINEAR]),
        f"{MIXED} minus {GAUSS}": paired(per[MIXED] - per[GAUSS]),
        f"{MIXED} minus {KNN}": paired(per[MIXED] - per[KNN]),
        f"{MIXED} minus {COUNTS}": paired(per[MIXED] - per[COUNTS]),
        f"{COUNTS_MIXED} minus {COUNTS}": paired(per[COUNTS_MIXED] - per[COUNTS]),
    }
    return out


def run_host(host: str, save: bool = True, force: bool = False, max_guests: int = 0,
             repeats: int = REPEATS) -> dict:
    path = os.path.join(RESULTS, f"host_{host}.json")
    if save and os.path.isfile(path) and not force:
        log(f"host {host}: done")
        return jload(path)
    t0 = time.time()
    K, C, y = host_data(host, max_guests=max_guests)
    log(f"host {host}: {len(y)} guests, kernels ready ({time.time() - t0:.0f} s)")
    rec = cross_validate(K, C, y, repeats=repeats)
    rec.update({"case": f"host {host}", "kind": "host", "host": host,
                "alpha": HOST_ALPHA, "seconds": round(time.time() - t0, 1)})
    log(f"host {host}: " + ", ".join(f"{m} q2 {rec['q2'][m]:+.3f}" for m in ARMS)
        + f"  ({rec['seconds']:.0f} s)")
    if save:
        jdump(rec, path)
    return rec


# --------------------------------------------------------------------------- #
# The large sets with few labels
# --------------------------------------------------------------------------- #

def label_data(bench: str, name: str):
    """The field kernel, the descriptor kernel, the labels and the split of one large set.

    The set, its fixed test fifth, its kernel width and its draws are the ones of
    ``run_gauss_view.py``, whose stored result file supplies the width.
    """
    import run_gauss_view as GV
    import run_logp as L

    key = GV.key_of(bench, name)
    stored = GV.jload(GV.result_path(key)) if os.path.isfile(GV.result_path(key)) else None
    mod, names, y_all, rows = GV.load_set(bench, name)
    if stored is None:
        raise FileNotFoundError(f"run_gauss_view.py has no result for {key}; run it first")
    width = float(stored["width"])
    F = GV.cached_features(mod, width, names)[rows]
    K = GV.kernel_at(F, width)
    del F
    mols, _, idx = mod.load(0)
    here = [mols[i] for i in np.asarray(idx[name], int)]
    counts = L.eight_counts(here)
    C = unit_diag(counts @ counts.T)
    y = y_all[rows]
    test, pool = GV.split_rows(len(rows))
    return K, C, y, test, pool, width, stored


def run_label_set(bench: str, name: str, draws: int = 0, save: bool = True,
                  force: bool = False) -> dict:
    """One large set: the four layers and the four references at every labelled size."""
    import run_gauss_view as GV

    key = GV.key_of(bench, name)
    path = os.path.join(RESULTS, f"labels_{key}.json")
    if save and os.path.isfile(path) and not force:
        log(f"{key}: done")
        return jload(path)
    draws = draws or GV.DRAWS
    t0 = time.time()
    K, C, y, test, pool, width, stored = label_data(bench, name)
    diag_K, diag_C = np.diag(K).copy(), np.diag(C).copy()
    sizes = GV.sizes_for(len(pool))
    log(f"{key}: {len(y)} compounds, test {len(test)}, pool {len(pool)}, width {width:g} A, "
        f"sizes {sizes} ({time.time() - t0:.0f} s)")
    out = {"case": key, "kind": "labels", "set": key, "compounds": int(len(y)),
           "test": int(len(test)), "width": width, "draws": int(draws), "sizes": {}}
    names = list(ARMS) + list(REFS)
    for n_lab in sizes:
        err = {m: [] for m in names}
        rule_err, evid_wins, chose = [], {m: 0 for m in ARMS}, {}
        for draw in range(draws):
            rs = np.random.RandomState(1000 * n_lab + draw)       # the draws of run_gauss_view
            rl = np.sort(rs.permutation(pool)[:n_lab])
            arms = arm_blocks(K[np.ix_(rl, rl)], K[np.ix_(test, rl)], diag_K[rl], diag_K[test],
                              y[rl])
            pred, evid, ch = fit_arms(arms, y[rl])
            refs, ch_ref = reference_predictions(
                K[np.ix_(rl, rl)], K[np.ix_(test, rl)], diag_K[rl], diag_K[test], y[rl],
                C[np.ix_(rl, rl)], C[np.ix_(test, rl)], diag_C[rl], diag_C[test])
            pred.update(refs)
            for m in names:
                err[m].append(np.abs(pred[m] - y[test]))
            top = max(ARMS, key=lambda m: evid[m])
            evid_wins[top] += 1
            rule_err.append(np.abs(pred[top] - y[test]))
            for m, v in list(ch.items()) + list(ch_ref.items()):
                for k2, val in v.items():
                    chose.setdefault(f"{m}: {k2}", []).append(val)
            log(f"  {key}, {n_lab} labelled, draw {draw + 1}/{draws}: "
                + ", ".join(f"{m} {err[m][-1].mean():.4f}" for m in ARMS)
                + f"  ({time.time() - t0:.0f} s)")
        per = {m: np.mean(err[m], axis=0) for m in names}
        per[RULE_EVIDENCE] = np.mean(rule_err, axis=0)
        rec = {"mae": {m: float(v.mean()) for m, v in per.items()},
               "evidence_wins": evid_wins,
               "chose": {k: float(np.mean(v)) for k, v in chose.items()},
               "width_counts": width_counts(chose.get(f"{GAUSS}: width multiplier", [])),
               "differences": {
                   f"{MIXED} minus {LINEAR}": paired(per[MIXED] - per[LINEAR]),
                   f"{MIXED} minus {GAUSS}": paired(per[MIXED] - per[GAUSS]),
                   f"{MIXED} minus {KNN}": paired(per[MIXED] - per[KNN]),
                   f"{MIXED} minus {COUNTS}": paired(per[MIXED] - per[COUNTS]),
                   f"{COUNTS_MIXED} minus {COUNTS}": paired(per[COUNTS_MIXED] - per[COUNTS])}}
        # control: the linear and mixed arms must reproduce the stored numbers of run_gauss_view
        old = stored["sizes"].get(str(n_lab))
        if old:
            rec["control"] = {"stored linear": float(old["mae"]["linear"]),
                              "stored mixed view": float(old["mae"]["mixed view"]),
                              "linear here": rec["mae"][LINEAR],
                              "mixed here": rec["mae"][MIXED]}
        out["sizes"][str(n_lab)] = rec
        log(f"  {key}, {n_lab} labelled: "
            + ", ".join(f"{m} {rec['mae'][m]:.4f}" for m in names))
    out["seconds"] = round(time.time() - t0, 1)
    if save:
        jdump(out, path)
    return out


# --------------------------------------------------------------------------- #
# The width: is the searched grid wide enough, and is the median a good fixed width?
# --------------------------------------------------------------------------- #

def run_width(bench: str, name: str, draws: int = 0, save: bool = True,
              force: bool = False) -> dict:
    """The Gaussian layer at every width of a wide grid, at the largest size of one set.

    Each width is fitted alone, with the ridge chosen by the evidence. The mean absolute error is
    reported for every width, so that the best width, and whether it lies at the edge of the grid
    the searched layer uses, can be read directly.
    """
    import run_gauss_view as GV

    key = GV.key_of(bench, name)
    path = os.path.join(RESULTS, f"width_{key}.json")
    if save and os.path.isfile(path) and not force:
        log(f"width {key}: done")
        return jload(path)
    draws = draws or GV.DRAWS
    t0 = time.time()
    K, C, y, test, pool, width, _ = label_data(bench, name)
    diag_K = np.diag(K).copy()
    n_lab = GV.sizes_for(len(pool))[-1]
    mae = {f"{g:g}": [] for g in WIDE_GAMMAS}
    mae["linear"] = []
    for draw in range(draws):
        rs = np.random.RandomState(1000 * n_lab + draw)
        rl = np.sort(rs.permutation(pool)[:n_lab])
        K_ll, K_tl = K[np.ix_(rl, rl)], K[np.ix_(test, rl)]
        lam, _ = best_ridge(K_ll, y[rl])
        mae["linear"].append(float(np.abs(predict(K_ll, K_tl, y[rl], lam) - y[test]).mean()))
        med = median_gamma_scale(K_ll)
        for gm in WIDE_GAMMAS:
            G_ll = gauss_block(K_ll, diag_K[rl], diag_K[rl], gm * med)
            G_tl = gauss_block(K_tl, diag_K[test], diag_K[rl], gm * med)
            lam, _ = best_ridge(G_ll, y[rl])
            mae[f"{gm:g}"].append(float(np.abs(predict(G_ll, G_tl, y[rl], lam) - y[test]).mean()))
    best = min((f"{g:g}" for g in WIDE_GAMMAS), key=lambda k: float(np.mean(mae[k])))
    out = {"case": key, "kind": "width", "set": key, "labels": int(n_lab), "draws": int(draws),
           "multipliers": [float(g) for g in WIDE_GAMMAS],
           "mae": {k: float(np.mean(v)) for k, v in mae.items()}, "best": best,
           "at_edge": bool(best in (f"{WIDE_GAMMAS[0]:g}", f"{WIDE_GAMMAS[-1]:g}")),
           "seconds": round(time.time() - t0, 1)}
    log(f"width {key}, {n_lab} labelled: best multiplier {best}, edge {out['at_edge']} "
        f"({out['seconds']:.0f} s)")
    if save:
        jdump(out, path)
    return out


# --------------------------------------------------------------------------- #
# Ways to decide, and the report
# --------------------------------------------------------------------------- #

HOSTS = ("dimethyl_beta", "methyl_beta", "sbe_beta", "hp_beta", "gamma", "alpha", "beta")
LABEL_SETS = (("logp", "huuskonen"), ("logp", "sangster_p"),
              ("solubility", "delaney"), ("solubility", "aqsoldb_reliable"),
              ("boiling", "physprop_train"), ("boiling", "echemportal"),
              ("vapour", "physprop_train"), ("vapour", "echemportal"))
#: the case groups of the policy table
GROUP_HOSTS = "small sets (43 to 1,162 guests, cross-validation)"
GROUP_FEW = "large sets, 100 labels"
GROUP_MANY = "large sets, 300 or 1,000 labels"


def load_cases(results: str = RESULTS) -> List[dict]:
    """Every stored case as one dict with the error of each arm.

    The error is the mean absolute error for every case, so that the cases are comparable inside a
    group. For the cyclodextrin hosts the q2 is stored beside it.
    """
    cases = []
    for host in HOSTS:
        p = os.path.join(results, f"host_{host}.json")
        if os.path.isfile(p):
            r = jload(p)
            cases.append({"case": f"{host}, {r['n']} guests", "group": GROUP_HOSTS, "n": r["n"],
                          "mae": r["mae"], "q2": r["q2"], "differences": r["differences"],
                          "evidence_wins": r["evidence_wins"]})
    for bench, name in LABEL_SETS:
        p = os.path.join(results, f"labels_{bench}_{name}.json")
        if os.path.isfile(p):
            r = jload(p)
            for size, rec in r["sizes"].items():
                cases.append({"case": f"{r['set']}, {size} labels",
                              "group": GROUP_FEW if int(size) == 100 else GROUP_MANY,
                              "n": int(size), "mae": rec["mae"], "differences": rec["differences"],
                              "evidence_wins": rec["evidence_wins"],
                              "width_counts": rec.get("width_counts", {})})
    return cases


def policy_loss(case: dict) -> Dict[str, float]:
    """The excess of every way to decide over the best layer of the case, in per cent."""
    mae = case["mae"]
    best = min(mae[a] for a in ARMS)
    one = {RULE_LINEAR: LINEAR, RULE_MIXED: MIXED, RULE_GAUSS: GAUSS}
    out = {r: 100.0 * (mae[a] / best - 1.0) for r, a in one.items()}
    out[RULE_EVIDENCE] = 100.0 * (mae[RULE_EVIDENCE] / best - 1.0)
    out["arc-cosine"] = 100.0 * (mae[ARCCOS] / best - 1.0)
    return out


def policies(cases: List[dict]) -> Dict[str, dict]:
    """The mean excess of every way to decide, over all cases and per group."""
    groups = {"all cases": cases}
    for g in (GROUP_HOSTS, GROUP_FEW, GROUP_MANY):
        groups[g] = [c for c in cases if c["group"] == g]
    out = {}
    for name, sub in groups.items():
        if not sub:
            continue
        loss = [policy_loss(c) for c in sub]
        out[name] = {"cases": len(sub),
                     "mean_excess_percent": {k: float(np.mean([l[k] for l in loss]))
                                             for k in loss[0]}}
    return out


def width_summary(results: str = RESULTS) -> List[dict]:
    rows = []
    for bench, name in LABEL_SETS:
        p = os.path.join(results, f"width_{bench}_{name}.json")
        if os.path.isfile(p):
            rows.append(jload(p))
    return rows


def f4(v: float) -> str:
    return f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}"


def report(results: str = RESULTS, out: Optional[str] = None) -> str:
    cases = load_cases(results)
    if not cases:
        return "No results yet; run `python benchmarks/run_kernel_layer.py`."
    L = ["# The kernel layer: linear, Gaussian, mixed or arc-cosine, against cheap models", "",
         "`benchmarks/run_kernel_layer.py`. Every number is a mean absolute error (MAE) unless the "
         "heading says q2. The field kernel is the rotation-invariant autocorrelation. The layers "
         "are the ones of `--kernel-layer`; the ridge, the width and the weights are chosen "
         "inside the training part of every case.", ""]
    hosts = [c for c in cases if c["group"] == GROUP_HOSTS]
    if hosts:
        L += ["## Small sets: seven cyclodextrin guest tables, ten-fold cross-validation, "
              "three repeats (q2)", "",
              "| Guest table | " + " | ".join(ARMS) + " | " + " | ".join(REFS) + " | "
              + RULE_EVIDENCE + " |",
              "|---|" + "---:|" * (len(ARMS) + len(REFS) + 1)]
        for c in hosts:
            L.append(f"| {c['case']} | " + " | ".join(f"{c['q2'][m]:+.3f}" for m in ARMS) + " | "
                     + " | ".join(f"{c['q2'][m]:+.3f}" for m in REFS) + f" | "
                     f"{c['q2'][RULE_EVIDENCE]:+.3f} |")
        L += ["", "Mixed layer minus linear kernel, mean absolute error, with a 95 % bootstrap "
              "interval over the guests:", "",
              "| Guest table | Mixed minus linear | Mixed minus k nearest neighbours "
              "| Count kernel with the mixed layer minus count kernel |", "|---|---|---|---|"]
        for c in hosts:
            d = c["differences"]

            def cell(k, d=d):
                v = d[k]
                return f"{v['mean']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]"
            L.append(f"| {c['case']} | {cell(f'{MIXED} minus {LINEAR}')} | "
                     f"{cell(f'{MIXED} minus {KNN}')} | {cell(f'{COUNTS_MIXED} minus {COUNTS}')} |")
        L.append("")
    big = [c for c in cases if c["group"] != GROUP_HOSTS]
    if big:
        L += ["## Large sets with few labels (MAE)", "",
              "| Case | " + " | ".join(ARMS) + " | " + " | ".join(REFS) + " | " + RULE_EVIDENCE
              + " |", "|---|" + "---:|" * (len(ARMS) + len(REFS) + 1)]
        for c in big:
            L.append(f"| {c['case']} | " + " | ".join(f4(c["mae"][m]) for m in ARMS) + " | "
                     + " | ".join(f4(c["mae"][m]) for m in REFS) + f" | "
                     f"{f4(c['mae'][RULE_EVIDENCE])} |")
        L.append("")
    pol = policies(cases)
    L += ["## Ways to decide: the mean excess of the error over the best layer of each case, in "
          "per cent", "",
          "| Group of cases | Cases | " + " | ".join(list(RULES) + ["arc-cosine, one layer"])
          + " |", "|---|---:|" + "---:|" * (len(RULES) + 1)]
    for g, rec in pol.items():
        e = rec["mean_excess_percent"]
        L.append(f"| {g} | {rec['cases']} | " + " | ".join(f"{e[r]:.1f}" for r in RULES)
              + f" | {e['arc-cosine']:.1f} |")
    wid = width_summary(results)
    if wid:
        L += ["", "## The width of the Gaussian layer at the largest size (MAE)", "",
              "| Set | Labels | " + " | ".join(f"{g:g} x median" for g in WIDE_GAMMAS)
              + " | Best | At the edge of the wide grid |",
              "|---|---:|" + "---:|" * len(WIDE_GAMMAS) + "---|---|"]
        for r in wid:
            L.append(f"| {r['set']} | {r['labels']} | "
                     + " | ".join(f4(r["mae"][f"{g:g}"]) for g in WIDE_GAMMAS)
                     + f" | {r['best']} | {'yes' if r['at_edge'] else 'no'} |")
    text = "\n".join(L) + "\n"
    if out is None:
        out = os.path.join(results, "table.md")
        summary = {"cases": [{k: v for k, v in c.items() if k != "differences"} for c in cases],
                   "policies": pol, "width": [{k: r[k] for k in ("set", "labels", "best", "at_edge")}
                                              for r in wid]}
        jdump(summary, os.path.join(results, "summary.json"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hosts", action="store_true", help="the seven cyclodextrin tables")
    ap.add_argument("--labels", action="store_true", help="the eight large sets, few labels")
    ap.add_argument("--width", action="store_true", help="the width of the Gaussian layer")
    ap.add_argument("--report", action="store_true", help="rebuild table.md and summary.json")
    ap.add_argument("--only", default="", help="one set, for example logp/sangster_p")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quick", action="store_true", help="two draws, one set, nothing written")
    args = ap.parse_args(argv)
    if args.quick:
        run_host("dimethyl_beta", save=False, repeats=1)
        run_label_set("solubility", "delaney", draws=2, save=False)
        return 0
    todo = [s for s in LABEL_SETS if not args.only or f"{s[0]}/{s[1]}" == args.only]
    if args.hosts:
        for h in HOSTS:
            run_host(h, force=args.force)
    if args.labels:
        for b, n in todo:
            run_label_set(b, n, force=args.force)
    if args.width:
        for b, n in todo:
            run_width(b, n, force=args.force)
    if args.report or not (args.hosts or args.labels or args.width):
        print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
