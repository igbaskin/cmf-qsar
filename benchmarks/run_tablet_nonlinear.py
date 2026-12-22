#!/usr/bin/env python
"""
A nonlinear layer on measured mixtures: the tablet set (plan item SP6, half (b)).

Question
--------
The plan allows the spectrum kernel one gain over partial least squares regression (PLS): a
calibration curve that is not linear.  Half (a) of the item did not show it on synthesised
mixtures.  This script looks for it on measured mixtures: 655 pharmaceutical tablets, each
measured in transmission on two near-infrared spectrometers, 600 to 1898 nm, with the amount of
the active ingredient (the assay, in mg), the weight and the hardness of every tablet.  The
absorbance of a tablet is 2.3 to 7.4.  At such values a detector is expected to leave its
linear range, so this set is a fair place to look.

Models
------
All three models see the same rows and choose their settings by cross-validation with four
folds inside the training tablets.  The rows are the absorbances or their slopes (the
difference of neighbouring points divided by the step); the choice between the two is one of
the settings.

``PLS``       partial least squares regression, 1 to 30 components.  The reference.
``linear``    kernel ridge regression on the linear kernel of the rows.
``Gaussian``  kernel ridge regression on ``exp(-d^2 / (2 l^2))``, with ``d`` the distance of
              two rows and ``l^2`` a multiple (1, 4, 16, 64, 256) of the median squared distance
              of the training rows.  This is the nonlinear layer.

Cases
-----
Two ranges: 600 to 1600 nm, where the earlier work of item SP5 found the instruments reliable,
and the whole range 600 to 1898 nm, where the absorbance passes 5.  Two instruments.  Three
properties: the assay is the property of the item; the weight and the hardness are reported in
the same way and are described only.

A planted case shows whether the procedure can see a bent calibration at all.  Stray light
of a share ``s = 0.0001`` of the incident light is added to the spectra of 600 to 1600 nm:
``A' = -log10((10^-A + s) / (1 + s))``.  It bends every absorbance above about 3.

Reading rule (written before the first fit)
-------------------------------------------
Ten repeats of five folds over the 655 tablets give 50 test folds.  For two models the
quantity is ``d``: the difference of their root-mean-square errors on a fold, divided by the
mean error of PLS over the folds.  The 95 % interval of the mean of ``d`` uses the corrected
variance for repeated folds (Nadeau and Bengio 2003): the variance of the 50 values times
``1/50 + 1/4``, with 49 degrees of freedom.  The plain variance is too small, because the
folds share training tablets.

- *A gain* of model X over model Y in one case: the whole interval of ``d`` is below zero.
- *Equal*: the interval holds zero.
- *The gate of half (b)*: the Gaussian layer gains over PLS for the assay on both
  instruments in the same range.  A gain on one instrument alone is reported and is not
  counted.  With no such range the item records that the method equals PLS on this set.

The split of the original study (fit on its 155 calibration tablets, test on its 460 test
tablets) is reported as three errors per case and is described only: it is one split.

Expectations (written before the first fit)
-------------------------------------------
1. Assay, 600 to 1600 nm: the linear kernel equals PLS on both instruments.
2. Assay, 600 to 1600 nm: the Gaussian layer equals the linear kernel and equals PLS on both
   instruments.  The gate is not met.
3. Assay, whole range: no model has a lower error than the same model on 600 to 1600 nm, and
   the Gaussian layer does not gain over PLS.
4. Planted stray light: every model has a higher error than without it, and the Gaussian
   layer does not gain over PLS.  Half (a) found this with a share of 0.02 on synthesised
   mixtures: models that learn from mixtures absorb a smooth bend with more components.
5. The inner cross-validation chooses a long length (64 or 256 medians) for the Gaussian layer
   in more than half of the folds of the assay, which makes the layer nearly linear.

Result of the run (23 December 2026)
-----------------------------------
Assay, 600 to 1600 nm, errors in mg (PLS, linear kernel, Gaussian layer): instrument 1: 3.873,
3.804, 3.743; instrument 2: 3.937, 3.832, 3.767.  Gaussian layer minus PLS: -3.4 % (-6.3 to
-0.4) and -4.3 % (-7.7 to -1.0): a gain on both instruments, so the gate as written is met.
The gain is small and has two parts.  Linear kernel minus PLS: -1.8 % (-4.3 to +0.7) and
-2.7 % (-4.7 to -0.6).  Gaussian layer minus linear kernel: -1.6 % (-3.6 to +0.5) and -1.7 %
(-4.0 to +0.6): equal by the rule on both instruments.  So the gain over PLS is shown, and the
part of it that the nonlinear layer adds to the linear kernel is not shown.

Whole range: every error is higher.  Gaussian layer minus PLS: -1.8 % (-4.8 to +1.3) on
instrument 1 and -6.7 % (-12.2 to -1.2) on instrument 2: a gain on one instrument, not counted.

Planted stray light: the errors are lower than without it (3.75, 3.72, 3.72 and 3.77, 3.75,
3.75), and the three models are equal.  The planted bend flattens the highest absorbances,
which are the noisiest, so it removes more noise than it adds curvature.  The planted case
therefore does not show whether the procedure can see a bent calibration.

Weight and hardness (described): the linear kernel gains over PLS for the weight in all four
cases (-3.0 to -9.7 %); the Gaussian layer gains over the linear kernel in one of eight cases.

Expectations: 1 failed (the linear kernel gains on instrument 2).  2 failed (the gate is met).
3: the first part held; the second failed on instrument 2.  4: the first part failed (the
errors fall); the second held.  5 held (a long length in 74 and 76 % of the folds).

The split of the original study (one split, described): 4.53, 4.45, 4.24 mg on instrument 1
and 5.46, 5.11, 4.48 mg on instrument 2.

Usage
-----
    python benchmarks/prepare_calibration_transfer.py --fetch     # the set, once
    python benchmarks/run_tablet_nonlinear.py
    python benchmarks/run_tablet_nonlinear.py --report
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
TABLETS = os.path.join(HERE, "cache", "calibration_transfer", "tablets.npz")
RESULTS = os.path.join(HERE, "results", "tablet_nonlinear")

RANGES = {"600 to 1600 nm": (600.0, 1600.0), "600 to 1898 nm": (600.0, 1898.0)}
PLANTED = "600 to 1600 nm, stray light planted"
STRAY = 1e-4
PROPERTIES = ("assay", "weight", "hardness")
MODELS = ("PLS", "linear", "Gaussian")
FORMS = ("plain", "slope")
RIDGES = tuple(10.0 ** e for e in np.arange(-9.0, 0.01, 0.5))
LENGTHS = (1.0, 4.0, 16.0, 64.0, 256.0)
PLS_MAX = 30
REPEATS, FOLDS, INNER = 10, 5, 4
SEED = 20261223
PAIRS = (("linear", "PLS"), ("Gaussian", "linear"), ("Gaussian", "PLS"))


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Rows and models
# --------------------------------------------------------------------------- #
def stray_light(A: np.ndarray, share: float) -> np.ndarray:
    """Absorbances measured with stray light of `share` of the incident light."""
    return -np.log10((10.0 ** (-np.asarray(A, float)) + share) / (1.0 + share))


def described(A: np.ndarray, step: float, form: str) -> np.ndarray:
    """The rows of a description: the absorbances, or their slopes."""
    A = np.asarray(A, float)
    return np.diff(A, axis=1) / step if form == "slope" else A


def gaussian_layer(K: np.ndarray, train: np.ndarray, length: float) -> np.ndarray:
    """``exp(-d^2 / (2 l^2))`` from the linear kernel `K`; ``l^2`` is `length` times the median
    squared distance of the rows `train`."""
    d = np.diag(K)
    D = np.maximum(d[:, None] + d[None, :] - 2.0 * K, 0.0)
    sub = D[np.ix_(train, train)]
    med = float(np.median(sub[np.triu_indices(len(train), 1)]))
    return np.exp(-D / (2.0 * length * max(med, 1e-300)))


def ridge_path(K: np.ndarray, Y: np.ndarray, tr: np.ndarray, te: np.ndarray,
               ridges: Sequence[float] = RIDGES) -> np.ndarray:
    """Predictions of kernel ridge regression with a constant for the rows `te`, one array per
    ridge.  The kernel of the training rows is centred; a ridge is a multiple of the mean
    diagonal of the centred kernel."""
    Ktr = K[np.ix_(tr, tr)]
    mu, mean = Ktr.mean(axis=0), Ktr.mean()
    Kc = Ktr - mu[None, :] - mu[:, None] + mean
    Kte = K[np.ix_(te, tr)]
    Kcte = Kte - mu[None, :] - Kte.mean(axis=1)[:, None] + mean
    ybar = Y[tr].mean(axis=0)
    e, V = np.linalg.eigh(Kc)
    proj = V.T @ (Y[tr] - ybar)
    lam = np.array(ridges, float) * max(float(np.trace(Kc)) / len(tr), 1e-300)
    return np.array([Kcte @ (V @ (proj / (np.maximum(e, 0.0) + r)[:, None])) + ybar
                     for r in lam])


def pls_path(F: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray,
             most: int) -> np.ndarray:
    """Predictions of PLS for the rows `te` with 1, 2, ..., `most` components, from one fit."""
    from sklearn.cross_decomposition import PLSRegression

    fit = PLSRegression(n_components=most, scale=False).fit(F[tr], y[tr])
    scores = (F[te] - F[tr].mean(axis=0)) @ fit.x_rotations_
    load = np.asarray(fit.y_loadings_).reshape(-1)
    return np.array([scores[:, :k] @ load[:k] + y[tr].mean() for k in range(1, most + 1)])


def rmse(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def inner_folds(n: int, k: int, rng) -> List[np.ndarray]:
    return [np.sort(f) for f in np.array_split(rng.permutation(n), k)]


def pls_model(rows: Dict[str, np.ndarray], y: np.ndarray, tr: np.ndarray, te: np.ndarray,
              folds: Sequence[np.ndarray]) -> dict:
    best = None
    top = min(PLS_MAX, len(tr) - len(folds[0]) - 1)
    for form, F in rows.items():
        err = np.zeros(top)
        for f in folds:
            inner_te = tr[f]
            inner_tr = np.setdiff1d(tr, inner_te)
            P = pls_path(F, y, inner_tr, inner_te, top)
            err += ((P - y[inner_te][None, :]) ** 2).sum(axis=1)
        k = int(np.argmin(err)) + 1
        if best is None or err[k - 1] < best[0]:
            best = (float(err[k - 1]), form, k)
    _, form, k = best
    return {"prediction": pls_path(rows[form], y, tr, te, k)[-1], "rows": form, "components": k}


def kernel_models(kernels: Dict[str, np.ndarray], Y: np.ndarray, tr: np.ndarray,
                  te: np.ndarray, folds: Sequence[np.ndarray],
                  lengths: Sequence[float]) -> List[dict]:
    """Kernel ridge for every column of `Y`: the rows, the length of the Gaussian layer (0 is
    the linear kernel) and the ridge are chosen per column inside the training rows."""
    m = Y.shape[1]
    best = [None] * m
    for form, K in kernels.items():
        for length in lengths:
            err = np.zeros((len(RIDGES), m))
            for f in folds:
                inner_te = tr[f]
                inner_tr = np.setdiff1d(tr, inner_te)
                G = gaussian_layer(K, inner_tr, length) if length > 0 else K
                P = ridge_path(G, Y, inner_tr, inner_te)
                err += ((P - Y[inner_te][None, :, :]) ** 2).sum(axis=1)
            for j in range(m):
                k = int(np.argmin(err[:, j]))
                if best[j] is None or err[k, j] < best[j][0]:
                    best[j] = (float(err[k, j]), form, length, k)
    out, cache = [], {}
    for j in range(m):
        _, form, length, k = best[j]
        if (form, length) not in cache:
            K = kernels[form]
            G = gaussian_layer(K, tr, length) if length > 0 else K
            cache[(form, length)] = ridge_path(G, Y, tr, te)
        out.append({"prediction": cache[(form, length)][k][:, j], "rows": form,
                    "length": float(length), "ridge": float(RIDGES[k])})
    return out


def one_split(rows: Dict[str, np.ndarray], kernels: Dict[str, np.ndarray], Y: np.ndarray,
              tr: np.ndarray, te: np.ndarray, rng) -> dict:
    """The errors and the chosen settings of the three models for every property."""
    folds = inner_folds(len(tr), INNER, rng)
    lin = kernel_models(kernels, Y, tr, te, folds, (0.0,))
    gau = kernel_models(kernels, Y, tr, te, folds, LENGTHS)
    out = {}
    for j, name in enumerate(PROPERTIES[:Y.shape[1]]):
        pls = pls_model(rows, Y[:, j], tr, te, folds)
        out[name] = {
            "PLS": {"rmse": rmse(pls["prediction"], Y[te, j]), "rows": pls["rows"],
                    "components": pls["components"]},
            "linear": {"rmse": rmse(lin[j]["prediction"], Y[te, j]), "rows": lin[j]["rows"]},
            "Gaussian": {"rmse": rmse(gau[j]["prediction"], Y[te, j]), "rows": gau[j]["rows"],
                         "length": gau[j]["length"]}}
    return out


# --------------------------------------------------------------------------- #
# The statistic
# --------------------------------------------------------------------------- #
def corrected_interval(d: np.ndarray, test_over_train: float) -> Tuple[float, float, float]:
    """Mean of `d` and its 95 % interval with the corrected variance for repeated folds
    (Nadeau and Bengio 2003): the variance of the values times ``1/J + n_test/n_train``."""
    from scipy import stats

    d = np.asarray(d, float)
    J = len(d)
    se = float(np.sqrt((1.0 / J + test_over_train) * d.var(ddof=1)))
    t = float(stats.t.ppf(0.975, J - 1))
    return float(d.mean()), float(d.mean() - t * se), float(d.mean() + t * se)


def verdict(low: float, high: float) -> str:
    return "gain" if high < 0 else ("loss" if low > 0 else "equal")


def summarise(splits: List[dict], prop: str) -> dict:
    e = {m: np.array([s[prop][m]["rmse"] for s in splits]) for m in MODELS}
    ref = float(e["PLS"].mean())
    out = {"rmse": {m: float(e[m].mean()) for m in MODELS}, "pairs": {}}
    for a, b in PAIRS:
        mean, lo, hi = corrected_interval((e[a] - e[b]) / ref, 1.0 / (FOLDS - 1))
        out["pairs"][f"{a} minus {b}"] = {"mean": mean, "low": lo, "high": hi,
                                         "verdict": verdict(lo, hi)}
    out["components"] = float(np.mean([s[prop]["PLS"]["components"] for s in splits]))
    lengths = [s[prop]["Gaussian"]["length"] for s in splits]
    out["long_length_share"] = float(np.mean([v >= 64.0 for v in lengths]))
    out["slope_share"] = {m: float(np.mean([s[prop][m]["rows"] == "slope" for s in splits]))
                          for m in MODELS}
    return out


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #
def load(path: str = TABLETS) -> dict:
    if not os.path.exists(path):
        raise SystemExit("the tablet set is not prepared: run "
                         "python benchmarks/prepare_calibration_transfer.py --fetch")
    z = np.load(path, allow_pickle=False)
    names = [str(n) for n in z["property_names"]]
    Y = np.column_stack([z["properties"][:, names.index(p)] for p in PROPERTIES])
    return {"x": z["wavelength"], "spectra": z["spectra"], "Y": Y,
            "instruments": [str(i) for i in z["instruments"]],
            "part": np.array([str(p) for p in z["part"]])}


def case_rows(A: np.ndarray, x: np.ndarray, case: str) -> Dict[str, np.ndarray]:
    lo, hi = RANGES[case.split(",")[0]]
    keep = (x >= lo) & (x <= hi)
    B = A[:, keep]
    if case == PLANTED:
        B = stray_light(B, STRAY)
    step = float(x[1] - x[0])
    return {form: described(B, step, form) for form in FORMS}


def run_case(A: np.ndarray, x: np.ndarray, Y: np.ndarray, part: np.ndarray, case: str,
             repeats: int, seed: int) -> dict:
    rows = case_rows(A, x, case)
    kernels = {form: F @ F.T for form, F in rows.items()}
    n = len(Y)
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(repeats):
        for f in np.array_split(rng.permutation(n), FOLDS):
            te = np.sort(f)
            splits.append(one_split(rows, kernels, Y, np.setdiff1d(np.arange(n), te), te, rng))
    props = PROPERTIES[:Y.shape[1]]
    out = {p: summarise(splits, p) for p in props}
    tr, te = np.where(part == "calibrate")[0], np.where(part == "test")[0]
    if len(tr) and len(te):
        official = one_split(rows, kernels, Y, tr, te, np.random.default_rng(seed + 1))
        for p in props:
            out[p]["original_split"] = {m: official[p][m]["rmse"] for m in MODELS}
    return out


def gate(result: dict) -> dict:
    """The gate of half (b): a gain of the Gaussian layer over PLS for the assay on both
    instruments in the same range."""
    met = {}
    for case in RANGES:
        v = [result["cases"][i][case]["assay"]["pairs"]["Gaussian minus PLS"]["verdict"]
             for i in result["instruments"]]
        met[case] = all(w == "gain" for w in v)
    return {"per_range": met, "met": any(met.values())}


def run(results: str = RESULTS, repeats: int = REPEATS) -> dict:
    d = load()
    out = {"tablets": int(len(d["Y"])), "repeats": repeats, "folds": FOLDS,
           "instruments": d["instruments"], "stray": STRAY, "cases": {}}
    t0 = time.time()
    for k, inst in enumerate(d["instruments"]):
        out["cases"][inst] = {}
        for c, case in enumerate(list(RANGES) + [PLANTED]):
            Y = d["Y"][:, :1] if case == PLANTED else d["Y"]
            out["cases"][inst][case] = run_case(d["spectra"][k], d["x"], Y, d["part"], case,
                                                repeats, SEED + 10 * k)
            a = out["cases"][inst][case]["assay"]
            log(f"instrument {inst}, {case}: assay " +
                ", ".join(f"{m} {a['rmse'][m]:.3f}" for m in MODELS) +
                f"; {time.time() - t0:.0f} s")
    out["gate"] = gate(out)
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "tablet_nonlinear.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #
UNITS = {"assay": "mg", "weight": "mg", "hardness": "units of the set"}


def _pair(p: dict) -> str:
    return (f"{100 * p['mean']:+.1f} % ({100 * p['low']:+.1f} to {100 * p['high']:+.1f}), "
            f"{p['verdict']}")


def report(results: str = RESULTS) -> str:
    with open(os.path.join(results, "tablet_nonlinear.json"), encoding="utf-8") as fh:
        r = json.load(fh)
    L = ["# A nonlinear layer on the tablet set", "",
         f"{r['tablets']} tablets, two instruments, {r['repeats']} repeats of {r['folds']} "
         "folds. Errors are root-mean-square errors of the test folds. A difference is given "
         "in per cent of the error of PLS, with its 95 % interval (corrected for repeated "
         "folds). A gain is an interval below zero.", ""]
    for prop in PROPERTIES:
        L += [f"## {prop.capitalize()} ({UNITS[prop]})", "",
              "| instrument | range | error of PLS | error of the linear kernel | error of the "
              "Gaussian layer | linear kernel minus PLS | Gaussian layer minus linear kernel | "
              "Gaussian layer minus PLS |",
              "|---|---|---|---|---|---|---|---|"]
        for inst in r["instruments"]:
            for case, c in r["cases"][inst].items():
                if prop not in c:
                    continue
                a = c[prop]
                L.append(f"| {inst} | {case} | " +
                         " | ".join(f"{a['rmse'][m]:.3f}" for m in MODELS) + " | " +
                         " | ".join(_pair(a["pairs"][f"{x} minus {y}"]) for x, y in PAIRS) +
                         " |")
        L.append("")
    L += ["## Settings chosen for the assay", "",
          "| instrument | range | PLS components, mean | share of folds with a long length "
          "(64 or 256 medians) | share of folds with slopes: PLS, linear kernel, Gaussian layer |",
          "|---|---|---|---|---|"]
    for inst in r["instruments"]:
        for case, c in r["cases"][inst].items():
            a = c["assay"]
            L.append(f"| {inst} | {case} | {a['components']:.1f} | "
                     f"{100 * a['long_length_share']:.0f} % | " +
                     ", ".join(f"{100 * a['slope_share'][m]:.0f} %" for m in MODELS) + " |")
    L += ["", "## The split of the original study (assay, described only)", "",
          "Fitted on the 155 calibration tablets, tested on the 460 test tablets.", "",
          "| instrument | range | PLS | linear kernel | Gaussian layer |", "|---|---|---|---|---|"]
    for inst in r["instruments"]:
        for case, c in r["cases"][inst].items():
            o = c["assay"].get("original_split")
            if o:
                L.append(f"| {inst} | {case} | " +
                         " | ".join(f"{o[m]:.3f}" for m in MODELS) + " |")
    g = r["gate"]
    L += ["", "## The gate of half (b)", "",
          "| range | the Gaussian layer gains over PLS for the assay on both instruments |",
          "|---|---|"]
    L += [f"| {case} | {'yes' if v else 'no'} |" for case, v in g["per_range"].items()]
    L += ["", f"Gate met: {'yes' if g['met'] else 'no'}."]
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
