#!/usr/bin/env python
"""
A Gaussian kernel added as one more view of the field kernel: eight large sets, few labels.

Where the question comes from
-----------------------------
Plan item E11 (the field autoencoder, version iv) added a Gaussian kernel on the field distance
to the field kernel as a control. On COMPAS-1D it lowered the mean absolute error by 9 % with
200 labels and by 22 % with 1,000 labels. The Gaussian layer itself is old: ``docs/benchmark.md``
measured it on about 86 sets, and it raised the cross-validated q2 by 0.027 on average. What
is new in E11 is the *form*: the Gaussian is not a replacement of the linear kernel, it is one
more term of the sum, its weight is set by the evidence (the marginal likelihood) and its width
is not searched. This benchmark asks whether that form works on other sets.

The three models
----------------
All three use the same kernel K, the cosine-normalised field autocorrelation kernel (the
rotation-invariant kernel of the logP benchmark, five fields) at one width per set, so that K has
a unit diagonal. The squared distance between two molecules in the field space is then
d^2 = 2 - 2 K.

* **linear** -- ridge regression on K. The ridge is chosen by the evidence.
* **searched layer** -- ridge regression on the Gaussian layer exp(-g d^2) *instead of* K. The
  width g is one of 0.25, 0.5, 1, 2 and 4 times 1 / (median d^2 of the labelled molecules);
  g and the ridge are chosen together by the evidence. This is the layer of ``--kernel-layer
  gauss``, with the evidence in place of the cross-validation that the program uses.
* **mixed view** -- ridge regression on h_1 K + h_2 exp(-g d^2), with g fixed at the median
  width (the multiplier 1). The weights h are set by the evidence (``evidence_mixing``) and the
  ridge by the evidence. No width is searched. This is the form of E11.

The sets
--------
Eight sets from four benchmarks, each with at least 800 compounds, with the features that the
benchmarks cached: logP (Huuskonen, class P of SangsterLogP), solubility (Delaney, the reliable
part of AqSolDB), boiling point (the PHYSPROP training part, eChemPortal) and vapour pressure
(the PHYSPROP training part, eChemPortal).

On each set a random fifth of the compounds is a fixed test block (the same for all models). The
other compounds are the pool. A draw takes n labelled compounds at random from the pool, fits the
three models on them and predicts the test block. Ten draws for each n. The labelled sizes are
100, 300 and 1,000, and a size is used on a set only if it is at most half of the pool, so that
the draws overlap little. COMPAS-1D, measured in E11, is not repeated.

The kernel width of a set is chosen once, before the comparison, from the pool only. It is the
one of the 15 widths of the logP benchmark (0.01 to 6 A) for which the linear model has the
highest evidence on 1,000 pool compounds (half of the pool for the small sets). No test compound
and no model of the comparison takes part in that choice.

The gate, fixed before the first run
------------------------------------
The primary size of a set is the largest size used on it. Differences are paired differences of
the absolute error on the same test compounds, averaged over the ten draws, with a 95 %
bootstrap interval over the test compounds (2,000 draws).

(a) *The mixed view helps.* Mixed view minus linear is below zero, with the whole interval below
    zero, at the primary size on at least 6 of the 8 sets.
(b) *The gain is not small.* The mean over the 8 sets, at their primary sizes, of the relative
    change of the mean absolute error (mixed view against linear) is at most -3 %.
(c) *It does what the searched layer does.* The mean over the 8 sets, at their primary sizes, of
    the relative difference of the mean absolute error between the mixed view and the searched
    layer is at most +2 %. (The mixed view may be worse than the searched layer by at most
    2 %.)

The gate is met if (a), (b) and (c) all hold. If it is met, the mixed view is worth a program
option (a later item). If it is not, rule 5 applies: nothing is built on it, and the result is
recorded. The growth of the gain with the number of labels is reported for every size and is not
part of the gate.

Usage
-----
    python benchmarks/run_gauss_view.py                  # all sets; each result is kept
    python benchmarks/run_gauss_view.py --only logp/sangster_p
    python benchmarks/run_gauss_view.py --report         # rebuild table.md from the result files
    python benchmarks/run_gauss_view.py --quick          # two draws, nothing is written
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
from cmfqsar.invariant import (AutocorrelationSpec, autocorrelation_kernel,  # noqa: E402
                               block_sizes, channel_scale)
from cmfqsar.mixing import evidence_mixing, joint_kernel as mixed_kernel, with_views  # noqa: E402
from cmfqsar.model import krr_fit, median_gamma_scale  # noqa: E402

RESULTS = os.path.join(HERE, "results", "gauss_view")

#: (benchmark, set) pairs
SETS = (("logp", "huuskonen"), ("logp", "sangster_p"),
        ("solubility", "delaney"), ("solubility", "aqsoldb_reliable"),
        ("boiling", "physprop_train"), ("boiling", "echemportal"),
        ("vapour", "physprop_train"), ("vapour", "echemportal"))
SIZES = (100, 300, 1000)
DRAWS = 10
TEST_FRACTION = 0.2
SPLIT_SEED = 20261204
#: multipliers of the median width for the searched layer; the mixed view uses 1
GAMMAS = (0.25, 0.5, 1.0, 2.0, 4.0)
#: the ridge grid; K has a unit diagonal
LAMS = tuple(10.0 ** np.arange(-5.0, 1.01, 0.5))
WIDTH_ROWS = 1000
BOOTSTRAP = 2000
# gate
GATE_SETS = 6
GATE_GAIN = -0.03
GATE_MATCH = 0.02
#: the five fields of the logP benchmark
N_FIELDS = 5

MODELS = ("linear", "searched layer", "mixed view")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def key_of(bench: str, name: str) -> str:
    return f"{bench}_{name}"


def result_path(key: str) -> str:
    return os.path.join(RESULTS, f"{key}.json")


def jdump(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)


def jload(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Small pieces
# --------------------------------------------------------------------------- #

def paired(d, seed: int = 0, draws: int = BOOTSTRAP) -> dict:
    """Mean and 95 % bootstrap interval of a vector of paired differences."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(d.mean()), "low": float(lo), "high": float(hi), "n": int(len(d))}


def sizes_for(pool: int) -> List[int]:
    """The labelled sizes used on a set whose pool has `pool` compounds."""
    return [n for n in SIZES if n <= pool // 2]


def split_rows(n: int, seed: int = SPLIT_SEED) -> Tuple[np.ndarray, np.ndarray]:
    """The test block and the pool, as sorted positions in the set."""
    perm = np.random.RandomState(seed).permutation(n)
    n_test = int(round(TEST_FRACTION * n))
    return np.sort(perm[:n_test]), np.sort(perm[n_test:])


def gauss_of(K: np.ndarray, g: float) -> np.ndarray:
    """exp(-g d^2) for a kernel with a unit diagonal, where d^2 = 2 - 2 K."""
    return np.exp(-g * np.maximum(2.0 - 2.0 * np.asarray(K, float), 0.0))


def best_ridge(K: np.ndarray, y: np.ndarray, lams: Sequence[float] = LAMS) -> Tuple[float, float]:
    """The ridge of the highest evidence, and that evidence."""
    best, best_e = lams[0], -np.inf
    for lam in lams:
        e = log_evidence(K, y, float(lam))
        if e > best_e:
            best, best_e = float(lam), float(e)
    return best, best_e


def predict(K_ll: np.ndarray, K_tl: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    a, b = krr_fit(K_ll, y, lam)
    return K_tl @ a + b


def fit_three(K_ll: np.ndarray, K_tl: np.ndarray, y: np.ndarray):
    """Predictions of the three models for the test rows, and what they chose."""
    out, info = {}, {}
    lam, _ = best_ridge(K_ll, y)
    out["linear"] = predict(K_ll, K_tl, y, lam)
    info["linear"] = {"lam": lam}

    scale = median_gamma_scale(K_ll)
    best = None
    for gm in GAMMAS:
        G_ll = gauss_of(K_ll, gm * scale)
        lam_g, e = best_ridge(G_ll, y)
        if best is None or e > best[0]:
            best = (e, gm, lam_g, G_ll)
    _, gm, lam_g, G_ll = best
    out["searched layer"] = predict(G_ll, gauss_of(K_tl, gm * scale), y, lam_g)
    info["searched layer"] = {"gamma": gm, "lam": lam_g}

    G_ll, G_tl = gauss_of(K_ll, scale), gauss_of(K_tl, scale)
    stack, names, sc = with_views(K_ll[None], {"gauss": G_ll}, names=["linear"])
    h = evidence_mixing(stack, y, scale=sc)
    Km = mixed_kernel(stack, h, sc)
    lam_m, _ = best_ridge(Km, y)
    out["mixed view"] = predict(Km, mixed_kernel(np.stack([K_tl, G_tl]), h, sc), y, lam_m)
    share = np.asarray(h, float) * np.asarray(sc, float)
    share = share / max(float(share.sum()), 1e-300)
    info["mixed view"] = {"gauss_share": float(share[1]), "lam": lam_m}
    return out, info


# --------------------------------------------------------------------------- #
# Data of one set
# --------------------------------------------------------------------------- #

def family(bench: str):
    import run_boiling, run_logp, run_solubility, run_vapour  # noqa: E401
    return {"logp": run_logp, "solubility": run_solubility,
            "boiling": run_boiling, "vapour": run_vapour}[bench]


def cached_features(mod, sigma: float, names: np.ndarray) -> np.ndarray:
    path = os.path.join(mod.CACHE, f"features_{sigma:g}_{len(names)}.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} is missing; run the benchmark of this set first")
    z = np.load(path)
    if z["names"].shape != names.shape or not np.all(z["names"] == names):
        raise ValueError(f"the cached features {path} are for other compounds")
    return z["F"].astype(float)


def kernel_at(F: np.ndarray, sigma: float, rows: Optional[np.ndarray] = None) -> np.ndarray:
    """The cosine kernel of the set at one width, for all rows or for `rows`.

    The channel scale is the one of the whole set (no label is used), as in the benchmarks.
    """
    import run_logp as L
    spec = AutocorrelationSpec(d_max=L.D_MAX, step=sigma, sigma=sigma)
    blocks = block_sizes(spec, N_FIELDS)
    sc = channel_scale(F, spec.n_bins, blocks=blocks)
    A = F if rows is None else F[rows]
    return autocorrelation_kernel(A, scale=sc, n_bins=spec.n_bins, blocks=blocks)


def load_set(bench: str, name: str):
    """Labels of the set and the positions of its compounds in the cached feature file."""
    mod = family(bench)
    mols, y, idx = mod.load(0)
    names = np.array([m.GetProp("_Name") for m in mols])
    rows = np.asarray(idx[name], int)
    return mod, names, np.asarray(y, float), rows


def choose_width(mod, names: np.ndarray, rows: np.ndarray, y: np.ndarray,
                 pool: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """The width of the highest evidence of the linear model on part of the pool."""
    import run_logp as L
    rs = np.random.RandomState(SPLIT_SEED + 1)
    n_use = min(WIDTH_ROWS, len(pool) // 2)
    sub = np.sort(rs.permutation(pool)[:n_use])
    best, best_e, table = None, -np.inf, {}
    for s in L.SIGMAS:
        F = cached_features(mod, s, names)[rows]
        K = kernel_at(F, s, sub)
        _, e = best_ridge(K, y[rows][sub])
        table[f"{s:g}"] = float(e)
        if e > best_e:
            best, best_e = float(s), float(e)
    return best, table


# --------------------------------------------------------------------------- #
# One set
# --------------------------------------------------------------------------- #

def run_set(bench: str, name: str, draws: int = DRAWS, save: bool = True,
            force: bool = False) -> dict:
    key = key_of(bench, name)
    path = result_path(key)
    if save and os.path.isfile(path) and not force:
        log(f"{key}: done")
        return jload(path)
    t0 = time.time()
    mod, names, y_all, rows = load_set(bench, name)
    y = y_all[rows]
    test, pool = split_rows(len(rows))
    sizes = sizes_for(len(pool))
    width, evid = choose_width(mod, names, rows, y_all, pool)
    log(f"{key}: {len(rows)} compounds, test {len(test)}, pool {len(pool)}, sizes {sizes}, "
        f"width {width:g} A ({time.time() - t0:.0f} s)")
    F = cached_features(mod, width, names)[rows]
    K = kernel_at(F, width)
    del F
    if not np.allclose(np.diag(K), 1.0, atol=1e-6):
        raise ValueError("the kernel is not cosine-normalised")
    out = {"set": key, "compounds": int(len(rows)), "test": int(len(test)), "pool": int(len(pool)),
           "width": width, "width_evidence": evid, "sizes": {}}
    for n_lab in sizes:
        errs = {m: [] for m in MODELS}
        chosen = {"gamma": [], "gauss_share": []}
        for draw in range(draws):
            rs = np.random.RandomState(1000 * n_lab + draw)
            rows_l = np.sort(rs.permutation(pool)[:n_lab])
            K_ll = K[np.ix_(rows_l, rows_l)]
            K_tl = K[np.ix_(test, rows_l)]
            pred, info = fit_three(K_ll, K_tl, y[rows_l])
            for m in MODELS:
                errs[m].append(np.abs(pred[m] - y[test]))
            chosen["gamma"].append(info["searched layer"]["gamma"])
            chosen["gauss_share"].append(info["mixed view"]["gauss_share"])
            log(f"  {key}, {n_lab} labelled, draw {draw + 1}/{draws}: "
                + ", ".join(f"{m} {errs[m][-1].mean():.4f}" for m in MODELS)
                + f"  ({time.time() - t0:.0f} s)")
        per = {m: np.mean(errs[m], axis=0) for m in MODELS}          # per test compound
        rec = {"mae": {m: float(per[m].mean()) for m in MODELS},
               "mae_per_draw": {m: [float(e.mean()) for e in errs[m]] for m in MODELS},
               "mixed_minus_linear": paired(per["mixed view"] - per["linear"]),
               "layer_minus_linear": paired(per["searched layer"] - per["linear"]),
               "mixed_minus_layer": paired(per["mixed view"] - per["searched layer"]),
               "gamma_chosen_mean": float(np.mean(chosen["gamma"])),
               "gauss_share_mean": float(np.mean(chosen["gauss_share"]))}
        for a, b, nm in (("mixed view", "linear", "mixed_vs_linear_relative"),
                         ("searched layer", "linear", "layer_vs_linear_relative"),
                         ("mixed view", "searched layer", "mixed_vs_layer_relative")):
            rec[nm] = float(rec["mae"][a] / rec["mae"][b] - 1.0)
        out["sizes"][str(n_lab)] = rec
    out["seconds"] = time.time() - t0
    if save:
        jdump(out, path)
    return out


# --------------------------------------------------------------------------- #
# The gate and the table
# --------------------------------------------------------------------------- #

def primary(rec: dict) -> dict:
    return rec["sizes"][str(max(int(s) for s in rec["sizes"]))]


def gate(records: Sequence[dict]) -> dict:
    prim = [primary(r) for r in records]
    below = [bool(p["mixed_minus_linear"]["high"] < 0) for p in prim]
    gain = float(np.mean([p["mixed_vs_linear_relative"] for p in prim]))
    match = float(np.mean([p["mixed_vs_layer_relative"] for p in prim]))
    out = {"sets": len(records), "below_zero": int(sum(below)),
           "mean_relative_change_vs_linear": gain,
           "mean_relative_difference_vs_layer": match,
           "mean_relative_change_layer_vs_linear":
               float(np.mean([p["layer_vs_linear_relative"] for p in prim])),
           "a": bool(sum(below) >= GATE_SETS), "b": bool(gain <= GATE_GAIN),
           "c": bool(match <= GATE_MATCH)}
    out["gate_met"] = bool(out["a"] and out["b"] and out["c"])
    return out


def _ci(p: dict, nd: int = 4) -> str:
    return f"{p['mean']:+.{nd}f} [{p['low']:+.{nd}f}, {p['high']:+.{nd}f}]"


def write_table() -> str:
    records = [jload(result_path(key_of(b, n))) for b, n in SETS
               if os.path.isfile(result_path(key_of(b, n)))]
    L: List[str] = []
    L.append("# A Gaussian kernel as one more view of the field kernel, on eight sets")
    L.append("")
    L.append("`benchmarks/run_gauss_view.py`. Mean absolute error of three models on a fixed "
             "test fifth of each set, with 100, 300 and 1,000 labelled compounds (ten random "
             "draws each; a size is used only if it is at most half of the pool). All three use "
             "the cosine-normalised field autocorrelation kernel at one width per set. "
             "'Linear' is ridge regression on it. 'Searched layer' replaces it by exp(-g d²), "
             "with g and the ridge chosen by the evidence. 'Mixed view' fits the sum of the "
             "linear kernel and exp(-g d²) at the median width, with the weights and the ridge "
             "chosen by the evidence and no width searched. Differences are in brackets: "
             "mixed view minus linear, as the mean over the draws with a 95 % bootstrap "
             "interval over the test compounds.")
    L.append("")
    L.append("| Set | Compounds | Width, A | Labels | Linear | Searched layer | Mixed view | "
             "Mixed view minus linear | Mixed view against linear, % | "
             "Share of the Gaussian view |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for r in records:
        for n_lab, s in r["sizes"].items():
            m = s["mae"]
            L.append(f"| {r['set']} | {r['compounds']} | {r['width']:g} | {n_lab} | "
                     f"{m['linear']:.4f} | {m['searched layer']:.4f} | {m['mixed view']:.4f} | "
                     f"{_ci(s['mixed_minus_linear'])} | {100 * s['mixed_vs_linear_relative']:+.1f} | "
                     f"{s['gauss_share_mean']:.2f} |")
    L.append("")
    if records:
        g = gate(records)
        L.append("The gate, at the largest size of each set:")
        L.append("")
        L.append(f"* (a) mixed view below linear with the whole interval below zero: "
                 f"{g['below_zero']} of {g['sets']} sets (at least {GATE_SETS} needed): "
                 f"{'met' if g['a'] else 'not met'}.")
        L.append(f"* (b) mean relative change of the error, mixed view against linear: "
                 f"{100 * g['mean_relative_change_vs_linear']:+.1f} % (at most "
                 f"{100 * GATE_GAIN:+.0f} % needed): {'met' if g['b'] else 'not met'}.")
        L.append(f"* (c) mean relative difference of the error, mixed view against searched "
                 f"layer: {100 * g['mean_relative_difference_vs_layer']:+.1f} % (at most "
                 f"{100 * GATE_MATCH:+.0f} % needed): {'met' if g['c'] else 'not met'}.")
        L.append(f"* For reference, the searched layer against linear: "
                 f"{100 * g['mean_relative_change_layer_vs_linear']:+.1f} %.")
        L.append("")
        L.append(f"**The gate is {'met' if g['gate_met'] else 'not met'}.**")
        L.append("")
        L.append("Change of the error with the number of labels, as the mean over the sets "
                 "that have the size (mixed view against linear, searched layer against "
                 "linear):")
        L.append("")
        L.append("| Labels | Sets | Mixed view against linear, % | Searched layer against "
                 "linear, % |")
        L.append("|---:|---:|---:|---:|")
        for n_lab in SIZES:
            have = [r["sizes"][str(n_lab)] for r in records if str(n_lab) in r["sizes"]]
            if have:
                L.append(f"| {n_lab} | {len(have)} | "
                         f"{100 * np.mean([h['mixed_vs_linear_relative'] for h in have]):+.1f} | "
                         f"{100 * np.mean([h['layer_vs_linear_relative'] for h in have]):+.1f} |")
    return "\n".join(L)


def report() -> str:
    text = write_table()
    return text


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", help="one set, as benchmark/set, for example logp/sangster_p")
    ap.add_argument("--report", action="store_true", help="rebuild table.md from the result files")
    ap.add_argument("--quick", action="store_true", help="two draws; nothing is written")
    ap.add_argument("--force", action="store_true", help="recompute sets that have a result")
    args = ap.parse_args(argv)
    if args.report:
        text = report()
        with open(os.path.join(RESULTS, "table.md"), "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(text)
        return 0
    todo = [tuple(args.only.split("/", 1))] if args.only else list(SETS)
    for bench, name in todo:
        run_set(bench, name, draws=2 if args.quick else DRAWS, save=not args.quick,
                force=args.force)
    if not args.quick:
        text = report()
        with open(os.path.join(RESULTS, "table.md"), "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
