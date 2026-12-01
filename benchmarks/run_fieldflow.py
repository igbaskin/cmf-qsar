#!/usr/bin/env python
"""
A flow on the landmark features as the density of a series in field space (plan item ND12)

Three quantities in the program claim to know when a prediction is bad: the variance of the
Gaussian process, the applicability domain and the one-class scores. None of the one-class scores
is a probability density, and the plan item asks whether a density does better. The density is
fitted by a normalizing flow to the training molecules in the space of the Nystroem features of
the landmark model (``cmfqsar/fieldflow.py``), and a new molecule gets its log-likelihood. The
score of the molecule is the negative log-likelihood: a larger value means a larger error is
expected.

Protocol of plan item E5 (``cmfqsar/errorpred.py``): every estimate is scored against the absolute
error that the ridge model made on molecules it had not seen, by the rank correlation (Spearman),
by the risk-coverage efficiency (1 is the ordering that the errors themselves give; 0 is no better
than ignoring the estimate) and by the RMSE of the half it trusts against the half it doubts.

Data
----
COMPAS-1D, COMPAS-2D and COMPAS-3D, the HOMO-LUMO gap of polybenzenoid hydrocarbons (the stored
kernels of ``run_compas.py``, 8,678, 10,000 and 8,844 molecules). The docked pose sets of item C1
that the plan names have 25 ligands each and are too small for a flow; COMPAS is the large set
that the plan names. The ridge model is the one of ``run_compas.py``: the kernels of the groups
A to D at the attenuations that the first random split of that benchmark chose, the ridge by
5-fold cross-validation on the training part.

* *Sweep.* For each repeat (10 per set) a random test part of 1,000 molecules is drawn, and the
  model is fitted to nested training sets of 50, 100, 200, 400, 800, 1,600 and 3,200 other
  molecules. The sweep shows the training-set size at which the flow stops being underdetermined.
* *Size extrapolation.* Trained on the molecules with fewer than N rings, tested on those with N
  rings, N = 8, 9, 10 (the splits of ``run_compas.py``), three flow seeds each.
* *Sutherland series.* The eight series of ``run_errorpred.py`` (114 to 361 molecules), the
  protocol of that benchmark. They are the small end: a flow is not expected to work there.

Estimates compared (every one oriented so that larger means a larger error is expected)
-------------------------------------------------------------------------------------
* *GP variance*: the posterior variance of the ridge model, on its own kernel;
* the five one-class scores of ``cmfqsar/oneclass.py`` (the 1-SVM, the distance to the centroid,
  the distance to the 5th nearest training molecule, the one-class Gaussian process, the distance
  from the 5-component kernel-PCA subspace), on the cosine-normalised kernel, as every one-class
  model is;
* *flow*: the negative log-likelihood under the flow on 8 principal axes of the features and the
  distance from the span of the landmarks (``cmfqsar/fieldflow.py``); *flow, 4 axes*, *flow, 16
  axes* and *flow, no distance* are the sensitivity rows;
* *Gaussian, 8 axes*: the same features and the same coordinates with no flow, the null that
  the flow has to beat;
* *random*: a random order, whose efficiency must come out at zero (it checks the scoring).

The gate (named before any run)
-------------------------------
The plan item: the likelihood must rank the held-out errors better than the GP variance and the
best one-class score, with the interval of rule 4, on the sets where it is trained on more than a
stated number of molecules; the number is recorded.

* For every set and training size, the paired difference in efficiency over the 10 repeats of
  *flow* against *GP variance* and against the *best one-class score* at that size (the one
  with the highest mean efficiency at that size, which favours the baseline), each with a 95 %
  bootstrap interval over the repeats.
* The flow *passes at a size* when both intervals lie above zero.
* The number N* of a set is the smallest size from which the flow passes at that size and at
  every larger size. Below N* the flow is not used.
* The gate is met if a number N* exists on at least two of the three sets. The number recorded
  is the largest N* of the sets that have one.
* The comparison with *Gaussian, 8 axes* is reported with the same intervals and is not a
  condition: if the flow passes the gate and ties the Gaussian, the density helps and the
  flow does not, which the table says.
* The size-extrapolation splits and the Sutherland series are reported and not part of the gate.

Usage
-----
    python benchmarks/run_fieldflow.py --stage sweep --set 1D --seeds 0 1 2
    python benchmarks/run_fieldflow.py --stage size
    python benchmarks/run_fieldflow.py --stage sutherland
    python benchmarks/run_fieldflow.py --report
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

import run_compas as RC  # noqa: E402
from cmfqsar import errorpred as EP  # noqa: E402
from cmfqsar import fieldflow as FF  # noqa: E402
from cmfqsar import oneclass as OC  # noqa: E402
from cmfqsar.model import _kfold_indices, krr_fit  # noqa: E402

RDLogger.DisableLog("rdApp.*")

RESULTS = os.path.join(HERE, "results", "fieldflow")
SETS = ("1D", "2D", "3D")
#: the attenuations of the first random split of run_compas.py, field set ABCD
ALPHAS = {"1D": {"A": 0.5, "B": 0.1, "C": 0.1, "D": 0.1},
          "2D": {"A": 5.0, "B": 0.1, "C": 0.1, "D": 0.1},
          "3D": {"A": 0.2, "B": 0.1, "C": 0.2, "D": 0.1}}
SIZES = (50, 100, 200, 400, 800, 1600, 3200)
REPEATS = 10
N_TEST = 1000
SIZE_TEST_MAX = 1500
FLOW_SEEDS = 3
NU = 0.1
ONECLASS = {"ocsvm": "1-SVM", "ocmean": "distance to the centroid",
            "ocknn": "distance to the 5th neighbour", "ocgp": "one-class GP",
            "ockpca": "distance from the kernel-PCA subspace"}
GP = "GP variance"
FLOW = "flow"
NULL = "Gaussian, 8 axes"
SENS = ("flow, 4 axes", "flow, 16 axes", "flow, no distance")
RANDOM = "random"
SUTHERLAND = ("ACE", "AChE", "BZR", "COX2", "DHFR", "GPB", "THER", "THR")


# --------------------------------------------------------------------------- #
# The estimates for one training and test part
# --------------------------------------------------------------------------- #

def _one_class(name, Kn_tr, Kn_te, seed):
    """The decision values of one of the five scores on the normalised kernel (larger = inside)."""
    ones = np.ones(Kn_te.shape[0])
    if name == "ocsvm":
        from sklearn.svm import OneClassSVM
        m = OneClassSVM(kernel="precomputed", nu=NU).fit(Kn_tr)
        return m.decision_function(Kn_te)
    kw = {"ocknn": {"k": 5}, "ocgp": {"lam": 0.1}, "ockpca": {"components": 5}}.get(name, {})
    return OC.make(name, nu=NU, **kw).fit(Kn_tr).decision(Kn_te, ones)


def estimates(K_tr, K_te, d_te, y_tr, y_te, seed, lam=None, flows=True):
    """Every estimate of the error of the ridge model on the test part, with the errors.

    `K_tr` is the kernel of the training molecules, `K_te` the kernel of the test molecules to the
    training molecules and `d_te` their self-kernels. Returns (estimates, errors, info).
    """
    from scipy.linalg import solve_triangular

    n = K_tr.shape[0]
    if lam is None:
        lam, _, _ = RC.best_lambda(K_tr, y_tr, _kfold_indices(n, 5, seed), RC.LAMS)
    a, b = krr_fit(K_tr, y_tr, lam)
    pred = K_te @ a + b
    err = y_te - pred
    L = np.linalg.cholesky(K_tr + lam * np.eye(n))
    v = solve_triangular(L, K_te.T, lower=True)
    est = {GP: np.maximum(d_te - np.sum(v * v, axis=0), 0.0)}
    d_tr = np.diag(K_tr)
    Kn_tr = K_tr / np.sqrt(np.outer(d_tr, d_tr))
    Kn_te = K_te / np.sqrt(np.outer(d_te, d_tr))
    for name, label in ONECLASS.items():
        est[label] = -np.asarray(_one_class(name, Kn_tr, Kn_te, seed), float)
    info = {"lam": float(lam), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err)))}
    est[RANDOM] = np.random.RandomState(seed + 12345).rand(len(err))
    if flows:
        ones = np.ones(len(err))
        variants = {FLOW: dict(kind="ocflow", dim=8), NULL: dict(kind="gaussian", dim=8),
                    "flow, 4 axes": dict(kind="ocflow", dim=4),
                    "flow, 16 axes": dict(kind="ocflow", dim=16),
                    "flow, no distance": dict(kind="ocflow", dim=8, residual=False)}
        for label, kw in variants.items():
            sc = FF.FlowScorer(nu=NU, seed=seed, **kw).fit(Kn_tr)
            est[label] = -sc.log_density(Kn_te, ones)
            if label == FLOW:
                f = sc.flow_
                info["flow"] = {"steps": f.steps_, "best_step": f.best_step_, "learned": f.learned,
                                "gain_val": f.gaussian_val_ - f.best_val_,
                                "n_rows": f.n_train_ + f.n_val_, "dim": sc.dimension}
    return est, err, info


def score_all(est, err):
    """{name: {efficiency, spearman, rmse_trusted, rmse_doubted}} for every estimate."""
    out = {}
    for s in EP.compare(est, np.asarray(err, float), np.zeros(len(err))):
        out[s.name] = {"efficiency": s.efficiency, "spearman": s.spearman,
                       "rmse_trusted": s.rmse_trusted, "rmse_doubted": s.rmse_doubted,
                       "constant": bool(s.constant)}
    return out


# --------------------------------------------------------------------------- #
# The COMPAS stages
# --------------------------------------------------------------------------- #

def _gap(set_key):
    return np.asarray(RC.jload(RC.results_path(set_key, "prepared"))["gap"], float)


def _joint_block(set_key, rows):
    """The joint kernel of the stored group kernels on `rows`, one group read at a time."""
    rows = np.asarray(rows, int)
    out = None
    for g, a in ALPHAS[set_key].items():
        arr = np.load(RC.kernel_path(set_key, g, a))
        part = np.asarray(arr[np.ix_(rows, rows)], dtype=np.float64)
        del arr
        out = part if out is None else out + part
    return out


def stage_sweep(set_key, seeds, sizes=SIZES, results=RESULTS):
    os.makedirs(results, exist_ok=True)
    y_all = _gap(set_key)
    N = len(y_all)
    for seed in seeds:
        path = os.path.join(results, f"sweep_{set_key}_{seed}.json")
        done = json.load(open(path)) if os.path.exists(path) else {"set": set_key, "seed": seed,
                                                                      "records": []}
        have = {r["n_train"] for r in done["records"]}
        todo = [n for n in sizes if n not in have]
        if not todo:
            print(f"{set_key} seed {seed}: already done", flush=True)
            continue
        rng = np.random.RandomState(seed)
        perm = rng.permutation(N)
        te = perm[:N_TEST]
        pool = perm[N_TEST:]
        rows = np.concatenate([te, pool[:max(sizes)]])
        t0 = time.time()
        K_u = _joint_block(set_key, rows)
        print(f"{set_key} seed {seed}: kernel of {len(rows)} molecules in {time.time() - t0:.0f} s",
              flush=True)
        y_u = y_all[rows]
        d_u = np.diag(K_u).copy()
        for n in todo:
            t1 = time.time()
            tr = np.arange(N_TEST, N_TEST + n)
            tes = np.arange(N_TEST)
            est, err, info = estimates(K_u[np.ix_(tr, tr)], K_u[np.ix_(tes, tr)], d_u[tes],
                                       y_u[tr], y_u[tes], seed)
            rec = {"n_train": int(n), "n_test": int(N_TEST), "scores": score_all(est, err),
                   "seconds": round(time.time() - t1, 1), **info}
            done["records"].append(rec)
            json.dump(done, open(path, "w"), indent=1)
            sc = rec["scores"]
            print(f"  n {n:5d}: rmse {info['rmse']:.3f}  efficiency GP {sc[GP]['efficiency']:+.3f}  "
                  f"flow {sc[FLOW]['efficiency']:+.3f}  Gaussian {sc[NULL]['efficiency']:+.3f}  "
                  f"({rec['seconds']:.0f} s)", flush=True)


def stage_size(sets=SETS, results=RESULTS):
    os.makedirs(results, exist_ok=True)
    for set_key in sets:
        path = os.path.join(results, f"size_{set_key}.json")
        if os.path.exists(path):
            print(f"{set_key}: already done", flush=True)
            continue
        splits = RC.jload(RC.results_path(set_key, "splits"))
        y_all = _gap(set_key)
        out = {"set": set_key, "records": []}
        for name, sp in splits.items():
            if sp["kind"] != "size":
                continue
            tr_all, te_all = np.asarray(sp["train"], int), np.asarray(sp["test"], int)
            rng = np.random.RandomState(0)
            te = np.sort(rng.choice(te_all, min(SIZE_TEST_MAX, len(te_all)), replace=False))
            tr = np.sort(tr_all[:3200]) if len(tr_all) > 3200 else tr_all
            rows = np.concatenate([tr, te])
            K_u = _joint_block(set_key, rows)
            d_u = np.diag(K_u).copy()
            a, b = np.arange(len(tr)), np.arange(len(tr), len(rows))
            reps = []
            for seed in range(FLOW_SEEDS):
                est, err, info = estimates(K_u[np.ix_(a, a)], K_u[np.ix_(b, a)], d_u[b],
                                           y_all[tr], y_all[te], seed)
                reps.append({"seed": seed, "scores": score_all(est, err), **info})
            out["records"].append({"split": name, "test_rings": sp.get("test_rings"),
                                   "n_train": int(len(tr)), "n_test": int(len(te)), "repeats": reps})
            print(f"{set_key} {name}: n_train {len(tr)}, n_test {len(te)}, rmse "
                  f"{np.mean([r['rmse'] for r in reps]):.3f}", flush=True)
        json.dump(out, open(path, "w"), indent=1)


def stage_sutherland(sets=SUTHERLAND, repeats=5, results=RESULTS):
    import run_errorpred as RE
    from cmfqsar.dataio import load_dataset
    from cmfqsar.fields import AtomTable, FieldSet, build_fields

    os.makedirs(results, exist_ok=True)
    for name in sets:
        path = os.path.join(results, f"sutherland_{name}.json")
        if os.path.exists(path):
            print(f"{name}: already done", flush=True)
            continue
        ds = load_dataset(os.path.join(RE.DATA, f"{name}.sdf"))
        y = np.asarray(ds.activity, float)
        keep = np.isfinite(y)
        mols = [m for m, k in zip(ds.mols, keep) if k]
        names = [n for n, k in zip(ds.names, keep) if k]
        y = y[keep]
        n = len(y)
        fs = FieldSet.create(physchem=RE.FIELDS, alpha=1.0, charge_model="file")
        mf = [build_fields(m, fs, nm) for m, nm in zip(mols, names)]
        table = AtomTable.from_molecules(mf)
        cache = RE._kernels(table)
        rows = []
        for rep in range(repeats):
            rng = np.random.RandomState(rep)
            order = rng.permutation(n)
            n_te = max(5, int(round(0.3 * n)))
            te, tr = np.sort(order[:n_te]), np.sort(order[n_te:])
            alpha, lam = RE._choose(cache, y[tr], tr)
            model = RE._model(alpha)
            model.params["lam"] = lam
            train = AtomTable.from_molecules([mf[i] for i in tr])
            Kf, sd = cache[alpha]
            model.set_training_kernels(train, Kf[:, tr][:, :, tr], None if sd is None else sd[:, tr])
            model.fit(train, y[tr], cv_folds=10, cv_seed=rep, reuse_kernels=True)
            test = AtomTable.from_molecules([mf[i] for i in te])
            K_tr = np.asarray(model.training_kernel(model.train), float)
            K_te = np.asarray(model.test_kernel(test), float)
            d_te = np.asarray(model.joint_self(test), float)
            est, err, info = estimates(K_tr, K_te, d_te, y[tr], y[te], rep, lam=lam)
            check = EP.estimates_for(model, test).get(GP)
            same = (float(np.corrcoef(check, est[GP])[0, 1]) if check is not None
                    and np.std(check) > 0 and np.std(est[GP]) > 0 else None)
            rows.append({"repeat": rep, "scores": score_all(est, err), "gp_agreement": same, **info})
            print(f"{name} repeat {rep}: n_train {len(tr)}, GP variance agrees with E5 at {same}; "
                  f"flow {rows[-1]['scores'][FLOW]['efficiency']:+.3f}", flush=True)
        json.dump({"set": name, "n": int(n), "records": rows}, open(path, "w"), indent=1)


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #

def _boot(diff, draws=5000, seed=0):
    d = np.asarray(diff, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(draws)])
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _eff(rec, name):
    v = rec["scores"].get(name, {}).get("efficiency")
    return float("nan") if v is None else float(v)


def load_sweep(set_key, results=RESULTS):
    """{size: [record, ...]} over the repeats, ordered by seed."""
    by = {}
    for f in sorted(glob.glob(os.path.join(results, f"sweep_{set_key}_*.json"))):
        d = json.load(open(f))
        for r in d["records"]:
            by.setdefault(r["n_train"], []).append((d["seed"], r))
    return {n: [r for _s, r in sorted(v, key=lambda t: t[0])] for n, v in sorted(by.items())}


def sweep_summary(set_key, results=RESULTS):
    """Per size: the mean efficiencies and the paired differences with their intervals."""
    out = []
    for n, recs in load_sweep(set_key, results).items():
        eff = {k: np.array([_eff(r, k) for r in recs]) for k in recs[0]["scores"]}
        oc = {lab: float(np.nanmean(eff[lab])) for lab in ONECLASS.values() if lab in eff}
        best = max(oc, key=oc.get)
        row = {"n_train": n, "repeats": len(recs), "best_oneclass": best,
               "rmse": float(np.mean([r["rmse"] for r in recs])),
               "mean": {k: float(np.nanmean(v)) for k, v in eff.items()},
               "vs_gp": _boot(eff[FLOW] - eff[GP]), "vs_oneclass": _boot(eff[FLOW] - eff[best]),
               "vs_null": _boot(eff[FLOW] - eff[NULL]), "null_vs_gp": _boot(eff[NULL] - eff[GP]),
               "null_vs_oneclass": _boot(eff[NULL] - eff[best])}
        row["passes"] = bool(row["vs_gp"][1] > 0 and row["vs_oneclass"][1] > 0)
        row["null_passes"] = bool(row["null_vs_gp"][1] > 0 and row["null_vs_oneclass"][1] > 0)
        learned = [r["flow"]["learned"] for r in recs if "flow" in r]
        row["learned"] = float(np.mean(learned)) if learned else float("nan")
        row["gain_val"] = float(np.mean([r["flow"]["gain_val"] for r in recs if "flow" in r]))
        out.append(row)
    return out


def threshold(rows, key="passes"):
    """The smallest size from which the flow passes at that size and every larger one, or None."""
    n_star = None
    for row in sorted(rows, key=lambda r: -r["n_train"]):
        if row[key]:
            n_star = row["n_train"]
        else:
            break
    return n_star


def _iv(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def report(results=RESULTS):
    lines = ["# A flow on the landmark features as the density of a series (ND12)", ""]
    found = {}
    summaries = {s: sweep_summary(s, results) for s in SETS}
    if not any(summaries.values()):
        return "No flow results yet; run `python benchmarks/run_fieldflow.py --stage sweep`.\n"
    reps = max((r["repeats"] for rows in summaries.values() for r in rows), default=0)
    lines += [f"Risk-coverage efficiency of each estimate of the error of the ridge model "
              f"(1: the ordering the errors give; 0: no better than ignoring the estimate), on 1,000 "
              f"held-out molecules, mean over {reps} repeats. Each repeat draws its own test "
              f"molecules and nested training sets. \"Best one-class\" is, at each size, the "
              f"one-class score with the highest mean efficiency.", ""]
    for s in SETS:
        rows = summaries[s]
        if not rows:
            continue
        lab = {"1D": "COMPAS-1D", "2D": "COMPAS-2D", "3D": "COMPAS-3D"}[s]
        lines += [f"## {lab}", "",
                  "| training molecules | test RMSE (eV) | GP variance | best one-class (which) | "
                  "Gaussian, 8 axes | flow | flow, 4 axes | flow, 16 axes | flow, no distance | "
                  "random |", "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            m = r["mean"]
            lines.append(f"| {r['n_train']} | {r['rmse']:.3f} | {m[GP]:+.3f} | "
                         f"{m[r['best_oneclass']]:+.3f} ({r['best_oneclass']}) | {m[NULL]:+.3f} | "
                         f"{m[FLOW]:+.3f} | {m.get('flow, 4 axes', float('nan')):+.3f} | "
                         f"{m.get('flow, 16 axes', float('nan')):+.3f} | "
                         f"{m.get('flow, no distance', float('nan')):+.3f} | {m[RANDOM]:+.3f} |")
        lines += ["", "Paired difference in efficiency over the repeats, with the 95 % bootstrap "
                  "interval. The flow passes at a size when both of its first two differences lie "
                  "above zero.", "",
                  "| training molecules | flow minus GP variance | flow minus best one-class | "
                  "flow passes | flow minus Gaussian | share of fits where the flow beat the "
                  "Gaussian on its held-out tenth |", "|---:|---|---|:---:|---|---:|"]
        for r in rows:
            lines.append(f"| {r['n_train']} | {_iv(r['vs_gp'])} | {_iv(r['vs_oneclass'])} | "
                         f"{'yes' if r['passes'] else 'no'} | {_iv(r['vs_null'])} | "
                         f"{r['learned']:.0%} |")
        found[s] = threshold(rows)
        lines += [""]
    lines += ["## The gate", ""]
    have = {s: n for s, n in found.items() if n is not None}
    for s in SETS:
        if s in found:
            lines.append(f"* {s}: " + (f"the flow passes from {found[s]} training molecules."
                                     if found[s] else "the flow passes at no size from which it keeps passing."))
    if len(have) >= 2:
        lines += ["", f"**The gate is met.** The flow passes on {len(have)} of {len(found)} sets. "
                  f"The number recorded is {max(have.values())} training molecules: below it the flow "
                  "is not used."]
    else:
        lines += ["", f"**The gate is not met.** The flow passes from some size on {len(have)} of "
                  f"{len(found)} sets; the gate needs two of the three."]
    null_found = {s: threshold(summaries[s], "null_passes") for s in summaries if summaries[s]}
    lines += ["", "The same test for the Gaussian density on the same coordinates: "
              + ", ".join(f"{s} " + (f"from {n}" if n else "never") for s, n in null_found.items())
              + ". Where the Gaussian passes as the flow does, the density helps and the flow adds "
              "nothing to it; the column \"flow minus Gaussian\" is the direct comparison.", ""]
    lines += _size_text(results) + _sutherland_text(results)
    text = "\n".join(lines) + "\n"
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def _size_text(results):
    lines = []
    for s in SETS:
        p = os.path.join(results, f"size_{s}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        if not lines:
            lines += ["## Trained on small molecules, tested on larger ones", "",
                      "Mean efficiency over three flow seeds; not part of the gate.", "",
                      "| set | test rings | training molecules | test RMSE (eV) | GP variance | best "
                      "one-class | Gaussian, 8 axes | flow |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in d["records"]:
            reps = r["repeats"]
            m = {k: float(np.nanmean([_eff(x, k) for x in reps])) for k in reps[0]["scores"]}
            best = max(ONECLASS.values(), key=lambda k: m[k])
            lines.append(f"| {s} | {r['test_rings']} | {r['n_train']} | "
                         f"{np.mean([x['rmse'] for x in reps]):.3f} | {m[GP]:+.3f} | "
                         f"{m[best]:+.3f} ({best}) | {m[NULL]:+.3f} | {m[FLOW]:+.3f} |")
    return lines + [""] if lines else []


def _sutherland_text(results):
    files = sorted(glob.glob(os.path.join(results, "sutherland_*.json")))
    if not files:
        return []
    lines = ["## The eight Sutherland series (small training sets)", "",
             "Five random 70/30 splits per series, the protocol of the error-estimate benchmark. "
             "Not part of the gate; a flow is not expected to work on so few molecules.", "",
             "| series | molecules | GP variance | best one-class | Gaussian, 8 axes | flow |",
             "|---|---:|---:|---:|---:|---:|"]
    per = {k: [] for k in (GP, "best", NULL, FLOW)}
    for f in files:
        d = json.load(open(f))
        m = {k: float(np.nanmean([_eff(x, k) for x in d["records"]]))
             for k in d["records"][0]["scores"]}
        best = max(ONECLASS.values(), key=lambda k: m[k])
        per[GP].append(m[GP]); per["best"].append(m[best]); per[NULL].append(m[NULL])
        per[FLOW].append(m[FLOW])
        lines.append(f"| {d['set']} | {d['n']} | {m[GP]:+.3f} | {m[best]:+.3f} ({best}) | "
                     f"{m[NULL]:+.3f} | {m[FLOW]:+.3f} |")
    lines.append("| **mean** |  | " + " | ".join(f"**{float(np.mean(per[k])):+.3f}**"
                                                 for k in (GP, "best", NULL, FLOW)) + " |")
    return lines + [""]


def write_table(results=RESULTS):
    return report(results)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("sweep", "size", "sutherland"))
    ap.add_argument("--set", default="1D", choices=SETS)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(range(REPEATS)))
    ap.add_argument("--sizes", nargs="*", type=int, default=list(SIZES))
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        print(report())
        return
    if a.stage == "sweep":
        stage_sweep(a.set, a.seeds, tuple(a.sizes))
    elif a.stage == "size":
        stage_size()
    elif a.stage == "sutherland":
        stage_sutherland()
    else:
        ap.error("give --stage or --report")


if __name__ == "__main__":
    main()
