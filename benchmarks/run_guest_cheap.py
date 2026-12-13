#!/usr/bin/env python
"""
What does a model of cyclodextrin guests add to size and a few descriptors? (plan items SC6, SC7)

`run_guest_atoms.py` and `run_guest_design.py` show what the rotation-invariant model of a guest
table can say: where on a guest binding is gained, and which new group is worth making. Both
results were read against no cheap model. This script adds the cheap models and asks the same
questions again. Three stages.

**design** reads the stored leave-one-group-out ranking of 11 R groups of R-COOH (beta-
cyclodextrin) and ranks the same groups by the size of the acid and by two Crippen descriptors.
No model is fitted. With 10 measured groups the comparison is small, so an interval is given.

**heldout** asks the question on every guest. For each of three hosts, 10-fold cross-validation
is run twice: once with random folds, and once with folds made of whole clusters of similar guests
(Butina clustering of Morgan fingerprints), so that a test guest has no close relative in the
training part. The models are the training mean, a line in the number of heavy atoms, a ridge
regression on seven descriptors, the k nearest neighbours in the field kernel, a count kernel, and
the field kernel (the rotation-invariant autocorrelation). Everything a model chooses is chosen
inside the training part. A second test removes every guest that carries one group (hexyl,
cyclohexyl, adamantyl, carboxyl, ...) and predicts them, which is the situation of a new group.

**atoms** compares the split of a prediction over atoms (SC6) with a plain regression on the
presence of each group, for 6 groups on 3 hosts.

Usage
-----
    python benchmarks/run_guest_cheap.py                  # about 25 minutes
    python benchmarks/run_guest_cheap.py --design --atoms # a few seconds
    python benchmarks/run_guest_cheap.py --heldout --hosts gamma
    python benchmarks/run_guest_cheap.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import AllChem, Crippen, rdMolDescriptors  # noqa: E402
from rdkit.ML.Cluster import Butina  # noqa: E402

from cmfqsar.model import krr_fit  # noqa: E402

RDLogger.DisableLog("rdApp.*")

RESULTS = os.path.join(HERE, "results", "guest_cheap")
HOSTS = ("beta", "alpha", "gamma")
ARMS = ("mean", "size", "descriptors", "knn", "count", "field")
LAMS = 10.0 ** np.arange(-4.0, 1.01, 0.5)
RIDGES = (0.01, 0.1, 1.0, 10.0, 100.0)
KS = (1, 3, 5, 10, 20)
FOLDS = 10
REPEATS = 3
CLUSTER_CUT = 0.6                      # a Tanimoto distance; guests closer than this share a cluster
DESCRIPTORS = ("heavy atoms", "Crippen logP", "Crippen MR", "polar surface area", "rings",
               "donors", "acceptors")
#: a group is held out whole only if it is carried by few enough guests and by enough of them
MAX_SHARE = 0.35
MIN_GUESTS = 5


# --------------------------------------------------------------------------- #
# Descriptors, clusters, folds
# --------------------------------------------------------------------------- #

def descriptors(mols: Sequence[Chem.Mol]) -> np.ndarray:
    """Seven numbers per guest: size, lipophilicity, polarisability, polarity, rings, donors, acceptors."""
    rows = []
    for m in mols:
        m = Chem.RemoveHs(Chem.Mol(m))
        rows.append([m.GetNumHeavyAtoms(), Crippen.MolLogP(m), Crippen.MolMR(m),
                     rdMolDescriptors.CalcTPSA(m), rdMolDescriptors.CalcNumRings(m),
                     rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m)])
    return np.asarray(rows, float)


def clusters(mols: Sequence[Chem.Mol], cut: float = CLUSTER_CUT) -> np.ndarray:
    """A cluster number for every guest, by Butina clustering of Morgan fingerprints."""
    fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.RemoveHs(Chem.Mol(m)), 2, 2048)
           for m in mols]
    dist = []
    for i in range(1, len(fps)):
        dist.extend(1.0 - np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    labels = np.zeros(len(fps), int)
    for k, members in enumerate(Butina.ClusterData(dist, len(fps), cut, isDistData=True)):
        labels[list(members)] = k
    return labels


def random_folds(n: int, folds: int, seed: int) -> List[np.ndarray]:
    part = np.random.RandomState(seed).permutation(n) % min(folds, n)
    return [np.where(part == f)[0] for f in range(min(folds, n))]


def cluster_folds(labels: np.ndarray, folds: int, seed: int) -> List[np.ndarray]:
    """Test rows of every fold; a whole cluster is in one fold."""
    rs = np.random.RandomState(seed)
    order = np.unique(labels)
    rs.shuffle(order)
    where = {g: i % folds for i, g in enumerate(order)}
    part = np.array([where[g] for g in labels])
    return [np.where(part == f)[0] for f in range(folds)]


# --------------------------------------------------------------------------- #
# The models
# --------------------------------------------------------------------------- #

def ridge_predict(X: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray,
                  lams: Sequence[float] = RIDGES):
    """Ridge regression on standardised columns; the ridge is chosen by leave-one-out on the training part.

    Returns the predictions for `test` and the ridge chosen.
    """
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-9
    A, B = (X[train] - mu) / sd, (X[test] - mu) / sd
    ym = float(y[train].mean())
    r = y[train] - ym
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    best, best_err = float(lams[0]), np.inf
    for lam in lams:
        shrink = s ** 2 / (s ** 2 + lam)
        hat = (U * shrink) @ U.T
        resid = (r - hat @ r) / (1.0 - np.maximum(np.diag(hat), 0.0) - 1.0 / len(r))
        err = float(np.mean(resid ** 2))
        if err < best_err:
            best, best_err = float(lam), err
    w = Vt.T @ ((s / (s ** 2 + best)) * (U.T @ r))
    return B @ w + ym, best


def evidence_over_ridges(K: np.ndarray, y: np.ndarray, lams: Sequence[float]) -> np.ndarray:
    """The log evidence of `y` under the kernel `K` for every ridge, from one eigendecomposition.

    It is the value of `cmfqsar.evidence.log_evidence` (constant mean marginalised, amplitude
    profiled out), but a table of ridges costs one decomposition and not one Cholesky
    factorisation with seven solves for each ridge. That makes a 1,000-guest table affordable
    inside every fold.
    """
    y = np.asarray(y, float)
    n = len(y)
    s, U = np.linalg.eigh(0.5 * (K + K.T))
    s = np.maximum(s, 0.0)
    cy, c1 = U.T @ y, U.T @ np.ones(n)
    out = np.empty(len(lams))
    for i, lam in enumerate(lams):
        d = 1.0 / (s + float(lam))
        denom = float(np.sum(d * c1 * c1))
        if denom <= 0:
            out[i] = -np.inf
            continue
        mean = float(np.sum(d * c1 * cy)) / denom
        quad = float(np.sum(d * (cy - mean * c1) ** 2))
        if not np.isfinite(quad) or quad <= 0:
            out[i] = -np.inf
            continue
        dof = n - 1
        out[i] = (-0.5 * dof * (np.log(quad / dof) + 1.0) - 0.5 * float(np.sum(np.log(s + lam)))
                  - 0.5 * np.log(denom) - 0.5 * dof * np.log(2.0 * np.pi))
    return out


def krr_predict(K: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray,
                lams: Sequence[float] = LAMS):
    """Kernel ridge regression with the ridge of the highest evidence on the training part."""
    Ktr = K[np.ix_(train, train)]
    ev = evidence_over_ridges(Ktr, y[train], lams)
    best = float(lams[int(np.argmax(ev))])
    a, b = krr_fit(Ktr, y[train], best)
    return K[np.ix_(test, train)] @ a + b, best


def cosine(K: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.maximum(np.diag(K), 1e-300))
    return K / np.outer(d, d)


def knn_predict(C: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray,
                ks: Sequence[int] = KS):
    """The mean activity of the k most similar training guests; k is chosen by leave-one-out."""
    Ctr = C[np.ix_(train, train)].copy()
    np.fill_diagonal(Ctr, -np.inf)
    order = np.argsort(-Ctr, axis=1)
    ytr = y[train]
    best, best_err = ks[0], np.inf
    for k in ks:
        k = int(min(k, len(train) - 1))
        err = float(np.mean((ytr[order[:, :k]].mean(axis=1) - ytr) ** 2))
        if err < best_err:
            best, best_err = int(k), err
    near = np.argsort(-C[np.ix_(test, train)], axis=1)[:, :best]
    return ytr[near].mean(axis=1), best


def predict_arms(K, C, D, y, train, test):
    """Every arm's prediction for `test`, and what each one chose."""
    out, chose = {}, {}
    out["mean"] = np.full(len(test), float(y[train].mean()))
    out["size"], chose["size"] = ridge_predict(D[:, :1], y, train, test, lams=(1e-3,))
    out["descriptors"], chose["descriptors"] = ridge_predict(D, y, train, test)
    out["knn"], chose["knn"] = knn_predict(cosine(K), y, train, test)
    out["count"], chose["count"] = krr_predict(C, y, train, test)
    out["field"], chose["field"] = krr_predict(K, y, train, test)
    return out, chose


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def host_mols(host: str):
    """The guests of one host in the order of `run_kernel_layer.host_data`."""
    import run_cyclodextrin as CD
    from cmfqsar.dataio import load_dataset

    ds = load_dataset(os.path.join(CD.DATA, CD.HOSTS[host]))
    y = np.asarray(ds.activity, float)
    ok = np.isfinite(y)
    return [m for m, g in zip(ds.mols, ok) if g], y[ok]


GROUP_SMARTS = (
    ("hexyl", "CCCCCC"), ("cyclopentyl", "C1CCCC1"), ("cyclohexyl", "C1CCCCC1"),
    ("cyclohexylmethyl", "CC1CCCCC1"), ("adamantyl", "C12(CC3CC(C1)CC(C3)C2)"),
    ("carboxyl", "[CX3](=O)[OX2H1,OX1-]"), ("hydroxyl", "[OX2H1][CX4]"),
    ("amine", "[NX4+,NX3;H2,H1;!$(N-C=[O,N,S])]"), ("phenyl", "c1ccccc1"),
)


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def run_host(host: str, force: bool = False, results: str = RESULTS, max_guests: int = 0):
    os.makedirs(results, exist_ok=True)
    path = os.path.join(results, f"heldout_{host}.json")
    if os.path.exists(path) and not force:
        print(f"heldout {host}: already done")
        return json.load(open(path))
    import run_kernel_layer as KL

    t0 = time.time()
    K, C, y = KL.host_data(host, max_guests)
    mols, y2 = host_mols(host)
    if max_guests and len(mols) > max_guests:
        keep = np.linspace(0, len(mols) - 1, max_guests).astype(int)
        mols = [mols[i] for i in keep]
    assert len(mols) == len(y), "the guests of the kernel and of the descriptors differ"
    D = descriptors(mols)
    lab = clusters(mols)
    n = len(y)
    print(f"=== {host}: {n} guests in {len(np.unique(lab))} clusters", flush=True)
    out = {"host": host, "n": int(n), "clusters": int(len(np.unique(lab))),
           "labels": lab.tolist(), "modes": {}}
    for mode in ("random", "cluster"):
        sq = {a: np.zeros(n) for a in ARMS}
        chose = {a: [] for a in ARMS if a not in ("mean",)}
        for rep in range(REPEATS):
            folds = random_folds(n, FOLDS, rep) if mode == "random" \
                else cluster_folds(lab, FOLDS, rep)
            pred = {a: np.zeros(n) for a in ARMS}
            for te in folds:
                tr = np.setdiff1d(np.arange(n), te)
                p, c = predict_arms(K, C, D, y, tr, te)
                for a in ARMS:
                    pred[a][te] = p[a]
                for a, v in c.items():
                    chose[a].append(float(v))
            for a in ARMS:
                sq[a] += (y - pred[a]) ** 2 / REPEATS
        ss = float(np.sum((y - y.mean()) ** 2))
        out["modes"][mode] = {
            "q2": {a: 1.0 - float(sq[a].sum()) / ss for a in ARMS},
            "rmse": {a: float(np.sqrt(sq[a].mean())) for a in ARMS},
            "sq": {a: [round(float(v), 5) for v in sq[a]] for a in ARMS},
            "chose": {a: {str(v): int(sum(1 for x in c if x == v)) for v in sorted(set(c))}
                      for a, c in chose.items()}}
        print(f"  {mode:7s} q2 " + "  ".join(f"{a} {out['modes'][mode]['q2'][a]:+.3f}"
                                              for a in ARMS), flush=True)
    # a new group: every guest that carries it is the test set
    groups = []
    for name, smarts in GROUP_SMARTS:
        q = Chem.MolFromSmarts(smarts)
        hit = np.array([m.HasSubstructMatch(q) for m in mols])
        share = float(hit.mean())
        if hit.sum() < MIN_GUESTS or share > MAX_SHARE:
            continue
        te = np.where(hit)[0]
        tr = np.where(~hit)[0]
        p, _c = predict_arms(K, C, D, y, tr, te)
        groups.append({"group": name, "guests": int(len(te)), "share": share,
                       "mean_activity": float(y[te].mean()),
                       "rmse": {a: rmse(y[te], p[a]) for a in ARMS},
                       "bias": {a: float(np.mean(p[a] - y[te])) for a in ARMS},
                       "spearman": {a: spearman(p[a], y[te]) for a in ARMS}})
        print(f"  without {name:17s} {len(te):4d} guests  RMSE "
              + "  ".join(f"{a} {groups[-1]['rmse'][a]:.2f}" for a in ARMS), flush=True)
    out["group_out"] = groups
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(path, "w"))
    return out


# --------------------------------------------------------------------------- #
# The design ranking against size
# --------------------------------------------------------------------------- #

def run_design(force: bool = False, results: str = RESULTS, source: str = None):
    """Rank the 11 groups of the stored leave-one-group-out run by cheap descriptors."""
    os.makedirs(results, exist_ok=True)
    path = os.path.join(results, "design.json")
    if os.path.exists(path) and not force:
        print("design: already done")
        return json.load(open(path))
    import run_guest_design as GD

    src = source or os.path.join(GD.RESULTS, "beta.json")
    stored = json.load(open(src))
    rows = {r["group"]: r for r in stored["rows"]}
    lib = GD.candidates()
    groups = [c["name"] for c in lib]
    mol = {c["name"]: Chem.MolFromSmiles(c["molecule"]) for c in lib}
    score = {
        "model": {g: rows[g]["predicted"] for g in groups},
        "heavy atoms": {g: float(mol[g].GetNumHeavyAtoms()) for g in groups},
        "Crippen MR": {g: float(Crippen.MolMR(mol[g])) for g in groups},
        "Crippen logP": {g: float(Crippen.MolLogP(mol[g])) for g in groups},
    }
    measured = [g for g in groups if rows[g]["measured"] is not None]
    truth = [rows[g]["measured"] for g in measured]
    out = {"groups": groups, "measured": {g: rows[g]["measured"] for g in groups},
           "score": score, "rules": {}}
    rng = np.random.default_rng(0)
    for rule, sc in score.items():
        order = sorted(groups, key=lambda g: -sc[g])
        rho = spearman([sc[g] for g in measured], truth)
        out["rules"][rule] = {"spearman": rho, "rank_of": {g: order.index(g) + 1 for g in groups},
                              "order": order}
    for rule in score:
        if rule == "model":
            continue
        diffs = []
        for _ in range(4000):
            pick = rng.choice(len(measured), len(measured), replace=True)
            a = spearman([score["model"][measured[i]] for i in pick], [truth[i] for i in pick])
            b = spearman([score[rule][measured[i]] for i in pick], [truth[i] for i in pick])
            if np.isfinite(a) and np.isfinite(b):
                diffs.append(a - b)
        out["rules"][rule]["difference_from_model"] = {
            "mean": out["rules"]["model"]["spearman"] - out["rules"][rule]["spearman"],
            "low": float(np.percentile(diffs, 2.5)), "high": float(np.percentile(diffs, 97.5)),
            "resamples": len(diffs)}
    # pairs of measured groups of the same size: the model has to order them without help from size
    pairs = []
    size = score["heavy atoms"]
    for i, a in enumerate(measured):
        for b in measured[i + 1:]:
            if size[a] == size[b] and rows[a]["measured"] != rows[b]["measured"]:
                hi, lo = (a, b) if rows[a]["measured"] > rows[b]["measured"] else (b, a)
                pairs.append({"higher": hi, "lower": lo,
                              **{rule: bool(score[rule][hi] > score[rule][lo])
                                 for rule in ("model", "Crippen MR", "Crippen logP")}})
    out["same_size_pairs"] = pairs
    json.dump(out, open(path, "w"), indent=1)
    return out


# --------------------------------------------------------------------------- #
# The atom split against a plain group regression
# --------------------------------------------------------------------------- #

def run_atoms(force: bool = False, results: str = RESULTS, source: str = None):
    os.makedirs(results, exist_ok=True)
    path = os.path.join(results, "atoms.json")
    if os.path.exists(path) and not force:
        print("atoms: already done")
        return json.load(open(path))
    import run_guest_atoms as GA

    src = source or GA.RESULTS
    rows = []
    for host in HOSTS:
        mols, y = host_mols(host)
        stored = json.load(open(os.path.join(src, f"{host}.json")))["groups"]
        X = []
        for name, smarts, _kind in GA.GROUPS:
            q = Chem.MolFromSmarts(smarts)
            X.append([m.HasSubstructMatch(q) for m in mols])
        X = np.asarray(X, float).T
        size = np.array([Chem.RemoveHs(Chem.Mol(m)).GetNumHeavyAtoms() for m in mols], float)
        A = np.column_stack([X, size, np.ones(len(y))])
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        for j, (name, _smarts, kind) in enumerate(GA.GROUPS):
            hit = X[:, j] > 0
            diff = float(y[hit].mean() - y[~hit].mean()) if hit.any() and (~hit).any() else None
            rows.append({"host": host, "group": name, "kind": kind, "guests": int(hit.sum()),
                         "split": stored[name]["difference_mean"],
                         "mean_difference": diff, "coefficient": float(coef[j])})
    split = np.array([r["split"] for r in rows])
    out = {"rows": rows}
    for key in ("mean_difference", "coefficient"):
        v = np.array([r[key] for r in rows], float)
        out[key] = {"sign_agree": int(np.sum(np.sign(split) == np.sign(v))), "of": len(rows),
                    "spearman": spearman(split, v)}
    json.dump(out, open(path, "w"), indent=1)
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def load(results: str = RESULTS):
    def get(name):
        p = os.path.join(results, name)
        return json.load(open(p)) if os.path.exists(p) else None
    return {"design": get("design.json"), "atoms": get("atoms.json"),
            "heldout": [d for d in (get(f"heldout_{h}.json") for h in HOSTS) if d]}


def cluster_bootstrap(d: dict, mode: str, a: str, b: str, boots: int = 2000, seed: int = 0):
    """Mean squared error of arm a minus arm b, resampling clusters of guests."""
    lab = np.asarray(d["labels"])
    diff = np.asarray(d["modes"][mode]["sq"][a]) - np.asarray(d["modes"][mode]["sq"][b])
    ids = np.unique(lab)
    per = np.array([diff[lab == g].sum() for g in ids])
    cnt = np.array([(lab == g).sum() for g in ids], float)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(boots):
        pick = rng.integers(0, len(ids), len(ids))
        bs.append(per[pick].sum() / cnt[pick].sum())
    return float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def report(results: str = RESULTS, write: bool = True) -> str:
    data = load(results)
    lines = ["# What a model of guests adds to size and a few descriptors", ""]
    des = data["design"]
    if des:
        lines += ["## Which group to make next: the stored ranking against size", "",
                  "Eleven R groups of R-COOH on beta-cyclodextrin; the model never saw the group "
                  "(`run_guest_design.py`). The other rules need no model. The Spearman "
                  "correlation is taken over the groups whose acid is a measured guest.", "",
                  "| rule | Spearman with the measured values | rank of adamantyl | "
                  "rank of cyclohexylmethyl | model minus the rule (95 % interval) |",
                  "|---|---:|---:|---:|---:|"]
        for rule, r in des["rules"].items():
            diff = r.get("difference_from_model")
            cell = "--" if diff is None else \
                f"{diff['mean']:+.3f} [{diff['low']:+.3f}, {diff['high']:+.3f}]"
            lines.append(f"| {rule} | {r['spearman']:+.3f} | {r['rank_of']['adamantyl']} | "
                         f"{r['rank_of']['cyclohexylmethyl']} | {cell} |")
        pairs = des["same_size_pairs"]
        lines += ["", f"The model orders {sum(p['model'] for p in pairs)} of {len(pairs)} pairs of "
                      "measured groups of the same size correctly; Crippen MR orders "
                      f"{sum(p['Crippen MR'] for p in pairs)} and Crippen logP "
                      f"{sum(p['Crippen logP'] for p in pairs)}.", ""]
    held = data["heldout"]
    if held:
        for mode, title in (("random", "random folds"), ("cluster", "folds of whole clusters of guests")):
            lines += [f"## Cross-validation with {title}: q2", "",
                      "| host | guests | " + " | ".join(ARMS) + " |",
                      "|---|---:|" + "---:|" * len(ARMS)]
            for d in held:
                q = d["modes"][mode]["q2"]
                lines.append(f"| {d['host']} | {d['n']} | " + " | ".join(f"{q[a]:+.3f}" for a in ARMS)
                             + " |")
            lines.append("")
        lines += ["## Field kernel minus a cheap model, whole clusters held out", "",
                  "Mean squared error difference (negative: the field kernel is better) with a "
                  "95 % interval from 2000 resamples of the clusters.", "",
                  "| host | field minus descriptors | field minus size | field minus knn | "
                  "field minus count kernel |", "|---|---:|---:|---:|---:|"]
        for d in held:
            cells = []
            for ref in ("descriptors", "size", "knn", "count"):
                m, lo, hi = cluster_bootstrap(d, "cluster", "field", ref)
                cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            lines.append(f"| {d['host']} | " + " | ".join(cells) + " |")
        lines += ["", "## A new group: every guest that carries it is held out", "",
                  "| host | group | guests | " + " | ".join(f"RMSE {a}" for a in ARMS) + " |",
                  "|---|---|---:|" + "---:|" * len(ARMS)]
        for d in held:
            for g in d["group_out"]:
                lines.append(f"| {d['host']} | {g['group']} | {g['guests']} | "
                             + " | ".join(f"{g['rmse'][a]:.2f}" for a in ARMS) + " |")
        lines.append("")
    at = data["atoms"]
    if at:
        lines += ["## The split of a prediction over atoms against a plain group regression", "",
                  "Six groups on three hosts. The split is the mean share per heavy atom inside "
                  "the group minus outside it (`run_guest_atoms.py`). The plain regression has the "
                  "presence of the six groups and the heavy-atom count.", "",
                  "| reference | pairs with the same sign | Spearman with the split |",
                  "|---|---:|---:|"]
        for key, name in (("mean_difference", "difference of the mean activities, with and without the group"),
                          ("coefficient", "coefficient of the group in the regression")):
            lines.append(f"| {name} | {at[key]['sign_agree']} of {at[key]['of']} | "
                         f"{at[key]['spearman']:+.3f} |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    if write:
        os.makedirs(results, exist_ok=True)
        with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
            fh.write(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", action="store_true")
    ap.add_argument("--atoms", action="store_true")
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--hosts", nargs="*", default=list(HOSTS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        print(report())
        return
    every = not (a.design or a.atoms or a.heldout)
    if a.design or every:
        run_design(force=a.force)
    if a.atoms or every:
        run_atoms(force=a.force)
    if a.heldout or every:
        for h in a.hosts:
            run_host(h, force=a.force)
    print()
    print(report())


if __name__ == "__main__":
    main()
