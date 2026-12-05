#!/usr/bin/env python
"""
Energies of metal clusters from the Quantum Cluster Database: the open-boundary field
descriptors of items NT1 to NT6 on a set of DFT energies (plan item NT12, first set).

Item NT2 measured the periodic autocorrelation of particles on energies from a model potential
(EMT) of shapes that ASE builds. This item uses energies from one DFT method (VASP, PBE) of
clusters that were relaxed and searched for the lowest energy (`examples/cluster_energies`, made
by `prepare_clusters.py` from the Quantum Cluster Database, CC BY 4.0). Each metal has many
clusters of each size, so the set asks two questions.

* **Energy per atom** (target 1): how does the energy of the lowest and of other clusters of a
  metal change with size?
* **Energy above the lowest cluster of the same metal and size** (target 2, in eV): which of the
  clusters of one size is the stable one? This is the question of a search for the global
  minimum, and size alone cannot answer it.

The set
-------
Six metals (Cu, Ag, Au, Ni, Pd, Pt), sizes 3 to 55 atoms, 318 systems (a metal at a size). In
every system the lowest cluster and up to nine others drawn at random (seed 0): 2,963 clusters.

The folds
---------
The same atomic arrangement appears at the same size in several metals (the database itself lists
the similar structures of other elements), and the clusters of one system are alike. A random
split would put a near-copy of every test cluster into the training set. The folds therefore hold
out whole sizes: all the clusters of a size, of every metal, go to one block. Five folds,
repeated three times with new random assignments of the sizes. The intervals below resample
whole sizes, too, because the clusters of one size are not independent.

The descriptions
----------------
* **metal only** -- the metal, and nothing else: the mean of the training clusters of the same
  metal. It is the reference that uses no geometry.
* **size regression** -- a linear regression on n^(-1/3) (n is the number of atoms; n^(-1/3) is
  proportional to the share of atoms at the surface of a compact cluster), with its own intercept
  and slope for each metal, as a kernel.
* **counts** -- a Gaussian kernel on standardised numbers: n^(-1/3), the mean number of
  neighbours of an atom, the share of the atoms with each number of neighbours (those present in
  at least 25 clusters), the mean nearest-neighbour distance relative to the bulk, the radius of
  gyration, the asphericity (zero for a sphere), and the metal. This is what a study of cluster
  energies starts with, and the reference that a field description must add to.
* **periodic fields** -- the periodic autocorrelation of the inorganic field set with open
  boundaries (cutoff 10 A), at three window widths (0.25, 0.5 and 1 A).
* **periodic fields with metal** -- the fields kernel averaged with a kernel that is one for two
  clusters of the same metal and zero otherwise, so that the fields can use the metal.
* **counts with periodic fields** -- the average of the two kernels.

Each model chooses the kernel width and the ridge by the evidence on its training block (the
choice of item NT10); a combination takes every pair of widths as one candidate.

The gate, fixed before the first run
------------------------------------
The question is whether a description from the atoms adds to the counts for the energy above the
lowest cluster (target 2), for sizes that were not in the training block. One difference of
cross-validated q² (counts with periodic fields, minus counts), with a 95 % interval from a
bootstrap over sizes. It is answered in one of three ways: **helps** where the interval lies
wholly above zero; **does not help** where it lies wholly inside plus or minus 0.02; **not
decided** otherwise. The item is met where it helps. If it does not, the result is reported as it
is and the fields stay a research tool for cluster energies.

Reported but not part of the gate: every description alone, both targets, the fields against the
counts, the fraction of systems in which the model's lowest cluster is the true lowest (chance:
the mean of 1 / number of clusters in a system), and the mean rank correlation between the
predicted and the true energies inside a system.

Usage
-----
    python benchmarks/run_clusters.py            # the kernels, the folds and the table
    python benchmarks/run_clusters.py --report   # rebuild the table from the stored result
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar import periodic  # noqa: E402
from cmfqsar.invariant import autocorrelation_kernel, channel_scale  # noqa: E402

import prepare_clusters as PC  # noqa: E402
import run_gridfields as RG  # noqa: E402
import run_mofuptake as RM  # noqa: E402

RESULTS = os.path.join(HERE, "results", "clusters")
BOOT = 2000
MARGIN = 0.02
MIN_PRESENT = 25
TARGETS = ("energy per atom", "energy above the lowest cluster")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load():
    """Table rows, cached counts and rows, in the order of the cache."""
    table = {r["cluster_id"]: r for r in PC.read_table()}
    with open(PC.META, encoding="utf-8") as fh:
        meta = json.load(fh)
    z = np.load(PC.FEATURES)
    ids = [str(i) for i in z["ids"]]
    rows = {s: z[f"rows_{s:g}"] for s in PC.SIGMAS}
    missing = [c["id"] for c in meta["clusters"] if "error" in c]
    if missing:
        raise SystemExit(f"{len(missing)} clusters have no rows, for example {missing[:3]}")
    rec = [table[i] for i in ids]
    el = np.array([r["element"] for r in rec])
    n = np.array([int(r["n_atoms"]) for r in rec])
    e = np.array([float(r["energy_dft"]) for r in rec])
    rel = np.array([float(r["energy_relative"]) for r in rec])
    system = np.array([f"{a}/{b}" for a, b in zip(el, n)])
    return ids, meta["clusters"], rows, el, n, e, rel, system


# --------------------------------------------------------------------------- #
# Descriptions
# --------------------------------------------------------------------------- #

def count_columns(meta: Sequence[dict], el: np.ndarray, n: np.ndarray) -> np.ndarray:
    """The numbers of the counts description, one row per cluster."""
    S, keys = RM.shares([{k: v for k, v in m["counts"]["coordination"].items()} for m in meta],
                        minimum=MIN_PRESENT)
    c = [m["counts"] for m in meta]
    metals = sorted(set(el))
    onehot = np.array([[1.0 if x == m else 0.0 for m in metals] for x in el])
    base = np.array([[n_i ** (-1.0 / 3.0), ci["mean_coordination"], ci["bond_ratio"],
                      ci["gyration_ratio"], ci["asphericity"]] for n_i, ci in zip(n, c)])
    return np.hstack([base, S, onehot])


def metal_kernel(el: np.ndarray) -> np.ndarray:
    """One for two clusters of the same metal, zero otherwise."""
    return (el[:, None] == el[None, :]).astype(float)


def size_kernel(el: np.ndarray, n: np.ndarray) -> np.ndarray:
    """A linear regression on n^(-1/3) with an intercept and a slope for each metal, as a
    kernel: 1 + x_i x_j for two clusters of the same metal, 0 otherwise."""
    x = n.astype(float) ** (-1.0 / 3.0)
    x = x - x.mean()
    return metal_kernel(el) * (1.0 + np.outer(x, x))


def field_kernels(rows: Dict[float, np.ndarray], n_fields: int) -> np.ndarray:
    """The autocorrelation kernel at every window width, for open clusters (no background)."""
    out = []
    for s, F in rows.items():
        spec = periodic.PeriodicSpec(r_max=PC.R_MAX, step=s, sigma=s, taper=PC.TAPER,
                                     background=False)
        blocks = periodic.periodic_block_sizes(spec, n_fields)
        sc = channel_scale(F, spec.n_bins, blocks=blocks)
        out.append(autocorrelation_kernel(F, scale=sc, n_bins=spec.n_bins, blocks=blocks))
    return np.stack(out)


# --------------------------------------------------------------------------- #
# Measures of an isomer ranking
# --------------------------------------------------------------------------- #

def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):                         # ties share the mean rank
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def ranking(y: np.ndarray, p: np.ndarray, system: np.ndarray) -> Dict[str, float]:
    """For the systems with at least four clusters: the mean Spearman correlation between the
    predicted and the true values. For the systems with at least two: the share whose predicted
    lowest cluster is the true lowest (chance: the mean of 1 / size of the system). Clusters whose
    predictions are equal to 1e-9 share the first place, so a model that cannot tell the clusters
    of a system apart scores the chance level and not more."""
    rho, hit, chance = [], [], []
    for s in np.unique(system):
        i = np.flatnonzero(system == s)
        if len(i) < 2:
            continue
        tied = np.flatnonzero(p[i] <= p[i].min() + 1e-9)
        hit.append(float(np.argmin(y[i]) in tied) / len(tied))
        chance.append(1.0 / len(i))
        if len(i) >= 4 and np.ptp(p[i]) > 1e-9:
            a, b = _ranks(y[i]), _ranks(p[i])
            rho.append(float(np.corrcoef(a, b)[0, 1]))
    return {"spearman": float(np.mean(rho)) if rho else float("nan"), "lowest_found": float(np.mean(hit)),
            "lowest_chance": float(np.mean(chance)), "systems": len(hit)}


def grouped_difference(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, groups: np.ndarray,
                       seed: int = 0) -> Dict[str, float]:
    """q² of a minus q² of b, with a 95 % interval from resampling whole groups."""
    names, inv = np.unique(groups, return_inverse=True)
    k = len(names)
    cnt = np.bincount(inv, minlength=k).astype(float)
    sy = np.bincount(inv, weights=y, minlength=k)
    syy = np.bincount(inv, weights=y * y, minlength=k)
    ea = np.bincount(inv, weights=(pa - y) ** 2, minlength=k)
    eb = np.bincount(inv, weights=(pb - y) ** 2, minlength=k)

    def q2(idx):
        n = cnt[idx].sum()
        sst = syy[idx].sum() - sy[idx].sum() ** 2 / n
        return (1.0 - ea[idx].sum() / sst) - (1.0 - eb[idx].sum() / sst)

    rng = np.random.RandomState(seed)
    d = np.array([q2(rng.randint(0, k, k)) for _ in range(BOOT)])
    return {"mean": float(q2(np.arange(k))), "lo": float(np.percentile(d, 2.5)),
            "hi": float(np.percentile(d, 97.5))}


def answer(row: dict, margin: float = MARGIN) -> str:
    """helps, does not help, is worse or not decided, from the interval of a difference of q².

    The gate uses the first, second and fourth answers as written before the first run; "is
    worse" (the interval wholly below minus the margin) was added after it, to name the clear
    losses of the comparisons that are not part of the gate. It cannot change the gate.
    """
    if row["lo"] > 0:
        return "helps"
    if row["lo"] > -margin and row["hi"] < margin:
        return "does not help"
    if row["hi"] < -margin:
        return "is worse"
    return "not decided"


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #

def run() -> Dict[str, object]:
    t0 = time.time()
    ids, meta, rows, el, n, e, rel, system = load()
    log(f"{len(ids)} clusters, {len(set(system))} systems, {len(set(n))} sizes")
    X = count_columns(meta, el, n)
    inorg = periodic.inorganic_fieldset(elements=[], physchem=periodic.INORGANIC_FIELDS,
                                        charge_model="electronegativity", alpha=1.0)
    F = field_kernels(rows, len(inorg.specs))
    C = RM.gaussian_kernels(X)
    M = metal_kernel(el)
    K = {"metal only": M[None],
         "size regression": size_kernel(el, n)[None],
         "counts": C,
         "periodic fields": F,
         "periodic fields with metal": np.stack([0.5 * (f + M) for f in F]),
         "counts with periodic fields": RM.pair_sums(C, F)}
    wl = [f"width {w:g}" for w in RM.WIDTHS]
    sg = [f"window {s:g} A" for s in PC.SIGMAS]
    labels = {"metal only": ["metal"], "size regression": ["regression"], "counts": wl,
              "periodic fields": sg, "periodic fields with metal": sg,
              "counts with periodic fields": [f"{a}, {b}" for a in wl for b in sg]}
    models = {k: ("one", v) for k, v in K.items()}
    groups = np.array([f"n{x}" for x in n])
    log(f"kernels built ({time.time() - t0:.0f} s); columns of the counts: {X.shape[1]}")
    targets = {TARGETS[0]: e / n, TARGETS[1]: rel}
    out_targets = {}
    for tname, y in targets.items():
        res = RM.cross_validate(models, y, labels, groups)
        log(f"cross-validation of {tname} ({time.time() - t0:.0f} s)")
        rank = {m: ranking(y, r["_pred"], system) for m, r in res.items()}
        pairs = [("counts with periodic fields", "counts"),
                 ("periodic fields", "counts"),
                 ("periodic fields with metal", "counts"),
                 ("counts", "size regression"),
                 ("size regression", "metal only")]
        cmp_rows = []
        for a, b in pairs:
            g = grouped_difference(y, res[a]["_pred"], res[b]["_pred"], groups)
            cmp_rows.append({"model": a, "against": b, **g, "answer": answer(g)})
        out_targets[tname] = {"models": RG.strip(res), "ranking": rank, "comparisons": cmp_rows,
                              "y_mean": float(y.mean()), "y_sd": float(y.std()),
                              "y_min": float(y.min()), "y_max": float(y.max())}
        if tname == TARGETS[1]:
            keep = ("counts", "counts with periodic fields")
            rres = RM.cross_validate({k: models[k] for k in keep}, y, labels, None)
            out_targets[tname]["random_folds"] = RG.strip(rres)
            out_targets[tname]["random_folds_ranking"] = {
                m: ranking(y, r["_pred"], system) for m, r in rres.items()}
            g = grouped_difference(y, rres[keep[1]]["_pred"], rres[keep[0]]["_pred"], groups)
            out_targets[tname]["random_folds_comparison"] = {
                "model": keep[1], "against": keep[0], **g, "answer": answer(g)}
            log(f"random folds: counts {rres[keep[0]]['q2_mean']:+.3f}, with fields "
                f"{rres[keep[1]]['q2_mean']:+.3f} ({time.time() - t0:.0f} s)")
        for m, r in res.items():
            log(f"  {m:30s} q2 {r['q2_mean']:+.3f}  RMSE {r['rmse_mean']:.4f}  "
                f"lowest found {rank[m]['lowest_found']:.2f} (chance "
                f"{rank[m]['lowest_chance']:.2f})  rho {rank[m]['spearman']:+.2f}")
        for r in cmp_rows:
            log(f"  {r['model']} - {r['against']}: {r['mean']:+.3f} [{r['lo']:+.3f}, "
                f"{r['hi']:+.3f}] {r['answer']}")
    gate_row = out_targets[TARGETS[1]]["comparisons"][0]
    payload = {"clusters": len(ids), "systems": len(set(system)), "sizes": len(set(n)),
               "metals": list(PC.METALS), "count_columns": int(X.shape[1]),
               "targets": out_targets, "gate_row": gate_row,
               "gate": bool(gate_row["answer"] == "helps"), "margin": MARGIN,
               "folds": RM.FOLDS, "repeats": RM.REPEATS, "seconds": round(time.time() - t0, 1)}
    RG.jdump(payload, os.path.join(RESULTS, "clusters.json"))
    return payload


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def _iv(r: dict) -> str:
    digits = 4 if max(abs(r["mean"]), abs(r["lo"]), abs(r["hi"])) < 0.01 else 3
    return f"{r['mean']:+.{digits}f} [{r['lo']:+.{digits}f}, {r['hi']:+.{digits}f}]"


def report(path: Optional[str] = None) -> str:
    p = os.path.join(RESULTS, "clusters.json")
    lines = ["# Energies of metal clusters from the Quantum Cluster Database (plan item NT12)", ""]
    if os.path.isfile(p):
        d = RG.jload(p)
        lines += [f"{d['clusters']} clusters of {len(d['metals'])} metals ({', '.join(d['metals'])}) "
                  f"in {d['systems']} systems (a metal at one size), {d['sizes']} sizes from 3 to "
                  "55 atoms; DFT energies (VASP, PBE) from `examples/cluster_energies`. Five "
                  "folds repeated three times; every fold holds out whole sizes, all metals "
                  "together. The kernel width and the ridge are chosen by the evidence on the "
                  "training block.", ""]
        for tname, t in d["targets"].items():
            unit = "eV per atom" if tname == "energy per atom" else "eV"
            lines += [f"## Target: {tname} ({unit})", "",
                      f"Mean {t['y_mean']:.3f}, spread {t['y_sd']:.3f}, range {t['y_min']:.3f} "
                      f"to {t['y_max']:.3f}.", "",
                      "| Description | q², mean of 3 repeats | Root mean squared error | "
                      "Systems whose lowest cluster is found (chance) | Mean rank correlation "
                      "inside a system |", "|---|---:|---:|---:|---:|"]
            for name, r in t["models"].items():
                k = t["ranking"][name]
                lines.append(f"| {name} | {r['q2_mean']:+.3f} | {r['rmse_mean']:.4f} | "
                             f"{k['lowest_found']:.2f} ({k['lowest_chance']:.2f}) | "
                             f"{k['spearman']:+.2f} |")
            lines += ["", "| Comparison | Difference in q² (95 % interval over sizes) | Answer |",
                      "|---|---|---|"]
            for r in t["comparisons"]:
                lines.append(f"| {r['model']} minus {r['against']} | {_iv(r)} | {r['answer']} |")
            lines.append("")
            if "random_folds" in t:
                lines += ["Random folds instead of folds that hold out sizes (the clusters of a "
                          "size are then in both blocks):", "",
                          "| Description | q² with sizes held out | q² with random folds | "
                          "Systems whose lowest cluster is found, random folds |",
                          "|---|---:|---:|---:|"]
                for name, r in t["random_folds"].items():
                    lines.append(f"| {name} | {t['models'][name]['q2_mean']:+.3f} | "
                                 f"{r['q2_mean']:+.3f} | "
                                 f"{t['random_folds_ranking'][name]['lowest_found']:.2f} |")
                c = t["random_folds_comparison"]
                lines += ["", f"{c['model']} minus {c['against']} with random folds: {_iv(c)}.",
                          ""]
        g = d["gate_row"]
        lines += ["## The gate", "",
                  "| Question | Difference in q² (95 % interval) | Answer |", "|---|---|---|",
                  f"| Periodic fields added to the counts, energy above the lowest cluster | "
                  f"{_iv(g)} | **{g['answer']}** |", "",
                  "Rule: helps where the interval lies wholly above zero; does not help where it "
                  f"lies wholly inside +/-{d['margin']:g}; not decided otherwise. Gate (helps): "
                  f"**{'met' if d['gate'] else 'not met'}**.", ""]
    text = "\n".join(lines)
    path = path or os.path.join(RESULTS, "table.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", help="only rebuild the table")
    args = ap.parse_args(argv)
    if not args.report:
        run()
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
