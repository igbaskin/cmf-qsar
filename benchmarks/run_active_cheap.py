#!/usr/bin/env python
"""
Does the model-based rule for finding actives beat a cheap rule that uses no model?

`run_active.py` shows that the upper-confidence-bound rule (ucb) finds more of the best activity
than picking at random. That leaves one question open: is the Gaussian process needed? This
script measures cheap rules on the same 8 Sutherland sets, from the same starting sets as
`run_active.py`, and so paired with it.

Cheap rules, all of which use the kernel of the model and nothing else:

* **knn**: the mean activity of the k most similar molecules already made (similarity is the
  cosine of the kernel). The molecule with the highest mean is made next.
* **nearbest**: the molecule most similar to the best one made so far.
* **oracle**: the molecule with the highest true activity. It is not a rule that a laboratory
  can follow. It marks the best that any rule could reach, so that the others can be read
  against a ceiling.

Every grid is scanned and the position of the default in it is reported: the width of the
confidence term (beta) of ucb, the number of neighbours (k), the attenuation of the kernel, and
the size of the starting set.

Usage
-----
    python benchmarks/run_active_cheap.py
    python benchmarks/run_active_cheap.py --sets GPB THER --repeats 4
    python benchmarks/run_active_cheap.py --report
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

import run_active as ra  # noqa: E402
from cmfqsar.active import learning_curve  # noqa: E402
from cmfqsar.dataio import load_dataset  # noqa: E402
from cmfqsar.fields import AtomTable, FieldSet, build_fields  # noqa: E402

RESULTS = os.path.join(HERE, "results", "active_cheap")
SETS = ra.SETS
START = ra.START
STARTS = (10, 20, 40)            # sizes of the starting set; 20 is the default of run_active.py
BETAS = (0.25, 0.5, 1.0, 2.0, 4.0)
KS = (1, 2, 3, 5, 10)
ALPHAS = ra.ALPHAS
DEFAULT_K = 3
DEFAULT_ALPHA = 1.0
DEFAULT_BETA = 1.0

#: the rules of the main comparison, in the order of the tables
MAIN = ("random", "ucb", f"knn{DEFAULT_K}", "nearbest", "oracle")


def load_set(name, data=ra.DATA):
    """(activities, {alpha: joint kernel}) of one Sutherland set, as run_active.py builds them."""
    ds = load_dataset(os.path.join(data, f"{name}.sdf"))
    y = np.asarray(ds.activity, float)
    keep = np.isfinite(y)
    mols = [m for m, k in zip(ds.mols, keep) if k]
    names = [n for n, k in zip(ds.names, keep) if k]
    y = y[keep]
    fs = FieldSet.create(physchem=ra.FIELDS, alpha=1.0, charge_model="file")
    table = AtomTable.from_molecules([build_fields(m, fs, nm) for m, nm in zip(mols, names)])
    return y, ra.kernels(table)


def starting_set(n, hits, rep, size):
    """The molecules a run starts from: the draw of run_active.py, redrawn if it holds a hit."""
    rng = np.random.RandomState(1000 + rep)
    start = sorted(rng.choice(n, size, replace=False).tolist())
    if set(start) & hits:
        start = sorted(rng.choice(sorted(set(range(n)) - hits), size, replace=False).tolist())
    return start


def budget(n, size):
    """How many molecules a run acquires, by the rule of run_active.py."""
    return int(min(ra.STEPS, max(5, ra.BUDGET * (n - size))))


def cosine(K):
    d = np.sqrt(np.maximum(np.diag(K), 1e-300))
    return K / np.outer(d, d)


def knn_score(C, y, have, pool, k):
    """The mean activity of the k most similar molecules already made, for each candidate."""
    sim = C[np.ix_(pool, have)]
    k = int(min(k, len(have)))
    idx = np.argsort(-sim, axis=1)[:, :k]
    return np.asarray(y)[have][idx].mean(axis=1)


def cheap_rule(kind, K, y, start, steps, k=DEFAULT_K, seed=0):
    """Run one cheap rule and return the molecules made, the starting ones first."""
    y = np.asarray(y, float)
    C = cosine(K)
    rng = np.random.default_rng(seed)
    have = [int(i) for i in start]
    pool = [i for i in range(len(y)) if i not in set(have)]
    for _ in range(int(steps)):
        if not pool:
            break
        h = np.asarray(have, int)
        p = np.asarray(pool, int)
        if kind == "knn":
            score = knn_score(C, y, h, p, k)
        elif kind == "nearbest":
            score = C[p, h[int(np.argmax(y[h]))]]
        elif kind == "oracle":
            score = y[p]
        else:
            raise ValueError(f"unknown cheap rule {kind!r}")
        score = score + 1e-9 * rng.random(len(p))      # a fixed order for ties, set by the seed
        have.append(pool.pop(int(np.argmax(score))))
    return have


def summarise(have, y, hits, size, steps):
    """The numbers one run reports. `have` lists the molecules made, the starting ones first."""
    made = list(have[size:])
    first = next((i + 1 for i, t in enumerate(made) if t in hits), None)
    best_curve = [float(np.max(np.asarray(y)[have[:size + i]])) for i in range(steps + 1)]
    return {"best": float(np.max(np.asarray(y)[have])), "best_possible": float(np.max(y)),
            "steps_to_hit": first, "hit": first is not None,
            "best_curve": [round(v, 4) for v in best_curve]}


def run_set(name, repeats=10, force=False, results=RESULTS, data=ra.DATA):
    os.makedirs(results, exist_ok=True)
    out_path = os.path.join(results, f"{name}.json")
    if os.path.exists(out_path) and not force:
        print(f"{name}: already done")
        return json.load(open(out_path))
    t0 = time.time()
    y, Ks = load_set(name, data)
    n = len(y)
    n_hit = max(1, int(np.ceil(ra.TOP * n)))
    hits = set(np.argsort(-y)[:n_hit].tolist())
    print(f"=== {name}: {n} molecules, {n_hit} of them count as hits", flush=True)
    rows = []

    def add(rep, size, rule, have, steps):
        rows.append({"repeat": rep, "start": size, "rule": rule, **summarise(have, y, hits,
                                                                             size, steps)})

    for rep in range(repeats):
        for size in STARTS:
            start = starting_set(n, hits, rep, size)
            steps = budget(n, size)
            for kind in ("random", "ucb"):
                betas = BETAS if (kind == "ucb" and size == START) else (DEFAULT_BETA,)
                for beta in betas:
                    out = learning_curve(Ks, y, kind, start, steps, lams=ra.LAMS, beta=beta,
                                         seed=rep)
                    label = kind if beta == DEFAULT_BETA else f"ucb_beta{beta:g}"
                    add(rep, size, label, out["have"], steps)
            add(rep, size, f"knn{DEFAULT_K}",
                cheap_rule("knn", Ks[DEFAULT_ALPHA], y, start, steps, seed=rep), steps)
            if size != START:
                continue
            for k in KS:
                if k != DEFAULT_K:
                    add(rep, size, f"knn{k}",
                        cheap_rule("knn", Ks[DEFAULT_ALPHA], y, start, steps, k=k, seed=rep),
                        steps)
            for a in ALPHAS:
                if a != DEFAULT_ALPHA:
                    add(rep, size, f"knn{DEFAULT_K}_alpha{a:g}",
                        cheap_rule("knn", Ks[a], y, start, steps, seed=rep), steps)
            for kind in ("nearbest", "oracle"):
                add(rep, size, kind,
                    cheap_rule(kind, Ks[DEFAULT_ALPHA], y, start, steps, seed=rep), steps)
        done = {r["rule"]: r for r in rows if r["repeat"] == rep and r["start"] == START}
        print(f"  repeat {rep}: " + "  ".join(
            f"{k} {done[k]['best'] / done[k]['best_possible']:.3f}" for k in MAIN if k in done),
            flush=True)
    out = {"set": name, "n": int(n), "repeats": int(repeats), "n_hit": n_hit,
           "best_possible": float(np.max(y)),
           "steps": {str(s): budget(n, s) for s in STARTS}, "rows": rows,
           "seconds": round(time.time() - t0, 1)}
    json.dump(out, open(out_path, "w"), indent=1)
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def load_all(results=RESULTS):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(results, "[A-Z]*.json")))]


def runs_of(data, rule, size=START):
    """Per run: (set, repeat) -> row, for one rule and one starting size."""
    return {(d["set"], r["repeat"]): r for d in data for r in d["rows"]
            if r["rule"] == rule and r["start"] == size}


def fraction(row):
    return row["best"] / row["best_possible"]


def paired(data, a, b, key, size=START, boots=4000, seed=0):
    """Mean difference a - b run by run, with a 95 % bootstrap interval."""
    ra_, rb_ = runs_of(data, a, size), runs_of(data, b, size)
    keys = sorted(set(ra_) & set(rb_))
    if not keys:
        return float("nan"), float("nan"), float("nan")
    diff = np.array([key(ra_[k]) - key(rb_[k]) for k in keys], float)
    rng = np.random.default_rng(seed)
    bs = [float(np.mean(rng.choice(diff, len(diff), replace=True))) for _ in range(boots)]
    return float(np.mean(diff)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def hit_value(row):
    return float(row["hit"])


def summary_of(data, rule, size=START):
    rows = list(runs_of(data, rule, size).values())
    if not rows:
        return None
    first = [r["steps_to_hit"] for r in rows if r["steps_to_hit"] is not None]
    return {"fraction": float(np.mean([fraction(r) for r in rows])),
            "hit": float(np.mean([r["hit"] for r in rows])),
            "median_first": float(np.median(first)) if first else float("nan"),
            "runs": len(rows)}


def interval(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def report(results=RESULTS):
    data = load_all(results)
    if not data:
        return "No results yet; run `python benchmarks/run_active_cheap.py`."
    reps = data[0]["repeats"]
    lines = ["# Is a model needed to find an active?", "",
             f"{len(data)} Sutherland sets, {reps} runs each ({len(data) * reps} in all). Every "
             f"run starts from {START} molecules drawn at random and holding no hit, and makes "
             "molecules one at a time (11 to 40 per set; a quarter of the molecules left, at "
             "most 40). The starting sets and the draws are those of `run_active.py`, so "
             "every rule is compared run by run. A **hit** is a molecule in the top 5 % of its "
             "set. \"Best found\" is the best activity made, as a share of the best activity "
             "in the set.", "",
             "## The rules", "",
             "| rule | best found | runs that found a hit | median acquisitions to the first hit |",
             "|---|---:|---:|---:|"]
    names = {"random": "random", "ucb": "ucb (model, beta 1)",
             f"knn{DEFAULT_K}": f"mean of the {DEFAULT_K} most similar molecules made (no model)",
             "nearbest": "most similar to the best molecule made (no model)",
             "oracle": "oracle (uses the true activities; a ceiling)"}
    for r in MAIN:
        s = summary_of(data, r)
        if s:
            lines.append(f"| {names[r]} | {s['fraction']:.1%} | {s['hit']:.0%} | "
                         f"{s['median_first']:.0f} |")
    lines += ["", "## Differences, run by run (95 % interval from 4000 resamples of the runs)", "",
              "| comparison | best found, difference | hit found, difference |",
              "|---|---:|---:|"]
    for a, b in ((f"knn{DEFAULT_K}", "random"), ("ucb", "random"),
                 (f"knn{DEFAULT_K}", "ucb"), ("nearbest", "random")):
        lines.append(f"| {a} minus {b} | "
                     f"{interval(paired(data, a, b, fraction))} | "
                     f"{interval(paired(data, a, b, hit_value))} |")
    lines += ["", "## Each set", "",
              "| set | molecules | random | ucb | knn" + str(DEFAULT_K) + " | oracle |",
              "|---|---:|---:|---:|---:|---:|"]
    for d in data:
        cells = []
        for r in ("random", "ucb", f"knn{DEFAULT_K}", "oracle"):
            one = [fraction(x) for x in d["rows"] if x["rule"] == r and x["start"] == START]
            cells.append(f"{np.mean(one):.3f}" if one else "--")
        lines.append(f"| {d['set']} | {d['n']} | " + " | ".join(cells) + " |")
    lines += ["", "## The width of the confidence term of ucb", "",
              "| beta | best found | runs that found a hit |", "|---:|---:|---:|"]
    for b in BETAS:
        s = summary_of(data, "ucb" if b == DEFAULT_BETA else f"ucb_beta{b:g}")
        if s:
            lines.append(f"| {b:g} | {s['fraction']:.1%} | {s['hit']:.0%} |")
    lines += ["", "## The number of neighbours of knn", "",
              "| k | best found | runs that found a hit |", "|---:|---:|---:|"]
    for k in KS:
        s = summary_of(data, f"knn{k}")
        if s:
            lines.append(f"| {k} | {s['fraction']:.1%} | {s['hit']:.0%} |")
    lines += ["", f"## The attenuation of the kernel of knn{DEFAULT_K}", "",
              "| alpha | best found | runs that found a hit |", "|---:|---:|---:|"]
    for a in ALPHAS:
        s = summary_of(data, f"knn{DEFAULT_K}" if a == DEFAULT_ALPHA
                       else f"knn{DEFAULT_K}_alpha{a:g}")
        if s:
            lines.append(f"| {a:g} | {s['fraction']:.1%} | {s['hit']:.0%} |")
    lines += ["", "## The size of the starting set", "",
              "| molecules at the start | random | ucb | knn" + str(DEFAULT_K) + " |",
              "|---:|---:|---:|---:|"]
    for size in STARTS:
        cells = []
        for r in ("random", "ucb", f"knn{DEFAULT_K}"):
            s = summary_of(data, r, size)
            cells.append(f"{s['fraction']:.1%}, {s['hit']:.0%} hit" if s else "--")
        lines.append(f"| {size} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        print(report())
        return
    for name in a.sets:
        run_set(name, repeats=a.repeats, force=a.force)
    print()
    print(report())


if __name__ == "__main__":
    main()
