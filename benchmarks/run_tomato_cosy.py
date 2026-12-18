#!/usr/bin/env python
"""
Spectra with two axes: tomato extracts, 2D proton correlation spectra (plan item SP4).

The data
--------
MetaboLights MTBLS131 (500 MHz) and MTBLS132 (700 MHz): the same 36 extracts of tomato
pericarp, as ultrafast COSY spectra.  The design is 4 development stages (8, 21, 34 and 55
days after flowering) x 3 trusses (5, 6, 7) x 3 replicates.  `prepare_tomato.py` reads them.

What is tested
--------------
The item asks whether the closed-form kernel of peak lists (`cmfqsar/spectrum2d.py`) names a
class as well as partial least squares discriminant analysis (PLS-DA) on the binned map, and
at a cost that does not depend on the size of the bins.  Here the class is the development
stage.  Whole trusses are held out (leave one truss out: 3 folds), so the model names the stage
of a truss it has never seen, and the 3 replicates of a sample never separate.

READING RULE AND EXPECTATIONS (written before the first run that names a class)
--------------------------------------------------------------------------------
Peak lists.  A map is cut to 0.8-4.5 ppm on both axes (the water signal and the edges are
left out), negative values are set to zero, and the map is divided by its sum.  A peak is a
point that is the largest in a window of 5 x 5 points and larger than 20 times the noise (1.4826
times the median absolute deviation of the map).  Its weight is its height.  Widths on the two
axes: 0.01 to 0.08 ppm along F2 (direct axis) and 1 or 3 times that along F1.
Bins.  The normalised map in square bins of 0.02, 0.04, 0.08, 0.16 and 0.32 ppm (sum of the
values in a bin).  Map as measured: the cut map as it is, with PLS-DA.
Models and choices.  Kernel Fisher discriminant on the peak-list kernel; PLS-DA on the
kernel of the bins (the reference of the literature).  The description (width or bin size,
plain or cosine form) and the model setting are chosen inside the training part by cross-validation that keeps the 3 replicates of a sample together and leaves every class in
the rest of the data (2 folds for the stage, 3 for the truss).  Ten repeats with other
inner folds.

Reading rule for the gate.  The interval is a 95 % bootstrap interval of the difference
(peak-list kernel minus PLS-DA on bins) in the accuracy of the stage, over the 12 groups of
one stage and one truss (a group is the unit; its 3 replicates are one draw).
  * "beats":   the lower end of the interval is above 0.
  * "matches": the upper end is not below 0 and the mean is not below -0.05.
  * otherwise: "loses".
The gate is met when the verdict is "beats" or "matches" for both studies.  The marker
cross-peaks of the paper are not part of this test: the paper is not at hand.

Expectations (written down now; the run decides):
  1. The stage is named with a balanced accuracy of at least 0.85 by every description.
  2. The peak-list kernel and PLS-DA on bins are equal within the interval (the stage is an
     easy class, as it was for the honey).
  3. The truss, as a control with groups held out, is named no better than 0.55 (chance
     is 0.33).
  4. A model fitted on the 500 MHz spectra and used on the 700 MHz spectra of a truss that
     the fit has not seen names the stage with at least 0.70, a few points below the same
     field.
  5. The cost of the peak-list kernel is the same for every bin size; the cost of the bins
     rises with their number.

Added after the first run of one repeat (nothing else was changed): expectation 3 was badly
posed.  When a whole group of one stage and one truss is held out, the training part holds the
other trusses of the same stage, which are always of another truss; a model that finds the
stage then names the wrong truss, and the accuracy falls BELOW chance (0.08-0.19 in the first
run).  The truss control stays in the table only as a picture of that effect.  The check of the
folds is a null run instead: the stages are shuffled over the 4 groups of every truss and the same folds are run; the accuracy has to be near 0.25 (chance for four classes).

Usage
-----
    python benchmarks/prepare_tomato.py        # once: take the files out of the archives
    python benchmarks/run_tomato_cosy.py       # the benchmark, then the table
    python benchmarks/run_tomato_cosy.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.ndimage import maximum_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar import spectrum2d as S2        # noqa: E402
import prepare_tomato as PREP               # noqa: E402
import run_fluorescence as RF               # noqa: E402

RESULTS = os.path.join(HERE, "results", "tomato_cosy")
WINDOW = (0.8, 4.5)                          # ppm, on both axes
NOISE_FACTOR = 20.0
PEAK_WINDOW = 5
WIDTHS_F2 = (0.01, 0.02, 0.04, 0.08)         # ppm
F1_FACTORS = (1.0, 3.0)
BIN_SIZES = (0.02, 0.04, 0.08, 0.16, 0.32)   # ppm
REPEATS = 10
NULL_DRAWS = 10
INNER = 4
SEED = 20261218
AS_MEASURED = "map as measured"


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# The data
# --------------------------------------------------------------------------- #
def load(study: str) -> dict:
    """The cut and normalised maps of one study, their peak lists and the sample table."""
    table = PREP.sample_table(study)
    maps, lists = [], []
    ax1 = ax2 = None
    for r in table:
        M, a1, a2 = PREP.read_spectrum(r["folder"])
        i = (a1 >= WINDOW[0]) & (a1 <= WINDOW[1])
        j = (a2 >= WINDOW[0]) & (a2 <= WINDOW[1])
        W = np.maximum(M[np.ix_(i, j)], 0.0)
        noise = 1.4826 * float(np.median(np.abs(W - np.median(W))))
        top = (W == maximum_filter(W, size=PEAK_WINDOW)) & (W > NOISE_FACTOR * noise)
        r1, r2 = np.where(top)
        total = float(W.sum())
        lists.append(S2.PeakList(a2[j][r2], a1[i][r1], W[r1, r2] / total, name=r["name"]))
        maps.append((W / total, a1[i], a2[j]))
    return {"table": table, "maps": maps, "lists": lists}


def binned_rows(maps, size: float) -> np.ndarray:
    """The maps in square bins of `size` ppm: the sum of the values of a bin."""
    edges = np.arange(WINDOW[0], WINDOW[1] + size, size)
    out = []
    for W, a1, a2 in maps:
        yy, xx = np.meshgrid(a1, a2, indexing="ij")
        out.append(np.histogram2d(yy.ravel(), xx.ravel(), bins=(edges, edges),
                                  weights=W.ravel())[0].ravel())
    return np.array(out)


def pools_for(data: Sequence[dict], with_map: bool) -> Tuple[dict, dict]:
    """Every description as a kernel of all samples of the studies in `data` (in order).
    Returns the pools and the seconds that the kernels of the peak lists and of the bins
    took."""
    lists = [p for d in data for p in d["lists"]]
    maps = [m for d in data for m in d["maps"]]
    seconds: Dict[str, float] = {}
    raw: Dict[str, np.ndarray] = {}
    t = time.time()
    for sx in WIDTHS_F2:
        for f in F1_FACTORS:
            raw[f"peaks {sx:g}x{f:g}"] = S2.peak_kernel(lists, sx, sx * f, normalize=False)
    seconds["peaks"] = time.time() - t
    for b in BIN_SIZES:
        t = time.time()
        F = binned_rows(maps, b)
        raw[f"bins {b:g}"] = F @ F.T
        seconds[f"bins {b:g}"] = time.time() - t
    if with_map:
        h = min(m[0].shape[0] for m in maps)           # the cuts differ by a point or two
        w = min(m[0].shape[1] for m in maps)
        F = np.array([m[0][:h, :w].ravel() for m in maps], dtype=float)
        raw[AS_MEASURED] = F @ F.T
    groups: Dict[str, dict] = {"peaks": {}, "bins": {}, AS_MEASURED: {}}
    for name, K in raw.items():
        kind = "peaks" if name.startswith("peaks") else "bins" if name.startswith("bins") \
            else AS_MEASURED
        plain = K / (float(np.mean(np.diag(K))) or 1.0)
        groups[kind][name + "|plain"] = plain
        groups[kind][name + "|cosine"] = RF.cosine(K)
    return groups, seconds


# --------------------------------------------------------------------------- #
# The tests
# --------------------------------------------------------------------------- #
def evaluate(pools: dict, labels: np.ndarray, groups: np.ndarray, splits, repeats: int,
             which: Sequence[str]) -> dict:
    """The right answers for every sample, for every combination, over the repeats.

    `splits` is a list of (training indices, test indices).  `which` names the combinations
    as "pool|model"; a pool of bins is also fitted at every single bin size with PLS-DA.
    """
    classes = sorted(set(labels))
    rng = np.random.default_rng(SEED)
    n = len(labels)
    right: Dict[str, np.ndarray] = {}
    picked: Dict[str, Dict[str, int]] = {}
    RF.EDGES.clear()

    def record(key, te, said, name):
        right.setdefault(key, np.full((repeats, n), np.nan))
        right[key][rep, te] = (np.array([classes[s] for s in said]) == labels[te]).astype(float)
        c = picked.setdefault(key, {})
        c[name] = c.get(name, 0) + 1

    for rep in range(repeats):
        for tr, te in splits:
            inner = folds_group_by_class(labels[tr], groups[tr], rng)
            for key in which:
                kind, model = key.split("|")
                pool = pools[kind]
                name, k = RF.chosen_classifier(pool, labels, classes, tr, inner, model)
                S = RF.class_scores(pool[name], labels, classes, tr, te, model)
                record(key, te, S[RF._setting(pool[name], k, tr, model)].argmax(axis=1), name)
            for name, K in pools["bins"].items():          # PLS-DA at every single bin size
                if not name.endswith("|cosine"):
                    continue
                _, k = RF.chosen_classifier({name: K}, labels, classes, tr, inner, "pls")
                S = RF.class_scores(K, labels, classes, tr, te, "pls")
                record(f"{name.split('|')[0]}|pls", te,
                       S[RF._setting(K, k, tr, "pls")].argmax(axis=1), name)
    return {"right": right, "picked": picked, "edges": RF._edges()}


def folds_group_by_class(labels: np.ndarray, groups: np.ndarray, rng) -> List[np.ndarray]:
    """Folds (positions) that keep the samples of a group together and leave every class in
    the rest of the data: the groups of a class go to different folds, one group of each class
    in a fold.  The number of folds is the smallest number of groups of a class."""
    classes = sorted(set(labels))
    names = {c: rng.permutation(sorted(set(groups[labels == c]))) for c in classes}
    k = min(len(v) for v in names.values())
    folds: List[List[int]] = [[] for _ in range(k)]
    for c in classes:
        for j, g in enumerate(names[c]):
            folds[j % k].extend(np.where(groups == g)[0].tolist())
    return [np.sort(np.array(f)) for f in folds]


def balanced(right: np.ndarray, labels: np.ndarray, rows: np.ndarray) -> float:
    """The balanced accuracy over the repeats, on the samples `rows`."""
    classes = sorted(set(labels[rows]))
    per = [np.nanmean(right[:, rows][:, labels[rows] == c]) for c in classes]
    return float(np.mean(per))


def group_means(right: np.ndarray, groups: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return np.array([np.nanmean(right[:, rows][:, groups[rows] == g])
                     for g in sorted(set(groups[rows]))])


def interval(a: np.ndarray, b: np.ndarray, seed: int = SEED) -> dict:
    """The mean of a - b over the groups, with a 95 % bootstrap interval, and the verdict of
    the reading rule."""
    d = a - b
    rng = np.random.default_rng(seed)
    draws = d[rng.integers(0, len(d), size=(4000, len(d)))].mean(axis=1)
    low, high, mean = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), \
        float(d.mean())
    verdict = "beats" if low > 0 else "matches" if (high >= 0 and mean >= -0.05) else "loses"
    return {"mean": mean, "low": low, "high": high, "verdict": verdict}


def summarise(res: dict, labels: np.ndarray, groups: np.ndarray, rows: np.ndarray) -> dict:
    out = {"accuracy": {k: balanced(v, labels, rows) for k, v in res["right"].items()},
           "chosen": {k: max(v.items(), key=lambda kv: kv[1])[0]
                      for k, v in res["picked"].items()},
           "setting_at_an_edge": res["edges"]}
    gm = {k: group_means(v, groups, rows) for k, v in res["right"].items()}
    out["peaks_kernel_minus_bins_pls"] = interval(gm["peaks|kernel"], gm["bins|pls"])
    if f"{AS_MEASURED}|pls" in gm:
        out["peaks_kernel_minus_map_pls"] = interval(gm["peaks|kernel"],
                                                     gm[f"{AS_MEASURED}|pls"])
    return out


def run(results: str = RESULTS, repeats: int = REPEATS) -> dict:
    t0 = time.time()
    out: dict = {"window_ppm": WINDOW, "noise_factor": NOISE_FACTOR, "repeats": repeats,
                 "widths_f2_ppm": WIDTHS_F2, "bin_sizes_ppm": BIN_SIZES, "within": {},
                 "cross": {}}
    data = {s: load(s) for s in PREP.STUDIES}
    for s, d in data.items():
        out.setdefault("peaks_per_map", {})[s] = [int(np.mean([len(p) for p in d["lists"]])),
                                                  min(len(p) for p in d["lists"]),
                                                  max(len(p) for p in d["lists"])]
    log(f"  maps read and peaks picked, {time.time() - t0:.0f} s")

    for study, d in data.items():
        pools, secs = pools_for([d], with_map=True)
        T = d["table"]
        stage = np.array([r["days"] for r in T])
        truss = np.array([r["truss"] for r in T])
        groups = stage * 10 + truss
        groups_stage = {g: g // 10 for g in set(groups)}
        n = len(T)
        stage_splits = [(np.where(truss != t)[0], np.where(truss == t)[0])
                        for t in sorted(set(truss))]
        combos = ["peaks|kernel", "peaks|pls", "bins|kernel", "bins|pls", f"{AS_MEASURED}|pls"]
        res = evaluate(pools, stage, groups, stage_splits, repeats, combos)
        entry = {"stage": summarise(res, stage, groups, np.arange(n)),
                 "seconds_kernel": {k: round(v, 3) for k, v in secs.items()}}
        # the truss, as a control: whole groups of one stage and one truss are held out
        rng = np.random.default_rng(SEED)
        truss_splits = []
        for f in folds_group_by_class(truss, groups, rng):
            truss_splits.append((np.setdiff1d(np.arange(n), f), f))
        res_t = evaluate(pools, truss, groups, truss_splits, repeats, combos[:4])
        entry["truss_control"] = summarise(res_t, truss, groups, np.arange(n))
        # the null: the stages shuffled inside every truss, the same folds
        nul = np.random.default_rng(SEED + 1)
        accs = []
        for _ in range(NULL_DRAWS):
            shuffled = {}                      # the stages shuffled inside every truss
            for t in sorted(set(truss)):
                names = sorted(set(groups[truss == t]))
                shuffled.update(zip(names, nul.permutation([groups_stage[g] for g in names])))
            fake = np.array([shuffled[g] for g in groups])
            r = evaluate(pools, fake, groups, stage_splits, 1, ["peaks|kernel", "bins|pls"])
            accs.append({k: balanced(v, fake, np.arange(n)) for k, v in r["right"].items()})
        entry["stage_null"] = {k: float(np.mean([a[k] for a in accs])) for k in accs[0]}
        out["within"][study] = entry
        log(f"  {study} done, {time.time() - t0:.0f} s")

    # fitted at 500 MHz, used at 700 MHz on a truss that the fit has not seen
    both = [data["MTBLS131"], data["MTBLS132"]]
    pools, _ = pools_for(both, with_map=False)
    T1, T2 = data["MTBLS131"]["table"], data["MTBLS132"]["table"]
    stage = np.array([r["days"] for r in T1 + T2])
    truss = np.array([r["truss"] for r in T1 + T2])
    groups = stage * 10 + truss
    n1 = len(T1)
    for src, dst, tag in ((0, 1, "500 to 700 MHz"), (1, 0, "700 to 500 MHz")):
        tr_idx, te_idx = np.arange(n1) + src * n1, np.arange(n1) + dst * n1
        splits = [(tr_idx[truss[tr_idx] != t], te_idx[truss[te_idx] == t])
                  for t in sorted(set(truss))]
        res = evaluate(pools, stage, groups, splits, repeats,
                       ["peaks|kernel", "peaks|pls", "bins|kernel", "bins|pls"])
        rows = te_idx
        out["cross"][tag] = summarise(res, stage, groups, rows)
        log(f"  {tag} done, {time.time() - t0:.0f} s")
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "tomato_cosy.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


# --------------------------------------------------------------------------- #
def _iv(v: dict) -> str:
    return f"{v['mean']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]"


def report(results: str = RESULTS) -> str:
    with open(os.path.join(results, "tomato_cosy.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    L = ["# Tomato extracts: 2D proton correlation spectra (SP4)", "",
         f"{o['repeats']} repeats; the maps are cut to {o['window_ppm'][0]}-"
         f"{o['window_ppm'][1]} ppm.  Peaks per map (mean, fewest, most): "
         + "; ".join(f"{s} {v[0]} ({v[1]}-{v[2]})" for s, v in o["peaks_per_map"].items())
         + ".", "",
         "## Stage of development, whole trusses held out (balanced accuracy)", "",
         "| Study | Peak lists, kernel | Peak lists, PLS-DA | Bins, kernel | Bins, PLS-DA "
         "| Map as measured, PLS-DA | Peak kernel minus bins PLS-DA (95 % interval) "
         "| Verdict |", "|---|---|---|---|---|---|---|---|"]
    for s, e in o["within"].items():
        a = e["stage"]["accuracy"]
        iv = e["stage"]["peaks_kernel_minus_bins_pls"]
        L.append(f"| {s} | {a['peaks|kernel']:.3f} | {a['peaks|pls']:.3f} | "
                 f"{a['bins|kernel']:.3f} | {a['bins|pls']:.3f} | "
                 f"{a['map as measured|pls']:.3f} | {_iv(iv)} | {iv['verdict']} |")
    L += ["", "## PLS-DA at every single bin size (stage, balanced accuracy)", "",
          "| Study | " + " | ".join(f"{b:g} ppm" for b in o["bin_sizes_ppm"]) + " |",
          "|---|" + "---|" * len(o["bin_sizes_ppm"])]
    for s, e in o["within"].items():
        a = e["stage"]["accuracy"]
        L.append(f"| {s} | " + " | ".join(f"{a[f'bins {b:g}|pls']:.3f}"
                                         for b in o["bin_sizes_ppm"]) + " |")
    L += ["", "## Seconds to compute the kernels (all samples of the study)", "",
          "| Study | Peak lists (6 widths) | " + " | ".join(f"Bins {b:g} ppm"
                                                          for b in o["bin_sizes_ppm"]) + " |",
          "|---|---|" + "---|" * len(o["bin_sizes_ppm"])]
    for s, e in o["within"].items():
        k = e["seconds_kernel"]
        L.append(f"| {s} | {k['peaks']:.2f} | " + " | ".join(f"{k[f'bins {b:g}']:.2f}"
                                                            for b in o["bin_sizes_ppm"]) + " |")
    L += ["", "## Null: stages shuffled inside every truss, the same folds (chance is 0.25)", "",
          "| Study | Peak lists, kernel | Bins, PLS-DA |", "|---|---|---|"]
    for s, e in o["within"].items():
        a = e["stage_null"]
        L.append(f"| {s} | {a['peaks|kernel']:.3f} | {a['bins|pls']:.3f} |")
    L += ["", "## Truss, whole groups held out (below chance by design; see the text)", "",
          "| Study | Peak lists, kernel | Peak lists, PLS-DA | Bins, kernel | Bins, PLS-DA |",
          "|---|---|---|---|---|"]
    for s, e in o["within"].items():
        a = e["truss_control"]["accuracy"]
        L.append(f"| {s} | {a['peaks|kernel']:.3f} | {a['peaks|pls']:.3f} | "
                 f"{a['bins|kernel']:.3f} | {a['bins|pls']:.3f} |")
    L += ["", "## Fitted at one field, used at the other (stage, a truss not seen)", "",
          "| Direction | Peak lists, kernel | Peak lists, PLS-DA | Bins, kernel | Bins, PLS-DA "
          "| Peak kernel minus bins PLS-DA (95 % interval) | Verdict |",
          "|---|---|---|---|---|---|---|"]
    for tag, e in o["cross"].items():
        a, iv = e["accuracy"], e["peaks_kernel_minus_bins_pls"]
        L.append(f"| {tag} | {a['peaks|kernel']:.3f} | {a['peaks|pls']:.3f} | "
                 f"{a['bins|kernel']:.3f} | {a['bins|pls']:.3f} | {_iv(iv)} | {iv['verdict']} |")
    L += ["", "## Descriptions chosen most often (stage, within a field)", ""]
    for s, e in o["within"].items():
        L.append(f"* {s}: " + "; ".join(f"{k} -> {v}" for k, v in e["stage"]["chosen"].items()))
    L += ["", f"Run time {o['seconds']:.0f} s.", ""]
    text = "\n".join(L)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--report", action="store_true", help="only write the table from the saved run")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    a = ap.parse_args(argv)
    if not a.report:
        run(repeats=a.repeats)
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
