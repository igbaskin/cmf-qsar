#!/usr/bin/env python
"""
A pretrained 3D representation as a kernel view (plan item ND8)

Plan item ND7 stacked the graph neural tangent kernel under the five field kernels. Plan item
ND14b did the same with the molecule vector of a device trained on the series, and found that
such a vector is fitted to the training activities and that the evidence trusts it too much.
This benchmark uses a representation that was *pretrained on other data* and is not trained
again: the hidden states of the machine-learned interatomic potential UMA (``uma-s-1p2p1``,
task ``omol``), pooled over the atoms of a molecule into one rotation-invariant vector of 384
numbers (``cmfqsar/pretrained.py``). A Gaussian kernel on this vector is stacked under the
field kernels and gets a weight from the evidence of plan item E6. The vector holds no activity
of the series, so the evidence is a fair judge here. The only parameter of the view is the
width of the Gaussian.

Protocol of plan item ND7, unchanged: the weights and the ridge by the evidence on the whole
set, the predictions from the same ten folds for every variant, and paired differences with a
95 % bootstrap interval over the molecules. The sets are the eight Sutherland series and the
2,000 molecules of COMPAS-1D of ND7. The geometries are those the fields use.

Variants (every one is a ridge regression on one joint kernel)
--------------------------------------------------------------
* *fields*; *fields + invariant* (the rotation-invariant kernel of item C5); *fields + graph*
  (the graph neural tangent kernel of ND7);
* *fields + pretrained*: the Gaussian on the mean-pooled vector, width 1 times the median
  distance of two molecules (the setting named before any run);
* *fields + invariant + pretrained*; *fields + pretrained, sum*: the vector summed over atoms;
* *fields + pretrained, half width* and *double width*: the sensitivity to the one parameter.

The kernel-correlation check of plan item EC5 comes first and is reported on its own, from
kernels with equal weights, before any fit: the correlation of the kernel on the pretrained
vector with the kernel of the fields, with the kernel of the fields plus the invariant kernel,
and with the graph kernel.

The gate (named before any run; ND7's gate with the one extra comparison of ND8)
-------------------------------------------------------------------------------
*fields + pretrained* must have a smaller absolute error than *fields + invariant* on COMPAS-1D
and on DHFR, with a 95 % interval that excludes zero on both. A gain that the invariant kernel
already gives is not a result. The extra comparison is *fields + pretrained* against *fields +
graph*: where the two views tie, the cheaper one (ND7, which needs no model) is kept.

Stages
------
    python benchmarks/run_pretrained.py --stage dump         # the molecules, for the model
    python benchmarks/run_pretrained.py --stage embed        # runs the model in WSL (GPU)
    python benchmarks/run_pretrained.py --stage check        # the kernel-correlation check
    python benchmarks/run_pretrained.py --stage sutherland   # the eight series, all variants
    python benchmarks/run_pretrained.py --stage kernels      # COMPAS-1D: the kernels (once)
    python benchmarks/run_pretrained.py --stage compas --variants "fields + pretrained"
    python benchmarks/run_pretrained.py --report
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from rdkit import RDLogger  # noqa: E402

from cmfqsar import deviceview as DV  # noqa: E402
from cmfqsar import pretrained as PT  # noqa: E402
from cmfqsar.dataio import load_dataset  # noqa: E402
from cmfqsar.evidence import log_evidence  # noqa: E402
from cmfqsar.fields import AtomTable, FieldSet, build_fields  # noqa: E402
from cmfqsar.gntk import gntk_kernel  # noqa: E402
from cmfqsar.invariant import AutocorrelationSpec, autocorrelation_kernel, feature_matrix  # noqa: E402
from cmfqsar.mixing import evidence_mixing, joint_kernel, with_views  # noqa: E402
from cmfqsar.model import cv_predict, r2_score  # noqa: E402
from run_errorpred import DATA, FIELDS, LAMS, SETS, _choose, _kernels  # noqa: E402

RDLogger.DisableLog("rdApp.*")

RESULTS = os.path.join(HERE, "results", "pretrained")
EMBEDDINGS = os.path.join(RESULTS, "embeddings")
CACHE = os.path.join(HERE, "cache", "pretrained")
FOLDS = 10
SEED = 0
BLOCKS = 2
COMPAS_SUBSET = 2000
COMPAS_GROUPS = "ABC"
COMPAS_ALPHA = 0.1
WIDTH = 1.0

# variant name -> the views stacked under the fields
VARIANTS = {
    "fields": (),
    "fields + invariant": ("invariant",),
    "fields + graph": ("graph",),
    "fields + pretrained": ("pretrained",),
    "fields + invariant + pretrained": ("invariant", "pretrained"),
    "fields + pretrained, sum": ("pretrained_sum",),
    "fields + pretrained, half width": ("pretrained_half",),
    "fields + pretrained, double width": ("pretrained_double",),
}
COMPAS_VARIANTS = ("fields", "fields + invariant", "fields + graph", "fields + pretrained",
                   "fields + invariant + pretrained")


def _say(s: str) -> None:
    print(s, flush=True)


def slug(variant: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", variant).strip("_")


def result_file(key: str, variant: str) -> str:
    return os.path.join(RESULTS, f"{key}__{slug(variant)}.json")


def _wsl_path(p: str) -> str:
    p = os.path.abspath(p).replace("\\", "/")
    return "/mnt/" + p[0].lower() + p[2:] if len(p) > 1 and p[1] == ":" else p


# --------------------------------------------------------------------------- #
# The molecules of a set
# --------------------------------------------------------------------------- #
def load_set(key: str):
    """(y, molecules, names, table, fieldset, meta) of a Sutherland set or of COMPAS-1D."""
    if key != "COMPAS-1D":
        ds = load_dataset(os.path.join(DATA, f"{key}.sdf"))
        y = np.asarray(ds.activity, float)
        keep = np.isfinite(y)
        mols = [m for m, k in zip(ds.mols, keep) if k]
        names = [n for n, k in zip(ds.names, keep) if k]
        fs = FieldSet.create(physchem=FIELDS, alpha=1.0, charge_model="file")
        table = AtomTable.from_molecules([build_fields(m, fs, nm) for m, nm in zip(mols, names)])
        return y[keep], mols, names, table, fs, {}
    import run_compas as C

    ds, meta = C.load_prepared("1D")
    rng = np.random.RandomState(SEED)
    idx = np.sort(rng.choice(len(ds.names), int(COMPAS_SUBSET), replace=False))
    sub = copy.copy(ds)
    sub.mols = [ds.mols[i] for i in idx]
    sub.names = [ds.names[i] for i in idx]
    sub.activity = np.asarray(ds.activity, float)[idx]
    fs = C.make_fieldset(COMPAS_GROUPS, meta, {g: COMPAS_ALPHA for g in COMPAS_GROUPS})
    table = C.build_table(sub, fs)
    return np.asarray(sub.activity, float), sub.mols, list(sub.names), table, fs, {"index": idx}


def dump_stage(keys, log=_say):
    os.makedirs(CACHE, exist_ok=True)
    for key in keys:
        y, mols, names, _table, _fs, _meta = _molecules_only(key)
        counts, numbers, positions, charges = [], [], [], []
        for m in mols:
            conf = m.GetConformer()
            counts.append(m.GetNumAtoms())
            numbers += [a.GetAtomicNum() for a in m.GetAtoms()]
            positions += [list(conf.GetAtomPosition(i)) for i in range(m.GetNumAtoms())]
            charges.append(sum(a.GetFormalCharge() for a in m.GetAtoms()))
        np.savez(os.path.join(CACHE, f"molecules_{key}.npz"), names=np.array(names),
                 counts=np.array(counts), numbers=np.array(numbers),
                 positions=np.array(positions, float), charges=np.array(charges))
        log(f"  {key}: {len(mols)} molecules, {sum(counts)} atoms")


def _molecules_only(key):
    """The molecules of a set without the field tables (the dump needs only the structures)."""
    if key != "COMPAS-1D":
        ds = load_dataset(os.path.join(DATA, f"{key}.sdf"))
        y = np.asarray(ds.activity, float)
        keep = np.isfinite(y)
        return (y[keep], [m for m, k in zip(ds.mols, keep) if k],
                [n for n, k in zip(ds.names, keep) if k], None, None, {})
    import run_compas as C

    ds, _meta = C.load_prepared("1D")
    idx = np.sort(np.random.RandomState(SEED).choice(len(ds.names), int(COMPAS_SUBSET),
                                                     replace=False))
    return (np.asarray(ds.activity, float)[idx], [ds.mols[i] for i in idx],
            [ds.names[i] for i in idx], None, None, {"index": idx})


def embed_stage(keys, log=_say):
    os.makedirs(EMBEDDINGS, exist_ok=True)
    for key in keys:
        out = os.path.join(EMBEDDINGS, f"{key}.npz")
        if os.path.exists(out):
            log(f"  {key}: already embedded")
            continue
        cmd = (f"source ~/uma-env/bin/activate && cd {_wsl_path(ROOT)} && python -u "
               f"benchmarks/uma_embed_wsl.py {_wsl_path(os.path.join(CACHE, f'molecules_{key}.npz'))} "
               f"{_wsl_path(out)}")
        log(f"  {key}: running the model in WSL")
        r = subprocess.run(["wsl", "-e", "bash", "-lc", cmd], text=True, capture_output=True)
        tail = "\n".join(l for l in r.stdout.splitlines() if "molecules in" in l or "frame check" in l)
        log(tail if tail else r.stdout[-400:] + r.stderr[-400:])
        if r.returncode != 0 or not os.path.exists(out):
            raise SystemExit(f"{key}: the embedding failed\n{r.stderr[-800:]}")


# --------------------------------------------------------------------------- #
# The kernels of a set
# --------------------------------------------------------------------------- #
def pretrained_views(key, names):
    e = PT.read_embeddings(os.path.join(EMBEDDINGS, f"{key}.npz"))
    if list(e["names"]) != list(names):
        raise SystemExit(f"{key}: the embedded molecules differ from the set")
    return {"pretrained": PT.embedding_kernel(e["mean"], WIDTH),
            "pretrained_sum": PT.embedding_kernel(e["sum"], WIDTH),
            "pretrained_half": PT.embedding_kernel(e["mean"], 0.5 * WIDTH),
            "pretrained_double": PT.embedding_kernel(e["mean"], 2.0 * WIDTH)}


def kernels_of(key, log=_say):
    """The field kernels, the invariant and graph kernels of a set, and its y and names."""
    path = os.path.join(CACHE, f"kernels_{key}.npz")
    if key == "COMPAS-1D" and os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        return (z["y"], [str(n) for n in z["names"]], z["Kf"], [str(n) for n in z["fields"]],
                {"invariant": z["K_inv"], "graph": z["K_gntk"]}, float(z["alpha"]))
    t0 = time.time()
    y, mols, names, table, fs, _meta = load_set(key)
    if key == "COMPAS-1D":
        from cmfqsar.model import CMFModel

        Kf = np.asarray(CMFModel(fieldset=fs, method="krr", normalize=True)
                        .prepare_training_kernels(table), float)
        field_names = [s.name for s in fs.specs if s.enabled]
        alpha = COMPAS_ALPHA
    else:
        cache = _kernels(table)
        alpha, _lam = _choose(cache, y, np.arange(len(y)))
        Kf = cache[alpha][0]
        field_names = list(FIELDS)
    views = {"invariant": autocorrelation_kernel(
        feature_matrix(table.molecules, AutocorrelationSpec(), fieldset=fs)),
        "graph": gntk_kernel(table, blocks=BLOCKS)}
    log(f"  {key}: kernels in {time.time() - t0:.0f} s (attenuation {alpha:g})")
    if key == "COMPAS-1D":
        os.makedirs(CACHE, exist_ok=True)
        np.savez(path, y=y, names=np.array(names), Kf=Kf, fields=np.array(field_names),
                 K_inv=views["invariant"], K_gntk=views["graph"], alpha=alpha)
    return y, names, Kf, field_names, views, alpha


def kernels_stage(log=_say):
    kernels_of("COMPAS-1D", log)


# --------------------------------------------------------------------------- #
# One variant
# --------------------------------------------------------------------------- #
def _rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def fit_variant(Kf, field_names, y, views):
    stack, names, scale = with_views(Kf, views, names=list(field_names))
    h = evidence_mixing(stack, y, scale=scale)
    K = joint_kernel(stack, h, scale)
    best = max(LAMS, key=lambda lam: log_evidence(K, y, float(lam)))
    pred = cv_predict(K, y, "krr", {"lam": float(best)}, folds=FOLDS, seed=SEED)
    shares = np.asarray(h, float) * np.asarray(scale, float)
    shares = shares / max(float(shares.sum()), 1e-300)
    return {"lam": float(best), "q2": float(r2_score(y, pred)), "rmse": _rmse(y, pred),
            "abs_errors": np.abs(np.asarray(pred) - np.asarray(y)).tolist(),
            "weights": {n: float(w) for n, w in zip(names, h)},
            "shares": {n: float(s) for n, s in zip(names, shares)}}


def run_variants(key, variants, force=False, log=_say):
    os.makedirs(RESULTS, exist_ok=True)
    todo = [v for v in variants if force or not os.path.exists(result_file(key, v))]
    if not todo:
        log(f"{key}: already done")
        return
    y, names, Kf, field_names, base, alpha = kernels_of(key, log)
    views = dict(base)
    views.update(pretrained_views(key, names))
    log(f"=== {key}: {len(y)} molecules")
    for v in todo:
        t0 = time.time()
        sel = {n: views[n] for n in VARIANTS[v]}
        out = fit_variant(Kf, field_names, y, sel)
        out.update({"set": key, "variant": v, "n": int(len(y)), "alpha": alpha,
                    "seconds": time.time() - t0, "molecules": list(range(len(y)))})
        with open(result_file(key, v), "w") as fh:
            json.dump(out, fh)
        sh = out["shares"].get("pretrained")
        log(f"  {v:36s} lambda {out['lam']:g}  q2 {out['q2']:+.3f}"
            + (f"  pretrained share {sh:.0%}" if sh is not None else "")
            + f"  ({out['seconds']:.0f} s)")


def run_check(key, log=_say):
    path = os.path.join(RESULTS, f"{key}__check.json")
    if os.path.exists(path):
        return
    y, names, Kf, field_names, base, alpha = kernels_of(key, log)
    views = dict(base)
    views.update(pretrained_views(key, names))

    def cos_mean(Ks):
        Ks = [DV.cosine_normalise(K) for K in Ks if np.mean(np.diag(K)) > 1e-300]
        return sum(Ks) / len(Ks)

    K_f = cos_mean([Kf[i] for i in range(Kf.shape[0])])
    K_fi = cos_mean([Kf[i] for i in range(Kf.shape[0])] + [views["invariant"]])
    K_fg = cos_mean([Kf[i] for i in range(Kf.shape[0])] + [views["graph"]])
    out = {"pretrained against fields": DV.kernel_correlation(views["pretrained"], K_f),
           "pretrained against fields + invariant": DV.kernel_correlation(views["pretrained"], K_fi),
           "pretrained against fields + graph": DV.kernel_correlation(views["pretrained"], K_fg),
           "pretrained against invariant": DV.kernel_correlation(views["pretrained"], views["invariant"]),
           "pretrained against graph": DV.kernel_correlation(views["pretrained"], views["graph"]),
           "invariant against fields": DV.kernel_correlation(views["invariant"], K_f),
           "graph against fields": DV.kernel_correlation(views["graph"], K_f),
           "pretrained, mean against sum": DV.kernel_correlation(views["pretrained"],
                                                                 views["pretrained_sum"])}
    json.dump({"set": key, "n": int(len(y)), **out}, open(path, "w"))
    log(f"  {key}: " + ", ".join(f"{k} {v:.2f}" for k, v in list(out.items())[:5]))


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #
def _load(key, variant):
    p = result_file(key, variant)
    return json.load(open(p)) if os.path.exists(p) else None


def paired(key, a, b, draws=2000, seed=0):
    ra, rb = _load(key, a), _load(key, b)
    if ra is None or rb is None:
        return None
    d = np.asarray(ra["abs_errors"], float) - np.asarray(rb["abs_errors"], float)
    rng = np.random.default_rng(seed)
    boot = np.array([np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(draws)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(d.mean()), "low": float(lo), "high": float(hi), "n": int(len(d))}


def _fmt(p, nd=3):
    return "-" if p is None else f"{p['mean']:+.{nd}f} [{p['low']:+.{nd}f}, {p['high']:+.{nd}f}]"


def write_table():
    keys = [k for k in list(SETS) + ["COMPAS-1D"]
            if any(os.path.exists(result_file(k, v)) for v in VARIANTS)]
    L = ["# A pretrained 3D representation as a kernel view (plan item ND8)", "",
         "A Gaussian kernel on the pooled, rotation-invariant hidden states of the potential UMA "
         "(`uma-s-1p2p1`, task `omol`; 384 numbers per molecule), which was trained on other "
         "data and is not trained again, is stacked under the field kernels and gets a weight by "
         "the evidence (plan item E6). The protocol is that of plan item ND7: the weights and "
         "the ridge by the evidence on the whole set, ten folds, the same folds for every "
         "variant. The sets are the eight Sutherland series and 2,000 molecules of COMPAS-1D. "
         "*invariant* is the rotation-invariant autocorrelation kernel of plan item C5, *graph* "
         "the graph neural tangent kernel of plan item ND7.", ""]
    if not keys:
        return "\n".join(L + ["No results yet; run `python benchmarks/run_pretrained.py`."])
    checks = [(k, json.load(open(os.path.join(RESULTS, f"{k}__check.json")))) for k in keys
              if os.path.exists(os.path.join(RESULTS, f"{k}__check.json"))]
    if checks:
        cols = ["pretrained against fields", "pretrained against fields + invariant",
                "pretrained against fields + graph", "pretrained against invariant",
                "pretrained against graph", "invariant against fields", "graph against fields"]
        L += ["## The kernel-correlation check (plan item EC5)", "",
              "The correlation of two kernels over all pairs of two different molecules, after "
              "both are normalised to a diagonal of one. The kernels of the fields and of the "
              "views are summed with equal weights, so no fit enters. A value near one means "
              "that the view adds no new description.", "",
              "| Set | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
        for k, c in checks:
            L.append(f"| {k} | " + " | ".join(f"{c[x]:.3f}" for x in cols) + " |")
        L.append("")
    L += ["## Test R² of every variant", "",
          "Cross-validated $q^2$ from the same ten folds. The last column is the mean over the "
          "eight Sutherland series.", "",
          "| Variant | " + " | ".join(keys) + " | Mean of the Sutherland series |",
          "|---|" + "---:|" * (len(keys) + 1)]
    suth = [i for i, k in enumerate(keys) if k != "COMPAS-1D"]
    for v in VARIANTS:
        vals = []
        for k in keys:
            r = _load(k, v)
            vals.append(np.nan if r is None else r["q2"])
        if all(np.isnan(x) for x in vals):
            continue
        ms = np.nanmean([vals[i] for i in suth]) if suth else float("nan")
        L.append(f"| {v} | " + " | ".join("-" if np.isnan(x) else f"{x:+.3f}" for x in vals)
                 + f" | {ms:+.3f} |")
    pairs = [("fields + pretrained", "fields + invariant"), ("fields + pretrained", "fields"),
             ("fields + pretrained", "fields + graph"),
             ("fields + invariant + pretrained", "fields + invariant"),
             ("fields + graph", "fields + invariant"),
             ("fields + pretrained, sum", "fields + pretrained"),
             ("fields + pretrained, half width", "fields + pretrained"),
             ("fields + pretrained, double width", "fields + pretrained")]
    L += ["", "## Paired differences", "",
          "Difference of the absolute error of the cross-validated predictions on the same "
          "molecules, in units of the activity (for COMPAS-1D in eV), with a 95 % bootstrap "
          "interval over the molecules. A negative value means that the first variant has the "
          "smaller error.", "",
          "| Number | Comparison | " + " | ".join(keys) + " | Sets better | Sets worse |",
          "|---:|---|" + "---:|" * (len(keys) + 2)]
    table = {}
    for i, (a, b) in enumerate(pairs, 1):
        cells, better, worse = [], 0, 0
        for k in keys:
            p = paired(k, a, b)
            table[(a, b, k)] = p
            cells.append(_fmt(p))
            if p and p["high"] < 0:
                better += 1
            if p and p["low"] > 0:
                worse += 1
        L.append(f"| {i} | {a} against {b} | " + " | ".join(cells) + f" | {better} | {worse} |")
    L += ["", "## The share of the pretrained view in the joint kernel", "",
          "The weight times the scale of the term, divided by the sum over the terms.", "",
          "| Set | In fields + pretrained | In fields + invariant + pretrained | Of the "
          "invariant kernel in fields + invariant | Of the graph kernel in fields + graph |",
          "|---|---:|---:|---:|---:|"]
    for k in keys:
        def sh(v, n):
            r = _load(k, v)
            return "-" if r is None else f"{r['shares'].get(n, float('nan')):.0%}"
        L.append(f"| {k} | {sh('fields + pretrained', 'pretrained')} | "
                 f"{sh('fields + invariant + pretrained', 'pretrained')} | "
                 f"{sh('fields + invariant', 'invariant')} | {sh('fields + graph', 'graph')} |")
    L += ["", "## The gate", "",
          "*fields + pretrained* must have a smaller absolute error than *fields + invariant* on "
          "COMPAS-1D and on DHFR, with an interval that excludes zero on both.", "",
          "| Set | Difference of the absolute error | Gate |", "|---|---:|---|"]
    verdict = []
    for k in ("COMPAS-1D", "DHFR"):
        p = table.get(("fields + pretrained", "fields + invariant", k))
        ok = bool(p and p["high"] < 0)
        verdict.append(ok if p else None)
        L.append(f"| {k} | {_fmt(p, 4)} | " + ("not run" if p is None
                                                 else "met" if ok else "not met") + " |")
    L += ["", "The gate is " + ("met." if all(v for v in verdict) else
                              "not met." if None not in verdict else "not yet decided.")]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", action="append", default=[],
                    choices=["dump", "embed", "check", "sutherland", "kernels", "compas"])
    ap.add_argument("--sets", default=None, help="comma-separated Sutherland sets")
    ap.add_argument("--variants", default=None, help="variants separated by ;")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    sets = args.sets.split(",") if args.sets else list(SETS)
    keys = sets if args.sets else sets + ["COMPAS-1D"]
    for stage in args.stage:
        if stage == "dump":
            dump_stage(keys)
        elif stage == "embed":
            embed_stage(keys)
        elif stage == "check":
            for k in keys:
                run_check(k)
        elif stage == "sutherland":
            for k in sets:
                run_variants(k, list(VARIANTS), args.force)
        elif stage == "kernels":
            kernels_stage()
        elif stage == "compas":
            run_variants("COMPAS-1D", args.variants.split(";") if args.variants
                         else list(COMPAS_VARIANTS), args.force)
    if args.report or not args.stage:
        text = write_table()
        os.makedirs(RESULTS, exist_ok=True)
        with open(os.path.join(RESULTS, "table.md"), "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
