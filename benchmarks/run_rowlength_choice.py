#!/usr/bin/env python
"""
Keep the row length or divide it out: a wider ridge grid, and the choice made by cross-validation
(the companion of tutorial 36).

`run_rowlength.py` (plan item M15, the manual section "What the row length is worth, and when the
division helps") compared four ways of treating the length of a feature row in the invariant
kernel, and the manual drew one rule from it: correlate the row length with the target, keep the
length when the correlation is large, divide it out when it is small. Two things were not checked
there, and this script checks them on the same samples and folds.

1. **The edge of the ridge grid.** On the hop sample the ridge value 1, the largest of that grid
   (1e-6 to 1), was chosen in 10 of 10 outer folds by the arm that keeps the length, and in 4 of
   10 by the arm that divides it out. A ridge at the edge of its grid can decide a comparison, so
   every series is fitted again with the grid 1e-8 to 100.
2. **A cheap way to decide.** The one-number rule needs a threshold that the manual does not
   give. The cheap alternative needs no threshold: offer both kernels, the divided one and the
   kept one, to the inner cross-validation that already chooses the setting and the ridge inside
   each training part, and let it choose. That is the third arm here, "chosen inside the training
   part". It costs one more search and no new idea.

The arms, on the same samples, folds and ridge grid:

    the length divided out            the kernel as the program builds it: the reference
    the length kept                   the same kernel without the division (divided by its own
                                      mean diagonal, one constant for the whole matrix)
    chosen inside the training part   both kernels offered; the inner cross-validation picks
                                      one, with its setting and ridge, in every outer fold

The series are four of the five of `run_rowlength.py`, fitted the way that script fits them:
the lithium sites (one compound held out), the single-atom catalysts (four targets, three
designs), the hop sample of BT7 (three descriptions, ten folds that hold out whole structures)
and the beta-cyclodextrin guests (ten random folds). The defect series is left out: its ridge
grid (1e-8 to 0.1, `run_2dmd.LAMS`) is its own, and one run takes an hour.

Usage
-----
    python benchmarks/run_rowlength_choice.py --lithium --sac --molecules   # about 15 minutes
    python benchmarks/run_rowlength_choice.py --hops                        # about 30 minutes
    python benchmarks/run_rowlength_choice.py --report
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

import run_rowlength as RL  # noqa: E402

RESULTS = os.path.join(HERE, "results", "rowlength_choice")
STORED = RL.RESULTS

ARM_OUT = RL.ARM_OUT
ARM_KEPT = RL.ARM_KEPT
ARM_CHOSEN = "chosen inside the training part"
ARMS = (ARM_OUT, ARM_KEPT, ARM_CHOSEN)

#: the ridge grid of run_rowlength.py (1e-6 to 1), widened by two values at each end
WIDE_LAMS = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
#: the threshold of the one-number rule that the report tries (the manual names none)
RULE_THRESHOLD = 0.5
SEED = 0
BOOTSTRAP = 1000
STAGES = ("lithium", "sac", "hops", "molecules")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def path(name: str) -> str:
    return os.path.join(RESULTS, name)


def save(obj, name: str) -> None:
    os.makedirs(RESULTS, exist_ok=True)
    with open(path(name), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, separators=(",", ":"), default=RL._default)
        fh.write("\n")


def families(settings) -> tuple:
    """The divided and the kept family of `run_rowlength.arm_families`, and their union."""
    fams, lengths = RL.arm_families(settings, weights=())
    union = {f"divided, {k}": K for k, K in fams[ARM_OUT].items()}
    union.update({f"kept, {k}": K for k, K in fams[ARM_KEPT].items()})
    return {ARM_OUT: fams[ARM_OUT], ARM_KEPT: fams[ARM_KEPT], ARM_CHOSEN: union}, lengths


def edge_counts(chosen: Sequence, lams: Sequence[float] = WIDE_LAMS) -> dict:
    """How often the lowest and the highest ridge of the grid were chosen."""
    vals = [float(c["lam"]) for c in chosen]
    return {"folds": len(vals), "at_low": int(sum(v == lams[0] for v in vals)),
            "at_high": int(sum(v == lams[-1] for v in vals))}


def _record(series: str, descriptor: str, target: str, design: str, arm: str, q2: float,
            rmse: float, mae: float, chosen: List[dict], predicted) -> dict:
    return {"series": series, "descriptor": descriptor, "target": target, "design": design,
            "arm": arm, "q2": float(q2), "rmse": float(rmse), "mae": float(mae),
            "chosen": chosen, "edges": edge_counts(chosen),
            "kept_share": float(np.mean([c["setting"].startswith("kept") for c in chosen]))
            if arm == ARM_CHOSEN else None,
            "predicted": [None if not np.isfinite(v) else round(float(v), 5)
                          for v in np.asarray(predicted, float)]}


# --------------------------------------------------------------------------------- the series


def lithium_run(args) -> dict:
    import run_sites as S5
    from cmfqsar import sites as S
    from cmfqsar.localenv import paired_interval
    from cmfqsar.periodic import crystal_fields, inorganic_fieldset
    from run_litraj import nested_result

    structures, targets, names = S5.lithium_targets(log)
    fs = inorganic_fieldset(["Li", "B", "P", "O"], charge_model="file")
    crystals = [crystal_fields(a, fs, n) for a, n in zip(structures, names)]
    settings = {}
    for r_max in S5.CUTOFFS:
        spec = S5.spec_for(r_max)
        settings[f"r={r_max:g} A"] = (S.site_features(crystals, targets, spec), spec.n_bins, None)
    fams, lengths = families(settings)
    y = np.asarray(targets.y, float)
    out = {"series": "lithium", "n": len(y), "rows": [], "pairs": [],
           "lengths": {k: RL.length_summary(v, y) for k, v in lengths.items()}}
    res = {}
    for arm in ARMS:
        r, picked = nested_result(fams[arm], targets, len(names), args.seed, arm, lams=WIDE_LAMS)
        res[arm] = r
        out["rows"].append(_record("lithium", "site profile (M5)", "site energy", "", arm, r.q2,
                                   r.error, r.mae, picked, r.predicted))
        log(f"  lithium {arm}: q2 {r.q2:+.3f} {picked}")
    for a, b in ((ARM_KEPT, ARM_OUT), (ARM_CHOSEN, ARM_OUT), (ARM_CHOSEN, ARM_KEPT)):
        d, lo, hi = paired_interval(res[a], res[b], targets, runs=args.bootstrap, seed=args.seed)
        out["pairs"].append({"descriptor": "site profile (M5)", "target": "site energy",
                             "design": "", "a": a, "b": b, "diff": d, "low": lo, "high": hi})
    return out


def sac_run(args) -> dict:
    import run_sac as R
    import run_sites as S5
    from cmfqsar import sites as S

    data = R.load_set(log)
    sites = [R._metal_index(a) for a in data.structures]
    fs = R.fieldset_for("classic", data.metals)
    crystals = R.crystals_for(data, fs)
    index = S.one_site_targets(sites, np.zeros(len(data)), [c.n_atoms for c in crystals],
                               name="binding")
    settings = {}
    for r_max in S5.CUTOFFS:
        spec = S5.spec_for(r_max)
        settings[f"r={r_max:g} A"] = (S.site_features(crystals, index, spec), spec.n_bins, None)
    fams, lengths = families(settings)
    out = {"series": "sac", "n": len(data), "rows": [], "pairs": [], "lengths": {}}
    for adsorbate, target in zip(R.ADSORBATES, R.TARGETS):
        out["lengths"][target] = {k: RL.length_summary(v, data.dE[adsorbate])
                                  for k, v in lengths.items()}
    for design in ("random", "metal-out", "motif-out"):
        for adsorbate, target in zip(R.ADSORBATES, R.TARGETS):
            y = data.dE[adsorbate]
            res = {}
            for arm in ARMS:
                r = R.cross_validate(arm, fams[arm], y, design, target, data, seed=args.seed,
                                     lams=WIDE_LAMS)
                res[arm] = r
                picked = [{"setting": c[0], "lam": float(c[1])} for c in r.chosen]
                out["rows"].append(_record("sac", "site profile (M5)", target, design, arm, r.q2,
                                           r.rmse, r.mae, picked, r.predicted))
                log(f"  sac {design} {target} {arm}: q2 {r.q2:+.3f}")
            for a, b in ((ARM_KEPT, ARM_OUT), (ARM_CHOSEN, ARM_OUT), (ARM_CHOSEN, ARM_KEPT)):
                d, lo, hi = R.bootstrap_difference(y, res[a].predicted, res[b].predicted,
                                                   runs=args.bootstrap, seed=args.seed)
                out["pairs"].append({"descriptor": "site profile (M5)", "target": target,
                                     "design": design, "a": a, "b": b, "diff": d, "low": lo,
                                     "high": hi})
    return out


def hops_run(args) -> dict:
    from cmfqsar.hops import hop_count_features, hop_types
    from cmfqsar.localenv import LOCAL_SPEC, local_features, paired_interval
    from run_hops import fieldset_for, site_pair_features
    from run_litraj import PREPARED, load_prepared, nested_result

    hs, _ = load_prepared(PREPARED, 0)
    fs = fieldset_for(hs, "file")
    crystals = hs.crystals(fs)
    t = hs.targets()
    y = np.asarray(t.y, float)
    rho, r_max, site_r = 0.25, 6.0, 6.0             # the settings of run_rowlength.py
    envs = hs.environments(crystals, rows=t.atom, rho=rho, r_max=r_max)
    types = hop_types(envs, min_atoms=20)
    descriptors = {
        "counts about the midpoint": {"counts": (hop_count_features(envs, types), 1, None)},
        "the two end sites (M5)": {f"r={site_r:g} A":
                                   (site_pair_features(hs, crystals, t.atom, site_r), 1, None)},
        "the hop environment (BT7)": {f"rho={rho:g}":
                                      (local_features(envs), LOCAL_SPEC.n_bins, None)},
    }
    out = {"series": "hops", "n": len(y), "rows": [], "pairs": [], "lengths": {}}
    for descriptor, settings in descriptors.items():
        fams, lengths = families(settings)
        out["lengths"][descriptor] = {k: RL.length_summary(v, y) for k, v in lengths.items()}
        res = {}
        for arm in ARMS:
            t0 = time.time()
            r, picked = nested_result(fams[arm], t, args.folds, args.seed, arm, lams=WIDE_LAMS)
            res[arm] = r
            out["rows"].append(_record("hops", descriptor, "barrier", "", arm, r.q2, r.error,
                                       r.mae, picked, r.predicted))
            log(f"  hops {descriptor} {arm}: q2 {r.q2:+.3f}, ridges "
                f"{sorted(c['lam'] for c in picked)} ({time.time() - t0:.0f} s)")
        for a, b in ((ARM_KEPT, ARM_OUT), (ARM_CHOSEN, ARM_OUT), (ARM_CHOSEN, ARM_KEPT)):
            d, lo, hi = paired_interval(res[a], res[b], t, runs=args.bootstrap, seed=args.seed)
            out["pairs"].append({"descriptor": descriptor, "target": "barrier", "design": "",
                                 "a": a, "b": b, "diff": d, "low": lo, "high": hi})
    return out


def molecules_run(args) -> dict:
    from sklearn.model_selection import KFold

    from cmfqsar.dataio import load_dataset
    from cmfqsar.fields import FieldSet, build_fields
    from cmfqsar.invariant import AutocorrelationSpec, feature_matrix
    import run_cyclodextrin as C

    ds = load_dataset(os.path.join(ROOT, "examples", "cyclodextrin", "beta_cyclodextrin.csv"))
    y = np.asarray(ds.activity, float)
    ok = np.isfinite(y)
    mols = [m for m, g in zip(ds.mols, ok) if g]
    names = [n for n, g in zip(ds.names, ok) if g]
    y = y[ok]
    fs = FieldSet.create(physchem=C.FIELDS, alpha=0.5, charge_model="gasteiger",
                         param_scheme="rdkit")
    mf = [build_fields(m, fs, n) for m, n in zip(mols, names)]
    settings = {}
    for width in (0.5, 0.75, 1.0):                  # the widths of run_rowlength.py
        spec = AutocorrelationSpec(step=width, sigma=width)
        settings[f"width {width:g} A"] = (feature_matrix(mf, spec), spec.n_bins, None)
    fams, lengths = families(settings)
    out = {"series": "molecules", "n": len(y), "rows": [], "pairs": [],
           "lengths": {k: RL.length_summary(v, y) for k, v in lengths.items()}}
    splits = list(KFold(n_splits=args.folds, shuffle=True, random_state=args.seed).split(y))
    res = {}
    for arm in ARMS:
        r = RL.nested_on_splits(fams[arm], y, splits, lams=WIDE_LAMS, seed=args.seed)
        res[arm] = r
        out["rows"].append(_record("molecules", "whole-molecule autocorrelation", "log K", "",
                                   arm, r["q2"], r["rmse"], r["mae"], r["chosen"],
                                   r["predicted"]))
        log(f"  molecules {arm}: q2 {r['q2']:+.3f}")
    for a, b in ((ARM_KEPT, ARM_OUT), (ARM_CHOSEN, ARM_OUT), (ARM_CHOSEN, ARM_KEPT)):
        d, lo, hi = RL.paired_q2_difference(y, res[a]["predicted"], res[b]["predicted"],
                                            runs=args.bootstrap, seed=args.seed)
        out["pairs"].append({"descriptor": "whole-molecule autocorrelation", "target": "log K",
                             "design": "", "a": a, "b": b, "diff": d, "low": lo, "high": hi})
    return out


# --------------------------------------------------------------------------------- the report


def _cases(docs: Dict[str, dict]) -> List[dict]:
    """One case per (series, description, target, design), with its three arms and pairs."""
    cases = {}
    for s, doc in docs.items():
        for r in doc["rows"]:
            key = (s, r["descriptor"], r["target"], r["design"])
            cases.setdefault(key, {"series": s, "descriptor": r["descriptor"],
                                   "target": r["target"], "design": r["design"], "arms": {},
                                   "pairs": {}})["arms"][r["arm"]] = r
        for p in doc["pairs"]:
            key = (s, p["descriptor"], p["target"], p["design"])
            cases[key]["pairs"][(p["a"], p["b"])] = p
        for key, c in cases.items():
            if key[0] != s:
                continue
            if s == "sac":
                L = doc["lengths"][c["target"]]
            elif s == "hops":
                L = doc["lengths"][c["descriptor"]]
            else:
                L = doc["lengths"]
            rs = [v["pearson"] for v in L.values()]
            c["pearson"] = (min(rs), max(rs))
    return list(cases.values())


def _stored_q2() -> Dict[tuple, float]:
    """q2 of the divided and the kept arm in run_rowlength.py (the grid to 1)."""
    out = {}
    for s in STAGES:
        p = os.path.join(STORED, f"{s}.json")
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        for r in doc["rows"]:
            desc = r.get("descriptor", "")
            if s == "sac":
                desc = "site profile (M5)"
            out[(s, desc, r.get("target", ""), r.get("design", "") or "", r["arm"])] = r["q2"]
    return out


def verdict(p: dict) -> str:
    if p["low"] > 0:
        return "better"
    if p["high"] < 0:
        return "worse"
    return "inside"


def summary(docs: Dict[str, dict]) -> dict:
    """Per case: which fixed arm is better, what the rule says, what the inner choice gave."""
    rows = []
    for c in _cases(docs):
        kept_vs_out = c["pairs"][(ARM_KEPT, ARM_OUT)]
        chosen_vs_out = c["pairs"][(ARM_CHOSEN, ARM_OUT)]
        chosen_vs_kept = c["pairs"][(ARM_CHOSEN, ARM_KEPT)]
        r_abs = max(abs(c["pearson"][0]), abs(c["pearson"][1]))
        rule = ARM_KEPT if r_abs >= RULE_THRESHOLD else ARM_OUT
        better = {"better": ARM_KEPT, "worse": ARM_OUT}.get(verdict(kept_vs_out))
        rows.append({
            "series": c["series"], "descriptor": c["descriptor"], "target": c["target"],
            "design": c["design"], "pearson": list(c["pearson"]),
            "q2": {a: c["arms"][a]["q2"] for a in ARMS},
            "edges": {a: c["arms"][a]["edges"] for a in ARMS},
            "kept_share": c["arms"][ARM_CHOSEN]["kept_share"],
            "kept_minus_divided": kept_vs_out, "chosen_minus_divided": chosen_vs_out,
            "chosen_minus_kept": chosen_vs_kept,
            "better_fixed_arm": better, "rule": rule,
            "rule_q2": c["arms"][rule]["q2"],
            "rule_right": None if better is None else rule == better,
            "chosen_worse_than_better_arm": None if better is None else verdict(
                chosen_vs_kept if better == ARM_KEPT else chosen_vs_out) == "worse"})
    return {"rule_threshold": RULE_THRESHOLD, "lams": list(WIDE_LAMS), "cases": rows,
            "policies": policies(rows)}


#: the ways to decide that the report compares, each a function of one case
POLICIES = {
    "always divide (the default)": lambda c: c["q2"][ARM_OUT],
    "always keep": lambda c: c["q2"][ARM_KEPT],
    f"the rule at a correlation of {RULE_THRESHOLD:g}": lambda c: c["rule_q2"],
    "chosen inside the training part": lambda c: c["q2"][ARM_CHOSEN],
}
#: the groups of cases: the small catalyst series against the two large series
GROUPS = {
    "all cases": lambda c: c["series"] != "lithium",
    "sac (139 catalysts)": lambda c: c["series"] == "sac",
    "hops and molecules (1,162 to 1,801 samples)": lambda c: c["series"] in ("hops", "molecules"),
}


def policies(rows: List[dict]) -> Dict[str, Dict[str, dict]]:
    """What each way to decide loses against the better of the two fixed arms, case by case.

    The better arm is known only afterwards, so it is a bound, not a method. The lithium series
    is left out: with three outer folds it has no interval and its inner search is unreliable.
    """
    out = {}
    for g, sel in GROUPS.items():
        cs = [c for c in rows if sel(c)]
        best = np.array([max(c["q2"][ARM_OUT], c["q2"][ARM_KEPT]) for c in cs])
        out[g] = {}
        for name, f in POLICIES.items():
            loss = best - np.array([f(c) for c in cs])
            out[g][name] = {"cases": len(cs), "mean_loss": float(loss.mean()),
                            "largest_loss": float(loss.max()),
                            "cases_losing_over_0.02": int(np.sum(loss > 0.02))}
    return out


def report(out: str = "") -> str:
    docs = {}
    for s in STAGES:
        if os.path.isfile(path(f"{s}.json")):
            with open(path(f"{s}.json"), encoding="utf-8") as fh:
                docs[s] = json.load(fh)
    summ = summary(docs)
    stored = _stored_q2()
    L = ["# Keep the row length or divide it out: the ridge grid to 100, and the choice made by "
         "cross-validation (tutorial 36)", "",
         "Every case is one series, description, target and design of `run_rowlength.py`, on its "
         "samples and folds, with the ridge grid widened from 1e-6-1 to 1e-8-100. q2 is the "
         "cross-validated coefficient of determination. The differences have a 95 % bootstrap "
         "interval; \"inside\" means the interval includes zero.", "",
         "## q2 of the three arms", "",
         "| Series | Description | Target | Design | Divided out | Kept | Chosen inside the "
         "training part | Share of folds that chose kept | Divided out, grid to 1 | Kept, grid "
         "to 1 |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in summ["cases"]:
        key = (c["series"], c["descriptor"], c["target"], c["design"])
        old = [stored.get(key + (a,)) for a in (ARM_OUT, ARM_KEPT)]
        L.append("| %s | %s | %s | %s | %+.3f | %+.3f | %+.3f | %.0f %% | %s | %s |" % (
            c["series"], c["descriptor"], c["target"], c["design"] or "-",
            c["q2"][ARM_OUT], c["q2"][ARM_KEPT], c["q2"][ARM_CHOSEN], 100 * c["kept_share"],
            "-" if old[0] is None else "%+.3f" % old[0],
            "-" if old[1] is None else "%+.3f" % old[1]))
    L += ["", "## The differences", "",
          "| Series | Description | Target | Design | Length against the target (Pearson) | "
          "Kept minus divided | Chosen minus divided | Chosen minus kept |",
          "|---|---|---|---|---|---|---|---|"]
    fmt = lambda p: "%+.3f [%+.3f, %+.3f]" % (p["diff"], p["low"], p["high"])  # noqa: E731
    for c in summ["cases"]:
        L.append("| %s | %s | %s | %s | %+.2f to %+.2f | %s | %s | %s |" % (
            c["series"], c["descriptor"], c["target"], c["design"] or "-", c["pearson"][0],
            c["pearson"][1], fmt(c["kept_minus_divided"]), fmt(c["chosen_minus_divided"]),
            fmt(c["chosen_minus_kept"])))
    decided = [c for c in summ["cases"] if c["better_fixed_arm"] is not None]
    right = sum(bool(c["rule_right"]) for c in decided)
    chosen_bad = sum(bool(c["chosen_worse_than_better_arm"]) for c in decided)
    L += ["", "## The two ways to decide", "",
          f"A case is decided where the interval of kept minus divided excludes zero: "
          f"{len(decided)} of {len(summ['cases'])} cases. The one-number rule keeps the length "
          f"where the largest absolute correlation over the settings is at least "
          f"{RULE_THRESHOLD:g}. It names the better arm in {right} of the {len(decided)} decided "
          f"cases. The choice inside the training part is worse than the better fixed arm, "
          f"beyond its interval, in {chosen_bad} of them.", "",
          "| Series | Description | Target | Design | Better fixed arm | The rule says | Rule "
          "right | Chosen inside the training part, against the better arm |",
          "|---|---|---|---|---|---|---|---|"]
    for c in decided:
        p = c["chosen_minus_kept"] if c["better_fixed_arm"] == ARM_KEPT else \
            c["chosen_minus_divided"]
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            c["series"], c["descriptor"], c["target"], c["design"] or "-",
            c["better_fixed_arm"], c["rule"], "yes" if c["rule_right"] else "no", fmt(p)))
    L += ["", "## What each way to decide loses", "",
          "The loss is the q2 of the better of the two fixed arms (known only afterwards) minus "
          "the q2 the way to decide reaches, case by case. The lithium series is left out.", "",
          "| Group of cases | Way to decide | Cases | Mean loss in q2 | Largest loss | Cases that "
          "lose more than 0.02 |", "|---|---|---:|---:|---:|---:|"]
    for g, d in summ["policies"].items():
        for name, v in d.items():
            L.append("| %s | %s | %d | %.4f | %.3f | %d |" % (
                g, name, v["cases"], v["mean_loss"], v["largest_loss"],
                v["cases_losing_over_0.02"]))
    L += ["", "## The ridge at the edges of the grid", "",
          "Outer folds whose chosen ridge is the lowest (1e-8) or the highest (100) of the grid.",
          "", "| Series | Description | Target | Design | Divided out: low / high | Kept: low / "
          "high | Chosen: low / high | Folds |", "|---|---|---|---|---|---|---|---:|"]
    for c in summ["cases"]:
        e = c["edges"]
        L.append("| %s | %s | %s | %s | %d / %d | %d / %d | %d / %d | %d |" % (
            c["series"], c["descriptor"], c["target"], c["design"] or "-",
            e[ARM_OUT]["at_low"], e[ARM_OUT]["at_high"], e[ARM_KEPT]["at_low"],
            e[ARM_KEPT]["at_high"], e[ARM_CHOSEN]["at_low"], e[ARM_CHOSEN]["at_high"],
            e[ARM_OUT]["folds"]))
    text = "\n".join(L) + "\n"
    target = out or path("table.md")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    if not out:
        save(summ, "summary.json")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for s in STAGES:
        ap.add_argument(f"--{s}", action="store_true", help=f"the {s} series")
    ap.add_argument("--report", action="store_true", help="only rebuild the table")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    ap.add_argument("--folds", type=int, default=10)
    args = ap.parse_args(argv)
    for s in STAGES:
        if getattr(args, s):
            log(f"=== {s} ===")
            t0 = time.time()
            doc = globals()[f"{s}_run"](args)
            doc["minutes"] = round((time.time() - t0) / 60, 1)
            save(doc, f"{s}.json")
            log(f"  {s}: {doc['minutes']} minutes")
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
