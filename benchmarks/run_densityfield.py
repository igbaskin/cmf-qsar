#!/usr/bin/env python
"""
A density field from GFN2-xTB as a sixth field: plan item ND10.

The electrostatic field of CMF puts a point charge on every atom. A point charge cannot show the
electron density between two atoms, in a bond or in the pi cloud of a ring. Item ND10 asks whether a
field made from the electron density helps. ``cmfqsar/densityfield.py`` runs GFN2-xTB, reads its
orbitals, and divides the electrons over *sites*: the atoms and the midpoints of the bonds. The
charge of a bond site is minus the overlap population of the bond (the electrons that the two atoms
share). The sites are Gaussians, so the kernel of the field stays in closed form.

The sets and the protocol
-------------------------
The protocol is that of plan items ND7 and ND8, unchanged: the sets are the eight Sutherland series
and the 2,000 molecules of COMPAS-1D of ND7 (the same molecules, the same geometries); the field
kernels are those of ND8 (the attenuation of a Sutherland series by the evidence of the five fields
on the whole series, 0.1 for COMPAS-1D); the weights of the fields and the ridge are chosen by the
evidence on the whole set; the predictions come from the same ten folds for every variant; and a
paired difference of the absolute error has a 95 % bootstrap interval over the molecules. The
density field is built at the attenuation of the set and gets its own weight like any other field.
Its width was not tuned.

The variants (every one is a ridge regression on one joint kernel)
------------------------------------------------------------------
    fields                           the fields of ND8: five fields on a Sutherland series (with the
                                     charges of the file); on COMPAS-1D the steric field, the
                                     charges of GFN2-xTB and two atom-class fields
    fields, xTB charges              a Sutherland series with the electrostatic field built from the
                                     Mulliken charges of the same xtb calculation (on COMPAS-1D the
                                     fields already have them, so this is `fields`)
    fields + density                 the density field (atom sites and bond sites) as one more field
    fields + density, atoms only     one more field with the Mulliken charges on the atoms and no bond
                                     sites: it separates the value of the bond sites from the value
                                     of one more charge field
    fields + density with dipoles    the density field with the atomic dipoles as pairs of charges
    density instead of electrostatic the density field in the place of the electrostatic field
    fields, xTB charges + density    a Sutherland series: the density field beside the xtb charges

The comparisons, named before any run
-------------------------------------
Paired differences of the absolute error on the same molecules; a negative value means that the
first model has the smaller error. The *reference* is `fields, xTB charges` on a Sutherland series
and `fields` on COMPAS-1D, because the density comes from the same xtb calculation as the xTB
charges, and a gain over the point charges of a force field would not show that the density helps.

    1  fields + density against the reference                               the gate of the item
    2  fields + density against fields                                      the point charges of the file
    3  fields + density against fields + density, atoms only                 what the bond sites add
    4  fields + density with dipoles against fields + density                what the dipoles add
    5  density instead of electrostatic against the reference                the replacement test
    6  fields, xTB charges against fields                                    what the xtb charges add
    7  fields, xTB charges + density against fields, xTB charges             density beside the charges

The gate (pass rule)
--------------------
The item continues only if comparison 1 is negative with a 95 % interval that excludes zero on
COMPAS-1D and on DHFR. DHFR is named before any run because it is the series that the other items
of this part use as the gate series. Plan item ND10 names "the Sutherland sets where the xTB
charges helped"; none of the eight series has a resolved gain from the xtb charges in item D3 (the
largest median change is +0.012 in q2, on DHFR), so every series is a set of the item and DHFR is
its gate series. A molecule for which xtb does not converge is left out of every variant of its set
(one is known: a doubly charged anion of THER); the kernels of the others are unchanged by that. The density field replaces the electrostatic field only if comparison 5 is
negative with an interval that excludes zero on every set; otherwise it is a sixth field. If the gate is not met,
rule 5 of the development plan applies: the module stays in the program as a research tool,
the result is recorded, and nothing else is built on it.

Usage
-----
    python benchmarks/run_densityfield.py --stage quantum     # xtb on every molecule (needs xtb)
    python benchmarks/run_densityfield.py --stage fit
    python benchmarks/run_densityfield.py --report            # results/densityfield/table.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from rdkit import RDLogger  # noqa: E402

from cmfqsar import densityfield as DF  # noqa: E402
from cmfqsar.fields import AtomTable, FieldSet, FieldSpec, MoleculeFields  # noqa: E402
from cmfqsar.model import CMFModel  # noqa: E402
import run_pretrained as RP  # noqa: E402
from run_errorpred import SETS as SUTHERLAND, _choose, _kernels  # noqa: E402

RDLogger.DisableLog("rdApp.*")

RESULTS = os.path.join(HERE, "results", "densityfield")
CACHE = os.path.join(HERE, "cache", "densityfield")
GATE_SETS = ("COMPAS-1D", "DHFR")
ALL_SETS = tuple(SUTHERLAND) + ("COMPAS-1D",)

FIELDS = "fields"
XTB = "fields, xTB charges"
DENSITY = "fields + density"
ATOMS = "fields + density, atoms only"
DIPOLES = "fields + density with dipoles"
REPLACE = "density instead of electrostatic"
XTB_DENSITY = "fields, xTB charges + density"
VARIANTS = (FIELDS, XTB, DENSITY, ATOMS, DIPOLES, REPLACE, XTB_DENSITY)
#: variants that need the electrostatic field of the file (a Sutherland series only)
SUTHERLAND_ONLY = (XTB, XTB_DENSITY)

#: number, first model, second model (a function of the set), what it asks
COMPARISONS = (
    (1, DENSITY, "reference", "the gate of the item"),
    (2, DENSITY, FIELDS, "against the point charges of the file"),
    (3, DENSITY, ATOMS, "what the bond sites add"),
    (4, DIPOLES, DENSITY, "what the dipoles add"),
    (5, REPLACE, "reference", "the replacement test"),
    (6, XTB, FIELDS, "what the xtb charges add"),
    (7, XTB_DENSITY, XTB, "density beside the xtb charges"),
)
DRAWS = 2000


def _say(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def reference(key):
    """The model that comparisons 1 and 5 use as the point-charge reference of a set."""
    return FIELDS if key == "COMPAS-1D" else XTB


def variants_of(key):
    return [v for v in VARIANTS if not (key == "COMPAS-1D" and v in SUTHERLAND_ONLY)]


def result_file(key, variant):
    slug = variant.replace(" ", "_").replace(",", "").replace("+", "plus")
    return os.path.join(RESULTS, f"{key}__{slug}.json")


def job_dir(key, index):
    return os.path.join(CACHE, key, f"{index:05d}")


# ------------------------------------------------------------------------------- the quantum stage
def quantum_stage(keys, jobs=6, log=_say):
    """GFN2-xTB on every molecule of the sets; the populations are kept beside the jobs."""
    for key in keys:
        _y, mols, names, _t, _f, _m = RP._molecules_only(key)
        t0 = time.time()
        failed = []

        def one(i):
            try:
                DF.populations_of(mols[i], names[i], job_dir(key, i))
                return None
            except Exception as exc:                   # a failed molecule is reported
                return (i, names[i], f"{type(exc).__name__}: {exc}")

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for k, out in enumerate(pool.map(one, range(len(mols)))):
                if out is not None:
                    failed.append(out)
                if (k + 1) % 250 == 0:
                    log(f"  {key}: {k + 1} of {len(mols)} molecules")
        log(f"{key}: {len(mols)} molecules, {len(failed)} failed, {time.time() - t0:.0f} s")
        for f in failed[:10]:
            log(f"    {f}")
        os.makedirs(RESULTS, exist_ok=True)
        with open(os.path.join(RESULTS, f"failed_{key}.json"), "w") as fh:
            json.dump(failed, fh)


def excluded(key):
    """The indices of the molecules of a set for which xtb gave no density; they are left out
    of every variant of the set, so that all variants have the same molecules."""
    path = os.path.join(RESULTS, f"failed_{key}.json")
    if not os.path.exists(path):
        return []
    return sorted(int(f[0]) for f in json.load(open(path)))


def load_populations(key, mols):
    return [DF.populations_of(m, "", job_dir(key, i)) for i, m in enumerate(mols)]


# ---------------------------------------------------------------------------------- the kernels
def site_kernel(coords, charges, alpha):
    """The cosine-normalised Gaussian kernel of one field whose atoms are `coords` with `charges`."""
    mfs = []
    for k, (c, q) in enumerate(zip(coords, charges)):
        n = len(c)
        mfs.append(MoleculeFields(name=f"m{k}", coords=np.asarray(c, float),
                                  weights=np.asarray(q, float)[:, None], radii=np.ones(n),
                                  symbols=["X"] * n, atom_types=["X"] * n,
                                  bonds=np.zeros((0, 2), int), charges=np.asarray(q, float)))
    fs = FieldSet(specs=[FieldSpec(name="density", kind="gauss", alpha=float(alpha))],
                  charge_model="gasteiger", cif_scheme="pbh")
    model = CMFModel(fieldset=fs, method="krr", normalize=True)
    return np.asarray(model.prepare_training_kernels(AtomTable.from_molecules(mfs)), float)[0]


def base_kernels(key, log=_say):
    """(y, names, mols, Kf, field names, alpha): the field kernels of ND8 for a set."""
    path = os.path.join(CACHE, f"kernels_{key}.npz")
    y, mols, names, _t, _f, _m = RP._molecules_only(key)
    if key == "COMPAS-1D":
        # the field kernels of ND8 (kept in benchmarks/cache/pretrained; built there if missing)
        yk, names_k, Kf, field_names, _views, alpha = RP.kernels_of(key, log)
        if [str(n) for n in names_k] != list(names):
            raise SystemExit("the kernels of ND8 belong to other molecules")
        return y, names, mols, Kf, list(field_names), float(alpha)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        return y, names, mols, z["Kf"], [str(n) for n in z["fields"]], float(z["alpha"])
    t0 = time.time()
    _y, _m2, _n2, table, _fs, _meta = RP.load_set(key)
    cache = _kernels(table)
    alpha, _lam = _choose(cache, y, np.arange(len(y)))
    Kf = cache[alpha][0]
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, Kf=Kf, fields=np.array(RP.FIELDS), alpha=alpha)
    log(f"  {key}: field kernels in {time.time() - t0:.0f} s (attenuation {alpha:g})")
    return y, names, mols, Kf, list(RP.FIELDS), float(alpha)


def electrostatic_index(fields):
    return fields.index("prop:q_xtb") if "prop:q_xtb" in fields else fields.index("electrostatic")


def derived_kernels(key, mols, alpha, log=_say, index=None):
    """The kernels that the variants add or substitute, from the stored populations."""
    index = range(len(mols)) if index is None else index
    pops = [DF.populations_of(m, "", job_dir(key, int(i))) for m, i in zip(mols, index)]
    for m, pop in zip(mols, pops):
        if len(pop.numbers) != m.GetNumAtoms():
            raise SystemExit("the populations and the molecules have different numbers of atoms")
    out = {}
    for tag, dipoles, bonds in (("density", False, True), ("atoms", False, False),
                                ("dipoles", True, True)):
        cs, qs = [], []
        for m, pop in zip(mols, pops):
            bond_list = ([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
                         if bonds else [])
            s = DF.sites(pop, bond_list, dipoles=dipoles)
            cs.append(s.coords)
            qs.append(s.charges)
        out[tag] = site_kernel(cs, qs, alpha)
    out["xtb"] = site_kernel([p.coords for p in pops], [p.mulliken for p in pops], alpha)
    return out


# ----------------------------------------------------------------------------------- one variant
def fit_all(key, force=False, log=_say):
    os.makedirs(RESULTS, exist_ok=True)
    todo = [v for v in variants_of(key) if force or not os.path.exists(result_file(key, v))]
    if not todo:
        log(f"{key}: already done")
        return
    y, names, mols, Kf, fields, alpha = base_kernels(key, log)
    left_out = excluded(key)
    keep = np.array([i for i in range(len(y)) if i not in set(left_out)])
    t0 = time.time()
    kernels = derived_kernels(key, [mols[i] for i in keep], alpha, log, keep)
    # the kernel of a pair of molecules does not depend on the other molecules of the set (every
    # kernel is divided by the norms of its own two molecules), so leaving a molecule out is the
    # same as cutting its row and column; the attenuation stays the one chosen with it
    Kf = np.asarray(Kf)[:, keep][:, :, keep]
    y = np.asarray(y)[keep]
    log(f"=== {key}: {len(y)} molecules ({len(left_out)} left out), attenuation {alpha:g}; "
        f"density kernels in {time.time() - t0:.0f} s")
    e = electrostatic_index(fields)
    swapped = {}
    for tag in ("density", "xtb"):
        K = np.array(Kf)
        K[e] = kernels[tag]
        swapped[tag] = K
    plan = {
        FIELDS: (Kf, fields, {}),
        XTB: (swapped["xtb"], fields, {}),
        DENSITY: (Kf, fields, {"density": kernels["density"]}),
        ATOMS: (Kf, fields, {"density": kernels["atoms"]}),
        DIPOLES: (Kf, fields, {"density": kernels["dipoles"]}),
        REPLACE: (swapped["density"], fields, {}),
        XTB_DENSITY: (swapped["xtb"], fields, {"density": kernels["density"]}),
    }
    for v in todo:
        t1 = time.time()
        K, fn, views = plan[v]
        out = RP.fit_variant(K, fn, y, views)
        out.update({"set": key, "variant": v, "n": int(len(y)), "alpha": alpha,
                    "left_out": [names[i] for i in left_out], "seconds": time.time() - t1})
        with open(result_file(key, v), "w") as fh:
            json.dump(out, fh)
        share = out["shares"].get("density")
        log(f"  {v:34s} lambda {out['lam']:g}  q2 {out['q2']:+.3f}  rmse {out['rmse']:.4f}"
            + (f"  density share {share:.0%}" if share is not None else ""))


# --------------------------------------------------------------------------------------- reports
def _load(key, variant):
    p = result_file(key, variant)
    return json.load(open(p)) if os.path.exists(p) else None


def paired(key, a, b, draws=DRAWS, seed=0):
    ra, rb = _load(key, a), _load(key, b)
    if ra is None or rb is None:
        return None
    d = np.asarray(ra["abs_errors"], float) - np.asarray(rb["abs_errors"], float)
    rng = np.random.default_rng(seed)
    boot = np.array([np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(draws)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(d.mean()), "low": float(lo), "high": float(hi), "n": int(len(d))}


def _fmt(p, nd=3):
    if p is None:
        return "-"
    flag = "" if (p["low"] > 0 or p["high"] < 0) else " (includes zero)"
    return f"{p['mean']:+.{nd}f} [{p['low']:+.{nd}f}, {p['high']:+.{nd}f}]{flag}"


def _sets_with_results():
    return [k for k in ALL_SETS if _load(k, DENSITY) is not None]


def _second(key, which):
    return reference(key) if which == "reference" else which


def write_table():
    keys = _sets_with_results()
    nd = lambda k: 4 if k == "COMPAS-1D" else 3          # noqa: E731
    L = ["# A density field from GFN2-xTB (plan item ND10)", "",
         "The electrons of a GFN2-xTB calculation are divided over sites: the atoms and the midpoints "
         "of the bonds. The charge of a bond site is minus the electrons that the two atoms share. "
         "The sites are Gaussians, so the field is a field of the program. Protocol of plan items "
         "ND7 and ND8: the evidence chooses the weights of the fields and the ridge, every variant "
         "has the same ten folds, and a difference is a paired difference of the absolute error with "
         "a 95 % bootstrap interval over the molecules.", ""]
    L += ["## The gate", "",
          "The item continues only if the density field as a sixth field has a smaller absolute error "
          "than the reference on COMPAS-1D and on DHFR, with an interval that excludes zero on both. "
          "The reference is the fields with the xTB charges (on COMPAS-1D the fields already have "
          "them). The unit of the error is eV on COMPAS-1D and the activity (the negative decimal "
          "logarithm of a concentration) on a series.", "",
          "| Set | Reference | fields + density against the reference | Gate |", "|---|---|---:|---|"]
    gate_ok = True
    for k in GATE_SETS:
        p = paired(k, DENSITY, reference(k))
        ok = p is not None and p["high"] < 0
        gate_ok = gate_ok and ok
        L.append(f"| {k} | {reference(k)} | {_fmt(p, nd(k))} | {'met' if ok else 'not met'} |")
    L += ["", "The gate is " + ("met." if gate_ok else "not met."), ""]
    L += ["## COMPAS-1D" if "COMPAS-1D" in keys else "## COMPAS-1D (not run)", ""]
    if "COMPAS-1D" in keys:
        L += ["2,000 molecules, the gap between the highest occupied and the lowest unoccupied orbital, "
              "in eV.", "", "| Variant | Test R2 (ten folds) | Mean absolute error, eV | Share of the "
              "density field |", "|---|---:|---:|---:|"]
        for v in variants_of("COMPAS-1D"):
            r = _load("COMPAS-1D", v)
            if r is None:
                continue
            share = r["shares"].get("density")
            L.append(f"| {v} | {r['q2']:+.3f} | {np.mean(r['abs_errors']):.4f} | "
                     f"{'-' if share is None else f'{share:.0%}'} |")
        L.append("")
    suth = [k for k in SUTHERLAND if k in keys]
    if suth:
        L += ["## The Sutherland series", "", "Cross-validated R2 over ten folds.", "",
              "| Variant | " + " | ".join(suth) + " | Mean |", "|---|" + "---:|" * (len(suth) + 1)]
        for v in VARIANTS:
            vals = []
            for k in suth:
                r = _load(k, v)
                vals.append(None if r is None else r["q2"])
            if all(x is None for x in vals):
                continue
            ok = [x for x in vals if x is not None]
            L.append(f"| {v} | " + " | ".join("-" if x is None else f"{x:+.3f}" for x in vals)
                     + f" | {np.mean(ok):+.3f} |")
        L.append("")
    L += ["## Paired differences", "",
          "Difference of the absolute error on the same molecules (eV on COMPAS-1D, activity units on "
          "a series), with a 95 % bootstrap interval. A negative value means that the first model has "
          "the smaller error.", ""]
    head = "| Number | Comparison | " + " | ".join(keys) + " | Sets better | Sets worse |"
    L += [head, "|---:|---|" + "---:|" * (len(keys) + 2)]
    for num, a, b, what in COMPARISONS:
        cells, better, worse = [], 0, 0
        for k in keys:
            if a in SUTHERLAND_ONLY and k == "COMPAS-1D":
                cells.append("-")
                continue
            bb = _second(k, b)
            if bb in SUTHERLAND_ONLY and k == "COMPAS-1D":
                cells.append("-")
                continue
            p = paired(k, a, bb)
            cells.append(_fmt(p, nd(k)))
            if p is not None:
                better += p["high"] < 0
                worse += p["low"] > 0
        L.append(f"| {num} | {a} against {'the reference' if b == 'reference' else b} ({what}) | "
                 + " | ".join(cells) + f" | {better} | {worse} |")
    L.append("")
    L += ["## What the evidence gave the density field", "",
          "The share of the joint kernel that the evidence gives to the density field (the sum of the "
          "weights times the scales of the kernels is one).", "",
          "| Variant | " + " | ".join(keys) + " |", "|---|" + "---:|" * len(keys)]
    for v in (DENSITY, ATOMS, DIPOLES, XTB_DENSITY):
        cells = []
        for k in keys:
            r = _load(k, v)
            s = None if r is None else r["shares"].get("density")
            cells.append("-" if s is None else f"{s:.0%}")
        L.append(f"| {v} | " + " | ".join(cells) + " |")
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", action="append", default=[], choices=["quantum", "fit"])
    ap.add_argument("--sets", default=None, help="comma-separated sets")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    keys = args.sets.split(",") if args.sets else list(ALL_SETS)
    for stage in args.stage:
        if stage == "quantum":
            quantum_stage(keys, jobs=args.jobs)
        elif stage == "fit":
            for k in keys:
                fit_all(k, args.force)
    if args.report or not args.stage:
        text = write_table()
        os.makedirs(RESULTS, exist_ok=True)
        with open(os.path.join(RESULTS, "table.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
