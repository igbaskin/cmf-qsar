#!/usr/bin/env python
"""
A model of the measured conductivity of lithium electrolytes on CALiSol-23 (plan item BT9, the
route without simulation, first half).

The question
------------
`run_measured_route.py` showed that the salt diffusion coefficient of an electrolyte can be written
from its measured conductivity at room temperature.  For an electrolyte that nobody has measured,
the conductivity has to be predicted.  CALiSol-23 holds 13,825 measured conductivities (38 solvents,
14 lithium salts, 27 papers; CC BY 4.0).  It has only 178 solvent compositions, and 26 of the 38
solvents come from one paper each, so a split of the single points says nothing.  Two questions are
asked, each with whole groups held out:

  new composition   the solvents are known, their mixture is new: the 178 compositions in 5 folds,
                    3 repeats
  new solvent       every point that contains one solvent is held out, for each solvent that has at
                    least 3 compositions, at least 50 points and less than half of all points

The data
--------
Points with a conductivity above 0, a temperature from 243.15 to 333.15 K and a concentration from
0.2 to 2.5 (mol/kg or mol/L, as given).  The target is the natural logarithm of the conductivity in
mS/cm.  The file mixes two units of concentration and three kinds of solvent share (by weight, by
volume, by mole); they are not converted, and every model gets the unit and the kind as inputs.

The models
----------
One method for all: gradient-boosted trees (scikit-learn, HistGradientBoostingRegressor) with
fixed settings and no tuning.  They differ in what they know of the solvents:

  conditions      temperature, concentration, its unit, the kind of share, the salt (one column
                  per salt)
  composition     conditions + the 38 solvent shares
  counts          conditions + 16 counts of the solvent molecules, averaged with the shares: the
                  eight counts of the melting-point benchmark (molecular weight, donors, acceptors,
                  rotatable bonds, rings, aromatic rings, polar surface area, fraction of sp3
                  carbons) and the numbers of C, O, N, S, F, Cl, P and Si atoms
  fields          conditions + 8 numbers from the molecular fields of the solvents, averaged with
                  the shares: the rotation-invariant autocorrelation of the five fields
                  (electrostatic, steric, hydrophobic, acceptor, donor; width 0.5 A, up to 12 A,
                  scaled per channel, not cosine-normalised), reduced to its first 8 principal
                  components over the 38 solvents
  fields + counts conditions + both

The principal components use the structures of all 38 solvents, also of a held-out one; they use no
conductivity.  One conformer per solvent (ETKDG + MMFF94).

READING RULE AND EXPECTATIONS (written before any model was fitted)
-------------------------------------------------------------------
The error of a group (a composition or a solvent) is the mean absolute error of ln(conductivity)
over its held-out points; a model is scored by the mean over the groups, so that every group
counts once.  Differences between two models get a 95 % bootstrap interval over the groups.
"Usable for the route" means a mean error of 0.2 or less (a factor 1.22): the route to the
diffusion coefficient spends the rest of the tolerance of the cell on the ratio.  One description
"is better" than another when its error is at least 5 % lower and the interval of the difference
is below 0.
  1. New composition: the composition model is usable (0.2 or less).
  2. New composition: neither counts nor fields is better than the composition.
  3. New solvent: no model is usable.
  4. New solvent: counts and fields are both better than the conditions alone.
  5. New solvent: fields are not better than counts, and fields + counts is not better than counts.
  6. Control: with the single points split at random (5 folds), the error of the composition
     model is less than half of its error for a new composition.

Result of the run
-----------------
Expectations 3, 4 and 5 held; 1, 2 and 6 failed.  No model is usable: the best error is 0.312 for a
new composition (counts) and 0.473 for a new solvent (counts).  Counts are better than the shares
for a new composition (-0.060, interval -0.107 to -0.015), and so are the fields.  Fields equal
counts for a new solvent (+0.006, -0.088 to +0.094).  The random split gives 0.219, which is 0.59
of the error for a new composition and not less than half.

Usage
-----
    python benchmarks/prepare_calisol.py --fetch      # 2.9 MB, once
    python benchmarks/run_calisol.py                  # a few minutes, then the table
    python benchmarks/run_calisol.py --report
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

RESULTS = os.path.join(HERE, "results", "calisol")
CALISOL = os.path.join(HERE, "cache", "calisol23", "download", "calisol23.csv")
SEED = 20261221
T_RANGE = (243.15, 333.15)
C_RANGE = (0.2, 2.5)
FOLDS, REPEATS = 5, 3
MIN_COMPOSITIONS, MIN_POINTS, MAX_SHARE = 3, 50, 0.5
USABLE = 0.2
BETTER = 0.05
FIELDS = ["electrostatic", "steric", "hydrophobic", "hba", "hbd"]
SIGMA, D_MAX, COMPONENTS = 0.5, 12.0, 8
ELEMENTS = ("C", "O", "N", "S", "F", "Cl", "P", "Si")
MODELS = ("conditions", "composition", "counts", "fields", "fields + counts")
TREES = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20,
             l2_regularization=1.0, early_stopping=False, random_state=SEED)

#: the structures of the 38 solvents, by the column names of the file.  "TFP" is read as
#: tris(2,2,2-trifluoroethyl) phosphate, "2-Glyme" to "4-Glyme" as diglyme to tetraglyme,
#: "Ethylmonoglyme" as 1,2-diethoxyethane, "Ethyldiglyme" as bis(2-ethoxyethyl) ether and
#: "Propylsulfone" as dipropyl sulfone.
SMILES = {
    "EC": "C1COC(=O)O1", "PC": "CC1COC(=O)O1", "DMC": "COC(=O)OC", "EMC": "CCOC(=O)OC",
    "DEC": "CCOC(=O)OCC", "DME": "COCCOC", "DMSO": "CS(C)=O", "AN": "CC#N",
    "MOEMC": "COCCOC(=O)OC", "TFP": "O=P(OCC(F)(F)F)(OCC(F)(F)F)OCC(F)(F)F", "EA": "CCOC(C)=O",
    "MA": "COC(C)=O", "FEC": "FC1COC(=O)O1", "DOL": "C1COCO1", "2-MeTHF": "CC1CCCO1",
    "DMM": "COCOC", "Freon 11": "FC(Cl)(Cl)Cl", "Methylene chloride": "ClCCl", "THF": "C1CCOC1",
    "Toluene": "Cc1ccccc1", "Sulfolane": "O=S1(=O)CCCC1", "2-Glyme": "COCCOCCOC",
    "3-Glyme": "COCCOCCOCCOC", "4-Glyme": "COCCOCCOCCOCCOC",
    "3-Me-2-Oxazolidinone": "CN1CCOC1=O", "3-MeSulfolane": "CC1CCS(=O)(=O)C1",
    "Ethyldiglyme": "CCOCCOCCOCC", "DMF": "CN(C)C=O", "Ethylbenzene": "CCc1ccccc1",
    "Ethylmonoglyme": "CCOCCOCC", "Benzene": "c1ccccc1", "g-Butyrolactone": "O=C1CCCO1",
    "Cumene": "CC(C)c1ccccc1", "Propylsulfone": "CCCS(=O)(=O)CCC",
    "Pseudocumeme": "Cc1ccc(C)c(C)c1", "TEOS": "CCO[Si](OCC)(OCC)OCC",
    "m-Xylene": "Cc1cccc(C)c1", "o-Xylene": "Cc1ccccc1C",
}


def log(msg: str) -> None:
    print(msg, flush=True)


def load(path: str = CALISOL) -> dict:
    """The points of the file inside the ranges, with the composition of each as a group."""
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        solvents = list(reader.fieldnames[8:])
        for r in reader:
            try:
                k, T, c = float(r["k"]), float(r["T"]), float(r["c"])
            except ValueError:
                continue
            if not (k > 0 and T_RANGE[0] <= T <= T_RANGE[1] and C_RANGE[0] <= c <= C_RANGE[1]):
                continue
            share = [float(r[s] or 0.0) for s in solvents]
            rows.append((np.log(k), T, c, r["salt"].strip(), r["c units"].strip(),
                         r["solvent ratio type"].strip(), share, r["doi"]))
    missing = [s for s in solvents if s not in SMILES]
    if missing:
        raise KeyError(f"no structure for the solvents {missing}")
    X = np.array([r[6] for r in rows])
    salts = sorted({r[3] for r in rows})
    kinds = sorted({r[5] for r in rows})
    cond = np.column_stack(
        [[r[1] for r in rows], [r[2] for r in rows],
         [float(r[4] == "mol/kg") for r in rows]]
        + [[float(r[5] == k) for r in rows] for k in kinds]
        + [[float(r[3] == s) for r in rows] for s in salts])
    comp = np.array(["|".join(f"{v:.4f}" for v in row) for row in X])
    return {"y": np.array([r[0] for r in rows]), "conditions": cond, "shares": X,
            "solvents": solvents, "composition": comp, "salts": salts,
            "doi": np.array([r[7] for r in rows])}


def molecules(solvents):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    out = []
    for s in solvents:
        m = Chem.AddHs(Chem.MolFromSmiles(SMILES[s]))
        if AllChem.EmbedMolecule(m, randomSeed=SEED) != 0:
            raise RuntimeError(f"no conformer for {s}")
        AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
        m.SetProp("_Name", s)
        out.append(m)
    return out


def count_table(mols) -> np.ndarray:
    """The 16 counts of each solvent molecule."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
    rows = []
    for mh in mols:
        m = Chem.RemoveHs(mh)
        atoms = [a.GetSymbol() for a in m.GetAtoms()]
        rows.append([Descriptors.MolWt(m), Lipinski.NumHDonors(m), Lipinski.NumHAcceptors(m),
                     rdMolDescriptors.CalcNumRotatableBonds(m), rdMolDescriptors.CalcNumRings(m),
                     rdMolDescriptors.CalcNumAromaticRings(m), rdMolDescriptors.CalcTPSA(m),
                     rdMolDescriptors.CalcFractionCSP3(m)]
                    + [float(atoms.count(e)) for e in ELEMENTS])
    return np.array(rows)


def field_table(mols) -> np.ndarray:
    """The first principal components of the invariant field rows of the solvent molecules."""
    from cmfqsar.fields import FieldSet, build_fields
    from cmfqsar.invariant import AutocorrelationSpec, block_sizes, channel_scale, feature_matrix
    fs = FieldSet.create(physchem=FIELDS, alpha=1.0, charge_model="gasteiger",
                         param_scheme="rdkit")
    mfs = [build_fields(m, fs, m.GetProp("_Name")) for m in mols]
    spec = AutocorrelationSpec(d_max=D_MAX, step=SIGMA, sigma=SIGMA)
    F = np.asarray(feature_matrix(mfs, spec, fieldset=fs), float)
    if not np.all(np.isfinite(F)):
        raise RuntimeError("a field row is not finite")
    blocks = block_sizes(spec, len(fs.specs))
    scale = np.asarray(channel_scale(F, spec.n_bins, blocks=blocks), float)
    width = np.repeat(scale, blocks) if scale.shape[0] == len(blocks) else scale
    Z = F / np.maximum(width, 1e-300)
    Z = Z - Z.mean(axis=0)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    return U[:, :COMPONENTS] * s[:COMPONENTS]


def descriptions(d: dict) -> dict:
    mols = molecules(d["solvents"])
    counts = d["shares"] @ count_table(mols)
    fields = d["shares"] @ field_table(mols)
    c = d["conditions"]
    return {"conditions": c, "composition": np.hstack([c, d["shares"]]),
            "counts": np.hstack([c, counts]), "fields": np.hstack([c, fields]),
            "fields + counts": np.hstack([c, fields, counts])}


def fit_predict(X, y, train, test) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(**TREES).fit(X[train], y[train]).predict(X[test])


def group_errors(err: np.ndarray, groups: np.ndarray) -> dict:
    return {str(g): float(np.mean(err[groups == g])) for g in np.unique(groups)}


def new_composition(d: dict, D: dict) -> dict:
    """Per composition, the error of each model with that composition held out (mean of repeats)."""
    comps = np.unique(d["composition"])
    rng = np.random.default_rng(SEED)
    total = {m: {c: 0.0 for c in comps} for m in MODELS}
    for _ in range(REPEATS):
        order = rng.permutation(len(comps))
        for fold in np.array_split(order, FOLDS):
            test = np.isin(d["composition"], comps[fold])
            for m in MODELS:
                err = np.abs(fit_predict(D[m], d["y"], ~test, test) - d["y"][test])
                for c, e in group_errors(err, d["composition"][test]).items():
                    total[m][c] += e / REPEATS
    return total


def eligible_solvents(d: dict) -> list:
    out = []
    for j, s in enumerate(d["solvents"]):
        has = d["shares"][:, j] > 0
        if (len(np.unique(d["composition"][has])) >= MIN_COMPOSITIONS and has.sum() >= MIN_POINTS
                and has.mean() < MAX_SHARE):
            out.append(s)
    return out


def new_solvent(d: dict, D: dict) -> dict:
    out = {m: {} for m in MODELS}
    info = {}
    for s in eligible_solvents(d):
        test = d["shares"][:, d["solvents"].index(s)] > 0
        info[s] = {"points": int(test.sum()),
                   "compositions": int(len(np.unique(d["composition"][test]))),
                   "papers": int(len(np.unique(d["doi"][test])))}
        for m in MODELS:
            out[m][s] = float(np.mean(np.abs(fit_predict(D[m], d["y"], ~test, test)
                                             - d["y"][test])))
        log(f"  new solvent {s}: " + ", ".join(f"{m} {out[m][s]:.3f}" for m in MODELS))
    return {"errors": out, "solvents": info}


def random_points(d: dict, D: dict) -> float:
    rng = np.random.default_rng(SEED + 1)
    err = np.zeros(len(d["y"]))
    for fold in np.array_split(rng.permutation(len(d["y"])), FOLDS):
        test = np.zeros(len(d["y"]), bool)
        test[fold] = True
        err[test] = np.abs(fit_predict(D["composition"], d["y"], ~test, test) - d["y"][test])
    return float(np.mean(list(group_errors(err, d["composition"]).values())))


def run(results: str = RESULTS) -> dict:
    t0 = time.time()
    d = load()
    D = descriptions(d)
    log(f"{len(d['y'])} points, {len(np.unique(d['composition']))} compositions, "
        f"{len(d['salts'])} salts ({time.time() - t0:.0f} s)")
    out = {"points": int(len(d["y"])), "compositions": int(len(np.unique(d["composition"]))),
           "salts": d["salts"], "spread": float(np.mean(np.abs(d["y"] - np.median(d["y"])))),
           "new_composition": new_composition(d, D)}
    log(f"new composition done ({time.time() - t0:.0f} s)")
    out["new_solvent"] = new_solvent(d, D)
    out["random_points"] = random_points(d, D)
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "calisol.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def difference(a: dict, b: dict, seed: int = SEED) -> dict:
    """Mean of a minus b over the groups, with a 95 % bootstrap interval over the groups."""
    keys = sorted(a)
    x = np.array([a[k] - b[k] for k in keys])
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(4000, len(x)))].mean(axis=1)
    return {"mean": float(x.mean()), "low": float(np.percentile(means, 2.5)),
            "high": float(np.percentile(means, 97.5))}


def better(a: dict, b: dict) -> bool:
    """Is the description with the group errors `a` better than that with `b`, by the rule?"""
    ma, mb = np.mean(list(a.values())), np.mean(list(b.values()))
    return bool(ma <= (1.0 - BETTER) * mb and difference(a, b)["high"] < 0)


def read(o: dict) -> dict:
    res = {}
    for name, errors in (("new_composition", o["new_composition"]),
                         ("new_solvent", o["new_solvent"]["errors"])):
        res[name] = {m: {"mean": float(np.mean(list(errors[m].values()))),
                         "usable": bool(np.mean(list(errors[m].values())) <= USABLE)}
                     for m in MODELS}
    res["pairs"] = {}
    for name, errors, pairs in (
            ("new_composition", o["new_composition"],
             (("counts", "composition"), ("fields", "composition"),
              ("fields + counts", "composition"))),
            ("new_solvent", o["new_solvent"]["errors"],
             (("counts", "conditions"), ("fields", "conditions"), ("fields", "counts"),
              ("fields + counts", "counts"), ("composition", "conditions")))):
        for a, b in pairs:
            res["pairs"][f"{name}|{a}|{b}"] = dict(difference(errors[a], errors[b]),
                                                   better=better(errors[a], errors[b]))
    return res


def report(results: str = RESULTS) -> str:
    with open(os.path.join(results, "calisol.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    v = read(o)
    title = {"new_composition": "a new composition of known solvents",
             "new_solvent": "a new solvent"}
    L = ["# A model of the measured conductivity on CALiSol-23 (BT9, the route without "
         "simulation)", "",
         f"{o['points']} points, {o['compositions']} solvent compositions, {len(o['salts'])} "
         "salts. The error is the mean absolute error of ln(conductivity), first over the "
         "held-out points of a group and then over the groups; 0.2 is a factor 1.22. A model that "
         f"always gives the median has {o['spread']:.2f} over the points. All models are "
         "gradient-boosted trees with the same settings; they differ in what they know of the "
         "solvents.", "",
         "## Error of each model", "",
         "| What the model knows of the solvents | Error, " + title["new_composition"]
         + " | Error, " + title["new_solvent"] + " |", "|---|---|---|"]
    know = {"conditions": "nothing (temperature, concentration and salt only)",
            "composition": "the shares of the 38 solvents",
            "counts": "16 counts of the molecules, averaged with the shares",
            "fields": "8 numbers from the molecular fields, averaged with the shares",
            "fields + counts": "the fields and the counts"}
    for m in MODELS:
        L.append(f"| {know[m]} | {v['new_composition'][m]['mean']:.3f} | "
                 f"{v['new_solvent'][m]['mean']:.3f} |")
    L += ["", f"Usable for the route is {USABLE:g} or less. With the single points split at "
          f"random, the model with the shares has {o['random_points']:.3f}.", "",
          "## Differences between two models", "",
          "| Held out | First model | Second model | Error of the first minus the second | "
          "95 % interval | First is better by the rule |", "|---|---|---|---|---|---|"]
    for key, p in v["pairs"].items():
        name, a, b = key.split("|")
        L.append(f"| {title[name]} | {a} | {b} | {p['mean']:+.3f} | {p['low']:+.3f} to "
                 f"{p['high']:+.3f} | {'yes' if p['better'] else 'no'} |")
    L += ["", "## Each held-out solvent", "",
          "| Solvent | Points | Compositions | Papers | " + " | ".join(MODELS) + " |",
          "|---|---|---|---|" + "---|" * len(MODELS)]
    for s, info in o["new_solvent"]["solvents"].items():
        L.append(f"| {s} | {info['points']} | {info['compositions']} | {info['papers']} | "
                 + " | ".join(f"{o['new_solvent']['errors'][m][s]:.3f}" for m in MODELS) + " |")
    L += ["", f"Run time {o['seconds']:.0f} s.", ""]
    text = "\n".join(L)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    if not a.report:
        run()
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
