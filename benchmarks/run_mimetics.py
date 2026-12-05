#!/usr/bin/env python
"""
Peptide mimetics without aligning whole molecules (plan item MC10).

The 130 decapeptides of ``examples/mittal`` are modelled by no configuration, because no
superposition of a flexible chain is good enough (items C2, C3 and C4). Item MC10 therefore never
aligns whole molecules. The template is the bound conformation of a peptide, taken from a crystal
structure. A candidate is placed in the template frame by a rigid-body search that maximises its
field overlap inside a mask on the side-chain atoms of the template (``cmfqsar.mimetic``).

The published peptide
---------------------
The four residues Ala-Val-Pro-Ile (AVPI) at the start of the Smac protein, bound to the BIR3
domain of XIAP (PDB 1G73, 2.0 A). ChEMBL holds binding measurements of many compounds that
replace the backbone, in 20 or more documents (``benchmarks/prepare_mimetics.py`` makes
``examples/xiap_mimetics``).

Two questions, and the gate, fixed before any score was computed
-----------------------------------------------------------------
**Part A, which scaffold is active.** In every assay with at least 3 active and 3 inactive
compounds (active: an exact value of at most 1,000 nM; inactive: a value, exact or a limit, of at
least 5,000 nM), the compounds are ranked by the masked cosine to the template. The measure is
the area under the ROC curve (AUC) of each assay; its mean over the assays is the result. Two
intervals decide, both 95 % bootstrap intervals over documents (documents are resampled, not
compounds, because the compounds of one document are one series):

* A1: the interval of the mean AUC of the masked cosine lies wholly above 0.5;
* A2: the interval of the difference (masked cosine minus the whole-molecule cosine of the same
  code with the mask on every template atom) lies wholly above zero.

**Part B, which restriction is better.** Pairs of a flexible compound and its analogue with one
ring more, found by the rule of item MC9 (``cmfqsar.restriction.matched_pairs``), inside one
assay and with exact values. The predictor is the change of the Boltzmann-weighted mean masked
cosine of the conformations, from the flexible member to the restricted one. The result is the
Spearman rank correlation of the predictor with the measured gain in pActivity (9 - log10 of the
value in nM). B1: its interval, resampled over documents, lies wholly above zero. The rule that
MC9 used as the reference of rule 1 is reported next to it: the number of rotatable bonds that
the ring closure removed.

The gate of MC10 is met if A1, A2 and B1 are all true. A part whose interval lies wholly below
its bound is reported as failed; an interval that contains the bound is not decided. The item
expects peptides to stay hard, so a failure is a result.

Two things this test cannot show
--------------------------------
The compounds of ChEMBL were made by chemists who knew the bound conformation, so they resemble
the template more than a random set of compounds would; the masked cosine can only be asked to
rank them. And the template is one conformation of the peptide in the complex with one protein;
a mimetic that binds in another way would be ranked low by it.

Usage
-----
    python benchmarks/prepare_mimetics.py
    python benchmarks/run_mimetics.py --stage score --jobs 20    # 6 hours in the last run (634 compounds)
    python benchmarks/run_mimetics.py --stage analyse
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

EXAMPLES = os.path.join(ROOT, "examples", "xiap_mimetics")
CACHE = os.path.join(HERE, "cache", "mc10")
RESULTS = os.path.join(HERE, "results", "mimetics")

AVPI_SMILES = "C[C@H](N)C(=O)N[C@@H](C(C)C)C(=O)N1CCC[C@H]1C(=O)N[C@@H]([C@@H](C)CC)C=O"
ALPHA = 0.3
N_CONFORMERS = 30
ACTIVE_NM = 1000.0
INACTIVE_NM = 5000.0
MIN_EACH = 3
RUNS = 2000


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def read_records() -> list:
    return list(csv.DictReader(open(os.path.join(EXAMPLES, "records.csv"), encoding="utf-8")))


def canonical(smiles: str) -> str:
    """The largest fragment, as canonical SMILES (a hydrochloride is its base)."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    frags = Chem.GetMolFrags(m, asMols=True)
    m = max(frags, key=lambda f: f.GetNumHeavyAtoms())
    return Chem.MolToSmiles(m)


def assays(records: list) -> dict:
    """{(document, assay): [record, ...]} with the compound written as its largest fragment."""
    out = defaultdict(list)
    for r in records:
        r = dict(r)
        r["can"] = canonical(r["smiles"])
        out[(r["document"], r["assay"])].append(r)
    return out


def classes(rows: list):
    """(smiles, label) of the compounds that are active (1) or inactive (0) in one assay."""
    out = {}
    for r in rows:
        v, lim = float(r["value_nM"]), int(r["limit"])
        if not lim and v <= ACTIVE_NM:
            out[r["can"]] = 1
        elif v >= INACTIVE_NM:
            out[r["can"]] = 0
    return out


def part_a_sets(by: dict) -> dict:
    out = {}
    for key, rows in by.items():
        lab = classes(rows)
        n1 = sum(lab.values())
        if n1 >= MIN_EACH and len(lab) - n1 >= MIN_EACH:
            out[key] = lab
    return out


def p_activity(nm: float) -> float:
    return 9.0 - float(np.log10(nm))


def part_b_pairs(by: dict) -> list:
    """Pairs of the MC9 rule, in every assay with at least six compounds with exact values."""
    from rdkit import Chem
    from cmfqsar.restriction import matched_pairs
    out = []
    for key, rows in sorted(by.items()):
        exact = {}
        for r in rows:
            if not int(r["limit"]):
                exact.setdefault(r["can"], []).append(float(r["value_nM"]))
        if len(exact) < 6:
            continue
        smi = sorted(exact)
        mols = [Chem.MolFromSmiles(s) for s in smi]
        y = [p_activity(float(np.exp(np.mean(np.log(exact[s]))))) for s in smi]
        for p in matched_pairs(mols, y, smi, timeout=1):
            out.append({"document": key[0], "assay": key[1], "flexible": smi[p.flexible],
                        "restricted": smi[p.restricted], "gain": p.gain,
                        "rotatable_removed": p.rotatable_removed})
    return out


# --------------------------------------------------------------------------- #
# Stage score
# --------------------------------------------------------------------------- #


def score_one(smiles: str) -> dict:
    """Score one compound. The template is built here, so that a worker process needs no shared state."""
    import sys as _sys
    _sys.path.insert(0, ROOT)
    from rdkit import Chem
    from cmfqsar.fields import FieldSet
    from cmfqsar.mimetic import score_molecule, templates_from_pdb
    mol = Chem.MolFromSmiles(smiles)
    try:
        fs = FieldSet.create(physchem=["electrostatic", "steric", "hydrophobic", "hba", "hbd"],
                             alpha=ALPHA, charge_model="gasteiger")
        tmpl = templates_from_pdb(os.path.join(EXAMPLES, "template.pdb"), AVPI_SMILES, fs)
        sc = score_molecule(tmpl, mol, smiles, n_conformers=N_CONFORMERS)
    except Exception as e:                           # noqa: BLE001 - a compound that fails is reported
        return {"error": str(e)[:200]}
    out = {}
    for arm, s in sc.items():
        out[arm] = {"best": s.best.cosine, "coverage": s.best.coverage, "plain": s.best.plain_cosine,
                    "mean": s.mean_cosine(), "cosines": [round(float(c), 4) for c in s.cosines],
                    "energies": [None if np.isnan(e) else round(float(e), 3) for e in s.energies]}
    out["conformers"] = sc["masked"].n_conformers
    return out


def wanted(by: dict, pairs: list) -> list:
    keep = set()
    for lab in part_a_sets(by).values():
        keep |= set(lab)
    for p in pairs:
        keep.add(p["flexible"])
        keep.add(p["restricted"])
    return sorted(keep)


def stage_score(jobs: int, limit: int = 0) -> None:
    from joblib import Parallel, delayed
    os.makedirs(CACHE, exist_ok=True)
    by = assays(read_records())
    pairs_path = os.path.join(CACHE, "pairs.json")
    if os.path.exists(pairs_path):
        pairs = json.load(open(pairs_path))
    else:
        pairs = part_b_pairs(by)
        json.dump(pairs, open(pairs_path, "w"))
    todo = wanted(by, pairs)
    path = os.path.join(CACHE, "scores.json")
    done = json.load(open(path)) if os.path.exists(path) else {}
    todo = [s for s in todo if s not in done]
    if limit:
        todo = todo[:limit]
    print(f"{len(done)} scored, {len(todo)} to do, {len(pairs)} pairs", flush=True)
    chunk = max(jobs * 2, 8)
    for k in range(0, len(todo), chunk):
        part = todo[k:k + chunk]
        res = Parallel(n_jobs=jobs)(delayed(score_one)(s) for s in part)
        for s, r in zip(part, res):
            done[s] = r
        json.dump(done, open(path, "w"))
        print(f"  {len(done)} done", flush=True)


# --------------------------------------------------------------------------- #
# Stage analyse
# --------------------------------------------------------------------------- #


def auc(scores, labels) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(labels, scores))


def tanimoto_to_template(smiles: str) -> float:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    a = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(AVPI_SMILES), 2, 2048)
    b = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smiles), 2, 2048)
    return float(DataStructs.TanimotoSimilarity(a, b))


def heavy(smiles: str) -> int:
    from rdkit import Chem
    return Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()


def cluster_bootstrap(values: dict, runs: int = RUNS, seed: int = 0):
    """Mean over clusters of per-cluster lists, with a 95 % interval from resampling clusters."""
    keys = sorted(values)
    flat = [np.mean(values[k]) for k in keys]
    rng = np.random.default_rng(seed)
    means = [np.mean([flat[i] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(runs)]
    return float(np.mean(flat)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def spearman(x, y) -> float:
    from scipy.stats import spearmanr
    r = spearmanr(x, y).statistic
    return float(r) if np.isfinite(r) else 0.0


def pair_bootstrap(rows: list, pred_key: str, runs: int = RUNS, seed: int = 0):
    """Spearman correlation of a predictor with the gain; documents are resampled."""
    docs = sorted({r["document"] for r in rows})
    by_doc = {d: [r for r in rows if r["document"] == d] for d in docs}
    full = spearman([r[pred_key] for r in rows], [r["gain"] for r in rows])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(runs):
        pick = [by_doc[docs[i]] for i in rng.integers(0, len(docs), len(docs))]
        sample = [r for grp in pick for r in grp]
        if len(sample) > 3:
            vals.append(spearman([r[pred_key] for r in sample], [r["gain"] for r in sample]))
    return full, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def answer(lo: float, hi: float, bound: float) -> str:
    if lo > bound:
        return "met"
    if hi < bound:
        return "failed"
    return "not decided"


def stage_analyse() -> dict:
    by = assays(read_records())
    scores = json.load(open(os.path.join(CACHE, "scores.json")))
    pairs = json.load(open(os.path.join(CACHE, "pairs.json")))
    bad = [s for s, v in scores.items() if "error" in v]
    arms = {
        "masked cosine": lambda s: scores[s]["masked"]["best"],
        "masked cosine, Boltzmann mean": lambda s: scores[s]["masked"]["mean"],
        "masked coverage": lambda s: scores[s]["masked"]["coverage"],
        "whole-molecule cosine": lambda s: scores[s]["whole"]["best"],
        "Tanimoto to AVPI (Morgan fingerprint)": lambda s: tanimoto_to_template(s),
        "number of heavy atoms": lambda s: float(heavy(s)),
    }
    a_sets = part_a_sets(by)
    per = defaultdict(lambda: defaultdict(list))        # arm -> document -> [auc of assays]
    rows_a = []
    for (doc, assay), lab in sorted(a_sets.items()):
        smi = [s for s in lab if s in scores and "error" not in scores[s]]
        y = [lab[s] for s in smi]
        if sum(y) < MIN_EACH or len(y) - sum(y) < MIN_EACH:
            continue
        row = {"document": doc, "assay": assay, "n": len(smi), "active": int(sum(y))}
        for name, f in arms.items():
            row[name] = auc([f(s) for s in smi], y)
            per[name][doc].append(row[name])
        rows_a.append(row)
    summary = {name: cluster_bootstrap(per[name]) for name in arms}
    diff = defaultdict(list)
    for r in rows_a:
        diff[r["document"]].append(r["masked cosine"] - r["whole-molecule cosine"])
    d_whole = cluster_bootstrap(diff)
    diff2 = defaultdict(list)
    for r in rows_a:
        diff2[r["document"]].append(r["masked cosine"] - r["Tanimoto to AVPI (Morgan fingerprint)"])
    d_tan = cluster_bootstrap(diff2)
    a1 = answer(summary["masked cosine"][1], summary["masked cosine"][2], 0.5)
    a2 = answer(d_whole[1], d_whole[2], 0.0)
    # part B
    rows_b = []
    for p in pairs:
        a, b = p["flexible"], p["restricted"]
        if a not in scores or b not in scores or "error" in scores[a] or "error" in scores[b]:
            continue
        rows_b.append({"document": p["document"], "assay": p["assay"], "gain": p["gain"],
                       "d_mean": scores[b]["masked"]["mean"] - scores[a]["masked"]["mean"],
                       "d_best": scores[b]["masked"]["best"] - scores[a]["masked"]["best"],
                       "d_whole_mean": scores[b]["whole"]["mean"] - scores[a]["whole"]["mean"],
                       "rotatable": float(p["rotatable_removed"])})
    predictors = {"change of the Boltzmann-weighted mean masked cosine": "d_mean",
                  "change of the best masked cosine": "d_best",
                  "change of the Boltzmann-weighted mean whole-molecule cosine": "d_whole_mean",
                  "rotatable bonds removed (the reference of item MC9)": "rotatable"}
    corr = {name: pair_bootstrap(rows_b, key) for name, key in predictors.items()} if rows_b else {}
    b_name = "change of the Boltzmann-weighted mean masked cosine"
    b1 = answer(corr[b_name][1], corr[b_name][2], 0.0) if corr else "not decided"
    met = a1 == "met" and a2 == "met" and b1 == "met"
    doc = {"alpha": ALPHA, "conformers": N_CONFORMERS, "active_nM": ACTIVE_NM,
           "inactive_nM": INACTIVE_NM, "assays": rows_a, "arms": summary,
           "difference_to_whole": d_whole, "difference_to_tanimoto": d_tan,
           "pairs_used": len(rows_b), "pair_documents": len({r["document"] for r in rows_b}),
           "correlations": corr, "answers": {"A1": a1, "A2": a2, "B1": b1},
           "gate_met": bool(met), "failed_compounds": len(bad)}
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(doc, open(os.path.join(RESULTS, "mimetics.json"), "w", encoding="utf-8"), indent=1)
    print(report())
    return doc


def report(results: str = RESULTS) -> str:
    doc = json.load(open(os.path.join(results, "mimetics.json"), encoding="utf-8"))
    lines = ["# Peptide mimetics of the Smac peptide, scored against the bound peptide (plan item MC10)", "",
             "The template is the conformation of Ala-Val-Pro-Ile bound to the BIR3 domain of XIAP "
             "(PDB 1G73). A compound is placed in its frame by a rigid-body search over its "
             "conformations that maximises the field overlap inside a mask on the side-chain atoms of "
             "the template. No model is fitted and no whole molecule is aligned.", "",
             "## Part A: which compounds are active", "",
             f"Assays with at least {MIN_EACH} active (at most {ACTIVE_NM:g} nM) and {MIN_EACH} inactive "
             f"(at least {INACTIVE_NM:g} nM) compounds: {len(doc['assays'])}, from "
             f"{len({r['document'] for r in doc['assays']})} documents. The measure is the area under the "
             "ROC curve (AUC; 0.5 is no better than chance, 1 is a perfect ranking), the mean over "
             "documents, with a 95 % interval from resampling documents.", "",
             "| Ranking by | Mean AUC | Interval |", "|---|---:|---|"]
    for name, (m, lo, hi) in doc["arms"].items():
        lines.append(f"| {name} | {m:.3f} | {lo:.3f} to {hi:.3f} |")
    d = doc["difference_to_whole"]
    t = doc["difference_to_tanimoto"]
    lines += ["", f"Masked cosine minus whole-molecule cosine: {d[0]:+.3f} ({d[1]:+.3f} to {d[2]:+.3f}). "
              f"Masked cosine minus fingerprint similarity: {t[0]:+.3f} ({t[1]:+.3f} to {t[2]:+.3f}).", "",
              "| Document | Assay | Compounds | Active | Masked cosine AUC | Whole-molecule cosine AUC | "
              "Fingerprint AUC |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in doc["assays"]:
        lines.append(f"| {r['document']} | {r['assay']} | {r['n']} | {r['active']} | "
                     f"{r['masked cosine']:.3f} | {r['whole-molecule cosine']:.3f} | "
                     f"{r['Tanimoto to AVPI (Morgan fingerprint)']:.3f} |")
    lines += ["", "## Part B: which restriction is better", "",
              f"Pairs of a compound and its analogue with one ring more (the rule of item MC9), in one "
              f"assay, with exact values: {doc['pairs_used']} pairs from {doc['pair_documents']} documents. "
              "The measure is the Spearman rank correlation of the predictor with the gain in pActivity, "
              "with a 95 % interval from resampling documents.", "",
              "| Predictor | Spearman correlation | Interval |", "|---|---:|---|"]
    for name, (m, lo, hi) in doc["correlations"].items():
        lines.append(f"| {name} | {m:+.3f} | {lo:+.3f} to {hi:+.3f} |")
    a = doc["answers"]
    lines += ["", "## The gate", "",
              "| Test | Answer |", "|---|---|",
              f"| A1: the AUC of the masked cosine is above 0.5 | {a['A1']} |",
              f"| A2: the masked cosine beats the whole-molecule cosine | {a['A2']} |",
              f"| B1: the change of the mean masked cosine predicts the gain of a ring closure | {a['B1']} |",
              f"| Gate of item MC10 (all three) | {'met' if doc['gate_met'] else 'not met'} |", "",
              "Rule: a test is met if its interval lies wholly above its bound (0.5 for A1, zero for "
              "A2 and B1), failed if wholly below, and not decided if it contains the bound.", ""]
    return "\n".join(lines)


def write_table() -> str:
    text = report()
    with open(os.path.join(RESULTS, "table.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--stage", default="analyse", choices=("score", "analyse"))
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="score only this many new compounds")
    a = ap.parse_args(argv)
    if a.stage == "score":
        stage_score(a.jobs, a.limit)
    else:
        stage_analyse()
        write_table()
    return 0


if __name__ == "__main__":
    sys.exit(main())
