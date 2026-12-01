#!/usr/bin/env python
"""
A machine-learned potential as a third source of geometries and charges (plan item ND5)

The five fields are computed from the conformations and the Gasteiger charges that a series
brings. The xTB study of plan item D3 added GFN2 charges and found that they help a minority of
series. Plan item ND5 asks whether the potential UMA (``uma-s-1p2p1``, task ``omol``;
``cmfqsar/mlip.py``) is a better source: it gives forces of density-functional quality on a GPU
in a fraction of a second.

What the potential does not give
--------------------------------
UMA has no output for partial charges (its task ``omol`` has an energy, forces and a stress). So
the charges come from a *readout*: a ridge regression from the 384 invariant features of the
hidden state of an atom (``cmfqsar/pretrained.py``) to a Hirshfeld charge, trained on the ORCA
calculations that the repository holds (338 molecules, 9,481 atoms: ``hammett_qm``,
``phenazine_qm``, the corrosion series and benzimidazole). Its charges are shifted to sum to the
formal charge of the molecule. It is part of this program, not of the potential. Only one
molecule of the training set is charged, and several series here have carboxylates or amidines;
that is a limit of the readout and it is reported, not hidden.

Seven rows, every one a ridge regression on the five fields (the protocol of ``run_xtb.py``:
alpha and lambda by a grid, the same ten folds, charges and geometry as stated)
-------------------------------------------------------------------------------------------
* ``base``           Gasteiger charges, the geometry of the file (the reference of rule 1);
* ``xtb``            GFN2 charges (``q_xtb``) in place of the electrostatic field, same geometry;
                     this is the row that the potential has to beat;
* ``uma_q``          the readout charges (``q_uma``), same geometry. One forward pass of the model;
* ``uma_geom``       Gasteiger charges, the geometry after the relaxation on the potential;
* ``uma_geom_xtb``   GFN2 charges computed on the relaxed geometry;
* ``uma_geom_q``     the readout charges and the relaxed geometry: the full third source.
* ``mmff_geom``       a control that is not part of the gate: Gasteiger charges and a geometry
                     relaxed by the force field MMFF (200 steps), fitted back in the same way.
                     It tells whether any relaxation gives the same change as the potential.

The relaxation (FIRE, at most 150 steps, largest force below 0.05 eV/Å, no atom moves more than
0.1 Å in a step) is the same for every molecule and was fixed before any run. A relaxed molecule is
then fitted back onto its starting positions by a rigid rotation and move over its heavy atoms
(``cmfqsar.mlip.superpose``), so that the series stays superimposed. A molecule whose relaxation
does not converge in 150 steps is kept at the positions it reached, and the share is reported.
The distance of the heavy atoms from the starting positions after the fit is reported for every
series. Every row of one series uses the same molecules: those for which the model and xtb
(on both geometries) succeeded.

The gate (named before any run)
-------------------------------
The plan: the potential becomes a default source only where it beats xTB at a lower cost per
molecule; otherwise it is recorded as a third charge source. Two sources are tested, each
against the ``xtb`` row on each of the eight Sutherland series:

* source A, charges only: ``uma_q`` (cost: one forward pass of the model);
* source B, geometry and charges: ``uma_geom_q`` (cost: the relaxation).

A source **beats xTB on a series** when the 95 % bootstrap interval (2,000 resamples of the
molecules, paired, the interval of rule 4) of its q2 minus the q2 of ``xtb`` lies above zero,
**and** its mean seconds per molecule is lower than the mean seconds per molecule that xtb needs
on the same series. The **gate is met** when a source beats xTB on at least two of the eight
series. If it is met, that source is a default only on those series. If it is not met, the
potential is recorded as a third charge source. The comparison with ``base`` is reported with the
same interval and is not part of the gate.

Stages (the model runs in WSL on the GPU)
-----------------------------------------
    python benchmarks/run_mlip.py --stage dump                      # molecules for the model
    python benchmarks/run_mlip.py --stage relax --sets ACE AChE     # relaxation, WSL
    python benchmarks/run_mlip.py --stage relax --sets train        # features of the 338 molecules
    python benchmarks/run_mlip.py --stage head                      # readout, charges of the series
    python benchmarks/run_mlip.py --stage gain --sets ACE           # the seven rows of one series
    python benchmarks/run_mlip.py --report                          # results/mlip/table.md

The large files (hidden states) stay in ``benchmarks/cache/mlip``; the small files that the
table needs (relaxed positions, charges, the readout) are kept in ``benchmarks/results/mlip``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from rdkit import Chem, RDLogger  # noqa: E402

import run_xtb as RX  # noqa: E402

from cmfqsar import mlip as ML  # noqa: E402

RDLogger.DisableLog("rdApp.*")

RESULTS = os.path.join(HERE, "results", "mlip")
CACHE = os.path.join(HERE, "cache", "mlip")
DATA = os.path.join(ROOT, "examples", "sutherland")
SETS = ["ACE", "AChE", "BZR", "COX2", "DHFR", "GPB", "THER", "THR"]
FIELDS = RX.FIELDS
NO_ELEC = ["steric", "hydrophobic", "hba", "hbd"]
#: (tag, physchem fields, per-atom property fields)
ROWS = [
    ("base", FIELDS, []),
    ("xtb", NO_ELEC, ["q_xtb"]),
    ("uma_q", NO_ELEC, ["q_uma"]),
    ("uma_geom", FIELDS, []),
    ("uma_geom_xtb", NO_ELEC, ["q_xtb"]),
    ("uma_geom_q", NO_ELEC, ["q_uma"]),
    ("mmff_geom", FIELDS, []),         # a control: any relaxation, here by the force field MMFF
]
LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
HEAD_FOLDS = 10
HEAD_SEED = 0
TRAIN_FILES = ["examples/hammett/hammett_qm.sdf", "examples/phenazine/phenazine_qm.sdf",
               "examples/corrosion_fe110/157_benzimidazole_gas_qm.sdf"]
TRAIN_GLOB = "benchmarks/results/corrosion_qm/**/*_qm.sdf"
GATE_SETS_NEEDED = 2


def _say(text):
    print(text, flush=True)


def _wsl_path(p: str) -> str:
    p = os.path.abspath(p).replace("\\", "/")
    return "/mnt/" + p[0].lower() + p[2:] if len(p) > 1 and p[1] == ":" else p


# ---------------------------------------------------------------------------------------------
# the molecules
# ---------------------------------------------------------------------------------------------

def load_set(name):
    """(molecules, names, activities) of one Sutherland series, as run_xtb.py reads it."""
    got = RX.series_of(os.path.join(DATA, f"{name}.sdf"))
    if got is None:
        raise SystemExit(f"{name}: the series could not be read")
    return got


def _source_of(path):
    """The calculation a training file belongs to: hammett, phenazine or corrosion."""
    p = path.replace("\\", "/")
    return "hammett" if "/hammett/" in p else "phenazine" if "/phenazine/" in p else "corrosion"


def training_molecules(with_source=False):
    """[(molecule, Hirshfeld charges)] of the ORCA calculations, one molecule per structure.

    With ``with_source`` every item also carries the name of its calculation.
    """
    files = [os.path.join(ROOT, f) for f in TRAIN_FILES]
    files += sorted(glob.glob(os.path.join(ROOT, TRAIN_GLOB), recursive=True))
    seen, out = set(), []
    for f in files:
        for m in Chem.SDMolSupplier(f, removeHs=False):
            if m is None or not m.HasProp("atom.dprop.q_hirshfeld"):
                continue
            q = np.array(m.GetProp("atom.dprop.q_hirshfeld").split(), float)
            total = sum(a.GetFormalCharge() for a in m.GetAtoms())
            if len(q) != m.GetNumAtoms() or abs(q.sum() - total) > 0.05:
                continue
            smi = Chem.MolToSmiles(Chem.RemoveHs(m))
            if smi in seen:
                continue
            seen.add(smi)
            out.append((m, q, _source_of(f)) if with_source else (m, q))
    return out


def pack(mols, names):
    """The arrays that benchmarks/uma_relax_wsl.py reads."""
    counts, numbers, positions, charges = [], [], [], []
    for m in mols:
        conf = m.GetConformer()
        counts.append(m.GetNumAtoms())
        numbers += [a.GetAtomicNum() for a in m.GetAtoms()]
        positions += [list(conf.GetAtomPosition(i)) for i in range(m.GetNumAtoms())]
        charges.append(sum(a.GetFormalCharge() for a in m.GetAtoms()))
    return dict(names=np.array(list(names)), counts=np.array(counts), numbers=np.array(numbers),
                positions=np.array(positions, float), charges=np.array(charges))


def split(arr, counts):
    ends = np.cumsum(counts)
    return [arr[e - c:e] for c, e in zip(counts, ends)]


def stage_dump(keys=SETS + ["train"]):
    os.makedirs(CACHE, exist_ok=True)
    for key in keys:
        if key == "train":
            tm = training_molecules()
            mols = [m for m, _q in tm]
            names = [f"train{i}" for i in range(len(mols))]
        else:
            mols, names, _y = load_set(key)
        np.savez(os.path.join(CACHE, f"molecules_{key}.npz"), **pack(mols, names))
        _say(f"  {key}: {len(mols)} molecules, {sum(m.GetNumAtoms() for m in mols)} atoms")


def stage_relax(keys):
    """Run the model in WSL: a relaxation for a series, the features alone for the training set."""
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(os.path.join(RESULTS, "relaxed"), exist_ok=True)
    for key in keys:
        out = os.path.join(CACHE, f"{key}_uma.npz")
        if os.path.exists(out):
            _say(f"  {key}: already done")
            continue
        flag = " --features-only" if key == "train" else ""
        cmd = (f"source ~/uma-env/bin/activate && cd {_wsl_path(ROOT)} && python -u "
               f"benchmarks/uma_relax_wsl.py {_wsl_path(os.path.join(CACHE, f'molecules_{key}.npz'))} "
               f"{_wsl_path(out)}{flag}")
        _say(f"  {key}: running the model in WSL")
        r = subprocess.run(["wsl", "-e", "bash", "-lc", cmd], text=True, capture_output=True)
        tail = "\n".join(l for l in r.stdout.splitlines() if "molecules in" in l)
        _say(tail if tail else r.stdout[-400:] + r.stderr[-400:])
        if r.returncode != 0 or not os.path.exists(out):
            raise SystemExit(f"{key}: the relaxation failed\n{r.stderr[-800:]}")
        if key != "train":
            _small_copy(key, out)


def _small_copy(key, big):
    """The part of a relaxation that the table needs, without the hidden states."""
    with np.load(big, allow_pickle=False) as z:
        keep = {k: z[k] for k in z.files if not k.startswith("features")}
    np.savez_compressed(os.path.join(RESULTS, "relaxed", f"{key}.npz"), **keep)


# ---------------------------------------------------------------------------------------------
# the readout of the charges
# ---------------------------------------------------------------------------------------------

def _grouped_folds(n, folds=HEAD_FOLDS, seed=HEAD_SEED):
    order = np.random.RandomState(seed).permutation(n)
    return [np.sort(order[k::folds]) for k in range(folds)]


def _gasteiger(mol):
    m = Chem.Mol(mol)
    Chem.rdPartialCharges.ComputeGasteigerCharges(m)
    return np.array([a.GetDoubleProp("_GasteigerCharge") for a in m.GetAtoms()], float)


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")


def _linear_fit_mae(x, y):
    """MAE of the best straight line y ~ x (a generous reading of a baseline whose scale differs)."""
    A = np.c_[x, np.ones_like(x)]
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(np.mean(np.abs(A @ c - y)))


def stage_head(workdir=os.path.join(RESULTS, "work", "train"), jobs=4):
    os.makedirs(RESULTS, exist_ok=True)
    tm = training_molecules()
    mols = [m for m, _q in tm]
    with np.load(os.path.join(CACHE, "train_uma.npz"), allow_pickle=False) as z:
        counts = z["counts"]
        feats = split(z["features_start"].astype(float), counts)
        err = z["error"]
        t_single = float(np.nanmedian(z["seconds_single"]))
    ok = [i for i in range(len(mols)) if err[i] == "" and np.isfinite(feats[i]).all()]
    _say(f"  {len(ok)} of {len(mols)} training molecules have features")
    totals = np.array([sum(a.GetFormalCharge() for a in m.GetAtoms()) for m in mols])
    X = [feats[i] for i in ok]
    Y = [tm[i][1] for i in ok]
    folds = _grouped_folds(len(ok))
    cv = {}
    for lam in LAMBDAS:
        pred = [None] * len(ok)
        for f in folds:
            tr = np.setdiff1d(np.arange(len(ok)), f)
            head = ML.ChargeHead(lam=lam).fit(np.concatenate([X[i] for i in tr]),
                                              np.concatenate([Y[i] for i in tr]))
            for i in f:
                pred[i] = head.predict(X[i], totals[ok[i]])
        a, b = np.concatenate(pred), np.concatenate(Y)
        cv[lam] = {"mae": float(np.mean(np.abs(a - b))), "r": _corr(a, b), "pred": pred}
        _say(f"  lambda {lam:g}: CV MAE {cv[lam]['mae']:.4f} e, r {cv[lam]['r']:.3f}")
    best = min(LAMBDAS, key=lambda l: cv[l]["mae"])
    # a harder test than ten folds of molecules: leave out a whole calculation (a different
    # kind of molecule, as a series of drug-like ligands is to this training set)
    src = np.array([t[2] for t in training_molecules(with_source=True)])[ok]
    by_source = {}
    for s_name in sorted(set(src)):
        te = np.where(src == s_name)[0]
        tr = np.where(src != s_name)[0]
        if len(te) == 0 or len(tr) < 10:
            continue
        hd = ML.ChargeHead(lam=best).fit(np.concatenate([X[i] for i in tr]),
                                         np.concatenate([Y[i] for i in tr]))
        pa = np.concatenate([hd.predict(X[i], totals[ok[i]]) for i in te])
        pb = np.concatenate([Y[i] for i in te])
        by_source[s_name] = {"molecules": int(len(te)), "atoms": int(len(pb)),
                             "mae": float(np.mean(np.abs(pa - pb))), "r": _corr(pa, pb)}
        _say(f"  left out {s_name}: MAE {by_source[s_name]['mae']:.4f} e, r {by_source[s_name]['r']:.3f}")
    head = ML.ChargeHead(lam=best).fit(np.concatenate(X), np.concatenate(Y))
    head.save(os.path.join(RESULTS, "head.npz"))
    b = np.concatenate(Y)
    a = np.concatenate(cv[best]["pred"])
    # the baselines on the same molecules
    gas = np.concatenate([_gasteiger(mols[i]) for i in ok])
    fin = np.isfinite(gas)               # RDKit gives no Gasteiger charge to a few rare elements
    cfg_mols = [mols[i] for i in ok]
    good, failed, _fresh = RX.annotate(cfg_mols, [f"train{i}" for i in ok], workdir, jobs=jobs)
    xt_rows = [i for i in range(len(ok)) if i in good]
    xtq = np.concatenate([np.array(good[i].GetProp("atom.dprop.q_xtb").split(), float)
                          for i in xt_rows]) if xt_rows else np.array([])
    b_x = np.concatenate([Y[i] for i in xt_rows]) if xt_rows else np.array([])
    el = np.concatenate([[at.GetSymbol() for at in mols[i].GetAtoms()] for i in ok])
    per_el = {}
    for s in sorted(set(el)):
        sel = el == s
        per_el[s] = {"atoms": int(sel.sum()), "mae": float(np.mean(np.abs(a[sel] - b[sel])))}
    summary = {"molecules": len(ok), "atoms": int(len(b)), "lambda": best,
               "cv": {str(l): {"mae": cv[l]["mae"], "r": cv[l]["r"]} for l in LAMBDAS},
               "head": {"mae": float(np.mean(np.abs(a - b))), "r": _corr(a, b)},
               "gasteiger": {"r": _corr(gas[fin], b[fin]), "mae_linear": _linear_fit_mae(gas[fin], b[fin]),
                             "atoms_without_charge": int((~fin).sum())},
               "xtb": ({"r": _corr(xtq, b_x), "mae_linear": _linear_fit_mae(xtq, b_x),
                        "molecules": len(xt_rows)} if len(xtq) else None),
               "per_element": per_el, "leave_one_calculation_out": by_source, "seconds_single_training": t_single,
               "charged_molecules": int(np.sum(totals[ok] != 0)),
               "ridge": "on features standardised on the training atoms"}
    with open(os.path.join(RESULTS, "head.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    _say(f"  head: CV r {summary['head']['r']:.3f}, MAE {summary['head']['mae']:.4f} e; "
         f"Gasteiger r {summary['gasteiger']['r']:.3f}; "
         f"xtb r {summary['xtb']['r'] if summary['xtb'] else float('nan'):.3f}")
    apply_head(head)


def apply_head(head=None, keys=SETS):
    """The readout charges of the atoms of every relaxed series, before and after the relaxation."""
    if head is None:
        head = ML.ChargeHead.load(os.path.join(RESULTS, "head.npz"))
    os.makedirs(os.path.join(RESULTS, "charges"), exist_ok=True)
    for key in keys:
        big = os.path.join(CACHE, f"{key}_uma.npz")
        if not os.path.exists(big):
            continue
        mols, _names, _y = load_set(key)
        with np.load(big, allow_pickle=False) as z:
            counts = z["counts"]
            fs = split(z["features_start"].astype(float), counts)
            fe = split(z["features_end"].astype(float), counts)
            err = z["error"]
        totals = [sum(a.GetFormalCharge() for a in m.GetAtoms()) for m in mols]
        q0, q1 = [], []
        for i in range(len(mols)):
            if err[i] == "" and np.isfinite(fs[i]).all() and np.isfinite(fe[i]).all():
                q0.append(head.predict(fs[i], totals[i]))
                q1.append(head.predict(fe[i], totals[i]))
            else:
                q0.append(np.full(len(fs[i]), np.nan))
                q1.append(np.full(len(fs[i]), np.nan))
        np.savez_compressed(os.path.join(RESULTS, "charges", f"{key}.npz"), counts=counts,
                            q_start=np.concatenate(q0), q_end=np.concatenate(q1))
        _say(f"  {key}: charges of {len(mols)} molecules")


# ---------------------------------------------------------------------------------------------
# the rows
# ---------------------------------------------------------------------------------------------

def _relaxed_molecules(mols, rel):
    """Copies of the molecules at the relaxed positions, fitted back onto the starting ones."""
    counts = rel["counts"]
    pos = split(rel["positions"], counts)
    out, rmsd = [], []
    for m, p in zip(mols, pos):
        p0 = np.array(m.GetConformer().GetPositions(), float)
        heavy = np.array([a.GetAtomicNum() > 1 for a in m.GetAtoms()])
        fitted, r = ML.superpose(p, p0, heavy)
        out.append(ML.with_geometry(m, fitted))
        rmsd.append(r)
    return out, np.array(rmsd)


def _mmff_relaxed(mols, max_iters=200):
    """The control: the same molecules relaxed by MMFF, fitted back like the UMA geometries.

    Returns the molecules (None where MMFF has no parameters) and the heavy-atom distances.
    """
    from rdkit.Chem import rdForceFieldHelpers as FF

    out, rmsd = [], []
    for m in mols:
        try:
            m2 = Chem.Mol(m)
            props = FF.MMFFGetMoleculeProperties(m2)
            if props is None:
                raise ValueError("no MMFF parameters")
            FF.MMFFGetMoleculeForceField(m2, props).Minimize(maxIts=int(max_iters))
            p0 = np.array(m.GetConformer().GetPositions(), float)
            heavy = np.array([a.GetAtomicNum() > 1 for a in m.GetAtoms()])
            fitted, r = ML.superpose(np.array(m2.GetConformer().GetPositions(), float), p0, heavy)
            out.append(ML.with_geometry(m, fitted))
            rmsd.append(r)
        except Exception:
            out.append(None)
            rmsd.append(float("nan"))
    return out, np.array(rmsd)


def _with_charges(mols, q, counts):
    return [ML.annotate_charges(m, c) for m, c in zip(mols, split(q, counts))]


def stage_gain(name, force=False, jobs=4):
    out = os.path.join(RESULTS, "gain", f"{name}.json")
    if os.path.exists(out) and not force:
        _say(f"  {name}: already done")
        return
    mols, names, y = load_set(name)
    rel = dict(np.load(os.path.join(RESULTS, "relaxed", f"{name}.npz"), allow_pickle=False))
    ch = dict(np.load(os.path.join(RESULTS, "charges", f"{name}.npz"), allow_pickle=False))
    relaxed, rmsd = _relaxed_molecules(mols, rel)
    work0 = os.path.join(RX.RESULTS, "work", f"sutherland__{name}")
    work1 = os.path.join(RESULTS, "work", f"{name}_relaxed")
    good0, fail0, fresh0 = RX.annotate(mols, names, work0, jobs=jobs)
    good1, fail1, fresh1 = RX.annotate(relaxed, names, work1, jobs=jobs)
    q0 = _with_charges(mols, ch["q_start"], ch["counts"])
    q1 = _with_charges(relaxed, ch["q_end"], ch["counts"])
    mmff, mmff_rmsd = _mmff_relaxed(mols)
    err = rel["error"]
    keep = [i for i in range(len(mols)) if i in good0 and i in good1 and err[i] == ""
            and mmff[i] is not None
            and np.isfinite(ch["q_start"][np.cumsum(ch["counts"])[i] - ch["counts"][i]:
                                          np.cumsum(ch["counts"])[i]]).all()]
    sets = {"base": mols, "xtb": [good0.get(i) for i in range(len(mols))],
            "uma_q": q0, "uma_geom": relaxed,
            "uma_geom_xtb": [good1.get(i) for i in range(len(mols))], "uma_geom_q": q1,
            "mmff_geom": mmff}
    yk = y[keep]
    nk = [names[i] for i in keep]
    rows = {}
    for tag, physchem, props in ROWS:
        ms = [sets[tag][i] for i in keep]
        q2, rms, alpha, lam, pred = RX.best_over_grid(ms, nk, physchem, props, [], yk)
        rows[tag] = {"q2": q2, "rmse": rms, "alpha": alpha, "lam": lam,
                     "pred": [float(v) for v in pred]}
        _say(f"  {name:6s} {tag:13s} q2 {q2:+.3f}  RMSEcv {rms:.3f}  alpha {alpha:g} lambda {lam:g}")
    for tag in rows:
        for ref in ("base", "xtb"):
            d, lo, hi = RX.bootstrap_difference(yk, rows[tag]["pred"], rows[ref]["pred"])
            rows[tag][f"vs_{ref}"] = [d, lo, hi]
    keep_rel = np.array(keep)
    conv = np.asarray(rel["converged"], bool)
    rec = {"set": name, "n": int(len(keep)), "n_all": int(len(mols)),
           "failed": {"xtb_original": [list(f) for f in fail0], "xtb_relaxed": [list(f) for f in fail1],
                      "model": [str(names[i]) for i in range(len(mols)) if err[i] != ""]},
           "rmsd_heavy": {"median": float(np.median(rmsd[keep_rel])),
                          "p90": float(np.percentile(rmsd[keep_rel], 90)),
                          "max": float(np.max(rmsd[keep_rel]))},
           "rmsd_heavy_mmff": {"median": float(np.median(mmff_rmsd[keep_rel])),
                               "p90": float(np.percentile(mmff_rmsd[keep_rel], 90)),
                               "max": float(np.max(mmff_rmsd[keep_rel]))},
           "converged_share": float(np.mean(conv[keep_rel])),
           "mean_steps": float(np.mean(np.asarray(rel["steps"])[keep_rel])),
           "energy_drop_eV": float(np.mean((np.asarray(rel["energy_start"])
                                            - np.asarray(rel["energy_end"]))[keep_rel])),
           "seconds": {"relax": float(np.mean(np.asarray(rel["seconds"])[keep_rel])),
                       "single": float(np.nanmean(np.asarray(rel["seconds_single"])[keep_rel])),
                       "xtb_original": float(np.mean(fresh0)) if fresh0 else None,
                       "xtb_relaxed": float(np.mean(fresh1)) if fresh1 else None},
           "rows": rows}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)


# ---------------------------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------------------------

def _stored_xtb_seconds(name):
    p = os.path.join(RX.RESULTS, "sets", f"sutherland__{name}.json")
    if os.path.exists(p):
        with open(p) as fh:
            return json.load(fh).get("seconds_per_molecule")
    return None


def _f(v, nd=3):
    return "n/a" if v is None else f"{v:+.{nd}f}"


def _diff(v):
    return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


def load_gain(results=RESULTS):
    out = {}
    for name in SETS:
        p = os.path.join(results, "gain", f"{name}.json")
        if os.path.exists(p):
            with open(p) as fh:
                out[name] = json.load(fh)
    return out


def gate_verdict(gain):
    """For each source and series: does it beat xTB with an interval above zero at a lower cost?"""
    res = {"uma_q": {}, "uma_geom_q": {}}
    for name, rec in gain.items():
        xtb_s = rec["seconds"]["xtb_original"] or _stored_xtb_seconds(name)
        cost = {"uma_q": rec["seconds"]["single"], "uma_geom_q": rec["seconds"]["relax"]}
        for tag in res:
            d = rec["rows"][tag]["vs_xtb"]
            res[tag][name] = {"diff": d, "above_zero": bool(d[1] > 0),
                              "cheaper": bool(xtb_s is not None and cost[tag] < xtb_s),
                              "seconds": cost[tag], "xtb_seconds": xtb_s}
            res[tag][name]["beats"] = res[tag][name]["above_zero"] and res[tag][name]["cheaper"]
    return res


def report(results=RESULTS, path=None):
    gain = load_gain(results)
    L = ["# A machine-learned potential as a source of geometries and charges (ND5)", "",
         "Ridge regression on the five fields, ten-fold cross-validation, the grid of `run_xtb.py`. "
         "Every row of a series uses the same molecules. `base` is the reference of rule 1: "
         "Gasteiger charges and the geometry of the file. Differences are in q2 with the 95 % "
         "bootstrap interval of the molecules.", ""]
    hp = os.path.join(results, "head.json")
    if os.path.exists(hp):
        with open(hp) as fh:
            h = json.load(fh)
        L += ["## The readout of the charges", "",
              f"UMA has no output for charges. A ridge regression from the 384 invariant features of "
              f"an atom to the Hirshfeld charge of ORCA was trained on {h['molecules']} molecules "
              f"({h['atoms']:,} atoms; {h['charged_molecules']} charged). Ten folds, whole molecules "
              f"held out; the ridge setting {h['lambda']:g} was chosen by the same folds. "
              "The charges of a molecule are shifted to sum to its formal charge.", "",
              "| source of the charge | correlation with the Hirshfeld charge | mean absolute error (e) |",
              "|---|---:|---:|",
              f"| readout on the hidden state of UMA (held-out molecules) | {h['head']['r']:.3f} | "
              f"{h['head']['mae']:.4f} |",
              f"| Gasteiger (best straight line) | {h['gasteiger']['r']:.3f} | "
              f"{h['gasteiger']['mae_linear']:.4f} |"]
        if h["xtb"]:
            L.append(f"| GFN2-xTB (best straight line; {h['xtb']['molecules']} molecules) | "
                     f"{h['xtb']['r']:.3f} | {h['xtb']['mae_linear']:.4f} |")
        if h.get("leave_one_calculation_out"):
            L += ["", "A harder test: a whole calculation is left out and the readout is trained on the "
                  "others (a different kind of molecule).", "",
                  "| left out | molecules | atoms | correlation | mean absolute error (e) |",
                  "|---|---:|---:|---:|---:|"]
            for k, v in h["leave_one_calculation_out"].items():
                L.append(f"| {k} | {v['molecules']} | {v['atoms']} | {v['r']:.3f} | {v['mae']:.4f} |")
        L += ["", "Mean absolute error of the readout by element (held-out molecules): " +
              ", ".join(f"{k} {v['mae']:.3f} ({v['atoms']} atoms)" for k, v in h["per_element"].items())
              + ".", ""]
    if not gain:
        L += ["No series has been run yet."]
    else:
        L += ["## The geometry after the relaxation", "",
              "| series | molecules | converged in 150 steps | mean steps | mean energy drop (eV) | "
              "heavy-atom distance after the fit, median (Å) | 90th percentile (Å) | largest (Å) | "
              "same for the MMFF control, median (Å) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for n, r in gain.items():
            L.append(f"| {n} | {r['n']} | {100 * r['converged_share']:.0f} % | {r['mean_steps']:.0f} | "
                     f"{r['energy_drop_eV']:.1f} | {r['rmsd_heavy']['median']:.2f} | "
                     f"{r['rmsd_heavy']['p90']:.2f} | {r['rmsd_heavy']['max']:.2f} | "
                     f"{r['rmsd_heavy_mmff']['median']:.2f} |")
        L += ["", "## Cross-validated q2 of the seven rows", "",
              "| series | molecules | " + " | ".join(t for t, _p, _q in ROWS) + " |",
              "|---|---:|" + "---:|" * len(ROWS)]
        for n, r in gain.items():
            L.append(f"| {n} | {r['n']} | " + " | ".join(f"{r['rows'][t]['q2']:.3f}" for t, _p, _q in ROWS) + " |")
        for ref, title in (("base", "against `base` (Gasteiger, geometry of the file)"),
                           ("xtb", "against `xtb` (GFN2 charges, geometry of the file)")):
            tags = [t for t, _p, _q in ROWS if t != ref]
            L += ["", f"## Difference in q2 {title}", "",
                  "| series | " + " | ".join(tags) + " |", "|---|" + "---:|" * len(tags)]
            for n, r in gain.items():
                L.append(f"| {n} | " + " | ".join(_diff(r["rows"][t][f"vs_{ref}"]) for t in tags) + " |")
        L += ["", "## Cost per molecule (seconds)", "",
              "| series | UMA, one forward pass | UMA, relaxation | xTB, file geometry | xTB, relaxed geometry |",
              "|---|---:|---:|---:|---:|"]
        for n, r in gain.items():
            s = r["seconds"]
            xo = s["xtb_original"] if s["xtb_original"] else _stored_xtb_seconds(n)
            xr = s["xtb_relaxed"]
            L.append(f"| {n} | {s['single']:.2f} | {s['relax']:.1f} | "
                     f"{'n/a' if xo is None else f'{xo:.2f}'} | {'n/a' if xr is None else f'{xr:.2f}'} |")
        L.append("")
        L.append("The time of xTB is the time of the run that wrote the row; molecules whose xtb result "
                 "was kept from an earlier run have no new time and the stored value is shown. "
                 "The model runs on a GPU, xtb on the processor.")
        v = gate_verdict(gain)
        L += ["", "## The gate", "",
              "A source beats xTB on a series when the interval of its q2 minus the q2 of `xtb` is "
              "above zero and it costs fewer seconds per molecule. The gate is met when a source does so "
              f"on at least {GATE_SETS_NEEDED} of the eight series.", "",
              "| series | charges only (`uma_q`): difference | cheaper | beats xTB | geometry and charges "
              "(`uma_geom_q`): difference | cheaper | beats xTB |", "|---|---|:---:|:---:|---|:---:|:---:|"]
        for n in gain:
            a, b = v["uma_q"][n], v["uma_geom_q"][n]
            L.append(f"| {n} | {_diff(a['diff'])} | {'yes' if a['cheaper'] else 'no'} | "
                     f"{'yes' if a['beats'] else 'no'} | {_diff(b['diff'])} | "
                     f"{'yes' if b['cheaper'] else 'no'} | {'yes' if b['beats'] else 'no'} |")
        counts = {t: sum(1 for x in v[t].values() if x["beats"]) for t in v}
        total = len(gain)
        L += ["", f"Series where the source beats xTB (of {total} run): charges only {counts['uma_q']}, "
                  f"geometry and charges {counts['uma_geom_q']}.", ""]
        if total < len(SETS):
            L.append(f"Only {total} of {len(SETS)} series have been run; the gate is not read yet.")
        elif max(counts.values()) >= GATE_SETS_NEEDED:
            best = max(counts, key=counts.get)
            L.append(f"**The gate is met** by the source `{best}` on {counts[best]} series. It is a default "
                     "source on those series only.")
        else:
            L.append("**The gate is not met.** The potential is recorded as a third source of geometries "
                     "and charges.")
    text = "\n".join(L) + "\n"
    path = path or os.path.join(results, "table.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def write_table(results=RESULTS):
    return report(results)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("dump", "relax", "head", "gain"))
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        print(report())
        return
    keys = a.sets
    if a.stage == "dump":
        stage_dump(keys or SETS + ["train"])
    elif a.stage == "relax":
        stage_relax(keys or SETS)
    elif a.stage == "head":
        stage_head(jobs=a.jobs)
    elif a.stage == "gain":
        for k in keys or SETS:
            stage_gain(k, force=a.force, jobs=a.jobs)
    else:
        ap.error("give --stage or --report")


if __name__ == "__main__":
    main()
