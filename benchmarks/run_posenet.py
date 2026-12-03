#!/usr/bin/env python
"""
A network that predicts the pose of a molecule in the frame of its series (plan item ND6)

The pose search of plan item C1 recovers the crystal pose of every held-out ligand to 1 A or
better (``variance``: 20 restarts from any orientation; 100 % within 1 A, a median of 0.11 A on 16
FEP sets) but it takes seconds per molecule. ``cmfqsar/posenet.py`` learns the placement: from one
template ligand in the frame of the series it predicts where a new molecule goes, in one forward
pass, and a confidence for it. This benchmark asks whether prediction plus a short refinement is
as accurate as the search and costs less, with the protocol of C1 as the judge.

The data (a difference from the plan)
-------------------------------------
The plan asks for series "with more than a few hundred ligands". No series of the repository has
that many: the 16 FEP sets that C1 judges have 21 to 44 ligands (the one with most is 44). The
network is therefore trained on the *pool* of every series with crystal poses: the 21 FEP sets of
``examples/openff`` and the 67 series of ``examples/ross`` (the Schroedinger benchmark, 1,254
ligands, every ligand in the frame of its protein). A training pair is two ligands of one series,
the molecule and the template, and the target is the crystal pose of the molecule. The network does
not see the protein, only the template, so what it learns is a placement by similarity.

What is held out
----------------
* The judged molecules are the held-out ligands of C1: the same 16 sets, the same split
  (``run_poses.split``, 30 %, seed 0), the same scrambling (a random rigid pose, translation of at
  most 2 A), the same reference ligand (the training ligand of highest activity), the same model
  (a Gaussian process on the five fields of the training ligands, ridge 0.1) and the same two
  measures: the RMSD without superposition (symmetry-aware, heavy atoms) and the external R2pred.
* No judged molecule is ever in the training pool: every molecule whose canonical SMILES is that
  of a judged molecule is removed from the pool (all files, all series).
* 10 % of the remaining molecules (the ``validation`` molecules, not used to fit) choose the epoch
  and the confidence threshold. No judged molecule is used for any choice.
* ``pooled`` is the model trained on the pool (so the series of a judged set are seen, through
  their training ligands, and through other files of the same protein). ``loso`` (leave one
  protein out) is the same without any file of the protein of the judged set. It is reported and is
  not part of the gate.

The pipeline that is judged
---------------------------
1. the network gives a pose and a confidence (the predicted kernel distance; small is confident);
2. if the confidence is better than a threshold, the pose is refined by the posterior-variance
   search of C1 started at the predicted pose (2 restarts, a turn of at most 30 degrees);
3. otherwise the full search of C1 runs from the scrambled pose (20 restarts, any orientation).
The threshold is the largest predicted kernel distance below which, on the validation molecules, at
least 95 % of the raw network poses are within 1 A of the crystal pose (and at least 10 % of the
validation molecules are below it). If no such value exists, no pose is trusted and every molecule
gets the full search.

The gate (named before any measured run)
----------------------------------------
Rows: ``search`` (the full search of C1: the baseline), ``pipeline`` (the network, the refinement
and the fallback above). Both start from the same scrambled poses of the same held-out molecules.

(i) *Accuracy and cost.* The share of held-out ligands within 1 A of the crystal pose, pooled over
the 16 sets, is for ``pipeline`` not more than 5 percentage points below the share of ``search``;
and the mean seconds per molecule of ``pipeline`` (featurising, the network, the refinement or the
fallback) is below that of ``search``. The factor between the two is stated with the measurement.

(ii) *The prediction.* The mean difference of the squared error of the predicted activity,
``pipeline`` minus ``search``, pooled over the held-out molecules of the 16 sets, has a 95 %
bootstrap interval (2,000 resamples of the molecules) that does not lie entirely above zero. That is
the interval of rule 4: the predictions from the network poses are not worse than those from the
searched poses.

The gate is met when (i) and (ii) hold. If (i) holds and (ii) fails, the network is a source of
starting poses for the search only. If (i) fails, the network is not used and is recorded under
rule 5. Not part of the gate and reported: ``mcs`` (the substructure superposition of C1, which
is far cheaper than the search), ``net`` (the raw network pose), ``refine`` (the network pose
refined for every molecule), and the ``loso`` model.

Two checks added after the gate (named on 2 December 2026, before they were run)
---------------------------------------------------------------------------------
The gate was met, but two questions stayed open: how much of the saving is owed to the network, and
what happens for a molecule that arrives in a generated conformation. Both are judged with the
pooled model on the same 16 sets, the same split and the same scrambling.

Control (``--stage control``, crystal conformations). The refinement alone costs 0.45 s of the 0.46 s
of ``pipeline``, so a search with few restarts and no network may do as well. Rows added:
``blind_refine`` (the refinement of ``pipeline`` started at the scrambled pose: 2 restarts, a turn of
at most 30 degrees) and ``search_k`` (the search of C1 with k = 1, 2, 3 and 5 restarts from any
orientation; k = 3 costs about as much as ``pipeline``). The network is said to add value when the
share within 1 A of ``pipeline`` is at least 5 points above that of every blind control whose mean
cost per molecule is not above that of ``pipeline``. If not, the saving is a cheaper search setting
and not the network, and this is recorded.

Generated conformations (``--stage generated``). The held-out molecule arrives in a conformation
that RDKit generated (the protocol of C1 for regenerated conformations, seed 0 + the index of the
molecule), then scrambled. No method can be closer to the crystal pose than the best rigid placement
of that conformation (``conformer_limit``). So the measure is the share of molecules within 0.5 A of
that limit, with the RMSD to the crystal pose reported beside it. Rows: the same as in the gate and
the controls. The network is called as good as the search for generated conformations when (i) the
share of ``pipeline`` within 0.5 A of the limit is at most 5 points below that of ``search`` and it
costs less per molecule, and (ii) the interval of the mean difference of the squared error of the
predicted activity (``pipeline`` minus ``search``) is not entirely above zero. The network was trained
on crystal conformations only, so the confidence may now refuse poses: the share that is trusted is
reported, and this is a real use of the fallback to the full search.

Training with generated conformations (named on 2 December 2026, before it was run)
------------------------------------------------------------------------------------
The pooled model saw crystal conformations only. For a generated conformation its raw pose is
within 0.5 A of the best rigid placement for 85 % of the ligands, and ``mcs`` reaches 86 %. A model
that was trained on the inputs it will meet should do better. ``--stage confs`` generates 4
conformations for every molecule of the pool with ``regenerate_conformation`` (the function that
makes the judged inputs; seeds 1000 to 1003, never the seeds of the judged molecules). ``--stage
gentrain`` trains a second model with the same data, the same settings and the same seed as the
pooled one, except that half of the pairs (``generated_share`` 0.5) bring the molecule in one of its
generated conformations. The target is always the crystal pose. The confidence threshold is chosen
on the validation molecules in a generated conformation (seed 1050), with "found" meaning within
0.5 A of the best rigid placement. ``--stage genjudge`` judges this model on the same 140 ligands,
the same split and the same scrambling, in both kinds of conformation. The rows of ``search``,
``mcs`` and the blind controls are read from the earlier records (the start poses are the same,
which is checked), so only the network rows are measured again.

The test (one model, one seed; the result is read as it is):

(G1) *Generated conformations.* The share of ``net`` of the new model within 0.5 A of the limit is
at least 5 points above the larger of the two shares of the pooled model's ``net`` and of ``mcs``
(that is, the new model beats the best of them), and the 95 % bootstrap interval (2,000 resamples
of the molecules, paired) of this difference lies entirely above zero.

(G2) *No harm for crystal conformations.* The share of ``net`` of the new model within 1 A for
crystal conformations is at most 5 points below that of the pooled model (99 %).

(G3) *The prediction.* The mean difference of the squared error of the predicted activity, ``net``
of the new model minus ``mcs``, for generated conformations, has an interval that is not entirely
above zero.

The test is met when G1, G2 and G3 hold. Not part of it and reported: the pipeline of the new model
(refinement where trusted, the full search elsewhere), the share of molecules the confidence trusts
and whether the trusted ones are the better ones, which is the first real use of the fallback.

Training with generated conformations, leave one protein out (named on 2 December 2026, before it was run)
------------------------------------------------------------------------------------------------------
The model trained with generated conformations was judged as the pooled model: the files of the
proteins of the judged sets are in its training pool (other series, other files). The first model
was also judged with every file of the protein removed (``loso``; the raw network found 87 % within
1 A for crystal conformations). ``--stage genloso`` trains one network per judged set with the same
data, settings (``LOSO_TRAIN``) and seed as ``loso``, except that half of the pairs bring the molecule
in a generated conformation (``generated_share`` 0.5, the conformations of ``--stage confs``), and the
threshold is chosen on generated validation molecules. ``--stage genlosojudge`` judges these networks
and, as the comparison that did not exist, the networks of ``loso`` on generated conformations (the
tag ``loso_generated``). The same 140 ligands, split and scrambling. The rows of ``search`` and ``mcs``
are read from the earlier records, as before.

The test has the three parts G1 to G3 of the model trained with generated conformations, with the
networks of this stage in place of the pooled one and the networks of ``loso`` in place of the pooled
model that was the comparison:

(L1) *Generated conformations.* The share of ``net`` within 0.5 A of the limit of the new networks is
at least 5 points above the larger of the shares of ``net`` of the ``loso`` networks and of ``mcs``,
and the 95 % bootstrap interval (2,000 resamples, paired) of this difference lies entirely above zero.

(L2) *No harm for crystal conformations.* The share within 1 A of ``net`` of the new networks is at
most 5 points below that of the ``loso`` networks.

(L3) *The prediction.* The interval of the mean difference of the squared error of the predicted
activity, ``net`` of the new networks minus ``mcs``, for generated conformations, is not entirely
above zero.

The test is met when L1, L2 and L3 hold. Not part of it and reported: the share per judged set, the
refinement and the pipeline of the new networks, and the share of molecules the confidence trusts.

Replacing the confidence head (named on 3 December 2026, before it was run)
-----------------------------------------------------------------------------
The network has a head that predicts the kernel distance of its own pose. It is trained on training
molecules, where the network is nearly always right, and it is calibrated on validation molecules
that come from the same series as the training molecules. It was measured on the existing records
before the rules below were written. Raw poses count as failures when they are beyond 1 A of the
crystal pose (crystal conformations) or beyond the best rigid placement plus 0.5 A (generated
conformations). The area under the ROC curve (AUROC; 0.5 is no better than chance, 1 is a perfect
ranking of the failing poses above the others) of the head is 0.67 (``loso``, 18 failures), 0.85
(``gen_loso_crystal``, 26), 0.53 (``generated``, 21), 0.61 (``loso_generated``, 42) and 0.74
(``gen_loso_generated``, 33): a mean of 0.68. For crystal conformations the refinement repairs the
raw poses without any confidence (99 % to 100 % within 1 A for every ligand), so the question is
about the raw pose. Sending the doubtful ligands to ``mcs`` instead (86.4 % within the limit plus 0.5 A,
0.39 s per molecule) is the use that matters for generated conformations. If 30 % of the ligands,
those with the largest head value, are sent to ``mcs``, the mean share found is 81.4 % for the two
loso conditions with generated conformations (the raw networks: 70.0 % and 76.4 %). A perfect ranking
would give 91.4 %.

``--stage trust`` computes, for the same 140 ligands, the same split, the same scrambling and the same
networks, four signals that do not use the crystal pose and are not trained for this purpose (all of
them: a small value is a confident pose):

* ``head``: the existing head (the baseline).
* ``drift``: the RMSD (heavy atoms, A) between the poses of the last two passes of the network.
* ``overlap``: one minus the normalised overlap of the five fields (the kernel of the loss, at the
  attenuation factor alpha) between the placed molecule and the template ligand.
* ``cycle``: the template ligand is placed onto the molecule at its predicted pose, with the same
  network (the roles of the two molecules are exchanged); the signal is the RMSD (heavy atoms of the
  template, A) between this placement and the template where it is. A consistent network gives 0.
* ``pair``: the RMSD (heavy atoms, A) between the poses of two networks that differ in their training
  (crystal conformations only, and half of the pairs in a generated conformation): ``pooled`` and
  the model trained with generated conformations, or ``loso`` and ``genloso`` of the same set.

The test bed is the eight judging conditions that exist: ``pooled``, ``loso``, ``gen_crystal``,
``gen_loso_crystal`` (crystal conformations) and ``generated``, ``loso_generated``, ``gen_generated``,
``gen_loso_generated`` (generated conformations), each with its own network. The signals are computed
from the saved networks; a check that the head value and the RMSD of every raw pose agree with the
records to 0.01 is part of the stage (in single precision two runs differ by up to 0.003 A). The
threshold of a signal is chosen as before, on the validation molecules of the network (a generated
conformation of each, seed 1050, for the generated conditions): the largest value below which at
least 95 % of the validation molecules are found and at least 10 % of them are below it.

A candidate replaces the head when all three parts hold:

(T1) *Ranking.* The mean AUROC over the five conditions that have at least 10 failing poses
(``loso``, ``gen_loso_crystal``, ``generated``, ``loso_generated``, ``gen_loso_generated``) is at least
0.08 above that of the head, and the 95 % bootstrap interval (2,000 resamples of the ligands of each
condition, the same resample for the candidate and the head) of the difference lies entirely above
zero.

(T2) *Routing to mcs.* For the two conditions with the protein held out and generated conformations
(``loso_generated``, ``gen_loso_generated``; 280 ligands), the 30 % of the ligands of each
condition with the largest signal take the pose of ``mcs``; the others keep the network pose. The
routed share within the limit plus 0.5 A is at least 0.05 above the routed share of the head, the
95 % interval (2,000 resamples, paired) of this difference lies entirely above zero, and the routed
share is not more than 0.02 below that of ``mcs`` alone.

(T3) *The threshold works.* With the threshold from the validation molecules, the share of those 280
ligands that the signal does not trust is between 10 % and 60 %, and the ligands that are not trusted
take the pose of ``mcs``: the routed share found is not more than 0.02 below that of ``mcs`` alone.

If several candidates pass, the one with the highest routed share of T2 is used. If none passes, the
head stays, and it is recorded that none of these signals is a reliable confidence. Reported and not
part of the test: the AUROC and the routed shares per condition, the routing of crystal conformations
to the refinement, and the share found when the ranking is perfect.

Stages
------
    python benchmarks/run_posenet.py --stage pool                 # features of every ligand
    python benchmarks/run_posenet.py --stage train                # the pooled model
    python benchmarks/run_posenet.py --stage judge                # the 16 sets with it
    python benchmarks/run_posenet.py --stage loso --sets jnk1 p38 # train without the protein
    python benchmarks/run_posenet.py --stage judge --tag loso     # judge those models
    python benchmarks/run_posenet.py --stage control              # blind controls (crystal conformations)
    python benchmarks/run_posenet.py --stage generated            # generated conformations, with controls
    python benchmarks/run_posenet.py --stage confs                # generated conformations of the pool
    python benchmarks/run_posenet.py --stage gentrain             # the model trained with them
    python benchmarks/run_posenet.py --stage genjudge             # judge it, both kinds of conformation
    python benchmarks/run_posenet.py --stage genloso --sets jnk1 p38   # leave one protein out, with them
    python benchmarks/run_posenet.py --stage genlosojudge         # judge those and the loso networks
    python benchmarks/run_posenet.py --stage trust                # four confidence signals, the test T1 to T3
    python benchmarks/run_posenet.py --report                     # results/posenet/table.md
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from rdkit import Chem, RDLogger  # noqa: E402

import run_poses as RP  # noqa: E402
from cmfqsar import posenet as PN  # noqa: E402
from cmfqsar.align import set_coords  # noqa: E402
from cmfqsar.fields import AtomTable, FieldSet, build_fields  # noqa: E402
from cmfqsar.model import CMFModel  # noqa: E402
from cmfqsar.poses import (POSERS, _predict, _scramble, conformer_limit, pose_rmsd,  # noqa: E402
                           regenerate_conformation)

RDLogger.DisableLog("rdApp.*")

RESULTS = os.path.join(HERE, "results", "posenet")
CACHE = os.path.join(HERE, "cache", "posenet")
ROSS = os.path.join(ROOT, "examples", "ross")
OPENFF = os.path.join(ROOT, "examples", "openff")
SETS = list(RP.SETS)
ACCEPT = 1.0                 # the RMSD that counts as found, A
PRECISION = 0.95             # of the poses the confidence trusts, this share must be found
MIN_TRUSTED = 0.10
VALIDATION_SHARE = 0.10
GATE_SHARE_LOSS = 0.05       # the pipeline may be this much below the search in share found
TRAIN = dict(epochs=25, pairs_per_epoch=4000, batch=32, lr=2e-3)
LOSO_TRAIN = dict(epochs=15, pairs_per_epoch=3000, batch=32, lr=2e-3)
REFINE = dict(restarts=2, max_rotation_deg=30.0)
SEARCH = dict(restarts=20, max_rotation_deg=180.0)
#: the blind controls: no network, the search starts at the scrambled pose
CONTROLS = [("blind_refine", dict(REFINE))] + [
    (f"search_{k}", dict(restarts=k, max_rotation_deg=180.0)) for k in (1, 2, 3, 5)]
CONTROL_ROWS = tuple(k for k, _ in CONTROLS)
NEAR_LIMIT = 0.5             # generated conformations: within this of the best rigid placement, A
GEN_SHARE = 0.5              # training: share of the pairs whose molecule is a generated conformation
GEN_CONFORMERS = 4           # generated conformations per training molecule
GEN_SEED = 1000              # seeds of the training conformations: 1000 .. 1003
GEN_VAL_SEED = 1050          # seed of the validation conformations
GAIN = 0.05                  # G1, G2: the share that must be gained, or may be lost
GEN_TRAIN = dict(TRAIN, generated_share=GEN_SHARE)
#: the model trained with generated conformations is judged in both kinds of conformation; the rows
#: that do not use the network are read from these earlier records
GEN_TAGS = {"gen_generated": "generated", "gen_crystal": "control"}
GEN_LOSO_TRAIN = dict(LOSO_TRAIN, generated_share=GEN_SHARE)
#: leave one protein out: the loso networks on generated conformations, and the new networks in both kinds
LOSO_TAGS = {"loso_generated": "generated", "gen_loso_generated": "generated",
             "gen_loso_crystal": "loso"}
#: the four tags of a verdict: new network and old network on generated conformations, then the same on
#: crystal conformations
GEN_VERDICT_TAGS = ("gen_generated", "generated", "gen_crystal", "control")
LOSO_VERDICT_TAGS = ("gen_loso_generated", "loso_generated", "gen_loso_crystal", "loso")


def _say(msg):
    print(msg, flush=True)


def fieldset():
    return FieldSet.create(physchem=RP.FIELDS, alpha=RP.ALPHA, charge_model="gasteiger",
                           param_scheme="rdkit")


def _norm(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def same_protein(a: str, b: str) -> bool:
    if not a or not b:
        return False
    return a == b or a.startswith(b) or b.startswith(a)


# ----------------------------------------------------------------------------------------------
# the pool of series with crystal poses
# ----------------------------------------------------------------------------------------------

def pool_files():
    """Every file with ligands in one frame: (series key, path, protein key)."""
    meta = {}
    with open(os.path.join(ROSS, "benchmark_metadata.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            meta[r["Input file naming scheme"]] = _norm(r["Protein"])
    out = []
    for path in sorted(glob.glob(os.path.join(OPENFF, "*.sdf"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        protein = "bace" if stem.startswith("bace") else _norm(stem)
        out.append((f"openff/{stem}", path, protein))
    for path in sorted(glob.glob(os.path.join(ROSS, "*", "*.sdf"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        out.append((f"ross/{os.path.basename(os.path.dirname(path))}/{stem}", path,
                    meta.get(stem, _norm(stem))))
    return out


def stage_pool(force=False):
    path = os.path.join(CACHE, "pool.pkl")
    if os.path.exists(path) and not force:
        _say(f"pool: {path} exists")
        return
    os.makedirs(CACHE, exist_ok=True)
    fs = fieldset()
    pool, skipped = {}, 0
    t0 = time.time()
    for key, file, protein in pool_files():
        items = []
        for i, m in enumerate(Chem.SDMolSupplier(file, removeHs=False)):
            if m is None or m.GetNumConformers() == 0 or not m.GetConformer().Is3D():
                skipped += 1
                continue
            name = m.GetProp("_Name") if m.HasProp("_Name") and m.GetProp("_Name") else f"{key}-{i}"
            try:
                items.append(PN.featurise(m, fs, name))
            except Exception:                       # noqa: BLE001  too large, an odd atom
                skipped += 1
        if items:
            pool[key] = {"protein": protein, "mols": items}
        _say(f"  {key}: {len(items)} molecules ({time.time() - t0:.0f} s)")
    with open(path, "wb") as fh:
        pickle.dump(pool, fh)
    _say(f"pool: {sum(len(v['mols']) for v in pool.values())} molecules in {len(pool)} series, "
         f"{skipped} skipped")


def load_pool():
    with open(os.path.join(CACHE, "pool.pkl"), "rb") as fh:
        return pickle.load(fh)


# ----------------------------------------------------------------------------------------------
# the judged sets (the protocol of C1)
# ----------------------------------------------------------------------------------------------

def judged(name, fs):
    """The molecules, split and reference of a C1 set."""
    mols, names, y = RP.load(name)
    tr, te = RP.split(len(mols), seed=0)
    return mols, names, y, tr, te


def blacklist(fs):
    """The canonical SMILES of every judged (held-out) molecule of the 16 sets."""
    out = set()
    for name in SETS:
        mols, names, y, tr, te = judged(name, fs)
        for i in te:
            out.add(Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mols[i]))))
    return out


def training_groups(pool, banned, exclude_protein=None, seed=0):
    """Series for the network, and the validation pairs. Nothing judged, nothing of a protein."""
    rng = np.random.RandomState(seed)
    groups, val, info = [], [], {"series": 0, "molecules": 0, "validation": 0}
    for key in sorted(pool):
        entry = pool[key]
        if exclude_protein is not None and same_protein(entry["protein"], exclude_protein):
            continue
        seen, mols = set(), []
        for m in entry["mols"]:
            if m.smiles in banned or m.smiles in seen:
                continue
            seen.add(m.smiles)
            mols.append(m)
        if len(mols) < 4:
            continue
        idx = list(rng.permutation(len(mols)))
        k = int(round(VALIDATION_SHARE * len(mols))) if len(mols) >= 8 else 0
        held, keep = idx[:k], idx[k:]
        train = [mols[i] for i in keep]
        for i in held:
            val.append((mols[i], train[rng.randint(len(train))]))
        groups.append(train)
        info["series"] += 1
        info["molecules"] += len(train)
        info["validation"] += k
    return groups, val, info


def calibrate_on(net, val):
    """Choose the confidence threshold on the validation molecules; returns a record."""
    fs = net.fieldset
    mols_by_template = {}
    for q, t in val:
        mols_by_template.setdefault(id(t), (t, []))[1].append(q)
    conf, rmsd = [], []
    for t, qs in mols_by_template.values():
        poses, c = net.predict(qs, t)
        for q, p, ci in zip(qs, poses, c):
            m = Chem.Mol(q.mol)
            m.GetConformer().SetPositions(np.asarray(p, float))
            conf.append(float(ci))
            rmsd.append(pose_rmsd(m, q.mol))
    conf, rmsd = np.array(conf), np.array(rmsd)
    thr = net.calibrate(conf, rmsd <= ACCEPT, PRECISION, MIN_TRUSTED)
    trusted = float(np.mean(conf <= thr)) if thr >= 0 else 0.0
    return {"threshold": thr, "validation_molecules": len(rmsd), "median_rmsd": float(np.median(rmsd)),
            "within_1A": float(np.mean(rmsd <= 1.0)), "within_2A": float(np.mean(rmsd <= 2.0)),
            "trusted_share": trusted,
            "trusted_within_1A": float(np.mean(rmsd[conf <= thr] <= 1.0)) if thr >= 0 and trusted > 0
            else float("nan")}


def train_model(tag, exclude_protein, cfg, seed=0, threads=None, generated=False):
    import torch
    if threads:
        torch.set_num_threads(int(threads))
    fs = fieldset()
    pool = load_pool()
    if generated:
        with open(os.path.join(CACHE, "pool_conformers.pkl"), "rb") as fh:
            _say(f"{tag}: {attach_conformers(pool, pickle.load(fh))} molecules have generated conformations")
    banned = blacklist(fs)
    groups, val, info = training_groups(pool, banned, exclude_protein, seed)
    pairs = sum(len(g) * (len(g) - 1) for g in groups)
    _say(f"{tag}: {info['molecules']} molecules in {info['series']} series ({pairs} pairs), "
         f"{info['validation']} validation molecules; {len(banned)} judged molecules removed")
    net = PN.PoseNetwork(fs, seed=seed)
    t0 = time.time()
    net.fit(groups, validation=val[:200], seed=seed, log=_say, **cfg)
    seconds = time.time() - t0
    cal = calibrate_on(net, val)
    if generated:                            # the threshold that is kept is the generated one
        crystal_cal = cal
        cal = calibrate_generated(net, val)
    rec = {"tag": tag, "generated": bool(generated),
           "crystal_calibration": crystal_cal if generated else None, "exclude_protein": exclude_protein, "training": info, "pairs": pairs,
           "config": dict(net.config), "fit": cfg, "seconds": seconds, "calibration": cal,
           "history": [vars(h) for h in net.history]}
    if generated:
        _say(f"{tag}: threshold {cal['threshold']:.4f}, validation within {NEAR_LIMIT} A of the limit "
             f"{cal['within_limit']:.0%}, trusted {cal['trusted_share']:.0%}")
    else:
        _say(f"{tag}: threshold {cal['threshold']:.4f}, validation within 1 A "
             f"{cal['within_1A']:.0%}, trusted {cal['trusted_share']:.0%}")
    return net, rec


def stage_train(force=False, threads=None):
    out = os.path.join(RESULTS, "pooled.json")
    if os.path.exists(out) and not force:
        _say(f"train: {out} exists")
        return
    os.makedirs(RESULTS, exist_ok=True)
    net, rec = train_model("pooled", None, TRAIN, threads=threads)
    net.save(os.path.join(RESULTS, "pooled.pt"))
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)


def _conformers_of(job):
    """Worker: the generated conformations of one molecule (all atoms, the frame of the crystal)."""
    mol, seed0 = job
    ref = np.asarray(mol.GetConformer().GetPositions(), float)
    out = []
    for k in range(GEN_CONFORMERS):
        g = regenerate_conformation(Chem.Mol(mol), seed=seed0 + k)
        x = np.asarray(g.GetConformer().GetPositions(), float)
        if not np.allclose(x, ref):          # a failed embedding returns the crystal conformation
            out.append(x)
    return out


def conformer_key(series, m):
    return f"{series}|{m.smiles}"


def attach_conformers(pool, conf):
    """Give every molecule of the pool its generated conformations; returns how many have some."""
    n = 0
    for key, entry in pool.items():
        for m in entry["mols"]:
            c = conf.get(conformer_key(key, m), [])
            m.conformers = [np.asarray(x, float) for x in c]
            n += bool(c)
    return n


def stage_confs(force=False, workers=None):
    """Generate GEN_CONFORMERS conformations of every molecule of the pool (``regenerate_conformation``)."""
    path = os.path.join(CACHE, "pool_conformers.pkl")
    if os.path.exists(path) and not force:
        _say(f"confs: {path} exists")
        return
    from concurrent.futures import ProcessPoolExecutor
    pool = load_pool()
    keys, jobs, seen = [], [], set()
    for key in sorted(pool):
        for m in pool[key]["mols"]:
            k = conformer_key(key, m)
            if k not in seen:                # the first of equal molecules of a series, as the groups
                seen.add(k)
                keys.append(k)
                jobs.append((m.mol, GEN_SEED))
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 2))
    t0 = time.time()
    _say(f"confs: {len(jobs)} molecules, {GEN_CONFORMERS} conformations each, {workers} processes")
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_conformers_of, jobs, chunksize=8))
    conf = dict(zip(keys, res))
    with open(path, "wb") as fh:
        pickle.dump(conf, fh)
    got = sum(len(v) for v in res)
    _say(f"confs: {got} conformations in {time.time() - t0:.0f} s; "
         f"{sum(1 for v in res if not v)} molecules have none")


def calibrate_generated(net, val):
    """The confidence threshold from validation molecules that arrive in a generated conformation.

    Found means within NEAR_LIMIT of the best rigid placement of the conformation."""
    by_template = {}
    for q, t in val:
        by_template.setdefault(id(t), (t, []))[1].append(q)
    conf, rmsd, limit = [], [], []
    for t, qs in by_template.values():
        gens = [regenerate_conformation(Chem.Mol(q.mol), seed=GEN_VAL_SEED + j) for j, q in enumerate(qs)]
        coords = [np.asarray(g.GetConformer().GetPositions(), float) for g in gens]
        poses, c = net.predict(qs, t, coords=coords)
        for q, g, p, ci in zip(qs, gens, poses, c):
            m = Chem.Mol(q.mol)
            m.GetConformer().SetPositions(np.asarray(p, float))
            conf.append(float(ci))
            rmsd.append(pose_rmsd(m, q.mol))
            limit.append(conformer_limit(g, q.mol))
    conf, rmsd, limit = np.array(conf), np.array(rmsd), np.array(limit, float)
    found = rmsd <= limit + NEAR_LIMIT                      # nan limits are never found
    thr = net.calibrate(conf, found, PRECISION, MIN_TRUSTED)
    trusted = float(np.mean(conf <= thr)) if thr >= 0 else 0.0
    return {"threshold": thr, "validation_molecules": len(rmsd), "median_rmsd": float(np.median(rmsd)),
            "median_limit": float(np.nanmedian(limit)), "within_limit": float(np.mean(found)),
            "trusted_share": trusted,
            "trusted_within_limit": float(np.mean(found[conf <= thr])) if thr >= 0 and trusted > 0
            else float("nan")}


def stage_gentrain(force=False, threads=None):
    out = os.path.join(RESULTS, "gentrained.json")
    if os.path.exists(out) and not force:
        _say(f"gentrain: {out} exists")
        return
    os.makedirs(RESULTS, exist_ok=True)
    net, rec = train_model("generated", None, GEN_TRAIN, threads=threads, generated=True)
    net.save(os.path.join(RESULTS, "gentrained.pt"))
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)


# ----------------------------------------------------------------------------------------------
# judging one set
# ----------------------------------------------------------------------------------------------

def _poser(name, probe, ctx):
    t0 = time.time()
    POSERS[name](probe, ctx)
    return time.time() - t0


def judge_set(name, net, tag, force=False, reconform=False, controls=False, reuse=None):
    out = os.path.join(RESULTS, "judge", f"{name}__{tag}.json")
    if os.path.exists(out) and not force:
        _say(f"  {name} ({tag}): done")
        return json.load(open(out, encoding="utf-8"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fs = net.fieldset
    mols, names, y, tr, te = judged(name, fs)
    tr_table = AtomTable.from_molecules([build_fields(mols[i], fs, names[i]) for i in tr])
    model = CMFModel(fieldset=fs, method="gp", normalize=True, params={"lam": RP.LAM})
    model.fit(tr_table, y[tr], cv_folds=0)
    train_mean = float(np.mean(y[tr]))
    crystal = {i: Chem.Mol(mols[i]) for i in te}
    ref_i = tr[int(np.argmax(y[tr]))]
    ref = mols[ref_i]
    start = [Chem.Mol(crystal[i]) for i in te]
    limit = None
    if reconform:                       # the molecule arrives in a conformation RDKit generated
        start = [regenerate_conformation(Chem.Mol(crystal[i]), seed=0 + j) for j, i in enumerate(te)]
        limit = [conformer_limit(g, crystal[i]) for g, i in zip(start, te)]
    _scramble(start, fs, seed=0, max_translation=2.0)                    # the protocol of C1
    base = {"reference": ref, "fieldset": fs, "model": model, "seed": 0, "max_rmsd": None,
            "conformers": 0, "pocket": None, "pocket_weight": 1.0}
    ctx_search = dict(base, **SEARCH)
    ctx_refine = dict(base, **REFINE)
    n = len(te)

    def measure(poses):
        r = [pose_rmsd(p, crystal[i]) for p, i in zip(poses, te)]
        pred = _predict(model, poses, [names[i] for i in te], fs)
        return r, [float(v) for v in pred]

    rows = {}
    rows["scrambled"] = dict(zip(("rmsd", "pred"), measure(start)), seconds=[0.0] * n)
    old = None
    if reuse:        # the rows that do not depend on the network are read from an earlier record
        with open(os.path.join(RESULTS, "judge", f"{name}__{reuse}.json"), encoding="utf-8") as fh:
            old = json.load(fh)
        same = np.allclose(rows["scrambled"]["rmsd"], old["rows"]["scrambled"]["rmsd"], atol=1e-6)
        if reconform:
            same = same and np.allclose(old["limit"], limit, atol=1e-6, equal_nan=True)
        if not same:
            raise RuntimeError(f"{name}: the start poses differ from those of the record '{reuse}'")
    if old is not None:
        rows["search"], rows["mcs"] = old["rows"]["search"], old["rows"]["mcs"]
        t_search = old["rows"]["search"]["seconds"]
        searched = None
    else:
        # --- the search of C1, one molecule at a time so that every molecule has its own time
        searched, t_search = [], []
        for s in start:
            m = Chem.Mol(s)
            t_search.append(_poser("variance", [m], ctx_search))
            searched.append(m)
        rows["search"] = dict(zip(("rmsd", "pred"), measure(searched)), seconds=t_search)
        mcs_poses, t_mcs = [], []
        for s in start:
            m = Chem.Mol(s)
            t_mcs.append(_poser("mcs", [m], ctx_search))
            mcs_poses.append(m)
        rows["mcs"] = dict(zip(("rmsd", "pred"), measure(mcs_poses)), seconds=t_mcs)
    # --- the network
    t0 = time.time()
    tmpl = PN.featurise(ref, fs, names[ref_i])
    t_template = time.time() - t0
    net_poses, t_net, conf = [], [], []
    for s, i in zip(start, te):
        m = Chem.Mol(s)
        t0 = time.time()
        pm = PN.featurise(m, fs, names[i])
        poses, c = net.predict([pm], tmpl, coords=[np.asarray(m.GetConformer().GetPositions(), float)])
        set_coords(m, poses[0])
        t_net.append(time.time() - t0 + t_template / n)
        conf.append(float(c[0]))
        net_poses.append(m)
    rows["net"] = dict(zip(("rmsd", "pred"), measure(net_poses)), seconds=t_net)
    refined, t_ref = [], []
    for m0 in net_poses:
        m = Chem.Mol(m0)
        t_ref.append(_poser("variance", [m], ctx_refine))
        refined.append(m)
    rows["refine"] = dict(zip(("rmsd", "pred"), measure(refined)),
                          seconds=[a + b for a, b in zip(t_net, t_ref)])
    thr = net.threshold
    trusted = [bool(c <= thr) for c in conf]
    t_pipe = [t_net[k] + (t_ref[k] if trusted[k] else t_search[k]) for k in range(n)]
    if old is None:
        pipe = [refined[k] if trusted[k] else searched[k] for k in range(n)]
        rows["pipeline"] = dict(zip(("rmsd", "pred"), measure(pipe)), seconds=t_pipe)
    else:
        rs, rr = old["rows"]["search"], rows["refine"]
        rows["pipeline"] = {"rmsd": [rr["rmsd"][k] if trusted[k] else rs["rmsd"][k] for k in range(n)],
                            "pred": [rr["pred"][k] if trusted[k] else rs["pred"][k] for k in range(n)],
                            "seconds": t_pipe}
    if controls and old is not None:
        for label in CONTROL_ROWS:
            if label in old["rows"]:
                rows[label] = old["rows"][label]
    elif controls:                      # the same search without the network
        for label, cfg in CONTROLS:
            ctx = dict(base, **cfg)
            posed, secs = [], []
            for s0 in start:
                m = Chem.Mol(s0)
                secs.append(_poser("variance", [m], ctx))
                posed.append(m)
            rows[label] = dict(zip(("rmsd", "pred"), measure(posed)), seconds=secs)
    rec = {"set": name, "tag": tag, "n": n, "n_train": len(tr), "threshold": thr,
           "reconform": bool(reconform), "limit": limit, "reuse": reuse,
           "confidence": conf, "trusted": trusted, "observed": [float(y[i]) for i in te],
           "train_mean": train_mean, "rows": rows}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    s = rows
    _say(f"  {name} ({tag}): n {n}; within 1 A  search {np.mean(np.array(s['search']['rmsd']) <= 1):.0%}"
         f"  net {np.mean(np.array(s['net']['rmsd']) <= 1):.0%}  pipeline "
         f"{np.mean(np.array(s['pipeline']['rmsd']) <= 1):.0%}; trusted {np.mean(trusted):.0%}; "
         f"s/molecule search {np.mean(t_search):.2f} pipeline {np.mean(t_pipe):.2f}")
    return rec


#: the tags whose molecules arrive in a generated conformation
GENERATED_TAGS = ("generated", "gen_generated", "loso_generated", "gen_loso_generated")


def model_path(tag, name):
    """The network file that a judging tag uses, for the judged set `name`."""
    if tag in ("loso", "loso_generated"):
        return os.path.join(CACHE, f"loso_{name}.pt")
    if tag in ("gen_loso_generated", "gen_loso_crystal"):
        return os.path.join(CACHE, f"genloso_{name}.pt")
    if tag in GEN_TAGS:
        return os.path.join(RESULTS, "gentrained.pt")
    return os.path.join(RESULTS, "pooled.pt")


def stage_judge(sets, tag="pooled", force=False, threads=None):
    """``pooled`` and ``loso`` are the gate and its check. ``control`` (crystal conformations) and
    ``generated`` (generated conformations) judge the pooled model with the blind controls added."""
    import torch
    if threads:
        torch.set_num_threads(int(threads))
    fs = fieldset()
    for name in sets:
        net = PN.PoseNetwork.load(model_path(tag, name), fs)
        judge_set(name, net, tag, force=force, reconform=(tag in GENERATED_TAGS),
                  controls=(tag in ("control", "generated") or tag in GEN_TAGS),
                  reuse={**GEN_TAGS, **LOSO_TAGS}.get(tag))


def stage_genloso(sets, force=False, threads=None):
    """Like ``stage_loso``, with half of the pairs in a generated conformation."""
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(os.path.join(RESULTS, "genloso"), exist_ok=True)
    for name in sets:
        path = os.path.join(CACHE, f"genloso_{name}.pt")
        if os.path.exists(path) and not force:
            _say(f"  {name} (genloso): trained")
            continue
        protein = "bace" if name.startswith("bace") else _norm(name)
        net, rec = train_model(f"genloso:{name}", protein, GEN_LOSO_TRAIN, threads=threads,
                               generated=True)
        net.save(path)
        with open(os.path.join(RESULTS, "genloso", f"{name}.json"), "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1)


def stage_loso(sets, force=False, threads=None):
    """Train one model per judged set without any file of its protein (judge it afterwards, alone
    on the machine, with ``--stage judge --tag loso``)."""
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(os.path.join(RESULTS, "loso"), exist_ok=True)
    for name in sets:
        path = os.path.join(CACHE, f"loso_{name}.pt")
        if os.path.exists(path) and not force:
            _say(f"  {name} (loso): trained")
            continue
        protein = "bace" if name.startswith("bace") else _norm(name)
        net, rec = train_model(f"loso:{name}", protein, LOSO_TRAIN, threads=threads)
        net.save(path)
        with open(os.path.join(RESULTS, "loso", f"{name}.json"), "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1)


# ----------------------------------------------------------------------------------------------
# two checks that are not part of the gate
# ----------------------------------------------------------------------------------------------

def _connectivity(mol):
    from rdkit.Chem import inchi
    try:
        return inchi.MolToInchiKey(Chem.RemoveHs(Chem.Mol(mol)))[:14]    # no charge, no stereo
    except Exception:                                                    # noqa: BLE001
        return None


def stage_leak(force=False):
    """How many judged molecules have a molecule of the same connectivity in the training pool."""
    out = os.path.join(RESULTS, "near_duplicates.json")
    if os.path.exists(out) and not force:
        _say(f"leak: {out} exists")
        return
    fs = fieldset()
    groups, _val, _info = training_groups(load_pool(), blacklist(fs), None)
    keys = {_connectivity(m.mol) for g in groups for m in g}
    found = {}
    total = 0
    for name in SETS:
        mols, names, y, tr, te = judged(name, fs)
        total += len(te)
        found[name] = [names[i] for i in te if _connectivity(mols[i]) in keys]
    rec = {"judged": total, "near_duplicates": found}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    _say(f"leak: {sum(len(v) for v in found.values())} of {total} judged molecules")


def stage_reconform(sets, force=False, threads=None):
    """The raw network on molecules that arrive in a generated conformation (the protocol of C1)."""
    import torch
    if threads:
        torch.set_num_threads(int(threads))
    fs = fieldset()
    net = PN.PoseNetwork.load(os.path.join(RESULTS, "pooled.pt"), fs)
    out = os.path.join(RESULTS, "reconform.json")
    if os.path.exists(out) and not force:
        _say(f"reconform: {out} exists")
        return
    rec = {}
    for name in sets:
        mols, names, y, tr, te = judged(name, fs)
        crystal = {i: Chem.Mol(mols[i]) for i in te}
        probe = [regenerate_conformation(Chem.Mol(crystal[i]), seed=0 + j) for j, i in enumerate(te)]
        _scramble(probe, fs, seed=0, max_translation=2.0)
        ref_i = tr[int(np.argmax(y[tr]))]
        tmpl = PN.featurise(mols[ref_i], fs, names[ref_i])
        rmsd, limit = [], []
        for p, i in zip(probe, te):
            pm = PN.featurise(p, fs, names[i])
            poses, _c = net.predict([pm], tmpl, coords=[np.asarray(p.GetConformer().GetPositions(),
                                                                    float)])
            q = Chem.Mol(p)
            set_coords(q, poses[0])
            rmsd.append(pose_rmsd(q, crystal[i]))
            limit.append(conformer_limit(p, crystal[i]))
        rec[name] = {"n": len(te), "rmsd": rmsd, "conformer_limit": limit}
        _say(f"  {name}: median RMSD {np.median(rmsd):.2f} A, within 1 A {np.mean(np.array(rmsd) <= 1):.0%}, "
             f"conformer limit {np.nanmedian(limit):.2f} A")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)


# ----------------------------------------------------------------------------------------------
# the report
# ----------------------------------------------------------------------------------------------

def load_judged(tag, results=RESULTS):
    out = {}
    for name in SETS:
        p = os.path.join(results, "judge", f"{name}__{tag}.json")
        if os.path.exists(p):
            out[name] = json.load(open(p, encoding="utf-8"))
    return out


def pooled_rows(recs):
    """Per row: rmsd, seconds and squared error of the predicted activity, all molecules."""
    rows = {}
    for rec in recs.values():
        obs = np.array(rec["observed"])
        for k, v in rec["rows"].items():
            d = rows.setdefault(k, {"rmsd": [], "seconds": [], "se": []})
            d["rmsd"] += list(v["rmsd"])
            d["seconds"] += list(v["seconds"])
            d["se"] += list((np.array(v["pred"]) - obs) ** 2)
            if rec.get("limit"):
                d.setdefault("limit", [])
                d["limit"] += list(rec["limit"])
    return {k: {kk: np.array(vv) for kk, vv in v.items()} for k, v in rows.items()}


def near_limit(v, margin=NEAR_LIMIT):
    """Boolean per molecule: within ``margin`` of the best rigid placement (nan limits excluded)."""
    lim = np.asarray(v["limit"], float)
    ok = ~np.isnan(lim)
    return (np.asarray(v["rmsd"], float) <= lim + margin)[ok]


def control_verdict(recs):
    """Does the network add value over a search of the same cost that does not use it?"""
    rows = pooled_rows(recs)
    if "pipeline" not in rows or not any(k in rows for k in CONTROL_ROWS):
        return None
    p = rows["pipeline"]
    share_p, sec_p = float(np.mean(p["rmsd"] <= ACCEPT)), float(np.mean(p["seconds"]))
    ctrl = {k: (float(np.mean(rows[k]["rmsd"] <= ACCEPT)), float(np.mean(rows[k]["seconds"])))
            for k in CONTROL_ROWS if k in rows}
    cheaper = {k: v for k, v in ctrl.items() if v[1] <= sec_p}
    best = max(cheaper.items(), key=lambda kv: kv[1][0]) if cheaper else (None, (0.0, 0.0))
    close = sorted((v[1], k) for k, v in ctrl.items() if v[0] >= share_p - GATE_SHARE_LOSS)
    return {"share_pipeline": share_p, "seconds_pipeline": sec_p, "controls": ctrl,
            "best_cheaper": best[0], "best_cheaper_share": best[1][0],
            "adds_value": bool(share_p - best[1][0] >= GATE_SHARE_LOSS),
            "cheapest_close": close[0][1] if close else None,
            "cheapest_close_seconds": close[0][0] if close else None, "n": int(len(p["rmsd"]))}


def generated_verdict(recs):
    """The gate, for generated conformations: share within NEAR_LIMIT of the rigid limit."""
    rows = pooled_rows(recs)
    if "search" not in rows or "pipeline" not in rows or "limit" not in rows["search"]:
        return None
    s, p, nt = rows["search"], rows["pipeline"], rows["net"]
    share = {k: float(np.mean(near_limit(v))) for k, v in (("search", s), ("pipeline", p), ("net", nt))}
    sec_s, sec_p = float(np.mean(s["seconds"])), float(np.mean(p["seconds"]))
    diff = bootstrap_difference(p["se"], s["se"])
    i_acc = share["pipeline"] >= share["search"] - GATE_SHARE_LOSS
    i_cost = sec_p < sec_s
    ii = not (diff[1] > 0.0)
    trusted = float(np.mean(np.concatenate([r["trusted"] for r in recs.values()])))
    return {"share": share, "seconds_search": sec_s, "seconds_pipeline": sec_p,
            "factor": sec_s / sec_p if sec_p > 0 else float("nan"), "difference_se": diff,
            "trusted": trusted, "i_accuracy": bool(i_acc), "i_cost": bool(i_cost),
            "ii_prediction": bool(ii), "met": bool(i_acc and i_cost and ii),
            "n": int(len(s["rmsd"]))}


def bootstrap_difference(a, b, resamples=2000, seed=0):
    """Mean of a - b with the 95 % interval over resampled molecules (paired)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.RandomState(seed)
    means = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(resamples)])
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def r2pred(rec, row):
    obs = np.array(rec["observed"])
    pred = np.array(rec["rows"][row]["pred"])
    ss = float(np.sum((obs - rec["train_mean"]) ** 2))
    return float(1.0 - np.sum((obs - pred) ** 2) / ss) if ss > 0 else float("nan")


def gate_verdict(recs):
    rows = pooled_rows(recs)
    if "search" not in rows:
        return None
    s, p = rows["search"], rows["pipeline"]
    share_s = float(np.mean(s["rmsd"] <= ACCEPT))
    share_p = float(np.mean(p["rmsd"] <= ACCEPT))
    sec_s, sec_p = float(np.mean(s["seconds"])), float(np.mean(p["seconds"]))
    diff = bootstrap_difference(p["se"], s["se"])
    i_acc = share_p >= share_s - GATE_SHARE_LOSS
    i_cost = sec_p < sec_s
    ii = not (diff[1] > 0.0)                      # the interval is not entirely above zero
    met = bool(i_acc and i_cost and ii)
    return {"share_search": share_s, "share_pipeline": share_p, "seconds_search": sec_s,
            "seconds_pipeline": sec_p, "factor": sec_s / sec_p if sec_p > 0 else float("nan"),
            "difference_se": diff, "i_accuracy": bool(i_acc), "i_cost": bool(i_cost),
            "ii_prediction": bool(ii), "met": met, "n": int(len(s["rmsd"]))}


def _row_table(recs, order=("scrambled", "mcs", "search", "net", "refine", "pipeline")):
    rows = pooled_rows(recs)
    lines = ["| method | molecules | median RMSD (A) | within 1 A | within 2 A | seconds per molecule |",
             "|---|---:|---:|---:|---:|---:|"]
    for k in order:
        if k not in rows:
            continue
        v = rows[k]
        lines.append(f"| {k} | {len(v['rmsd'])} | {np.median(v['rmsd']):.2f} | "
                     f"{np.mean(v['rmsd'] <= 1):.0%} | {np.mean(v['rmsd'] <= 2):.0%} | "
                     f"{np.mean(v['seconds']):.2f} |")
    return "\n".join(lines)


def report(results=RESULTS):
    out = ["# A network that predicts the pose of a molecule in the frame of its series (ND6)", "",
           "The protocol of plan item C1: the held-out ligands of 16 FEP sets are scrambled to a random "
           "rigid pose and each method recovers the pose; RMSD to the crystal pose without "
           "superposition (symmetry-aware, heavy atoms). `search` is the full search of C1 "
           "(20 restarts, any orientation). `net` is the raw network pose, `refine` the network pose "
           "after a short local search, `pipeline` the network and the refinement where the network "
           "trusts its pose, and the full search elsewhere. `mcs` is the substructure superposition "
           "of C1, for comparison. Seconds include featurising the molecule.", ""]
    pooled_json = os.path.join(results, "pooled.json")
    if os.path.exists(pooled_json):
        rec = json.load(open(pooled_json, encoding="utf-8"))
        c, tr = rec["calibration"], rec["training"]
        out += ["## The pooled model", "",
                f"Trained on {tr['molecules']:,} molecules of {tr['series']} series ({rec['pairs']:,} "
                f"ordered pairs of two molecules of one series), {tr['validation']} validation "
                f"molecules, {len(rec['history'])} epochs, {rec['seconds'] / 60:.0f} minutes. On the "
                f"validation molecules the raw network pose is within 1 A for {c['within_1A']:.0%} "
                f"(median {c['median_rmsd']:.2f} A). The confidence threshold is "
                f"{c['threshold']:.4f}; it trusts {c['trusted_share']:.0%} of the validation molecules"
                + (f", {c['trusted_within_1A']:.0%} of them within 1 A." if c['trusted_share'] > 0
                   else " (none: no value reached the required precision)."), ""]
    for tag, title in (("pooled", "The pooled model (the gate)"),
                       ("loso", "Leave one protein out (not part of the gate)")):
        recs = load_judged(tag, results)
        if not recs:
            continue
        out += [f"## {title}", "",
                f"{len(recs)} sets, {sum(r['n'] for r in recs.values())} held-out ligands.", "",
                _row_table(recs), ""]
        sets = ["| set | n | search within 1 A | net within 1 A | pipeline within 1 A | trusted | "
                "search s | pipeline s | R2pred search | R2pred pipeline |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, r in recs.items():
            rw = r["rows"]
            sets.append(f"| {name} | {r['n']} | {np.mean(np.array(rw['search']['rmsd']) <= 1):.0%} | "
                        f"{np.mean(np.array(rw['net']['rmsd']) <= 1):.0%} | "
                        f"{np.mean(np.array(rw['pipeline']['rmsd']) <= 1):.0%} | "
                        f"{np.mean(r['trusted']):.0%} | {np.mean(rw['search']['seconds']):.2f} | "
                        f"{np.mean(rw['pipeline']['seconds']):.2f} | {r2pred(r, 'search'):+.3f} | "
                        f"{r2pred(r, 'pipeline'):+.3f} |")
        out += ["\n".join(sets), ""]
        g = gate_verdict(recs)
        if tag == "loso" and g is not None:
            d = g["difference_se"]
            out += [f"The same test as the gate, for these models: the share within 1 A is "
                    f"{g['share_pipeline']:.1%} for `pipeline` and {g['share_search']:.1%} for "
                    f"`search`, the cost is {g['seconds_pipeline']:.2f} and {g['seconds_search']:.2f} "
                    f"seconds per molecule (a factor of {g['factor']:.2f}), and the mean difference of "
                    f"the squared error of the predicted activity is {d[0]:+.4f} (interval {d[1]:+.4f} "
                    f"to {d[2]:+.4f}). Accuracy: {'yes' if g['i_accuracy'] else 'no'}; cost: "
                    f"{'yes' if g['i_cost'] else 'no'}; prediction: "
                    f"{'yes' if g['ii_prediction'] else 'no'}.", ""]
        if tag == "pooled" and g is not None:
            d = g["difference_se"]
            out += ["## The gate", "",
                    "(i) the share within 1 A of `pipeline` is at most 5 points below that of `search`, "
                    "and `pipeline` costs less per molecule; (ii) the interval of the mean difference of "
                    "the squared error of the predicted activity (`pipeline` minus `search`) is not "
                    "entirely above zero.", "",
                    "| quantity | search | pipeline |", "|---|---:|---:|",
                    f"| share within 1 A | {g['share_search']:.1%} | {g['share_pipeline']:.1%} |",
                    f"| seconds per molecule | {g['seconds_search']:.2f} | {g['seconds_pipeline']:.2f} |",
                    "", f"Factor in cost, search over pipeline: {g['factor']:.2f}. Mean difference of "
                    f"the squared error (pipeline minus search): {d[0]:+.4f}, interval {d[1]:+.4f} to "
                    f"{d[2]:+.4f}.", "",
                    f"* (i) accuracy: {'yes' if g['i_accuracy'] else 'no'}",
                    f"* (i) cost: {'yes' if g['i_cost'] else 'no'}",
                    f"* (ii) prediction: {'yes' if g['ii_prediction'] else 'no'}", ""]
            if g["met"]:
                out += ["**The gate is met.** The network with refinement replaces the full search "
                        "where it trusts its pose.", ""]
            elif g["i_accuracy"] and g["i_cost"]:
                out += ["**The gate is not met** (the prediction fails). The network is a source of "
                        "starting poses for the search only.", ""]
            else:
                out += ["**The gate is not met.** The network is not used and is recorded under rule 5.",
                        ""]
    out += control_section(results)
    out += gentrain_section(results)
    out += genloso_section(results)
    out += trust_section(results)
    out += extra_checks(results)
    return "\n".join(out)


def control_section(results=RESULTS):
    """The two checks added after the gate: the blind controls, and generated conformations."""
    out = []
    order = ("scrambled", "mcs", "search", "net", "refine", "pipeline") + CONTROL_ROWS
    recs = load_judged("control", results)
    if recs:
        v = control_verdict(recs)
        out += ["## Control: the same search without the network (crystal conformations)", "",
                f"{len(recs)} sets, {v['n']} held-out ligands, the pooled model. `blind_refine` is the "
                "refinement of `pipeline` started at the scrambled pose (2 restarts, a turn of at most "
                "30 degrees). `search_k` is the search of C1 with k restarts from any orientation, "
                "without the network.", "", _row_table(recs, order), ""]
        cs = "; ".join(f"`{k}` {a:.1%} at {b:.2f} s" for k, (a, b) in v["controls"].items())
        out += [f"Share within 1 A and seconds per molecule of the blind controls: {cs}. `pipeline`: "
                f"{v['share_pipeline']:.1%} at {v['seconds_pipeline']:.2f} s.", ""]
        if v["best_cheaper"] is None:
            out += ["No blind control costs as little as `pipeline`.", ""]
        else:
            out += [f"The best blind control that costs no more than `pipeline` is `{v['best_cheaper']}` "
                    f"with {v['best_cheaper_share']:.1%} within 1 A.", ""]
        if v["adds_value"]:
            out += ["**The network adds value.** `pipeline` finds at least 5 points more than every "
                    "blind control of the same cost.", ""]
        else:
            out += ["**The network does not add value at this cost.** A blind control of the same "
                    "cost finds nearly as many (within 5 points). The saving of the gate is a cheaper "
                    "search setting, not the network."
                    + (f" The cheapest blind control within 5 points of `pipeline` is "
                       f"`{v['cheapest_close']}` at {v['cheapest_close_seconds']:.2f} s." if
                       v["cheapest_close"] else ""), ""]
    recs = load_judged("generated", results)
    if recs:
        g = generated_verdict(recs)
        rows = pooled_rows(recs)
        out += ["## Generated conformations: the whole pipeline", "",
                f"{len(recs)} sets, {g['n']} held-out ligands. Every molecule arrives in a conformation "
                "that RDKit generated, then scrambled (the protocol of C1 for regenerated "
                "conformations). The best rigid placement of such a conformation still leaves an RMSD "
                f"(`limit`); the last column counts the molecules within {NEAR_LIMIT} A of it. The network "
                "was trained on crystal conformations only.", "",
                "| method | molecules | median RMSD (A) | median excess over the limit (A) | "
                f"within {NEAR_LIMIT} A of the limit | seconds per molecule |", "|---|---:|---:|---:|---:|---:|"]
        for k in order:
            if k not in rows:
                continue
            w = rows[k]
            lim = np.asarray(w["limit"], float)
            out.append(f"| {k} | {len(w['rmsd'])} | {np.median(w['rmsd']):.2f} | "
                       f"{np.nanmedian(w['rmsd'] - lim):.2f} | {np.mean(near_limit(w)):.0%} | "
                       f"{np.mean(w['seconds']):.2f} |")
        d = g["difference_se"]
        out += ["", f"Median of the limit: {np.nanmedian(rows['search']['limit']):.2f} A. The confidence "
                f"trusts {g['trusted']:.0%} of the molecules (the others get the full search).", "",
                f"Share within {NEAR_LIMIT} A of the limit: `search` {g['share']['search']:.1%}, "
                f"`pipeline` {g['share']['pipeline']:.1%}, `net` {g['share']['net']:.1%}. Seconds per "
                f"molecule: `search` {g['seconds_search']:.2f}, `pipeline` {g['seconds_pipeline']:.2f} "
                f"(a factor of {g['factor']:.2f}). Mean difference of the squared error of the "
                f"predicted activity (`pipeline` minus `search`): {d[0]:+.4f}, interval {d[1]:+.4f} to "
                f"{d[2]:+.4f}.", "",
                f"* (i) accuracy: {'yes' if g['i_accuracy'] else 'no'}",
                f"* (i) cost: {'yes' if g['i_cost'] else 'no'}",
                f"* (ii) prediction: {'yes' if g['ii_prediction'] else 'no'}", ""]
        out += ["**For generated conformations the network is as good as the search.**" if g["met"]
                else "**For generated conformations the network is not as good as the search** "
                     "(the test above, named before the run, fails).", ""]
        v = control_verdict(recs)
        if v is not None:
            cs = "; ".join(f"`{k}` {np.mean(near_limit(rows[k])):.1%} at "
                           f"{np.mean(rows[k]['seconds']):.2f} s" for k in CONTROL_ROWS if k in rows)
            out += [f"Blind controls, share within {NEAR_LIMIT} A of the limit: {cs}.", ""]
    return out


def gentrain_verdict(results=RESULTS, tags=GEN_VERDICT_TAGS):
    """The test of the model trained with generated conformations (G1, G2, G3 of the docstring;
    with ``LOSO_VERDICT_TAGS`` L1, L2, L3)."""
    new_g, old_g = load_judged(tags[0], results), load_judged(tags[1], results)
    new_c, old_c = load_judged(tags[2], results), load_judged(tags[3], results)
    if not (new_g and old_g and new_c and old_c) or set(new_g) != set(old_g) or set(new_c) != set(old_c):
        return None
    rg, ro = pooled_rows(new_g), pooled_rows(old_g)
    rc, rco = pooled_rows(new_c), pooled_rows(old_c)
    near_new, near_old, near_mcs = near_limit(rg["net"]), near_limit(ro["net"]), near_limit(ro["mcs"])
    s_new, s_old, s_mcs = (float(np.mean(v)) for v in (near_new, near_old, near_mcs))
    best_name, best = ("mcs", near_mcs) if s_mcs >= s_old else ("net (trained on crystal conformations)", near_old)
    d1 = bootstrap_difference(near_new.astype(float), best.astype(float))
    g1 = bool(s_new - max(s_old, s_mcs) >= GAIN and d1[1] > 0.0)
    c_new = float(np.mean(rc["net"]["rmsd"] <= ACCEPT))
    c_old = float(np.mean(rco["net"]["rmsd"] <= ACCEPT))
    g2 = bool(c_new >= c_old - GAIN)
    d3 = bootstrap_difference(rg["net"]["se"], ro["mcs"]["se"])
    g3 = bool(not (d3[1] > 0.0))
    lim = np.asarray(rg["net"]["limit"], float)
    trusted = np.concatenate([r["trusted"] for r in new_g.values()]).astype(bool)
    ok = ~np.isnan(lim)
    t_ok = trusted[ok]
    pipe = float(np.mean(near_limit(rg["pipeline"])))
    ref = float(np.mean(near_limit(rg["refine"])))
    return {"share_new": s_new, "share_old": s_old, "share_mcs": s_mcs, "best": best_name,
            "difference_share": d1, "g1": g1, "crystal_new": c_new, "crystal_old": c_old, "g2": g2,
            "difference_se": d3, "g3": g3, "met": bool(g1 and g2 and g3),
            "trusted": float(np.mean(trusted)),
            "net_near_trusted": float(np.mean(near_new[t_ok])) if t_ok.any() else float("nan"),
            "net_near_untrusted": float(np.mean(near_new[~t_ok])) if (~t_ok).any() else float("nan"),
            "share_pipeline": pipe, "share_refine": ref,
            "seconds_pipeline": float(np.mean(rg["pipeline"]["seconds"])),
            "n": int(len(near_new))}


def _seconds(label, w):
    """Seconds per molecule. The judge of the new model was run again on a machine of normal speed."""
    return f"{np.mean(w['seconds']):.2f}"


def gentrain_section(results=RESULTS):
    out = []
    v = gentrain_verdict(results)
    if v is None:
        return out
    rec = json.load(open(os.path.join(results, "gentrained.json"), encoding="utf-8"))
    c, tr = rec["calibration"], rec["training"]
    rg = pooled_rows(load_judged("gen_generated", results))
    ro = pooled_rows(load_judged("generated", results))
    rc = pooled_rows(load_judged("gen_crystal", results))
    rco = pooled_rows(load_judged("control", results))
    out += ["## Training with generated conformations", "",
            f"A second model with the same data, settings and seed as the pooled model, except that "
            f"{GEN_SHARE:.0%} of the pairs bring the molecule in one of {GEN_CONFORMERS} conformations "
            f"that RDKit generated (the target is always the crystal pose). {tr['molecules']:,} "
            f"molecules, {rec['seconds'] / 60:.0f} minutes. On the {c['validation_molecules']} "
            f"validation molecules in a generated conformation the raw pose is within {NEAR_LIMIT} A of "
            f"the best rigid placement for {c['within_limit']:.0%}; the confidence threshold "
            f"({c['threshold']:.4f}) trusts {c['trusted_share']:.0%} of them.", "",
            "Generated conformations (the same 140 ligands, split and scrambling as before; the rows of "
            "`search` and `mcs` are read from the earlier record):", "",
            "| method | median RMSD (A) | median excess over the limit (A) | "
            f"within {NEAR_LIMIT} A of the limit | seconds per molecule |", "|---|---:|---:|---:|---:|"]
    for label, rows, k in (("mcs", ro, "mcs"), ("search", ro, "search"),
                           ("net, pooled model", ro, "net"), ("net, model with generated conformations", rg, "net"),
                           ("refine, model with generated conformations", rg, "refine"),
                           ("pipeline, model with generated conformations", rg, "pipeline")):
        w = rows[k]
        lim = np.asarray(w["limit"], float)
        out.append(f"| {label} | {np.median(w['rmsd']):.2f} | {np.nanmedian(w['rmsd'] - lim):.2f} | "
                   f"{np.mean(near_limit(w)):.0%} | {_seconds(label, w)} |")
    out += ["", "Crystal conformations (the harm check):", "",
            "| method | within 1 A | seconds per molecule |", "|---|---:|---:|"]
    for label, rows, k in (("net, pooled model", rco, "net"), ("net, model with generated conformations", rc, "net"),
                           ("pipeline, model with generated conformations", rc, "pipeline")):
        w = rows[k]
        out.append(f"| {label} | {np.mean(w['rmsd'] <= ACCEPT):.0%} | {_seconds(label, w)} |")
    d1, d3 = v["difference_share"], v["difference_se"]
    out += ["",
            f"* (G1) generated conformations: `net` of the new model {v['share_new']:.1%}, against "
            f"{v['share_old']:.1%} for `net` of the pooled model and {v['share_mcs']:.1%} for `mcs`. The "
            f"difference to the larger ({v['best']}) is {d1[0]:+.3f} (interval {d1[1]:+.3f} to {d1[2]:+.3f}): "
            f"{'yes' if v['g1'] else 'no'}",
            f"* (G2) crystal conformations: `net` of the new model {v['crystal_new']:.1%} within 1 A, "
            f"against {v['crystal_old']:.1%}: {'yes' if v['g2'] else 'no'}",
            f"* (G3) the squared error of the predicted activity, `net` of the new model minus `mcs`: "
            f"{d3[0]:+.4f} (interval {d3[1]:+.4f} to {d3[2]:+.4f}): {'yes' if v['g3'] else 'no'}", "",
            "Seconds: the first judging of the new model ran on a machine that was about 8 times slower "
            "than for the earlier rows, so the judge was run again at normal speed (a search of one set "
            "took 1.67 s, against 1.58 s in the record). All poses and all shares were the same in both "
            "runs; only the seconds differ. The network has the same architecture as the pooled one, so "
            "its cost is the same.", "",
            f"The confidence trusts {v['trusted']:.0%} of the molecules. Of the trusted ones "
            f"{v['net_near_trusted']:.0%} are within {NEAR_LIMIT} A of the limit for the raw network, of "
            f"the others {v['net_near_untrusted']:.0%}. The pipeline (refinement where trusted, the full "
            f"search elsewhere) reaches {v['share_pipeline']:.1%}, the refinement of every network pose "
            f"{v['share_refine']:.1%}.", ""]
    out += ["**The test is met: training with generated conformations improves the network.**" if v["met"]
            else "**The test is not met** (G1, G2 and G3 were named before the run).", ""]
    return out


def genloso_section(results=RESULTS):
    """Leave one protein out, with generated conformations in the training (L1, L2, L3)."""
    v = gentrain_verdict(results, LOSO_VERDICT_TAGS)
    if v is None:
        return []
    new_g, old_g = load_judged("gen_loso_generated", results), load_judged("loso_generated", results)
    cals = [json.load(open(p, encoding="utf-8"))["calibration"]
            for p in sorted(glob.glob(os.path.join(results, "genloso", "*.json")))]
    d1, d3 = v["difference_share"], v["difference_se"]
    out = ["## Training with generated conformations, leave one protein out", "",
           f"One network per judged set, trained without any file of the protein of the set and with half "
           f"of the pairs in a generated conformation ({len(cals)} networks). {v['n']} held-out ligands "
           "in a generated conformation. The comparison network is the one of `loso` (crystal "
           "conformations only), judged on the same generated conformations.", "",
           "| set | n | `net` of the `loso` network | `net` of the new network | `mcs` |",
           "|---|---:|---:|---:|---:|"]
    for name in new_g:
        a, b = pooled_rows({name: new_g[name]}), pooled_rows({name: old_g[name]})
        out.append(f"| {name} | {new_g[name]['n']} | {np.mean(near_limit(b['net'])):.0%} | "
                   f"{np.mean(near_limit(a['net'])):.0%} | {np.mean(near_limit(b['mcs'])):.0%} |")
    better = worse = same = 0
    for name in new_g:
        a = np.mean(near_limit(pooled_rows({name: new_g[name]})["net"]))
        b = np.mean(near_limit(pooled_rows({name: old_g[name]})["net"]))
        better, worse, same = better + (a > b), worse + (a < b), same + (a == b)
    crystal = load_judged("gen_loso_crystal", results)
    low = [f"{n} ({np.mean(pooled_rows({n: r})['net']['rmsd'] <= ACCEPT):.0%})"
           for n, r in crystal.items() if np.mean(pooled_rows({n: r})["net"]["rmsd"] <= ACCEPT) < 0.5]
    out += ["", f"Share within {NEAR_LIMIT} A of the best rigid placement, all sets: `net` of the new "
            f"networks {v['share_new']:.1%}, `net` of the `loso` networks {v['share_old']:.1%}, `mcs` "
            f"{v['share_mcs']:.1%}. Against the `loso` networks the new networks are better for "
            f"{better} sets, equal for {same} and worse for {worse}.", "",
            f"* (L1) the difference of the new networks to the larger of the other two ({v['best']}) is "
            f"{d1[0]:+.3f} (interval {d1[1]:+.3f} to {d1[2]:+.3f}): {'yes' if v['g1'] else 'no'}",
            f"* (L2) crystal conformations: `net` of the new networks {v['crystal_new']:.1%} within 1 A, "
            f"against {v['crystal_old']:.1%} for the `loso` networks: {'yes' if v['g2'] else 'no'}",
            f"* (L3) the squared error of the predicted activity, `net` of the new networks minus `mcs`: "
            f"{d3[0]:+.4f} (interval {d3[1]:+.4f} to {d3[2]:+.4f}): {'yes' if v['g3'] else 'no'}", "",
            "Sets in which the new network finds fewer than half of the ligands within 1 A for crystal "
            "conformations (share in brackets): " + (", ".join(low) if low else "none") + ".", "",
            f"The confidence trusts {v['trusted']:.0%} of the molecules. The pipeline (refinement where "
            f"trusted) reaches {v['share_pipeline']:.1%}, the refinement of every network pose "
            f"{v['share_refine']:.1%}.", ""]
    out += ["**The test is met: training with generated conformations also helps on a protein the "
            "network has not seen.**" if v["met"] else
            "**The test is not met** (L1, L2 and L3 were named before the run).", ""]
    return out


def extra_checks(results=RESULTS):
    """Checks that are not part of the gate: leakage, what the confidence says, new conformations."""
    out = []
    recs = load_judged("pooled", results)
    if not recs:
        return out
    out += ["## Checks that are not part of the gate", ""]
    # what the confidence says about the poses that are wrong
    wrong, total = [], 0
    for name, r in recs.items():
        conf = np.array(r["confidence"])
        rm = np.array(r["rows"]["net"]["rmsd"])
        total += len(rm)
        for k in np.where(rm > ACCEPT)[0]:
            wrong.append((name, float(rm[k]), float(np.mean(conf <= conf[k]))))
    thr = next(iter(recs.values()))["threshold"]
    trusted = float(np.mean(np.concatenate([r["trusted"] for r in recs.values()])))
    shown = "; ".join(f"{n} ({d:.2f} A; {100 * q:.0f} % of the molecules of its set are as confident "
                      f"or more)" for n, d, q in wrong)
    out += [f"**What the confidence says.** The raw network pose is beyond 1 A for {len(wrong)} of "
            f"{total} held-out ligands" + (": " + shown if wrong else "") +
            f". The threshold ({thr:.4f}) trusts {trusted:.0%} of the held-out ligands, so the full "
            "search was never used as a fallback: these data do not test the fallback.", ""]
    nd = os.path.join(results, "near_duplicates.json")
    if os.path.exists(nd):
        rec = json.load(open(nd, encoding="utf-8"))
        dups = {(n, m) for n, v in rec["near_duplicates"].items() for m in v}
        rows_all = pooled_rows(recs)
        names_of = {}
        for n in recs:
            _m, names, _y, _tr, te = judged(n, None)
            names_of[n] = [names[i] for i in te]
        mask = np.concatenate([[(n, m) not in dups for m in names_of[n]] for n in recs])
        rm = rows_all["net"]["rmsd"][mask]
        rp = rows_all["pipeline"]["rmsd"][mask]
        out += [f"**Molecules known in another form.** {len(dups)} of {rec['judged']} held-out ligands "
                f"have a molecule of the same connectivity (the same atoms and bonds, any charge or "
                f"stereochemistry) in the training pool, from another file. Without them "
                f"({int(mask.sum())} ligands) the raw network pose is within 1 A for "
                f"{np.mean(rm <= ACCEPT):.1%} and the pipeline for {np.mean(rp <= ACCEPT):.1%}.", ""]
    rc = os.path.join(results, "reconform.json")
    if os.path.exists(rc):
        r = json.load(open(rc, encoding="utf-8"))
        rm = np.concatenate([v["rmsd"] for v in r.values()])
        lim = np.concatenate([v["conformer_limit"] for v in r.values()])
        out += ["**A molecule in a generated conformation.** The raw network (trained on crystal "
                "conformations only) on the held-out ligands whose conformation RDKit generated "
                "(the protocol of C1 for regenerated conformations), with the same scrambling:", "",
                "| quantity | value |", "|---|---:|",
                f"| median RMSD (A) | {np.median(rm):.2f} |",
                f"| within 1 A | {np.mean(rm <= 1):.0%} |", f"| within 2 A | {np.mean(rm <= 2):.0%} |",
                f"| median RMSD that the best rigid placement leaves (A) | {np.nanmedian(lim):.2f} |",
                f"| median excess over that limit (A) | {np.nanmedian(rm - lim):.2f} |",
                f"| within 0.5 A of that limit | {np.mean(rm <= lim + 0.5):.0%} |", ""]
    return out


def write_table(results=RESULTS):
    text = report(results)
    path = os.path.join(results, "table.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return text


# ----------------------------------------------------------------------------------------------
# replacing the confidence head (the signals and the test T1 to T3)
# ----------------------------------------------------------------------------------------------

TRUST_SIGNALS = ("head", "drift", "overlap", "cycle", "pair")
#: (kind of conformation, scope of the training) -> the two judging tags (crystal only, generated too)
TRUST_GROUPS = {("crystal", "pooled"): ("pooled", "gen_crystal"),
                ("crystal", "loso"): ("loso", "gen_loso_crystal"),
                ("generated", "pooled"): ("generated", "gen_generated"),
                ("generated", "loso"): ("loso_generated", "gen_loso_generated")}
TRUST_TAGS = tuple(t for pair in TRUST_GROUPS.values() for t in pair)
TRUST_RANK_TAGS = ("loso", "gen_loso_crystal", "generated", "loso_generated", "gen_loso_generated")
TRUST_ROUTE_TAGS = ("loso_generated", "gen_loso_generated")
TRUST_SEND = 0.30            # the share of ligands that the routing sends to the slower method
TRUST_GAIN_AUC = 0.08        # T1: the gain of the mean AUROC over the head
TRUST_GAIN_ROUTED = 0.05     # T2: the gain of the routed share over the head
TRUST_SLACK = 0.02           # T2, T3: the routed share may be this far below mcs alone
TRUST_UNTRUSTED = (0.10, 0.60)   # T3: the share of ligands that the threshold does not trust
TRUST_CHECK = 1e-2           # the signals agree with the records of the judge to this (A, or confidence)


def found_pose(tag, rec, row):
    rmsd = np.asarray(rec["rows"][row]["rmsd"], float)
    if tag in GENERATED_TAGS:
        return rmsd <= np.asarray(rec["limit"], float) + NEAR_LIMIT       # a nan limit is never found
    return rmsd <= ACCEPT


def auroc(score, bad):
    """The probability that a failing pose has a larger signal than a pose that is found (ties 1/2)."""
    from scipy.stats import rankdata
    score, bad = np.asarray(score, float), np.asarray(bad, bool)
    n1, n0 = int(bad.sum()), int((~bad).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[bad].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _trust_inputs(name, fs, kind):
    mols, names, y, tr, te = judged(name, fs)
    crystal = [Chem.Mol(mols[i]) for i in te]
    start, limit = [Chem.Mol(m) for m in crystal], None
    if kind == "generated":
        start = [regenerate_conformation(Chem.Mol(m), seed=0 + j) for j, m in enumerate(crystal)]
        limit = [conformer_limit(g, m) for g, m in zip(start, crystal)]
    _scramble(start, fs, seed=0, max_translation=2.0)                    # as judge_set
    ref_i = tr[int(np.argmax(y[tr]))]
    return crystal, start, limit, PN.featurise(mols[ref_i], fs, names[ref_i]), \
        [PN.featurise(Chem.Mol(s), fs, names[i]) for s, i in zip(start, te)]


def _pair_rmsd(pms, pa, pb):
    """RMSD (heavy atoms, no superposition) between the poses of two networks, per molecule."""
    return np.array([float(np.sqrt(np.mean(np.sum((a[m.heavy] - b[m.heavy]) ** 2, axis=1))))
                     for m, a, b in zip(pms, pa, pb)])


def _predict_signals(net, pms, template, coords):
    """One molecule at a time, as the judge does: in single precision a batch changes the pose by
    about 0.001 A (padding), and the signals then differ from the records."""
    poses, conf, sig = net.predict(pms, template, coords=coords, signals=True, batch=1)
    return poses, dict(head=np.asarray(conf), **sig)


def _validation_items(pool, banned, protein, kind):
    """Validation molecules grouped by template: (template, molecules, coordinates, limits)."""
    groups, val, info = training_groups(pool, banned, protein, 0)
    by_template = {}
    for q, t in val:
        by_template.setdefault(id(t), (t, []))[1].append(q)
    items = []
    for t, qs in by_template.values():
        if kind == "generated":
            gens = [regenerate_conformation(Chem.Mol(q.mol), seed=GEN_VAL_SEED + j) for j, q in enumerate(qs)]
            coords = [np.asarray(g.GetConformer().GetPositions(), float) for g in gens]
            limit = [conformer_limit(g, q.mol) for g, q in zip(gens, qs)]
        else:
            coords, limit = [q.xall for q in qs], [float("nan")] * len(qs)
        items.append((t, qs, coords, limit))
    return items


def _validation_signals(nets, items, kind):
    """The signals of both networks on the validation molecules, and whether each pose is found."""
    out = [{k: [] for k in ("found", "head", "drift", "overlap", "cycle")} for _ in nets]
    out_pair = []
    for t, qs, coords, limit in items:
        poses = []
        for k, net in enumerate(nets):
            p, sig = _predict_signals(net, qs, t, coords)
            poses.append(p)
            rm = []
            for q, pk in zip(qs, p):
                m = Chem.Mol(q.mol)
                m.GetConformer().SetPositions(np.asarray(pk, float))
                rm.append(pose_rmsd(m, q.mol))
            rm = np.array(rm)
            found = rm <= np.array(limit, float) + NEAR_LIMIT if kind == "generated" else rm <= ACCEPT
            out[k]["found"] += [bool(v) for v in found]
            for key, v in sig.items():
                out[k][key] += [float(x) for x in v]
        out_pair += [float(x) for x in _pair_rmsd(qs, poses[0], poses[1])]
    return out, out_pair


def stage_trust(sets, force=False, threads=None):
    """Four confidence signals for every judging condition (see the docstring), saved per set."""
    import torch
    if threads:
        torch.set_num_threads(int(threads))
    fs = fieldset()
    pool = banned = None
    cache = {}
    os.makedirs(os.path.join(RESULTS, "trust"), exist_ok=True)
    for name in sets:
        todo = [(kind, scope) for kind, scope in TRUST_GROUPS
                if force or not os.path.exists(os.path.join(RESULTS, "trust", f"{kind}__{scope}__{name}.json"))]
        if not todo:
            _say(f"  {name} (trust): done")
            continue
        if pool is None:
            pool, banned = load_pool(), blacklist(fs)
        protein = "bace" if name.startswith("bace") else _norm(name)
        for kind in ("crystal", "generated"):
            scopes = [s for k, s in todo if k == kind]
            if not scopes:
                continue
            crystal, start, limit, tmpl, pms = _trust_inputs(name, fs, kind)
            coords = [np.asarray(m.GetConformer().GetPositions(), float) for m in start]
            for scope in scopes:
                tags = TRUST_GROUPS[(kind, scope)]
                nets = [PN.PoseNetwork.load(model_path(t, name), fs) for t in tags]
                runs = [_predict_signals(n, pms, tmpl, coords) for n in nets]
                pair = _pair_rmsd(pms, runs[0][0], runs[1][0])
                rec = {"kind": kind, "scope": scope, "set": name, "tags": list(tags), "judged": {},
                       "validation": {}}
                worst_rmsd = worst_head = 0.0
                for tag, (poses, sig) in zip(tags, runs):
                    rm = []
                    for c, p in zip(crystal, poses):
                        m = Chem.Mol(c)
                        m.GetConformer().SetPositions(np.asarray(p, float))
                        rm.append(pose_rmsd(m, c))
                    old = json.load(open(os.path.join(RESULTS, "judge", f"{name}__{tag}.json"), encoding="utf-8"))
                    worst_rmsd = max(worst_rmsd, float(np.abs(np.array(rm) - old["rows"]["net"]["rmsd"]).max()))
                    worst_head = max(worst_head, float(np.abs(sig["head"] - old["confidence"]).max()))
                    rec["judged"][tag] = {"rmsd": rm, **{k: [float(x) for x in v] for k, v in sig.items()}}
                rec["judged"]["pair"] = [float(x) for x in pair]
                rec["check"] = {"max_rmsd_difference": worst_rmsd, "max_head_difference": worst_head}
                if worst_rmsd > TRUST_CHECK or worst_head > TRUST_CHECK:
                    raise RuntimeError(f"{name} ({kind}, {scope}): the signals do not reproduce the records "
                                       f"(RMSD {worst_rmsd:.2g}, head {worst_head:.2g})")
                key = (None if scope == "pooled" else protein, kind)
                if key not in cache:
                    cache[key] = _validation_items(pool, banned, key[0], kind)
                v, vpair = _validation_signals(nets, cache[key], kind)
                rec["validation"] = {tags[0]: v[0], tags[1]: v[1], "pair": vpair}
                with open(os.path.join(RESULTS, "trust", f"{kind}__{scope}__{name}.json"), "w", encoding="utf-8") as fh:
                    json.dump(rec, fh)
                _say(f"  {name} ({kind}, {scope}): signals for {len(pms)} ligands and "
                     f"{len(vpair)} validation molecules; largest difference to the records: "
                     f"RMSD {worst_rmsd:.1e}, head {worst_head:.1e}")
        cache = {k: v for k, v in cache.items() if k[0] is None}      # keep only the pooled validation


def load_trust(results=RESULTS):
    """Per judging tag: arrays over the sets (in order) of the signals, the judged records' outcomes
    and the thresholds from the validation molecules."""
    calibrate_threshold = PN.calibrate_threshold
    out = {}
    for tag in TRUST_TAGS:
        kind, scope = next(k for k, v in TRUST_GROUPS.items() if tag in v)
        member = TRUST_GROUPS[(kind, scope)].index(tag)
        recs = load_judged(tag, results)
        d = {s: [] for s in TRUST_SIGNALS}
        d.update({"net_found": [], "mcs_found": [], "refine_found": [], "threshold": {s: [] for s in TRUST_SIGNALS},
                  "set": []})
        for name, jr in recs.items():
            p = os.path.join(results, "trust", f"{kind}__{scope}__{name}.json")
            if not os.path.exists(p):
                return {}
            tr = json.load(open(p, encoding="utf-8"))
            judged_, val = tr["judged"], tr["validation"]
            n = len(jr["confidence"])
            d["set"] += [name] * n
            for s in TRUST_SIGNALS:
                if s == "pair":
                    d[s] += list(judged_["pair"])
                    thr = calibrate_threshold(val["pair"], val[tag]["found"], PRECISION, MIN_TRUSTED)
                else:
                    d[s] += list(judged_[tag][s])
                    thr = calibrate_threshold(val[tag][s], val[tag]["found"], PRECISION, MIN_TRUSTED)
                d["threshold"][s] += [thr] * n
            d["net_found"] += list(found_pose(tag, jr, "net"))
            d["mcs_found"] += list(found_pose(tag, jr, "mcs"))
            d["refine_found"] += list(found_pose(tag, jr, "refine"))
        if not d["set"]:
            return {}
        out[tag] = {k: ({kk: np.array(vv) for kk, vv in v.items()} if isinstance(v, dict) else np.array(v))
                    for k, v in d.items()}
    return out


def routed(signal, net_found, other_found, share=TRUST_SEND):
    """Found, per molecule, when the `share` of molecules with the largest signal take the other pose."""
    k = int(round(share * len(signal)))
    send = np.zeros(len(signal), bool)
    send[np.argsort(-np.asarray(signal, float), kind="stable")[:k]] = True
    return np.where(send, other_found, net_found)


def _oracle_route(net_found, other_found, share=TRUST_SEND):
    """Found when only failing poses are sent (as many as the budget allows) to the other method."""
    send = np.zeros(len(net_found), bool)
    send[np.where(~np.asarray(net_found, bool))[0][:int(round(share * len(net_found)))]] = True
    return np.where(send, other_found, net_found)


def trust_verdict(trust, resamples=2000, seed=0):
    """The test T1 to T3 for every candidate signal (see the docstring); `trust` is ``load_trust``."""
    if not trust or any(t not in trust for t in TRUST_TAGS):
        return None
    rng = np.random.RandomState(seed)
    cands = [s for s in TRUST_SIGNALS if s != "head"]
    # T1: ranking
    auc = {s: np.array([auroc(trust[t][s], ~trust[t]["net_found"]) for t in TRUST_RANK_TAGS]) for s in TRUST_SIGNALS}
    boots = {s: [] for s in TRUST_SIGNALS}
    for _ in range(resamples):
        idx = {t: rng.randint(0, len(trust[t]["net_found"]), len(trust[t]["net_found"])) for t in TRUST_RANK_TAGS}
        for s in TRUST_SIGNALS:
            boots[s].append(np.nanmean([auroc(trust[t][s][idx[t]], ~trust[t]["net_found"][idx[t]])
                                        for t in TRUST_RANK_TAGS]))
    boots = {s: np.array(v) for s, v in boots.items()}
    # T2 and T3: routing to mcs for the two conditions with the protein held out, generated conformations
    cat = lambda key: np.concatenate([trust[t][key] for t in TRUST_ROUTE_TAGS])    # noqa: E731
    net_f, mcs_f = cat("net_found"), cat("mcs_found")
    route = {s: np.concatenate([routed(trust[t][s], trust[t]["net_found"], trust[t]["mcs_found"])
                                for t in TRUST_ROUTE_TAGS]) for s in TRUST_SIGNALS}
    untrusted = {s: np.concatenate([trust[t][s] > trust[t]["threshold"][s] for t in TRUST_ROUTE_TAGS])
                 for s in TRUST_SIGNALS}
    thr_route = {s: np.where(untrusted[s], mcs_f, net_f) for s in TRUST_SIGNALS}
    oracle = np.concatenate([_oracle_route(trust[t]["net_found"], trust[t]["mcs_found"])
                             for t in TRUST_ROUTE_TAGS])
    out = {"auroc": {s: {"mean": float(np.nanmean(auc[s])), "per_tag": dict(zip(TRUST_RANK_TAGS, map(float, auc[s])))}
                     for s in TRUST_SIGNALS},
           "auroc_all": {t: {s: auroc(trust[t][s], ~trust[t]["net_found"]) for s in TRUST_SIGNALS}
                         for t in TRUST_TAGS},
           "failures": {t: int((~trust[t]["net_found"]).sum()) for t in TRUST_TAGS},
           "mcs_share": float(mcs_f.mean()), "net_share": float(net_f.mean()), "oracle_share": float(oracle.mean()),
           "route": {}, "candidates": {}}
    for s in TRUST_SIGNALS:
        out["route"][s] = {"share": float(route[s].mean()), "untrusted": float(untrusted[s].mean()),
                           "threshold_share": float(thr_route[s].mean())}
    for s in cands:
        d1 = boots[s] - boots["head"]
        lo1, hi1 = float(np.percentile(d1, 2.5)), float(np.percentile(d1, 97.5))
        diff1 = float(out["auroc"][s]["mean"] - out["auroc"]["head"]["mean"])
        t1 = diff1 >= TRUST_GAIN_AUC and lo1 > 0
        diff2 = bootstrap_difference(route[s], route["head"], resamples, seed)
        t2 = diff2[0] >= TRUST_GAIN_ROUTED and diff2[1] > 0 and route[s].mean() >= mcs_f.mean() - TRUST_SLACK
        u = float(untrusted[s].mean())
        t3 = TRUST_UNTRUSTED[0] <= u <= TRUST_UNTRUSTED[1] and thr_route[s].mean() >= mcs_f.mean() - TRUST_SLACK
        out["candidates"][s] = {"auroc_difference": [diff1, lo1, hi1], "t1": bool(t1),
                                "route_difference": list(diff2), "t2": bool(t2), "untrusted": u, "t3": bool(t3),
                                "passes": bool(t1 and t2 and t3)}
    passing = [s for s in cands if out["candidates"][s]["passes"]]
    out["chosen"] = max(passing, key=lambda s: out["route"][s]["share"]) if passing else None
    # reported: crystal conformations, the refinement for the doubtful poses
    out["crystal_refine"] = {}
    for t in ("loso", "gen_loso_crystal"):
        out["crystal_refine"][t] = {"net": float(trust[t]["net_found"].mean()),
                                    **{s: float(routed(trust[t][s], trust[t]["net_found"],
                                                       trust[t]["refine_found"]).mean()) for s in TRUST_SIGNALS}}
    return out


def trust_section(results=RESULTS):
    trust = load_trust(results)
    v = trust_verdict(trust)
    if v is None:
        return []
    names = {"head": "head (the existing one)", "drift": "`drift`", "overlap": "`overlap`", "cycle": "`cycle`",
             "pair": "`pair` (two networks)"}
    out = ["## Replacing the confidence head", "",
           "Signals of the raw network pose that do not use the crystal pose. A larger value means a more doubtful "
           "pose. A pose counts as a failure when it is beyond 1 A of the crystal pose (crystal conformations) or "
           f"beyond the best rigid placement plus {NEAR_LIMIT} A (generated conformations). The AUROC is the "
           "probability that a failing pose has a larger signal than a pose that is found: 0.5 is no better than "
           "chance, 1 is a perfect ranking.", "",
           "| condition | failing poses of 140 | " + " | ".join(names[s] for s in TRUST_SIGNALS) + " |",
           "|---|---:|" + "---:|" * len(TRUST_SIGNALS)]
    for t in TRUST_TAGS:
        a = v["auroc_all"][t]
        mark = "" if t in TRUST_RANK_TAGS else " (fewer than 10 failures: not in the mean)"
        out.append(f"| `{t}`{mark} | {v['failures'][t]} | " + " | ".join(f"{a[s]:.2f}" for s in TRUST_SIGNALS) + " |")
    out += ["| mean over the five conditions of the test (T1) | | "
            + " | ".join(f"{v['auroc'][s]['mean']:.2f}" for s in TRUST_SIGNALS) + " |", ""]
    out += ["Routing to `mcs` (conditions `loso_generated` and `gen_loso_generated`, 280 ligands, protein held out, "
            f"generated conformations). The network pose alone is found for {v['net_share']:.1%}, `mcs` alone "
            f"for {v['mcs_share']:.1%}, a perfect ranking would give {v['oracle_share']:.1%}.", "",
            f"| signal | share found when {TRUST_SEND:.0%} of the ligands (largest signal) take the `mcs` pose | "
            "share that the validation threshold does not trust | share found with the validation threshold |",
            "|---|---:|---:|---:|"]
    for s in TRUST_SIGNALS:
        r = v["route"][s]
        out.append(f"| {names[s]} | {r['share']:.1%} | {r['untrusted']:.0%} | {r['threshold_share']:.1%} |")
    out += ["", "The test, for every candidate (T1: the mean AUROC is at least "
            f"{TRUST_GAIN_AUC} above the head and the interval of the difference is above zero; T2: the routed share "
            f"is at least {TRUST_GAIN_ROUTED} above the head, the interval is above zero, and it is within "
            f"{TRUST_SLACK} of `mcs` alone; T3: the validation threshold does not trust between "
            f"{TRUST_UNTRUSTED[0]:.0%} and {TRUST_UNTRUSTED[1]:.0%} of the ligands and the routed share is within "
            f"{TRUST_SLACK} of `mcs` alone):", ""]
    for s, c in v["candidates"].items():
        d1, d2 = c["auroc_difference"], c["route_difference"]
        out.append(f"* {names[s]}: (T1) mean AUROC {d1[0]:+.3f} against the head (interval {d1[1]:+.3f} to "
                   f"{d1[2]:+.3f}): {'yes' if c['t1'] else 'no'}; (T2) routed share {d2[0]:+.3f} against the head "
                   f"(interval {d2[1]:+.3f} to {d2[2]:+.3f}): {'yes' if c['t2'] else 'no'}; (T3) "
                   f"{c['untrusted']:.0%} not trusted: {'yes' if c['t3'] else 'no'}.")
    out += [""]
    cr = v["crystal_refine"]
    out += ["Crystal conformations, protein held out: share within 1 A when the "
            f"{TRUST_SEND:.0%} most doubtful poses are refined (the network pose alone: "
            + ", ".join(f"`{t}` {cr[t]['net']:.1%}" for t in cr) + "):", "",
            "| signal | " + " | ".join(f"`{t}`" for t in cr) + " |", "|---|" + "---:|" * len(cr)]
    for s in TRUST_SIGNALS:
        out.append(f"| {names[s]} | " + " | ".join(f"{cr[t][s]:.1%}" for t in cr) + " |")
    out += [""]
    if v["chosen"]:
        out += [f"**The test is met for {names[v['chosen']]}.** It replaces the head.", ""]
    else:
        out += ["**No candidate passes all three parts** (T1 to T3 were named before the run). The head stays.", ""]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["pool", "train", "judge", "loso", "leak", "reconform",
                                        "control", "generated", "confs", "gentrain", "genjudge",
                                        "genloso", "genlosojudge", "trust"])
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--tag", choices=["pooled", "loso"], default="pooled")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None, help="processes of --stage confs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    if a.stage == "pool":
        stage_pool(a.force)
    elif a.stage == "train":
        stage_train(a.force, a.threads)
    elif a.stage == "judge":
        stage_judge(a.sets, a.tag, a.force, a.threads)
    elif a.stage in ("control", "generated"):
        stage_judge(a.sets, a.stage, a.force, a.threads)
    elif a.stage == "loso":
        stage_loso(a.sets, a.force, a.threads)
    elif a.stage == "confs":
        stage_confs(a.force, a.workers)
    elif a.stage == "gentrain":
        stage_gentrain(a.force, a.threads)
    elif a.stage == "genjudge":
        for tag in GEN_TAGS:
            stage_judge(a.sets, tag, a.force, a.threads)
    elif a.stage == "genloso":
        stage_genloso(a.sets, a.force, a.threads)
    elif a.stage == "genlosojudge":
        for tag in LOSO_TAGS:
            stage_judge(a.sets, tag, a.force, a.threads)
    elif a.stage == "trust":
        stage_trust(a.sets, a.force, a.threads)
    elif a.stage == "leak":
        stage_leak(a.force)
    elif a.stage == "reconform":
        stage_reconform(a.sets, a.force, a.threads)
    if a.report:
        print(write_table())


if __name__ == "__main__":
    main()
