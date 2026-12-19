#!/usr/bin/env python
"""
Does the field around a carbon atom predict its C 1s binding energy? (plan item LP6)

X-ray photoelectron spectroscopy (XPS) measures the energy needed to remove a core electron.
For carbon this is the C 1s binding energy, near 290 eV, and it shifts by up to about 10 eV with
the chemical surroundings of the atom.  The value belongs to one atom, so the sample is the atom
and its surroundings: the atom-centred environment of `cmfqsar/localenv.py` (plan item LP2).

The data are the two sets of the AugerNet release (Fouda, Zenodo 10.5281/zenodo.19688196,
CC BY 4.0).  `--fetch` downloads them into `benchmarks/cache/xps/augernet_data/`; nothing is
copied into the repository.

* **computed**: 2,116 molecules from QM9 with 1 to 9 heavy atoms, a computed binding energy on
  each of their 8,637 carbon atoms;
* **measured**: 113 molecules with 2 to 23 heavy atoms, a measured gas-phase binding energy on
  570 carbon atoms.  The release splits them into 63 validation and 50 evaluation molecules.

Each molecule is one `.xyz` file and one `_out.txt` file with a value per atom in the same order
(`-1` where there is none).  Bonds are perceived from the geometry.

How it is measured
------------------
* **Inside the computed set**: cross-validation with whole molecules held out.
* **On the measured set**: every model is fitted on all computed atoms and predicts the measured
  atoms.  The measured molecules are larger than the computed ones, so this also tests
  extrapolation in size.  A setting is chosen on the validation molecules and scored on the
  evaluation molecules, as the AugerNet preprint does (arXiv 2604.27070: a mean absolute error of
  0.27 eV on the validation and 0.33 eV on the evaluation molecules, from all 2,116 computed
  molecules).
* **References**, on the same samples and folds:
  - the mean of the training set;
  - a lookup by bonded environment (Morgan environments, the mean of the training atoms that
    share the deepest environment);
  - an atom-centred count: the type of the atom and the atom types in distance shells, out to
    8.5 A and out to 1.8, 2.8 and 3.8 A, with a linear and with a Gaussian kernel;
  - the potential model of XPS shifts: a linear regression on the partial charge of the atom and
    the electrostatic potential at its nucleus from the charges of the other atoms, and the same
    two numbers with a Gaussian kernel.  The charges are Gasteiger charges or GFN2-xTB Mulliken
    charges at the given geometry (one xtb call per molecule, about 0.1 s);
  - the counts with the two xtb numbers added.
* **The field model**: the five fields of the molecule under a Gaussian envelope about the atom,
  the rotation-invariant autocorrelation of that environment, kernel ridge regression; alone and
  with the two xtb numbers added.
* **Intervals** are bootstrapped over molecules, not atoms.

The spectrum
------------
`--spectrum` turns the predicted lines of a measured molecule into a spectrum: one Voigt profile
of the same area per carbon atom.  It fits five models of the stored run again with their stored
settings (about one minute), checks that the lines are those of the stored run, and compares each
spectrum with the curve built from the measured line positions with the same line shape.  The
release holds line positions and no recorded curves, so this measures the positions of the lines;
it does not test the line shape, the vibrational structure or the intensities.  It writes
`spectrum.json` (with the predicted lines of every measured molecule), `spectra.png` and a second
part of `table.md`.

Usage
-----
    python benchmarks/run_xps.py --fetch                 # download the two archives
    python benchmarks/run_xps.py --max-molecules 200     # a quick look
    python benchmarks/run_xps.py --max-molecules 1000    # the stored result (about 45 minutes)
    python benchmarks/run_xps.py                         # all 2,116 molecules (about 3 hours)
    python benchmarks/run_xps.py --spectrum              # spectra from the lines of the stored result
    python benchmarks/run_xps.py --report                # write the table from the stored result
    python benchmarks/run_xps.py --report-all            # the table of the run on all molecules
    python benchmarks/run_xps.py --max-molecules 1000 --seed 1   # another set of folds
    python benchmarks/run_xps.py --folds-report          # the spread over the sets of folds
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdDetermineBonds  # noqa: E402

from cmfqsar.atomtargets import AtomTargets  # noqa: E402
from cmfqsar.fields import FieldSet, build_fields  # noqa: E402
from cmfqsar.localenv import (count_features, count_kernel, cross_validate_lams,  # noqa: E402
                              environment, local_features, local_kernel, types_of, _ridge_path)
from run_local import as_local_result, environment_ids, hose_lookup  # noqa: E402

DATA = os.path.join(HERE, "cache", "xps", "augernet_data")
RESULTS = os.path.join(HERE, "results", "xps")
RHOS = (0.25, 0.5, 1.0, 2.0, 4.0)
#: shell edges of the short count references, in A: bonded neighbours, then one and two more shells
SHORT_SHELLS = ((1.8,), (1.8, 2.8), (1.8, 2.8, 3.8))
#: the two raw archives of the release, with their SHA-256
ARCHIVES = {
    "calc_cebe.tar.gz": "2f71327d144c20179e2945f71532886061babd89a9a7a0943a8cd84c9e1aa279",
    "exp_cebe.tar.gz": "e6e8b8923ec46593456044d6e5f4f7435d1ef4137a48711c26f9a84d15feeaf5",
}
RECORD = "https://zenodo.org/api/records/19688196/files/{name}/content"
#: what the stored result was run with
STORED = 1000
LAMS = (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
#: width of a Gaussian kernel, as a multiple of the median distance between samples
WIDTHS = (0.5, 1.0, 2.0, 4.0, 8.0)
HOSE_DEPTH = 4


def _say(text):
    print(text, flush=True)


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #

def fetch():
    """Download the two raw archives, check their SHA-256 and unpack them into the cache."""
    import hashlib
    import tarfile
    import urllib.request

    os.makedirs(DATA, exist_ok=True)
    for name, digest in ARCHIVES.items():
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            _say(f"downloading {name}")
            urllib.request.urlretrieve(RECORD.format(name=name), path)
        with open(path, "rb") as fh:
            got = hashlib.sha256(fh.read()).hexdigest()
        if got != digest:
            raise SystemExit(f"{name}: SHA-256 {got} is not the recorded {digest}")
        with tarfile.open(path) as tar:
            tar.extractall(DATA, filter="data")
        _say(f"{name}: checked and unpacked")


def read_xyz(path):
    """Symbols and coordinates of one file; the computed files are in the QM9 layout."""
    with io.open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    n = int(lines[0].split()[0])
    sym, xyz = [], []
    for line in lines[2:2 + n]:
        p = line.replace("*^", "e").split()
        sym.append(p[0])
        xyz.append([float(p[1]), float(p[2]), float(p[3])])
    return sym, np.asarray(xyz, float)


def to_mol(sym, xyz):
    """An RDKit molecule with bonds perceived from the geometry, atoms in the order of the file."""
    block = f"{len(sym)}\n\n" + "\n".join(f"{s} {x:.8f} {y:.8f} {z:.8f}"
                                          for s, (x, y, z) in zip(sym, xyz))
    mol = Chem.MolFromXYZBlock(block)
    how = "bond orders"
    try:
        full = Chem.Mol(mol)
        rdDetermineBonds.DetermineBonds(full, charge=0)
        mol = full
    except Exception:
        how = "connectivity only"
        rdDetermineBonds.DetermineConnectivity(mol)
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)
    return mol, how


def read_set(name, max_molecules=0):
    """Molecules, their names and one value array per molecule (not a number = no value)."""
    d = os.path.join(DATA, name)
    if not os.path.isdir(d):
        raise SystemExit(f"{d} is missing. Run benchmarks/run_xps.py --fetch first.")
    stems = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".xyz") and not f.startswith("._"))
    if max_molecules:
        stems = stems[::max(1, len(stems) // max_molecules)][:max_molecules]
    mols, names, values, how = [], [], [], {}
    for s in stems:
        sym, xyz = read_xyz(os.path.join(d, s + ".xyz"))
        v = np.loadtxt(os.path.join(d, s + "_out.txt"), ndmin=1)
        if len(v) != len(sym):
            raise ValueError(f"{s}: {len(v)} values for {len(sym)} atoms")
        v = np.where((v > 0) & (np.asarray(sym) == "C"), v, np.nan)
        mol, h = to_mol(sym, xyz)
        how[h] = how.get(h, 0) + 1
        mols.append(mol)
        names.append(s)
        values.append(v)
    return mols, names, values, how


# --------------------------------------------------------------------------- #
# Descriptors that are not fields
# --------------------------------------------------------------------------- #

def xtb_charges(mols, names, tag, jobs=4):
    """GFN2-xTB Mulliken charges of every molecule at the geometry of its file, one array each.

    One xtb call per molecule in `benchmarks/cache/xps/xtb/<tag>/<name>/`; a finished job is
    reused.  The atoms keep the order of the file.
    """
    from concurrent.futures import ThreadPoolExecutor
    from cmfqsar.xtb import Config, run_job

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = Config(opt=False, fukui=False)
    root = os.path.join(HERE, "cache", "xps", "xtb", tag)

    def work(k):
        d = os.path.join(root, names[k])
        os.makedirs(d, exist_ok=True)
        m = mols[k]
        xyz = m.GetConformer().GetPositions()
        with open(os.path.join(d, "geom.xyz"), "w", newline="\n") as fh:
            fh.write(f"{m.GetNumAtoms()}\n{names[k]}\n" + "\n".join(
                f"{a.GetSymbol()} {x:.8f} {y:.8f} {z:.8f}"
                for a, (x, y, z) in zip(m.GetAtoms(), xyz)) + "\n")
        q = run_job(d, cfg, 0, 1).charges
        if len(q) != m.GetNumAtoms():
            raise ValueError(f"{names[k]}: xtb returned {len(q)} charges")
        return np.asarray(q, float)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(work, range(len(mols))))


def potential_rows(mols, targets, charges=None):
    """Per measured atom: its partial charge and the potential at its nucleus, in e and e/A.

    The potential is the sum of q_j / r_ij over the other atoms.  These two numbers are the
    classical potential model of XPS chemical shifts.  The charges are Gasteiger charges, or the
    arrays given in `charges` (one per molecule).
    """
    out = np.zeros((len(targets), 2))
    cache = {}
    for r in range(len(targets)):
        k, i = int(targets.molecule[r]), int(targets.atom[r])
        if k not in cache:
            m = Chem.Mol(mols[k])
            if charges is None:
                Chem.rdPartialCharges.ComputeGasteigerCharges(m)
                q = np.array([a.GetDoubleProp("_GasteigerCharge") for a in m.GetAtoms()], float)
                q = np.where(np.isfinite(q), q, 0.0)
            else:
                q = np.asarray(charges[k], float)
            xyz = m.GetConformer().GetPositions()
            dist = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
            np.fill_diagonal(dist, np.inf)
            cache[k] = (q, (q[None, :] / dist).sum(axis=1))
        q, v = cache[k]
        out[r] = q[i], v[i]
    return out


def gaussian_kernel(A, B, width):
    a2 = (A * A).sum(axis=1)[:, None]
    b2 = (B * B).sum(axis=1)[None, :]
    d2 = np.maximum(a2 + b2 - 2.0 * A @ B.T, 0.0)
    return np.exp(-d2 / (2.0 * width * width))


def median_distance(X, seed=0, n=1500):
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(X), size=min(n, len(X)), replace=False)
    S = X[rows]
    d2 = np.maximum((S * S).sum(1)[:, None] + (S * S).sum(1)[None, :] - 2.0 * S @ S.T, 0.0)
    d = np.sqrt(d2[np.triu_indices(len(S), 1)])
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 1.0


def standardise(X, Xt):
    mu, sd = X.mean(axis=0), X.std(axis=0)
    keep = sd > 1e-12
    return (X[:, keep] - mu[keep]) / sd[keep], (Xt[:, keep] - mu[keep]) / sd[keep]


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def scores(y, p):
    e = p - y
    return dict(mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e * e))),
                offset=float(np.mean(e)), mae_centred=float(np.mean(np.abs(e - e.mean()))),
                r2=float(1.0 - np.sum(e * e) / np.sum((y - y.mean()) ** 2)),
                r=float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else float("nan"))


def boot_mae_difference(y, pa, pb, molecule, runs=2000, seed=0):
    """Mean absolute error of `a` minus that of `b`, with an interval over molecules."""
    ea, eb = np.abs(pa - y), np.abs(pb - y)
    ids = np.unique(molecule)
    sa = np.array([ea[molecule == k].sum() for k in ids])
    sb = np.array([eb[molecule == k].sum() for k in ids])
    n = np.array([(molecule == k).sum() for k in ids], float)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(runs):
        pick = rng.integers(0, len(ids), len(ids))
        out.append((sa[pick].sum() - sb[pick].sum()) / n[pick].sum())
    return [float(ea.mean() - eb.mean()), float(np.percentile(out, 2.5)),
            float(np.percentile(out, 97.5))]


def cross_validated(name, K, targets, folds, seed):
    """The best ridge of the grid for one kernel on the computed set."""
    return max(cross_validate_lams(K, targets, LAMS, folds, seed, name=name), key=lambda r: r.q2)


def kernel_model(name, K, Kx, targets, y_ext, folds, seed, note="", res=None):
    """Cross-validate a kernel on the computed set, then fit on all of it and predict `Kx` rows."""
    t0 = time.time()
    if res is None:
        res = cross_validated(name, K, targets, folds, seed)
    (a, b), = _ridge_path(K, targets.y, [res.lam])
    ext = Kx @ a + b
    return dict(name=name, note=note, lam=float(res.lam), cv=scores(targets.y, res.predicted),
                external=scores(y_ext, ext), cv_pred=res.predicted, ext_pred=ext,
                seconds=round(time.time() - t0))


def best_width(name, X, Xx, targets, y_ext, folds, seed, note=""):
    """The same with a Gaussian kernel, the width chosen by the cross-validation."""
    A, B = standardise(X, Xx)
    m = median_distance(A)        # a fixed sample, so that the seed changes the folds only
    best, tried = None, {}
    for w in WIDTHS:
        res = cross_validated(name, gaussian_kernel(A, A, w * m), targets, folds, seed)
        tried[w] = float(res.mae)
        if best is None or res.mae < best[1].mae:
            best = (w, res)
    w, res = best
    got = kernel_model(name, gaussian_kernel(A, A, w * m), gaussian_kernel(B, A, w * m), targets,
                       y_ext, folds, seed, note=f"{note}width {w:g} x median", res=res)
    got["width"], got["widths_tried"] = w, tried
    return got


def run(max_molecules=0, folds=5, seed=0, rhos=RHOS, results=RESULTS):
    RDLogger.DisableLog("rdApp.*")
    t_all = time.time()
    mols, names, values, how = read_set("calc_cebe", max_molecules)
    xmols, xnames, xvalues, xhow = read_set("exp_cebe", 0)
    targets = AtomTargets.from_arrays(values, name="C 1s")
    xt = AtomTargets.from_arrays(xvalues, name="C 1s")
    _say(f"computed: {len(targets)} carbon atoms in {targets.n_measured_molecules} molecules; "
         f"bond perception {how}")
    _say(f"measured: {len(xt)} carbon atoms in {xt.n_measured_molecules} molecules; "
         f"bond perception {xhow}")
    y, yx = targets.y, xt.y
    fl = targets.folds(folds, seed)
    rows = []

    def add(row):
        rows.append(row)
        c, e = row["cv"], row["external"]
        _say(f"  {row['name']:44s} computed MAE {c['mae']:.3f} r2 {c['r2']:+.3f} | measured MAE "
             f"{e['mae']:.3f} (offset {e['offset']:+.2f}, centred {e['mae_centred']:.3f}) "
             f"r {e['r']:+.3f}  [{row.get('note', '')}]")

    # the mean
    pm = np.zeros(len(y))
    for te in fl:
        pm[te] = y[np.setdiff1d(np.arange(len(y)), te)].mean()
    add(dict(name="mean of the training set", cv=scores(y, pm),
             external=scores(yx, np.full(len(yx), y.mean())), cv_pred=pm,
             ext_pred=np.full(len(yx), y.mean()), note=""))

    # the lookup by bonded environment
    ids = environment_ids(mols, targets, depth=HOSE_DEPTH)
    idx = environment_ids(xmols, xt, depth=HOSE_DEPTH)
    pred, _ = hose_lookup(ids, y, fl)
    both = np.vstack([ids, idx])
    pe, depth = hose_lookup(both, np.concatenate([y, np.zeros(len(yx))]),
                            [np.arange(len(y), len(y) + len(yx))])
    add(dict(name=f"lookup by bonded environment, {HOSE_DEPTH} bonds", cv=scores(y, pred),
             external=scores(yx, pe[len(y):]), cv_pred=pred, ext_pred=pe[len(y):],
             note=f"measured atoms read at depth: "
                  f"{ {int(d): int((depth[len(y):] == d).sum()) for d in np.unique(depth[len(y):])} }"))

    # the potential model, with Gasteiger charges and with GFN2-xTB charges
    t0 = time.time()
    q_xtb, qx_xtb = xtb_charges(mols, names, "calc"), xtb_charges(xmols, xnames, "exp")
    _say(f"  xtb charges in {time.time() - t0:.0f} s")
    P, Px = potential_rows(mols, targets), potential_rows(xmols, xt)
    Q, Qx = potential_rows(mols, targets, q_xtb), potential_rows(xmols, xt, qx_xtb)
    for label, A, Ax in (("Gasteiger", P, Px), ("xtb", Q, Qx)):
        po = np.zeros(len(y))
        design = np.column_stack([np.ones(len(y)), A])
        for te in fl:
            tr = np.setdiff1d(np.arange(len(y)), te)
            coef = np.linalg.lstsq(design[tr], y[tr], rcond=None)[0]
            po[te] = design[te] @ coef
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        px = np.column_stack([np.ones(len(yx)), Ax]) @ coef
        add(dict(name=f"linear regression on {label} charge and potential", cv=scores(y, po),
                 external=scores(yx, px), cv_pred=po, ext_pred=px,
                 note=f"E = {coef[0]:.2f} {coef[1]:+.2f} q {coef[2]:+.2f} V"))
        add(best_width(f"Gaussian kernel on {label} charge and potential", A, Ax, targets, yx,
                       folds, seed))

    # fields and counts
    fieldset = FieldSet.create()
    fields = [build_fields(m, fieldset, name=n) for m, n in zip(mols, names)]
    xfields = [build_fields(m, fieldset, name=n) for m, n in zip(xmols, xnames)]
    if fields[0].n_atoms != mols[0].GetNumAtoms():
        raise SystemExit("the fields do not keep every atom of the file in its order")
    types = types_of(fields, min_atoms=10)
    C, Cx = count_features(fields, targets, types), count_features(xfields, xt, types)
    add(kernel_model("atom-centred counts, linear", count_kernel(C), count_kernel(C, Cx),
                     targets, yx, folds, seed, note=f"{len(types)} atom types in 6 shells"))
    add(best_width("atom-centred counts, Gaussian kernel", C, Cx, targets, yx, folds, seed))
    CQ, CQx = np.hstack([C, Q]), np.hstack([Cx, Qx])
    add(kernel_model("counts with xtb charge and potential, linear", count_kernel(CQ),
                     count_kernel(CQ, CQx), targets, yx, folds, seed))
    add(best_width("counts with xtb charge and potential, Gaussian", CQ, CQx, targets, yx,
                   folds, seed))
    # the same counts with short shells: a short envelope is compared with a short count
    for edges in SHORT_SHELLS:
        S, Sx = count_features(fields, targets, types, edges), count_features(xfields, xt, types,
                                                                              edges)
        tag = f"counts to {edges[-1]:g} A"
        add(kernel_model(f"{tag}, linear", count_kernel(S), count_kernel(S, Sx), targets, yx,
                         folds, seed))
        add(best_width(f"{tag}, Gaussian kernel", S, Sx, targets, yx, folds, seed))
        add(best_width(f"{tag}, with xtb charge and potential, Gaussian", np.hstack([S, Q]),
                       np.hstack([Sx, Qx]), targets, yx, folds, seed))

    for rho in rhos:
        t0 = time.time()
        envs = [environment(fields[int(targets.molecule[r])], int(targets.atom[r]), rho)
                for r in range(len(targets))]
        xenvs = [environment(xfields[int(xt.molecule[r])], int(xt.atom[r]), rho)
                 for r in range(len(xt))]
        X, Xx = local_features(envs), local_features(xenvs)
        note = (f"{X.shape[1]} channels, {np.mean([e.n_atoms for e in envs]):.1f} atoms per "
                f"environment, features {time.time() - t0:.0f} s")
        add(kernel_model(f"local field, rho {rho:g}, linear", local_kernel(X),
                         local_kernel(X, Xx), targets, yx, folds, seed, note=note))
        add(best_width(f"local field, rho {rho:g}, Gaussian kernel", X, Xx, targets, yx, folds,
                       seed))
        add(best_width(f"local field, rho {rho:g}, with xtb charge and potential, Gaussian",
                       np.hstack([X, Q]), np.hstack([Xx, Qx]), targets, yx, folds, seed))

    # differences against the strongest reference on the measured set
    refs = [r for r in rows if not r["name"].startswith("local field")]
    ref = min(refs, key=lambda r: r["external"]["mae"])
    ref_cv = min(refs, key=lambda r: r["cv"]["mae"])
    _say(f"strongest reference on the measured set: {ref['name']}; inside the computed set: "
         f"{ref_cv['name']}")
    small = np.array([xmols[int(k)].GetNumHeavyAtoms() <= 9 for k in xt.molecule])
    lists = {}
    for part in ("val", "eval"):
        with io.open(os.path.join(DATA, "exp_cebe", f"mol_list_{part}.txt")) as fh:
            lists[part] = {line.strip() for line in fh if line.strip()}
    in_val = np.array([xnames[int(k)] in lists["val"] for k in xt.molecule])
    in_eval = np.array([xnames[int(k)] in lists["eval"] for k in xt.molecule])
    _say(f"published split of the measured set: validation {len(lists['val'])} molecules, "
         f"{int(in_val.sum())} atoms; evaluation {len(lists['eval'])} molecules, "
         f"{int(in_eval.sum())} atoms; in neither {int((~in_val & ~in_eval).sum())} atoms")
    for r in rows:
        r["validation"] = scores(yx[in_val], r["ext_pred"][in_val])
        r["evaluation"] = scores(yx[in_eval], r["ext_pred"][in_eval])
    _say("  mean absolute error on the published validation / evaluation molecules, eV")
    for r in rows:
        _say(f"    {r['name']:66s} {r['validation']['mae']:.3f} / {r['evaluation']['mae']:.3f}")
    families = (("field", [r for r in rows if r["name"].startswith("local field")]),
                ("reference", [r for r in rows if not r["name"].startswith("local field")]))
    chosen = {}
    for family, members in families:
        pick = min(members, key=lambda r: r["validation"]["mae"])
        pick_cv = min(members, key=lambda r: r["cv"]["mae"])
        chosen[family] = pick
        _say(f"  {family} model chosen on the validation molecules: {pick['name']}, evaluation "
             f"MAE {pick['evaluation']['mae']:.3f}; chosen by the cross-validation: "
             f"{pick_cv['name']}, evaluation MAE {pick_cv['evaluation']['mae']:.3f}")
    gap = boot_mae_difference(yx[in_eval], chosen["field"]["ext_pred"][in_eval],
                              chosen["reference"]["ext_pred"][in_eval], xt.molecule[in_eval],
                              seed=seed)
    _say(f"  chosen field model minus chosen reference on the evaluation molecules: "
         f"{gap[0]:+.3f} [{gap[1]:+.3f}, {gap[2]:+.3f}]")
    gap_all = boot_mae_difference(yx, chosen["field"]["ext_pred"], chosen["reference"]["ext_pred"],
                                  xt.molecule, seed=seed)
    _say(f"  the same on all measured atoms: {gap_all[0]:+.3f} [{gap_all[1]:+.3f}, "
         f"{gap_all[2]:+.3f}]")
    for r in rows:
        r["external_against_reference"] = boot_mae_difference(yx, r["ext_pred"], ref["ext_pred"],
                                                              xt.molecule, seed=seed)
        r["cv_against_reference"] = boot_mae_difference(y, r["cv_pred"], ref_cv["cv_pred"],
                                                        targets.molecule, seed=seed)
        r["external_small"] = scores(yx[small], r["ext_pred"][small])
        r["external_large"] = scores(yx[~small], r["ext_pred"][~small])
        if r["name"].startswith("local field"):
            d, lo, hi = r["external_against_reference"]
            c, clo, chi = r["cv_against_reference"]
            _say(f"  {r['name']}: measured MAE minus reference {d:+.3f} [{lo:+.3f}, {hi:+.3f}]; "
                 f"computed {c:+.3f} [{clo:+.3f}, {chi:+.3f}]")
    out = dict(folds=folds, seed=seed, n_computed=len(y), n_computed_molecules=len(mols),
               n_measured=len(yx), n_measured_molecules=len(xmols),
               n_measured_small=int(small.sum()), bond_perception=dict(computed=how, measured=xhow),
               spread=dict(computed=float(np.std(y)), measured=float(np.std(yx))),
               chosen={k: v["name"] for k, v in chosen.items()}, chosen_gap=gap, chosen_gap_all=gap_all,
               max_molecules=int(max_molecules),
               reference_external=ref["name"], reference_cv=ref_cv["name"],
               rows=[{k: v for k, v in r.items() if k not in ("cv_pred", "ext_pred")}
                     for r in rows],
               minutes=round((time.time() - t_all) / 60.0, 1))
    os.makedirs(results, exist_ok=True)
    tag = "c1s" if max_molecules == STORED else f"c1s_{max_molecules or 'all'}"
    if seed:
        # another set of folds: its own file, and the stored result and its table stay
        tag = f"c1s_{max_molecules or 'all'}_seed{seed}"
    with io.open(os.path.join(results, f"{tag}.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    _say(f"done in {out['minutes']} min")
    if seed:
        return out
    if max_molecules == STORED:
        write_table(results)
    elif not max_molecules:
        write_table(results, "c1s_all")
    return out


def report(results=RESULTS, tag="c1s"):
    """The table of a stored result, as text: "c1s" (1,000 molecules) or "c1s_all" (all)."""
    path = os.path.join(results, f"{tag}.json")
    if not os.path.exists(path):
        need = "--max-molecules 1000" if tag == "c1s" else "without --max-molecules"
        return f"No stored result. Run benchmarks/run_xps.py {need} first.\n"
    with io.open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    title = "# C 1s binding energies of carbon atoms (plan item LP6)"
    if tag != "c1s":
        title += ": all computed molecules"
    L = [title, "",
         f"Training: {d['n_computed']} carbon atoms of {d['n_computed_molecules']} computed "
         f"molecules of the AugerNet release ({d['folds']} folds, whole molecules held out). "
         f"Test: {d['n_measured']} measured values in {d['n_measured_molecules']} molecules, "
         f"split by the release into validation and evaluation molecules. "
         f"Standard deviation of the values: {d['spread']['computed']:.2f} eV computed, "
         f"{d['spread']['measured']:.2f} eV measured.", "",
         "Mean absolute error in eV. \"Small\" and \"large\" are the measured molecules with at "
         "most 9 and with more than 9 heavy atoms; the computed molecules have at most 9.", "",
         "| Model | Computed set, cross-validation | Validation molecules | Evaluation molecules "
         "| Small molecules | Large molecules | Setting |",
         "|---|---|---|---|---|---|---|"]
    for r in d["rows"]:
        setting = r.get("note", "") or ""
        if r.get("lam") is not None:
            setting = (setting + "; " if setting else "") + f"ridge {r['lam']:g}"
        L.append(f"| {r['name']} | {r['cv']['mae']:.3f} | {r['validation']['mae']:.3f} | "
                 f"{r['evaluation']['mae']:.3f} | {r['external_small']['mae']:.3f} | "
                 f"{r['external_large']['mae']:.3f} | {setting} |")
    g, ga = d["chosen_gap"], d["chosen_gap_all"]
    L += ["",
          f"Field model chosen on the validation molecules: {d['chosen']['field']}. "
          f"Reference chosen on the validation molecules: {d['chosen']['reference']}.", "",
          f"Field model minus reference, mean absolute error in eV with a 95 % interval over "
          f"molecules: {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}] on the evaluation molecules, "
          f"{ga[0]:+.3f} [{ga[1]:+.3f}, {ga[2]:+.3f}] on all measured atoms.", "",
          "Published network on the same split (arXiv 2604.27070, all 2,116 computed molecules): "
          "0.27 eV on the validation and 0.33 eV on the evaluation molecules.", ""]
    # the spectra are built from the run on 1,000 molecules, so they belong to its table only
    more = spectrum_report(results) if tag == "c1s" else ""
    return "\n".join(L) + ("\n" + more if more else "")


def folds_report(results=RESULTS):
    """The spread of every row over the sets of folds of the run on 1,000 molecules, as text."""
    import glob

    paths = [os.path.join(results, "c1s.json")] + sorted(
        glob.glob(os.path.join(results, f"c1s_{STORED}_seed*.json")))
    runs = []
    for path in paths:
        if os.path.exists(path):
            with io.open(path, encoding="utf-8") as fh:
                runs.append(json.load(fh))
    if len(runs) < 2:
        return ("Fewer than two sets of folds. Run benchmarks/run_xps.py --max-molecules 1000 "
                "--seed 1 (and 2, 3, ...) first.\n")
    seeds = [d["seed"] for d in runs]
    by = [{r["name"]: r for r in d["rows"]} for d in runs]
    parts = (("cv", "Computed set, cross-validation"), ("validation", "Validation molecules"),
             ("evaluation", "Evaluation molecules"))
    L = ["# C 1s binding energies: the spread over sets of folds (plan item LP6)", "",
         f"{len(runs)} runs on {runs[0]['n_computed_molecules']} computed molecules that differ "
         f"only in the set of {runs[0]['folds']} folds (seeds {', '.join(str(k) for k in seeds)}). "
         "The folds decide the ridge parameter and the kernel width of a model. The model is "
         "then fitted on all computed atoms, so the folds change the errors on the measured "
         "molecules only through these two settings.", "",
         "Mean absolute error in eV: the mean over the sets, and the lowest and the highest set "
         "in brackets. The last column lists the kernel widths that were chosen, in units of "
         "the median distance.", "",
         "| Model | " + " | ".join(t for _, t in parts) + " | Kernel widths chosen |",
         "|---|---|---|---|---|"]
    for name in by[0]:
        cells = []
        for key, _ in parts:
            v = np.array([b[name][key]["mae"] for b in by])
            cells.append(f"{v.mean():.3f} ({v.min():.3f} to {v.max():.3f})")
        widths = sorted({b[name]["width"] for b in by if b[name].get("width") is not None})
        L.append(f"| {name} | " + " | ".join(cells) + " | "
                 + (", ".join(f"{w:g}" for w in widths) if widths else "") + " |")
    L += ["", "## The comparison of the gate in each set of folds", "",
          "The field model and the reference are chosen on the validation molecules. The "
          "difference is the mean absolute error of the field model minus that of the reference "
          "on the evaluation molecules, in eV, with a 95 % interval over molecules.", "",
          "| Seed | Field model chosen | Reference chosen | Difference |", "|---|---|---|---|"]
    for d in runs:
        g = d["chosen_gap"]
        L.append(f"| {d['seed']} | {d['chosen']['field']} | {d['chosen']['reference']} | "
                 f"{g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}] |")
    a = "local field, rho 1, with xtb charge and potential, Gaussian"
    b = "counts to 1.8 A, with xtb charge and potential, Gaussian"
    L += ["", "## One fixed pair of models in each set of folds", "",
          f"Field model: {a}. Reference: {b}. No model is chosen here, so the difference shows "
          "the effect of the folds alone. Mean absolute error on the evaluation molecules, eV.",
          "", "| Seed | Field model | Reference | Difference |", "|---|---|---|---|"]
    diffs = []
    for d, rows in zip(runs, by):
        fa, fb = rows[a]["evaluation"]["mae"], rows[b]["evaluation"]["mae"]
        diffs.append(fa - fb)
        L.append(f"| {d['seed']} | {fa:.3f} | {fb:.3f} | {fa - fb:+.3f} |")
    diffs = np.array(diffs)
    L += ["", f"Mean difference {diffs.mean():+.3f} eV; standard deviation over the sets "
              f"{diffs.std(ddof=1):.3f} eV; the field model is the better one in "
              f"{int((diffs < 0).sum())} of {len(diffs)} sets.", ""]
    return "\n".join(L)


def write_folds_table(results=RESULTS):
    text = folds_report(results)
    with io.open(os.path.join(results, "table_folds.md"), "w", encoding="utf-8",
                 newline="\n") as fh:
        fh.write(text)
    return text


def write_table(results=RESULTS, tag="c1s"):
    text = report(results, tag)
    name = "table.md" if tag == "c1s" else "table_all.md"
    with io.open(os.path.join(results, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


# --------------------------------------------------------------------------- #
# The spectrum built from the lines
# --------------------------------------------------------------------------- #

#: Gaussian part of a line (instrument and vibrations): full widths at half maximum, in eV
FWHMS = (0.3, 0.6, 1.0)
#: the width of the main table and of the figure
FWHM_MAIN = 0.6
#: Lorentzian part of a line (the lifetime of the C 1s hole): full width at half maximum, in eV
LIFETIME = 0.10
#: the largest shift of the energy scale that the comparison may apply, and its step, in eV
MAX_SHIFT, SHIFT_STEP = 2.0, 0.01
#: a maximum is counted as a peak when its prominence is at least this part of the highest point
PEAK_PROMINENCE = 0.05
#: a molecule has "several lines" when its measured values span more than this, in eV
SEVERAL_LINES = 0.05
#: the models whose lines are turned into spectra; the last two are the models that the stored
#: run chose on the validation molecules
SPECTRUM_FIELD = "local field, rho 1, with xtb charge and potential, Gaussian"
SPECTRUM_REFERENCE = "counts to 1.8 A, with xtb charge and potential, Gaussian"
SPECTRUM_MODELS = ("mean of the training set",
                   "linear regression on xtb charge and potential",
                   "local field, rho 1, Gaussian kernel",
                   SPECTRUM_REFERENCE, SPECTRUM_FIELD)
_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def curve(lines, grid, fwhm):
    """The spectrum of a set of lines on an energy grid: one Voigt profile of unit area a line."""
    from scipy.special import voigt_profile
    d = np.asarray(grid, float)[:, None] - np.asarray(lines, float)[None, :]
    return voigt_profile(d, fwhm * _SIGMA, 0.5 * LIFETIME).sum(axis=1)


def overlap(a, b, fwhm, shifts=(0.0,)):
    """The integral of the product of two spectra, with the lines `a` moved by each shift.

    No grid is needed.  The product of two Voigt profiles integrates to a Voigt profile of the
    distance between their centres, with the two Gaussian variances and the two Lorentzian
    widths added.
    """
    from scipy.special import voigt_profile
    d = np.asarray(a, float)[:, None] - np.asarray(b, float)[None, :]
    s = np.asarray(shifts, float)
    return voigt_profile(d[None, :, :] + s[:, None, None], fwhm * _SIGMA * np.sqrt(2.0),
                         LIFETIME).sum(axis=(1, 2))


def similarity(a, b, fwhm, shifts=(0.0,)):
    """Overlap of two spectra divided by the square root of their self-overlaps: 1 = identical.

    It is the cosine between the two curves, so the total intensity does not matter.
    """
    return overlap(a, b, fwhm, shifts) / np.sqrt(overlap(a, a, fwhm)[0] * overlap(b, b, fwhm)[0])


def n_peaks(lines, fwhm):
    """The number of maxima in the spectrum of the lines."""
    from scipy.signal import find_peaks
    grid = np.arange(min(lines) - 3.0, max(lines) + 3.0, 0.01)
    c = curve(lines, grid, fwhm)
    return int(len(find_peaks(c, prominence=PEAK_PROMINENCE * c.max())[0]))


def _refit(row, X, Xx, y, seed):
    """Predictions of one stored Gaussian-kernel row for the measured atoms, with its settings."""
    A, B = standardise(X, Xx)
    w = row["width"] * median_distance(A, seed)
    (a, b), = _ridge_path(gaussian_kernel(A, A, w), y, [row["lam"]])
    return gaussian_kernel(B, A, w) @ a + b


def measured_lines(seed=0, results=RESULTS):
    """Predicted C 1s lines of the measured molecules from the models of `SPECTRUM_MODELS`.

    Every model is fitted on the computed atoms of the stored run with the ridge and the kernel
    width of its stored row; no setting is chosen again.  Returns the measured molecules, their
    atom index, and one array of predictions per model.
    """
    path = os.path.join(results, "c1s.json")
    if not os.path.exists(path):
        raise SystemExit("No stored result. Run benchmarks/run_xps.py --max-molecules 1000 first.")
    with io.open(path, encoding="utf-8") as fh:
        stored = json.load(fh)
    if (stored["chosen"]["field"], stored["chosen"]["reference"]) != (SPECTRUM_FIELD,
                                                                     SPECTRUM_REFERENCE):
        raise SystemExit(f"the stored run chose {stored['chosen']}; SPECTRUM_FIELD and "
                         "SPECTRUM_REFERENCE in run_xps.py name other models")
    by_name = {r["name"]: r for r in stored["rows"]}
    RDLogger.DisableLog("rdApp.*")
    mols, names, values, _ = read_set("calc_cebe", stored["max_molecules"])
    xmols, xnames, xvalues, _ = read_set("exp_cebe", 0)
    targets = AtomTargets.from_arrays(values, name="C 1s")
    xt = AtomTargets.from_arrays(xvalues, name="C 1s")
    y = targets.y
    Q = potential_rows(mols, targets, xtb_charges(mols, names, "calc"))
    Qx = potential_rows(xmols, xt, xtb_charges(xmols, xnames, "exp"))
    fieldset = FieldSet.create()
    fields = [build_fields(m, fieldset, name=n) for m, n in zip(mols, names)]
    xfields = [build_fields(m, fieldset, name=n) for m, n in zip(xmols, xnames)]
    types = types_of(fields, min_atoms=10)
    S = count_features(fields, targets, types, SHORT_SHELLS[0])
    Sx = count_features(xfields, xt, types, SHORT_SHELLS[0])
    X = local_features([environment(fields[int(targets.molecule[r])], int(targets.atom[r]), 1.0)
                        for r in range(len(targets))])
    Xx = local_features([environment(xfields[int(xt.molecule[r])], int(xt.atom[r]), 1.0)
                         for r in range(len(xt))])
    coef = np.linalg.lstsq(np.column_stack([np.ones(len(y)), Q]), y, rcond=None)[0]
    lines = {
        "mean of the training set": np.full(len(xt), y.mean()),
        "linear regression on xtb charge and potential":
            np.column_stack([np.ones(len(xt)), Qx]) @ coef,
        "local field, rho 1, Gaussian kernel":
            _refit(by_name["local field, rho 1, Gaussian kernel"], X, Xx, y, seed),
        SPECTRUM_REFERENCE: _refit(by_name[SPECTRUM_REFERENCE], np.hstack([S, Q]),
                                   np.hstack([Sx, Qx]), y, seed),
        SPECTRUM_FIELD: _refit(by_name[SPECTRUM_FIELD], np.hstack([X, Q]), np.hstack([Xx, Qx]),
                               y, seed),
    }
    # the control: the lines must be those of the stored run
    for name in SPECTRUM_MODELS:
        was = by_name[name]["external"]["mae"]
        now = float(np.mean(np.abs(lines[name] - xt.y)))
        _say(f"  {name:62s} measured MAE {now:.4f} (stored run {was:.4f})")
        if abs(now - was) > 0.002:
            raise SystemExit(f"{name}: the lines are not those of the stored run")
    part = {}
    for p, label in (("val", "validation"), ("eval", "evaluation")):
        with io.open(os.path.join(DATA, "exp_cebe", f"mol_list_{p}.txt")) as fh:
            part.update({line.strip(): label for line in fh if line.strip()})
    return xmols, xnames, xt, lines, part, stored


def _mean_difference(a, b, runs=2000, seed=0):
    """Mean of `a - b` over molecules, with a 95 % bootstrap interval."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (runs, len(d)))].mean(axis=1)
    return [float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def run_spectrum(seed=0, results=RESULTS):
    """Build the C 1s spectrum of every measured molecule from the predicted lines and score it.

    The reference curve of a molecule is built from its measured line positions with the same
    line shape, because the release holds line positions and no recorded curves.
    """
    t_all = time.time()
    xmols, xnames, xt, lines, part, stored = measured_lines(seed, results)
    rows_of = [xt.of_molecule(k) for k in range(len(xmols))]
    keep = [k for k in range(len(xmols)) if len(rows_of[k])]
    meas = [xt.y[rows_of[k]] for k in keep]
    several = np.array([m.max() - m.min() > SEVERAL_LINES for m in meas])
    where = np.array([part.get(xnames[k], "neither") for k in keep])
    shifts = np.arange(-MAX_SHIFT, MAX_SHIFT + 0.5 * SHIFT_STEP, SHIFT_STEP)
    zero = int(np.argmin(np.abs(shifts)))
    # the reference without structure: one line for all carbon atoms, at the best energy
    single = {f: np.array([similarity([0.0], v, f, np.arange(v.min(), v.max() + 0.005, 0.01)).max()
                           for v in meas]) for f in FWHMS}
    per = {}
    for name in SPECTRUM_MODELS:
        pred = [lines[name][rows_of[k]] for k in keep]
        m = {f: dict(as_is=[], shifted=[], shift=[], same_peaks=[], rank=[]) for f in FWHMS}
        for f in FWHMS:
            own = np.array([overlap(m_, m_, f)[0] for m_ in meas])
            for j, (p, v) in enumerate(zip(pred, meas)):
                s = similarity(p, v, f, shifts)
                best = int(np.argmax(s))
                m[f]["as_is"].append(float(s[zero]))
                m[f]["shifted"].append(float(s[best]))
                m[f]["shift"].append(float(shifts[best]))
                m[f]["same_peaks"].append(bool(n_peaks(p, f) == n_peaks(v, f)))
                # the measured molecule that the predicted spectrum is most similar to
                to_all = np.array([overlap(p, other, f)[0] for other in meas]) / np.sqrt(own)
                m[f]["rank"].append(int(1 + (np.delete(to_all, j) >= to_all[j]).sum()))
        per[name] = dict(
            by_atom=[float(np.abs(p - v).sum()) for p, v in zip(pred, meas)],
            by_order=[float(np.abs(np.sort(p) - np.sort(v)).sum()) for p, v in zip(pred, meas)],
            centred=[float(np.abs((p - v) - (p - v).mean()).sum()) for p, v in zip(pred, meas)],
            offset=[float(abs((p - v).mean())) for p, v in zip(pred, meas)],
            widths=m)
    n_atoms = np.array([len(v) for v in meas], float)

    def summary(name, pick):
        d = per[name]
        out = dict(n_molecules=int(pick.sum()), n_atoms=int(n_atoms[pick].sum()),
                   n_several=int((pick & several).sum()),
                   mae_by_atom=float(np.sum(np.asarray(d["by_atom"])[pick]) / n_atoms[pick].sum()),
                   mae_by_order=float(np.sum(np.asarray(d["by_order"])[pick])
                                      / n_atoms[pick].sum()),
                   mae_centred_several=float(np.sum(np.asarray(d["centred"])[pick & several])
                                             / n_atoms[pick & several].sum()),
                   offset_several=float(np.mean(np.asarray(d["offset"])[pick & several])),
                   widths={})
        for f in FWHMS:
            w = {k: np.asarray(v) for k, v in d["widths"][f].items()}
            out["widths"][f"{f:g}"] = dict(
                as_is=float(w["as_is"][pick].mean()),
                shifted=float(w["shifted"][pick].mean()),
                shifted_several=float(w["shifted"][pick & several].mean()),
                single_line_several=float(single[f][pick & several].mean()),
                abs_shift=float(np.abs(w["shift"][pick]).mean()),
                same_peaks=float(w["same_peaks"][pick].mean()),
                found=float((w["rank"][pick] == 1).mean()),
                median_rank=float(np.median(w["rank"][pick])))
        return out

    scopes = {"evaluation": where == "evaluation", "all": np.ones(len(keep), bool)}
    table = {s: {name: summary(name, pick) for name in SPECTRUM_MODELS}
             for s, pick in scopes.items()}
    gaps = {}
    for s, pick in scopes.items():
        gaps[s] = {}
        for f in FWHMS:
            a, b = per[SPECTRUM_FIELD]["widths"][f], per[SPECTRUM_REFERENCE]["widths"][f]
            gaps[s][f"{f:g}"] = {
                key: _mean_difference(np.asarray(a[key])[pick], np.asarray(b[key])[pick],
                                      seed=seed) for key in ("as_is", "shifted")}
    for s in scopes:
        _say(f"{s} molecules, Gaussian width {FWHM_MAIN:g} eV")
        for name in SPECTRUM_MODELS:
            t = table[s][name]
            w = t["widths"][f"{FWHM_MAIN:g}"]
            _say(f"  {name:62s} by atom {t['mae_by_atom']:.3f} by order {t['mae_by_order']:.3f} | "
                 f"similarity {w['as_is']:.3f}, shifted {w['shifted']:.3f} "
                 f"(several lines {w['shifted_several']:.3f}) | same peaks "
                 f"{100 * w['same_peaks']:.0f} % | found {100 * w['found']:.0f} %")
        g = gaps[s][f"{FWHM_MAIN:g}"]["as_is"]
        _say(f"  field minus reference, similarity: {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]")
    out = dict(
        seed=seed, fwhms=list(FWHMS), fwhm_main=FWHM_MAIN, lifetime=LIFETIME, max_shift=MAX_SHIFT,
        peak_prominence=PEAK_PROMINENCE, several_lines=SEVERAL_LINES,
        n_computed_molecules=stored["n_computed_molecules"], models=list(SPECTRUM_MODELS),
        field=SPECTRUM_FIELD, reference=SPECTRUM_REFERENCE, table=table, gaps=gaps,
        molecules=[dict(name=xnames[k], part=str(where[j]), several=bool(several[j]),
                        heavy_atoms=int(xmols[k].GetNumHeavyAtoms()),
                        atoms=[int(i) for i in xt.atom[rows_of[k]]],
                        measured=[round(float(v), 3) for v in meas[j]],
                        lines={name: [round(float(v), 3) for v in lines[name][rows_of[k]]]
                               for name in SPECTRUM_MODELS},
                        similarity={name: round(per[name]["widths"][FWHM_MAIN]["as_is"][j], 4)
                                    for name in SPECTRUM_MODELS})
                   for j, k in enumerate(keep)],
        minutes=round((time.time() - t_all) / 60.0, 1))
    os.makedirs(results, exist_ok=True)
    with io.open(os.path.join(results, "spectrum.json"), "w", encoding="utf-8",
                 newline="\n") as fh:
        json.dump(out, fh, indent=1)
    _say(f"done in {out['minutes']} min")
    write_table(results)
    return out


def spectrum_report(results=RESULTS):
    """The part of the table about the spectra, as text; empty without a stored spectrum run."""
    path = os.path.join(results, "spectrum.json")
    if not os.path.exists(path):
        return ""
    with io.open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    main = f"{d['fwhm_main']:g}"
    L = ["## The spectrum built from the predicted lines", "",
         "The spectrum of a molecule is the sum of one line per carbon atom at its predicted "
         "binding energy. Every line has the same area and the same shape: a Voigt profile with "
         f"a Lorentzian width of {d['lifetime']:g} eV (the lifetime of the C 1s hole) and a "
         "Gaussian width that stands for the instrument and the vibrations. All widths are full "
         "widths at half maximum. Vibrational structure and shake-up lines are not modelled.", "",
         "The release holds measured line positions and no recorded curves. So the curve that a "
         "predicted spectrum is compared with is built from the measured line positions with the "
         "same line shape.", "",
         "* **Line error, atom known**: mean absolute error in eV when each predicted line is "
         "compared with the measured line of the same atom.",
         "* **Line error, by energy order**: the same when the lines of a molecule are matched in "
         "order of energy. This is what a spectrum can show, because it does not say which atom "
         "gives which line.",
         "* **Offset of a molecule** and **error of the line spacings**: the error of a line is "
         "split into the mean error of the lines of its molecule (the offset; its mean absolute "
         "value over molecules is given) and the rest (the mean absolute error of the lines "
         "after the offset of their molecule is removed). Both are for the molecules with "
         "several different lines.",
         "* **Similarity**: the integral of the product of the two curves divided by the square "
         "root of their two self-integrals (the cosine); 1 means identical curves. Mean over "
         "molecules.",
         f"* **Similarity after a shift**: the highest similarity when the predicted spectrum "
         f"may move as a whole by up to {d['max_shift']:g} eV, as after a calibration of the "
         "energy scale. For a molecule with one measured line it is 1 whenever the predicted "
         "line is within that shift, so the value for the molecules with several different "
         "lines is given too.",
         f"* **Same number of peaks**: the molecules whose two curves have the same number of "
         f"maxima (prominence at least {100 * d['peak_prominence']:g} % of the highest point).",
         "* **Own molecule found**: the molecules whose predicted spectrum is more similar to "
         "their own measured-line spectrum than to that of every other measured molecule.", ""]
    for scope, title in (("evaluation", "Evaluation molecules"), ("all", "All measured molecules")):
        t = d["table"][scope]
        first = t[d["models"][0]]
        L += [f"### {title}: {first['n_molecules']} molecules, {first['n_atoms']} lines, "
              f"{first['n_several']} molecules with several different lines; Gaussian width "
              f"{main} eV", "",
              "| Model | Line error, atom known, eV | Line error, by energy order, eV | Offset of "
              "a molecule, eV | Error of the line spacings, eV | Similarity | Similarity after "
              "a shift | Similarity after a shift, molecules with several lines | Same number of "
              "peaks, % | Own molecule found, % |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for name in d["models"]:
            r, w = t[name], t[name]["widths"][main]
            L.append(f"| {name} | {r['mae_by_atom']:.3f} | {r['mae_by_order']:.3f} | "
                     f"{r['offset_several']:.3f} | {r['mae_centred_several']:.3f} | "
                     f"{w['as_is']:.3f} | {w['shifted']:.3f} | {w['shifted_several']:.3f} | "
                     f"{100 * w['same_peaks']:.0f} | {100 * w['found']:.0f} |")
        g, gs = d["gaps"][scope][main]["as_is"], d["gaps"][scope][main]["shifted"]
        L += ["", f"Field model minus reference ({d['field']} minus {d['reference']}), mean "
              f"over molecules with a 95 % interval: similarity {g[0]:+.3f} [{g[1]:+.3f}, "
              f"{g[2]:+.3f}], similarity after a shift {gs[0]:+.3f} [{gs[1]:+.3f}, {gs[2]:+.3f}].",
              "", "Reference without structure: one line for all carbon atoms of a molecule, "
              "placed at the best energy, reaches a similarity of "
              f"{first['widths'][main]['single_line_several']:.3f} on the molecules with several "
              "different lines.", ""]
    L += ["### The effect of the line width, all measured molecules", "",
          "| Gaussian width, eV | Model | Similarity | Similarity after a shift | Same number of "
          "peaks, % | Own molecule found, % |", "|---|---|---|---|---|---|"]
    for f in d["fwhms"]:
        for name in (d["reference"], d["field"]):
            w = d["table"]["all"][name]["widths"][f"{f:g}"]
            L.append(f"| {f:g} | {name} | {w['as_is']:.3f} | {w['shifted']:.3f} | "
                     f"{100 * w['same_peaks']:.0f} | {100 * w['found']:.0f} |")
    w = d["table"]["all"]
    narrow = f"{d['fwhms'][0]:g}"
    L += ["", f"At a Gaussian width of {narrow} eV the reference without structure (one line at "
          "the best energy) reaches "
          f"{w[d['field']]['widths'][narrow]['single_line_several']:.3f} on the molecules with "
          "several different lines, and the two models reach "
          f"{w[d['reference']]['widths'][narrow]['shifted_several']:.3f} and "
          f"{w[d['field']]['widths'][narrow]['shifted_several']:.3f} after a shift. The measured "
          "table gives one value to all atoms of a peak that was not resolved, so a narrow line "
          "counts against a model that separates such atoms, whether the separation is real or "
          "not."]
    if os.path.exists(os.path.join(results, "spectra.png")):
        L += ["", "![Spectra of six measured molecules built from the measured and from the "
              "predicted lines](spectra.png)"]
    return "\n".join(L + [""])


def spectrum_figure(results=RESULTS):
    """Draw the spectra of six measured molecules from the stored lines; returns the path.

    The first is ethyl trifluoroacetate, the standard example of C 1s chemical shifts.  The other
    five are the molecules with several lines at the highest, the upper-quarter, the median, the
    lower-quarter and the lowest similarity of the field model, so they are not chosen by eye.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with io.open(os.path.join(results, "spectrum.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    f, field = d["fwhm_main"], d["field"]
    first = "ethyl-trifluoroacetate-esca"
    rest = sorted((m for m in d["molecules"] if m["several"] and m["name"] != first),
                  key=lambda m: -m["similarity"][field])
    places = (("highest", 0), ("upper quarter", len(rest) // 4), ("median", len(rest) // 2),
              ("lower quarter", (3 * len(rest)) // 4), ("lowest", len(rest) - 1))
    show = [("", m) for m in d["molecules"] if m["name"] == first]
    show += [(label, rest[i]) for label, i in places]
    ink, soft, blue = "#191919", "#666666", "#257de0"
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.4), squeeze=False)
    for ax, (label, m) in zip(axes.ravel(), show):
        meas, pred = np.asarray(m["measured"]), np.asarray(m["lines"][field])
        lo, hi = min(meas.min(), pred.min()) - 2.0, max(meas.max(), pred.max()) + 2.0
        grid = np.arange(lo, hi, 0.01)
        cm, cp = curve(meas, grid, f), curve(pred, grid, f)
        top = max(cm.max(), cp.max())
        ax.fill_between(grid, cm / top, color="#c8c8c8", linewidth=0,
                        label="from the measured lines")
        ax.plot(grid, cp / top, color=blue, linewidth=2.0, label="from the predicted lines")
        ax.vlines(meas, -0.10, -0.02, color=soft, linewidth=1.2)
        ax.vlines(pred, -0.20, -0.12, color=blue, linewidth=1.2)
        ax.set_xlim(hi, lo)
        ax.set_ylim(-0.24, 1.08)
        ax.set_yticks([])
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#b0b0b0")
        ax.tick_params(axis="x", colors=soft, labelsize=8)
        name = m["name"].replace("-esca", "").replace("-", " ")
        ax.set_title(name, fontsize=10, color=ink, loc="left", pad=16)
        ax.text(0.0, 1.03, f"similarity {m['similarity'][field]:.2f}"
                + (f" ({label} of {len(rest)})" if label else "") + f", {len(meas)} lines",
                transform=ax.transAxes, fontsize=8, color=soft)
    for ax in axes[-1]:
        ax.set_xlabel("C 1s binding energy, eV", fontsize=9, color=ink)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"C 1s spectra built from line positions (line width {f:g} eV); the marks "
                 "under each curve are the lines", x=0.01, ha="left", fontsize=10, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(results, "spectra.png")
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    write_table(results)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--max-molecules", type=int, default=0,
                    help="use only this many computed molecules (0 = all)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rho", type=float, nargs="*", default=list(RHOS),
                    help="envelope width parameters of the local field, in 1/A^2")
    ap.add_argument("--fetch", action="store_true", help="download and unpack the two archives")
    ap.add_argument("--report", action="store_true",
                    help="write the table of the stored result and print it")
    ap.add_argument("--report-all", action="store_true",
                    help="write the table of the run on all 2,116 molecules (table_all.md) "
                         "and print it")
    ap.add_argument("--folds-report", action="store_true",
                    help="write the spread over the sets of folds (table_folds.md) and print it")
    ap.add_argument("--spectrum", action="store_true",
                    help="build the spectrum of every measured molecule from the predicted lines "
                         "of the stored run, score it and draw the figure")
    a = ap.parse_args()
    if a.fetch:
        return fetch()
    if a.spectrum:
        run_spectrum(a.seed)
        return _say(f"figure: {spectrum_figure()}")
    if a.report:
        return print(write_table())
    if a.report_all:
        return print(write_table(tag="c1s_all"))
    if a.folds_report:
        return print(write_folds_table())
    run(a.max_molecules, a.folds, a.seed, a.rho)


if __name__ == "__main__":
    main()
