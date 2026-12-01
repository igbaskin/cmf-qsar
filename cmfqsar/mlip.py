"""A machine-learned interatomic potential as a source of geometries and charges (plan item ND5).

The fields of this program are computed from conformations and partial charges that come from a
force field (MMFF) or a charge increment (Gasteiger). `cmfqsar/xtb.py` and `cmfqsar/orca.py`
add quantum-chemical charges as ``prop:`` fields. This module adds a third source: the
machine-learned potential UMA (the checkpoint and the task head of `cmfqsar/pretrained.py`),
which gives forces of density-functional quality on a GPU in a fraction of a second.

What the potential gives, and what it does not
----------------------------------------------
UMA returns an energy, forces and a stress. It has **no head for partial charges**: the task
``omol`` lists those three outputs and no others. So the item has two parts.

* **Geometry.** :func:`relax_molecules` moves the atoms of a molecule to a minimum of the
  potential (FIRE, a small number of steps) and returns the new positions. A superimposed series
  stops being superimposed when every molecule is relaxed alone. :func:`superpose` therefore
  fits the relaxed molecule back onto its starting positions by a rigid rotation and move
  (the method of Kabsch) and reports how far the heavy atoms are from where they were.
* **Charges.** :class:`ChargeHead` is a ridge regression from the hidden state of an atom to a
  partial charge. The hidden states are the rotation-invariant features of
  `cmfqsar/pretrained.py`, 384 numbers per atom. The training targets are Hirshfeld charges of
  density-functional (ORCA) calculations that the repository already holds. The charges of one
  molecule are then shifted by one number so that they sum to the formal charge of the molecule
  (:func:`conserve_charge`). The head is a readout trained on top of the potential. It is not
  part of the potential.

The functions that run the model (:func:`relax_molecules`, :func:`atom_features`) need
``fairchem-core`` and a GPU. In this project they run in the WSL environment of
``examples/corrosion_fe110`` through ``benchmarks/uma_relax_wsl.py``, which loads this file on
its own, so the top of this file imports NumPy only. Everything else here needs NumPy, and
RDKit for the two functions that handle a molecule.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

MODEL = "uma-s-1p2p1"
TASK = "omol"
#: the name of the atom property that carries the charges of the head
PROP = "q_uma"
#: the settings of the relaxation, fixed before any measurement
FMAX = 0.05            # eV per Å
MAX_STEPS = 150
MAX_MOVE = 0.1         # Å, the largest move of one atom in one step


# ---------------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------------

def superpose(moving: np.ndarray, reference: np.ndarray, mask: Optional[np.ndarray] = None):
    """Fit `moving` onto `reference` by a rigid rotation and move (the method of Kabsch).

    The fit uses the atoms where `mask` is true (default: all). Returns ``(fitted, rmsd)``:
    the coordinates of *all* atoms of `moving` after the fit, and the root-mean-square distance
    of the masked atoms from their reference positions after the fit. A mirror image is never
    produced: the rotation has a determinant of +1.
    """
    P = np.asarray(moving, float)
    Q = np.asarray(reference, float)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"expected two arrays of shape (atoms, 3), got {P.shape} and {Q.shape}")
    sel = np.ones(len(P), bool) if mask is None else np.asarray(mask, bool)
    if int(sel.sum()) < 3:
        raise ValueError("at least three atoms are needed to fit one molecule onto another")
    pc, qc = P[sel].mean(axis=0), Q[sel].mean(axis=0)
    H = (P[sel] - pc).T @ (Q[sel] - qc)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d if d != 0 else 1.0])
    R = Vt.T @ D @ U.T
    fitted = (P - pc) @ R.T + qc
    rmsd = float(np.sqrt(np.mean(np.sum((fitted[sel] - Q[sel]) ** 2, axis=1))))
    return fitted, rmsd


def with_geometry(mol, positions: np.ndarray):
    """A copy of an RDKit molecule with the coordinates of its first conformer replaced."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    P = np.asarray(positions, float)
    if mol.GetNumConformers() == 0 or len(P) != mol.GetNumAtoms():
        raise ValueError("the positions do not match the atoms of the molecule")
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for i, (x, y, z) in enumerate(P):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    return m


# ---------------------------------------------------------------------------------------------
# charges
# ---------------------------------------------------------------------------------------------

def conserve_charge(q: np.ndarray, total: float = 0.0) -> np.ndarray:
    """Shift the charges of one molecule by one number so that they sum to `total`."""
    q = np.asarray(q, float)
    if q.size == 0:
        return q.copy()
    return q - (float(q.sum()) - float(total)) / q.size


@dataclass
class ChargeHead:
    """A ridge regression from the invariant features of an atom to its partial charge.

    ``fit`` standardises every feature on the training atoms, so that the one ridge setting
    `lam` means the same for all of them. ``predict`` gives the charges of the atoms of one
    molecule, shifted to sum to the formal charge of the molecule.
    """
    lam: float = 10.0
    mean_: Optional[np.ndarray] = None
    scale_: Optional[np.ndarray] = None
    coef_: Optional[np.ndarray] = None
    bias_: float = 0.0
    n_atoms_: int = 0

    def fit(self, features: np.ndarray, charges: np.ndarray) -> "ChargeHead":
        X = np.asarray(features, float)
        y = np.asarray(charges, float)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("expected one row of features and one charge for every atom")
        if len(y) < 10:
            raise ValueError("at least ten atoms are needed to fit the head")
        self.mean_ = X.mean(axis=0)
        s = X.std(axis=0)
        self.scale_ = np.where(s > 1e-12, s, 1.0)
        Z = (X - self.mean_) / self.scale_
        self.bias_ = float(y.mean())
        A = Z.T @ Z + float(self.lam) * len(y) * np.eye(Z.shape[1])
        self.coef_ = np.linalg.solve(A, Z.T @ (y - self.bias_))
        self.n_atoms_ = int(len(y))
        return self

    def raw(self, features: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("the head is not fitted")
        Z = (np.asarray(features, float) - self.mean_) / self.scale_
        return Z @ self.coef_ + self.bias_

    def predict(self, features: np.ndarray, total: float = 0.0) -> np.ndarray:
        """The charges of the atoms of one molecule, summing to `total`."""
        return conserve_charge(self.raw(features), total)

    def save(self, path: str) -> None:
        np.savez(path, mean=self.mean_, scale=self.scale_, coef=self.coef_,
                 bias=np.array(self.bias_), lam=np.array(self.lam), n_atoms=np.array(self.n_atoms_))

    @classmethod
    def load(cls, path: str) -> "ChargeHead":
        with np.load(path, allow_pickle=False) as z:
            h = cls(lam=float(z["lam"]))
            h.mean_, h.scale_, h.coef_ = z["mean"], z["scale"], z["coef"]
            h.bias_, h.n_atoms_ = float(z["bias"]), int(z["n_atoms"])
        return h


def annotate_charges(mol, charges: np.ndarray, name: str = PROP):
    """A copy of an RDKit molecule with the charges as the atom property `name`."""
    from cmfqsar.orca import annotate

    return annotate(mol, {name: np.asarray(charges, float)}, {})


# ---------------------------------------------------------------------------------------------
# the model (needs fairchem-core and a GPU)
# ---------------------------------------------------------------------------------------------

def _pretrained():
    """`cmfqsar/pretrained.py`, imported as a package module or loaded from its file."""
    try:
        from . import pretrained
        return pretrained
    except ImportError:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrained.py")
        spec = importlib.util.spec_from_file_location("cmf_pretrained_standalone", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod


def _hooked_calculator(model: str, task: str, device: str):
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    unit = pretrained_mlip.get_predict_unit(model, device=device, inference_settings="batch")
    store: Dict[str, object] = {}
    head = None
    for name, module in unit.model.named_modules():
        if name.endswith("energyandforcehead.head"):
            head = module
    if head is None:
        raise RuntimeError("the head with the embeddings was not found in the model")
    head.register_forward_hook(lambda _m, _i, out: store.update(out=out))
    return FAIRChemCalculator(unit, task_name=task), store


def _atoms(numbers, positions, charge, calc):
    from ase import Atoms

    a = Atoms(numbers=np.asarray(numbers, int), positions=np.asarray(positions, float))
    q = int(charge)
    a.info.update({"charge": q, "spin": _pretrained().electrons_and_spin(numbers, q)})
    a.calc = calc
    return a


def _features_now(store, n_atoms: int) -> np.ndarray:
    state = store["out"]["embeddings"].detach().float().cpu().numpy()
    if state.shape[0] != n_atoms:
        raise RuntimeError(f"{state.shape[0]} hidden states for {n_atoms} atoms")
    return _pretrained().invariant_features(state).astype(np.float32)


def atom_features(molecules: Sequence[dict], model: str = MODEL, task: str = TASK,
                  device: str = "cuda", log=None) -> List[np.ndarray]:
    """The invariant features of every atom of every molecule, at the positions given.

    A molecule is a dictionary with ``numbers``, ``positions`` (in Å) and optionally ``charge``.
    Returns one array of shape (atoms, 384) per molecule.
    """
    calc, store = _hooked_calculator(model, task, device)
    out = []
    for i, m in enumerate(molecules):
        a = _atoms(m["numbers"], m["positions"], m.get("charge", 0), calc)
        a.get_potential_energy()
        out.append(_features_now(store, len(a)))
        if log is not None and (i + 1) % 100 == 0:
            log(f"  {i + 1} of {len(molecules)} molecules")
    return out


def relax_molecules(molecules: Sequence[dict], model: str = MODEL, task: str = TASK,
                    device: str = "cuda", fmax: float = FMAX, max_steps: int = MAX_STEPS,
                    max_move: float = MAX_MOVE, log=None) -> List[dict]:
    """Relax every molecule on the potential and return what the model says about it.

    For each molecule the result has ``positions`` (after the relaxation), ``energy_start`` and
    ``energy_end`` (eV), ``steps``, ``converged`` (the largest force fell below `fmax`),
    ``seconds`` (the whole molecule), ``seconds_single`` (the first forward pass, which gives the
    energy and the features at the given positions), and the invariant ``features_start`` and ``features_end`` of its atoms at the
    two geometries. A molecule that makes the model fail is returned with ``error`` set; the
    run goes on with the next one. With ``max_steps=0`` the atoms do not move: the result holds
    the features at the given positions (both feature arrays are the same) and the time of one
    forward pass.
    """
    from ase.optimize import FIRE

    calc, store = _hooked_calculator(model, task, device)
    out: List[dict] = []
    for i, m in enumerate(molecules):
        t0 = time.time()
        try:
            a = _atoms(m["numbers"], m["positions"], m.get("charge", 0), calc)
            e0 = float(a.get_potential_energy())
            f0 = _features_now(store, len(a))
            t_single = time.time() - t0
            if int(max_steps) <= 0:        # one forward pass: the features at the given positions
                out.append({"positions": a.get_positions().copy(), "energy_start": e0,
                            "energy_end": e0, "steps": 0, "converged": False,
                            "seconds": time.time() - t0, "seconds_single": t_single,
                            "features_start": f0, "features_end": f0, "error": ""})
                continue
            opt = FIRE(a, logfile=None, maxstep=float(max_move))
            converged = bool(opt.run(fmax=float(fmax), steps=int(max_steps)))
            calc.reset()
            e1 = float(a.get_potential_energy())
            f1 = _features_now(store, len(a))
            out.append({"positions": a.get_positions().copy(), "energy_start": e0,
                        "energy_end": e1, "steps": int(opt.get_number_of_steps()),
                        "converged": converged, "seconds": time.time() - t0,
                        "seconds_single": t_single, "features_start": f0,
                        "features_end": f1, "error": ""})
        except Exception as exc:  # the model may fail on an odd molecule; the set goes on
            out.append({"positions": np.asarray(m["positions"], float), "energy_start": float("nan"),
                        "energy_end": float("nan"), "steps": 0, "converged": False,
                        "seconds": time.time() - t0, "seconds_single": float("nan"),
                        "features_start": None,
                        "features_end": None, "error": f"{type(exc).__name__}: {exc}"})
        if log is not None and (i + 1) % 50 == 0:
            log(f"  {i + 1} of {len(molecules)} molecules")
    return out
