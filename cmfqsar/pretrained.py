"""A pretrained 3D representation as a kernel view (plan item ND8).

Plan item ND7 stacked a kernel from the bond graph under the field kernels. Plan item ND14b did
the same with the molecule vector of a device trained on the series, and found that such a
vector is fitted to the activities of the training molecules. This module takes the other
route: the embedding of a model that was *pretrained on other data* and is not trained again.
The embedding then holds no activity of the series, so the evidence of plan item E6 can judge
its kernel like any other.

The model is UMA, a machine-learned interatomic potential of the fairchem package (checkpoint
``uma-s-1p2p1``), with its task head for molecules (``omol``). Every atom has a hidden state of 128
channels. The state is a set of spherical-harmonic coefficients, for degrees 0, 1 and 2, so
the state of an atom has 9 numbers in each channel. A rotation of the molecule rotates the
coefficients of degree 1 and 2 and leaves those of degree 0 unchanged. The *invariant features*
of an atom are therefore, for every channel, the coefficient of degree 0 and the lengths of the
vectors of degree 1 and degree 2. They are 3 x 128 = 384 numbers that do not change when the
molecule is rotated or moved. A molecule gets the mean over its atoms, or the sum.

What the module holds
---------------------
* :func:`invariant_features` and :func:`pool` make the vector of a molecule from the hidden
  states of its atoms. They need only NumPy.
* :func:`embed_molecules` runs the model. It needs ``fairchem-core`` and a GPU, and in this
  project it runs in the WSL environment of ``examples/corrosion_fe110`` (see the manual),
  through ``benchmarks/uma_embed_wsl.py``, which loads this file on its own: the environment
  has no RDKit, so the package ``cmfqsar`` does not import there. The
  settings are ``inference_settings="batch"``: the settings that are the default of the
  package keep one compiled system and return the embedding of the first molecule for every
  later one.
* :func:`write_embeddings` and :func:`read_embeddings` store the vectors in a ``.npz`` file, so
  that the model runs once per molecule.
* :func:`embedding_kernel` makes the Gaussian kernel of the stored vectors. It is the kernel of
  plan item ND14b (:func:`cmfqsar.deviceview.gaussian_view`) with every molecule as a training
  molecule, because nothing was trained on the activities.

The model is not part of this program, and the kernel has one parameter, the width of the
Gaussian.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

#: the model and the task head of the released checkpoint that the benchmark uses
MODEL = "uma-s-1p2p1"
TASK = "omol"
#: the degrees of the hidden state: 1 + 3 + 5 numbers in every channel
DEGREES = (1, 3, 5)


def invariant_features(state: np.ndarray) -> np.ndarray:
    """The rotation-invariant features of the hidden states of atoms.

    ``state`` has the shape ``(atoms, 9, channels)``: the coefficients of degree 0 (one), of
    degree 1 (three) and of degree 2 (five) in every channel. The result has the shape
    ``(atoms, 3 * channels)``: the coefficient of degree 0, then the length of the vector of
    degree 1, then the length of the vector of degree 2, each for all channels.
    """
    s = np.asarray(state, float)
    if s.ndim != 3 or s.shape[1] != sum(DEGREES):
        raise ValueError(f"expected (atoms, {sum(DEGREES)}, channels), got {s.shape}")
    l0 = s[:, 0, :]
    l1 = np.sqrt(np.sum(s[:, 1:4, :] ** 2, axis=1))
    l2 = np.sqrt(np.sum(s[:, 4:9, :] ** 2, axis=1))
    return np.concatenate([l0, l1, l2], axis=1)


def pool(features: np.ndarray, how: str = "mean") -> np.ndarray:
    """One vector for a molecule from the features of its atoms: ``mean`` or ``sum``."""
    f = np.asarray(features, float)
    if how == "mean":
        return f.mean(axis=0)
    if how == "sum":
        return f.sum(axis=0)
    raise ValueError(f"how must be 'mean' or 'sum', not {how!r}")


def write_embeddings(path: str, names: Sequence[str], mean: np.ndarray, total: np.ndarray,
                     **extra) -> None:
    """Store the pooled vectors of a set of molecules (``mean`` and ``sum`` over the atoms)."""
    np.savez_compressed(path, names=np.asarray([str(n) for n in names]),
                        mean=np.asarray(mean, np.float32), sum=np.asarray(total, np.float32),
                        **{k: np.asarray(v) for k, v in extra.items()})


def read_embeddings(path: str) -> Dict[str, np.ndarray]:
    """The file that :func:`write_embeddings` made: ``names``, ``mean``, ``sum`` and the rest."""
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["names"] = np.asarray([str(n) for n in out["names"]])
    if len(out["names"]) != len(out["mean"]) or len(out["mean"]) != len(out["sum"]):
        raise ValueError(f"{path}: the vectors are not one row per molecule")
    return out


def embedding_kernel(vectors: np.ndarray, width: float = 1.0) -> np.ndarray:
    """The Gaussian kernel of molecule vectors, over all molecules, with a diagonal of one.

    The vectors are centred on the mean over all molecules and divided by one number for the
    whole block; the width is ``width`` times the median distance of two molecules.
    """
    from . import deviceview as DV      # not at the top: the script that runs the
    V = np.asarray(vectors, float)      # model loads this file without the package
    return DV.gaussian_view(V, np.arange(len(V)), width)


def electrons_and_spin(numbers: Sequence[int], charge: int) -> int:
    """The spin multiplicity 1 (even number of electrons) or 2 (odd) of a molecule."""
    n = int(sum(int(z) for z in numbers)) - int(charge)
    return 2 if n % 2 else 1


def embed_molecules(molecules: Sequence[dict], model: str = MODEL, task: str = TASK,
                    device: str = "cuda", log=None) -> Dict[str, np.ndarray]:
    """The pooled invariant embedding of every molecule.

    Every molecule is a dictionary with ``numbers`` (atomic numbers), ``positions`` (in Å) and
    optionally ``charge``. Returns ``mean`` and ``sum`` (molecules, 384), the ``energy`` the
    model gives, and ``atoms`` (the number of atoms). Needs ``fairchem-core`` and a GPU.
    """
    from ase import Atoms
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
    calc = FAIRChemCalculator(unit, task_name=task)
    mean: List[np.ndarray] = []
    total: List[np.ndarray] = []
    energy: List[float] = []
    atoms_n: List[int] = []
    for i, m in enumerate(molecules):
        charge = int(m.get("charge", 0))
        a = Atoms(numbers=np.asarray(m["numbers"], int), positions=np.asarray(m["positions"], float))
        a.info.update({"charge": charge, "spin": electrons_and_spin(m["numbers"], charge)})
        a.calc = calc
        energy.append(float(a.get_potential_energy()))
        state = store["out"]["embeddings"].detach().float().cpu().numpy()
        if state.shape[0] != len(a):
            raise RuntimeError(f"molecule {i}: {state.shape[0]} embeddings for {len(a)} atoms")
        f = invariant_features(state)
        mean.append(pool(f, "mean"))
        total.append(pool(f, "sum"))
        atoms_n.append(len(a))
        if log is not None and (i + 1) % 200 == 0:
            log(f"  {i + 1} of {len(molecules)} molecules")
    return {"mean": np.asarray(mean), "sum": np.asarray(total),
            "energy": np.asarray(energy), "atoms": np.asarray(atoms_n, int)}
