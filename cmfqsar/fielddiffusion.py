"""Steering a pretrained diffusion model of molecules with a fitted CMF model (plan item ND9).

A 3D diffusion model makes a molecule from noise in many small steps.  At each step the network
predicts the noise in the atom positions.  *Guidance* changes that prediction by the gradient of
a score of the molecule, so that the steps move the atoms towards a higher score, in the way a
protein pocket steers a docking model.  Here the score is the activity that a fitted CMF model
predicts, and its gradient with respect to the atom positions is the one of
:mod:`cmfqsar.gradients`.  The generator itself is trained once, without any activity data.

The generator
-------------
The generator is the equivariant diffusion model (EDM) of Hoogeboom, Satorras, Vignac and
Welling (ICML 2022), with the weights that its authors published for the GEOM-Drugs set.  The
source code and the weights are *not* part of this repository.  The class
:class:`EDMGenerator` loads them from a folder that the caller names (the upstream repository
``ehoogeboom/e3_diffusion_for_molecules``, MIT licence).  The arguments file is read with a
restricted unpickler that accepts only a namespace of plain values, and the weights are read
with ``torch.load(weights_only=True)``, so a file with other content is refused.

The generator makes atoms with positions and one of 16 chemical elements, hydrogens included.
It makes no bonds.  A bond is perceived from the distance of two atoms (a table of the upstream
code), and the perception gives single bonds only.  So a molecule from this generator has the
right atoms and a plausible graph, but no aromatic or multiple bonds, and a ring such as benzene
has the formula of a ring of single bonds.  This limits what the fields of a generated molecule
mean, because the charges and the hydrophobic contributions are computed from the graph.

Guidance
--------
At step ``t`` the network predicts the noise ``eps`` of the positions ``z``.  The predicted
molecule is ``x0 = (z - sigma_t eps) / alpha_t``.  The guide receives ``x0`` and the predicted
elements, perceives the bonds, builds the fields and returns the gradient ``g`` of the score.
The gradient is centred (the sum over the atoms is removed, because the model does not move the
centre of gravity) and divided by its root mean square over the atoms, so that the size of the
guidance does not depend on the size of the model's output.  The noise is then changed to

    eps' = eps - scale * sigma_t * g,

which is the guidance of Dhariwal and Nichol (2021) with the gradient taken at the predicted
molecule.  Guidance is applied only in the steps with ``t / T <= start``, because the predicted
molecule of a very noisy state is not a molecule.  If the bonds of the predicted molecule cannot
be perceived or its fields cannot be built, that step is not guided.

PyTorch and RDKit are needed.
"""
from __future__ import annotations

import os
import pickle
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:                                                    # pragma: no cover - import guard
    import torch
except ImportError:                                     # pragma: no cover
    torch = None

#: the folder of the weights inside the upstream repository
WEIGHTS = os.path.join("outputs", "edm_geom_drugs")
#: a molecule that has a larger synthetic-accessibility score is not counted (Ertl and
#: Schuffenhauer 2009: a score above 6 is hard to make)
SA_LIMIT = 6.0


def available() -> bool:
    """Whether PyTorch is installed."""
    return torch is not None


class _PlainUnpickler(pickle.Unpickler):
    """Reads a namespace of plain values and nothing else."""
    ALLOWED = {("argparse", "Namespace")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"the arguments file may not contain {module}.{name}")


def read_arguments(path: str):
    """The training arguments of the generator from its pickle, refusing any other class."""
    with open(path, "rb") as fh:
        return _PlainUnpickler(fh).load()


def guided_noise(eps_x: np.ndarray, grad: np.ndarray, sigma_t: float, scale: float) -> np.ndarray:
    """The noise of the positions after guidance: ``eps - scale * sigma_t * g``.

    `eps_x` and `grad` are (atoms, 3).  The gradient is centred and divided by its root mean
    square over the atoms (a zero gradient gives no guidance).
    """
    g = np.asarray(grad, float)
    g = g - g.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(g * g, axis=1))))
    if not np.isfinite(rms) or rms < 1e-12:
        return np.asarray(eps_x, float).copy()
    return np.asarray(eps_x, float) - float(scale) * float(sigma_t) * g / rms


class EDMGenerator:
    """The pretrained diffusion model, loaded from the folder of the upstream code.

    `upstream` is the folder with ``egnn``, ``equivariant_diffusion``, ``qm9`` and ``configs``,
    and the weights in ``outputs/edm_geom_drugs``.  Sampling makes molecules of the stated
    number of atoms; the network sees only those atoms.
    """

    def __init__(self, upstream: str, weights: str = WEIGHTS):
        if torch is None:
            raise ImportError("PyTorch is needed for the generator")
        folder = os.path.abspath(upstream)
        sys.path.insert(0, folder)
        try:
            from rdkit import Chem                                         # noqa: F401
            from configs.datasets_config import get_dataset_info
            from qm9.models import get_model
            from qm9 import rdkit_functions
        finally:
            sys.path.remove(folder)
        args = read_arguments(os.path.join(folder, weights, "args.pickle"))
        for name, value in (("normalization_factor", 1), ("aggregation_method", "sum")):
            if not hasattr(args, name):
                setattr(args, name, value)
        self.args = args
        self.info = get_dataset_info(args.dataset, args.remove_h)
        self.symbols: List[str] = list(self.info["atom_decoder"])
        self.device = torch.device("cpu")
        self.model, self.sizes, _ = get_model(args, self.device, self.info, None)
        state = torch.load(os.path.join(folder, weights, "generative_model_ema.npy"),
                           map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self._build = rdkit_functions.build_molecule
        self.steps = int(self.model.T)

    # ------------------------------------------------------------------------- the molecule
    def perceive(self, positions: np.ndarray, types: Sequence[int]):
        """The molecule of atoms at `positions` with the bonds that their distances give
        (single bonds only), as an RDKit ``RWMol`` without a conformer."""
        return self._build(torch.as_tensor(np.asarray(positions, float), dtype=torch.float32),
                           torch.as_tensor(np.asarray(types, int)), self.info)

    def symbols_of(self, types: Sequence[int]) -> List[str]:
        return [self.symbols[int(t)] for t in types]

    def sample_sizes(self, n: int, seed: int = 0) -> np.ndarray:
        """`n` numbers of atoms from the distribution of the training set."""
        torch.manual_seed(int(seed))
        return self.sizes.sample(int(n)).numpy()

    # ------------------------------------------------------------------------- the sampling
    def sample(self, n_atoms: int, seed: int = 0,
               guide: Optional[Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]]] = None,
               scale: float = 1.0, start: float = 0.5, log: Optional[Callable[[str], None]] = None
               ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
        """One molecule of `n_atoms` atoms: ``(positions, types, counts)``.

        `guide(positions, types)` returns the gradient of a score with respect to the
        positions, (atoms, 3), or None when it cannot (the step is then not guided).  Without
        a guide this is the sampling of the upstream code.  `counts` holds the number of steps
        that were guided and that were not.
        """
        m = self.model
        n = int(n_atoms)
        torch.manual_seed(int(seed))
        mask = torch.ones(1, n, 1)
        edge = (1 - torch.eye(n)).unsqueeze(0).view(-1, 1)
        counts = {"guided": 0, "skipped": 0}
        with torch.no_grad():
            z = m.sample_combined_position_feature_noise(1, n, mask)
            for s in reversed(range(m.T)):
                s_arr = torch.full((1, 1), float(s)) / m.T
                t_arr = torch.full((1, 1), float(s + 1)) / m.T
                gamma_s, gamma_t = m.gamma(s_arr), m.gamma(t_arr)
                sig2_ts, sig_ts, alpha_ts = m.sigma_and_alpha_t_given_s(gamma_t, gamma_s, z)
                sigma_s = m.sigma(gamma_s, target_tensor=z)
                sigma_t = m.sigma(gamma_t, target_tensor=z)
                alpha_t = m.alpha(gamma_t, target_tensor=z)
                eps = m.phi(z, t_arr, mask, edge, None)
                if guide is not None and (s + 1) / m.T <= float(start):
                    x0 = ((z[:, :, :3] - sigma_t * eps[:, :, :3]) / alpha_t)[0].numpy()
                    cls = slice(3, 3 + m.num_classes)
                    h0 = ((z[:, :, cls] - sigma_t * eps[:, :, cls]) / alpha_t)[0]
                    g = guide(x0.astype(float), h0.argmax(1).numpy())
                    if g is None or not np.all(np.isfinite(g)):
                        counts["skipped"] += 1
                    else:
                        new = guided_noise(eps[0, :, :3].numpy(), g, float(sigma_t), scale)
                        eps = eps.clone()
                        eps[0, :, :3] = torch.as_tensor(new, dtype=eps.dtype)
                        counts["guided"] += 1
                mu = z / alpha_ts - (sig2_ts / alpha_ts / sigma_t) * eps
                sigma = sig_ts * sigma_s / sigma_t
                z = m.sample_normal(mu, sigma, mask, False)
                z = torch.cat([z[:, :, :3] - z[:, :, :3].mean(1, keepdim=True), z[:, :, 3:]], 2)
                if log is not None and s % 100 == 0:
                    log(f"    step {m.T - s} of {m.T}")
            x, h = m.sample_p_xh_given_z0(z, mask, edge, None)
        types = h["categorical"][0].argmax(1).numpy()
        return x[0].numpy().astype(float), types, counts


# --------------------------------------------------------------------------- #
# Turning a generated structure into a molecule with fields
# --------------------------------------------------------------------------- #

def sanitized(generator: EDMGenerator, positions: np.ndarray, types: Sequence[int]):
    """The perceived molecule with a conformer, sanitised; ``None`` if RDKit refuses it."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    mol = generator.perceive(positions, types)
    try:
        Chem.SanitizeMol(mol)
    except Exception:                                   # noqa: BLE001 - RDKit raises several kinds
        return None
    mol = mol.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, p in enumerate(np.asarray(positions, float)):
        conf.SetAtomPosition(i, Point3D(float(p[0]), float(p[1]), float(p[2])))
    mol.AddConformer(conf, assignId=True)
    return mol


def fragments(mol) -> int:
    """The number of connected pieces of a molecule."""
    from rdkit import Chem
    return len(Chem.rdmolops.GetMolFrags(mol))


def largest_piece(generator: EDMGenerator, positions: np.ndarray, types: Sequence[int]
                  ) -> Tuple[np.ndarray, np.ndarray, int]:
    """The atoms of the largest connected piece of a generated structure: ``(positions, types,
    number of pieces)``.  The upstream code counts a molecule as valid by its largest piece in the
    same way."""
    from rdkit import Chem
    positions = np.asarray(positions, float)
    types = np.asarray(types, int)
    pieces = Chem.rdmolops.GetMolFrags(generator.perceive(positions, types))
    keep = np.array(sorted(max(pieces, key=len)), int)
    return positions[keep], types[keep], len(pieces)


def sa_score(mol) -> float:
    """The synthetic-accessibility score of Ertl and Schuffenhauer (RDKit contribution): 1 is
    easy to make, 10 is very hard."""
    from rdkit import Chem
    from rdkit.Chem import RDConfig
    folder = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if folder not in sys.path:
        sys.path.append(folder)
    import sascorer                                                          # noqa: PLC0415
    return float(sascorer.calculateScore(Chem.MolFromSmiles(Chem.MolToSmiles(mol))))


def fields_of(mol, fieldset, name: str = "generated"):
    """The fields of a sanitised molecule with a conformer, or ``None`` if they cannot be built."""
    from .fields import build_fields
    try:
        mf = build_fields(mol, fieldset, name)
    except Exception:                                   # noqa: BLE001
        return None
    if not np.all(np.isfinite(mf.weights)):
        return None
    return mf


class ModelGuide:
    """A guide that follows the predicted activity of a fitted CMF model.

    ``__call__(positions, types)`` perceives the molecule, builds its fields with `fieldset`
    (the field set the model was fitted with) and returns the gradient of the prediction with
    respect to the atom positions, with the per-atom weights held fixed.
    """

    def __init__(self, generator: EDMGenerator, model, fieldset):
        self.generator = generator
        self.model = model
        self.fieldset = fieldset
        self.calls = 0
        self.refused = 0

    def __call__(self, positions: np.ndarray, types: Sequence[int]) -> Optional[np.ndarray]:
        from .gradients import prediction_gradient
        self.calls += 1
        mol = sanitized(self.generator, positions, types)
        mf = None if mol is None else fields_of(mol, self.fieldset)
        if mf is None or mf.coords.shape[0] != len(positions):
            self.refused += 1
            return None
        g = prediction_gradient(self.model, mf, wrt="coords").coords
        return None if g is None else np.asarray(g, float)

    def score(self, positions: np.ndarray, types: Sequence[int]) -> Optional[float]:
        """The predicted activity of a finished structure, or None if it has no fields."""
        from .fields import AtomTable
        mol = sanitized(self.generator, positions, types)
        mf = None if mol is None else fields_of(mol, self.fieldset)
        if mf is None:
            return None
        return float(np.asarray(self.model.predict(AtomTable.from_molecules([mf])), float)[0])
