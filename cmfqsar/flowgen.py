"""A flow-matching generator of 3D molecules, steered by a fitted CMF model (plan item ND13).

The generator is FlowMol3 (Dunn and Koes, 2025; MIT licence), trained by its authors on
GEOM-Drugs.  It makes a molecule from noise in 250 steps.  The atom positions follow an ordinary
differential equation.  The atom types, the formal charges and the bonds follow a continuous-time
Markov chain, that is, random jumps.  Unlike the generator of ND9 (EDM), it makes bonds with their
orders, so a generated molecule is a molecule and not a cloud of atoms.

What this module adds to the upstream code
------------------------------------------
``FlowMolGenerator.sample`` runs the upstream sampler and, in the late steps, moves the end
point that the network predicts.  The end point is read as a molecule (atom types, charges and bond
orders by the largest probability), a guide gives the gradient of a score with respect to its atom
positions, and the predicted positions are moved by ``scale * (1 - t)`` along that gradient
(centred, divided by its root mean square over the atoms).  The factor ``1 - t`` is the noise
level of the linear path at the time ``t``, which is what the factor ``sigma_t`` of ND9 is for the
noise of a diffusion model.  The steps before ``start`` are not guided.

``FlowMolGenerator.latent_ascent`` is the second mode of the item.  The latent code of a molecule
is its starting noise, the positions at ``t = 0``.  Given the sequence of atom types and bonds of
one sample, the positions are a differentiable function of that code, so the gradient of the score
of the finished molecule is carried back through the 250 steps, and the code is moved along it.
The atom types and bonds are not differentiable (they are jumps), so each new code is sampled
again with the same random numbers for the jumps.  The method says so in its result: the code is
exact for the positions only.

The upstream code and the weights are fetched by ``benchmarks/prepare_flowmol.py`` into
``benchmarks/cache/flowmol/upstream``.  They need Python 3.10, PyTorch with CUDA and the graph
library DGL, which this repository does not require; the script
``benchmarks/flowmol_env.sh`` builds a WSL environment for them.  ``available()``
says whether the modules can be imported.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UPSTREAM = os.path.join(ROOT, "benchmarks", "cache", "flowmol", "upstream")
MODEL = "flowmol3"


def available(upstream: str = UPSTREAM) -> bool:
    """True if the upstream code, the weights and the libraries they need can be used."""
    if not os.path.exists(os.path.join(upstream, "flowmol", "trained_models", MODEL, "checkpoints",
                                       "last.ckpt")):
        return False
    try:
        if upstream not in sys.path:
            sys.path.insert(0, upstream)
        os.environ.setdefault("WANDB_MODE", "disabled")
        import dgl  # noqa: F401
        import flowmol  # noqa: F401
        import torch
        return bool(torch.cuda.is_available())
    except Exception:                                   # noqa: BLE001
        return False


# --------------------------------------------------------------------------- #
# Pure functions (no torch needed)
# --------------------------------------------------------------------------- #

def moved_endpoint(x1: np.ndarray, grad: np.ndarray, t: float, scale: float) -> np.ndarray:
    """The predicted end point `x1` (atoms, 3) after guidance.

    The gradient is centred and divided by its root mean square over the atoms; a zero or
    non-finite gradient leaves `x1` as it is.  The move is ``scale * (1 - t)`` long.
    """
    g = np.asarray(grad, float)
    g = g - g.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(g * g, axis=1))))
    if not np.isfinite(rms) or rms < 1e-12:
        return np.asarray(x1, float).copy()
    return np.asarray(x1, float) + float(scale) * (1.0 - float(t)) * g / rms


def molecule_from_arrays(positions: np.ndarray, symbols: Sequence[str], charges: Sequence[int],
                         bonds: Sequence[Tuple[int, int, int]], sanitize: bool = True):
    """An RDKit molecule with one conformer, or None if RDKit rejects it.

    `bonds` holds ``(i, j, order)`` with order 1, 2 or 3; atoms of the same index in `positions`
    and `symbols`.  Hydrogens are explicit atoms of the molecule.
    """
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    kinds = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    rw = Chem.RWMol()
    for s, c in zip(symbols, charges):
        a = Chem.Atom(str(s))
        if int(c) != 0:
            a.SetFormalCharge(int(c))
        rw.AddAtom(a)
    for i, j, o in bonds:
        if int(o) in kinds and int(i) != int(j) and rw.GetBondBetweenAtoms(int(i), int(j)) is None:
            rw.AddBond(int(i), int(j), kinds[int(o)])
    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for k, (x, y, z) in enumerate(np.asarray(positions, float)):
        conf.SetAtomPosition(k, Point3D(float(x), float(y), float(z)))
    conf.Set3D(True)
    mol.AddConformer(conf, assignId=True)
    if sanitize:
        try:
            Chem.SanitizeMol(mol)
        except Exception:                               # noqa: BLE001
            return None
    return mol


def largest_piece(mol):
    """The molecule's largest connected piece as a new molecule with its conformer, and the
    number of pieces."""
    from rdkit import Chem
    pieces = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    big = max(pieces, key=lambda m: m.GetNumAtoms())
    return big, len(pieces)


@dataclass
class FlowSample:
    """One generated molecule."""
    seed: int
    mol: object                      # sanitised RDKit molecule with a conformer, or None
    positions: np.ndarray            # (atoms, 3) of the molecule that was built (fakes removed)
    symbols: List[str]
    charges: List[int]
    bonds: List[Tuple[int, int, int]]
    n_nodes: int                     # nodes of the sampled graph, fake atoms included
    guided: int = 0
    skipped: int = 0
    latent: Optional[np.ndarray] = None


# --------------------------------------------------------------------------- #
# The generator
# --------------------------------------------------------------------------- #

class FlowMolGenerator:
    """FlowMol3 with guidance of the predicted end point and a latent-code ascent."""

    def __init__(self, upstream: str = UPSTREAM, device: str = "cuda:0"):
        if upstream not in sys.path:
            sys.path.insert(0, upstream)
        os.environ.setdefault("WANDB_MODE", "disabled")
        import flowmol
        import torch
        self.torch = torch
        self.device = device
        self.model = flowmol.load_pretrained(MODEL).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.symbols = list(self.model.atom_type_map)
        self.n_types = len(self.symbols)           # the class after the elements is the fake atom
        self.fake_atoms = bool(self.model.fake_atoms)
        self._guide: Optional[Callable] = None
        self._scale = 1.0
        self._start = 0.5
        self._counts = {"guided": 0, "skipped": 0}
        self._record: Optional[list] = None
        self.model.vector_field.register_forward_hook(self._hook, with_kwargs=True)

    # ----------------------------------------------------------------- reading a prediction
    def endpoint_arrays(self, x1, a_p, c_p, e_p, g, upper_edge_mask):
        """Positions, symbols, charges and bonds of a predicted end point, fake atoms removed.

        Returns ``(positions, symbols, charges, bonds, kept)`` with `kept` the node indices that
        are not fake atoms.
        """
        a = a_p.argmax(-1).detach().cpu().numpy()
        kept = np.where(a < self.n_types)[0] if self.fake_atoms else np.arange(len(a))
        index = {int(k): i for i, k in enumerate(kept)}
        symbols = [self.symbols[int(a[k])] for k in kept]
        charges = (c_p.argmax(-1).detach().cpu().numpy()[kept] - 2).tolist()
        src, dst = g.edges()
        src = src[upper_edge_mask].detach().cpu().numpy()
        dst = dst[upper_edge_mask].detach().cpu().numpy()
        order = e_p.argmax(-1).detach().cpu().numpy()
        bonds = [(index[int(s)], index[int(d)], int(o)) for s, d, o in zip(src, dst, order)
                 if o > 0 and int(s) in index and int(d) in index]
        pos = x1.detach().cpu().numpy().astype(float)[kept]
        return pos, symbols, charges, bonds, kept

    # ----------------------------------------------------------------- the guidance hook
    def _hook(self, module, args, kwargs, output):
        if self._record is not None:
            g = args[0]
            self._record.append({"t": float(kwargs["t"][0]), "a": g.ndata["a_t"].clone(),
                                 "c": g.ndata["c_t"].clone(), "e": g.edata["e_t"].clone()})
        if self._guide is None:
            return output
        t = float(kwargs["t"][0])
        if t < self._start:
            return output
        g = args[0]
        pos, sym, chg, bonds, kept = self.endpoint_arrays(
            output["x"], output["a"], output["c"], output["e"], g, kwargs["upper_edge_mask"])
        mol = molecule_from_arrays(pos, sym, chg, bonds)
        grad = None if mol is None else self._guide(mol)
        if grad is None or grad.shape != pos.shape or not np.all(np.isfinite(grad)):
            self._counts["skipped"] += 1
            return output
        new = moved_endpoint(pos, grad, t, self._scale)
        x = output["x"].clone()
        x[self.torch.as_tensor(kept, device=x.device)] = self.torch.as_tensor(
            new, dtype=x.dtype, device=x.device)
        out = dict(output)
        out["x"] = x
        self._counts["guided"] += 1
        return out

    # ----------------------------------------------------------------- sampling
    def draw_size(self, seed: int) -> int:
        """A number of nodes from the size distribution of the training set, for this seed."""
        self.torch.manual_seed(int(seed))
        return int(self.model.sample_n_atoms(1)[0])

    def draw_prior(self, seed: int, n_nodes: int) -> dict:
        """The starting state of one sample: positions from the centred normal distribution and
        masked atom types, charges and bonds.  `x_0` is the latent code of the molecule."""
        torch = self.torch
        import dgl
        from flowmol.data_processing.utils import build_edge_idxs, get_batch_idxs, get_upper_edge_mask
        torch.manual_seed(int(seed))
        e = build_edge_idxs(n_nodes)
        g = dgl.graph((e[0], e[1]), num_nodes=n_nodes, device=self.device)
        upper = get_upper_edge_mask(g)
        node_batch_idx, _ = get_batch_idxs(g)
        g = self.model.sample_prior(g, node_batch_idx, upper)
        return {"x_0": g.ndata["x_0"].clone(), "a_0": g.ndata["a_0"].clone(),
                "c_0": g.ndata["c_0"].clone(), "e_0": g.edata["e_0"].clone(),
                "fake_atoms": self.fake_atoms}

    def sample(self, seed: int, n_atoms: Optional[int] = None,
               guide: Optional[Callable] = None, scale: float = 1.0, start: float = 0.5,
               prior: Optional[dict] = None, record: bool = False) -> FlowSample:
        """One molecule.  The same `seed` gives the same starting noise and the same random
        jumps, so a guided and an unguided sample of one seed start together.  With `prior`
        (from :meth:`draw_prior`, possibly with a changed `x_0`) the noise is the given one and
        the random jumps are still those of `seed`."""
        torch = self.torch
        n = int(n_atoms) if n_atoms is not None else self.draw_size(seed)
        if prior is None:
            prior = self.draw_prior(seed, n)
        torch.manual_seed(int(seed) + 7919)
        self._guide, self._scale, self._start = guide, float(scale), float(start)
        self._counts = {"guided": 0, "skipped": 0}
        self._record = [] if record else None
        try:
            with torch.no_grad():
                mols = self.model.sample(torch.tensor([n]), device=self.device, prior=prior)
        finally:
            self._guide = None
        sm = mols[0]
        a_final = sm.g.ndata["a_1"].argmax(-1).numpy()
        kept = np.where(a_final < self.n_types)[0] if self.fake_atoms else np.arange(len(a_final))
        m = sm.rdkit_mol
        pos = np.asarray(m.GetConformer().GetPositions(), float) if m is not None else np.zeros((0, 3))
        syms = [a.GetSymbol() for a in m.GetAtoms()] if m is not None else []
        chg = [a.GetFormalCharge() for a in m.GetAtoms()] if m is not None else []
        bonds = ([(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(round(b.GetBondTypeAsDouble())))
                  for b in m.GetBonds()] if m is not None else [])
        from rdkit import Chem
        mol = None
        if m is not None:
            mol = Chem.Mol(m)
            try:
                Chem.SanitizeMol(mol)
            except Exception:                           # noqa: BLE001
                mol = None
        out = FlowSample(seed=int(seed), mol=mol, positions=pos, symbols=syms, charges=chg,
                         bonds=bonds, n_nodes=n, guided=self._counts["guided"],
                         skipped=self._counts["skipped"],
                         latent=prior["x_0"].detach().cpu().numpy().astype(float))
        out.kept = kept
        out.x_final = sm.g.ndata["x_1"].numpy().astype(float)
        out.record = self._record
        self._record = None
        return out

    # ----------------------------------------------------------------- latent ascent
    def pull_back(self, prior: dict, record: list, grad_final: np.ndarray) -> np.ndarray:
        """The gradient of ``sum(grad_final * x_final)`` with respect to the starting noise `x_0`.

        The positions are integrated again with the atom types, charges and bonds of `record`
        (the states one sample passed through), and the result is differentiated through the
        steps, one step at a time (a step is recomputed in the backward pass, so the memory is
        that of one step).  The previous prediction that the network takes as input
        (self-conditioning) is part of the graph, so the gradient is the full derivative.
        Returns (nodes, 3).
        """
        torch = self.torch
        import dgl
        from torch.utils.checkpoint import checkpoint
        from flowmol.data_processing.utils import build_edge_idxs, get_batch_idxs, get_upper_edge_mask
        vf = self.model.vector_field
        n = prior["x_0"].shape[0]
        e = build_edge_idxs(n)
        g = dgl.graph((e[0], e[1]), num_nodes=n, device=self.device)
        upper = get_upper_edge_mask(g)
        node_batch_idx, _ = get_batch_idxs(g)
        T = len(record) + 1
        t = torch.linspace(0, 1, T, device=self.device)
        alpha_t = vf.interpolant_scheduler.alpha_t(t)
        alpha_t_prime = vf.interpolant_scheduler.alpha_t_prime(t)
        x0 = prior["x_0"].clone().detach().requires_grad_(True)
        x = x0
        keys = ("x", "a", "c", "e")
        prev = None                                    # the previous prediction, as a tuple of tensors
        for i, rec in enumerate(record):
            dt = t[i + 1] - t[i]

            def one_step(x_t, *prev_t, i=i, rec=rec, dt=dt):
                g.ndata["x_t"] = x_t
                g.ndata["a_t"], g.ndata["c_t"], g.edata["e_t"] = rec["a"], rec["c"], rec["e"]
                prev_dict = dict(zip(keys, prev_t)) if prev_t else None
                dst = vf(g, t=torch.full((1,), t[i], device=self.device), node_batch_idx=node_batch_idx,
                         upper_edge_mask=upper, apply_softmax=True, remove_com=True,
                         prev_dst_dict=prev_dict)
                nxt = x_t + dt * vf.vector_field(x_t, dst["x"], alpha_t[i][0], alpha_t_prime[i][0])
                return (nxt,) + tuple(dst[k] for k in keys)

            args = (x,) + (tuple(prev) if prev is not None else ())
            out = checkpoint(one_step, *args, use_reentrant=False)
            x, prev = out[0], out[1:]
        G = torch.as_tensor(grad_final, dtype=x.dtype, device=x.device)
        x.backward(G)
        self._replay_final = x.detach().cpu().numpy().astype(float)
        return x0.grad.detach().cpu().numpy().astype(float) if x0.grad is not None else None

    def latent_ascent(self, seed: int, guide: Callable, iterations: int = 4, step: float = 0.25,
                      n_atoms: Optional[int] = None, log: Optional[Callable[[str], None]] = None
                      ) -> List[FlowSample]:
        """Move the starting noise of one molecule along the gradient of a score.

        Sample 0 is the plain sample of the seed.  After each sample the gradient of the score
        with respect to its atom positions is carried back to the starting noise (:meth:`pull_back`),
        centred, divided by its root mean square over the nodes and added to the noise, scaled by
        `step` (a step of 1 changes the noise of a node by one standard deviation of the prior on
        average).  The next sample uses the new noise and the random jumps of the same seed.
        Returns all ``iterations + 1`` samples.  It stops early, with fewer samples, if a sample
        has no molecule or the guide gives no gradient.
        """
        torch = self.torch
        n = int(n_atoms) if n_atoms is not None else self.draw_size(seed)
        prior = self.draw_prior(seed, n)
        samples: List[FlowSample] = []
        for k in range(int(iterations) + 1):
            s = self.sample(seed, n_atoms=n, prior=prior, record=k < iterations)
            samples.append(s)
            if k == iterations:
                break
            grad = None if s.mol is None else guide(s.mol)
            if grad is None or grad.shape != (len(s.kept), 3) or not np.all(np.isfinite(grad)):
                s.record = None
                break
            G = np.zeros((n, 3))
            G[s.kept] = grad
            d = self.pull_back(prior, s.record, G)
            s.record = None
            if d is None or not np.all(np.isfinite(d)):
                break
            d = d - d.mean(axis=0, keepdims=True)
            rms = float(np.sqrt(np.mean(np.sum(d * d, axis=1))))
            if rms < 1e-12:
                break
            move = torch.as_tensor(step * d / rms, dtype=prior["x_0"].dtype, device=prior["x_0"].device)
            prior = dict(prior)
            prior["x_0"] = prior["x_0"] + move
            if log is not None:
                log(f"    ascent {k + 1} of {iterations}")
        return samples


class FlowModelGuide:
    """The gradient and the score of a fitted CMF model on a generated molecule.

    ``__call__(mol)`` builds the fields of `mol` (a sanitised molecule with a conformer) with
    `fieldset`, the field set the model was fitted with, and returns the gradient of the
    predicted activity with respect to the atom positions, (atoms, 3), with the per-atom weights
    held fixed.  It returns None if the fields cannot be built.  ``score(mol)`` is the
    prediction.
    """

    def __init__(self, model, fieldset):
        self.model = model
        self.fieldset = fieldset
        self.calls = 0
        self.refused = 0

    def _fields(self, mol):
        from .fielddiffusion import fields_of
        return fields_of(mol, self.fieldset)

    def __call__(self, mol) -> Optional[np.ndarray]:
        from .gradients import prediction_gradient
        self.calls += 1
        mf = self._fields(mol)
        if mf is None or mf.coords.shape[0] != mol.GetNumAtoms():
            self.refused += 1
            return None
        g = prediction_gradient(self.model, mf, wrt="coords").coords
        return None if g is None else np.asarray(g, float)

    def score(self, mol) -> Optional[float]:
        from .fields import AtomTable
        mf = self._fields(mol)
        if mf is None:
            return None
        return float(np.asarray(self.model.predict(AtomTable.from_molecules([mf])), float)[0])
