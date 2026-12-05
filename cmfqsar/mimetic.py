"""Scoring a candidate against a template where the template has its side chains (plan item MC10).

A peptide is a poor object for a field model.  Its backbone is flexible, a series of peptides has
no common alignment, and the superposition error over a whole chain is larger than the effect
the model is asked to explain (items C2, C3 and C4 measured this).  A peptidomimetic replaces the
backbone and keeps the side chains.  So the question is not "does the candidate look like the
peptide?" but "does the candidate put the same field where the peptide's side chains are?".

This module answers that with a **template** and **no fitted model**.

* The template is the bound conformation of the peptide, taken from a crystal structure.
* The **mask** is a sum of Gaussians on the template atoms that carry the interaction: the
  heavy atoms of the side chains and the N-terminal nitrogen.  The backbone atoms get no mask.
* A candidate is placed by a rigid-body search, over its conformations, so that its field
  overlaps the template's field **inside the mask** as much as possible.  What the candidate does
  elsewhere does not matter for the placement.  This is the construction of item MC5, with the
  mask taken from the template and not from a fitted co-field.

Three numbers come out for one candidate, all for the best conformation and pose:

* **cosine** -- the field overlap inside the mask, divided by the square roots of the two
  self-overlaps inside the mask.  It is one for identical fields and does not grow with size.
* **coverage** -- the overlap divided by the template's own self-overlap inside the mask: the
  part of the template's masked field that the candidate reproduces.
* **plain cosine** -- the same comparison over the whole of both molecules, for reference.

Every integral is closed form (rule 3).  The product of two Gaussians is a Gaussian, so the
template field times the mask is again a sum of Gaussians, and the overlap of two sums of
Gaussians is a sum over pairs.  The self-overlap of a candidate inside the mask is
``INT X(r)^2 m(r) dr``; the square ``X^2`` is a sum over pairs of atoms, and the centre of each
pair moves with the molecule, so its terms are made once for each conformation and moved with
the pose.

Restrictions
------------
:func:`preorganisation` gives the second number the item needs.  A restricted analogue of a
peptide (N-methylated, alpha-methylated, cyclised) is better when it spends more of its time in
the bound geometry.  The score is the share of the conformations of a molecule whose masked
cosine to the template is at least a stated level, weighted by the Boltzmann factor of the
conformational energy.  Both members of a pair must come from the same generator with the same
settings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from .cofields import _centres_and_widths
from .fields import FieldSet, MoleculeFields, build_fields
from .kernels import expansion_overlap, gaussian_product

_TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------------------------------------
# The template
# ---------------------------------------------------------------------------------------------

#: The atoms of a peptide that are not mask atoms: the backbone N, C-alpha, C and O.  A proline
#: ring is a side chain and stays in the mask, so its nitrogen is chosen by name below.
BACKBONE_NAMES = ("N", "CA", "C", "O", "OXT")


@dataclass
class Template:
    """A bound conformation, its fields and the mask, with what a pose search needs of them."""
    name: str
    fields: MoleculeFields
    fieldset: FieldSet
    mask_atoms: List[int]
    mask_centres: np.ndarray
    mask_width: float
    mask_weights: np.ndarray
    #: per field: the Gaussians of ``T_f(r) m(r)``
    product: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]
    #: per field: the self-overlap ``INT T_f(r)^2 m(r) dr``
    norm: np.ndarray
    #: per field: the plain self-overlap, for the unmasked cosine
    plain_norm: np.ndarray
    #: the Gaussians of each field of the template, to compare with directly
    expansions: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)

    @property
    def n_fields(self) -> int:
        return len(self.fieldset.specs)

    def describe(self) -> str:
        sy = [self.fields.symbols[i] for i in self.mask_atoms]
        return (f"template {self.name}: {self.fields.n_atoms} atoms, mask on {len(self.mask_atoms)} "
                f"atoms ({' '.join(sy)}), width {self.mask_width:g}")


def mask_atoms_of_peptide(atom_names: Sequence[str], residues: Sequence[int], first: int,
                          symbols: Sequence[str]) -> List[int]:
    """Indices of the side-chain heavy atoms and of the N-terminal nitrogen.

    `atom_names` and `residues` come from the PDB records of the template, one entry per atom.
    The backbone atoms (N, CA, C, O) of every residue are left out, except the N-terminal
    nitrogen, which carries the charge that anchors a peptide of this kind.  A proline nitrogen
    is part of the ring and is taken as a side-chain atom.  Hydrogens are never mask atoms.
    """
    keep: List[int] = []
    for i, (nm, res, sy) in enumerate(zip(atom_names, residues, symbols)):
        if sy == "H":
            continue
        nm = nm.strip()
        if res == first and nm == "N":
            keep.append(i)
        elif nm not in BACKBONE_NAMES:
            keep.append(i)
        elif nm == "N" and res != first and _is_proline_like(atom_names, residues, res):
            keep.append(i)
    return keep


def _is_proline_like(atom_names: Sequence[str], residues: Sequence[int], res: int) -> bool:
    return any(n.strip() == "CD" for n, r in zip(atom_names, residues) if r == res) and \
        not any(n.strip() == "CG1" for n, r in zip(atom_names, residues) if r == res)


def build_template(mol, fieldset: FieldSet, mask_atoms: Sequence[int], width: Optional[float] = None,
                   name: str = "template", tol: float = 1e-4) -> Template:
    """Make the template of an RDKit molecule with one conformation (hydrogens included)."""
    mf = build_fields(mol, fieldset, name)
    gaussian = [float(s.alpha) for s in fieldset.specs if s.kind == "gauss"]
    b = float(width) if width is not None else (float(np.mean(gaussian)) if gaussian else 1.0)
    mask_atoms = [int(i) for i in mask_atoms]
    mc = np.asarray(mf.coords, float)[mask_atoms]
    mw = np.ones(len(mask_atoms))
    mb = np.full(len(mask_atoms), b)
    # the largest value the mask takes at one of its own centres is scaled to one, as in MC5
    peak = float(np.max(_values_at(mc, mc, mw, mb)))
    mw = mw / max(peak, 1e-300)
    product, norm, plain, exps = [], [], [], []
    for f, spec in enumerate(fieldset.specs):
        c, w, s = _centres_and_widths(mf, spec, f)
        exps.append((c, np.asarray(w, float), np.asarray(s, float)))
        pc, pw, ps = gaussian_product(c, w, s, mc, mw, mb, tol=tol)
        product.append((pc, pw, ps))
        norm.append(expansion_overlap(pc, pw, ps, c, w, s))
        plain.append(expansion_overlap(c, w, s, c, w, s))
    return Template(name=name, fields=mf, fieldset=fieldset, mask_atoms=mask_atoms,
                    mask_centres=mc, mask_width=b, mask_weights=mw, product=product, norm=np.array(norm),
                    plain_norm=np.array(plain), expansions=exps)


def _values_at(points, centres, weights, widths) -> np.ndarray:
    d2 = cdist(points, centres, "sqeuclidean")
    return np.exp(-0.5 * widths[None, :] * d2) @ weights


# ---------------------------------------------------------------------------------------------
# A candidate conformation
# ---------------------------------------------------------------------------------------------

@dataclass
class Frame:
    """The terms of one conformation of a candidate that move with it.

    For each field the atoms (centres, weights, widths) and the pair terms of the square
    ``X^2`` (centres, weights, widths).  Pair terms below `tol` of the largest are dropped.
    """
    centres: np.ndarray                        # (n, 3) the atoms
    atoms: List[Tuple[np.ndarray, np.ndarray]]  # per field: (weights, widths)
    pairs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]
    plain: np.ndarray                          # per field: INT X^2 dr

    def centre(self) -> np.ndarray:
        return self.centres.mean(axis=0)


def make_frame(mf: MoleculeFields, fieldset: FieldSet, tol: float = 1e-4) -> Frame:
    atoms, pairs, plain = [], [], []
    centres = np.asarray(mf.coords, float)
    for f, spec in enumerate(fieldset.specs):
        c, w, s = _centres_and_widths(mf, spec, f)
        w = np.asarray(w, float)
        s = np.asarray(s, float)
        atoms.append((w, s))
        pc, pw, ps = gaussian_product(c, w, s, c, w, s, tol=0.0)
        keep = np.abs(pw) > tol * max(np.max(np.abs(pw)), 1e-300)
        pairs.append((pc[keep], pw[keep], ps[keep]))
        plain.append(expansion_overlap(c, w, s, c, w, s))
    return Frame(centres=centres, atoms=atoms, pairs=pairs, plain=np.array(plain))


def _moved(points: np.ndarray, rot: np.ndarray, shift: np.ndarray, centre: np.ndarray) -> np.ndarray:
    return (points - centre) @ rot.T + centre + shift


def score_pose(template: Template, frame: Frame, rot: np.ndarray, shift: np.ndarray) -> Dict[str, np.ndarray]:
    """Overlap and masked self-overlap of one pose, per field.

    The pose turns the conformation by `rot` about its own centre and then moves it by `shift`.
    """
    cen = frame.centre()
    x = _moved(frame.centres, rot, shift, cen)
    mc = template.mask_centres
    mw = template.mask_weights
    mb = np.full(len(mc), template.mask_width)
    cross = np.empty(template.n_fields)
    self_ = np.empty(template.n_fields)
    for f in range(template.n_fields):
        pc, pw, ps = template.product[f]
        w, s = frame.atoms[f]
        cross[f] = expansion_overlap(pc, pw, ps, x, w, s)
        qc, qw, qs = frame.pairs[f]
        self_[f] = expansion_overlap(_moved(qc, rot, shift, cen), qw, qs, mc, mw, mb)
    return {"cross": cross, "self": self_}


def cosine_of(template: Template, scores: Dict[str, np.ndarray]) -> np.ndarray:
    """The cosine of each field inside the mask: cross / sqrt(template norm * candidate norm)."""
    denom = np.sqrt(np.maximum(template.norm, 1e-300) * np.maximum(scores["self"], 1e-300))
    return scores["cross"] / denom


def objective_value(template: Template, scores: Dict[str, np.ndarray]) -> float:
    """The mean of the field cosines: the quantity the pose search maximises."""
    return float(np.mean(cosine_of(template, scores)))


@dataclass
class Placement:
    """The best pose of one conformation."""
    cosine: float                 # mean over the fields, inside the mask
    coverage: float               # mean over the fields of cross / template norm
    plain_cosine: float           # the same comparison over the whole of both molecules
    per_field: np.ndarray         # the cosine of each field
    rot: np.ndarray
    shift: np.ndarray
    n_eval: int = 0


def _pose_from(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return Rotation.from_rotvec(p[:3]).as_matrix(), p[3:]


#: the starting orientations are the same for every conformation of every candidate
_SEED_ROTATIONS: Dict[int, np.ndarray] = {}


def seed_rotations(n: int) -> np.ndarray:
    """`n` fixed rotation vectors, spread over all orientations (a seeded random set)."""
    if n not in _SEED_ROTATIONS:
        _SEED_ROTATIONS[n] = Rotation.random(n, random_state=12345).as_rotvec()
    return _SEED_ROTATIONS[n]


def place(template: Template, frame: Frame, n_seeds: int = 48, refine: int = 2,
          maxiter: int = 30) -> Placement:
    """The pose of one conformation that maximises the masked cosine.

    Two stages.  The conformation is put with its centre on the centre of the mask and turned
    into each of `n_seeds` fixed orientations; the objective is read at each, which is cheap.
    The `refine` best are then improved by a gradient search over the six rigid-body parameters.
    """
    target = template.mask_centres.mean(axis=0)
    start_shift = target - frame.centre()
    counter = {"n": 0}

    def fun(p: np.ndarray) -> float:
        counter["n"] += 1
        rot, shift = _pose_from(p)
        return -objective_value(template, score_pose(template, frame, rot, shift))

    seeds = [np.concatenate([r, start_shift]) for r in seed_rotations(int(n_seeds))]
    values = np.array([fun(p) for p in seeds])
    order = np.argsort(values)[:max(int(refine), 1)]
    best_x, best_f = seeds[order[0]], values[order[0]]
    for k in order:
        res = minimize(fun, seeds[k], method="L-BFGS-B", options={"maxiter": maxiter, "eps": 1e-3})
        if res.fun < best_f:
            best_x, best_f = res.x, res.fun
    rot, shift = _pose_from(best_x)
    sc = score_pose(template, frame, rot, shift)
    per = cosine_of(template, sc)
    plain = _plain_cosine(template, frame, rot, shift)
    cov = float(np.mean(sc["cross"] / np.maximum(template.norm, 1e-300)))
    return Placement(cosine=float(np.mean(per)), coverage=cov, plain_cosine=plain, per_field=per,
                     rot=rot, shift=shift, n_eval=counter["n"])


def _plain_cosine(template: Template, frame: Frame, rot, shift) -> float:
    cen = frame.centre()
    x = _moved(frame.centres, rot, shift, cen)
    out = []
    for f in range(template.n_fields):
        tc, tw, ts = template.expansions[f]
        w, s = frame.atoms[f]
        cross = expansion_overlap(tc, tw, ts, x, w, s)
        out.append(cross / np.sqrt(max(template.plain_norm[f], 1e-300) * max(frame.plain[f], 1e-300)))
    return float(np.mean(out))


# ---------------------------------------------------------------------------------------------
# A molecule: the best of its conformations, and the time it spends near the template
# ---------------------------------------------------------------------------------------------

#: kT in kcal/mol at 298 K
KT = 0.593


@dataclass
class MoleculeScore:
    name: str
    best: Placement
    cosines: np.ndarray           # the masked cosine of every conformation
    coverages: np.ndarray
    plain: np.ndarray
    energies: np.ndarray          # conformational energies, kcal/mol (NaN when missing)
    n_conformers: int

    def weights(self, kT: float = KT) -> np.ndarray:
        """Boltzmann weights of the conformations (equal weights without energies)."""
        e = self.energies
        if np.all(np.isnan(e)):
            return np.ones(len(self.cosines)) / len(self.cosines)
        w = np.exp(-(e - np.nanmin(e)) / kT)
        w[np.isnan(w)] = 0.0
        return w / np.sum(w)

    def mean_cosine(self, kT: float = KT) -> float:
        """The masked cosine averaged over the conformations with their Boltzmann weights.

        This is how close the molecule is to the template during the time it spends in each
        conformation.  It is the number a restriction is meant to raise.
        """
        return float(np.sum(self.weights(kT) * self.cosines))

    def share_near(self, level: float, kT: float = KT) -> float:
        """Boltzmann-weighted share of the conformations whose masked cosine is at least `level`."""
        return float(np.sum(self.weights(kT) * (self.cosines >= level)))


def score_molecule(templates, mol, name: str = "", n_conformers: int = 30, n_seeds: int = 48,
                   refine: int = 2, seed: int = 0):
    """Score one RDKit molecule over its generated conformations.

    `templates` is one :class:`Template` or a dict of them (for example the masked template and a
    template with a mask on every atom).  The conformations and their fields are made once and
    every template places each of them.  A dict gives a dict back.  Hydrogens are added inside.
    """
    from rdkit import Chem
    from .conformers import generate_conformers, get_conformer_energies, single_conformer
    single = isinstance(templates, Template)
    tmap = {"": templates} if single else dict(templates)
    first = next(iter(tmap.values()))
    work = Chem.AddHs(mol)
    multi = generate_conformers(work, n=int(n_conformers), seed=seed + 1, prune_rmsd=0.5,
                                align=False, keep_input=False)
    stored = get_conformer_energies(multi)
    n = multi.GetNumConformers()
    en = np.array(stored, float) if stored is not None else np.full(n, np.nan)
    acc = {k: {"cos": [], "cov": [], "plain": [], "best": None} for k in tmap}
    for k in range(n):
        mf = build_fields(single_conformer(multi, k), first.fieldset, name)
        frame = make_frame(mf, first.fieldset)
        for key, t in tmap.items():
            pl = place(t, frame, n_seeds=n_seeds, refine=refine)
            a = acc[key]
            a["cos"].append(pl.cosine)
            a["cov"].append(pl.coverage)
            a["plain"].append(pl.plain_cosine)
            if a["best"] is None or pl.cosine > a["best"].cosine:
                a["best"] = pl
    out = {key: MoleculeScore(name=name, best=a["best"], cosines=np.array(a["cos"]),
                              coverages=np.array(a["cov"]), plain=np.array(a["plain"]),
                              energies=en, n_conformers=n) for key, a in acc.items()}
    return out[""] if single else out


def templates_from_pdb(path: str, smiles: str, fieldset: FieldSet, first: int = 1,
                       width: Optional[float] = None) -> Dict[str, Template]:
    """The masked template and the whole-molecule template of a peptide in a PDB file.

    `smiles` is the chemical structure of the residues in the file, with the bond orders the
    file does not give, and with the same heavy atoms (an open carboxyl end is written as an
    aldehyde, ``C=O``, when the file has no OXT).  The ``"masked"`` template has its mask on the
    side-chain atoms and the N-terminal nitrogen; the ``"whole"`` template has the mask on every
    heavy atom, so the two differ in the mask and in nothing else.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    raw = Chem.MolFromPDBFile(path, removeHs=False, proximityBonding=True, sanitize=False)
    mol = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(smiles), raw)
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    infos = [a.GetPDBResidueInfo() for a in mol.GetAtoms()]
    names = [i.GetName() for i in infos]
    res = [i.GetResidueNumber() for i in infos]
    sym = [a.GetSymbol() for a in mol.GetAtoms()]
    side = mask_atoms_of_peptide(names, res, first, sym)
    heavy = [i for i, a in enumerate(mol.GetAtoms()) if a.GetSymbol() != "H"]
    molh = Chem.AddHs(mol, addCoords=True)           # hydrogens are appended after the heavy atoms
    return {"masked": build_template(molh, fieldset, side, width=width, name="masked"),
            "whole": build_template(molh, fieldset, heavy, width=width, name="whole")}
