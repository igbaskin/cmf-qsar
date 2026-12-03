"""A network that predicts the pose of a molecule in the frame of a series (plan item ND6).

Superposition is the step of CMF that scales worst. The search of plan item C1 (``variance``,
20 restarts from any orientation) recovers every held-out pose to 1 A or better, but it takes
seconds per molecule. This module learns the placement instead: given a new molecule and one
template ligand that sits in the frame of the series, the network predicts where the molecule
goes, in one forward pass, and says how much it trusts its answer. The search then starts from
the prediction (a short local refinement), or runs in full only where the trust is low.

**What the network sees.**  Only numbers that do not change when a molecule is rotated or moved:
for every heavy atom the element, the ring and bond type, the formal charge, the number of
hydrogens and the five field weights of the program (``FIELD_NAMES``), and the distances between
the heavy atoms of the same molecule. The pose that the molecule has when it arrives is never an
input. So the predicted pose does not depend on it: a molecule that arrives in any orientation
gets the same answer. This property is exact, and a test checks it.

**What it computes.**  A message-passing encoder (distance-based, as SchNet) gives every atom of the
molecule and of the template a vector. Cross attention between the two sets of atoms gives, for
every atom of the molecule, a probability for each template atom (and one for "no counterpart").
The atom is mapped to the probability-weighted position of the template atoms. The rigid motion
that best brings the atoms of the molecule onto these positions is then found in closed form
(weighted Kabsch fit, with a sign correction so that no mirror image is returned). The rigid
motion is applied to all atoms, hydrogens included. The result is a rigid placement, which is what
the search of C1 also returns. After the first pass the predicted pose is fed back (the distances
between the atoms of the molecule in that pose and the template atoms enter the attention as a
bias) for ``iters`` passes in all.

**The loss.**  The *kernel distance* of the plan: one minus the normalised overlap of the CMF
kernel between the predicted and the crystal pose, with the five fields of the program, at three
widths (alpha, 0.2 alpha and 0.04 alpha). The wide ones keep the gradient alive when the pose is
far from the answer. The kernel is the one of :func:`cmfqsar.kernels.atom_kernel_block` (a test
compares the two), written in PyTorch so that it can be differentiated. An auxiliary loss asks for
the right template atom for every atom of the molecule (found from the crystal poses). A third loss
teaches a confidence head to predict the kernel distance that the pose will have.

**Limits.**  The network aligns a molecule to a template ligand; it does not see the protein. It
places a rigid conformation: a molecule that bends differently from the template is placed as
well as a rigid body can be. PyTorch is optional. Without it :func:`available` is false and
the functions that need it raise an error that names the package. Whether the network is
accurate enough to replace the search is measured by ``benchmarks/run_posenet.py``.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # PyTorch is optional: the rest of the program does not need it
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised only where torch is missing
    torch = None
    nn = None

#: the elements that have an input of their own; every other element shares the last one
ELEMENTS = ("C", "N", "O", "S", "F", "Cl", "Br", "I", "P")
#: the five fields of the program, in the order of the columns of the weights
FIELD_NAMES = ("electrostatic", "steric", "hydrophobic", "hba", "hbd")
N_FIELDS = len(FIELD_NAMES)
N_FEAT = len(ELEMENTS) + 1 + 1 + 1 + 1 + 1 + 1 + 3 + N_FIELDS
MAX_HEAVY = 80
#: the widths of the kernel distance, as multiples of the attenuation factor of the field set
WIDTHS = (1.0, 0.2, 0.04)
#: the weight of each pass of the network in the loss
PASS_WEIGHTS = (0.3, 0.6, 1.0)
CONFIDENCE_FLOOR = -1.0


def available() -> bool:
    """True when PyTorch is installed, so that the network can be built."""
    return torch is not None


def _need_torch() -> None:
    if torch is None:
        raise ImportError("cmfqsar.posenet needs PyTorch (pip install torch)")


# ----------------------------------------------------------------------------------------------
# a molecule as the network sees it
# ----------------------------------------------------------------------------------------------

@dataclass
class PoseMol:
    """One molecule: invariant atom features, the crystal pose and the weights of its fields."""
    name: str
    smiles: str
    heavy: np.ndarray             # (nh,) index of every heavy atom in the list of all atoms
    feats: np.ndarray             # (nh, N_FEAT) float32
    xall: np.ndarray              # (N, 3) the pose as it was given (the crystal pose)
    wall: np.ndarray              # (N, N_FIELDS) field weights of all atoms
    rall: np.ndarray              # (N,) van der Waals radii
    conformers: List[np.ndarray] = field(default_factory=list)   # other (N, 3) conformations
    mol: object = None            # the RDKit molecule, for the symmetry-aware RMSD

    @property
    def n_heavy(self) -> int:
        return len(self.heavy)

    @property
    def n_atoms(self) -> int:
        return len(self.xall)

    @property
    def xheavy(self) -> np.ndarray:
        return self.xall[self.heavy]

    def with_coords(self, x: np.ndarray) -> "PoseMol":
        """The same molecule with other coordinates for all its atoms (a scrambled pose, say)."""
        x = np.asarray(x, float)
        if x.shape != self.xall.shape:
            raise ValueError("the coordinates must have the shape of the molecule's atoms")
        return PoseMol(self.name, self.smiles, self.heavy, self.feats, x, self.wall, self.rall,
                       self.conformers, self.mol)


def atom_features(mol, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The invariant features of the heavy atoms of `mol`, and the indices of those atoms."""
    from rdkit import Chem

    heavy = np.array([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1], int)
    hyb = {Chem.HybridizationType.SP: 0, Chem.HybridizationType.SP2: 1,
           Chem.HybridizationType.SP3: 2}
    feats = np.zeros((len(heavy), N_FEAT), np.float32)
    for r, i in enumerate(heavy):
        a = mol.GetAtomWithIdx(int(i))
        sym = a.GetSymbol()
        feats[r, ELEMENTS.index(sym) if sym in ELEMENTS else len(ELEMENTS)] = 1.0
        k = len(ELEMENTS) + 1
        feats[r, k] = float(a.GetIsAromatic())
        feats[r, k + 1] = float(a.IsInRing())
        feats[r, k + 2] = float(a.GetFormalCharge())
        feats[r, k + 3] = a.GetDegree() / 4.0
        feats[r, k + 4] = a.GetTotalNumHs() / 3.0
        h = hyb.get(a.GetHybridization())
        if h is not None:
            feats[r, k + 5 + h] = 1.0
        feats[r, k + 8:k + 8 + N_FIELDS] = weights[int(i)]
    return feats, heavy


def featurise(mol, fieldset, name: Optional[str] = None, conformers: int = 0,
              seed: int = 0) -> PoseMol:
    """The :class:`PoseMol` of an RDKit molecule with hydrogens and one 3D conformation.

    `conformers` > 0 adds that many conformations that RDKit generates for the same atoms in
    the same order; they are what a new molecule brings when it has no crystal pose.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from .fields import build_fields

    mf = build_fields(mol, fieldset, name or "mol")
    if mf.weights.shape[0] != mol.GetNumAtoms() or mf.weights.shape[1] != N_FIELDS:
        raise ValueError("the field set must be the five fields of the program, one weight "
                         "per atom")
    feats, heavy = atom_features(mol, mf.weights)
    if len(heavy) > MAX_HEAVY:
        raise ValueError(f"{len(heavy)} heavy atoms; at most {MAX_HEAVY} are supported")
    confs: List[np.ndarray] = []
    for k in range(int(conformers)):
        m = Chem.Mol(mol)
        m.RemoveAllConformers()
        cid = AllChem.EmbedMolecule(m, randomSeed=seed + k + 1)
        if cid == 0:
            confs.append(np.array(m.GetConformer().GetPositions(), float))
    label = name or (mol.GetProp("_Name") if mol.HasProp("_Name") else "mol")
    return PoseMol(name=label,
                   smiles=Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol))), heavy=heavy, feats=feats,
                   xall=np.array(mol.GetConformer().GetPositions(), float),
                   wall=np.asarray(mf.weights, float), rall=np.asarray(mf.radii, float),
                   conformers=confs, mol=mol)


# ----------------------------------------------------------------------------------------------
# geometry and the kernel distance, in PyTorch
# ----------------------------------------------------------------------------------------------

def weighted_kabsch(y, t, w, eps: float = 1e-8, jitter: float = 0.0):
    """The rigid motion that brings points `y` onto points `t` with weights `w`, in closed form.

    Shapes: y, t (B, N, 3), w (B, N). Returns the rotation R (B, 3, 3) and the two weighted
    centres, so that ``t_i`` is approximated by ``R (y_i - ybar) + tbar``. The rotation is a proper
    one (determinant +1): a set that is nearly a mirror image is not mirrored.
    """
    _need_torch()
    ws = w.sum(1, keepdim=True).clamp_min(eps)
    ybar = (w[..., None] * y).sum(1) / ws
    tbar = (w[..., None] * t).sum(1) / ws
    yc, tc = y - ybar[:, None], t - tbar[:, None]
    H = torch.einsum("bn,bni,bnj->bij", w, yc, tc).double()
    if jitter > 0:               # keeps the gradient of the SVD finite when the targets collapse
        H = H + jitter * torch.randn_like(H)
    U, _S, Vh = torch.linalg.svd(H)
    V = Vh.transpose(1, 2)
    d = torch.sign(torch.linalg.det(V @ U.transpose(1, 2)))
    d = torch.where(d == 0, torch.ones_like(d), d)
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], dim=1))
    R = V @ D @ U.transpose(1, 2)
    return R.to(y.dtype), ybar, tbar


def apply_motion(x, R, xbar, tbar):
    """``R (x - xbar) + tbar`` for a batch of point sets x (B, N, 3)."""
    return torch.einsum("bij,bnj->bni", R, x - xbar[:, None]) + tbar[:, None]


def field_kernel(xa, wa, ra, xb, wb, rb, alpha: float, kinds: Sequence[str]):
    """The CMF kernel of every field between two sets of atoms, as in ``atom_kernel_block``.

    Shapes: x (B, N, 3), w (B, N, F), r (B, N); `kinds` names the kind of every field, ``"gauss"``
    or ``"steric"``. Padded atoms must carry the weight 0. Returns (B, F).
    """
    _need_torch()
    d2 = ((xa[:, :, None, :] - xb[:, None, :, :]) ** 2).sum(-1)
    out = []
    for f, kind in enumerate(kinds):
        if kind == "gauss":
            E = torch.exp(-0.25 * alpha * d2) * (math.pi / alpha) ** 1.5
        elif kind == "steric":
            bi = alpha / ra.clamp_min(1e-3) ** 2
            bq = alpha / rb.clamp_min(1e-3) ** 2
            bs = bi[:, :, None] + bq[:, None, :]
            E = torch.exp(-(bi[:, :, None] * bq[:, None, :]) / (2.0 * bs) * d2) \
                * (2.0 * math.pi / bs) ** 1.5
        else:
            raise ValueError(f"the kernel distance supports gauss and steric fields, not {kind!r}")
        out.append(torch.einsum("bi,bij,bj->b", wa[..., f], E, wb[..., f]))
    return torch.stack(out, dim=1)


def kernel_distance(xp, xc, w, r, alpha: float, kinds: Sequence[str], mask=None):
    """One minus the normalised overlap of two poses of one molecule, per molecule (B,).

    The overlap of every field is divided by the square root of the two self overlaps, and the
    fields are averaged with equal weight, as ``field_align`` does. 0 is the same pose.
    """
    _need_torch()
    if mask is not None:
        w = w * mask[..., None]
    kpc = field_kernel(xp, w, r, xc, w, r, alpha, kinds)
    kpp = field_kernel(xp, w, r, xp, w, r, alpha, kinds)
    kcc = field_kernel(xc, w, r, xc, w, r, alpha, kinds)
    s = kpc / torch.sqrt((kpp * kcc).clamp_min(1e-12))
    return 1.0 - s.mean(1)


# ----------------------------------------------------------------------------------------------
# the network
# ----------------------------------------------------------------------------------------------

if torch is not None:

    class _Encoder(nn.Module):
        """Distance-based message passing on the heavy atoms of one molecule (invariant)."""

        def __init__(self, n_feat: int, dim: int, layers: int, n_rbf: int, cutoff: float = 6.0):
            super().__init__()
            self.cutoff, self.n_rbf = cutoff, n_rbf
            self.register_buffer("centers", torch.linspace(0.0, 8.0, n_rbf))
            self.embed = nn.Linear(n_feat, dim)
            self.filt = nn.ModuleList([nn.Sequential(nn.Linear(n_rbf, dim), nn.SiLU(),
                                                     nn.Linear(dim, dim)) for _ in range(layers)])
            self.lin = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(layers)])
            self.upd = nn.ModuleList([nn.Sequential(nn.Linear(dim, dim), nn.SiLU(),
                                                    nn.Linear(dim, dim)) for _ in range(layers)])
            self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])

        def rbf(self, d):
            width = 8.0 / self.n_rbf
            return torch.exp(-(((d[..., None] - self.centers) / width) ** 2))

        def forward(self, feat, x, mask):
            d = torch.cdist(x, x)
            pair = mask[:, :, None] * mask[:, None, :] * (1.0 - torch.eye(x.shape[1],
                                                                          device=x.device))
            cut = 0.5 * (torch.cos(math.pi * (d / self.cutoff).clamp(max=1.0)) + 1.0) * pair
            R = self.rbf(d)
            h = self.embed(feat) * mask[..., None]
            for f, lin, upd, norm in zip(self.filt, self.lin, self.upd, self.norm):
                W = f(R) * cut[..., None]
                m = torch.einsum("bijc,bjc->bic", W, lin(h))
                h = (h + upd(norm(m))) * mask[..., None]
            return h

    class _Cross(nn.Module):
        """Each set of atoms looks at the other one (the template and the molecule)."""

        def __init__(self, dim: int, heads: int):
            super().__init__()
            self.heads = heads
            self.a_q = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.a_t = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.nq1, self.nt1 = nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.fq = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.SiLU(),
                                    nn.Linear(2 * dim, dim))
            self.ft = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.SiLU(),
                                    nn.Linear(2 * dim, dim))

        def forward(self, hq, ht, mq, mt, bias=None):
            B, Nq, _ = hq.shape
            Nt = ht.shape[1]
            bq = bt = None
            if bias is not None:                       # (B, heads, Nq, Nt)
                bq = bias.reshape(B * self.heads, Nq, Nt)
                bt = bias.transpose(2, 3).reshape(B * self.heads, Nt, Nq)
            kt = torch.zeros_like(mt).masked_fill(mt < 0.5, float("-inf"))
            kq = torch.zeros_like(mq).masked_fill(mq < 0.5, float("-inf"))
            dq, _ = self.a_q(self.nq1(hq), ht, ht, key_padding_mask=kt, attn_mask=bq,
                             need_weights=False)
            dt, _ = self.a_t(self.nt1(ht), hq, hq, key_padding_mask=kq, attn_mask=bt,
                             need_weights=False)
            hq = (hq + dq)
            ht = (ht + dt)
            hq = (hq + self.fq(hq)) * mq[..., None]
            ht = (ht + self.ft(ht)) * mt[..., None]
            return hq, ht

    class PoseNet(nn.Module):
        """The module: encoders, cross attention, correspondence, rigid fit, confidence."""

        def __init__(self, dim: int = 64, layers: int = 3, cross: int = 2, heads: int = 4,
                     iters: int = 3, n_rbf: int = 16, n_feat: int = N_FEAT):
            super().__init__()
            self.dim, self.iters, self.heads, self.n_rbf = dim, iters, heads, n_rbf
            self.enc_q = _Encoder(n_feat, dim, layers, n_rbf)
            self.enc_t = _Encoder(n_feat, dim, layers, n_rbf)
            self.cross = nn.ModuleList([_Cross(dim, heads) for _ in range(cross)])
            self.centers = self.enc_q.centers
            self.pose_att = nn.Linear(n_rbf, heads)
            self.pose_logit = nn.Linear(n_rbf, 1)
            for lin in (self.pose_att, self.pose_logit):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
            self.to_q, self.to_k = nn.Linear(dim, dim), nn.Linear(dim, dim)
            self.null = nn.Linear(dim, 1)
            self.conf = nn.Sequential(nn.Linear(dim + 2, dim), nn.SiLU(), nn.Linear(dim, 1))

        def _bias(self, ypose, xt):
            d = torch.cdist(ypose, xt)
            width = 8.0 / self.n_rbf
            R = torch.exp(-(((d[..., None] - self.centers) / width) ** 2))
            return self.pose_att(R).permute(0, 3, 1, 2), self.pose_logit(R)[..., 0]

        def forward(self, q: dict, t: dict):
            """`q` and `t` hold feats, xh (heavy coordinates) and mask; returns a list of passes.

            A pass is a dict with ``logits`` (B, Nq, Nt + 1; the last column is "no
            counterpart"), ``w`` (B, Nq) the weight of every atom in the fit, and ``R``, ``ybar``,
            ``tbar`` (the rigid motion), ``ypose`` (the heavy atoms after it) and ``conf`` (B,).
            """
            hq0 = self.enc_q(q["feats"], q["xh"], q["mask"])
            ht0 = self.enc_t(t["feats"], t["xh"], t["mask"])
            mq, mt = q["mask"], t["mask"]
            outs = []
            ypose = None
            for _ in range(self.iters):
                bias_a = bias_l = None
                if ypose is not None:
                    bias_a, bias_l = self._bias(ypose.detach(), t["xh"])
                hq, ht = hq0, ht0
                for layer in self.cross:
                    hq, ht = layer(hq, ht, mq, mt, bias_a)
                logits = torch.einsum("bid,bjd->bij", self.to_q(hq), self.to_k(ht)) \
                    / math.sqrt(self.dim)
                if bias_l is not None:
                    logits = logits + bias_l
                logits = logits.masked_fill(mt[:, None, :] < 0.5, -1e9)
                full = torch.cat([logits, self.null(hq)], dim=2)
                P = torch.softmax(full, dim=2)
                Pt = P[:, :, :-1]
                mass = Pt.sum(2)
                target = torch.einsum("bij,bjc->bic", Pt, t["xh"]) / mass[..., None].clamp_min(1e-6)
                w = mass * mq
                R, ybar, tbar = weighted_kabsch(q["xh"], target, w,
                                                jitter=1e-4 if self.training else 0.0)
                ypose = apply_motion(q["xh"], R, ybar, tbar)
                pooled = (hq * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-6)
                stat = torch.stack([(w.sum(1) / mq.sum(1).clamp_min(1.0)),
                                    ((Pt.max(2).values * mq).sum(1) / mq.sum(1).clamp_min(1.0))],
                                   dim=1)
                conf = torch.nn.functional.softplus(self.conf(torch.cat([pooled, stat], 1)))[:, 0]
                outs.append({"logits": full, "w": w, "R": R, "ybar": ybar, "tbar": tbar,
                             "ypose": ypose, "conf": conf})
            return outs


# ----------------------------------------------------------------------------------------------
# batches
# ----------------------------------------------------------------------------------------------

def _pad(arrs: Sequence[np.ndarray], n: int, fill: float = 0.0, dtype=np.float64) -> np.ndarray:
    out = np.full((len(arrs), n) + arrs[0].shape[1:], fill, dtype)
    for i, a in enumerate(arrs):
        out[i, :len(a)] = a
    return out


def _side(items: Sequence[PoseMol], coords: Sequence[np.ndarray], device, dtype=None) -> dict:
    """A padded batch of molecules; `coords` are the (N, 3) coordinates of all atoms to use."""
    nh = max(m.n_heavy for m in items)
    na = max(m.n_atoms for m in items)
    mask = np.zeros((len(items), nh), np.float32)
    for i, m in enumerate(items):
        mask[i, :m.n_heavy] = 1.0
    amask = np.zeros((len(items), na), np.float32)
    for i, m in enumerate(items):
        amask[i, :m.n_atoms] = 1.0
    heavy_idx = np.zeros((len(items), nh), np.int64)
    for i, m in enumerate(items):
        heavy_idx[i, :m.n_heavy] = m.heavy
    d = {"feats": _pad([m.feats for m in items], nh),
         "xh": _pad([np.asarray(c)[m.heavy] for m, c in zip(items, coords)], nh),
         "mask": mask, "xall": _pad([np.asarray(c) for c in coords], na),
         "wall": _pad([m.wall for m in items], na), "rall": _pad([m.rall for m in items], na, 1.0),
         "amask": amask, "hidx": heavy_idx}
    dtype = torch.float32 if dtype is None else dtype
    out = {k: torch.as_tensor(v, device=device) for k, v in d.items()}
    return {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in out.items()}


def _kinds(fieldset) -> List[str]:
    kinds = []
    for s in fieldset.specs:
        if s.kind not in ("gauss", "steric"):
            raise ValueError("the pose network supports gauss and steric fields only")
        kinds.append(s.kind)
    return kinds


# ----------------------------------------------------------------------------------------------
# the model with its training loop
# ----------------------------------------------------------------------------------------------

@dataclass
class TrainLog:
    epoch: int
    loss: float
    kernel_distance: float
    validation: float
    seconds: float


class PoseNetwork:
    """A pose network with the field set it was trained on, for training and prediction."""

    def __init__(self, fieldset, dim: int = 64, layers: int = 3, cross: int = 2, heads: int = 4,
                 iters: int = 3, seed: int = 0, device: str = "cpu"):
        _need_torch()
        self.fieldset = fieldset
        self.kinds = _kinds(fieldset)
        self.alpha = float(fieldset.specs[0].alpha)
        self.config = dict(dim=dim, layers=layers, cross=cross, heads=heads, iters=iters)
        torch.manual_seed(seed)
        self.net = PoseNet(**self.config).to(device)
        self.device = device
        self.dtype = torch.float32
        self.seed = seed
        self.history: List[TrainLog] = []
        self.threshold = float("nan")        # set by calibrate()

    # -------------------------------------------------------------------- the loss
    def _losses(self, outs, qd: dict, td: dict, target_all, aux_weight: float):
        d_all = qd["amask"]
        total = 0.0
        last_kd = None
        for k, o in enumerate(outs):
            pos = self._all_atoms(qd, o)
            kd = sum(kernel_distance(pos, target_all, qd["wall"], qd["rall"], self.alpha * s,
                                     self.kinds, d_all) for s in WIDTHS)
            ce = self._aux(o["logits"], qd, td, target_all)
            total = total + PASS_WEIGHTS[min(k, len(PASS_WEIGHTS) - 1)] * (kd + aux_weight * ce)
            last_kd = kd
        conf_loss = ((outs[-1]["conf"] - self._narrow(outs[-1], qd, target_all)) ** 2)
        return (total + 0.2 * conf_loss).mean(), last_kd

    def _all_atoms(self, qd: dict, o: dict):
        """The pose of all atoms: the rigid motion of the heavy atoms applied to everything."""
        return apply_motion(qd["xall"], o["R"], o["ybar"], o["tbar"])

    def _narrow(self, o, qd, target_all):
        pos = self._all_atoms(qd, o)
        return kernel_distance(pos, target_all, qd["wall"], qd["rall"], self.alpha, self.kinds,
                               qd["amask"]).detach()

    @staticmethod
    def _aux(logits, qd, td, target_all):
        """Cross entropy of the template atom of every atom, from the crystal poses."""
        cq = torch.gather(target_all, 1, qd["hidx"][..., None].expand(-1, -1, 3))
        d2 = torch.cdist(cq, td["xh"]) ** 2
        same = (qd["feats"][:, :, None, :len(ELEMENTS) + 1] *
                td["feats"][:, None, :, :len(ELEMENTS) + 1]).sum(-1)
        near = torch.exp(-d2 / (2 * 0.6 ** 2)) * same * (d2 < 4.0).float() \
            * td["mask"][:, None, :]
        null = torch.full_like(near[..., :1], math.exp(-(1.6 ** 2) / (2 * 0.6 ** 2)))
        tgt = torch.cat([near, null], dim=2)
        tgt = tgt / tgt.sum(2, keepdim=True)
        logp = torch.log_softmax(logits, dim=2)
        ce = -(tgt * logp).sum(2)
        return (ce * qd["mask"]).sum(1) / qd["mask"].sum(1).clamp_min(1.0)

    # -------------------------------------------------------------------- training
    def fit(self, groups: Sequence[Sequence[PoseMol]], epochs: int = 30, pairs_per_epoch: int = 3000,
            batch: int = 32, lr: float = 2e-3, generated_share: float = 0.0, aux_weight: float = 0.3,
            validation: Optional[Sequence[Tuple[PoseMol, PoseMol]]] = None, seed: int = 0,
            log=None) -> "PoseNetwork":
        """Train on pairs (molecule, template) of the same series.

        `groups` are the series: lists of molecules in one frame. Every epoch draws
        `pairs_per_epoch` ordered pairs of two different molecules of one series, with equal chance
        for every pair of every series. `generated_share` is the share of the pairs whose
        molecule arrives in a conformation that RDKit generated instead of the crystal one (the
        target is always the crystal pose). The best state on `validation` (pairs) is kept.
        """
        rng = np.random.RandomState(seed)
        pairs = [(g, i, j) for g in range(len(groups)) for i in range(len(groups[g]))
                 for j in range(len(groups[g])) if i != j]
        if not pairs:
            raise ValueError("no pair of molecules of one series to train on")
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        steps_total = max(1, epochs * math.ceil(min(pairs_per_epoch, len(pairs)) / batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps_total,
                                                    pct_start=0.1)
        best, best_state = float("inf"), None
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(pairs))[:min(pairs_per_epoch, len(pairs))]
            self.net.train()
            run, run_kd, nb = 0.0, 0.0, 0
            for s in range(0, len(order), batch):
                sel = [pairs[int(k)] for k in order[s:s + batch]]
                qs = [groups[g][i] for g, i, _ in sel]
                ts = [groups[g][j] for g, _, j in sel]
                qx = [self._input_coords(m, rng, generated_share) for m in qs]
                qd = _side(qs, qx, self.device, self.dtype)
                td = _side(ts, [m.xall for m in ts], self.device, self.dtype)
                tgt = _side(qs, [m.xall for m in qs], self.device, self.dtype)["xall"]
                outs = self.net(qd, td)
                loss, kd = self._losses(outs, qd, td, tgt, aux_weight)
                opt.zero_grad()
                loss.backward()
                gn = nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                if not torch.isfinite(gn):          # a rare singular fit: skip the step
                    opt.zero_grad()
                    sched.step()
                    continue
                opt.step()
                sched.step()
                run += float(loss.detach())
                run_kd += float(kd.detach().mean())
                nb += 1
            val = self.evaluate(validation) if validation else float("nan")
            nb = max(nb, 1)
            self.history.append(TrainLog(epoch, run / nb, run_kd / nb, val, time.time() - t0))
            score = val if validation else run / nb
            if score < best:
                best = score
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            if log:
                log(f"epoch {epoch:3d}  loss {run / nb:.4f}  kernel distance {run_kd / nb:.4f}  "
                    f"validation {val:.4f}  {time.time() - t0:.0f} s")
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    @staticmethod
    def _input_coords(m: PoseMol, rng, generated_share: float) -> np.ndarray:
        if generated_share > 0 and m.conformers and rng.rand() < generated_share:
            return m.conformers[rng.randint(len(m.conformers))]
        return m.xall

    # -------------------------------------------------------------------- prediction
    def evaluate(self, pairs: Sequence[Tuple[PoseMol, PoseMol]], batch: int = 64) -> float:
        """The mean kernel distance (the narrowest width) of the last pass, over pairs."""
        self.net.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(pairs), batch):
                sel = pairs[s:s + batch]
                qs, ts = [p[0] for p in sel], [p[1] for p in sel]
                qd = _side(qs, [m.xall for m in qs], self.device, self.dtype)
                td = _side(ts, [m.xall for m in ts], self.device, self.dtype)
                outs = self.net(qd, td)
                kd = kernel_distance(self._all_atoms(qd, outs[-1]), qd["xall"], qd["wall"],
                                     qd["rall"], self.alpha, self.kinds, qd["amask"])
                tot += float(kd.sum())
                n += len(sel)
        return tot / max(n, 1)

    def predict(self, queries: Sequence[PoseMol], template: PoseMol,
                coords: Optional[Sequence[np.ndarray]] = None, batch: int = 64,
                signals: bool = False):
        """Predict the poses of `queries` in the frame of `template`.

        `coords` gives, for every query, the coordinates of all atoms it arrives with (any pose, any
        conformation); the default is the stored coordinates. Returns a list of (N, 3) arrays, one
        for every query, and the predicted kernel distance of each (the confidence: small is
        confident). With `signals` a third value is returned: a dict of arrays, one per query, of
        the checks of :meth:`_signals` (``drift``, ``overlap`` and ``cycle``; small is confident).
        """
        self.net.eval()
        coords = [m.xall for m in queries] if coords is None else [np.asarray(c, float)
                                                                  for c in coords]
        poses: List[np.ndarray] = []
        conf: List[float] = []
        sig: Dict[str, List[float]] = {"drift": [], "overlap": [], "cycle": []}
        with torch.no_grad():
            for s in range(0, len(queries), batch):
                qs = list(queries[s:s + batch])
                qx = coords[s:s + batch]
                ts = [template] * len(qs)
                qd = _side(qs, qx, self.device, self.dtype)
                td = _side(ts, [template.xall] * len(qs), self.device, self.dtype)
                outs = self.net(qd, td)
                pos_t = self._all_atoms(qd, outs[-1])
                pos = pos_t.cpu().numpy()
                for k, m in enumerate(qs):
                    poses.append(pos[k, :m.n_atoms].astype(float))
                conf.extend(float(c) for c in outs[-1]["conf"].cpu().numpy())
                if signals:
                    for key, v in self._signals(qs, template, qd, td, outs, pos_t).items():
                        sig[key].extend(float(x) for x in v.cpu().numpy())
        if signals:
            return poses, np.asarray(conf), {k: np.asarray(v) for k, v in sig.items()}
        return poses, np.asarray(conf)

    def _signals(self, qs, template, qd, td, outs, pos_t) -> dict:
        """Three checks of a predicted pose that need neither the crystal pose nor training.

        ``drift``: the RMSD (heavy atoms, A) between the poses of the last two passes.
        ``overlap``: one minus the normalised overlap of the fields between the placed molecule and
        the template (the kernel of the loss at the attenuation factor alpha); small when the
        molecule lies where the template lies.
        ``cycle``: the roles are exchanged. The template is placed onto the molecule at its predicted
        pose by the same network, and the RMSD (heavy atoms of the template, A) between that
        placement and the template where it is, is returned. A consistent network gives 0.
        """
        mq = qd["mask"]
        prev = outs[-2] if len(outs) > 1 else outs[-1]
        d2 = ((outs[-1]["ypose"] - prev["ypose"]) ** 2).sum(-1)
        drift = torch.sqrt((d2 * mq).sum(1) / mq.sum(1).clamp_min(1.0))
        wq = qd["wall"] * qd["amask"][..., None]
        wt = td["wall"] * td["amask"][..., None]
        kqt = field_kernel(pos_t, wq, qd["rall"], td["xall"], wt, td["rall"], self.alpha, self.kinds)
        kqq = field_kernel(pos_t, wq, qd["rall"], pos_t, wq, qd["rall"], self.alpha, self.kinds)
        ktt = field_kernel(td["xall"], wt, td["rall"], td["xall"], wt, td["rall"], self.alpha,
                           self.kinds)
        overlap = 1.0 - (kqt / torch.sqrt((kqq * ktt).clamp_min(1e-12))).mean(1)
        placed = [pos_t[k, :m.n_atoms].cpu().numpy() for k, m in enumerate(qs)]
        swap_q = _side([template] * len(qs), [template.xall] * len(qs), self.device, self.dtype)
        swap_t = _side(qs, placed, self.device, self.dtype)
        back = self.net(swap_q, swap_t)[-1]
        mt = swap_q["mask"]
        d2 = ((back["ypose"] - swap_q["xh"]) ** 2).sum(-1)
        cycle = torch.sqrt((d2 * mt).sum(1) / mt.sum(1).clamp_min(1.0))
        return {"drift": drift, "overlap": overlap, "cycle": cycle}

    # -------------------------------------------------------------------- calibration, storage
    def calibrate(self, confidence: np.ndarray, correct: np.ndarray, precision: float = 0.95,
                  min_share: float = 0.10) -> float:
        """The largest predicted kernel distance below which at least `precision` of the poses
        are right (`correct` is a boolean per pose, e.g. within 1 A), if that covers at least
        `min_share` of the poses. Otherwise no pose is trusted (the threshold is -1).
        """
        self.threshold = calibrate_threshold(confidence, correct, precision, min_share)
        return self.threshold

    def save(self, path: str) -> None:
        torch.save({"state": self.net.state_dict(), "config": self.config,
                    "alpha": self.alpha, "kinds": self.kinds, "threshold": self.threshold},
                   path)

    @classmethod
    def load(cls, path: str, fieldset, device: str = "cpu") -> "PoseNetwork":
        _need_torch()
        blob = torch.load(path, map_location=device)
        obj = cls(fieldset, device=device, **blob["config"])
        obj.net.load_state_dict(blob["state"])
        obj.threshold = float(blob.get("threshold", float("nan")))
        return obj


def calibrate_threshold(confidence, correct, precision: float = 0.95, min_share: float = 0.10) -> float:
    """The largest value of a signal (small is confident) below which at least `precision` of the
    poses are right, if that covers at least `min_share` of the poses; otherwise -1 (no pose is
    trusted). `correct` is a boolean per pose. Works for any signal, not only the head.
    """
    confidence = np.asarray(confidence, float)
    correct = np.asarray(correct, bool)
    order = np.argsort(confidence)
    c, ok = confidence[order], correct[order]
    frac = np.cumsum(ok) / np.arange(1, len(ok) + 1)
    best = CONFIDENCE_FLOOR
    for k in range(len(c)):
        if frac[k] >= precision and (k + 1) / len(c) >= min_share:
            best = float(c[k])
    return best


def place_in_frame(mols: Sequence, network: PoseNetwork, template: PoseMol, fieldset,
                   coords: Optional[Sequence[np.ndarray]] = None) -> List[float]:
    """Set the coordinates of RDKit molecules to the poses the network predicts.

    The molecules are changed in place. Returns the confidence (the predicted kernel distance) of
    every molecule. A molecule keeps the atoms and the conformation it has; only the rigid
    placement changes.
    """
    from .align import set_coords

    pm = [featurise(m, fieldset) for m in mols]
    poses, conf = network.predict(pm, template, coords=coords)
    for m, p in zip(mols, poses):
        set_coords(m, p)
    return [float(c) for c in conf]
