"""A transformer on the atoms of a molecule, without superposition: plan item ND4d.

A CMF model puts the molecules into one frame and compares fields in that frame.  This module
does the opposite.  It reads one molecule at a time, as a set of atoms, and uses nothing but the
element of every atom and the distances between atoms.  The distances do not change when the
molecule is moved or turned, so no frame and no alignment are needed.  (The model is invariant,
not equivariant: the target of the item is a number, and a number does not turn with the
molecule.  An equivariant network also carries vectors from layer to layer.  That is not built
here.)

The model
---------
Every atom starts as a vector that depends on its element.  Each layer lets every atom look at
all other atoms of the molecule (*attention*).  How much atom ``i`` looks at atom ``j`` is a
learned score of the two vectors plus a bias that depends on the pair only through a distance:

``bias="euclid"``   the straight distance between the two atoms, written as 32 Gaussian bumps
                    on the axis from 0 to 12 angstrom and read by a linear layer, one number
                    for every attention head;
``bias="graph"``    the number of bonds on the shortest path between the two atoms (a table
                    with one learned number per head and per path length).  This model never
                    sees the coordinates.  It is the control that says what the 3D geometry
                    adds;
``bias="none"``     no distance at all: the molecule is a bag of elements.

At the end every atom gets a number from a small network, and the prediction is the mean of
these numbers over the atoms.  The prediction is therefore a sum of one term per atom
(:func:`atom_contributions`).  This split is not a Shapley decomposition of a field model, and
it is not exact in the sense of the co-field of CMF: the term of an atom depends on all other
atoms through the attention.

Everything that is needed to build and train the model is in this file.  PyTorch is imported
when the first model is made, so the rest of ``cmfqsar`` does not need it.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

#: the largest atomic number the embedding has a row for
MAX_Z = 100
#: the longest bond path the "graph" bias distinguishes; longer paths share the last entry
MAX_PATH = 32
#: the Gaussian bumps of the straight distance: number and the far end, in angstrom
N_BUMPS = 32
FAR_END = 12.0


# ----------------------------------------------------------------------------------- the data
def pack_molecules(mols: Sequence[object], graph: bool = True) -> Dict[str, np.ndarray]:
    """The atoms of RDKit molecules with one conformer, padded to the largest molecule.

    The result has ``z`` (molecules, atoms) with the atomic number and 0 for padding,
    ``xyz`` (molecules, atoms, 3) in angstrom, ``path`` (molecules, atoms, atoms) with the number
    of bonds on the shortest path (0 on the padding and on the diagonal) when `graph` is true,
    and ``n_atoms``.  The molecules keep all their atoms, hydrogens included.
    """
    from rdkit import Chem
    n = len(mols)
    sizes = np.array([m.GetNumAtoms() for m in mols], dtype=np.int32)
    top = int(sizes.max())
    z = np.zeros((n, top), dtype=np.int16)
    xyz = np.zeros((n, top, 3), dtype=np.float32)
    path = np.zeros((n, top, top), dtype=np.int16) if graph else None
    for k, m in enumerate(mols):
        a = int(sizes[k])
        z[k, :a] = [atom.GetAtomicNum() for atom in m.GetAtoms()]
        xyz[k, :a] = np.asarray(m.GetConformer().GetPositions(), dtype=np.float32)
        if graph:
            path[k, :a, :a] = np.asarray(Chem.GetDistanceMatrix(m), dtype=np.int16)
    out = {"z": z, "xyz": xyz, "n_atoms": sizes}
    if graph:
        out["path"] = path
    return out


def save_packed(path: str, packed: Dict[str, np.ndarray], **extra) -> None:
    np.savez_compressed(path, **packed, **{f"extra_{k}": np.asarray(v) for k, v in extra.items()})


def load_packed(path: str):
    z = np.load(path, allow_pickle=False)
    packed = {k: z[k] for k in z.files if not k.startswith("extra_")}
    extra = {k[len("extra_"):]: z[k] for k in z.files if k.startswith("extra_")}
    return packed, extra


# ----------------------------------------------------------------------------------- the model
def _torch():
    import torch
    return torch


def make_model(dim: int = 128, layers: int = 4, heads: int = 8, bias: str = "euclid",
               dropout: float = 0.0, feed: int = 2):
    """A transformer.  `dim` must be a multiple of `heads`."""
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional
    if bias not in ("euclid", "graph", "none"):
        raise ValueError("bias is euclid, graph or none")
    if dim % heads:
        raise ValueError("dim must be a multiple of heads")

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.qkv = nn.Linear(dim, 3 * dim)
            self.proj = nn.Linear(dim, dim)
            self.norm2 = nn.LayerNorm(dim)
            self.ff = nn.Sequential(nn.Linear(dim, feed * dim), nn.GELU(),
                                    nn.Linear(feed * dim, dim))
            if bias == "euclid":
                self.dist = nn.Linear(N_BUMPS, heads)
            elif bias == "graph":
                self.path = nn.Embedding(MAX_PATH + 1, heads)
                nn.init.normal_(self.path.weight, std=0.1)
            self.drop = nn.Dropout(dropout)

        def forward(self, h, mask_bias, pair):
            B, A, _ = h.shape
            q, k, v = self.qkv(self.norm1(h)).view(B, A, 3, heads, dim // heads) \
                .permute(2, 0, 3, 1, 4)
            b = mask_bias
            if bias == "euclid":
                b = b + self.dist(pair).permute(0, 3, 1, 2)
            elif bias == "graph":
                b = b + self.path(pair).permute(0, 3, 1, 2)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=b.to(q.dtype))
            h = h + self.drop(self.proj(o.transpose(1, 2).reshape(B, A, dim)))
            return h + self.drop(self.ff(self.norm2(h)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(MAX_Z + 1, dim, padding_idx=0)
            self.blocks = nn.ModuleList([Block() for _ in range(layers)])
            self.norm = nn.LayerNorm(dim)
            self.atom = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
            self.register_buffer("centres", torch.linspace(0.0, FAR_END, N_BUMPS))
            self.width = FAR_END / N_BUMPS
            self.settings = {"dim": dim, "layers": layers, "heads": heads, "bias": bias,
                             "dropout": dropout, "feed": feed}

        def pairs(self, xyz, path):
            if bias == "euclid":
                d = torch.cdist(xyz, xyz)
                return torch.exp(-((d.unsqueeze(-1) - self.centres) / self.width) ** 2)
            if bias == "graph":
                return path.clamp(max=MAX_PATH).long()
            return None

        def contributions(self, z, xyz=None, path=None):
            """One number for every atom, shape (molecules, atoms); 0 on the padding."""
            real = z > 0
            mask_bias = torch.zeros(z.shape[0], 1, 1, z.shape[1], dtype=torch.float32,
                                    device=z.device)
            mask_bias = mask_bias.masked_fill(~real[:, None, None, :], float("-inf"))
            pair = self.pairs(xyz, path)
            h = self.embed(z.long())
            for block in self.blocks:
                h = block(h, mask_bias.expand(-1, 1, z.shape[1], -1), pair)
            c = self.atom(self.norm(h)).squeeze(-1)
            return c * real

        def forward(self, z, xyz=None, path=None):
            c = self.contributions(z, xyz, path)
            return c.sum(1) / (z > 0).sum(1).clamp(min=1)

    return Net()


def to_device(data, device, kind):
    """The padded arrays that the model of this kind reads, as tensors on `device`.

    A molecule is cut to its own atoms when a batch is made, so the arrays are copied once.
    """
    torch = _torch()
    out = {"n_atoms": np.asarray(data["n_atoms"]), "z": torch.as_tensor(data["z"], device=device)}
    if kind == "euclid":
        out["xyz"] = torch.as_tensor(data["xyz"], device=device, dtype=torch.float32)
    if kind == "graph":
        out["path"] = torch.as_tensor(data["path"], device=device)
    return out


def _batch(data, idx, device, dtype, torch, kind):
    """The padded tensors of some molecules, cut to the longest of them."""
    top = int(data["n_atoms"][idx].max())

    def take(a, dims):
        if torch.is_tensor(a):
            ix = torch.as_tensor(idx, device=a.device)
            return a[ix][(slice(None),) + (slice(0, top),) * dims]
        return torch.as_tensor(a[idx][(slice(None),) + (slice(0, top),) * dims], device=device)

    out = {"z": take(data["z"], 1)}
    if kind == "euclid":
        out["xyz"] = take(data["xyz"], 1).to(dtype)
    if kind == "graph":
        out["path"] = take(data["path"], 2)
    return out


def _inputs(model, batch):
    kind = model.settings["bias"]
    return (batch["z"], batch.get("xyz") if kind == "euclid" else None,
            batch.get("path") if kind == "graph" else None)


def predict(model, data, idx, batch_size: int = 256, device=None, dtype=None) -> np.ndarray:
    """Predictions of the network for the molecules `idx`, in the units the network learned."""
    torch = _torch()
    device = device or next(model.parameters()).device
    dtype = dtype or next(model.parameters()).dtype
    idx = np.asarray(idx, int)
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), batch_size):
            b = _batch(data, idx[s:s + batch_size], device, dtype, torch,
                       model.settings["bias"])
            out.append(model(*_inputs(model, b)).double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def atom_contributions(model, data, idx, device=None) -> List[np.ndarray]:
    """The number every atom adds to the prediction, one array for every molecule.

    The prediction is the mean of these numbers over the atoms of the molecule.
    """
    torch = _torch()
    device = device or next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    model.eval()
    out = []
    with torch.no_grad():
        for i in np.asarray(idx, int):
            b = _batch(data, np.array([i]), device, dtype, torch, model.settings["bias"])
            c = model.contributions(*_inputs(model, b))[0].double().cpu().numpy()
            out.append(c[:int(data["n_atoms"][i])])
    return out


# --------------------------------------------------------------------------------- the training
def train(data, y, split, *, dim=128, layers=4, heads=8, bias="euclid", dropout=0.0, feed=2,
          epochs=300, batch_size=64, lr=1e-3, weight_decay=1e-2, patience=60, seed=0,
          device=None, train_rows=None, verbose=False) -> Dict[str, object]:
    """Train on ``split["train"]`` and keep the state with the lowest error on ``split["valid"]``.

    The target is shifted and scaled with the mean and the spread of the training rows.  The loss
    is the mean absolute error.  The learning rate rises for the first 5 % of the steps and then
    falls along a cosine.  `train_rows` is a number: the training part is cut to this many rows
    (the first ones of a random order that depends on `seed`), for a learning curve.  The test rows
    are not read.

    Returns the model (with the kept state), the predictions for every molecule of `data` in the
    units of `y`, the validation and the training error of every epoch, and the time.
    """
    torch = _torch()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    tr = np.asarray(split["train"], int)
    va = np.asarray(split["valid"], int)
    if train_rows is not None and train_rows < len(tr):
        tr = tr[rng.permutation(len(tr))[:train_rows]]
    mean, spread = float(y[tr].mean()), float(y[tr].std())
    target = torch.as_tensor((y - mean) / spread, dtype=torch.float32, device=device)
    model = make_model(dim, layers, heads, bias, dropout, feed).to(device)
    store = to_device(data, device, bias)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per = max(1, math.ceil(len(tr) / batch_size))
    total = epochs * steps_per
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    best, best_state, bad = float("inf"), None, 0
    history = {"valid_mae": [], "train_loss": []}
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        order = tr[rng.permutation(len(tr))]
        run = 0.0
        for s in range(0, len(order), batch_size):
            rows = order[s:s + batch_size]
            b = _batch(store, rows, device, torch.float32, torch, bias)
            loss = (model(*_inputs(model, b)) - target[torch.as_tensor(rows, device=device)]) \
                .abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss.detach()) * len(rows)
        pred = predict(model, store, va, device=device)
        mae = float(np.mean(np.abs(pred * spread + mean - y[va])))
        history["valid_mae"].append(mae)
        history["train_loss"].append(run / len(order) * spread)
        if mae < best:
            best, bad = mae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose and (epoch % 10 == 0 or bad == 0):
            print(f"   epoch {epoch:3d}  train {history['train_loss'][-1]:.4f}  "
                  f"valid {mae:.4f}  best {best:.4f}", flush=True)
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    allpred = predict(model, store, np.arange(len(data["n_atoms"])), device=device) * spread + mean
    return {"model": model, "pred": allpred, "valid_mae": best, "epochs_run": epoch + 1,
            "best_epoch": int(np.argmin(history["valid_mae"])), "history": history,
            "seconds": time.time() - t0, "mean": mean, "spread": spread,
            "weights": int(sum(p.numel() for p in model.parameters())),
            "train_rows": int(len(tr))}
