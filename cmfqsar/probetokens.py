"""Learned probe tokens: a set of Gaussian probes in the frame, trained with the model (item ND4c).

The Nystroem construction of :mod:`cmfqsar.lowrank` describes a molecule by its fields at a
fixed set of landmarks.  A landmark can be a whole molecule or one Gaussian placed in the
frame of the superposition.  This module uses landmarks of the second kind and lets the
training move them.  A *probe* ``j`` is a Gaussian with a centre ``c_j`` (three numbers) and a
width factor ``t_j`` (one number).  The response of a molecule ``x`` in field ``f`` at probe
``j`` is the overlap of the field of the molecule with the probe,

    r_fj(x) = sum_i  w_f(i) E_f(i, j),

where ``w_f(i)`` is the amplitude of atom ``i`` in field ``f`` and ``E_f(i, j)`` is the same
overlap of two Gaussians that the kernels of CMF use (:func:`cmfqsar.amplitudes._pair_overlap`):
the probe is a landmark that holds one atom with amplitude one.  For a field with the width
factor ``c_i`` of the atom, the probe has the width factor ``t_j`` (``t_j = 1`` is the width of
the field itself for an ordinary field).

The model
---------
The responses of one field are normalised and the fields are joined with the field weights
``h_f``:

    z(x) = ( sqrt(h_f) r_f(x) / n_f(x) ) over the fields f,    y(x) = z(x) . w + b.

``n_f(x)`` is the length of the vector of responses of the molecule in field ``f``
(``normalize="cosine"``, the cosine kernel of CMF), or one number for all molecules, the root
mean square of that length over the training molecules (``normalize="mean"``).  The weights
``w`` and the bias ``b`` are the closed-form ridge solution with the penalty ``lam |w|^2``.  The
kernel of this model, ``z(x) . z(x')``, is positive definite and a sum of one kernel per field.
The model is linear in the responses, so it has a regression-coefficient field (co-field): a
sum of Gaussians with the centres and widths of the probes, :func:`cofield_gaussians`.

What is trained
---------------
The centres, the widths, the logarithm of the ridge, and with ``depth=2`` the weights of one
more layer.  The objective is the one of :mod:`cmfqsar.amplitudes`: the squared error of the
out-of-fold predictions inside the training part, divided by the variance of the activity,
and the same quasi-Newton method (L-BFGS-B) and early stopping on the validation rows.  A
centre may move at most ``CENTRE_BOUND`` angstrom from its start and a width factor may change
by at most ``exp(WIDTH_BOUND)`` either way.  The start is :func:`initial_probes`: the probes
stand on atoms of randomly chosen training molecules, each with the width factor of its atom.
The gradient is the exact derivative of the objective (PyTorch autograd; the responses are
recomputed in the backward pass, one block of molecules at a time).

Depth
-----
With ``depth=2`` the model has a second layer: ``z`` is joined with ``tanh(z W + a)``, the
hidden values of ``HIDDEN`` units, and the ridge solution is taken over both.  ``W`` starts at
small random values (standard deviation ``SPREAD / sqrt(inputs)``), so the model starts close
to the one-layer model.  A model with the second layer has no co-field.

PyTorch is needed; without it the module imports and :func:`available` is false.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import learnable as L

try:                                                    # pragma: no cover - import guard
    import torch
    from torch.utils.checkpoint import checkpoint
except ImportError:                                     # pragma: no cover
    torch = None
    checkpoint = None

#: a centre moves at most this far from its start, in angstrom
CENTRE_BOUND = 3.0
#: the logarithm of a width factor changes by at most this much
WIDTH_BOUND = 1.5
#: bound of every weight of the second layer
WEIGHT_BOUND = 50.0
#: hidden units of the second layer
HIDDEN = 32
#: standard deviation of the weights of the second layer at the start, times 1 / sqrt(inputs)
SPREAD = 0.1
#: length of the first step of the training, in the trained numbers
FIRST_STEP = 0.3
#: elements of the largest temporary array in the response pass
BUDGET = 1e7
TINY = L.TINY


def available() -> bool:
    """Whether PyTorch is installed, so that the probes can be trained."""
    return L.HAVE_TORCH


# --------------------------------------------------------------------------- #
# The start: probes on atoms
# --------------------------------------------------------------------------- #

def anchor_field(graph) -> int:
    """The field whose atoms carry the probes at the start: the first steric field."""
    kinds = list(graph["kinds"])
    return kinds.index("steric") if "steric" in kinds else 0


def initial_probes(graph, rows, count: int, seed: int = 0):
    """`count` probes on atoms of the molecules `rows`: ``(centres, base)``.

    The atoms are drawn without replacement, uniformly over the atoms that carry weight in
    the anchor field (all atoms if there are fewer).  ``base`` is the width factor of the atom
    that a probe stands on, which is the width factor of a steric field and 1 otherwise.
    """
    f = anchor_field(graph)
    rows = np.asarray(rows, int)
    w = np.asarray(graph["w"][f], float)[rows]
    mol, atom = np.nonzero(w != 0.0)
    pick = np.random.RandomState(int(seed)).permutation(len(mol))[:int(count)]
    xyz = np.asarray(graph["xyz"][f], float)[rows]
    c = np.asarray(graph["c"][f], float)[rows]
    return xyz[mol[pick], atom[pick]].copy(), c[mol[pick], atom[pick]].copy()


# --------------------------------------------------------------------------- #
# The responses
# --------------------------------------------------------------------------- #

def _overlap(x, c, centres, t, alpha: float):
    """The overlap of every atom with every probe: (molecules, atoms, probes).

    ``x`` (molecules, atoms, 3) and ``c`` (molecules, atoms) are the coordinates and the width
    factors of the atoms, ``centres`` (probes, 3) and ``t`` (probes) those of the probes.  It
    is the overlap of two Gaussians with the exponents ``alpha c_i`` and ``alpha t_j``.
    """
    d2 = ((x[:, :, None, :] - centres[None, None, :, :]) ** 2).sum(-1)
    ci = c[:, :, None]
    cj = t[None, None, :]
    s = ci + cj
    z = (2.0 * math.pi / alpha) / s
    return torch.exp(-alpha * ci * cj / (2.0 * s) * d2) * z * torch.sqrt(z)


def _block(x, w, c, centres, t, alpha: float):
    """The responses of a block of molecules in one field: (molecules, probes)."""
    return torch.einsum("ba,bap->bp", w, _overlap(x, c, centres, t, alpha))


def _responses(blocks, alpha, centres, theta, base, kinds, budget: float, grad: bool):
    """The responses of the molecules of `blocks` in every field: (molecules, fields, probes).

    `blocks` holds ``(x, w, c)`` per field.  The width factor of a probe in a steric field is
    ``base * exp(theta)``, in an ordinary field ``exp(theta)``.  With `grad` the blocks are
    checkpointed, so that the memory of the backward pass is one block at a time.
    """
    n = blocks[0][1].shape[0]
    out = []
    for f, (x, w, c) in enumerate(blocks):
        t = torch.exp(theta) * (base if kinds[f] == "steric" else 1.0)
        A = w.shape[1]
        step = max(1, int(budget // max(A * centres.shape[0], 1)))
        parts = []
        for lo in range(0, n, step):
            hi = min(lo + step, n)
            args = (x[lo:hi], w[lo:hi], c[lo:hi], centres, t)
            if grad and centres.requires_grad:
                parts.append(checkpoint(lambda a, b, d, e, g, al=float(alpha[f]): _block(
                    a, b, d, e, g, al), *args, use_reentrant=False))
            else:
                parts.append(_block(*args, float(alpha[f])))
        out.append(torch.cat(parts, 0))
    return torch.stack(out, 1)


def _normalise(R, mode: str, scale=None, rows=None):
    """Normalise the responses (molecules, fields, probes); returns ``(normalised, scale)``.

    ``cosine``: divide by the length of the vector of responses of the molecule in the field
    (a zero vector stays zero).  ``mean``: divide by `scale`, the root mean square of that
    length over the training molecules (computed from `rows` if `scale` is not given).
    """
    length2 = (R * R).sum(-1)
    if mode == "cosine":
        inv = torch.where(length2 > TINY, length2.clamp(min=TINY).rsqrt(), torch.zeros_like(length2))
        return R * inv[..., None], None
    if mode == "mean":
        if scale is None:
            ref = length2 if rows is None else length2[rows]
            scale = torch.sqrt(ref.mean(0).clamp(min=TINY))
        return R / scale[None, :, None], scale
    raise ValueError(f"normalize is 'cosine' or 'mean', not {mode!r}")


def _joint(Rn, h):
    """Join the fields with the weights ``sqrt(h_f)``: (molecules, fields * probes)."""
    return (Rn * torch.sqrt(h)[None, :, None]).reshape(Rn.shape[0], -1)


def _second_layer(z, W, a):
    return torch.cat([z, torch.tanh(z @ W + a)], 1)


# --------------------------------------------------------------------------- #
# The trained probes
# --------------------------------------------------------------------------- #

@dataclass
class TrainedProbes:
    """The probes a training found and the ridge model fitted with their responses.

    ``centres0`` and ``centres`` are the probes at the start and at the end, ``theta`` the
    logarithm of the width factors relative to the start (``base`` is the start for the
    steric fields), ``coef`` and ``bias`` the ridge model over the joined responses (and over
    the hidden values when ``depth`` is 2, whose weights are ``W`` and ``a``), ``scale`` the
    normalisation of ``normalize="mean"``.  ``pred`` holds the prediction of the wanted
    molecules and ``history`` one record per evaluation.
    """
    names: List[str]
    kinds: List[str]
    alpha: np.ndarray
    h: np.ndarray
    lam: float
    normalize: str
    depth: int
    centres0: np.ndarray
    centres: np.ndarray
    theta: np.ndarray
    base: np.ndarray
    coef: np.ndarray
    bias: float
    scale: Optional[np.ndarray]
    W: Optional[np.ndarray]
    a: Optional[np.ndarray]
    pred: np.ndarray
    history: List[dict] = field(default_factory=list)
    start: Dict[str, object] = field(default_factory=dict)
    evaluations: int = 0
    seconds: float = 0.0
    learned: bool = True

    @property
    def probes(self) -> int:
        return int(len(self.centres))

    def moves(self) -> np.ndarray:
        """The distance every centre moved, in angstrom."""
        return np.linalg.norm(self.centres - self.centres0, axis=1)

    def widths(self) -> np.ndarray:
        """The factor ``exp(theta)`` by which every width factor changed."""
        return np.exp(self.theta)

    def settings(self) -> dict:
        return {"alpha": dict(zip(self.names, map(float, self.alpha))),
                "h": dict(zip(self.names, map(float, self.h))), "lam": float(self.lam),
                "probes": self.probes, "depth": int(self.depth),
                "move_mean": float(self.moves().mean()), "move_max": float(self.moves().max()),
                "width_low": float(self.widths().min()), "width_high": float(self.widths().max())}


def _tensors(graph, rows, dev, dtype):
    return [(torch.as_tensor(np.asarray(graph["xyz"][f], float)[rows], dtype=dtype, device=dev),
             torch.as_tensor(np.asarray(graph["w"][f], float)[rows], dtype=dtype, device=dev),
             torch.as_tensor(np.asarray(graph["c"][f], float)[rows], dtype=dtype, device=dev))
            for f in range(len(graph["names"]))]


def train(graph, y, train, valid=None, probes: int = 100, alpha=1.0, h=None, lam: float = 1e-2,
          normalize: str = "cosine", depth: int = 1, learn_probes: bool = True,
          learn_lam: bool = True, steps: int = 30, folds: int = 5, seed: int = 0,
          predict=None, first_step: float = FIRST_STEP, hidden: int = HIDDEN,
          spread: float = SPREAD, budget: float = BUDGET,
          log: Optional[Callable[[str], None]] = None) -> TrainedProbes:
    """Train the probes and fit the ridge model with their responses.

    `graph` is the result of :func:`cmfqsar.amplitudes.pack_graph` (or of
    :func:`cmfqsar.learnable.pack`), `y` one activity per molecule, `train` and `valid` rows of
    the table.  `probes` is the number of probes, shared by all fields.  `alpha`, `h`, `lam` and
    `normalize` are the attenuations, the field weights, the start of the ridge and the
    normalisation; they are not trained here, except the ridge (`learn_lam`).  With
    ``learn_probes=False`` the probes stay where they start and only the ridge is trained.
    `depth` is 1 (a linear model of the responses) or 2 (one more layer).  `steps` bounds the
    iterations of L-BFGS-B (at most ``steps + 10`` evaluations).  With validation rows the
    evaluation with the lowest validation error is kept.  `predict` lists the rows whose
    predictions are wanted (default: every molecule).
    """
    L.require()
    from scipy.optimize import minimize

    if int(depth) not in (1, 2):
        raise ValueError("depth is 1 or 2")
    f64 = torch.float64
    dev = torch.device("cpu")
    t_start = time.time()
    say = log or (lambda _msg: None)
    names = list(graph["names"])
    kinds = list(graph["kinds"])
    F = len(names)
    y = np.asarray(y, float)
    tr = np.asarray(train, int)
    va = np.asarray(valid, int) if valid is not None and len(valid) else np.zeros(0, int)
    n_tr = len(tr)
    alpha_v = np.broadcast_to(np.asarray(alpha, float), (F,)).astype(float).copy()
    h_v = np.ones(F) if h is None else np.broadcast_to(np.asarray(h, float), (F,)).astype(float)
    h_t = torch.as_tensor(h_v, dtype=f64)
    P = int(probes)
    centres0, base_np = initial_probes(graph, tr, P, seed)
    P = len(centres0)
    base = torch.as_tensor(base_np, dtype=f64)
    y_t = torch.as_tensor(y[tr], dtype=f64)
    y_va = torch.as_tensor(y[va], dtype=f64)
    var = float(np.var(y[tr])) or 1.0
    fold_idx = [torch.as_tensor(k, dtype=torch.long) for k in L._kfold(n_tr, folds, seed)]
    blocks_tr = _tensors(graph, tr, dev, f64)
    blocks_va = _tensors(graph, va, dev, f64) if len(va) else None
    m = F * P
    eye_cache = {}
    select = "valid" if len(va) else "cv"

    # the numbers that are trained, in one vector
    sizes = {"centres": 3 * P if learn_probes else 0, "theta": P if learn_probes else 0,
             "W": m * int(hidden) if depth == 2 else 0, "a": int(hidden) if depth == 2 else 0,
             "lam": 1 if learn_lam else 0}
    rng = np.random.RandomState(int(seed) + 7919)
    W0 = rng.normal(0.0, float(spread) / math.sqrt(m), size=(m, int(hidden))) \
        if depth == 2 else np.zeros(0)
    x0 = np.concatenate([centres0.ravel() if learn_probes else np.zeros(0),
                         np.zeros(sizes["theta"]), W0.ravel(), np.zeros(sizes["a"]),
                         [math.log(lam)] if learn_lam else []])
    lo = np.concatenate([centres0.ravel() - CENTRE_BOUND if learn_probes else np.zeros(0),
                         -WIDTH_BOUND * np.ones(sizes["theta"]),
                         W0.ravel() - WEIGHT_BOUND, -WEIGHT_BOUND * np.ones(sizes["a"]),
                         [math.log(L.LAM_BOUNDS[0])] if learn_lam else []])
    hi = np.concatenate([centres0.ravel() + CENTRE_BOUND if learn_probes else np.zeros(0),
                         WIDTH_BOUND * np.ones(sizes["theta"]),
                         W0.ravel() + WEIGHT_BOUND, WEIGHT_BOUND * np.ones(sizes["a"]),
                         [math.log(L.LAM_BOUNDS[1])] if learn_lam else []])

    def unpack(p):
        k = 0
        out = {}
        for key in ("centres", "theta", "W", "a", "lam"):
            out[key] = p[k:k + sizes[key]]
            k += sizes[key]
        centres = out["centres"].reshape(P, 3) if learn_probes else torch.as_tensor(
            centres0, dtype=f64)
        theta = out["theta"] if learn_probes else torch.zeros(P, dtype=f64)
        W = out["W"].reshape(m, int(hidden)) if depth == 2 else None
        a = out["a"] if depth == 2 else None
        ll = out["lam"][0] if learn_lam else torch.as_tensor(math.log(lam), dtype=f64)
        return centres, theta, W, a, ll

    history: List[dict] = []
    best = {"score": math.inf, "x": x0.copy()}

    def design(blocks, centres, theta, W, a, grad, scale=None, rows=None):
        R = _responses(blocks, alpha_v, centres, theta, base, kinds, budget, grad)
        Rn, scale = _normalise(R, normalize, scale, rows)
        z = _joint(Rn, h_t)
        return (z if depth == 1 else _second_layer(z, W, a)), scale

    def evaluate(xv, want_grad=True, record=True):
        p = torch.as_tensor(np.asarray(xv, float), dtype=f64).requires_grad_(
            want_grad and len(xv) > 0)
        centres, theta, W, a, ll = unpack(p)
        with torch.set_grad_enabled(want_grad and len(xv) > 0):
            Ztr, scale = design(blocks_tr, centres, theta, W, a, True)
            lam_t = torch.exp(ll)
            width = Ztr.shape[1]
            if width not in eye_cache:
                eye_cache[width] = torch.eye(width, dtype=f64)
            pred_cv, (G, s, v, n, sy) = L._cv_predictions(Ztr, y_t, eye_cache[width], lam_t,
                                                         fold_idx)
            loss = ((pred_cv - y_t) ** 2).mean() / var
        grad = np.zeros(len(xv))
        if want_grad and len(xv) > 0:
            loss.backward()
            grad = p.grad.detach().cpu().numpy().copy()
        with torch.no_grad():
            c, b = L._solve(G.detach(), s.detach(), v.detach(), n, sy, eye_cache[width],
                            lam_t.detach())
            rmse_va = float("nan")
            if len(va):
                Zva, _ = design(blocks_va, centres.detach(), theta.detach(),
                                None if W is None else W.detach(),
                                None if a is None else a.detach(), False,
                                None if scale is None else scale.detach())
                rmse_va = float(torch.sqrt(((Zva @ c + b - y_va) ** 2).mean()))
        cv = float(loss.detach())
        score = rmse_va if select == "valid" else cv
        if record:
            history.append({"evaluation": len(history), "cv": cv, "valid_rmse": rmse_va,
                            "lam": float(lam_t.detach()),
                            "gradient_norm": float(np.linalg.norm(grad)),
                            "seconds": time.time() - t_start})
            if np.isfinite(score) and score < best["score"]:
                best.update(score=score, x=np.asarray(xv, float).copy())
            say(f"    evaluation {len(history) - 1}: criterion {cv:.5f}, validation RMSE "
                f"{rmse_va:.5f}")
        return cv, grad, {"c": c, "b": b, "scale": scale}

    first_grad = evaluate(x0, want_grad=len(x0) > 0)[1]
    start = dict(history[0])
    start["stop"] = "nothing trained"
    start["weights"] = int(len(x0))
    if len(x0) and steps > 0:
        norm = float(start["gradient_norm"])
        sigma = math.sqrt(float(first_step) / norm) if norm > 1e-12 else 1.0
        first = {"value": start["cv"], "grad": first_grad}

        def fun(z):
            if not np.any(z):
                return first["value"], sigma * first["grad"]
            value, grad, _ = evaluate(np.clip(x0 + sigma * np.asarray(z, float), lo, hi))
            return value, sigma * grad
        res = minimize(fun, np.zeros(len(x0)), jac=True, method="L-BFGS-B",
                       bounds=list(zip((lo - x0) / sigma, (hi - x0) / sigma)),
                       options={"maxiter": int(steps), "maxfun": int(steps + 10), "maxls": 10,
                                "ftol": 1e-6, "gtol": 1e-8})
        start["stop"] = str(res.message)
    want = np.arange(graph["n"]) if predict is None else np.asarray(predict, int)

    _cv, _grad, extra = evaluate(best["x"], want_grad=False, record=False)
    with torch.no_grad():
        centres, theta, W, a, ll = unpack(torch.as_tensor(best["x"], dtype=f64))
    out = TrainedProbes(
        names=names, kinds=kinds, alpha=alpha_v, h=h_v, lam=float(torch.exp(ll)),
        normalize=normalize, depth=int(depth), centres0=centres0,
        centres=np.asarray(centres.detach().cpu().numpy(), float),
        theta=np.asarray(theta.detach().cpu().numpy(), float), base=base_np,
        coef=extra["c"].cpu().numpy(), bias=float(extra["b"]),
        scale=None if extra["scale"] is None else extra["scale"].detach().cpu().numpy(),
        W=None if W is None else W.detach().cpu().numpy(),
        a=None if a is None else a.detach().cpu().numpy(),
        pred=np.full(graph["n"], np.nan), history=history, start=start,
        learned=bool(learn_probes))
    if len(want):
        out.pred[want] = _predict(out, graph, want, budget=budget)
    out.evaluations = len(history)
    out.seconds = time.time() - t_start
    return out


# --------------------------------------------------------------------------- #
# The trained model on any molecules
# --------------------------------------------------------------------------- #

def _predict(trained: TrainedProbes, graph, rows, budget: float = BUDGET) -> np.ndarray:
    f64 = torch.float64
    z = _design_of(trained, graph, rows, budget)
    return (z @ torch.as_tensor(trained.coef, dtype=f64) + trained.bias).numpy()


def _design_of(trained: TrainedProbes, graph, rows, budget: float = BUDGET):
    L.require()
    f64 = torch.float64
    rows = np.arange(graph["n"]) if rows is None else np.asarray(rows, int)
    kinds = list(trained.kinds)
    with torch.no_grad():
        blocks = _tensors(graph, rows, torch.device("cpu"), f64)
        R = _responses(blocks, trained.alpha, torch.as_tensor(trained.centres, dtype=f64),
                       torch.as_tensor(trained.theta, dtype=f64),
                       torch.as_tensor(trained.base, dtype=f64), kinds, budget, False)
        scale = None if trained.scale is None else torch.as_tensor(trained.scale, dtype=f64)
        Rn, _ = _normalise(R, trained.normalize, scale)
        z = _joint(Rn, torch.as_tensor(trained.h, dtype=f64))
        if trained.depth == 2:
            z = _second_layer(z, torch.as_tensor(trained.W, dtype=f64),
                              torch.as_tensor(trained.a, dtype=f64))
    return z


def features(trained: TrainedProbes, graph, rows=None, budget: float = BUDGET) -> np.ndarray:
    """The joined, normalised responses of the molecules `rows` (all by default)."""
    return _design_of(trained, graph, rows, budget).numpy()


def predict(trained: TrainedProbes, graph, rows=None, budget: float = BUDGET) -> np.ndarray:
    """The prediction of the trained model for the molecules `rows` of `graph`."""
    rows = np.arange(graph["n"]) if rows is None else np.asarray(rows, int)
    return _predict(trained, graph, rows, budget)


def cofield_gaussians(trained: TrainedProbes, f: int):
    """The regression-coefficient field of field `f` as Gaussians: ``(centres, coefficients,
    widths)``.

    For a model of one layer, ``y = b + sum_f sum_j coefficient_fj r_fj / n_f`` with the
    response ``r_fj`` of the field of a molecule at probe ``j``.  The coefficient of probe ``j``
    is ``sqrt(h_f) w_fj``.  The widths are the width factors of the probes in this field
    (``base * exp(theta)`` for a steric field, ``exp(theta)`` otherwise): a probe is a Gaussian
    with the exponent ``alpha_f`` times that factor.  Not available with ``depth=2``.
    """
    if trained.depth != 1:
        raise ValueError("a model with a second layer has no co-field")
    P = trained.probes
    w = np.asarray(trained.coef, float).reshape(len(trained.names), P)[int(f)]
    t = np.exp(trained.theta) * (trained.base if trained.kinds[int(f)] == "steric" else 1.0)
    return trained.centres.copy(), math.sqrt(float(trained.h[int(f)])) * w, t
