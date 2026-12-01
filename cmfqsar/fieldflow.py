"""A normalizing flow on the landmark features: the density of a series in field space (plan item ND12).

Four scores of :mod:`cmfqsar.oneclass` and the one-class SVM tell how far a molecule is from the
training molecules: a boundary, a distance, a subspace residual.  None of them is a probability
density.  A density has a property the others lack: the numbers of two molecules can be compared
on one scale, and the number says how often a molecule like this one occurs in the series.  This
module fits a density to the training molecules and gives every new molecule its log-likelihood.

**The features.**  A kernel on molecules has no fixed number of coordinates, and a flow needs
a fixed number.  The Nystrom feature map of plan item B6 (:mod:`cmfqsar.lowrank`) gives one.
Take `m` of the training molecules as landmarks ``Z``.  The feature row of a molecule is
``phi(x) = K(x, Z) W`` with ``W W^T = K(Z, Z)^+``, so that ``phi(x) . phi(y)`` is the Nystrom
approximation of ``K(x, y)``.  The rows of the training molecules that are not landmarks are
centred, rotated to their principal axes, cut to the first `dim` axes and scaled to unit
variance.  The number of axes is small (8 by default) because a flow cannot learn a density in
a hundred dimensions from a few hundred molecules.  One more coordinate is added: the distance of
the molecule from the span of the landmarks, ``sqrt(K(x, x) - |phi(x)|^2)``.  A molecule that is
unlike every landmark has a kernel row of zeros and so a feature row of zeros, which is the
middle of the cloud; only this distance tells that it is not.  The density is fitted to the
training molecules that are not landmarks, because they are approximated by the landmarks as a
new molecule is, while a landmark is reproduced exactly.

**The flow.**  A normalizing flow is an invertible map ``z = f(x)`` from the features to a
standard normal variable.  The density of ``x`` is then known exactly,

    log p(x) = log N(f(x); 0, I) + log |det df/dx|.

The map here is a stack of affine coupling layers (RealNVP; Dinh, Sohl-Dickstein and Bengio,
ICLR 2017).  Each layer keeps half of the coordinates and shifts and scales the other half by
amounts that a small network computes from the half it keeps.  The last layer of every network
starts at zero, so the untrained flow is the identity and its density is the Gaussian of the
whitened features.  Training starts from that Gaussian and stops when the likelihood of a held-out
tenth of the training molecules stops improving.  The stored flow is the best one seen,
and the Gaussian is one of the candidates, so a flow that learns nothing useful is not worse
than the Gaussian on the held-out tenth.

**The score.**  :class:`FlowScorer` has the interface of :class:`cmfqsar.oneclass.OneClassScorer`:
``fit(K)`` on the kernel of the training molecules, ``decision(K_test_train, k_test_self)`` for
new molecules, a decision value that is at or above zero inside the description, with the offset
placed so that a fraction `nu` of the training molecules falls outside.  It is not a kernel
expansion, so it has no co-field, and :attr:`FlowScorer.is_linear` says so.  The kernel should be
cosine-normalised, as every one-class kernel is; the scorer does not renormalise it.

**Limits.**  PyTorch is optional.  Without it :func:`available` is false and :class:`FlowScorer`
raises an error that names the package.  The density lives in the reduced space, so a molecule
that differs from the series only in the directions that were cut off looks typical.  The
measurement that says when the flow beats the Gaussian, the Gaussian process variance and the
one-class scores, and from which training-set size, is ``benchmarks/run_fieldflow.py``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:  # PyTorch is optional: the rest of the program does not need it
    import torch
except ImportError:  # pragma: no cover - exercised only where torch is missing
    torch = None

#: the default number of axes of the reduced feature space
DIM = 8
#: the default upper limit of landmarks
LANDMARKS = 200
#: smallest share of the largest eigenvalue that a landmark direction needs to be kept
RCOND = 1e-10
#: the largest absolute value of a log-scale in a coupling layer, before the tanh bound
LOG_SCALE = 3.0

_MODULES: dict = {}


def available() -> bool:
    """True when PyTorch is installed, so that a flow can be fitted."""
    return torch is not None


def _need_torch() -> None:
    if torch is None:
        raise ImportError("fitting a flow needs PyTorch; install the 'torch' package "
                          "(the CPU version is enough)")


# --------------------------------------------------------------------------- #
# The features
# --------------------------------------------------------------------------- #

def whitener(K_zz: np.ndarray, rcond: float = RCOND) -> np.ndarray:
    """``W`` with ``W W^T = K(Z, Z)^+``; a direction with a tiny eigenvalue is dropped, not divided by."""
    A = 0.5 * (np.asarray(K_zz, float) + np.asarray(K_zz, float).T)
    w, V = np.linalg.eigh(A)
    keep = w > max(float(w.max()), 0.0) * float(rcond)
    if not keep.any():
        return np.zeros((A.shape[0], 0))
    return V[:, keep] / np.sqrt(w[keep])


@dataclass
class FeatureMap:
    """The reduced feature space of one training set: Nystrom features, centred, cut and scaled.

    `landmarks` are rows of the training kernel and `rows` are the other training molecules, the
    ones the density is fitted to.  `transform` takes the kernel of new molecules to the training
    molecules, ``K(x, train)``, and their self-kernels ``K(x, x)``, and returns one row of
    `dim` principal coordinates each, followed by one more coordinate when `residual` is set: the
    distance of the molecule from the span of the landmarks, ``sqrt(K(x,x) - |phi(x)|^2)``.

    The residual is there because a molecule that is unlike every landmark has an all-zero kernel
    row, so its features are all zero, which is the middle of the cloud after centring.  Without
    the residual such a molecule would look typical.
    """
    landmarks: np.ndarray
    rows: np.ndarray
    W: np.ndarray
    mean: np.ndarray
    axes: np.ndarray                      # (columns of W, dim) principal axes
    scale: np.ndarray                     # (dim,) standard deviation of the training scores
    residual: bool = True
    rho_mean: float = 0.0
    rho_scale: float = 1.0

    @property
    def dim(self) -> int:
        """The number of coordinates a molecule gets, the residual included."""
        return int(self.axes.shape[1]) + (1 if self.residual else 0)

    def _phi(self, K_test_train: np.ndarray) -> np.ndarray:
        return np.atleast_2d(np.asarray(K_test_train, float))[:, self.landmarks] @ self.W

    def _rho(self, phi: np.ndarray, k_self: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(np.asarray(k_self, float) - np.sum(phi * phi, axis=1), 0.0))

    def transform(self, K_test_train: np.ndarray,
                  k_test_self: Optional[np.ndarray] = None) -> np.ndarray:
        """The coordinates of new molecules; `k_test_self` is taken as 1 (a normalised kernel) if omitted."""
        K = np.atleast_2d(np.asarray(K_test_train, float))
        phi = self._phi(K)
        out = ((phi - self.mean) @ self.axes) / self.scale
        if not self.residual:
            return out
        d = np.ones(K.shape[0]) if k_test_self is None else np.asarray(k_test_self, float)
        rho = (self._rho(phi, d) - self.rho_mean) / self.rho_scale
        return np.hstack([out, rho[:, None]])


def fit_features(K: np.ndarray, dim: int = DIM, landmarks: int = LANDMARKS, seed: int = 0,
                 residual: bool = True) -> FeatureMap:
    """The feature map of the training kernel `K` (n by n).

    The number of landmarks is the smaller of `landmarks` and half of the training molecules.
    The centre, the principal axes and the scales are taken from the **other** training molecules,
    and so is the density later on.  A landmark is spanned exactly by the landmarks, so its
    features look better than those of any new molecule; a training molecule that is not a
    landmark is approximated as a new molecule is.
    """
    K = np.asarray(K, float)
    n = K.shape[0]
    if n < 6:
        raise ValueError("a density needs at least six molecules")
    m = int(max(2, min(int(landmarks), n // 2)))
    rng = np.random.RandomState(int(seed))
    Z = np.sort(rng.choice(n, m, replace=False))
    R = np.setdiff1d(np.arange(n), Z)
    W = whitener(K[np.ix_(Z, Z)])
    phi = K[np.ix_(R, Z)] @ W
    mean = phi.mean(axis=0)
    u, s, vt = np.linalg.svd(phi - mean, full_matrices=False)
    q = int(max(1, min(int(dim), int(np.sum(s > s[0] * 1e-8)), len(R) - 1)))
    fm = FeatureMap(landmarks=Z, rows=R, W=W, mean=mean, axes=vt[:q].T,
                    scale=np.maximum(s[:q] / np.sqrt(len(R)), 1e-12), residual=bool(residual))
    if residual:
        rho = fm._rho(phi, np.diag(K)[R])
        fm.rho_mean = float(rho.mean())
        fm.rho_scale = float(max(rho.std(), 1e-12))
    return fm


# --------------------------------------------------------------------------- #
# The flow
# --------------------------------------------------------------------------- #

def _modules():
    """The two network classes, made once because they need PyTorch to define."""
    if _MODULES:
        return _MODULES
    _need_torch()
    nn = torch.nn

    class Coupling(nn.Module):
        """One affine coupling layer: the masked coordinates stay, the others are shifted and scaled."""

        def __init__(self, mask, hidden):
            super().__init__()
            dim = int(mask.shape[0])
            self.register_buffer("mask", mask)
            self.net = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden), nn.SiLU(),
                                     nn.Linear(hidden, 2 * dim))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, x):
            keep = x * self.mask
            raw = self.net(keep)
            s, t = raw.chunk(2, dim=1)
            free = 1.0 - self.mask
            s = LOG_SCALE * torch.tanh(s / LOG_SCALE) * free
            t = t * free
            return keep + free * (x * torch.exp(s) + t), s.sum(dim=1)

    class Flow(nn.Module):
        def __init__(self, dim, layers, hidden, seed):
            super().__init__()
            torch.manual_seed(int(seed))
            rng = np.random.RandomState(int(seed))
            blocks = []
            for k in range(int(layers)):
                order = rng.permutation(dim)
                mask = np.zeros(dim)
                mask[order[:max(1, dim // 2)]] = 1.0
                blocks.append(Coupling(torch.as_tensor(mask, dtype=torch.float64), int(hidden)))
            self.blocks = nn.ModuleList(blocks).double()
            self.dim = int(dim)

        def log_prob(self, x):
            z, logdet = x, torch.zeros(x.shape[0], dtype=x.dtype)
            for b in self.blocks:
                z, ld = b(z)
                logdet = logdet + ld
            base = -0.5 * (z * z).sum(dim=1) - 0.5 * self.dim * float(np.log(2.0 * np.pi))
            return base + logdet

    _MODULES["Coupling"], _MODULES["Flow"] = Coupling, Flow
    return _MODULES


def gaussian_log_density(X: np.ndarray) -> np.ndarray:
    """Log-density of the standard normal in `X`'s coordinates: the flow before any training."""
    X = np.atleast_2d(np.asarray(X, float))
    return -0.5 * (X * X).sum(axis=1) - 0.5 * X.shape[1] * float(np.log(2.0 * np.pi))


@dataclass
class FieldFlow:
    """A normalizing flow on points of a low-dimensional space, fitted by maximum likelihood.

    The coordinates are expected to be whitened already (zero mean and unit variance), which is
    what :class:`FeatureMap` gives.  `layers` couplings with `hidden` units each; at most
    `max_steps` Adam steps, stopped when the likelihood of the held-out `val_fraction` of the points
    has not improved for `patience` steps.  `threads` limits the CPU threads PyTorch uses, because
    the flows are small and one thread per flow is faster than many.
    """
    layers: int = 6
    hidden: int = 64
    max_steps: int = 1500
    patience: int = 200
    lr: float = 2e-3
    weight_decay: float = 1e-4
    val_fraction: float = 0.1
    batch: int = 256
    seed: int = 0
    threads: int = 1

    # fitted state
    net_: object = None
    steps_: int = 0
    best_step_: int = 0
    n_train_: int = 0
    n_val_: int = 0
    gaussian_val_: float = float("nan")
    best_val_: float = float("nan")

    @property
    def learned(self) -> bool:
        """True when the stored flow differs from the Gaussian it started from."""
        return self.best_step_ > 0

    def fit(self, X: np.ndarray) -> "FieldFlow":
        _need_torch()
        X = np.asarray(X, float)
        n, d = X.shape
        if d < 2:
            raise ValueError("a coupling flow needs at least two coordinates")
        if n < 6:
            raise ValueError("a flow needs at least six points")
        # set it only when it changes: on Windows, setting the same number again slowed every later
        # call of this process by a factor of ten
        if torch.get_num_threads() != max(1, int(self.threads)):
            torch.set_num_threads(max(1, int(self.threads)))
        rng = np.random.RandomState(int(self.seed))
        order = rng.permutation(n)
        n_val = int(max(2, round(float(self.val_fraction) * n))) if n >= 20 else max(2, n // 4)
        val = torch.as_tensor(X[order[:n_val]], dtype=torch.float64)
        tr = torch.as_tensor(X[order[n_val:]], dtype=torch.float64)
        self.n_train_, self.n_val_ = int(tr.shape[0]), int(n_val)
        net = _modules()["Flow"](d, self.layers, self.hidden, self.seed)
        opt = torch.optim.Adam(net.parameters(), lr=float(self.lr),
                               weight_decay=float(self.weight_decay))
        batch = int(max(2, min(int(self.batch), tr.shape[0])))
        gen = torch.Generator().manual_seed(int(self.seed))

        def val_nll() -> float:
            with torch.no_grad():
                return float(-net.log_prob(val).mean())

        best = val_nll()
        self.gaussian_val_ = best
        best_state = {k: v.clone() for k, v in net.state_dict().items()}
        best_step = 0
        step = 0
        while step < int(self.max_steps) and step - best_step < int(self.patience):
            perm = torch.randperm(tr.shape[0], generator=gen)
            for lo in range(0, tr.shape[0], batch):
                xb = tr[perm[lo:lo + batch]]
                opt.zero_grad()
                loss = -net.log_prob(xb).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                step += 1
            # one evaluation per epoch; the patience is counted in steps, as the epochs differ in length
            cur = val_nll()
            if np.isfinite(cur) and cur < best - 1e-6:
                best, best_step = cur, step
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        net.eval()
        self.net_, self.steps_, self.best_step_, self.best_val_ = net, int(step), int(best_step), float(best)
        return self

    def log_prob(self, X: np.ndarray) -> np.ndarray:
        """Log-density of every row of `X`."""
        if self.net_ is None:
            raise RuntimeError("the flow is not fitted")
        x = torch.as_tensor(np.atleast_2d(np.asarray(X, float)), dtype=torch.float64)
        with torch.no_grad():
            return self.net_.log_prob(x).numpy().astype(float)


# --------------------------------------------------------------------------- #
# The score, with the interface of the one-class scorers
# --------------------------------------------------------------------------- #

@dataclass
class FlowScorer:
    """The log-likelihood under a flow on the landmark features, as a one-class description.

    ``kind="gaussian"`` keeps the whitened features and skips the flow: the density is the
    Gaussian of the reduced space.  It is the null that the flow has to beat.  A reduced space of
    one coordinate cannot carry a coupling flow, and the Gaussian is used there.
    """
    kind: str = "ocflow"                  # "ocflow" or "gaussian"
    nu: float = 0.1
    dim: int = DIM
    landmarks: int = LANDMARKS
    layers: int = 6
    hidden: int = 64
    max_steps: int = 1500
    seed: int = 0
    threads: int = 1
    residual: bool = True                 # add the distance from the landmark span as a coordinate

    features_: Optional[FeatureMap] = None
    flow_: Optional[FieldFlow] = None
    offset_: float = 0.0

    is_linear = False
    label = "Density under a normalizing flow on the landmark features"
    why_not_linear = "it is a density in a reduced space, not a sum over the training molecules"

    def fit(self, K: np.ndarray) -> "FlowScorer":
        K = np.asarray(K, float)
        self.features_ = fit_features(K, self.dim, self.landmarks, self.seed, self.residual)
        R = self.features_.rows
        X = self.features_.transform(K[R], np.diag(K)[R])
        if self.kind == "ocflow" and X.shape[1] >= 2:
            self.flow_ = FieldFlow(layers=self.layers, hidden=self.hidden, max_steps=self.max_steps,
                                   seed=self.seed, threads=self.threads).fit(X)
        elif self.kind not in ("ocflow", "gaussian"):
            raise ValueError(f"unknown kind {self.kind!r}; use 'ocflow' or 'gaussian'")
        self.offset_ = 0.0
        inside = self.log_density_of_features(X)
        self.offset_ = -float(np.quantile(inside, np.clip(self.nu, 0.0, 0.99)))
        return self

    @property
    def dimension(self) -> int:
        """The number of axes of the reduced space the density lives in."""
        return self.features_.dim if self.features_ is not None else 0

    def log_density_of_features(self, X: np.ndarray) -> np.ndarray:
        if self.flow_ is not None:
            return self.flow_.log_prob(X)
        return gaussian_log_density(X)

    def log_density(self, K_test_train: np.ndarray,
                    k_test_self: Optional[np.ndarray] = None) -> np.ndarray:
        """Log-likelihood of new molecules from their kernel to the training molecules.

        `k_test_self` is the self-kernel of the new molecules, 1 for a normalised kernel.
        """
        if self.features_ is None:
            raise RuntimeError("the scorer is not fitted")
        return self.log_density_of_features(self.features_.transform(K_test_train, k_test_self))

    def decision(self, K_test_train: np.ndarray, k_test_self: Optional[np.ndarray] = None,
                 training: bool = False) -> np.ndarray:
        """Decision value of new molecules; at or above zero is inside the description.

        `training` is accepted for the interface of the other scorers and not used.
        """
        return self.log_density(K_test_train, k_test_self) + self.offset_
