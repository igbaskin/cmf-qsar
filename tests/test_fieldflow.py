"""A flow on the landmark features as the density of a series (plan item ND12)."""
import numpy as np
import pytest

from cmfqsar import fieldflow as F

needs_torch = pytest.mark.skipif(not F.available(), reason="PyTorch is not installed")


def _gauss_kernel(A, B, width=2.0):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-d2 / (2.0 * width ** 2))


def _blob(n=120, d=6, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d))


def _banana(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return np.stack([x, x ** 2 - 1.0 + 0.15 * rng.normal(size=n)], axis=1)


# ------------------------------------------------------------------ the features

def test_whitener_gives_the_pseudo_inverse():
    X = _blob(30, 4)
    K = X @ X.T                                    # rank 4 inside a 30 by 30 matrix
    W = F.whitener(K)
    assert W.shape[1] == 4
    assert np.allclose(W @ W.T, np.linalg.pinv(K, rcond=1e-10), atol=1e-8)


def test_nystrom_features_reproduce_a_kernel_of_low_rank():
    X = _blob(40, 3)
    K = X @ X.T
    Z = np.arange(0, 40, 4)
    W = F.whitener(K[np.ix_(Z, Z)])
    phi = K[:, Z] @ W
    assert np.allclose(phi @ phi.T, K, atol=1e-8)


def test_feature_map_is_centred_and_scaled_on_the_training_molecules():
    X = _blob(120, 6)
    K = _gauss_kernel(X, X)
    fm = F.fit_features(K, dim=5, landmarks=30)
    P = fm.transform(K[fm.rows], np.diag(K)[fm.rows])
    assert P.shape == (90, 6)                      # five axes and the distance from the span
    assert fm.dim == 6
    assert np.allclose(P.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(P.std(axis=0), 1.0, atol=1e-9)


def test_the_density_rows_are_the_training_molecules_that_are_not_landmarks():
    K = _gauss_kernel(_blob(50), _blob(50))
    fm = F.fit_features(K, landmarks=10)
    assert len(fm.landmarks) == 10 and len(fm.rows) == 40
    assert not set(fm.landmarks) & set(fm.rows)


def test_a_molecule_unlike_every_landmark_is_far_from_the_span():
    X = _blob(80, 4)
    fm = F.fit_features(_gauss_kernel(X, X, width=2.0), dim=3, landmarks=30)
    near = fm.transform(_gauss_kernel(X[:5], X, width=2.0))
    far = fm.transform(_gauss_kernel(X[:5] + 30.0, X, width=2.0))
    assert far[:, -1].min() > near[:, -1].max()
    far_plain = F.fit_features(_gauss_kernel(X, X, width=2.0), dim=3, landmarks=30,
                               residual=False)
    assert far_plain.dim == 3


def test_landmarks_are_at_most_half_of_the_training_molecules():
    K = _gauss_kernel(_blob(40), _blob(40))
    fm = F.fit_features(K, landmarks=500)
    assert len(fm.landmarks) == 20


def test_feature_map_refuses_a_set_that_is_too_small():
    with pytest.raises(ValueError):
        F.fit_features(np.eye(4))


def test_dim_is_cut_to_the_rank_of_the_features():
    X = _blob(60, 2)
    K = X @ X.T
    assert F.fit_features(K, dim=8, landmarks=20).dim == 3          # two axes and the residual


# ------------------------------------------------------------------ the flow

def test_gaussian_log_density_is_the_standard_normal():
    X = np.array([[0.0, 0.0], [1.0, 2.0]])
    ref = -0.5 * np.array([0.0, 5.0]) - np.log(2 * np.pi)
    assert np.allclose(F.gaussian_log_density(X), ref)


@needs_torch
def test_untrained_flow_is_the_gaussian():
    X = _banana(60, 0)
    flow = F.FieldFlow(max_steps=0).fit(X)
    assert not flow.learned
    assert np.allclose(flow.log_prob(X), F.gaussian_log_density(X), atol=1e-12)


@needs_torch
def test_flow_learns_a_curved_density_better_than_the_gaussian():
    train, test = _banana(800, 0), _banana(800, 1)
    flow = F.FieldFlow(layers=4, hidden=32, max_steps=1200, seed=0).fit(train)
    assert flow.learned
    gain = float(flow.log_prob(test).mean() - F.gaussian_log_density(test).mean())
    assert gain > 0.3


@needs_torch
def test_flow_density_integrates_to_one():
    flow = F.FieldFlow(layers=4, hidden=32, max_steps=800, seed=1).fit(_banana(800, 2))
    g = np.linspace(-9.0, 9.0, 241)
    P = np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1).reshape(-1, 2)
    mass = float(np.exp(flow.log_prob(P)).sum() * (g[1] - g[0]) ** 2)
    assert mass == pytest.approx(1.0, abs=0.03)


@needs_torch
def test_log_determinant_matches_the_jacobian_of_the_map():
    flow = F.FieldFlow(layers=3, hidden=16, max_steps=200, seed=3).fit(_banana(300, 4))
    net = flow.net_
    x = torch_tensor([[0.3, -0.4]])

    def f(v):
        z = v
        for b in net.blocks:
            z, _ = b(z)
        return z

    import torch
    J = torch.autograd.functional.jacobian(lambda v: f(v.unsqueeze(0)).squeeze(0), x[0])
    logdet = float(torch.linalg.slogdet(J)[1])
    z = x
    ld = 0.0
    for b in net.blocks:
        z, l = b(z)
        ld += float(l.detach())
    assert ld == pytest.approx(logdet, abs=1e-8)


def torch_tensor(a):
    import torch
    return torch.as_tensor(np.asarray(a, float), dtype=torch.float64)


@needs_torch
def test_same_seed_gives_the_same_flow():
    X = _banana(300, 5)
    a = F.FieldFlow(layers=3, hidden=16, max_steps=100, seed=7).fit(X).log_prob(X)
    b = F.FieldFlow(layers=3, hidden=16, max_steps=100, seed=7).fit(X).log_prob(X)
    assert np.allclose(a, b)


@needs_torch
def test_flow_needs_two_coordinates_and_six_points():
    with pytest.raises(ValueError):
        F.FieldFlow().fit(np.zeros((50, 1)))
    with pytest.raises(ValueError):
        F.FieldFlow().fit(np.zeros((4, 3)))


# ------------------------------------------------------------------ the score

def _series(seed=0, n=200):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, 5))
    base[:, 1] = 0.6 * base[:, 0] ** 2 + 0.3 * base[:, 1]
    return base


def test_gaussian_scorer_places_nu_of_the_training_molecules_outside():
    X = _series()
    K = _gauss_kernel(X, X, width=3.0)
    sc = F.FlowScorer(kind="gaussian", nu=0.1, dim=4, landmarks=40).fit(K)
    R = sc.features_.rows
    d = sc.decision(K[R], np.diag(K)[R])
    assert abs(float(np.mean(d < 0)) - 0.1) < 0.02
    assert not sc.is_linear
    assert sc.dimension == 5


def test_gaussian_scorer_ranks_a_far_molecule_below_the_series():
    X = _series()
    far = X[:5] + 12.0
    K = _gauss_kernel(X, X, width=3.0)
    sc = F.FlowScorer(kind="gaussian", dim=4, landmarks=40).fit(K)
    typical = sc.decision(_gauss_kernel(_series(seed=9, n=50), X, width=3.0))
    out = sc.decision(_gauss_kernel(far, X, width=3.0))
    assert out.max() < np.median(typical)


@needs_torch
def test_flow_scorer_has_the_interface_of_the_one_class_scorers():
    X = _series()
    K = _gauss_kernel(X, X, width=3.0)
    sc = F.FlowScorer(kind="ocflow", nu=0.1, dim=4, landmarks=40, layers=3, hidden=16,
                      max_steps=100).fit(K)
    Kt = _gauss_kernel(_series(seed=3, n=30), X, width=3.0)
    d = sc.decision(Kt, np.ones(30))
    assert d.shape == (30,)
    assert abs(float(np.mean(sc.decision(K[sc.features_.rows]) < 0)) - 0.1) < 0.03
    assert np.allclose(sc.decision(Kt, np.ones(30)), sc.decision(Kt))


@needs_torch
def test_flow_scorer_is_never_worse_than_the_gaussian_on_the_held_out_tenth():
    X = _series(n=300)
    K = _gauss_kernel(X, X, width=3.0)
    sc = F.FlowScorer(kind="ocflow", dim=4, landmarks=60, layers=3, hidden=16,
                      max_steps=150).fit(K)
    assert sc.flow_.best_val_ <= sc.flow_.gaussian_val_ + 1e-9


def test_flow_scorer_without_torch_says_what_is_missing(monkeypatch):
    monkeypatch.setattr(F, "torch", None)
    assert not F.available()
    K = _gauss_kernel(_series(), _series(), width=3.0)
    with pytest.raises(ImportError, match="PyTorch"):
        F.FlowScorer(kind="ocflow").fit(K)
    F.FlowScorer(kind="gaussian", dim=3, landmarks=30).fit(K)       # the null needs no flow


def test_unknown_kind_is_refused():
    K = _gauss_kernel(_series(), _series(), width=3.0)
    with pytest.raises(ValueError):
        F.FlowScorer(kind="nothing", dim=3, landmarks=30).fit(K)
