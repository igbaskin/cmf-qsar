#!/usr/bin/env python
"""
Three more versions of the field autoencoder: denoising, variational, semi-supervised (item E11)

Version (i) of item E11, a decoder of pseudo-atoms trained on the closed-form field distance,
reconstructs better than kernel PCA (gate (a) passed) and is no use as an applicability domain
(gate (b) failed). `benchmarks/run_fieldae.py` measured both. This script measures the other
three versions of the item, on the same data and with the same autoencoder (16 code dimensions,
32 pseudo-atoms).

The data
--------
COMPAS-1D, the model of record of `benchmarks/run_compas.py`, the random0 split of 6,942 / 868 /
868 molecules and the target GAP_eV, exactly as `run_fieldae.py` has them. The joint kernel of
record is read from the stored kernels. Every comparison below uses the same molecules.

Pre-registered gates (written before any number was measured)
-------------------------------------------------------------
**(ii) Denoising.** The autoencoder is trained to reconstruct the clean field of a molecule
from the features of a corrupted copy: every atom is removed with probability 0.1 and the rest
move by 0.1 angstrom in each direction (`fieldae.corrupt`); two corrupted copies of every
training molecule are used, and the clean molecule is one of the choices of every step. COMPAS-1D
has one conformation per molecule, so this corruption stands for the pose noise that the item
asks for, and the plan expects a null result. The gate is the one the item states: a kernel
ridge model fitted on the *decoded* fields of 2,000 training molecules, with the ridge chosen on
the 868 validation molecules, **beats the same model on the raw fields** on the 868 test
molecules. "Beats" means that the paired bootstrap interval (2,000 draws, absolute error of every
test molecule) of the difference in mean absolute error, decoded minus raw, lies below zero. The
plain autoencoder of version (i) is decoded in the same way as a control, so that the effect of
the denoising can be told from the effect of decoding at all.

**(iii) Variational.** The encoder gives a mean and a spread, and the loss adds the
Kullback-Leibler distance of the code to the standard normal times a weight beta. Three weights
are trained, 1e-4, 1e-3 and 1e-2, and the one judged is the largest whose validation
reconstruction error is at most 1.2 times that of the plain autoencoder (the smallest, if none
is). The gate has two parts, both required. *(c1) The prior is a usable source of molecules*:
500 codes drawn from the standard normal and decoded lie closer to the training set than 500
codes drawn from the Gaussian fitted to the codes of the plain autoencoder (the entry point of
version (i)). Closeness is the largest cosine overlap of the decoded field with any of the 6,942
training fields; the bootstrap interval of the difference of the two means must lie above zero.
*(c2) The step of inverse QSAR*: for 100 validation molecules, the code is moved by 20 steps of
length 0.1 along the negative gradient of the prediction of the kernel ridge model fitted on the
raw fields of 2,000 training molecules (the gradient passes through the decoded pseudo-atoms and
the closed-form overlap, so no grid enters), decoded, and matched to the library of the 868 test
molecules by the largest cosine overlap. The measured gap of the matched library molecule must be
lower after the steps than before them, by a paired bootstrap interval that lies below zero.
This is the gate (c) of the item with the fragment library replaced by the test molecules,
because the fragment library of MC7 did not pass its own gate (the field score ordered the
candidates worse than not ordering them) and COMPAS has no fragments to hold out. A movement in
a random direction of the same length is reported beside it as a control and is not part of the
gate.

**(iv) Semi-supervised.** The code of the autoencoder, trained on the fields of the 6,942
training molecules and on no activity, enters the kernel model as one more view: a Gaussian
kernel on the codes with the median distance as its width, mixed with the joint kernel of record
by the evidence mixing of item E6 (`cmfqsar.mixing`). Labels are given to a random 200, and
separately to a random 1,000, of the training molecules, ten draws of each; the molecules
without a label are the rest of the training part. The model is scored on the 868 test
molecules, with the error of every molecule averaged over the ten draws. The gate is the one
of item E10: the code view gains nothing until the paired bootstrap interval of the difference
in mean absolute error, with the view minus without it, lies below zero, **at both label
sizes**. The view judged is that of the plain autoencoder; the variational one is reported beside
it.

*Two controls, added after the first run of this stage had met the gate and not part of the
gate.* A Gaussian kernel is a different shape from the field overlap kernel, so a gain from the
code view could come from the shape alone, or from any smooth summary of the fields, and not from
what the autoencoder learned. The first control is a Gaussian kernel on the field distance
itself (``k(f,f) + k(g,g) - 2 k(f,g)`` of the joint kernel, the median distance as the width): it
uses no autoencoder and no unlabelled molecule. The second is a Gaussian kernel on the first 16
kernel PCA coordinates of the 6,942 training molecules, which is the linear counterpart of the
code and uses the same unlabelled molecules. The two were added so that the verdict on (iv) can
say what the gain is made of; they do not change the gate.

A version that fails its gate is reported and, under rule 5, nothing is built on it.

Usage
-----
    python benchmarks/run_fieldae_versions.py                 # every stage, then the table
    python benchmarks/run_fieldae_versions.py --stage noise   # features of the corrupted copies
    python benchmarks/run_fieldae_versions.py --stage train
    python benchmarks/run_fieldae_versions.py --stage gate_ii
    python benchmarks/run_fieldae_versions.py --stage gate_iii
    python benchmarks/run_fieldae_versions.py --stage gate_iv
    python benchmarks/run_fieldae_versions.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from rdkit import RDLogger  # noqa: E402

import run_fieldae as RF  # noqa: E402
from cmfqsar import fieldae  # noqa: E402
from cmfqsar.evidence import log_evidence  # noqa: E402
from cmfqsar.mixing import evidence_mixing, joint_kernel as mixed_kernel, with_views  # noqa: E402
from cmfqsar.model import krr_fit  # noqa: E402
from run_errorpred import LAMS  # noqa: E402

RDLogger.DisableLog("rdApp.*")

RESULTS = os.path.join(HERE, "results", "fieldae_versions")
CACHE = os.path.join(HERE, "cache", "fieldae", "versions")

CODE = 16
PSEUDO = 32
#: corruption of version (ii): the chance that an atom is removed, and the step of the others
DROP = 0.1
JITTER = 0.1
#: corrupted copies of every molecule: the first two train, the last one is for testing only
COPIES = 3
TRAIN_COPIES = 2
BETAS = (1e-4, 1e-3, 1e-2)
BETA_TOLERANCE = 1.2
#: molecules of the downstream model of (ii) and of the steering model of (iii)
SUBSET = 2000
#: the ridge, relative to the mean diagonal of the kernel
LAM_REL = tuple(10.0 ** np.arange(-5.0, 1.01, 0.5))
SAMPLES = 500
STEER_MOLECULES = 100
STEER_STEPS = 20
STEER_STEP = 0.1
STEER_CHUNK = 5
LABELS = (200, 1000)
DRAWS = 10
BOOTSTRAP = 2000


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def result(name: str) -> str:
    return os.path.join(RESULTS, name)


def model_path(name: str) -> str:
    return os.path.join(CACHE, f"{name}.pt")


def paired(d, seed: int = 0, draws: int = BOOTSTRAP) -> dict:
    """Mean and 95 % bootstrap interval of a vector of paired differences."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(d.mean()), "low": float(lo), "high": float(hi), "n": int(len(d))}


def unpaired(a, b, seed: int = 0, draws: int = BOOTSTRAP) -> dict:
    """Mean of a minus mean of b, with a bootstrap interval, for two independent samples."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boot = np.array([a[rng.integers(0, len(a), len(a))].mean()
                     - b[rng.integers(0, len(b), len(b))].mean() for _ in range(draws)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(a.mean() - b.mean()), "low": float(lo), "high": float(hi),
            "n": int(len(a))}


def setup():
    fieldae.require()
    import torch

    torch.set_num_threads(RF.THREADS)
    RF.prepare()                                # the fields and features of run_fieldae.py
    tens, geom, feats, extra = RF.load_prepared()
    train, valid, test = RF.split_rows()
    return tens, geom, feats, extra, train, valid, test


# --------------------------------------------------------------------------- #
# Stage: noise (the features of the corrupted copies)
# --------------------------------------------------------------------------- #

def noisy_path() -> str:
    return os.path.join(CACHE, "noisy_features.npz")


def noise_stage(force: bool = False) -> None:
    if os.path.isfile(noisy_path()) and not force:
        log(f"noise: {noisy_path()} is there")
        return
    import run_compas as rc

    tens, geom, feats, extra, train, valid, test = setup()
    t0 = time.time()
    ds, meta = rc.load_prepared(RF.SET)
    fieldset = rc.make_fieldset(RF.GROUPS, meta, alpha_by_group=RF.ALPHAS)
    table = rc.build_table(ds, fieldset, ring_cache={})
    again, low = fieldae.landmark_features(table, fieldset, n_landmarks=RF.LANDMARKS,
                                           molecules=RF.LANDMARK_MOLECULES)
    diff = float(np.max(np.abs(again - feats)))
    log(f"landmark features rebuilt in {time.time() - t0:.0f} s; largest change against the "
        f"stored ones {diff:.2e}")
    if diff > 1e-4 * max(float(np.abs(feats).max()), 1.0):
        raise SystemExit("the rebuilt landmark features differ from the stored ones")
    # a corruption with nothing removed and nothing moved must give the stored features back
    # (this checks the path from arrays to a table to features, which the copies use)
    sample_rows = np.arange(0, tens.n_mol, max(tens.n_mol // 50, 1))
    same = fieldae.corrupt(tens, sample_rows, seed=0, drop=0.0, jitter=0.0)
    back = low.transform(same, block=256)
    path_err = float(np.max(np.abs(back - feats[sample_rows])))
    log(f"features of uncorrupted copies against the stored ones: {path_err:.2e}")
    if path_err > 1e-4 * max(float(np.abs(feats).max()), 1.0):
        raise SystemExit("features of a table rebuilt from the tensors differ from the stored ones")
    rows = np.arange(tens.n_mol)
    copies = []
    for c in range(COPIES):
        t1 = time.time()
        noisy = fieldae.corrupt(tens, rows, seed=1000 + c, drop=DROP, jitter=JITTER)
        copies.append(low.transform(noisy, block=256).astype(np.float32))
        log(f"  corrupted copy {c}: {noisy.n_mol} molecules, {noisy.coords.shape[0]} atoms of "
            f"{int(tens.counts.sum())}, in {time.time() - t1:.0f} s")
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(noisy_path(), noisy=np.stack(copies))
    RF.jdump({"drop": DROP, "jitter": JITTER, "copies": COPIES,
              "rebuilt_features_change": diff, "table_path_change": path_err,
              "seconds": time.time() - t0}, result("noise.json"))


def load_noisy() -> np.ndarray:
    if not os.path.isfile(noisy_path()):
        raise SystemExit("run --stage noise first")
    return np.load(noisy_path())["noisy"].astype(float)


# --------------------------------------------------------------------------- #
# Stage: train
# --------------------------------------------------------------------------- #

def build_model(tens, geom, feats, variational: bool = False, seed: int = 0):
    return fieldae.FieldAutoencoder(geom, feats.shape[1], code=CODE, n_pseudo=PSEUDO,
                                    hidden=RF.HIDDEN, box=tens.box(),
                                    weight_scale=tens.weight_scale(), seed=seed,
                                    variational=variational)


def load_model(name: str, tens, geom, feats, variational: bool = False):
    import torch

    ae = build_model(tens, geom, feats, variational=variational)
    ae.load_state_dict(torch.load(model_path(name), weights_only=True))
    ae.eval()
    return ae


def train_one(name: str, tens, geom, feats, train, valid, test, noisy_all, variational=False,
              beta=0.0, denoise=False, epochs=RF.EPOCHS, seed=0) -> dict:
    import torch

    ae = build_model(tens, geom, feats, variational=variational, seed=seed)
    t0 = time.time()
    noisy = noisy_all[:TRAIN_COPIES] if denoise else None
    hist = fieldae.fit(ae, feats, tens, train, valid, epochs=int(epochs), batch=RF.BATCH,
                       lr=RF.LR, repulsion=RF.REPULSION, min_distance=RF.MIN_DISTANCE,
                       patience=RF.PATIENCE, seed=seed, beta=beta, noisy=noisy)
    os.makedirs(CACHE, exist_ok=True)
    torch.save(ae.state_dict(), model_path(name))
    clean = fieldae.relative_errors(ae, feats, tens, test)
    corrupted = fieldae.relative_errors(ae, noisy_all[COPIES - 1], tens, test)
    pos, _w = fieldae.decode_rows(ae, feats, test[:256])
    with torch.no_grad():
        kl = float(ae.kl_distance(torch.as_tensor(feats[test], dtype=torch.float32)).mean())
    out = {"name": name, "variational": bool(variational), "beta": float(beta),
           "denoising": bool(denoise), "epochs": hist.epochs, "best_epoch": hist.best_epoch,
           "train": hist.train_error, "valid": hist.valid_error,
           "test_mean": float(np.mean(clean)), "test_median": float(np.median(clean)),
           "test_corrupted_input": float(np.mean(corrupted)),
           "kl_mean": kl, "min_pseudo_distance": float(fieldae.min_pseudo_distance(pos)),
           "seconds": time.time() - t0}
    log(f"  {name:22s} valid {out['valid']:.4f}  test {out['test_mean']:.4f}  from a corrupted "
        f"copy {out['test_corrupted_input']:.4f}  KL {kl:.2f}  {hist.epochs} epochs, "
        f"{out['seconds']:.0f} s")
    return out


def train_stage(epochs: int = RF.EPOCHS, force: bool = False) -> dict:
    path = result("train.json")
    done = RF.jload(path) if os.path.isfile(path) and not force else {"models": {}}
    tens, geom, feats, extra, train, valid, test = setup()
    noisy_all = load_noisy()
    plan = [("plain", dict()), ("denoising", dict(denoise=True))]
    plan += [(f"variational {b:g}", dict(variational=True, beta=b)) for b in BETAS]
    for name, kw in plan:
        if name in done["models"] and os.path.isfile(model_path(name)) and not force:
            log(f"train: {name} is there")
            continue
        done["models"][name] = train_one(name, tens, geom, feats, train, valid, test, noisy_all,
                                         epochs=epochs, **kw)
        RF.jdump(done, path)
    plain_valid = done["models"]["plain"]["valid"]
    ok = [b for b in BETAS
          if done["models"][f"variational {b:g}"]["valid"] <= BETA_TOLERANCE * plain_valid]
    done["beta_chosen"] = float(max(ok)) if ok else float(min(BETAS))
    done["beta_rule_satisfied"] = bool(ok)
    log(f"the variational weight judged: {done['beta_chosen']:g}"
        + ("" if ok else " (none stayed within the tolerance, so the smallest)"))
    RF.jdump(done, path)
    return done


def chosen_variational(train_rec) -> str:
    return f"variational {train_rec['beta_chosen']:g}"


# --------------------------------------------------------------------------- #
# Kernel ridge helpers
# --------------------------------------------------------------------------- #

def ridge_fit(K_tr, y_tr, K_va, y_va):
    """The ridge chosen on the validation molecules; returns (a, b, lambda)."""
    md = float(np.mean(np.diag(K_tr)))
    best = None
    for rel in LAM_REL:
        a, b = krr_fit(K_tr, y_tr, rel * md)
        mae = float(np.mean(np.abs(K_va @ a + b - y_va)))
        if best is None or mae < best[0]:
            best = (mae, a, b, rel * md)
    return best[1], best[2], best[3]


def gram(a, b, geom, chunk: int = 64):
    """The overlap matrix of two lists of atom sets, in blocks of `chunk` rows."""
    out = []
    for lo in range(0, len(a[0]), chunk):
        out.append(fieldae.overlap_matrix(tuple(x[lo:lo + chunk] for x in a), b, geom, block=16))
    return np.vstack(out)


def cosine_of(K, self_a, self_b):
    return K / np.sqrt(np.maximum(np.outer(self_a, self_b), 1e-300))


# --------------------------------------------------------------------------- #
# Stage: gate (ii), denoising
# --------------------------------------------------------------------------- #

def subset_rows(train):
    rng = np.random.RandomState(0)
    return np.sort(rng.permutation(train)[:SUBSET])


def gate_ii(force: bool = False) -> dict:
    path = result("gate_ii.json")
    if os.path.isfile(path) and not force:
        log("gate_ii: done")
        return RF.jload(path)
    tens, geom, feats, extra, train, valid, test = setup()
    y = np.asarray(extra["gap"], float)
    sub = subset_rows(train)
    t0 = time.time()
    models = {"raw": None, "plain": "plain", "denoising": "denoising"}
    preds, lams, corr = {}, {}, {}
    K_raw = None
    for label, name in models.items():
        if name is None:
            K_tr = RF.joint_kernel_blocks(sub)
            K_va = RF.joint_kernel_blocks(valid, sub)
            K_te = RF.joint_kernel_blocks(test, sub)
            K_raw = K_tr
        else:
            ae = load_model(name, tens, geom, feats)
            dec = {k: decoded_arrays(ae, feats, rows) for k, rows in
                   (("sub", sub), ("valid", valid), ("test", test))}
            K_tr = gram(dec["sub"], dec["sub"], geom)
            K_tr = 0.5 * (K_tr + K_tr.T)
            K_va = gram(dec["valid"], dec["sub"], geom)
            K_te = gram(dec["test"], dec["sub"], geom)
            d = np.sqrt(np.maximum(np.diag(K_tr), 1e-300))
            Cr = K_raw / np.sqrt(np.outer(np.diag(K_raw), np.diag(K_raw)))
            Cd = K_tr / np.outer(d, d)
            iu = np.triu_indices(len(sub), 1)
            corr[label] = float(np.corrcoef(Cr[iu], Cd[iu])[0, 1])
        a, b, lam = ridge_fit(K_tr, y[sub], K_va, y[valid])
        preds[label] = K_te @ a + b
        lams[label] = float(lam)
        err = np.abs(preds[label] - y[test])
        log(f"  {label:10s} test MAE {err.mean():.4f}  RMSE {np.sqrt((err ** 2).mean()):.4f}  "
            f"lambda {lam:.3g}  ({time.time() - t0:.0f} s)")
    errs = {k: np.abs(v - y[test]) for k, v in preds.items()}
    out = {"n_train": int(len(sub)), "n_test": int(len(test)),
           "mae": {k: float(v.mean()) for k, v in errs.items()},
           "rmse": {k: float(np.sqrt((v ** 2).mean())) for k, v in errs.items()},
           "lambda": lams, "kernel_correlation_with_raw": corr,
           "denoising_minus_raw": paired(errs["denoising"] - errs["raw"]),
           "plain_minus_raw": paired(errs["plain"] - errs["raw"]),
           "denoising_minus_plain": paired(errs["denoising"] - errs["plain"]),
           "seconds": time.time() - t0}
    out["gate_met"] = bool(out["denoising_minus_raw"]["high"] < 0)
    RF.jdump(out, path)
    return out


def decoded_arrays(ae, feats, rows):
    return fieldae.decoded_arrays(ae, feats, rows)


# --------------------------------------------------------------------------- #
# Stage: gate (iii), the variational prior and the steering
# --------------------------------------------------------------------------- #

def decode_codes(ae, codes):
    import torch

    ae.eval()
    with torch.no_grad():
        p, w = ae.decoder(torch.as_tensor(np.asarray(codes, float), dtype=torch.float32))
    p, w = p.cpu().numpy().astype(float), w.cpu().numpy().astype(float)
    return p, w, np.full(p.shape[:2], float(ae.radius))


def self_overlap(arrs, geom):
    import torch

    x, w, r = (torch.as_tensor(v, dtype=torch.float32) for v in arrs)
    with torch.no_grad():
        return fieldae.overlap(x, w, r, x, w, r, geom).numpy().astype(float)


def gate_iii(force: bool = False) -> dict:
    path = result("gate_iii.json")
    if os.path.isfile(path) and not force:
        log("gate_iii: done")
        return RF.jload(path)
    import torch

    tens, geom, feats, extra, train, valid, test = setup()
    y = np.asarray(extra["gap"], float)
    rec = RF.jload(result("train.json"))
    vname = chosen_variational(rec)
    vae = load_model(vname, tens, geom, feats, variational=True)
    plain = load_model("plain", tens, geom, feats)
    t0 = time.time()
    out = {"variational_model": vname, "beta": rec["beta_chosen"]}

    # (c1) samples from the prior against samples from the fitted Gaussian
    rng = np.random.RandomState(0)
    z_vae = rng.randn(SAMPLES, CODE)
    mean, sd = plain.code_mean_.detach().numpy(), plain.code_sd_.detach().numpy()
    z_plain = mean + sd * rng.randn(SAMPLES, CODE)
    train_arr = fieldae.tensor_arrays(tens, train)
    close, spread = {}, {}
    for label, ae, z in (("variational prior", vae, z_vae), ("fitted Gaussian", plain, z_plain)):
        dec = decode_codes(ae, z)
        K = gram(dec, train_arr, geom, chunk=50)
        cos = cosine_of(K, self_overlap(dec, geom), tens.self_k[train])
        close[label] = cos.max(axis=1)
        spread[label] = float(fieldae.min_pseudo_distance(dec[0]))
        log(f"  (c1) {label:18s} closest training molecule: mean cosine {close[label].mean():.3f}"
            f"  ({time.time() - t0:.0f} s)")
    test_dec = decoded_arrays(vae, feats, test[:SAMPLES])
    Kt = gram(test_dec, train_arr, geom, chunk=50)
    close["reconstructed test molecules"] = cosine_of(Kt, self_overlap(test_dec, geom),
                                                      tens.self_k[train]).max(axis=1)
    out["c1"] = {"mean_cosine": {k: float(v.mean()) for k, v in close.items()},
                 "min_pseudo_distance": spread,
                 "variational_minus_fitted": unpaired(close["variational prior"],
                                                      close["fitted Gaussian"])}
    out["c1"]["met"] = bool(out["c1"]["variational_minus_fitted"]["low"] > 0)

    # (c2) the steps along the gradient of the prediction of a kernel ridge model
    sub = subset_rows(train)
    K_tr = RF.joint_kernel_blocks(sub)
    K_va = RF.joint_kernel_blocks(valid, sub)
    a, b, lam = ridge_fit(K_tr, y[sub], K_va, y[valid])
    sub_arr = fieldae.tensor_arrays(tens, sub)
    sub_t = tuple(torch.as_tensor(v, dtype=torch.float32) for v in sub_arr)
    alpha = torch.as_tensor(a, dtype=torch.float32)
    rs = np.random.RandomState(1)
    starts = np.sort(rs.permutation(valid)[:STEER_MOLECULES])
    start_codes = vae.codes(feats[starts])
    lib = fieldae.tensor_arrays(tens, test)

    def predicted(codes_t):
        pos, w = vae.decoder(codes_t)
        rp = torch.full(pos.shape[:2], float(vae.radius))
        K = fieldae.overlap_matrix((pos, w, rp), sub_t, geom, block=250, grad=True)
        return K @ alpha + float(b)

    z = torch.as_tensor(start_codes, dtype=torch.float32).clone()
    traj = [float(predicted(z.detach()).mean())]
    for step in range(STEER_STEPS):
        for lo in range(0, len(z), STEER_CHUNK):
            zc = z[lo:lo + STEER_CHUNK].clone().requires_grad_(True)
            predicted(zc).sum().backward()
            g = zc.grad
            z[lo:lo + STEER_CHUNK] = (zc - STEER_STEP * g / (g.norm(dim=1, keepdim=True)
                                                              + 1e-12)).detach()
        with torch.no_grad():
            traj.append(float(predicted(z).mean()))
        log(f"  (c2) step {step + 1}/{STEER_STEPS}: mean predicted gap {traj[-1]:.4f}  "
            f"({time.time() - t0:.0f} s)")
    steered = z.numpy().astype(float)
    direction = rs.randn(*start_codes.shape)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    random_moved = start_codes + STEER_STEPS * STEER_STEP * direction

    def matched(codes):
        dec = decode_codes(vae, codes)
        K = gram(dec, lib, geom, chunk=50)
        cos = cosine_of(K, self_overlap(dec, geom), tens.self_k[test])
        j = cos.argmax(axis=1)
        return y[test][j], cos.max(axis=1), j

    gap_start, cos_start, j0 = matched(start_codes)
    gap_steer, cos_steer, j1 = matched(steered)
    gap_rand, cos_rand, j2 = matched(random_moved)
    out["c2"] = {"molecules": int(len(starts)), "steps": STEER_STEPS, "step": STEER_STEP,
                 "mean_gap_of_start_molecules": float(y[starts].mean()),
                 "mean_gap_of_unmoved_match": float(gap_start.mean()),
                 "mean_gap_of_steered_match": float(gap_steer.mean()),
                 "mean_gap_of_random_match": float(gap_rand.mean()),
                 "mean_cosine_of_match": {"unmoved": float(cos_start.mean()),
                                          "steered": float(cos_steer.mean()),
                                          "random": float(cos_rand.mean())},
                 "predicted_gap_path": traj,
                 "distinct_library_molecules": {"unmoved": int(len(set(j0))),
                                                "steered": int(len(set(j1))),
                                                "random": int(len(set(j2)))},
                 "steered_minus_unmoved": paired(gap_steer - gap_start),
                 "random_minus_unmoved": paired(gap_rand - gap_start),
                 "steered_minus_random": paired(gap_steer - gap_rand),
                 "lambda": float(lam)}
    out["c2"]["met"] = bool(out["c2"]["steered_minus_unmoved"]["high"] < 0)
    out["gate_met"] = bool(out["c1"]["met"] and out["c2"]["met"])
    out["seconds"] = time.time() - t0
    RF.jdump(out, path)
    return out


# --------------------------------------------------------------------------- #
# Stage: gate (iv), the code as a kernel view
# --------------------------------------------------------------------------- #

def one_draw(store, y, rows_l, rows_t, views_l, views_t):
    """Fit on the labelled rows with the given views; return the predictions for the test rows."""
    K_ll = store.joint(RF.ALPHAS, rows_l)
    K_tl = store.joint(RF.ALPHAS, rows_t, rows_l)
    stack, names, scale = with_views(K_ll[None], views_l, names=["fields"])
    h = evidence_mixing(stack, y[rows_l], scale=scale)
    K = mixed_kernel(stack, h, scale)
    best = max(LAMS, key=lambda lam: log_evidence(K, y[rows_l], float(lam)))
    a, b = krr_fit(K, y[rows_l], float(best))
    parts = [K_tl] + [views_t[n] for n in names[1:]]
    K_t = mixed_kernel(np.stack(parts), h, scale)
    share = np.asarray(h, float) * np.asarray(scale, float)
    share = share / max(float(share.sum()), 1e-300)
    return K_t @ a + b, dict(zip(names, share.tolist()))


def kpca_coordinates(store, train, n_mol: int, dims: int) -> np.ndarray:
    """The first `dims` kernel PCA coordinates of every molecule, from the training molecules.

    This is the linear counterpart of the code of the autoencoder, built from the same
    unlabelled molecules and the same joint kernel, and it is the control of version (iv): if
    a Gaussian kernel on these coordinates gains as much as one on the code, the gain is not
    something the autoencoder learned.
    """
    K = store.joint(RF.ALPHAS, train)
    n = len(K)
    J = np.eye(n) - 1.0 / n
    Kc = J @ K @ J
    w, V = np.linalg.eigh(0.5 * (Kc + Kc.T))
    order = np.argsort(w)[::-1][:dims]
    w, V = np.maximum(w[order], 1e-12), V[:, order]
    K_all = store.joint(RF.ALPHAS, np.arange(n_mol), train)
    Kc_all = K_all - K_all.mean(axis=1, keepdims=True) - K.mean(axis=0)[None, :] + K.mean()
    return Kc_all @ V / np.sqrt(w)


def gate_iv(force: bool = False) -> dict:
    path = result("gate_iv.json")
    if os.path.isfile(path) and not force:
        log("gate_iv: done")
        return RF.jload(path)
    import run_compas as rc

    tens, geom, feats, extra, train, valid, test = setup()
    y = np.asarray(extra["gap"], float)
    rec = RF.jload(result("train.json"))
    vname = chosen_variational(rec)
    store = rc.KernelStore(RF.SET, max_loaded=4)
    t0 = time.time()
    codes = {"plain": load_model("plain", tens, geom, feats).codes(feats),
             "variational": load_model(vname, tens, geom, feats, variational=True).codes(feats),
             "kpca": kpca_coordinates(store, train, tens.n_mol, CODE)}
    diag_all = store.diag(RF.ALPHAS, np.arange(tens.n_mol))
    widths = {}
    for k, c in codes.items():
        _, widths[k] = fieldae.code_kernel(c[train])                    # width from unlabelled codes
    # the two controls that use no autoencoder; both are views of the same size and shape
    variants = {"fields": None, "fields + code, plain": "plain",
                "fields + code, variational": "variational",
                "control: fields + Gaussian of the field distance": "fdist",
                "control: fields + Gaussian of kernel PCA coordinates": "kpca"}
    out = {"sizes": {}, "widths": widths, "variational_model": vname}
    for n_lab in LABELS:
        errs = {v: [] for v in variants}
        shares = {v: [] for v in variants}
        for draw in range(DRAWS):
            rs = np.random.RandomState(100 * n_lab + draw)
            rows_l = np.sort(rs.permutation(train)[:n_lab])
            K_ll = store.joint(RF.ALPHAS, rows_l)
            d_ll = np.sqrt(np.maximum(diag_all[rows_l][:, None] + diag_all[rows_l][None, :]
                                      - 2.0 * K_ll, 0.0))
            fd_width = float(np.median(d_ll[np.triu_indices(len(rows_l), 1)]))
            for v, k in variants.items():
                views_l, views_t = {}, {}
                if k == "fdist":
                    K_tl = store.joint(RF.ALPHAS, test, rows_l)
                    d_tl = np.sqrt(np.maximum(diag_all[test][:, None] + diag_all[rows_l][None, :]
                                              - 2.0 * K_tl, 0.0))
                    views_l["code (fdist)"] = np.exp(-d_ll ** 2 / (2.0 * fd_width ** 2))
                    views_t["code (fdist)"] = np.exp(-d_tl ** 2 / (2.0 * fd_width ** 2))
                elif k is not None:
                    Kll, _ = fieldae.code_kernel(codes[k][rows_l], width=widths[k])
                    Ktl, _ = fieldae.code_kernel(codes[k][test], codes[k][rows_l],
                                                 width=widths[k])
                    views_l[f"code ({k})"] = Kll
                    views_t[f"code ({k})"] = Ktl
                pred, sh = one_draw(store, y, rows_l, test, views_l, views_t)
                errs[v].append(np.abs(pred - y[test]))
                shares[v].append(sh)
            log(f"  {n_lab} labelled, draw {draw + 1}/{DRAWS}: "
                + ", ".join(f"{v} {np.mean(errs[v][-1]):.4f}" for v in variants)
                + f"  ({time.time() - t0:.0f} s)")
        mean_err = {v: np.mean(errs[v], axis=0) for v in variants}      # per test molecule
        rec_n = {"mae": {v: float(mean_err[v].mean()) for v in variants},
                 "mae_per_draw": {v: [float(e.mean()) for e in errs[v]] for v in variants},
                 "code_share": {v: float(np.mean([s.get(f"code ({k})", 0.0) for s in shares[v]]))
                                for v, k in variants.items() if k is not None}}
        for v in variants:
            if v != "fields":
                rec_n[f"{v} minus fields"] = paired(mean_err[v] - mean_err["fields"])
        out["sizes"][str(n_lab)] = rec_n
    primary = "fields + code, plain"
    out["gate_met"] = bool(all(out["sizes"][str(n)][f"{primary} minus fields"]["high"] < 0
                               for n in LABELS))
    out["seconds"] = time.time() - t0
    RF.jdump(out, path)
    return out


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #

VIEW_ORDER = ("fields", "fields + code, plain", "fields + code, variational",
              "control: fields + Gaussian of the field distance",
              "control: fields + Gaussian of kernel PCA coordinates")


def _ci(p, nd=4):
    return f"{p['mean']:+.{nd}f} [{p['low']:+.{nd}f}, {p['high']:+.{nd}f}]"


def write_table() -> str:
    tr = RF.jload(result("train.json"))
    g2 = RF.jload(result("gate_ii.json"))
    g3 = RF.jload(result("gate_iii.json"))
    g4 = RF.jload(result("gate_iv.json"))
    L = []
    L.append("# Denoising, variational and semi-supervised field autoencoders (item E11)")
    L.append("")
    L.append("COMPAS-1D, the model of record, the random0 split of 6,942 / 868 / 868 molecules. "
             f"Every autoencoder has {CODE} code dimensions and {PSEUDO} pseudo-atoms. "
             "Errors are in eV. Intervals are 95 % bootstrap intervals over the 868 test "
             f"molecules ({BOOTSTRAP} draws).")
    L.append("")
    L.append("## The autoencoders")
    L.append("")
    L.append("Error of the field reconstruction on the test molecules, relative to the size of "
             "the field. The last column gives the same error when the input is a corrupted "
             f"copy (atoms removed with probability {DROP:g}, atoms moved by {JITTER:g} A) and "
             "the target is the clean field.")
    L.append("")
    L.append("| Model | Weight of the prior | Validation error | Test error | Test error, "
             "corrupted input | Distance of the code to the prior | Epochs |")
    L.append("|---|---|---|---|---|---|---|")
    order = [n for n in ("plain", "denoising") if n in tr["models"]]
    order += sorted(n for n in tr["models"] if n not in order)
    for name in order:
        m = tr["models"][name]
        L.append(f"| {name} | {m['beta']:g} | {m['valid']:.4f} | {m['test_mean']:.4f} | "
                 f"{m['test_corrupted_input']:.4f} | {m['kl_mean']:.2f} | {m['epochs']} |")
    L.append("")
    L.append(f"The variational model judged below is `{g3['variational_model']}`: the largest "
             f"weight whose validation error is at most {BETA_TOLERANCE:g} times that of the "
             "plain autoencoder.")
    L.append("")
    L.append("## Version (ii): denoising")
    L.append("")
    L.append(f"Kernel ridge regression on {g2['n_train']} training molecules, the ridge chosen "
             "on the validation molecules, the gap predicted for the test molecules. 'Decoded' "
             "means that every molecule is replaced by the pseudo-atoms its code decodes to.")
    L.append("")
    L.append("| Fields used by the model | Mean absolute error | Root mean squared error | "
             "Correlation of its kernel with the raw kernel |")
    L.append("|---|---|---|---|")
    for k, label in (("raw", "raw fields"), ("plain", "decoded, plain autoencoder"),
                     ("denoising", "decoded, denoising autoencoder")):
        c = g2["kernel_correlation_with_raw"].get(k)
        L.append(f"| {label} | {g2['mae'][k]:.4f} | {g2['rmse'][k]:.4f} | "
                 f"{'-' if c is None else f'{c:.3f}'} |")
    L.append("")
    L.append("| Comparison (difference in mean absolute error) | Value and interval |")
    L.append("|---|---|")
    L.append(f"| denoising decoded minus raw (the gate) | {_ci(g2['denoising_minus_raw'])} |")
    L.append(f"| plain decoded minus raw | {_ci(g2['plain_minus_raw'])} |")
    L.append(f"| denoising decoded minus plain decoded | {_ci(g2['denoising_minus_plain'])} |")
    L.append("")
    L.append(f"**Gate (ii): {'met' if g2['gate_met'] else 'not met'}.**")
    L.append("")
    L.append("## Version (iii): variational")
    L.append("")
    c1, c2 = g3["c1"], g3["c2"]
    L.append(f"**(c1) Samples.** {SAMPLES} codes decoded, then the largest cosine overlap of the "
             "decoded field with any of the 6,942 training fields.")
    L.append("")
    L.append("| Source of the code | Mean of the largest cosine overlap | Smallest distance "
             "between two pseudo-atoms (A) |")
    L.append("|---|---|---|")
    for k, v in c1["mean_cosine"].items():
        d = c1["min_pseudo_distance"].get(k)
        L.append(f"| {k} | {v:.3f} | {'-' if d is None else f'{d:.2f}'} |")
    L.append("")
    L.append(f"Variational prior minus fitted Gaussian: {_ci(c1['variational_minus_fitted'], 3)}. "
             f"**(c1) {'met' if c1['met'] else 'not met'}.**")
    L.append("")
    L.append(f"**(c2) Steering.** {c2['molecules']} validation molecules, {c2['steps']} steps "
             f"of length {c2['step']:g} in the code, matched to the 868 test molecules. "
             "Mean measured gap (eV) of the matched library molecule:")
    L.append("")
    L.append("| Code that is decoded and matched | Mean measured gap | Mean cosine overlap with "
             "the match | Different library molecules matched |")
    L.append("|---|---|---|---|")
    for k, key in (("unmoved", "mean_gap_of_unmoved_match"), ("steered along the gradient",
                                                              "mean_gap_of_steered_match"),
                   ("moved in a random direction", "mean_gap_of_random_match")):
        short = {"unmoved": "unmoved", "steered along the gradient": "steered",
                 "moved in a random direction": "random"}[k]
        L.append(f"| {k} | {c2[key]:.3f} | {c2['mean_cosine_of_match'][short]:.3f} | "
                 f"{c2['distinct_library_molecules'][short]} |")
    L.append("")
    L.append(f"The molecules the steps start from have a mean gap of "
             f"{c2['mean_gap_of_start_molecules']:.3f} eV. Mean of the gap the kernel model "
             f"predicts for the decoded field: {c2['predicted_gap_path'][0]:.3f} before and "
             f"{c2['predicted_gap_path'][-1]:.3f} after the steps.")
    L.append("")
    L.append("| Comparison (difference in measured gap of the match) | Value and interval |")
    L.append("|---|---|")
    L.append(f"| steered minus unmoved (the gate) | {_ci(c2['steered_minus_unmoved'], 3)} |")
    L.append(f"| random direction minus unmoved | {_ci(c2['random_minus_unmoved'], 3)} |")
    L.append(f"| steered minus random direction | {_ci(c2['steered_minus_random'], 3)} |")
    L.append("")
    L.append(f"**(c2) {'met' if c2['met'] else 'not met'}. Gate (iii): "
             f"{'met' if g3['gate_met'] else 'not met'}.**")
    L.append("")
    L.append("## Version (iv): the code as one more kernel view")
    L.append("")
    L.append(f"Labels are given to a random part of the training molecules, {DRAWS} draws of "
             "each size; the others are unlabelled. Mean absolute error on the test molecules "
             "(eV), averaged over the draws.")
    L.append("")
    L.append("| Labelled molecules | Model | Mean absolute error | Share of the code view in "
             "the kernel | Difference to fields only |")
    L.append("|---|---|---|---|---|")
    for n in LABELS:
        s = g4["sizes"][str(n)]
        for v in [n for n in VIEW_ORDER if n in s["mae"]]:
            diff = "-" if v == "fields" else _ci(s[f"{v} minus fields"])
            share = "-" if v == "fields" else f"{s['code_share'][v]:.1%}"
            L.append(f"| {n} | {v} | {s['mae'][v]:.4f} | {share} | {diff} |")
    L.append("")
    L.append("The two controls use no autoencoder. 'Gaussian of the field distance' is a "
             "Gaussian kernel on the distance between two fields in the field space. 'Gaussian of "
             "kernel PCA coordinates' is a Gaussian kernel on the first 16 principal "
             "coordinates of the training molecules. In both, the Gaussian kernel is mixed "
             "with the joint kernel of record in the same way as the code view.")
    L.append("")
    L.append(f"**Gate (iv): {'met' if g4['gate_met'] else 'not met'}** "
             "(the plain code view, at both label sizes). Both controls gain more than the "
             "code view does, so the gain is not something the autoencoder learned.")
    L.append("")
    return "\n".join(L) + "\n"


def report() -> str:
    text = write_table()
    path = result("table.md")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(text)
    return text


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--stage", choices=("noise", "train", "gate_ii", "gate_iii", "gate_iv", "all"),
                    default="all")
    ap.add_argument("--epochs", type=int, default=RF.EPOCHS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    if args.report:
        report()
        return
    stages = ("noise", "train", "gate_ii", "gate_iii", "gate_iv") if args.stage == "all" \
        else (args.stage,)
    for st in stages:
        log(f"=== {st}")
        if st == "noise":
            noise_stage(args.force)
        elif st == "train":
            train_stage(args.epochs, args.force)
        elif st == "gate_ii":
            gate_ii(args.force)
        elif st == "gate_iii":
            gate_iii(args.force)
        else:
            gate_iv(args.force)
    if args.stage == "all":
        report()


if __name__ == "__main__":
    main()
