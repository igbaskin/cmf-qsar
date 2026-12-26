#!/usr/bin/env python
"""
Write ``website/static/demo-data.js``: the steroid model that the web site evaluates in the browser.

The file holds everything a prediction needs: the atoms of the 31 steroids of
``examples/steroids_cbg.sdf`` in the frame of their mean plane, the weight of every atom in the five
fields, and, for each attenuation factor, one coefficient per training molecule and field.  The
script ``website/static/demo.js`` then computes the maps and the predictions from these numbers
with the closed-form overlap integrals, so the page shows the method itself and not a recording.

Before the file is written, the same arithmetic is done here from the rounded numbers and compared
with ``CMFModel.predict``.  The script stops if any prediction differs by more than 0.01.

Usage:  python docs/make_website_data.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)        # make_figures, for the frame of the steroid series

ALPHAS = [0.3, 0.5, 1.0, 2.0, 3.0]
LAMBDAS = [1e-3, 1e-2, 0.1, 1.0, 10.0]


def overlap(ca, wa, ba, cb, wb, bb):
    """The overlap integral of two sums of Gaussians, split over the atoms of the first one."""
    d2 = ((ca[:, None] - cb[None]) ** 2).sum(-1)
    s = ba[:, None] + bb[None]
    return wa * ((2 * np.pi / s) ** 1.5 * np.exp(-ba[:, None] * bb[None] / (2 * s) * d2) @ wb)


def main():
    from cmfqsar import CMFModel, FieldSet, build_fields, load_dataset
    from cmfqsar.fields import AtomTable
    from cmfqsar.model import grid_search
    from make_figures import plane_of

    ds = load_dataset(os.path.join(ROOT, "examples", "steroids_cbg.sdf"))
    train_idx = list(ds.train_indices)
    y = ds.activity[train_idx]
    frame, out_mols, models, checks = None, None, [], []
    for alpha in ALPHAS:
        fs = FieldSet.create(alpha=alpha)
        mf = [build_fields(m, fs, n) for m, n in zip(ds.mols, ds.names)]
        table = AtomTable.from_molecules([mf[i] for i in train_idx])
        model = CMFModel(fieldset=fs, method="krr", normalize=True)
        grid_search(table, y, model, alphas=[alpha], lams=LAMBDAS)
        model.fit(table, y, cv_folds=10)
        if frame is None:
            frame = plane_of([mf[i] for i in train_idx])
            origin, axes = frame[0], np.array(frame[1:])
            out_mols = []
            for i, m in enumerate(mf):
                one = AtomTable.from_molecules([m])
                out_mols.append({
                    "name": str(ds.names[i]), "obs": round(float(ds.activity[i]), 3),
                    "train": i in train_idx, "el": list(m.symbols),
                    "xyz": np.round((one.coords - origin) @ axes.T, 3).tolist(),
                    "w": np.round(one.weights, 4).tolist(),
                    "r": np.round(one.radii, 3).tolist(),
                    "bonds": [[int(a), int(b)] for a, b in m.bonds]})
        # one factor per training molecule and field: dual coefficient, normalisation, scale, h
        factors = []
        for f, spec in enumerate(model.fieldset.specs):
            _, coeffs, _ = model.cofield_coefficients(f)
            scale = model.scale[f] if getattr(model, "scale", None) is not None else 1.0
            row = []
            for k in range(len(train_idx)):
                part = table.slice(k)
                w = table.weights[part, f]
                j = int(np.argmax(np.abs(w)))
                row.append(float(coeffs[part][j] / w[j] * scale * spec.h) if w[j] else 0.0)
            factors.append([float(f"{v:.6g}") for v in row])
        entry = {"alpha": alpha, "lam": float(model.params["lam"]),
                 "q2": round(float(model.stats.q2), 3), "factors": factors}
        # the bias: the part of the prediction that is not an overlap
        steric = [s.kind == "steric" for s in fs.specs]
        raw = np.array([predict(out_mols, train_idx, entry, i, steric) for i in range(len(mf))])
        yp = model.predict(AtomTable.from_molecules(mf))
        entry["bias"] = round(float(np.mean(yp - raw)), 5)
        worst = float(np.abs(raw + entry["bias"] - yp).max())
        checks.append(worst)
        print(f"alpha {alpha:g}: lambda {entry['lam']:g}, q2 {entry['q2']}, "
              f"largest difference from CMFModel.predict {worst:.2g}")
        models.append(entry)
    if max(checks) > 0.01:
        sys.exit("the arithmetic of the page does not reproduce CMFModel.predict")
    data = {"fields": [{"name": s.name, "label": s.label, "steric": s.kind == "steric"}
                       for s in fs.specs],
            "molecules": out_mols, "models": models}
    path = os.path.join(ROOT, "website", "static", "demo-data.js")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("// Written by docs/make_website_data.py; do not edit by hand.\n")
        fh.write("window.CMF_DEMO=" + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"{path}: {os.path.getsize(path) / 1024:.0f} kB")


def predict(mols, train_idx, entry, i, steric):
    x, total = mols[i], 0.0
    cx, rx = np.array(x["xyz"]), np.array(x["r"])
    for f, is_steric in enumerate(steric):
        wx = np.array(x["w"])[:, f]
        bx = entry["alpha"] / rx ** 2 if is_steric else np.full(len(rx), entry["alpha"])
        norm = overlap(cx, wx, bx, cx, wx, bx).sum()
        if norm <= 0:
            continue
        for k, j in enumerate(train_idx):
            t = mols[j]
            rt = np.array(t["r"])
            bt = entry["alpha"] / rt ** 2 if is_steric else np.full(len(rt), entry["alpha"])
            total += entry["factors"][f][k] * overlap(
                cx, wx, bx, np.array(t["xyz"]), np.array(t["w"])[:, f], bt).sum() / np.sqrt(norm)
    return total


if __name__ == "__main__":
    main()
