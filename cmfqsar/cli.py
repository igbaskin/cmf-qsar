#!/usr/bin/env python
"""
Command-line interface for building CMF 3D-QSAR models (no GUI needed).

Installed, it is the ``cmf`` command (``pyproject.toml``); from a checkout, ``python cmf_cli.py``
runs the same ``main``.

Examples
--------
  python cmf_cli.py build examples/benzamides_synthetic.sdf --activity pActivity \
        --alphas 0.3,0.5,0.8,1.2,2 --lams 1e-3,1e-2,0.1,1,10 --test-fraction 0.25 --save model.cmf

  # literature data set with MOL2 charges, a separate activity table carrying the published
  # train/test split (set column 1/2) and the protocol of the 2013 paper
  python cmf_cli.py build ace-all.mol2 --activity-file ace-data.txt --charges file --param tripos \
        --raw-scale --cv-no-shuffle --lam-search brent --alphas 0.01,0.05,0.1,0.25,0.5,0.75,1,2,3,5,10 \
        --lams 0.01,20 --nested --nested-on all

  python cmf_cli.py predict model.cmf new_molecules.sdf --out predictions.csv
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from cmfqsar.dataio import load_dataset, save_model, load_model, write_predictions_csv
from cmfqsar.fields import AtomTable, FieldSet, build_fields, cif_types_in
from cmfqsar.chemotypes import BASELINE_ALPHA
from cmfqsar.ranking import make_pairs
from cmfqsar.model import (CMFModel, cv_predict, grid_search, nested_cv,
                           r2_score, rmse, screening_scores)


def _split_fields(text):
    """Split a --fields list into the built-in fields and the per-atom property fields.

    "prop:NAME" asks for a field whose atomic weights are read from a property called NAME that
    the structure file carries, one number per atom: quantum charges, a Fukui index, a local
    softness, anything of that shape.
    """
    physchem, props = [], []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        (props if item.startswith("prop:") else physchem).append(
            item[5:] if item.startswith("prop:") else item)
    return physchem, props


def _floats(s):
    return [float(x) for x in s.split(",") if x.strip()]


def _ints(s):
    return [int(x) for x in (s or "").split(",") if x.strip()]


def _block_weights(text):
    """--block-weights: None, 'balanced', 'align', 'alignf', or 'KIND=W,KIND=W' with a kind a
    group name ('physchem', 'indicator', or a group of --block-groups) or two joined by '*'."""
    if text is None or not str(text).strip():
        return None
    text = str(text).strip()
    if text in ("balanced", "align", "alignf"):
        return text
    out = {}
    for item in text.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise SystemExit(f"--block-weights: expected KIND=W, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = float(v)
    return out


def _block_groups(text, fieldset):
    """--block-groups 'GROUP=field,field;GROUP=cif:*': field name -> group, patterns allowed;
    fields not named keep the default grouping (indicator fields against the rest)."""
    if text is None or not str(text).strip():
        return None
    import fnmatch
    names = [sp.name for sp in fieldset.specs]
    out = {}
    for part in str(text).split(";"):
        if not part.strip():
            continue
        if "=" not in part:
            raise SystemExit(f"--block-groups: expected GROUP=field,field, got {part!r}")
        group, pats = part.split("=", 1)
        for pat in pats.split(","):
            pat = pat.strip()
            hits = [n for n in names if fnmatch.fnmatchcase(n, pat)]
            if not hits:
                raise SystemExit(f"--block-groups: no field matches {pat!r} (fields: "
                                 f"{', '.join(names)})")
            for n in hits:
                out[n] = group.strip()
    return out


def _print_block_weights(model):
    rows = model.block_weight_report()
    if not rows:
        return
    print("Block weights (mixing coefficients of the channel blocks, by kind of block):")
    for r in rows:
        print(f"  {r['kind']:28s} {r['n_blocks']:5d} blocks  weight {r['mean']:.3f} "
              f"[{r['min']:.3f}, {r['max']:.3f}]  share of the kernel {r['share']:.2f}")


def _load_dataset(args):
    ds = load_dataset(args.dataset, activity_prop=args.activity, activity_file=args.activity_file,
                      ensemble_by=(args.ensemble_by or None),
                      member_weight=(getattr(args, "member_weight", None) or None))
    if args.decoys:
        dec = load_dataset(args.decoys, activity_prop=args.activity, subset="decoy")
        dec.subset = np.array(["decoy"] * len(dec), dtype=object)
        ds.append(dec, subset="decoy")
        print(f"  {len(dec)} background molecules (decoys) loaded from {args.decoys}")
    if getattr(args, "unlabelled", None):
        unl = load_dataset(args.unlabelled, activity_prop=args.activity, subset="unlabelled")
        unl.subset = np.array(["unlabelled"] * len(unl), dtype=object)
        unl.activity = np.full(len(unl), np.nan)     # whatever the file carries is not used
        ds.append(unl, subset="unlabelled")
        print(f"  {len(unl)} molecules without activities loaded from {args.unlabelled}")
    if args.test_file:
        te = load_dataset(args.test_file, activity_prop=args.activity or (None if args.activity_file else ds.activity_prop),
                          activity_file=args.activity_file, subset="test")
        te.subset = np.array(["test"] * len(te), dtype=object)
        ds.append(te, subset="test")
    return ds


def _report_validation(args, model, ds, mf, tr, te, target):
    """y-randomisation, the applicability domain and bootstrap intervals, when asked for.

    All three work on kernels the fit has already computed, so nothing here rebuilds a field.
    The results are printed and stored in ``model.stats.extra`` so that --json carries them.
    """
    from cmfqsar.validation import bootstrap_ci, bootstrap_refit, domain, scramble_kernel
    st = model.stats
    y = np.asarray(target, float)
    K = None
    if args.y_scramble or args.bootstrap_refit:
        K = model.joint_kernel(model.K_fields_train) if model.uses_fields else \
            model.training_kernel(model.train)
    if args.y_scramble:
        print()
        print(f"y-randomisation: {args.y_scramble} shuffles of the activities ...")
        if args.y_scramble_select:
            # the strict form: every shuffle gets the whole search, so the test covers the
            # selection and not only the fit. The kernels do not depend on the activities, so
            # they are built once here and reused by every shuffle.
            from cmfqsar.validation import scramble_selection
            train = model.train
            # the loop below goes through the alpha grid, which moves the field set off the alpha the
            # search chose; remember it and put it back afterwards, or everything downstream
            # (the domain, the saved model, the predictions) would use the last grid point
            chosen_alphas = [s.alpha for s in model.fieldset.specs]
            grids, alphas = [], _floats(args.alphas)
            for a in (alphas or [None]):
                if a is not None:
                    model.fieldset.set_alpha(a)
                grids.append(model.training_kernel(train))
            if model.method == "kpls":
                params = [{"components": c} for c in _ints(args.pls_components)] or [dict(model.params)]
                knob_name = "component counts"
            else:
                params = [{"lam": float(l)} for l in _floats(args.lams)] or [dict(model.params)]
                knob_name = "lambdas"
            print(f"  the search is repeated inside every shuffle: {len(grids)} alphas x "
                  f"{len(params)} {knob_name}")
            res = scramble_selection(grids, y[tr], method=model.method, param_grid=params,
                                     folds=args.folds, cv_seed=args.seed,
                                     runs=int(args.y_scramble), seed=args.seed)
            for spec, a in zip(model.fieldset.specs, chosen_alphas):
                spec.alpha = float(a)
            model.training_kernel(train)        # back on the kernel the search chose
        else:
            res = scramble_kernel(K, y[tr], method=model.method, params=model.params,
                                  folds=args.folds, cv_seed=args.seed,
                                  runs=int(args.y_scramble), seed=args.seed)
        print("  " + res.describe())
        note = res.caution()
        if note:
            print("  " + note)
        st.extra["scramble"] = {"statistic": res.statistic, "observed": res.observed,
                                "mean": res.mean, "sd": res.sd, "max": float(max(res.scrambled))
                                if len(res.scrambled) else float("nan"),
                                "z": res.z_score, "p": res.p_value, "runs": res.runs,
                                "values": [float(v) for v in res.scrambled]}
    if args.bootstrap:
        print()
        rows = []
        if "y_cv" in st.extra:
            rows.append(("q2 (cross-validation)", y[tr], np.asarray(st.extra["y_cv"], float), None))
        if te and "y_test_pred" in st.extra:
            rows.append(("R2pred (test set, deviations from the training mean)", y[te], np.asarray(st.extra["y_test_pred"], float),
                         float(np.mean(y[tr]))))
        for label, obs, pred, ref in rows:
            b = bootstrap_ci(obs, pred, statistic=label, runs=int(args.bootstrap),
                             seed=args.seed, y_ref_mean=ref)
            print("  " + b.describe())
            st.extra.setdefault("bootstrap", {})[label] = {"value": b.value, "lo": b.lo,
                                                           "hi": b.hi, "runs": b.runs}
        if args.bootstrap_refit:
            b = bootstrap_refit(K, y[tr], method=model.method, params=model.params,
                                runs=int(args.bootstrap_refit), seed=args.seed)
            print("  " + b.describe())
            st.extra.setdefault("bootstrap", {})["q2_oob"] = {"value": b.value, "lo": b.lo,
                                                              "hi": b.hi, "runs": b.runs}
    if args.domain and model.uses_fields:
        print()
        scored = [i for i in range(len(ds)) if i not in set(tr)]
        if not scored:
            scored = list(tr)
            where = "the training molecules themselves (no test set)"
        else:
            where = f"{len(scored)} molecules outside the training set"
        table = AtomTable.from_molecules([mf[i] for i in scored])
        K_xt = model.test_kernel(table)
        dom = domain(K_xt, model.joint_self(table), model.training_kernel(model.train),
                     k=args.domain_k, quantile=args.domain_quantile)
        print(f"Applicability domain, {where}:")
        print("  " + dom.describe())
        outside = [(ds.names[i], float(s)) for i, s in zip(scored, dom.mean_top)
                   if s < dom.threshold]
        for name, s in sorted(outside, key=lambda kv: kv[1])[:10]:
            print(f"    outside: {name[:40]:40s} similarity {s:.3f}")
        st.extra["domain"] = {"threshold": dom.threshold, "k": dom.k,
                              "names": [ds.names[i] for i in scored],
                              "similarity": [float(v) for v in dom.mean_top],
                              "nearest": [float(v) for v in dom.similarity],
                              "distance": [float(v) for v in dom.distance],
                              "inside": [bool(v) for v in dom.inside]}


#: the most feature columns a Fourier map may have: the fit holds a square matrix of this size,
#: 2 GB at 16 000 columns
FOURIER_MAX_COLUMNS = 16_000


def _fourier_for(spec, train, fieldset, seed, scale=None, normalize=True):
    """(random Fourier features, a sentence describing them) for fourier:N or lattice:TOL, or
    None for any other kind of landmarks."""
    from cmfqsar import rff

    kind, _, size = str(spec).partition(":")
    if kind == "fourier":
        n = int(size or 512)
        if n < 1:
            raise SystemExit(f"fourier:N needs at least one frequency, not {spec!r}")
        ff = rff.build(fieldset, train, n, "qmc", seed=seed, scale=scale, normalize=normalize)
        how = f"random Fourier features, {n} Sobol frequencies per field"
    elif kind == "lattice":
        tol = float(size or 1e-3)
        if not 0.0 < tol < 1.0:
            raise SystemExit(f"lattice:TOL needs a tolerance between 0 and 1, not {spec!r}")
        ff = rff.build(fieldset, train, sampler="lattice", scale=scale, normalize=normalize,
                       tol=tol)
        how = f"Fourier features on a lattice of frequencies, cut at {tol:g} of the peak"
    else:
        return None
    if ff.rank > FOURIER_MAX_COLUMNS:
        per = ", ".join(str(s) for s in ff.sizes)
        raise SystemExit(
            f"{spec} gives {ff.rank} feature columns ({per} per field); the fit would hold a "
            f"square matrix of that size, {ff.rank ** 2 * 8 / 1e9:.1f} GB. "
            + ("A lattice grows with the attenuation: use fourier:N for a narrow field, or a "
               "larger tolerance" if kind == "lattice" else "Use fewer frequencies"))
    return ff, how


def _landmarks_for(args, train, fieldset):
    """The landmark set `--low-rank` asks for, and a sentence describing it."""
    from cmfqsar import lowrank as LR

    specs = [s for s in fieldset.specs if s.enabled]
    kind, _, size = str(args.low_rank).partition(":")
    if kind == "grid":
        spacing = float(size or 2.0)
        Z = LR.gaussian_centres(train, spacing, len(specs))
        return Z, kind, f"a grid of Gaussian centres {spacing:g} A apart"
    if kind == "molecules":
        want = int(size or 200)
        Z, _rows = LR.landmark_molecules(train, want, seed=args.seed)
        return Z, kind, f"{Z.n_mol} of the training molecules"
    if kind == "atoms":
        spacing = float(size or 0.75)
        Z = LR.landmark_atoms(train, len(specs), molecules=min(200, train.n_mol),
                              min_distance=spacing, seed=args.seed)
        return Z, kind, (f"the atoms of {min(200, train.n_mol)} molecules, thinned to "
                         f"{spacing:g} A apart")
    raise SystemExit(f"--low-rank takes grid:SPACING, atoms:SPACING, molecules:N, fourier:N "
                     f"or lattice:TOL, not {args.low_rank!r}")


def _build_low_rank(model, args, ds, mf, tr, te, train, y, target, seed, t0):
    """Fit in the space of the landmarks, score a test set, calibrate and save (item B6).

    A shorter path than the kernel one: it chooses the ridge, fits, scores the test set if
    there is one, calibrates a conformal interval if one is asked for, and saves.  What it does
    not do is a second endpoint or the JSON report, neither of which the approximation changes
    in principle.
    """
    import numpy as np

    from cmfqsar import lowrank as LR
    from cmfqsar.model import r2_score, rmse

    if len(_floats(args.alphas) if args.alphas else [1.0]) > 1:
        print("  --low-rank takes one attenuation; the first of --alphas is used")
    alpha = (_floats(args.alphas) or [1.0])[0]
    model.fieldset.set_alpha(float(alpha))
    ff = _fourier_for(args.low_rank, train, model.fieldset, seed,
                      scale=model._low_rank_scale(train), normalize=model.normalize)
    if ff is not None:
        # random Fourier features: no landmarks, and the same features for every training set
        Z, kind = None, "fourier"
        low, how = ff
        print(f"Low rank: {how}, {low.rank} columns of features at alpha {alpha:g}")
    else:
        Z, kind, how = _landmarks_for(args, train, model.fieldset)
        low = LR.build(Z, model.fieldset, scale=model._low_rank_scale(train),
                       normalize=model.normalize, kind=kind)
        print(f"Low rank: {how}, {Z.n_mol} landmarks, {low.rank} columns of features at "
              f"alpha {alpha:g}")
    g = LR.gram(low, train, y, block=args.low_rank_block)
    exact_bytes = LR.memory(len(y), low.rank, len([s for s in model.fieldset.specs if s.enabled]),
                            exact=True)
    print(f"  the fit holds {LR.memory(len(y), low.rank, 1) / 1e6:.1f} MB where the exact "
          f"kernels would hold {exact_bytes / 1e6:.1f} MB")

    lams = _floats(args.lams) if args.lams else (1e-3, 1e-2, 0.1, 1.0)
    rows = []
    for lam in lams:
        ev = LR.log_evidence(g, float(lam), fit_bias=model.fit_bias)
        if args.select == "evidence":
            rows.append((float(lam), float(ev), float("nan"), float("nan")))
            print(f"    ridge {lam:<8g} log evidence {ev:+.2f}")
            continue
        pred, _w = LR.cross_validate(low, train, y, float(lam), folds=args.folds, seed=seed,
                                     fit_bias=model.fit_bias, block=args.low_rank_block)
        rows.append((float(lam), float(ev), float(r2_score(y, pred)), float(rmse(y, pred))))
        print(f"    ridge {lam:<8g} log evidence {ev:+.2f}  q2 {rows[-1][2]:+.3f}  "
              f"RMSEcv {rows[-1][3]:.3f}")
    best = max(rows, key=lambda r: r[1] if args.select == "evidence" else r[2])
    print(f"  chosen by the {args.select}: ridge {best[0]:g}")

    model.fit_low_rank(train, y, Z, lam=best[0], kind=kind, folds=args.folds, seed=seed,
                       block=args.low_rank_block, features=low if Z is None else None)
    if te:
        model.evaluate_test(AtomTable.from_molecules([mf[i] for i in te]), target[te])
    print(model.stats.summary())

    if args.calibration:
        # the same report as the exact path gives, now that the low-rank path has its scale
        # (plan item MS6); before, the option was passed over on this path without a word
        from cmfqsar.surrogate import Calibration as _Calibration
        try:
            cal = model.calibration(folds=args.folds, seed=seed)
        except (ValueError, RuntimeError) as exc:
            raise SystemExit(f"--calibration: {exc}")
        print("Predictive standard deviation, on the folds: " + cal.describe())
        model.stats.extra["calibration"] = dict(vars(cal))
        if te and "y_test_pred" in model.stats.extra:
            _yp_te, sd_te = model.predict_with_sd(AtomTable.from_molecules([mf[i] for i in te]))
            cal_te = _Calibration.of(target[te], model.stats.extra["y_test_pred"], sd_te)
            print("  on the test set: " + cal_te.describe())
            model.stats.extra["calibration_test"] = dict(vars(cal_te))

    conf = None
    if args.conformal is not None:
        from cmfqsar.conformal import coverage as _coverage
        try:
            conf = model.calibrate_conformal(level=float(args.conformal),
                                             normalise=bool(args.conformal_normalise))
        except ValueError as exc:
            raise SystemExit(f"--conformal: {exc}")
        print(conf.describe())
        if conf.usable and te and "y_test_pred" in model.stats.extra:
            # the test set was never part of the calibration, so this is the reliable check
            lo, hi = conf.interval(np.asarray(model.stats.extra["y_test_pred"], float))
            got = _coverage(target[te], lo, hi)
            print(f"  on the {got['n']} test molecules it covered {got['coverage']:.0%}, "
                  f"mean width {got['mean_width']:.3f}")

    if args.predictions:
        from cmfqsar.dataio import write_predictions_csv
        yp = np.full(len(ds), np.nan)
        yp[tr] = model.predict(train)
        if te:
            yp[te] = model.stats.extra["y_test_pred"]
        ycv = np.full(len(ds), np.nan)
        if "y_cv" in model.stats.extra:
            ycv[tr] = model.stats.extra["y_cv"]
        bounds = None
        if conf is not None and conf.usable:
            lo, hi = conf.interval(np.nan_to_num(yp, nan=0.0))
            bounds = (np.where(np.isfinite(yp), lo, np.nan),
                      np.where(np.isfinite(yp), hi, np.nan))
        write_predictions_csv(args.predictions, ds.names, ds.activity, yp, ds.subset,
                              y_cv=ycv, interval=bounds)
        print(f"Predictions written to {args.predictions}")
    if args.save:
        save_model(args.save, model, extra={"dataset": args.dataset, "task": args.task,
                                            "activity": ds.activity_prop,
                                            "low_rank": {"kind": kind,
                                                         "landmarks": 0 if Z is None else Z.n_mol,
                                                         "rank": low.rank}})
        print(f"Model saved to {args.save}")
    print(f"Elapsed {time.time() - t0:.1f} s")


def cmd_build(args):
    t0 = time.time()
    ds = _load_dataset(args)
    print(f"Loaded {len(ds)} molecules from {args.dataset}; activity: {ds.activity_prop}")
    ok = np.isfinite(ds.activity)
    n_unlabelled = len(ds.unlabelled_indices)
    if ok.sum() + n_unlabelled < len(ds):
        print(f"  {len(ds) - ok.sum() - n_unlabelled} molecules without activity are ignored")
    dec_idx = [int(i) for i in ds.decoy_indices]
    if args.test_fraction > 0:
        keep = ds.subset.copy()
        ds.random_split(args.test_fraction, seed=args.seed)
        ds.subset[dec_idx] = "decoy"                 # the background is never trained or tested on
    tr = [i for i in ds.train_indices if ok[i]]
    te = [i for i in ds.test_indices if ok[i]]
    print(f"  training set: {len(tr)} molecules, test set: {len(te)} molecules"
          + (f", decoys: {len(dec_idx)}" if dec_idx else ""))
    seed = None if args.cv_no_shuffle else args.seed

    physchem, atom_props = _split_fields(args.fields)
    cif = []
    if args.cif:
        cif = cif_types_in([ds.mols[i] for i in tr], args.cif_scheme, args.cif_min)
        if args.cif_types:
            cif = [t for t in args.cif_types.split(",") if t]
        print(f"  CIF atom types ({args.cif_scheme}): {', '.join(cif)}")
    pharm = []
    if getattr(args, "pharm", False):
        from cmfqsar.pharmtypes import coverage, definitions_used, features_in
        pharm = features_in([ds.mols[i] for i in tr], args.pharm_min)
        if args.pharm_features:
            pharm = [p for p in args.pharm_features.split(",") if p]
        cov = coverage([ds.mols[i] for i in tr])
        print(f"  pharmacophore features ({definitions_used()}): "
              + ", ".join(f"{p} ({cov[p]['molecules']:.0%} of the molecules)" for p in pharm))
    fs = FieldSet.create(atom_properties=atom_props, physchem=physchem, cif_types=cif,
                         pharm_features=pharm, alpha=1.0, charge_model=args.charges,
                         prop_missing=args.prop_missing,
                         cif_scheme=args.cif_scheme, param_scheme=args.param,
                         conformers=args.conformations,
                         conformer_weighting=("given" if getattr(args, "member_weight", None)
                                              else args.conformer_weighting),
                         conformer_kt=args.kt, max_conformers=args.max_conformers,
                         descriptors=[d for d in (args.descriptors or "").split(",") if d],
                         descriptor_h=args.descriptor_h,
                         probes=[p for p in (args.probes or "").split(",") if p],
                         probe_terms=args.probe_terms,
                         protonation_ph=args.ph, protonation_states=args.ph_states,
                         protonation_min=args.ph_min_population,
                         tautomers=(args.tautomers or ""), tautomer_forms=args.tautomer_forms)
    if args.probes:
        from cmfqsar.probes import fit_report, probe_names
        unknown = [p for p in args.probes.split(",") if p and p not in probe_names()]
        if unknown:
            raise SystemExit(f"unknown probe(s) {', '.join(unknown)}; the ones defined are "
                             f"{', '.join(probe_names())}")
        for name in [p for p in args.probes.split(",") if p]:
            print("  " + fit_report(name, n_terms=args.probe_terms).replace("\n", "\n  "))
    if fs.descriptors:
        from cmfqsar.descriptors import _resolve, available
        for name in fs.descriptors:
            if name.startswith("calc:"):
                try:                       # a mistyped descriptor should stop here, not mid-fit
                    _resolve(name[5:])
                except KeyError as exc:
                    raise SystemExit(str(exc).strip('"'))
        have = available(ds.mols)
        # a calc: descriptor is computed from the structure, so it is not among the SD
        # properties that available() lists
        unknown = [d for d in fs.descriptors if not d.startswith("calc:") and d not in have]
        print(f"  non-field descriptors: {', '.join(fs.descriptors)} (h = {fs.descriptor_h:g})"
              + (f"; NOT numeric on any molecule: {', '.join(unknown)}" if unknown else ""))
    if args.conformers:
        from cmfqsar.conformers import generate_for_dataset
        where = {"self": "superimposed on each molecule's own input pose",
                 "core": "superimposed on each molecule's own input pose over the common scaffold",
                 "reference": "superimposed on the reference molecule of the series",
                 "field": "superimposed on the reference molecule and refined on the field"}
        print(f"Generating up to {args.conformers} conformations per molecule "
              f"(pruning below {args.prune_rmsd:g} A), "
              f"{where[args.conformer_align]}")
        def conf_progress(msg, fr):
            print("\r  [%5.1f%%] %-44s" % (fr * 100, msg), end="", flush=True)

        ds.mols, failures = generate_for_dataset(
            ds.mols, n=args.conformers, seed=args.seed, prune_rmsd=args.prune_rmsd,
            align_to=args.conformer_align, fieldset=fs, window_rmsd=args.conformer_window,
            reference_index=(None if args.conformer_align_ref < 0 else args.conformer_align_ref),
            progress=conf_progress)
        print()
        for line in failures[:5]:
            print("  " + line)
    if args.increments or args.learn_increments:
        from cmfqsar.learnincrements import (coverage, fit_increments, read_increments,
                                             types_in)
        if not fs.param_scheme.startswith("tripos"):
            raise SystemExit("fitted increments only apply to the Tripos parameterisation: "
                             "add --param tripos")
        legacy = fs.param_scheme == "tripos-legacy"
        if args.increments:
            fs.increments = read_increments(args.increments)
            cov = coverage(fs.increments, ds.mols, legacy=legacy)
            print(f"  increments read from {args.increments}: {len(fs.increments)} types, "
                  f"{cov['exact']:.0%} of the atoms matched by their own type, "
                  f"{cov['other']:.0%} by the 'other' group, {cov['missing']:.0%} not covered")
        else:
            keys, counts = types_in([ds.mols[i] for i in tr], legacy=legacy)
            print(f"  fitting the increments of {len(keys)} atom types on the training set "
                  f"(alpha {args.learn_increments_alpha:g}, lambda "
                  f"{args.learn_increments_lam:g}, penalty {args.learn_increments_rho:g})")
            fit = fit_increments([ds.mols[i] for i in tr], [ds.names[i] for i in tr],
                                 ds.activity[tr], alpha=args.learn_increments_alpha,
                                 lam=args.learn_increments_lam, rho=args.learn_increments_rho,
                                 folds=args.folds, seed=args.seed, keys=keys, fieldset=fs,
                                 legacy=legacy)
            fs.increments = fit.increments
            cos = fit.cosine()
            print(f"    cross-validated squared error {fit.loss_published:.3f} -> {fit.loss:.3f} "
                  f"in {fit.iterations} iterations; the fitted increments still point the same "
                  "way as the published ones for "
                  + ", ".join(f"{k} {v:+.2f}" for k, v in cos.items()))
            print("    WARNING: the increments were fitted on the same cross-validation that "
                  "reports q2 below, so that q2 is optimistic. Use a test set, or --nested, or "
                  "the numbers in the manual for how large the difference is.")
            if args.save_increments:
                fit.to_json(args.save_increments)
                print(f"    written to {args.save_increments}")
    if fs.is_tautomer_ensemble:
        from cmfqsar.tautomers import ambiguous_share, available, forms_table
        if not available():
            raise SystemExit("--tautomers needs RDKit's tautomer enumerator, which this RDKit "
                             "build does not have")
        forms = forms_table([ds.mols[i] for i in tr], weighting=args.tautomers,
                            max_forms=args.tautomer_forms)
        print(f"  tautomer ensembles weighted '{args.tautomers}': "
              f"{np.mean([len(e) for e in forms]):.1f} forms per molecule on average, "
              f"{ambiguous_share(forms):.0%} of the training molecules with more than one form")
        print("    the weights are not populations: a tautomer has one only if the free energies "
              "are known, and none are computed here")
    if fs.is_protonation_ensemble:
        from cmfqsar.protonation import available, ensemble_table, mixture_share
        if not available():
            raise SystemExit("--ph needs Dimorphite-DL for the pKa values and the sites: "
                             "pip install dimorphite-dl")
        ens = ensemble_table([ds.mols[i] for i in tr], [ds.names[i] for i in tr], ph=args.ph,
                             min_population=args.ph_min_population, max_states=args.ph_states)
        share = mixture_share(ens)
        print(f"  protonation ensembles at pH {args.ph:g}: "
              f"{np.mean([len(e) for e in ens]):.1f} states per molecule on average, "
              f"{share:.0%} of the training molecules a real mixture, mean charge "
              f"{np.mean([e.mean_charge for e in ens]):+.2f}")
        if share == 0.0:
            print("    every molecule is in one state at this pH, so this is the single-state "
                  "model with the states chosen by pKa")
    if fs.is_ensemble:
        from cmfqsar.conformers import ensemble_summary
        info = ensemble_summary(ds.mols, fs)
        if info:
            print(f"  4D mode: {info['conformations_mean']:.1f} conformations per molecule on "
                  f"average (max {info['conformations_max']:.0f}), effectively "
                  f"{info['effective_mean']:.1f} after weighting; kernels cost about "
                  f"{info['kernel_cost_factor']:.0f} times the single-conformation ones")
    mf = [build_fields(ds.mols[i], fs, ds.names[i]) for i in range(len(ds))]
    train = AtomTable.from_molecules([mf[i] for i in tr])
    target = ds.activity
    if args.task in ("classification", "oneclass"):
        if args.class_property:
            target = ds.classes_from_property(args.class_property)
            print(f"  classes from the property '{args.class_property}'")
        elif args.threshold is not None:
            target = ds.classes_from_threshold(args.threshold, active_above=not args.active_below)
            rel = "<=" if args.active_below else ">="
            print(f"  classes from the activity: active if {ds.activity_prop} {rel} {args.threshold:g}")
        else:
            raise SystemExit("classification needs --threshold or --class-property")
        n_pos = int(np.sum(target[tr] > 0))
        print(f"  training set: {n_pos} active, {len(tr) - n_pos} inactive")
        if args.task == "oneclass":
            tr = [i for i in tr if target[i] > 0]
            train = AtomTable.from_molecules([mf[i] for i in tr])
            print(f"  one-class model fitted on the {len(tr)} active molecules only")
        if args.method in ("krr", "gp", "kpls", "svr", "nusvr"):
            args.method = "ocsvm" if args.task == "oneclass" else "svc"
            print(f"  method set to {args.method} for this task")
        if args.method == "gpc" and args.task == "oneclass":
            raise SystemExit("the Gaussian-process classifier needs both classes; use ocsvm")
        if args.method == "kfda" and args.task == "oneclass":
            raise SystemExit("the kernel Fisher discriminant needs both classes; use ocsvm")
        if args.method == "klr" and args.task == "oneclass":
            raise SystemExit("kernel logistic regression needs both classes; use ocsvm")
        if args.method == "lapkrr" and args.task == "oneclass":
            raise SystemExit("Laplacian-regularised kernel ridge regression fits activities, so "
                             "it needs both classes; use ocsvm")
        if args.task == "oneclass" and not args.normalize:
            # without cosine normalisation the decision value scales with the size of the molecule,
            # so the ranking measures molecular size rather than similarity to the target class
            args.normalize = True
            print("  kernel normalisation switched on (a one-class score on raw kernels is "
                  "dominated by molecular size)")
    if dec_idx and args.align_decoys:
        from cmfqsar.decoys import align_decoys, align_decoys_flexible
        act = [i for i in tr if not np.isfinite(target[i]) or target[i] > 0] or tr
        ref_tab = AtomTable.from_molecules([mf[i] for i in act])
        prog = lambda i, n: (print("  %d/%d decoys aligned" % (i, n), flush=True)
                             if (i % 10 == 0 or i == n) else None)
        n_conf = max(1, int(args.decoy_conformers))
        print(f"Aligning {len(dec_idx)} decoys to the {len(act)} training molecules "
              f"({args.decoy_restarts} restarts"
              + (f", {n_conf} conformations each" if n_conf > 1 else "") + ") ...")
        if n_conf > 1:
            chosen, res = align_decoys_flexible([ds.mols[i] for i in dec_idx],
                                                [ds.names[i] for i in dec_idx], ref_tab, fs,
                                                n_conformers=n_conf,
                                                restarts=args.decoy_restarts, progress=prog)
            for k, i in enumerate(dec_idx[:len(chosen)]):
                mf[i] = chosen[k]
        else:
            res = align_decoys([mf[i] for i in dec_idx], ref_tab, fs,
                               restarts=args.decoy_restarts, progress=prog)
        print()
        before = np.array([r.similarity_before for r in res])
        after = np.array([r.similarity_after for r in res])
        print(f"  field similarity to the nearest training molecule: "
              f"{before.mean():.3f} -> {after.mean():.3f} on average, best {after.max():.3f}")
        if n_conf > 1:
            moved = sum(1 for r in res if r.conformer > 0)
            print(f"  a generated conformation posed better than the one in the file for {moved} of "
                  f"{len(res)} decoys")
        for m, mol in zip([ds.mols[i] for i in dec_idx], [mf[i] for i in dec_idx]):
            conf = m.GetConformer()
            for a, xyz in enumerate(mol.coords):
                conf.SetAtomPosition(a, [float(v) for v in xyz])
    unl_idx = [int(i) for i in ds.unlabelled_indices]
    if unl_idx:
        # the molecules without activities join the training table, with nan where an activity
        # would be.  That is what makes them part of the model: the expansion runs over every
        # row of this table, so the co-field, the molecule contributions and the applicability
        # domain see the unlabelled molecules without a special case (--method lapkrr).
        if args.method != "lapkrr":
            raise SystemExit("--unlabelled molecules are only used by --method lapkrr "
                             "(Laplacian-regularised kernel ridge regression); every other "
                             "learner here fits the labelled molecules alone")
        for name, flag in (("--low-rank", getattr(args, "low_rank", None)),
                           ("--second-endpoint", args.second_endpoint),
                           ("--align-train-variance", args.align_train_variance)):
            if flag:
                raise SystemExit(f"{name} and --unlabelled cannot be combined: "
                                 f"{name} rebuilds the training set from the activities")
        if args.task == "oneclass":
            raise SystemExit("--unlabelled makes no sense for the one-class task, which already "
                             "fits molecules of one class and uses no activities")
        target = np.asarray(target, float).copy()
        target[unl_idx] = np.nan
        tr = list(tr) + unl_idx
        train = AtomTable.from_molecules([mf[i] for i in tr])
        print(f"  training table: {len(tr) - len(unl_idx)} molecules with an activity and "
              f"{len(unl_idx)} without; the model expands over all {len(tr)}")
    elif args.method == "lapkrr":
        print("  no unlabelled molecules given (--unlabelled), so the smoothness penalty of "
              "lapkrr acts on the labelled molecules alone")
    y = target[tr]
    model = CMFModel(fieldset=fs, task=args.task, method=args.method, normalize=args.normalize,
                     scale_fields=not args.raw_scale, fit_bias=not args.no_bias, warp=args.warp,
                     kernel_layer=args.kernel_layer, kernel_source=args.kernel,
                     ac_sigma=args.ac_sigma, ac_d_max=args.ac_dmax,
                     ac_chirality=args.ac_chirality,
                     ac_chirality_shells=args.ac_chirality_shells,
                     surf_z_min=args.surface_z[0], surf_z_max=args.surface_z[1],
                     surf_z_step=args.surface_z[2],
                     ac_block_weights=_block_weights(args.block_weights),
                     ac_block_groups=_block_groups(args.block_groups, fs),
                     ac_block_rho=args.block_rho)
    if args.method == "ranksvm":
        model.params["gap"] = float(args.rank_gap)
        model.params["max_pairs"] = int(args.rank_pairs)
        if args.rank_groups:
            g = [m.GetProp(args.rank_groups) if m.HasProp(args.rank_groups) else ""
                 for m in ds.mols]
            if len(set(g)) < 2:
                raise SystemExit(f"--rank-groups {args.rank_groups!r}: every molecule has the "
                                 f"same value, so grouping changes nothing")
            model.rank_groups = np.asarray(g, dtype=object)[tr]
            print(f"Ranking: pairs formed inside each of {len(set(g))} groups of "
                  f"{args.rank_groups!r}, never across them")
        n_pairs = len(make_pairs(target[tr], gap=float(args.rank_gap),
                                 groups=getattr(model, "rank_groups", None),
                                 max_pairs=int(args.rank_pairs)))
        print(f"Ranking SVM: {n_pairs} pairs"
              + (f" after dropping those closer than {args.rank_gap:g}" if args.rank_gap else "")
              + ". The score has no units, so the model is judged by rho, tau and the share of "
                "pairs it orders correctly, and r2 is not reported.")
    if model.ac_block_weights is not None and model.uses_fields:
        raise SystemExit("--block-weights belongs to the invariant kernels (--kernel "
                         "autocorrelation or surface); the overlap kernel mixes its fields with "
                         "--mkl or --optimize-h")
    if args.kernel == "surface":
        print(f"Kernel: surface autocorrelation, in-plane distances up to {args.ac_dmax:g} A in "
              f"steps of {args.ac_sigma:g} A, heights {args.surface_z[0]:g}-{args.surface_z[1]:g} A "
              f"in steps of {args.surface_z[2]:g} A. The surface is z = 0 with the normal along "
              f"+z; no in-plane alignment is assumed, and there are no co-fields.")
    if args.kernel == "autocorrelation":
        print(f"Kernel: field autocorrelation up to {args.ac_dmax:g} A in steps of "
              f"{args.ac_sigma:g} A"
              + (f", with the signed three-point channels over {args.ac_chirality_shells} radial "
                 f"shells, so enantiomers are distinguishable" if args.ac_chirality else "")
              + ", invariant to rotation and translation. No alignment is "
              f"assumed and the attenuation grid is not used. There is no co-field, because "
              f"there is no frame to draw one in, but the prediction still splits over the atoms "
              f"of a molecule, because every channel is a sum over atom pairs (plan item SC6): "
              f"`report` lists the largest contributions and the viewer colours the atoms by "
              f"them.")
    if args.kernel_layer != "linear":
        print(f"Nonlinear kernel layer '{args.kernel_layer}': co-fields and atom contributions "
              "are not available for this model (the model is no longer linear in the field). "
              "`cmf cofield --kind local` draws the co-field of the linear model tangent to it at "
              "one molecule, and `--kind spread` how far those differ over the training set.")

    def prog(msg, fr):
        print(f"\r  [{fr * 100:5.1f}%] {msg:<70}", end="", flush=True)

    alphas, lams = _floats(args.alphas), _floats(args.lams)
    nm_start = _floats(args.nm_start)
    if args.task == "oneclass":
        # no cross-validation objective exists without negatives: nu is the expected outlier
        # fraction and alpha the level of generalisation, both chosen by the user
        a0, nu0 = alphas[0], _floats(args.nus)[0]
        model.fieldset.set_alpha(a0)
        model.params["nu"] = nu0
        model.params.update({"k": args.oc_k, "components": args.oc_components,
                             "oc_lam": args.oc_lam, "oc_score": args.oc_score,
                             "fusion_threshold": args.fusion_threshold, "rrf_k": args.rrf_k})
        if args.method.startswith("fuse-"):
            from cmfqsar.fusion import LABELS as FUSION_LABELS
            rule = args.method[len("fuse-"):]
            print(f"  description of the actives: {FUSION_LABELS[rule]}")
            if rule in ("anz", "mnz") and args.fusion_threshold == 0.0:
                print("  warning: at a threshold of 0 this rule counts every active for every "
                      "molecule, so it collapses onto fuse-sum; set --fusion-threshold")
        elif args.method != "ocsvm":
            from cmfqsar.oneclass import LABELS
            print(f"  description of the actives: {LABELS[args.method]}")
        print(f"One-class model: alpha = {a0:g}, nu = {nu0:g} (not selected by cross-validation; "
              f"alpha sets the level of generalisation, nu the expected fraction of outliers)")
        model.fit(train, y, cv_folds=0)
        if te:
            model.evaluate_test(AtomTable.from_molecules([mf[i] for i in te]), target[te])
        print(model.stats.summary())
        scores = np.full(len(ds), np.nan)
        for k, i in enumerate(tr):
            scores[i] = model.stats.extra["y_fit"][k]
        for k, i in enumerate(te):
            if "y_test_pred" in model.stats.extra:
                scores[i] = model.stats.extra["y_test_pred"][k]
        if dec_idx:
            d_scores = model.predict(AtomTable.from_molecules([mf[i] for i in dec_idx]))
            for k, i in enumerate(dec_idx):
                scores[i] = d_scores[k]
            act = [i for i in te if target[i] > 0] or [i for i in tr]
            y_scr = np.concatenate([np.ones(len(act)), -np.ones(len(dec_idx))])
            d_scr = np.concatenate([scores[act], d_scores])
            model.stats.screening = screening_scores(y_scr, d_scr)
            for line in model.stats._screening_lines():
                print(line)
        order = [i for i in np.argsort(-np.where(np.isfinite(scores), scores, -np.inf))
                 if np.isfinite(scores[i])]
        print("Top 10 by decision value:")
        for rank, i in enumerate(order[:10], 1):
            lab = "" if not np.isfinite(target[i]) else ("active" if target[i] > 0 else "inactive")
            print(f"  {rank:3d}. {ds.names[i]:28s} {scores[i]:+8.4f}  {ds.subset[i]:5s} {lab}")
        if args.predictions:
            write_predictions_csv(args.predictions, ds.names, target, scores, ds.subset,
                                  value_header="decision_value", truth_header="class")
            print(f"Scores written to {args.predictions}")
        if args.json:
            out = {
                "dataset": args.dataset, "task": args.task, "activity": ds.activity_prop,
                "n_train": len(tr), "n_scored": int(np.isfinite(scores).sum()),
                "settings": {k: v for k, v in vars(args).items() if k not in ("func",)},
                "alpha": a0, "nu": nu0, "inlier_fraction": model.stats.inlier_fraction,
                "n_support": model.stats.n_support, "test": model.stats.test, "cif_types": cif,
                "names": list(ds.names), "subset": [str(x) for x in ds.subset],
                "classes": [None if not np.isfinite(v) else float(v) for v in target],
                "scores": {ds.names[i]: float(scores[i]) for i in range(len(ds)) if np.isfinite(scores[i])},
                "elapsed_s": time.time() - t0,
            }
            with open(args.json, "w") as fh:
                json.dump(out, fh, indent=1,
                          default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
            print(f"Results written to {args.json}")
        if args.save:
            save_model(args.save, model, extra={"dataset": args.dataset, "task": args.task,
                                                "activity": ds.activity_prop})
            print(f"Model saved to {args.save}")
        print(f"Elapsed {time.time() - t0:.1f} s")
        return
    if getattr(args, "low_rank", None):
        _build_low_rank(model, args, ds, mf, tr, te, train, y, target, seed, t0)
        return
    res = grid_search(train, y, model, alphas, lams=lams, Cs=_floats(args.Cs),
                      epsilons=_floats(args.epsilons), nus=_floats(args.nus),
                      gammas=_floats(args.gammas), folds=args.folds, seed=seed,
                      optimize_h=args.optimize_h, mkl=args.mkl or False, mkl_rho=args.mkl_rho, progress=prog,
                      lam_search=args.lam_search, select=args.select,
                      alpha_search=args.alpha_search, nm_start=nm_start,
                      components=_ints(args.pls_components),
                      manifolds=_floats(args.manifold_weights))
    print()
    knob = (f"sigma = {args.ac_sigma:g} A" if args.kernel == "autocorrelation"
            else f"alpha = {res.best_alpha:g}")
    if res.best_alphas is not None:
        knob = "alpha = " + ", ".join(f"{n} {a:g}" for n, a in res.best_alphas.items())
    if args.task == "classification":
        print(f"Best: {knob}, {res.best_params}, "
              f"1-AUCcv = {res.best_rmse:.3f}, balanced accuracy = {res.best_q2:.3f}")
    elif args.select == "evidence":
        # the search minimised the negative log evidence, so that is what to report
        print(f"Best: {knob}, {res.best_params}, log evidence = {res.best_q2:.1f} "
              f"(chosen without holding anything out)")
        pf = res.per_field
        if pf is not None:
            # what the extra freedom gained, in the units the descent was scored in
            print(f"Per-field widths: {pf.gain:+.1f} in log evidence over the shared "
                  f"alpha = {pf.shared_alpha:g}, in {pf.n_eval} factorisations"
                  + (" (the descent came back to one shared width)" if pf.is_shared else "")
                  + (f"; {', '.join(pf.skipped)} left alone, no width to search"
                     if pf.skipped else ""))
    elif args.method == "ranksvm":
        # the search minimises 1 - rho for a ranking model, so that is what to call it
        print(f"Best: {knob}, {res.best_params}, rho(cv) = {res.best_q2:+.3f}")
    else:
        print(f"Best: {knob}, {res.best_params}, "
              f"RMSEcv = {res.best_rmse:.3f}, q2 = {res.best_q2:.3f}")
    if args.optimize_h or args.mkl:
        print("  mixing coefficients:", {k: round(v, 3) for k, v in res.best_h.items()})
    model.fit(train, y, cv_folds=args.folds, cv_seed=seed, reuse_kernels=True)
    second = None
    if args.second_endpoint:
        second = _fit_second_endpoint(model, ds, tr, train, y, args)
    if args.method == "gpc":
        from cmfqsar.gpc import brier_score
        p_fit = model.predict_proba(train)
        print(f"  log marginal likelihood {model.log_marginal_likelihood:.2f}, "
              f"Brier score of the fitted probabilities {brier_score(y, p_fit):.3f} "
              f"(0.25 is no better than chance)")
    if args.method == "kfda":
        from cmfqsar.gpc import brier_score
        cal = getattr(model.learner_, "kfda_", None)
        if cal is not None:
            print("  " + cal.describe())
            print(f"  Brier score of the fitted probabilities "
                  f"{brier_score(y, model.predict_proba(train)):.3f} "
                  f"(0.25 is no better than chance)")
    if args.method == "klr":
        from cmfqsar.gpc import brier_score
        fit = getattr(model.learner_, "klr_", None)
        if fit is not None:
            print(f"  Newton's method converged in {fit.n_iter} iterations"
                  if fit.converged else
                  f"  WARNING: Newton's method did not converge in {fit.n_iter} iterations")
            bal = getattr(model.learner_, "klr_balanced_", None)
            print(f"  decision boundary moved off p = 0.5 (balanced accuracy {bal:.3f} out of "
                  f"fold), so the reported class and the reported probability disagree"
                  if bal is not None else
                  "  decision boundary at p = 0.5, where the class and the probability agree")
            print(f"  Brier score of the fitted probabilities "
                  f"{brier_score(y, model.predict_proba(train)):.3f} "
                  f"(0.25 is no better than chance)")
    if args.align_train_variance is not None:
        from cmfqsar.varalign import cv_align_training_set
        guard = None if args.align_train_variance <= 0 else args.align_train_variance
        print(f"Realigning the {len(tr)} training molecules by prediction confidence "
              f"({args.align_train_rounds} round(s), {args.align_train_folds} folds, "
              + (f"max displacement {guard} A)" if guard else "no displacement limit)"))
        rows = cv_align_training_set([mf[i] for i in tr], y, model, folds=args.align_train_folds,
                                     rounds=args.align_train_rounds, max_rmsd=guard, seed=seed,
                                     progress=prog)
        print()
        for r in rows:
            print("  " + r.describe())
        print("  NOTE: q2 below is computed on the geometry that has just been changed and is not a "
              "valid criterion for this step; judge it on a test set that was not realigned.")
        train = AtomTable.from_molecules([mf[i] for i in tr])
        res = grid_search(train, y, model, alphas, lams=lams, Cs=_floats(args.Cs),
                          epsilons=_floats(args.epsilons), nus=_floats(args.nus),
                          gammas=_floats(args.gammas), folds=args.folds,
                          seed=seed, optimize_h=args.optimize_h, mkl=args.mkl or False, mkl_rho=args.mkl_rho, progress=prog,
                          lam_search=args.lam_search, alpha_search=args.alpha_search, nm_start=nm_start,
                          components=_ints(args.pls_components),
                          manifolds=_floats(args.manifold_weights), select=args.select)
        print()
        print(f"After realignment: alpha = {res.best_alpha:g}, {res.best_params}, "
              f"RMSEcv = {res.best_rmse:.3f}, q2 = {res.best_q2:.3f}")
        model.fit(train, y, cv_folds=args.folds, cv_seed=seed, reuse_kernels=True)
    if te:
        test = AtomTable.from_molecules([mf[i] for i in te])
        model.evaluate_test(test, target[te])
    ncv = None
    if args.nested and args.task != "regression":
        print("External cross-validation is implemented for regression only; skipped.")
        args.nested = False
    if args.nested:
        if args.nested_on == "all":
            unl = set(unl_idx)
            idx = [i for i in range(len(ds)) if ok[i] or i in unl]
            print(f"External cross-validation on all {len(idx)} molecules ...")
        else:
            idx = tr
            print(f"External cross-validation on the {len(idx)} training molecules ...")
        table = AtomTable.from_molecules([mf[i] for i in idx])
        # A repeated external CV reshuffles the molecules before every repeat even with
        # --cv-no-shuffle: the original scripts permute the molecules once per repeat and then use
        # interleaved outer *and* inner folds on the permuted order, i.e. random folds in both loops.
        # With a single repeat --cv-no-shuffle gives interleaved folds in file order in both loops.
        outer_seed = args.seed if args.repeats > 1 else seed
        ncv = nested_cv(table, np.asarray(target, float)[idx], model, alphas, lams=lams, Cs=_floats(args.Cs),
                        epsilons=_floats(args.epsilons), nus=_floats(args.nus), outer_folds=args.outer_folds,
                        inner_folds=args.folds, repeats=args.repeats, seed=outer_seed, inner_seed=outer_seed,
                        optimize_h=args.optimize_h, mkl=args.mkl or False, mkl_rho=args.mkl_rho, gammas=_floats(args.gammas),
                        progress=prog, lam_search=args.lam_search,
                        alpha_search=args.alpha_search, nm_start=nm_start,
                        components=_ints(args.pls_components),
                        manifolds=_floats(args.manifold_weights), select=args.select)
        print()
        model.stats.q2_ex, model.stats.rmse_ex = ncv.q2_ex, ncv.rmse_ex
        model.stats.q2_ex_sd, model.stats.rmse_ex_sd = ncv.q2_ex_sd, ncv.rmse_ex_sd
        if args.repeats > 1:
            model.stats.q2_ex_aggr, model.stats.rmse_ex_aggr = ncv.q2_ex_aggr, ncv.rmse_ex_aggr
    print(model.stats.summary())
    _print_block_weights(model)
    if model.desc_train_ is not None:
        # how much of the model rests on the descriptors rather than on the geometry: the mean
        # absolute contribution of each, over the training molecules
        import collections
        totals = collections.Counter()
        for i in tr:
            for name, v in model.descriptor_contributions(mf[i]):
                totals[name] += abs(v) / len(tr)
        print("Non-field descriptors (mean |contribution| per training molecule):")
        for name, v in totals.most_common():
            print(f"  {name:28s} {v:.4f}")
        if model.desc_scaler_.constant:
            print(f"  constant over the training set, so without effect: "
                  f"{', '.join(model.desc_scaler_.constant)}")
    if getattr(model, "warp_", None) is not None:
        print(model.warp_.describe())
        if not model.warp_.is_identity:
            print("  the model is linear in the field in the warped units: the co-field and the "
                  "atom contributions are read there, and every prediction and interval is "
                  "carried back to the original units")
    _report_validation(args, model, ds, mf, tr, te, target)
    conf = None
    if args.conformal is not None:
        from cmfqsar.conformal import coverage as _coverage
        try:
            conf = model.calibrate_conformal(level=float(args.conformal),
                                             normalise=bool(args.conformal_normalise))
        except ValueError as exc:
            raise SystemExit(f"--conformal: {exc}")
        print(conf.describe())
        if conf.usable and te and "y_test_pred" in model.stats.extra:
            # the test set was never part of the calibration, so this is the reliable check
            yp_te = np.asarray(model.stats.extra["y_test_pred"], float)
            d_te = None
            if conf.difficulty is not None:
                from cmfqsar.conformal import difficulty_from_kernel
                K_train = model._linear_train_kernel()
                table_te = AtomTable.from_molecules([mf[i] for i in te])
                d_te = difficulty_from_kernel(model.test_kernel(table_te),
                                              model.joint_self(table_te), K_train)
            lo, hi = conf.interval(yp_te, d_te)
            got = _coverage(ds.activity[te], lo, hi)
            print(f"  on the {got['n']} test molecules it covered {got['coverage']:.0%}, "
                  f"mean width {got['mean_width']:.3f}")
    if args.calibration:
        from cmfqsar.surrogate import Calibration as _Calibration
        try:
            cal = model.calibration(folds=args.folds, seed=args.seed)
        except (ValueError, RuntimeError) as exc:
            raise SystemExit(f"--calibration: {exc}")
        print("Predictive standard deviation, on the folds: " + cal.describe())
        model.stats.extra["calibration"] = dict(vars(cal))
        if te and "y_test_pred" in model.stats.extra:
            table_te = AtomTable.from_molecules([mf[i] for i in te])
            _yp_te, sd_te = model.predict_with_sd(table_te)
            cal_te = _Calibration.of(ds.activity[te], model.stats.extra["y_test_pred"], sd_te)
            print("  on the test set: " + cal_te.describe())
            model.stats.extra["calibration_test"] = dict(vars(cal_te))
    if args.error_predictors:
        from cmfqsar.errorpred import compare as _ep_compare, estimates_for, table as _ep_table
        if not te or "y_test_pred" not in model.stats.extra:
            print("--error-predictors needs a test set: what the estimates are scored against is "
                  "the error on molecules the model never saw")
        else:
            table_te = AtomTable.from_molecules([mf[i] for i in te])
            est = estimates_for(model, table_te)
            print()
            print(f"Error predictors on the {len(te)} test molecules. Efficiency is 1 for the "
                  f"ordering the errors themselves give and 0 for no better than ignoring it:")
            scores = _ep_compare(est, ds.activity[te],
                                 np.asarray(model.stats.extra["y_test_pred"], float))
            print(_ep_table(scores))
            if "conformal width" not in est:
                print("  (the conformal width is missing: it needs --conformal, and only "
                      "--conformal-normalise gives it a width that varies)")
            model.stats.extra["error_predictors"] = [dict(vars(sc), ratio=sc.ratio)
                                                     for sc in scores]
    if args.save:
        bundle = {"dataset": args.dataset, "activity": ds.activity_prop,
                  "train_names": [ds.names[i] for i in tr]}
        if second is not None:
            bundle["second_endpoint"] = second
        save_model(args.save, model, extra=bundle)
        print(f"Model saved to {args.save}")
    if args.predictions:
        yp = np.full(len(ds), np.nan)
        yp[tr] = model.stats.extra["y_fit"]
        if te:
            yp[te] = model.stats.extra["y_test_pred"]
        ycv = np.full(len(ds), np.nan)
        if "y_cv" in model.stats.extra:
            ycv[tr] = model.stats.extra["y_cv"]
        dom = model.stats.extra.get("domain")
        ad = None
        if dom:
            # carry the domain into the file, so that an extrapolation stays marked as one
            by_name = dict(zip(dom["names"], dom["similarity"]))
            ad = np.array([by_name.get(nm, np.nan) for nm in ds.names], dtype=float)
        bounds = None
        if conf is not None and conf.usable:
            # one width everywhere unless the rule was normalised, in which case the molecules
            # outside the training set get a wider one; nan where there is no prediction
            lo, hi = conf.interval(np.nan_to_num(yp, nan=0.0))
            lo = np.where(np.isfinite(yp), lo, np.nan)
            hi = np.where(np.isfinite(yp), hi, np.nan)
            bounds = (lo, hi)
        write_predictions_csv(args.predictions, ds.names, ds.activity, yp, ds.subset, y_cv=ycv,
                              domain=ad, interval=bounds,
                              domain_threshold=dom["threshold"] if dom else None)
        print(f"Predictions written to {args.predictions}")
    if args.json:
        st = model.stats
        if args.task != "regression":
            out = {
                "dataset": args.dataset, "task": args.task, "activity": ds.activity_prop,
                "n_train": len(tr), "n_test": len(te),
                "settings": {k: v for k, v in vars(args).items() if k not in ("func",)},
                "best_alpha": res.best_alpha, "best_params": res.best_params, "best_h": res.best_h,
                "fit": st.fit, "cv": st.cv, "test": st.test,
                "inlier_fraction": st.inlier_fraction, "cif_types": cif, "search_table": res.table,
                "names": list(ds.names), "subset": [str(s) for s in ds.subset],
                "classes": [None if not np.isfinite(v) else float(v) for v in target],
                "decision_fit": {ds.names[i]: float(v) for i, v in zip(tr, st.extra.get("y_fit", []))},
                "decision_cv": {ds.names[i]: float(v) for i, v in zip(tr, st.extra.get("y_cv", []))},
                "decision_test": {ds.names[i]: float(v) for i, v in zip(te, st.extra.get("y_test_pred", []))},
                "elapsed_s": time.time() - t0,
            }
            with open(args.json, "w") as fh:
                json.dump(out, fh, indent=1,
                          default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
            print(f"Results written to {args.json}")
            print(f"Elapsed {time.time() - t0:.1f} s")
            return
        out = {
            "dataset": args.dataset, "activity": ds.activity_prop, "n_train": len(tr), "n_test": len(te),
            "settings": {k: v for k, v in vars(args).items() if k not in ("func",)},
            "best_alpha": res.best_alpha, "best_params": res.best_params, "best_h": res.best_h,
            "r2": st.r2, "rmse_fit": st.rmse_fit, "q2": st.q2, "rmse_cv": st.rmse_cv,
            # a ranking model has these instead, and nan for everything above
            "rank_fit": st.rank_fit, "rank_cv": st.rank_cv, "rank_test": st.rank_test,
            "r2_pred": st.r2_pred, "r2_pred_train_mean": st.r2_pred_train_mean,
            "r2_pred_train_var": st.r2_pred_train_var, "rmse_pred": st.rmse_pred,
            "q2_ex": st.q2_ex, "rmse_ex": st.rmse_ex, "q2_ex_sd": st.q2_ex_sd, "rmse_ex_sd": st.rmse_ex_sd,
            "q2_ex_aggr": st.q2_ex_aggr, "rmse_ex_aggr": st.rmse_ex_aggr,
            "cif_types": cif,
            "search_table": res.table,
            "names": list(ds.names), "subset": [str(s) for s in ds.subset], "y": ds.activity.tolist(),
            "y_fit": {ds.names[i]: float(v) for i, v in zip(tr, st.extra["y_fit"])},
            "y_cv": {ds.names[i]: float(v) for i, v in zip(tr, st.extra.get("y_cv", []))},
            "y_test_pred": {ds.names[i]: float(v) for i, v in zip(te, st.extra.get("y_test_pred", []))},
            "elapsed_s": time.time() - t0,
        }
        if ncv is not None:
            idx = [i for i in range(len(ds)) if ok[i]] if args.nested_on == "all" else tr
            out["y_ex_pred"] = {ds.names[i]: float(v) for i, v in zip(idx, ncv.y_pred)}
            out["nested_per_repeat"] = ncv.per_repeat
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
        print(f"Results written to {args.json}")
    print(f"Elapsed {time.time() - t0:.1f} s")


def _check_contract(model, mf, allow=False, crystals=False):
    """Say how the model's training set was prepared, and stop if these samples were not.

    ``crystals`` asks the questions a periodic structure raises instead of the ones a molecule
    raises: the lattice, the elements the fields can see, and the frame of the overlap kernel.
    """
    from cmfqsar.contract import check_crystals, check_molecules, summary
    print("Model: " + summary(model))
    findings = check_crystals(model, mf) if crystals else check_molecules(model, mf)
    for f in findings:
        print(f"  {f}")
    refused = [f for f in findings if f.level == "refuse"]
    if refused and not allow:
        raise SystemExit("prediction refused (" + ", ".join(f.code for f in refused)
                         + "); --allow-mismatch predicts anyway")
    return findings


def _second_endpoint_values(ds, column):
    """The second endpoint, read from a molecule property of the same file."""
    vals = []
    for m in ds.mols:
        v = float("nan")
        if m.HasProp(column):
            try:
                v = float(str(m.GetProp(column)).strip().split()[0])
            except (ValueError, IndexError):
                v = float("nan")
        vals.append(v)
    return np.array(vals, float)


def _fit_second_endpoint(model, ds, tr, train, y, args):
    """Fit both endpoints on one kernel and install the first one's coefficients (item SC1).

    The two endpoints share the molecules' kernel and are tied by one correlation, so a molecule
    measured against one of them informs the other.  The fitted model keeps predicting the
    primary endpoint, with the coefficients the two-task fit gives it; the second endpoint and
    the selectivity travel with the model file.
    """
    from cmfqsar import multitask as MT

    y2_all = _second_endpoint_values(ds, args.second_endpoint)
    y2 = y2_all[tr]
    if np.isfinite(y2).sum() < 5:
        raise SystemExit(f"--second-endpoint {args.second_endpoint}: only "
                         f"{int(np.isfinite(y2).sum())} training molecules carry it; the "
                         f"properties this file has are "
                         f"{', '.join(ds.properties[:12]) or 'none'}")
    names = (ds.activity_prop or "primary", args.second_endpoint)
    obs = MT.Observations.from_columns(np.column_stack([y, y2]), names=names)
    both = int(np.sum(np.isfinite(y) & np.isfinite(y2)))
    print(f"Second endpoint '{args.second_endpoint}': {int(np.isfinite(y2).sum())} of "
          f"{len(tr)} training molecules carry it, {both} carry both")
    K = model._linear_train_kernel()
    lam = float(model.params.get("lam", 1.0))
    if args.task_rho is not None:
        rho = float(args.task_rho)
        how = "given"
    else:
        rhos = _floats(args.task_rhos) if args.task_rhos else ()
        fit_rho = MT.evidence_rho(K, obs, rhos=rhos, lams=[lam])
        rho = float(fit_rho.correlations[0, 1])
        how = f"chosen by the evidence ({fit_rho.note})"
    print(f"  task correlation {rho:+.3f}, {how}")
    T = MT.task_covariance(2, rho)
    fit = MT.fit(K, obs, lam=lam, T=T)
    joint = MT.score_by_task(obs, MT.cv_predict(K, obs, lam=lam, T=T, folds=args.folds,
                                                seed=args.seed))
    alone = MT.score_by_task(obs, MT.cv_predict(K, obs, rho=0.0, lam=lam, folds=args.folds,
                                                seed=args.seed))
    print("  ten-fold cross-validation, whole molecules held out:")
    for j, t in enumerate(joint):
        print(f"    {t['task']:28s} n {t['n']:5d}  q2 {t['q2']:+.3f} with the second endpoint, "
              f"{alone[j]['q2']:+.3f} on its own  ({t['q2'] - alone[j]['q2']:+.3f})")
    sel = MT.score_selectivity(K, obs, 0, 1, rho=rho, lam=lam, folds=args.folds, seed=args.seed)
    if sel.get("n", 0):
        print(f"    selectivity ({names[0]} - {names[1]}) on the {sel['n']} molecules measured "
              f"against both: q2 {sel['q2']:+.3f}, RMSE {sel['rmse_cv']:.3f}")
    model.coef = fit.task_coefficients(0)
    model.bias = float(fit.bias[0])
    print("  the model now predicts the primary endpoint with the two-task coefficients")
    return {"column": args.second_endpoint, "names": list(names), "rho": rho, "lam": lam,
            "coef": fit.task_coefficients(1).tolist(), "bias": float(fit.bias[1]),
            "selectivity_coef": fit.selectivity_coefficients(0, 1).tolist(),
            "selectivity_bias": float(fit.bias[0] - fit.bias[1]),
            "scores": joint, "scores_alone": alone,
            "selectivity": {k: v for k, v in sel.items()
                            if k in ("n", "q2", "rmse_cv")},
            "n_both": both}


def cmd_build_crystals(args):
    """A model on periodic structures: the periodic field autocorrelation of cmfqsar/periodic.py."""
    from cmfqsar.invariant import surface_channel_labels
    from cmfqsar.periodic import (crystal_targets, elements_in, inorganic_fieldset,
                                  periodic_channel_labels, read_crystal_set, split_core,
                                  structure_table, top_channels)
    from cmfqsar.structures import guess_target_key, numeric_info_keys, target_csv_column
    t0 = time.time()
    atoms, names = read_crystal_set(args.dataset, pbc=args.pbc)
    particle = getattr(args, "kernel", "autocorrelation") == "particle-surface"
    if particle:
        _check_particle_options(args)
    if getattr(args, "site_file", None):
        return _build_site_model(args, atoms, names, t0)
    if args.target_file and not args.target_column:
        try:
            args.target_column = target_csv_column(args.target_file)
        except ValueError as exc:
            raise SystemExit(f"{exc} with --target-column")
    if not (args.target or args.target_file):
        # plan item NT1: the target may be the one numeric info field the files carry
        args.target = guess_target_key(atoms)
        if not args.target:
            keys = numeric_info_keys(atoms, targets_only=True)
            raise SystemExit("build-crystals needs --target KEY or --target-file CSV"
                             + (f"; the files carry the numeric fields {', '.join(keys)}"
                                if keys else "; the files carry no numeric info field"))
        print(f"  the target is the info field '{args.target}', the one numeric field the "
              f"files carry")
    y = crystal_targets(atoms, names, key=args.target, csv=args.target_file,
                        column=args.target_column)
    descriptors = [d for d in (args.descriptors or "").split(",") if d]
    if args.descriptor_file:
        # plan item NT3: measured values of each structure, matched on the names
        from cmfqsar.structures import attach_values
        try:
            got, unmatched = attach_values(atoms, names, args.descriptor_file)
        except ValueError as exc:
            raise SystemExit(str(exc))
        print(f"  read {', '.join(got)} from {args.descriptor_file}"
              + (f"; {len(unmatched)} names of the table match no structure" if unmatched
                 else ""))
        if not descriptors:
            descriptors = list(got)
    ok = np.isfinite(y)
    print(f"Loaded {len(atoms)} structures from {args.dataset}; target: {args.target or args.target_file}")
    if ok.sum() < len(atoms):
        print(f"  {len(atoms) - ok.sum()} structures without a target are ignored")
    idx = np.flatnonzero(ok)
    rng = np.random.default_rng(args.seed)
    te = np.array([], int)
    if args.test_fraction > 0:
        perm = rng.permutation(idx)
        n_te = int(round(args.test_fraction * len(idx)))
        te, idx = np.sort(perm[:n_te]), np.sort(perm[n_te:])
    physchem = [f for f in args.fields.split(",") if f]
    if args.elements == "auto":
        base = [atoms[i] for i in idx]
        if particle:
            # the particle surface kernel reads the shell alone: no indicator for the core
            try:
                base = [split_core(a, args.core, names[i])[0] for a, i in zip(base, idx)]
            except ValueError as exc:
                raise SystemExit(str(exc))
        elements = elements_in(base, args.min_structures)
    elif args.elements == "none":
        elements = []
    else:
        elements = [e for e in args.elements.split(",") if e]
    fs = inorganic_fieldset(elements, physchem=physchem, charge_model=args.charges)
    if descriptors:
        fs.descriptors = tuple(descriptors)
        fs.descriptor_h = float(args.descriptor_h)
    print(f"  fields: {', '.join(sp.label for sp in fs.specs)}")
    if descriptors:
        print(f"  descriptors beside the channels: {', '.join(descriptors)}")
    print(f"  training set: {len(idx)} structures" + (f", test set: {len(te)}" if len(te) else ""))
    if particle:
        model = CMFModel(fieldset=fs, method=args.method, normalize=True,
                         kernel_source="particle", ac_sigma=args.sigma, ac_d_max=args.cutoff,
                         surf_z_min=args.shell_heights[0], surf_z_max=args.shell_heights[1],
                         surf_z_step=args.height_step, particle_shape=args.core_shape,
                         particle_core=args.core, kernel_layer=args.kernel_layer,
                         ac_block_weights=_block_weights(args.block_weights),
                         ac_block_groups=_block_groups(args.block_groups, fs),
                         ac_block_rho=args.block_rho)
    else:
        model = CMFModel(fieldset=fs, method=args.method, normalize=True,
                         kernel_source="periodic",
                         ac_sigma=args.sigma, ac_d_max=args.cutoff, pbc_taper=args.taper,
                         pbc_background=not args.no_background, kernel_layer=args.kernel_layer,
                         pbc_z_max=args.heights, pbc_z_step=args.height_step,
                         pbc_oriented=args.oriented,
                         ac_block_weights=_block_weights(args.block_weights),
                         ac_block_groups=_block_groups(args.block_groups, fs),
                         ac_block_rho=args.block_rho)
    try:
        train = structure_table(model, [atoms[i] for i in idx], [names[i] for i in idx], fs)
    except ValueError as exc:
        raise SystemExit(str(exc))
    sources = sorted({m.charge_source for m in train.molecules if m.charge_source})
    if sources:
        print(f"  electrostatic weights from: {', '.join(sources)}")
    if particle:
        n_shell = [m.n_atoms for m in train.molecules]
        n_core = [len(m.core) for m in train.molecules]
        print(f"Kernel: particle surface (plan item NT5): the fields of the ligand shell, "
              f"{min(n_shell)} to {max(n_shell)} atoms, on the surface of the core, "
              f"{min(n_core)} to {max(n_core)} atoms ({args.core}), fitted as a "
              f"{args.core_shape}. Heights every {args.height_step:g} A from "
              f"{args.shell_heights[0]:g} to {args.shell_heights[1]:g} A above that surface; "
              f"distances along it to {args.cutoff:g} A, every {args.sigma:g} A. Invariant to "
              f"turning and moving the particle; no taper and no background, which belong to "
              f"the periodic kernel.")
    else:
        taper = "no taper" if args.taper <= 0 else f"{args.taper:g} A taper"
        print(f"Kernel: periodic field autocorrelation, neighbours to {args.cutoff:g} A, "
              f"channels every {args.sigma:g} A, {taper}, background "
              f"{'kept' if args.no_background else 'removed'}; per atom of the cell. "
              f"Invariant to the choice of cell, origin and orientation; no co-fields, but a "
              f"co-pattern over the channels.")
    words = {3: "three directions (crystals): the background is per unit volume",
             2: "two directions (layers): the background is per unit area and no pair crosses "
                "the vacuum",
             1: "one direction (chains): the background is per repeat length",
             0: "no direction (molecules in a box): no background"}
    dims = sorted({int(sum(bool(p) for p in a.get_pbc())) for a in atoms})
    if not particle:
        print("  structures periodic in " + "; ".join(words[d] for d in dims))
    if args.heights > 0:
        print(f"  height channels every {args.height_step:g} A from -{args.heights:g} to "
              f"{args.heights:g} A about the mean plane of the layer, "
              f"{'oriented: the third lattice vector is up' if args.oriented else 'the two faces averaged'}")
    seed = None if args.cv_no_shuffle else args.seed

    def prog(msg, fr):
        print(f"\r  [{fr * 100:5.1f}%] {msg:<70}", end="", flush=True)

    res = grid_search(train, y[idx], model, [1.0], lams=_floats(args.lams),
                      epsilons=_floats(args.epsilons), nus=_floats(args.nus),
                      gammas=_floats(args.gammas), folds=args.folds, seed=seed, progress=prog,
                      select=args.select)
    print()
    print(f"Best: {res.best_params}, RMSEcv = {res.best_rmse:.4g}, q2 = {res.best_q2:.3f}")
    model.fit(train, y[idx], cv_folds=args.folds, cv_seed=seed)
    print(model.stats.summary())
    _print_block_weights(model)
    if args.external_cv:
        ncv = nested_cv(train, y[idx], model, [1.0], lams=_floats(args.lams),
                        epsilons=_floats(args.epsilons), nus=_floats(args.nus),
                        outer_folds=args.external_cv, inner_folds=args.folds,
                        repeats=args.external_repeats, seed=seed, precompute=False, progress=prog,
                        select=args.select)
        print()
        print(f"External {args.external_cv}-fold CV x {args.external_repeats}: q2ex = {ncv.q2_ex:.3f} "
              f"+/- {ncv.q2_ex_sd:.3f}, RMSEcvex = {ncv.rmse_ex:.4g} +/- {ncv.rmse_ex_sd:.4g}")
        model.stats.extra["external_cv"] = {"q2_ex": ncv.q2_ex, "rmse_ex": ncv.rmse_ex,
                                            "q2_ex_sd": ncv.q2_ex_sd, "rmse_ex_sd": ncv.rmse_ex_sd}
    if len(te):
        try:
            test = structure_table(model, [atoms[i] for i in te], [names[i] for i in te], fs)
        except ValueError as exc:
            raise SystemExit(str(exc))
        model.evaluate_test(test, y[te])
        print(model.stats.summary())
    if model.is_linear:
        labels = (surface_channel_labels(fs, model._ac_spec()) if particle
                  else periodic_channel_labels(fs, model._ac_spec()))
        print(f"Co-pattern: the {args.top} channels that move the prediction most "
              f"(weight x spread over the training set):")
        for lab, w, sd in top_channels(model, labels, n=args.top):
            print(f"  {w * sd:+10.3g}  {lab}")
    if args.predictions:
        pred = np.full(len(atoms), np.nan)
        pred[idx] = model.stats.extra["y_fit"]
        if len(te) and "y_test_pred" in model.stats.extra:
            pred[te] = model.stats.extra["y_test_pred"]
        subset = np.array(["train"] * len(atoms), dtype=object)
        subset[te] = "test"
        write_predictions_csv(args.predictions, names, y, pred, subset)
        print(f"Predictions written to {args.predictions}")
    if args.save:
        save_model(args.save, model, extra={"dataset": args.dataset, "task": "regression",
                                            "activity": args.target or args.target_file})
        print(f"Model saved to {args.save}")
    print(f"Elapsed {time.time() - t0:.1f} s")


def _check_particle_options(args):
    """Refuse the options of `build-crystals` that the particle surface kernel has no use for.

    The particle surface kernel (plan item NT5) measures the ligand shell on the surface of its
    core: it has heights above that surface, but no periodic images, so no taper, no background
    and no layer heights; and it is a model of whole particles, not of sites.
    """
    bad = []
    if getattr(args, "site_file", None):
        bad.append("--site-file (the particle surface kernel is a model of whole particles)")
    if args.heights:
        bad.append("--heights (the heights of this kernel are --shell-heights, measured from "
                   "the surface of the core)")
    if args.oriented:
        bad.append("--oriented")
    if args.no_background:
        bad.append("--no-background (the kernel has no periodic background)")
    if bad:
        raise SystemExit("--kernel particle-surface does not take " + "; ".join(bad))
    lo, hi = args.shell_heights
    if not (0 <= lo < hi):
        raise SystemExit(f"--shell-heights needs 0 <= MIN < MAX, not {lo:g},{hi:g}")


def _build_site_model(args, atoms, names, t0):
    """build-crystals --site-file: one sample per measured site (plan items M5 and NT7)."""
    from cmfqsar.periodic import (crystal_table, elements_in, inorganic_fieldset,
                                  periodic_channel_labels, top_channels)
    from cmfqsar.sites import fit_site_model, read_site_values, site_names

    for flag, value in (("--target", args.target), ("--target-file", args.target_file),
                        ("--test-fraction", args.test_fraction), ("--descriptors",
                                                                  args.descriptors),
                        ("--descriptor-file", args.descriptor_file),
                        ("--external-cv", args.external_cv)):
        if value:
            raise SystemExit(f"--site-file takes one value per site, so {flag} has no meaning "
                             f"beside it")
    try:
        targets, unmatched = read_site_values(args.site_file, names, [len(a) for a in atoms],
                                              column=args.target_column)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if unmatched:
        print(f"  {len(unmatched)} structure names of {args.site_file} match no structure, "
              f"for example {unmatched[0]}")
    if not len(targets):
        raise SystemExit(f"{args.site_file} names no site of these structures")
    used = sorted(set(int(k) for k in targets.molecule))
    print(f"Loaded {len(atoms)} structures from {args.dataset}; {len(targets)} measured sites "
          f"in {len(used)} of them, from {args.site_file} (column {targets.name})")
    physchem = [f for f in args.fields.split(",") if f]
    if args.elements == "auto":
        elements = elements_in([atoms[i] for i in used], args.min_structures)
    elif args.elements == "none":
        elements = []
    else:
        elements = [e for e in args.elements.split(",") if e]
    fs = inorganic_fieldset(elements, physchem=physchem, charge_model=args.charges)
    print(f"  fields: {', '.join(sp.label for sp in fs.specs)}")
    crystals = list(crystal_table(atoms, fs, names).molecules)
    model = CMFModel(fieldset=fs, method=args.method, normalize=True, kernel_source="periodic",
                     ac_sigma=args.sigma, ac_d_max=args.cutoff, pbc_taper=args.taper,
                     pbc_background=not args.no_background, kernel_layer=args.kernel_layer,
                     ac_block_weights=_block_weights(args.block_weights),
                     ac_block_groups=_block_groups(args.block_groups, fs),
                     ac_block_rho=args.block_rho)
    print(f"Kernel: the profile of every site, neighbours to {args.cutoff:g} A, channels every "
          f"{args.sigma:g} A. The folds hold out whole structures, so no structure is predicted "
          f"from its own other sites.")
    seed = None if args.cv_no_shuffle else args.seed
    try:
        res = fit_site_model(model, crystals, targets, lams=_floats(args.lams),
                             folds=args.folds, seed=seed,
                             progress=lambda m: print(f"  {m}", flush=True))
    except ValueError as exc:
        raise SystemExit(str(exc))
    print(f"Best ridge parameter {res['lam']:g}: q2 = {res['q2']:.3f}, RMSEcv = "
          f"{res['rmse_cv']:.4g} ({res['folds']} folds over {res['structures']} structures)")
    print(model.stats.summary())
    if model.is_linear:
        labels = periodic_channel_labels(fs, model._ac_spec())
        print(f"Co-pattern: the {args.top} channels that move the prediction of a site most "
              f"(weight x spread over the training sites):")
        for lab, w, sd in top_channels(model, labels, n=args.top):
            print(f"  {w * sd:+10.3g}  {lab}")
    if args.predictions:
        import csv
        fit = model.stats.extra.get("y_fit")
        with open(args.predictions, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["site", "structure", "index", "measured", "predicted_cv", "fitted"])
            for r, label in enumerate(site_names(crystals, targets)):
                w.writerow([label, names[int(targets.molecule[r])], int(targets.atom[r]),
                            f"{targets.y[r]:.6g}", f"{res['y_cv'][r]:.6g}",
                            "" if fit is None else f"{fit[r]:.6g}"])
        print(f"Predictions written to {args.predictions}")
    if args.save:
        save_model(args.save, model, extra={"dataset": args.dataset, "task": "regression",
                                            "activity": f"{targets.name} per site",
                                            "site_file": args.site_file})
        print(f"Model saved to {args.save}; `cmf sites` predicts every site of a new "
              f"structure with it")
    print(f"Elapsed {time.time() - t0:.1f} s")


def cmd_diagnose(args):
    """Ask a data set the questions that should precede modelling it (item C6)."""
    import json as _json

    from cmfqsar.diagnose import ALPHAS, diagnose

    ds = load_dataset(args.dataset, activity_prop=args.activity,
                      activity_file=args.activity_file)
    y = np.asarray(ds.activity, float)
    alphas = tuple(float(a) for a in args.alphas.split(",")) if args.alphas else ALPHAS
    routes = tuple(args.routes) if args.routes else ("aligned", "counts", "invariant",
                                                     "descriptors")
    named = [c for c in (args.descriptors or "").split(",") if c]
    d = diagnose(ds.mols, ds.names, y, alphas=alphas, folds=args.folds, seed=args.seed,
                 charge_model=args.charges, param_scheme=args.params, routes=routes,
                 activity_prop=ds.activity_prop, descriptors=named,
                 progress=(lambda m: print(f"  ... {m}", flush=True)) if args.verbose else None)
    print(d.report())
    if args.json:
        with open(args.json, "w") as fh:
            _json.dump(d.to_dict(), fh, indent=1)
        print(f"\nwritten to {args.json}")
    return 0


#: the default block size of the screen subcommand, from cmfqsar.screen
SCREEN_CHUNK = 500


def _engine_note(engine) -> str:
    """What to print about the kernel implementation a run will use."""
    from cmfqsar import fastkernel
    from cmfqsar.kernels import use_compiled

    if not use_compiled(engine):
        return ", NumPy kernels"
    return f", compiled kernels on {fastkernel.threads()} threads"


def cmd_screen(args):
    """Score a library block by block, never holding more than one block of it."""
    from cmfqsar.screen import ScreenSpec, screen

    model, _extra = load_model(args.model)
    if model.train is None:
        raise SystemExit("the model file carries no training molecules, so nothing can be scored "
                         "against it")
    cutoff = args.cutoff
    if cutoff is not None and str(cutoff).lower() not in ("auto", "none", "off"):
        cutoff = float(cutoff)
    elif cutoff is not None and str(cutoff).lower() in ("none", "off"):
        cutoff = None
    spec = ScreenSpec(chunk=max(1, int(args.chunk)), top=max(0, int(args.top)),
                      beta=float(args.beta), larger_is_better=not args.smaller_is_better,
                      pose=bool(args.pose), restarts=int(args.pose_restarts),
                      conformers=int(args.pose_conformers), cutoff=cutoff,
                      engine=args.engine)
    print(f"Screening {args.library} against {os.path.basename(args.model)}: "
          f"{model.train.n_mol} training molecules, blocks of {spec.chunk}"
          + (", posing every molecule first" if spec.pose else "")
          + (f", ranking by mean - {spec.beta:g} sd" if spec.beta else "")
          + (f", cutoff {spec.cutoff}" if spec.cutoff is not None else "")
          + _engine_note(spec.engine))

    last = [0.0]

    def progress(n, seconds):
        if seconds - last[0] >= 2.0:
            last[0] = seconds
            print(f"  {n} scored ({n / seconds:.0f} per second)", flush=True)

    rep = screen(model, args.library, spec, out=args.out, progress=progress)
    print(rep.describe())
    if rep.failures:
        print("molecules that could not be read or typed: " + ", ".join(rep.failures[:5])
              + (" ..." if len(rep.failures) > 5 else ""))
    if rep.out_path:
        print(f"written {rep.out_path}")


ALIGN_WAYS = ("mcs", "field", "variance", "pocket", "plane", "cavity")


def _write_sdf(path, rdmols, fields, names):
    """Write the molecules with the coordinates their fields now carry."""
    from rdkit import Chem
    with Chem.SDWriter(path) as w:
        for m, mol, nm in zip(rdmols, fields, names):
            mm = Chem.Mol(m)
            conf = mm.GetConformer()
            for i, xyz in enumerate(mol.coords):
                conf.SetAtomPosition(i, [float(v) for v in xyz])
            mm.SetProp("_Name", nm)
            w.write(mm)


def _reference_index(names, spec, y=None):
    """Which molecule the others are aligned onto: an index, a name, or the default rule."""
    if spec is None:
        import numpy as _np
        if y is not None and _np.isfinite(y).sum() >= 2:
            # the largest molecule of the most active quarter, the rule make_mittal_examples uses
            thr = float(_np.nanpercentile(y, 75))
            cand = [i for i in range(len(names)) if _np.isfinite(y[i]) and y[i] >= thr]
            return cand[0] if cand else 0
        return 0
    try:
        return int(spec)
    except (TypeError, ValueError):
        pass
    for i, n in enumerate(names):
        if n == spec:
            return i
    raise SystemExit(f"no molecule called {spec!r}; give an index or one of: "
                     + ", ".join(names[:6]) + (" ..." if len(names) > 6 else ""))


def cmd_align(args):
    """Put a set of molecules in one frame, by the criterion of ALIGN_WAYS that is asked for."""
    import numpy as np

    ds = load_dataset(args.dataset, activity_prop=args.activity,
                      activity_file=args.activity_file)
    y = np.asarray(ds.activity, float)
    model = None
    if args.model:
        model, _extra = load_model(args.model)
        fieldset = model.fieldset
    else:
        physchem, props = _split_fields(args.fields) if args.fields else (["electrostatic", "steric", "hydrophobic", "hba", "hbd"], [])
        fieldset = FieldSet.create(physchem=physchem, alpha=args.alpha,
                                   atom_properties=props)
    mf = [build_fields(m, fieldset, n) for m, n in zip(ds.mols, ds.names)]
    before = [np.array(f.coords, copy=True) for f in mf]
    way = args.by
    if way in ("variance", "pocket") and model is None:
        raise SystemExit(f"--by {way} aligns by what a model says, so it needs --model")
    if way == "pocket" and not args.pocket:
        raise SystemExit("--by pocket needs --pocket STRUCTURE")
    guard = None if args.max_rmsd is not None and args.max_rmsd <= 0 else args.max_rmsd
    # a restart that draws another orientation moves the molecule far, so a guard that is still
    # on rejects exactly what the option was switched on for
    if getattr(args, "any_orientation", False) and guard is not None:
        print(f"Note: --any-orientation draws orientations that lie more than {guard:g} A from "
              f"the input pose, which --max-rmsd then rejects. Pass --max-rmsd 0 to search "
              f"freely.")

    if way == "plane":
        from cmfqsar.planealign import plane_align_dataset
        ref = None
        if args.pose == "auto" or args.refine:
            ref = _reference_index(list(ds.names), args.reference, y)
        what = {"flat": "flat, the flattest face down", "flat-up": "flat, the other face down",
                "upright": "upright on the most basic nitrogen",
                "auto": "flat on either face or upright, whichever is most similar in field to "
                        "the reference"}[args.pose]
        print(f"Posing {len(mf)} molecules on the surface z = 0: {what}"
              + (f"; reference {ds.names[ref]}, its input pose kept" if ref is not None else "")
              + (f"; refined in the {args.refine.replace('+', ' and ')} by the field similarity"
                 if args.refine else ""))
        res = plane_align_dataset(list(ds.mols), list(ds.names), pose=args.pose,
                                  height=args.height, anchor_height=args.anchor_height,
                                  ref_index=ref, fieldset=fieldset, refine=args.refine,
                                  restarts=args.restarts, seed=args.seed)
        mf = [build_fields(m, fieldset, n) for m, n in zip(ds.mols, ds.names)]
        for r in res:
            print("  " + r.describe())
    elif way == "mcs":
        from cmfqsar.align import align_dataset
        ref = _reference_index(list(ds.names), args.reference, y)
        print(f"Aligning {len(mf)} molecules onto {ds.names[ref]} by maximum common substructure"
              + (", then refining on the field similarity" if args.field_refine else ""))
        log = align_dataset(list(ds.mols), ref, use_mcs=True, field_refine=args.field_refine,
                            fieldset=fieldset)
        mf = [build_fields(m, fieldset, n) for m, n in zip(ds.mols, ds.names)]
        for nm, line in zip(ds.names, log):
            print(f"  {nm:30s} {line}")
    elif way == "cavity":
        from cmfqsar.align import cavity_align as cavity_align_dataset
        print(f"Putting {len(mf)} hosts in the frame of their own cavity: the origin at the "
              f"centroid of the macrocycle's donor atoms, z along the unique axis of the donors")
        log = cavity_align_dataset(list(ds.mols))
        mf = [build_fields(m, fieldset, n) for m, n in zip(ds.mols, ds.names)]
        for nm, line in zip(ds.names, log):
            print(f"  {nm:30s} {line}")
    elif way == "field":
        from cmfqsar.decoys import align_decoys
        ref = _reference_index(list(ds.names), args.reference, y)
        keep = [i for i in range(len(mf)) if i != ref] if args.reference is not None else None
        reference = AtomTable.from_molecules([mf[ref]]) if args.reference is not None \
            else (model.train if model is not None else AtomTable.from_molecules(mf))
        what = (f"the pose of {ds.names[ref]}" if args.reference is not None
                else ("the model's training set" if model is not None else "the set itself"))
        print(f"Aligning {len(mf)} molecules by maximum field similarity to {what} "
              f"({args.restarts} restarts)")
        res = align_decoys(mf, reference, fieldset, restarts=args.restarts, seed=args.seed)
        for nm, r in zip(ds.names, res):
            print(f"  {nm:30s} similarity {r.similarity_before:.3f} -> "
                  f"{r.similarity_after:.3f}")
    elif way == "variance":
        if args.flexible:
            from cmfqsar.flexalign import flexible_align
            print(f"Aligning {len(mf)} molecules by prediction confidence, rigid motion and the "
                  f"rotatable bonds, from {args.conformers} conformations")
            res = flexible_align(mf, list(ds.mols), model, max_rmsd=guard,
                                 restarts=args.restarts, conformers=args.conformers,
                                 any_orientation=args.any_orientation)
        else:
            from cmfqsar.varalign import variance_align
            print(f"Aligning {len(mf)} molecules by prediction confidence (rigid)"
                  + (f", at most {guard} A from the input pose" if guard else ""))
            res = variance_align(mf, model, max_rmsd=guard, restarts=args.restarts,
                                 any_orientation=args.any_orientation)
        for r in res:
            print(f"  {r.name:28s} variance {r.variance_before:8.4f} -> "
                  f"{r.variance_after:8.4f}   moved {r.rmsd:5.2f} A"
                  + ("   [at the displacement limit]" if r.limited else ""))
    else:
        from cmfqsar.complementarity import pocket_fields
        from cmfqsar.pocketalign import pocket_align, summarise
        from cmfqsar.protein import read_structure
        prot = read_structure(args.pocket, keep_waters=False)
        pocket = pocket_fields(prot, fieldset)
        print(f"Aligning {len(mf)} molecules inside the pocket of "
              f"{prot.name or args.pocket} ({pocket.n_atoms} atoms), complementarity weighted "
              f"{args.pocket_weight:g} against the confidence")
        res = pocket_align(mf, model, pocket, pocket_weight=args.pocket_weight,
                           max_rmsd=guard, restarts=args.restarts,
                           any_orientation=args.any_orientation)
        for r in res:
            print("  " + r.describe())
        st = summarise(res)
        print(f"  median: variance {st['variance_before']:.4f} -> {st['variance']:.4f}, "
              f"pocket {st['pocket_before']:+.3f} -> {st['pocket']:+.3f}, "
              f"moved {st['moved']:.2f} A, {st['at_the_guard']} of {st['n']} at the guard")

    moved = [float(np.sqrt(np.mean(np.sum((f.coords - b) ** 2, axis=1))))
             for f, b in zip(mf, before)]
    print(f"Moved: median {float(np.median(moved)):.2f} A, largest "
          f"{float(np.max(moved)):.2f} A")
    if args.judge and model is not None:
        from cmfqsar.varalign import ensemble_similarity
        print(f"Mean field similarity within the set: "
              f"{ensemble_similarity(mf, fieldset.specs):.3f}")
    if args.out:
        _write_sdf(args.out, list(ds.mols), mf, list(ds.names))
        print(f"Aligned structures written to {args.out}")
    else:
        print("Nothing written: give --out to keep the result.")


def _conformal_half_width(model, level=0.9):
    """The model's own half width, from its stored out-of-fold predictions where it has them."""
    import numpy as np
    from cmfqsar.conformal import calibrate
    y = np.asarray(getattr(model, "y", None), float) if getattr(model, "y", None) is not None \
        else None
    ycv = model.stats.extra.get("y_cv") if model.stats is not None else None
    if y is not None and ycv is not None and len(np.ravel(ycv)) == len(y):
        h = float(np.ravel(calibrate(y, np.ravel(ycv), level=level).half_width())[0])
        return h, "from the model's own cross-validated residuals"
    if model.stats is not None and np.isfinite(model.stats.rmse_cv):
        return 1.645 * float(model.stats.rmse_cv), "1.645 times the cross-validated error"
    return float("nan"), "unknown"


def cmd_lowrank(args):
    """Fit a model in the space of a few hundred landmarks instead of the molecules (item B6)."""
    import numpy as np

    from cmfqsar import lowrank as LR
    from cmfqsar.model import r2_score, rmse

    t0 = time.time()
    ds = load_dataset(args.dataset, activity_prop=args.activity)
    y = np.asarray(ds.activity, float)
    keep = np.isfinite(y)
    if keep.sum() < 5:
        raise SystemExit("fewer than five molecules carry an activity")
    mols = [m for m, k in zip(ds.mols, keep) if k]
    names = [n for n, k in zip(ds.names, keep) if k]
    y = y[keep]
    physchem, atom_props = _split_fields(args.fields)
    fieldset = FieldSet.create(physchem=physchem, atom_properties=atom_props,
                               alpha=float(args.alpha), charge_model=args.charges,
                               param_scheme=args.param)
    table = AtomTable.from_molecules([build_fields(m, fieldset, n)
                                      for m, n in zip(mols, names)])
    specs = [s for s in fieldset.specs if s.enabled]
    print(f"{len(y)} molecules from {args.dataset}, {len(specs)} fields at alpha "
          f"{args.alpha:g}")

    kind, _, size = str(args.landmarks).partition(":")
    ff = _fourier_for(args.landmarks, table, fieldset, args.seed)
    if ff is not None:
        low, how = ff
        Z = None
    elif kind == "grid":
        spacing = float(size or 2.0)
        Z = LR.gaussian_centres(table, spacing, len(specs))
        how = f"a grid of Gaussian centres {spacing:g} A apart"
    elif kind == "molecules":
        want = int(size or 80)
        Z, rows = LR.landmark_molecules(table, want, seed=args.seed)
        how = f"{Z.n_mol} of the molecules themselves"
    elif kind == "atoms":
        spacing = float(size or 0.75)
        Z = LR.landmark_atoms(table, len(specs), molecules=min(200, table.n_mol),
                              min_distance=spacing, seed=args.seed)
        how = (f"the atoms of {min(200, table.n_mol)} molecules, thinned to {spacing:g} A "
               f"apart")
    else:
        raise SystemExit(f"--landmarks takes grid:SPACING, atoms:SPACING, molecules:N, "
                         f"fourier:N or lattice:TOL, not {args.landmarks!r}")
    if args.train:
        if kind != "molecules":
            raise SystemExit("--train needs landmarks that are molecules: --landmarks "
                             "molecules:N")
        fieldset = _train_fields(args, fieldset, table, y, rows)
    if Z is not None:
        low = LR.build(Z, fieldset, normalize=True, kind=kind)
        print(f"  {how}: {Z.n_mol} landmarks, {low.rank} columns of features")
    else:
        print(f"  {how}: {low.rank} columns of features")

    g = LR.gram(low, table, y, block=args.block)
    exact_bytes = LR.memory(len(y), low.rank, len(specs), exact=True)
    low_bytes = LR.memory(len(y), low.rank, len(specs))
    print(f"  the fit needs {low_bytes / 1e6:.1f} MB where the exact kernels need "
          f"{exact_bytes / 1e6:.1f} MB"
          + ("" if low_bytes <= exact_bytes else
             f"; this set is small enough that the exact kernel is the cheaper of the two, and "
             f"the two cross at about {low.rank} molecules"))

    lams = _floats(args.lams) if args.lams else (1e-3, 1e-2, 0.1, 1.0)
    rows = []
    for lam in lams:
        ev = LR.log_evidence(g, float(lam))
        pred, _which = LR.cross_validate(low, table, y, float(lam), folds=args.folds,
                                         seed=args.seed, block=args.block)
        rows.append((float(lam), float(ev), float(r2_score(y, pred)), float(rmse(y, pred))))
        print(f"    ridge {lam:<8g} evidence {ev:+.2f}  q2 {rows[-1][2]:+.3f}  "
              f"RMSEcv {rows[-1][3]:.3f}")
    pick = max(rows, key=lambda r: r[1] if args.select == "evidence" else r[2])
    lam = pick[0]
    print(f"  chosen by the {args.select}: ridge {lam:g}, q2 {pick[2]:+.3f}, "
          f"RMSEcv {pick[3]:.3f}")

    w, b = LR.fit(g, lam)
    Phi = low.transform(table, block=args.block)
    fitted = LR.predict(Phi, w, b)
    print(f"  fit: r2 {r2_score(y, fitted):+.3f}, RMSE {rmse(y, fitted):.3f}")
    if args.csv:
        import csv
        with open(args.csv, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["name", "measured", "fitted"])
            for n, a, p in zip(names, y, fitted):
                writer.writerow([n, f"{a:.4f}", f"{p:.4f}"])
        print(f"  {len(names)} rows written to {args.csv}")
    if args.features:
        _write_features(args, low, fieldset, names, y, Phi)
    if args.atom_cofield:
        if Z is None:
            raise SystemExit("--atom-cofield needs landmarks in space (grid, atoms or "
                             "molecules), not Fourier features")
        _write_atom_cofield(args, low, fieldset, table, names, y, Phi, lam)
    if args.cofield:
        if Z is None:
            raise SystemExit("--cofield needs landmarks in space (grid, atoms or molecules), "
                             "not Fourier features")
        _write_cofield(args.cofield, low, w)
    print(f"Elapsed {time.time() - t0:.1f} s")


def _train_fields(args, fieldset, table, y, landmark_rows):
    """`cmf lowrank --train`: the attenuation and the weight of every field trained by gradient
    (plan item ND2).  Returns the field set with the trained settings."""
    import numpy as np

    from cmfqsar import learnable as L

    if not L.available():
        raise SystemExit(L.INSTALL)
    what = {w.strip() for w in str(args.train).split(",") if w.strip()}
    unknown = what - {"widths", "weights"}
    if unknown or not what:
        raise SystemExit("--train takes widths, weights or widths,weights, not "
                         f"{args.train!r}")
    learn = (["alpha"] if "widths" in what else []) + (["weights"] if "weights" in what else [])
    learn.append("lam")
    specs = [s for s in fieldset.specs if s.enabled]
    packed = L.pack(table, specs)
    n = table.n_mol
    rng = np.random.RandomState(args.seed)
    held = int(round(float(args.train_holdout) * n))
    order = rng.permutation(n)
    valid = np.sort(order[:held])
    out = set(valid.tolist())
    train = np.array([i for i in range(n) if i not in out])
    land = np.array([i for i in landmark_rows if i not in out])
    if len(train) < 10 or len(land) < 2:
        raise SystemExit("--train: too few molecules are left after the held-out part")
    lams = _floats(args.lams) if args.lams else (0.1,)
    res = L.train(packed, y, train, land, valid=valid if held else None,
                  alpha=[s.alpha for s in specs], h=[s.h for s in specs], lam=float(lams[0]),
                  learn=learn, normalize="cosine", steps=args.train_steps, seed=args.seed,
                  predict=[])
    best = min(h["cv"] for h in res.history)
    print(f"  trained {' and '.join(sorted(what))} by gradient: {len(res.history)} evaluations "
          f"in {res.seconds:.1f} s; the out-of-fold error of the training part, as a share of "
          f"its variance, went from {res.start['cv']:.3f} to {best:.3f}")
    if held:
        kept = min(h["valid_rmse"] for h in res.history)
        print(f"  early stopping on {held} held-out molecules: their RMSE went from "
              f"{res.start['valid_rmse']:.3f} to {kept:.3f}; the settings of that evaluation "
              "are kept")
    else:
        print("  no molecules were held out, so the settings at the lowest error are kept; "
              "on a small series these can fit the training part too closely")
    print(f"    {'field':<16}{'attenuation':>14}{'trained':>10}{'weight':>10}{'trained':>10}")
    for s, a, w in zip(specs, res.alpha, res.h):
        print(f"    {s.name:<16}{s.alpha:>14.3g}{a:>10.3g}{s.h:>10.3g}{w:>10.3g}")
    return L.fieldset_of(res, fieldset)


def _write_cofield(prefix, low, w):
    """`cmf lowrank --cofield`: the co-field of every field as a Gaussian cube file."""
    import numpy as np

    from cmfqsar import lowrank as LR
    from cmfqsar.cofields import evaluate_gaussians, export_cube, make_grid

    grid = make_grid(np.asarray(low.landmarks.coords, float))
    points = grid.points()
    for f, spec in enumerate(low.specs):
        centres, coeffs, widths = LR.cofield_gaussians(low, w, f)
        volume = evaluate_gaussians(points, centres, coeffs, widths).reshape(grid.shape)
        path = f"{prefix}_{spec.name.replace(':', '-')}.cube"
        export_cube(path, grid, volume, title=f"CMF co-field of the field {spec.name}")
        print(f"  co-field of {spec.name} (attenuation {spec.alpha:.3g}) written to {path}")


def _write_atom_cofield(args, low, fieldset, table, names, y, Phi, lam):
    """`cmf lowrank --atom-cofield`: the co-field of every field at every atom (item ND14c).

    The value at an atom is what one atom of weight one at that place adds to the prediction
    through one field.  The values are atom features for a network that reads atoms, such as
    the atom network of `cmfqsar.device.train_device` (one network with shared weights on every
    atom, a sum over the atoms, a second network).  A molecule of the data set reads a model
    that was fitted without its fold, so that its values do not hold its own activity; the
    molecules of `--features-for` read the model of the whole data set.
    """
    import numpy as np

    from cmfqsar import device as D

    W, _b, which = D.lowrank_fold_weights(low, Phi, y, lam, folds=args.folds, seed=args.seed)
    counts = np.diff(np.asarray(table.offsets, int))
    values = np.zeros((int(counts.sum()), len(low.specs)))
    owner = np.repeat(np.arange(table.n_mol), counts)
    for k in range(len(W) - 1):
        rows = np.flatnonzero(which == k)
        if len(rows):
            values[np.isin(owner, rows)] = D.lowrank_atom_cofield(low, W[k], table.subset(rows))
    blocks = [(list(names), "data", table, values)]
    if args.features_for:
        other = load_dataset(args.features_for, activity_prop=args.activity)
        tab = AtomTable.from_molecules([build_fields(m, fieldset, n)
                                        for m, n in zip(other.mols, other.names)])
        blocks.append((list(other.names), "other", tab, D.lowrank_atom_cofield(low, W[-1], tab)))
    fields = [s.name for s in low.specs]
    if str(args.atom_cofield).lower().endswith(".csv"):
        import csv
        with open(args.atom_cofield, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["name", "source", "atom", "symbol", "x", "y", "z"] + fields)
            for mol_names, source, tab, vals in blocks:
                xyz = np.asarray(tab.coords, float)
                for i, name in enumerate(mol_names):
                    sl = tab.slice(i)
                    symbols = tab.molecules[i].symbols
                    for k, at in enumerate(range(sl.start, sl.stop)):
                        writer.writerow([name, source, k + 1, symbols[k]]
                                        + [f"{c:.4f}" for c in xyz[at]]
                                        + [f"{v:.8g}" for v in vals[at]])
    else:
        np.savez_compressed(
            args.atom_cofield,
            names=np.array([n for b in blocks for n in b[0]]),
            source=np.array([b[1] for b in blocks for _n in b[0]]),
            counts=np.concatenate([np.diff(np.asarray(b[2].offsets, int))
                                   for b in blocks]).astype(np.int32),
            fields=np.array(fields),
            xyz=np.concatenate([np.asarray(b[2].coords, float) for b in blocks]),
            values=np.concatenate([b[3] for b in blocks]))
    total = int(sum(len(b[3]) for b in blocks))
    print(f"  the co-field of {len(fields)} fields at {total} atoms written to "
          f"{args.atom_cofield}; the {table.n_mol} molecules of the data set read a model "
          f"fitted without their fold ({len(W) - 1} folds, ridge {lam:g})"
          + (f", the {blocks[1][2].n_mol} molecules of {args.features_for} the model of the "
             f"whole data set" if args.features_for else ""))


def _write_features(args, low, fieldset, names, y, Phi):
    """The feature rows of `cmf lowrank --features`: the CMF vector of every molecule.

    The inner product of two rows is the (approximate) joint kernel of the two molecules, so
    the rows are what any method that takes vectors needs in order to use the fields: a
    network, a forest, a clustering.  `--features-for` adds the rows of other molecules in the
    same frame, made with the same landmarks, which is how a model fitted elsewhere on these
    rows is applied to new molecules.
    """
    import numpy as np

    rows_names, source, measured, rows = list(names), ["data"] * len(names), list(y), [Phi]
    if args.features_for:
        other = load_dataset(args.features_for, activity_prop=args.activity)
        table = AtomTable.from_molecules([build_fields(m, fieldset, n)
                                          for m, n in zip(other.mols, other.names)])
        rows.append(low.transform(table, block=args.block))
        rows_names += list(other.names)
        source += ["other"] * len(other.names)
        act = np.asarray(other.activity, float)
        if len(act) != len(other.names):              # a file without the activity
            act = np.full(len(other.names), np.nan)
        measured += list(act)
    X = np.vstack(rows)
    if str(args.features).lower().endswith(".csv"):
        import csv
        with open(args.features, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["name", "source", "measured"] + [f"f{k}" for k in range(X.shape[1])])
            for n, s, a, row in zip(rows_names, source, measured, X):
                writer.writerow([n, s, "" if not np.isfinite(a) else f"{a:.6g}"]
                                + [f"{v:.8g}" for v in row])
    else:
        np.savez_compressed(args.features, names=np.array(rows_names), source=np.array(source),
                            measured=np.asarray(measured, float), features=X)
    print(f"  {X.shape[0]} rows of {X.shape[1]} features written to {args.features}"
          + (f" ({len(names)} of the data set, {X.shape[0] - len(names)} of "
             f"{args.features_for})" if args.features_for else ""))


def cmd_isosteres(args):
    """Which groups are interchangeable at a position, by the co-field (plan item MC1)."""
    import numpy as np
    from rdkit import Chem

    from cmfqsar.bioisostere import biggest_core, build_table, substituents
    from cmfqsar.fields import build_fields

    model, _extra = load_model(args.model)
    model._require_linear("a bioisostere table")
    ds = load_dataset(args.molecules, activity_prop=args.activity)
    mols = [Chem.RemoveHs(m) for m in ds.mols]
    fields = [build_fields(m, model.fieldset, name=n) for m, n in zip(mols, ds.names)]
    print(f"{len(mols)} molecules from {args.molecules}")

    subs = substituents(mols, max_substituent=args.max_group)
    if not subs:
        raise SystemExit("no single bond of these molecules cuts into a core and a group of the "
                         "size asked for; --max-group raises the limit")
    core = args.core or biggest_core(subs, least=max(2, args.least))
    if core is None:
        raise SystemExit(f"no position carries {args.least} different groups in this file: a "
                         f"table needs a core several molecules share")
    half, how = _conformal_half_width(model, args.level)
    table = build_table(model, fields, core, subs, half_width=half, names=list(ds.names))
    print(f"  core {core}")
    print(f"  {len(table.groups)} groups on it")
    print(f"  conformal half width {half:.2f} at {args.level:.0%} ({how})")

    bound = 2.0 * half if args.within is None else float(args.within)
    inside = int(sum(1 for _a, _b, _d, c in table.rows() if abs(c) <= bound))
    total = len(table.groups) * (len(table.groups) - 1)
    if np.isfinite(bound):
        print(f"  the model cannot see a change smaller than {bound:.2f}, and {inside} of the "
              f"{total} ordered pairs are inside that")
        if inside > 0.9 * total:
            print("  nearly all of them are, so on this model the table says which groups are "
                  "closest rather than which are different")
    shown = table.groups[:args.groups]
    for g in shown:
        i = table.groups.index(g)
        order = [j for j in np.argsort(np.abs(table.change[i])) if j != i][:args.show]
        print(f"    {g}: " + ", ".join(
            f"{table.groups[j]} {table.change[i, j]:+.2f}"
            + ("" if abs(table.change[i, j]) <= bound else "*") for j in order))
    if len(shown) < len(table.groups):
        print(f"    ... and {len(table.groups) - len(shown)} further groups")
    if np.isfinite(bound):
        print("  a star marks a change the model can see; the rest are inside its own error")
    if args.csv:
        import csv
        with open(args.csv, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["group a", "group b", "field distance", "predicted change",
                        "inside the model's error"])
            for a, b, d, c in table.rows():
                w.writerow([a, b, f"{d:.4f}", f"{c:+.4f}",
                            "yes" if np.isfinite(bound) and abs(c) <= bound else "no"])
        print(f"  {len(table.groups) * (len(table.groups) - 1)} ordered pairs written to "
              f"{args.csv}")


def cmd_restriction(args):
    """Score a conformational restriction against a saved model (plan item MC9)."""
    import numpy as np
    from cmfqsar.conformers import generate_conformers, single_conformer
    from cmfqsar.fields import build_fields, combine_members
    from cmfqsar.fluctuation import variance_field, variance_fieldset
    from cmfqsar.restriction import (amounts_from, cofield_on_grid, correlation, grid_volumes,
                                     matched_pairs, score_pairs)
    from cmfqsar.cofields import make_grid
    from rdkit import Chem

    model, _extra = load_model(args.model)
    model._require_linear("the restriction score")
    if model.train is None:
        raise SystemExit("the model file carries no training molecules, so it has no co-field")
    ds = load_dataset(args.molecules, activity_prop=args.activity)
    mols = [Chem.RemoveHs(m) for m in ds.mols]
    y = np.asarray(ds.activity, float)
    if not np.isfinite(y).any():
        y = np.zeros(len(mols))
        print("  no activity in the file: the pairs are scored, but nothing is correlated")
    print(f"{len(mols)} molecules from {args.molecules}")

    pairs = matched_pairs(mols, y, ds.names)
    if not pairs:
        raise SystemExit("no pair of a flexible molecule and a restricted analogue here: the "
                         "rule wants one ring more, at least one rotatable bond fewer, nearly "
                         "the same atoms, and most of the structure in common")
    print(f"  {len(pairs)} pairs")

    fieldset = model.fieldset
    vfieldset = variance_fieldset(fieldset)
    specs = [s for s in fieldset.specs if s.enabled]
    vspecs = [s for s in vfieldset.specs if s.enabled]
    means, variances = [], []
    for k, m in enumerate(mols):
        ens = generate_conformers(m, n=int(args.conformers), seed=args.seed)
        n = max(ens.GetNumConformers(), 1)
        members = [build_fields(single_conformer(ens, i) if ens.GetNumConformers() > 1 else ens,
                                fieldset, name=f"{ds.names[k]}#{i}") for i in range(n)]
        means.append(combine_members(members, np.ones(len(members)), kind="conformers",
                                     name=ds.names[k]) if len(members) > 1 else members[0])
        variances.append(variance_field(members if len(members) > 1 else members * 2, fieldset,
                                        floor=args.floor, name=ds.names[k]))
    print(f"  {args.conformers} conformations per molecule")

    coords = np.vstack([model.train.coords] + [m.coords for m in means])
    grid = make_grid(coords, margin=args.margin, spacing=args.spacing)
    print(f"  grid {grid.shape} = {grid.n_points} points at {grid.spacing:.2f} A")
    amounts = amounts_from(cofield_on_grid(model, grid),
                           grid_volumes(means, variances, specs, vspecs, grid), grid,
                           [s.name for s in specs])
    scores = score_pairs(amounts, pairs)
    for s in scores:
        print("  " + str(s))
    if np.isfinite(y).any() and len(scores) >= 3:
        r = correlation([s.removed for s in scores], [s.gain for s in scores], seed=args.seed)
        word = ("rises with" if r[1] > 0 else "falls with" if r[2] < 0
                else "does not follow")
        print(f"  the potency gain {word} the share of intermittent field removed: "
              f"r {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}] over {len(scores)} pairs")
    if args.csv:
        import csv
        with open(args.csv, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["flexible", "restricted", "atoms in common", "rotatable bonds removed",
                        "relevant field kept", "intermittent field removed", "potency gain"])
            for p, s in zip(pairs, scores):
                w.writerow([p.names[0], p.names[1], f"{p.common:.3f}", p.rotatable_removed,
                            f"{s.kept:.4f}", f"{s.removed:.4f}", f"{s.gain:.3f}"])
        print(f"  {len(scores)} pairs written to {args.csv}")


def cmd_cofield(args):
    """The co-fields of a saved model on a grid, as cube files and as numbers."""
    import numpy as np

    if getattr(args, "cell", None):
        return _cofield_over_a_cell(args)

    from cmfqsar.cofields import (cofield_volume, cofield_with_error, export_cube, make_grid,
                                  molfield_volume, noise_level, overlap_volume)
    from cmfqsar.nonlinearity import (atom_interactions, cofield_spread, curvature_field,
                                      interaction_modes, local_cofield_volume,
                                      nonlinearity_indices, pair_interaction_field)

    model, _extra = load_model(args.model)
    if args.kind in ("cofield", "overlap"):
        try:
            model._require_linear("co-fields")
        except ValueError as e:
            if model.is_linear:
                raise
            raise SystemExit(
                f"{e}\n--kind local draws the co-field of the linear model tangent to this one "
                f"at --molecule, and --kind spread the mean of those over the training molecules "
                f"and how far they differ (manual: The co-field of a nonlinear model).")
    else:
        model._require_fields("co-fields")
    if model.train is None:
        raise SystemExit("the model file carries no training molecules, so it has no grid")
    endpoint = getattr(args, "endpoint", "primary") or "primary"
    if endpoint != "primary":
        # a two-endpoint model carries the other endpoint's dual coefficients and their
        # difference; swapping them in turns every co-field into that endpoint's (item SC1)
        second = _extra.get("second_endpoint") if isinstance(_extra, dict) else None
        if second is None:
            raise SystemExit(f"--endpoint {endpoint} needs a model built with "
                             "--second-endpoint; this one has a single endpoint")
        key = "coef" if endpoint == "second" else "selectivity_coef"
        bias = "bias" if endpoint == "second" else "selectivity_bias"
        model.coef = np.asarray(second[key], float)
        model.bias = float(second[bias])
        which = (second["names"][1] if endpoint == "second"
                 else f"{second['names'][0]} - {second['names'][1]}")
        print(f"  co-fields of '{which}' (correlation {second['rho']:+.3f})")
    names = [sp.name for sp in model.fieldset.specs]
    asked = set(_split_fields(args.fields)[0]) if args.fields else None
    wanted = names if asked is None else [n for n in names if n in asked]
    if not wanted:
        raise SystemExit(f"none of those fields is in the model; it has {', '.join(names)}")
    grid = make_grid(model.train.coords, margin=args.margin, spacing=args.spacing)
    print(f"{os.path.basename(args.model)}: {model.train.n_mol} training molecules, "
          f"grid {grid.shape} at {args.spacing} A = {int(np.prod(grid.shape))} points")
    mol = None
    if args.molecule is not None:
        ds = load_dataset(args.molecule)
        mol = build_fields(ds.mols[0], model.fieldset, ds.names[0])
        print(f"  against {ds.names[0]} from {args.molecule}")
    sigma = None
    if args.z > 0 and model.task != "regression":
        # the error band of the co-field propagates noise in the activities, and a class label
        # carries none; the map itself is drawn as for any other model
        print(f"  the model is a {model.task} model, which has no noise level in the activities "
              f"to propagate, so the co-field is drawn unmasked (the error band is defined for "
              f"a regression model)")
        args.z = 0.0
    if args.z > 0:
        sigma, src = noise_level(model)
        print(f"  masking below {args.z:g} standard deviations, noise level {sigma:.3f} ({src})")
    if args.kind == "modes":
        if mol is None:
            raise SystemExit("--kind modes needs --molecule FILE")
        _print_modes(args, model, mol, names, wanted, atom_interactions, interaction_modes)
        return
    rows = []
    indices = {}
    if args.kind == "spread":
        try:
            idx = nonlinearity_indices(model)
        except ValueError as e:
            raise SystemExit(str(e))
        indices = {i.field: i.spread for i in idx}
        print("  non-linearity index: the share of the local co-fields' squared norm that is "
              "their spread over the training molecules (0 = linear)")
        for i in idx:
            print(f"    {i}")
    for f, name in enumerate(names):
        if name not in wanted:
            continue
        spread_mean = None
        if args.kind == "molecule":
            if mol is None:
                raise SystemExit("--kind molecule needs --molecule FILE")
            vol = molfield_volume(model, mol, f, grid)
        elif args.kind == "overlap":
            if mol is None:
                raise SystemExit("--kind overlap needs --molecule FILE")
            vol = overlap_volume(model, mol, f, grid)
        elif args.kind == "local":
            if mol is None:
                raise SystemExit("--kind local needs --molecule FILE")
            vol = local_cofield_volume(model, f, mol, grid)
        elif args.kind in ("pair", "curvature"):
            if mol is None:
                raise SystemExit(f"--kind {args.kind} needs --molecule FILE")
            try:
                if args.kind == "curvature":
                    vol = curvature_field(model, mol, f, grid)
                else:
                    if args.probe_atom is None:
                        raise SystemExit("--kind pair needs --probe-atom K, the atom of "
                                         "--molecule the fixed probe sits on (0-based)")
                    k = int(args.probe_atom)
                    if not 0 <= k < mol.n_atoms:
                        raise SystemExit(f"--probe-atom {k}: {mol.name} has {mol.n_atoms} atoms")
                    fp = f if not args.probe_field else names.index(args.probe_field)
                    vol = pair_interaction_field(model, mol, f, mol.coords[k], grid, f_probe=fp,
                                                 weight=float(mol.weights[k, fp]))
                    print(f"  fixed probe on atom {k} ({mol.symbols[k]}) of {mol.name}, field "
                          f"{names[fp]}, weight {float(mol.weights[k, fp]):+.4f}")
            except ValueError as e:
                raise SystemExit(str(e))
        elif args.kind == "spread":
            # the standard deviation of the local co-fields is the map this kind is named
            # after; their mean is written beside it, because it is the co-field to look at
            # for a model with a nonlinear layer
            sp = cofield_spread(model, f, grid)
            vol, spread_mean = sp.sd, sp.mean
        else:
            vol = cofield_volume(model, f, grid)
        kept = float("nan")
        if args.z > 0 and args.kind == "cofield":
            ce = cofield_with_error(model, f, grid, sigma=sigma, z=args.z)
            covered = ce.sd > 0
            kept = float(np.mean(np.abs(ce.mean[covered]) > args.z * ce.sd[covered])) \
                if covered.any() else 0.0
            vol = ce.masked
        peak = float(np.max(np.abs(vol))) if vol.size else 0.0
        signed = float(vol.flat[int(np.argmax(np.abs(vol)))]) if vol.size else 0.0
        nl = float("nan")
        if spread_mean is not None:
            # the spread relative to the mean map, and the closed-form index of the field
            nl = indices.get(name, float("nan"))
            mpeak = float(np.max(np.abs(spread_mean))) if spread_mean.size else 0.0
            rows.append((name, peak, mpeak, kept, nl))
            print(f"  {name:16s} spread peak {peak:10.4f}   mean peak {mpeak:10.4f}   "
                  f"non-linearity index {nl:.3f}")
        else:
            rows.append((name, peak, signed, kept, nl))
            print(f"  {name:16s} peak {peak:10.4f} (signed {signed:+10.4f})"
                  + (f"   {kept:.0%} of the covered grid above {args.z:g} sd"
                     if kept == kept else ""))
        if args.out_prefix:
            path = f"{args.out_prefix}_{args.kind}_{name.replace(':', '_')}.cube"
            export_cube(path, grid, vol, mol,
                        title=f"CMF {args.kind} {name} of {os.path.basename(args.model)}")
            print(f"    written {path}")
            if spread_mean is not None:
                path = f"{args.out_prefix}_spreadmean_{name.replace(':', '_')}.cube"
                export_cube(path, grid, spread_mean, mol,
                            title=f"CMF mean local co-field {name} of {os.path.basename(args.model)}")
                print(f"    written {path}")
    if args.csv:
        import csv as _csv
        with open(args.csv, "w", encoding="utf-8", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["field", "peak", "signed_peak", "share_above_z", "nonlinearity"])
            for r in rows:
                w.writerow([r[0], f"{r[1]:.6g}", f"{r[2]:.6g}",
                            "" if r[3] != r[3] else f"{r[3]:.4f}",
                            "" if r[4] != r[4] else f"{r[4]:.4f}"])
        print(f"written {args.csv}")
    if not args.out_prefix and not args.csv:
        print("Nothing written: give --out-prefix for cube files or --csv for the table.")


def cmd_benchmark(args):
    """Run, list or check the benchmarks, which live in benchmarks/run_all.py."""
    import runpy
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "benchmarks", "run_all.py")
    if not os.path.isfile(path):
        raise SystemExit("the benchmarks are part of the source checkout and are not installed "
                         f"with the package; {path} is missing")
    argv = [path]
    for flag in ("list", "check", "tables", "manifest"):
        if getattr(args, flag, False):
            argv.append("--" + flag)
    if getattr(args, "readme", False):              # the spliced passages are part of --tables
        argv.append("--tables")
    if args.data_root:
        argv += ["--data-root", args.data_root]
    if getattr(args, "cif_root", None):
        argv += ["--cif-root", args.cif_root]
    if args.orca:
        argv.append("--orca")
    if getattr(args, "reproduce", None):
        argv += ["--reproduce", str(args.reproduce)]
    if getattr(args, "against_commit", False):
        argv.append("--against-commit")
    if args.name:                                   # the names are what --compute takes
        argv += ["--compute", *args.name]
        if getattr(args, "fresh", False):
            argv.append("--fresh")
        if not getattr(args, "rebuild", True):
            argv.append("--no-rebuild")
    saved = list(sys.argv)
    sys.argv = argv
    sys.path.insert(0, os.path.join(root, "benchmarks"))
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as exc:
        # run_all.py ends with sys.exit(main()); a zero is how it says it finished, and a
        # subcommand that raised SystemExit(0) would look like a failure to a caller
        code = exc.code if exc.code is not None else 0
        if code:
            raise
    finally:
        sys.argv = saved


def _is_crystal_model(model) -> bool:
    """Does this model take a periodic structure as its sample? (plan item M13)

    Two kernels do: the periodic field autocorrelation (``kernel_source="periodic"``) and the
    periodic overlap kernel (``pbc_overlap``).  A site model is fitted on the first of them but
    its samples are sites of a cell and not cells, which the stored records say.
    """
    return bool(getattr(model, "pbc_overlap", False)) or model.kernel_source == "periodic"


def _is_structure_model(model) -> bool:
    """Does this model read structure files rather than molecules? (plan item NT11)

    The two crystal kernels do, and so does the particle surface kernel when it is fitted with
    `build-crystals`, which splits every structure into its core and its ligand shell.
    """
    return _is_crystal_model(model) or model.kernel_source == "particle"


def _is_site_model(model) -> bool:
    """A model whose training samples are sites of a cell (plan item M5), not whole cells."""
    mols = list(getattr(model.train, "molecules", []) or [])
    return bool(mols) and all(getattr(m, "centre", None) is not None for m in mols)


def _crystal_predict_inputs(args, model):
    """The structures, targets and table of a crystal prediction: the periodic path of `predict`.

    ``--activity`` names a per-structure info key of the file and ``--activity-file`` a
    ``name,value`` CSV matched on the structure names, which is what `build-crystals` takes as
    ``--target`` and ``--target-file``.
    """
    from cmfqsar.periodic import crystal_targets, read_crystal_set, structure_table

    if _is_site_model(model):
        raise SystemExit("this model was fitted on sites of a cell (plan item M5), not on whole "
                         "cells, so one structure has as many answers as it has sites. Use "
                         "`cmf sites`, which writes one prediction per site (plan item MS2)")
    if args.align_variance is not None or args.aligned_out or args.align_pocket:
        raise SystemExit("a periodic model predicts a crystal, which has no pose to align: the "
                         "--align-* options and --aligned-out apply to molecules only")
    atoms, names = read_crystal_set(args.dataset, pbc=args.pbc)
    y = crystal_targets(atoms, names, key=args.activity, csv=args.activity_file,
                        column=args.activity_column)
    if model.kernel_source == "particle":
        kind = (f"the particle surface kernel, with the core taken as "
                f"'{getattr(model, 'particle_core', 'metals')}' as when it was fitted")
    elif getattr(model, "pbc_overlap", False):
        kind = "the periodic overlap kernel, which compares two cells point by point"
    else:
        kind = ("the periodic field autocorrelation, which is invariant to the choice of cell, "
                "origin and orientation")
    print(f"Read {len(atoms)} structures from {args.dataset}; the model uses {kind}.")
    try:
        table = structure_table(model, atoms, names)
    except ValueError as exc:
        raise SystemExit(str(exc))
    _check_contract(model, table.molecules, allow=args.allow_mismatch, crystals=True)
    return list(names), y, table


def cmd_predict(args):
    model, extra = load_model(args.model)
    if _is_structure_model(model):
        names, activity, table = _crystal_predict_inputs(args, model)
        return _report_predictions(args, model, extra, names, activity, table)
    ds = load_dataset(args.dataset, activity_prop=args.activity, activity_file=args.activity_file,
                      ensemble_by=(args.ensemble_by or None),
                      member_weight=(args.member_weight or None))
    mf = [build_fields(m, model.fieldset, n) for m, n in zip(ds.mols, ds.names)]
    _check_contract(model, mf, allow=args.allow_mismatch)
    if args.align_variance is not None:
        guard = None if args.align_variance <= 0 else args.align_variance
        how = "rigid"
        if args.align_flexible:
            how = "rigid motion and the rotatable bonds"
            if args.align_conformers:
                how += f", from {args.align_conformers} generated conformations"
        print(f"Aligning {len(mf)} molecules by prediction confidence ({how})"
              + (f" (max displacement {guard} A)" if guard else " (no displacement limit)")
              + (", every restart from another orientation" if args.align_any_orientation else "")
              + " ...")
        # the same warning as `align`: the guard undoes what the option asks for
        if args.align_any_orientation and guard is not None:
            print(f"Note: --align-any-orientation draws orientations that lie more than "
                  f"{guard:g} A from the input pose, which the displacement limit then rejects. "
                  f"Pass --align-variance 0 to search freely.")
        if args.align_flexible:
            from cmfqsar.flexalign import flexible_align
            res = flexible_align(mf, list(ds.mols), model, max_rmsd=guard,
                                 restarts=args.align_restarts,
                                 energy_slack=args.align_energy_slack,
                                 energy_weight=args.align_energy_weight,
                                 max_torsions=args.align_max_torsions,
                                 conformers=args.align_conformers,
                                 any_orientation=args.align_any_orientation)
        elif args.align_pocket:
            from cmfqsar.complementarity import pocket_fields
            from cmfqsar.pocketalign import pocket_align, summarise
            from cmfqsar.protein import read_structure
            prot = read_structure(args.align_pocket, keep_waters=False)
            pocket = pocket_fields(prot, model.fieldset)
            print(f"  inside the pocket of {prot.name or args.align_pocket}: "
                  f"{pocket.n_atoms} atoms, complementarity weighted {args.pocket_weight:g} "
                  f"against the confidence")
            res = pocket_align(mf, model, pocket, pocket_weight=args.pocket_weight,
                               max_rmsd=guard, restarts=args.align_restarts,
                               any_orientation=args.align_any_orientation)
            for r in res:
                print("  " + r.describe())
            s = summarise(res)
            print(f"  median: variance {s['variance_before']:.4f} -> {s['variance']:.4f}, "
                  f"pocket {s['pocket_before']:+.3f} -> {s['pocket']:+.3f}, "
                  f"moved {s['moved']:.2f} A, {s['at_the_guard']} of {s['n']} at the guard")
            res = []
        else:
            from cmfqsar.varalign import variance_align
            res = variance_align(mf, model, max_rmsd=guard, restarts=args.align_restarts,
                                 any_orientation=args.align_any_orientation)
        for r in res:
            print(f"  {r.name:28s} variance {r.variance_before:8.4f} -> {r.variance_after:8.4f}   "
                  f"moved {r.rmsd:5.2f} A   prediction {r.prediction_before:7.3f} -> {r.prediction_after:7.3f}"
                  + ("   [at the displacement limit]" if r.limited else ""))
        if args.aligned_out:
            from rdkit import Chem
            w = Chem.SDWriter(args.aligned_out)
            for m, mol, nm in zip(ds.mols, mf, ds.names):
                mm = Chem.Mol(m); conf = mm.GetConformer()
                for i, xyz in enumerate(mol.coords):
                    conf.SetAtomPosition(i, [float(v) for v in xyz])
                mm.SetProp("_Name", nm); w.write(mm)
            w.close()
            print(f"Aligned structures written to {args.aligned_out}")
    return _report_predictions(args, model, extra, list(ds.names), ds.activity,
                               AtomTable.from_molecules(mf))


#: below this share of the training set as the effective size of the weights, `predict --shift`
#: warns that the library hardly overlaps the training set.  In benchmarks/run_shift.py the
#: hold-out of one neighbourhood gave 6 % on average and every shift with overlap 36 % or more.
SHIFT_MIN_ESS = 0.10


def _model_blocks(model, table):
    """(train-train, library-train, library-library) field kernels on the model's own scale.

    A fresh model object fitted to the library would compute its own field scale from the
    library's mean self-overlap, which differs from the training set's whenever the fields are
    scaled; the three blocks would then not form one kernel, the matrix assembled from them is
    not positive semidefinite, and a distance computed from it is wrong.  These three come from
    the model's own field kernels, normalisation and scale.  Non-field descriptors are left out
    of all three, so the blocks agree with each other.
    """
    if not model.uses_fields:
        raise SystemExit("this needs the overlap kernel among the library molecules; the model "
                         f"uses the '{model.kernel_source}' kernel")
    K_train_f = model.K_fields_train
    if K_train_f is None:
        K_train_f = model._field_kernels(model.train, model.train, model.self_diag,
                                         model.self_diag)
    d_lib = model._self_kernels(table) if model.normalize else None
    K_train = model.joint_kernel(K_train_f)
    K_cross = model.joint_kernel(model._field_kernels(table, model.train, d_lib,
                                                      model.self_diag))
    K_lib = model.joint_kernel(model._field_kernels(table, table, d_lib, d_lib))
    return K_train, K_cross, K_lib


def _shifted_intervals(model, table, conf, names, yp, seed=0):
    """Weighted conformal intervals for a library unlike the training set (`predict --shift`).

    The stored out-of-fold errors are weighted by how typical each training molecule is of the
    molecules being predicted, w(x) = p_library(x) / p_train(x), from a kernel logistic regression
    that tells the two sets apart (:mod:`cmfqsar.shift`).  A molecule that no training molecule
    resembles gets an infinite interval: there is no evidence about its error.
    """
    from cmfqsar.shift import shifted_conformal

    if conf is None:
        raise SystemExit("--shift weights the model's calibration, and this model carries none; "
                         "build it with --conformal")
    if model.is_low_rank:
        raise SystemExit("--shift needs the kernel among the training molecules, which a "
                         "low-rank model does not keep")
    if len(names) < 2:
        raise SystemExit("--shift estimates how the predicted molecules differ from the training "
                         "set, which needs at least two of them")
    K_train, K_cross, K_lib = _model_blocks(model, table)
    try:
        rule, ratio, w_lib, diff = shifted_conformal(conf, K_train, K_cross, K_lib, seed=seed)
    except ValueError as exc:
        raise SystemExit(f"--shift: {exc}")
    lo, hi = rule.interval(yp, w_lib, diff)
    n_inf = int(np.sum(~np.isfinite(hi - lo)))
    print()
    print(f"Weighted conformal (--shift): {rule.describe()} of {len(rule.weights)}")
    print("  " + ratio.describe())
    print(f"  {n_inf} of {len(names)} molecules get no finite interval: the training set holds "
          f"too little like them to say how large their error is")
    if rule.ess < SHIFT_MIN_ESS * len(rule.weights):
        print(f"  warning: the weights are worth only {rule.ess:.1f} of {len(rule.weights)} "
              f"training molecules, so the library hardly overlaps the training set. In "
              f"benchmarks/run_shift.py such a library got 79-85 % coverage from the finite "
              f"weighted intervals at 90 %; the normalised interval (build "
              f"--conformal-normalise) kept 92.5 % there")
    for n, v, a, b, w in zip(names, yp, lo, hi, w_lib):
        span = f"[{a:7.3f}, {b:7.3f}]" if np.isfinite(b - a) else "[   -inf,    inf]"
        print(f"{n:30s} {v:8.3f}   {span}   weight {w:.3g}")
    return (lo, hi), {"shift_weight": w_lib}


def _report_predictions(args, model, extra, names, activity, table):
    """Predict `table`, print the predictions and write the CSV: the tail of `predict`.

    The molecular path and the periodic one share it, because what is said about a
    prediction -- the posterior variance, the confidence bound, the second endpoint, the
    conformal interval, the statistics against measured values -- does not depend on whether
    the sample was a molecule or a cell.
    """
    if model.is_linear and model.method in ("krr", "gp"):
        if args.rank_bound:
            # rank by a confidence bound rather than by the point estimate: a library is mostly
            # unlike the training set, and for those molecules a point estimate is the training
            # mean presented as a prediction
            score, yp, sd = model.rank_score(table, beta=float(args.rank_bound),
                                             larger_is_better=not args.smaller_is_better)
            var = sd ** 2
            order = np.argsort(-score if not args.smaller_is_better else score)
            print(f"Ranked by prediction {'-' if not args.smaller_is_better else '+'} "
                  f"{args.rank_bound:g} sd:")
            for i in order:
                print(f"{names[i]:30s} {score[i]:8.3f}   = {yp[i]:7.3f} "
                      f"{'-' if not args.smaller_is_better else '+'} "
                      f"{args.rank_bound:g} x {sd[i]:.3f}")
        else:
            yp, var = model.predict_with_variance(table)
            for n, v, s in zip(names, yp, var):
                print(f"{n:30s} {v:8.3f}   (GP var {s:.3g})")
    else:
        # the posterior variance is defined for the linear kernel only
        if args.rank_bound:
            raise SystemExit("--rank-bound needs a posterior, so it needs the linear kernel and "
                             "the krr or gp method; this model has neither")
        yp, var = model.predict(table), None
        for n, v in zip(names, yp):
            print(f"{n:30s} {v:8.3f}")
    sd_cols = None
    if getattr(args, "sd", False) or getattr(args, "tolerance", None) is not None:
        # the model as the fast level of a hierarchy (plan item MS1): the deviation in the units
        # of the activity, and the structures a tolerance sends back to the fine level
        from cmfqsar.surrogate import Handoff
        try:
            yp_sd, sd = model.predict_with_sd(table)
        except (ValueError, RuntimeError) as exc:
            raise SystemExit(f"--sd: {exc}")
        tol = getattr(args, "tolerance", None)
        flag = None if tol is None else sd > float(tol)
        print()
        print(f"Predictive standard deviation in the units of the activity (the fit attributes "
              f"a noise of {model.surrogate().noise_sd:.3f} to one measurement):")
        for i, n in enumerate(names):
            mark = "" if flag is None else ("   -> fine level" if flag[i] else "")
            print(f"{n:30s} {yp_sd[i]:8.3f} +/- {sd[i]:.3f}{mark}")
        sd_cols = {"predicted_sd": sd}
        if tol is not None:
            h = Handoff.of(sd, float(tol), y=activity, mean=yp_sd)
            print(h.describe())
            sd_cols["defer"] = flag.astype(float)
    second = extra.get("second_endpoint") if isinstance(extra, dict) else None
    yp2 = sel = None
    if second is not None:
        # the second endpoint rides on the same kernel: only its dual coefficients differ
        if not model.is_linear:
            raise SystemExit("a two-endpoint model is fitted on the linear kernel; this one has "
                             f"the '{model.kernel_layer}' layer")
        K_cross = model.test_kernel(table)
        yp2 = K_cross @ np.asarray(second["coef"], float) + float(second["bias"])
        sel = (K_cross @ np.asarray(second["selectivity_coef"], float)
               + float(second["selectivity_bias"]))
        a, b = second["names"]
        print()
        print(f"Both endpoints (correlation {second['rho']:+.3f}):")
        print(f"{'molecule':30s} {a[:12]:>12s} {b[:12]:>12s} {'difference':>12s}")
        for n, v1, v2, d in zip(names, yp, yp2, sel):
            print(f"{n:30s} {v1:12.3f} {v2:12.3f} {d:+12.3f}")
    if np.isfinite(activity).sum() >= 2:
        model.evaluate_test(table, activity)
        print(model.stats.summary())
    bounds = None
    conf = getattr(model, "conformal_", None)
    if conf is not None and args.conformal is not None:
        from cmfqsar.conformal import Conformal
        conf = Conformal(level=float(args.conformal), residuals=conf.residuals, kind=conf.kind,
                         difficulty=conf.difficulty, beta=conf.beta)
    if conf is not None:
        if not conf.usable:
            print(f"Conformal: {conf.describe()}")
        else:
            _yp, lo, hi = model.predict_interval(table)
            bounds = (lo, hi)
            print(f"Conformal: {conf.describe()}")
            for n, v, a, b in zip(names, yp, lo, hi):
                print(f"{n:30s} {v:8.3f}   [{a:7.3f}, {b:7.3f}]")
    shift_cols = None
    if getattr(args, "shift", False):
        bounds, shift_cols = _shifted_intervals(model, table, conf, names, yp,
                                                seed=getattr(args, "seed", 0) or 0)
    delivery_cols = None
    if getattr(args, "host_conc", None) is not None:
        delivery_cols = _delivery_report(args, names, yp, bounds)
    if args.out:
        extra_columns = {}
        if shift_cols:
            extra_columns.update(shift_cols)
        if delivery_cols:
            extra_columns.update(delivery_cols)
        if yp2 is not None:
            extra_columns.update({second["names"][1]: yp2, "difference": sel})
        if sd_cols:
            extra_columns.update(sd_cols)
        write_predictions_csv(args.out, names, activity, yp, ["test"] * len(names), var=var,
                              interval=bounds, extra_columns=extra_columns or None,
                              extra_formats={k: ".6g" for k in (delivery_cols or {})})
        print(f"Predictions written to {args.out}")


def _delivery_report(args, names, yp, bounds):
    """Print what each predicted constant means for a formulation, and return the CSV columns.

    Plan item SC2: the solubility gain, the fraction bound after a dilution and the release
    half-life, each from the 1:1 association constant (:mod:`cmfqsar.delivery`).  The ends of
    the conformal interval of the prediction, when the model carries one, give the ends of the
    interval of every quantity, because every quantity grows with the constant.
    """
    from cmfqsar.delivery import Delivery, format_time, rows

    try:
        d = Delivery(host_total=float(args.host_conc), intrinsic=args.intrinsic_solubility,
                     guest_total=args.guest_conc, dilution=float(args.dilution),
                     k_on=args.kon, temperature=float(args.temperature),
                     viscosity=float(args.viscosity), scale=args.activity_scale)
        lo, hi = bounds if bounds is not None else (None, None)
        recs = rows(names, yp, d, lo, hi)
    except ValueError as exc:
        raise SystemExit(f"--host-conc: {exc}")
    print()
    print(f"Delivery (plan item SC2), the prediction read as {args.activity_scale}: "
          f"{d.describe()}.")
    with_iv = bounds is not None
    if not with_iv:
        print("  The model carries no conformal calibration, so the quantities have no interval "
              "(build the model with --conformal to get one).")
    print(f"{'molecule':30s} {'K (L/mol)':>12s} {'solubility gain':>24s} "
          f"{'bound after dilution':>24s} {'half-life':>26s}")

    def cell(r, key, fmt):
        text = fmt(r[key])
        if with_iv:
            text += f" [{fmt(r[key + '_lo'])}, {fmt(r[key + '_hi'])}]"
        return text

    for r in recs:
        print(f"{r['name']:30s} {r['K']:12.4g} "
              f"{cell(r, 'solubility_gain', lambda v: f'{v:.3g}'):>24s} "
              f"{cell(r, 'bound_fraction', lambda v: f'{100 * v:.1f} %'):>24s} "
              f"{cell(r, 'half_life_s', format_time):>26s}")
    keys = [k for k in recs[0] if k != "name"] if recs else []
    return {k: [r[k] for r in recs] for k in keys}


def cmd_report(args):
    """One self-contained HTML file describing a saved model: item F4 of the plan.

    Everything comes out of the model file, so the report cannot disagree with the model and
    costs no refitting; what the file does not carry (a validation that was never run) is
    reported as missing rather than quietly left out.
    """
    from cmfqsar.report import ReportSpec, write_report

    model, extra = load_model(args.model)
    out = args.out or (os.path.splitext(args.model)[0] + ".html")
    spec = ReportSpec(spacing=args.spacing, margin=args.margin, level=args.level,
                      max_features=args.max_features, top_atoms=args.top_atoms,
                      cofield_z=args.cofield_z,
                      cofields=not args.no_cofields,
                      pharmacophore=not args.no_pharmacophore)
    t0 = time.time()
    write_report(out, model, extra=extra, title=args.title, spec=spec, source=args.model,
                 progress=lambda msg, frac: print(f"  {msg}", flush=True))
    size = os.path.getsize(out) / 1024.0
    print(f"Report written to {out} ({size:.0f} kB, self-contained) in {time.time() - t0:.1f} s")
    if args.open:
        import webbrowser
        webbrowser.open(f"file://{os.path.abspath(out)}")


def cmd_suggest(args):
    """Rank posed candidates by an acquisition rule: item E2 of the plan."""
    from cmfqsar.active import ACQUISITIONS, PURPOSE, suggest

    model, extra = load_model(args.model)
    ds = load_dataset(args.dataset, activity_prop=args.activity)
    mf = [build_fields(m, model.fieldset, n) for m, n in zip(ds.mols, ds.names)]
    _check_contract(model, mf, allow=args.allow_mismatch)
    table = AtomTable.from_molecules(mf)
    best = float(np.max(np.asarray(model.y, float)))
    print(f"Model {args.model}: {model.train.n_mol} molecules made so far, best activity "
          f"{best:.3f}")
    print(f"{len(ds)} candidates, ranked by {args.acquire}: {PURPOSE[args.acquire]}")
    picks = suggest(model, table, kind=args.acquire, n=args.top, beta=args.beta, xi=args.xi,
                    names=list(ds.names), max_similarity=args.max_similarity, batch_rule=args.batch_rule, seed=args.seed)
    for k, p in enumerate(picks, start=1):
        print(f"  {k:3d}. " + p.describe(args.acquire))
    if args.out:
        import csv
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["rank", "name", "predicted", "sd", args.acquire, "nearest_made"])
            for k, p in enumerate(picks, start=1):
                w.writerow([k, p.name, f"{p.mean:.4f}", f"{p.sd:.4f}", f"{p.score:.6f}",
                            f"{p.distance:.4f}"])
        print(f"  written to {args.out}")
    if args.acquire in ("greedy",):
        print("  note: this rule ignores the posterior entirely. A candidate unlike anything "
              "made so far is predicted at the training mean, and greedy acquisition cannot "
              "tell that answer from a real one.")


def cmd_design(args):
    """What to put at a position of a parent compound, ranked by the model: item E3.

    The model is a topomer model built here from the series, because the suggestion has to be
    posed by the same rule as the molecules it is being compared with, and because a model
    fitted on superimposed whole molecules has no way to place a group nobody has made.

    ``--kernel autocorrelation`` takes the other route (plan item SC7): the rotation-invariant
    kernel needs no frame, so the series needs no common scaffold and a candidate is built as a
    whole molecule and embedded once.  That is what makes a design loop possible on a table of
    guests, which share no scaffold at all; the core is then only what names the position being
    varied on the parent.
    """
    from rdkit import Chem
    from cmfqsar.design import design, fragment_smiles, read_fragments
    from cmfqsar.evidence import log_evidence
    from cmfqsar.topomer import (TopomerSpec, attachment_label, choose_core, cuttable_fraction,
                                 series_labels, substituents, topomer_fields)

    ds = load_dataset(args.dataset, activity_prop=args.activity, activity_file=args.activity_file)
    y = np.asarray(ds.activity, float)
    ok = np.isfinite(y)
    mols = [m for m, g in zip(ds.mols, ok) if g]
    names = [n for n, g in zip(ds.names, ok) if g]
    yy = y[ok]
    core = Chem.MolFromSmiles(args.core) if args.core else None
    if core is None and args.core_smarts:
        core = Chem.MolFromSmarts(args.core_smarts)
    how = "given"
    if core is None:
        core, how = choose_core(mols, mode=args.core_mode)
    if core is None:
        raise SystemExit("no scaffold found: give one with --core or --core-smarts")
    labels = series_labels(mols, core)
    share = cuttable_fraction(mols, core)
    print(f"{len(mols)} molecules; core {Chem.MolToSmiles(core)} ({how}), "
          f"{len(labels)} attachment points, cut cleanly in {share:.0%} of them")
    if share < 0.6:
        print("  warning: this core is fused to the rest of most of these molecules, so what "
              "comes off is not a substituent and the suggestions will not mean much")

    # what the series puts where, which decides the default position and names the known groups
    at_site = {}
    for mol in mols:
        for frag in substituents(mol, core):
            at_site.setdefault(attachment_label(frag), set()).add(Chem.MolToSmiles(frag))
    if args.position is not None:
        label = int(args.position)
        if label not in labels:
            raise SystemExit(f"position {label} is not one this series substitutes: "
                             f"{', '.join(str(k) + ' (' + str(len(v)) + ' groups)' for k, v in sorted(at_site.items()))}")
    else:
        label = max(at_site, key=lambda k: len(at_site[k]))
        print(f"  position {label} varies most ({len(at_site[label])} distinct groups); "
              f"--position picks another")

    spec = TopomerSpec(torsion=args.torsion, seed=args.seed)
    physchem, atom_props = _split_fields(args.fields)
    if args.kernel == "autocorrelation":
        return _design_invariant(args, ds, mols, names, yy, core, labels, at_site, physchem,
                                 atom_props, spec)
    best = None
    for alpha in _floats(args.alphas):
        fs = FieldSet.create(atom_properties=atom_props, physchem=physchem, alpha=alpha,
                             charge_model=args.charges, param_scheme=args.param)
        mf, log = topomer_fields(mols, names, fs, core=core, labels=labels, spec=spec)
        keep = [i for i, f in enumerate(mf) if f is not None]
        if len(keep) < 5:
            continue
        model = CMFModel(fieldset=fs, method="krr", normalize=True)
        table = AtomTable.from_molecules([mf[i] for i in keep])
        K = model.joint_kernel(model.prepare_training_kernels(table))
        for lam in _floats(args.lams):
            ev = log_evidence(K, yy[keep], float(lam), fit_bias=True)
            if np.isfinite(ev) and (best is None or ev > best[0]):
                best = (ev, float(alpha), float(lam), fs, table, keep, log)
    if best is None:
        raise SystemExit("too few molecules could be cut into substituents to fit anything")
    ev, alpha, lam, fs, table, keep, log = best
    for line in log[:3]:
        print("   " + line[:150])
    model = CMFModel(fieldset=fs, method="krr", params={"lam": lam}, normalize=True)
    model.fit(table, yy[keep], cv_folds=args.folds, cv_seed=0)
    print(f"Topomer model on {len(keep)} molecules: alpha {alpha:g}, lambda {lam:g} (by the "
          f"evidence), q2 {model.stats.q2:+.3f}, RMSEcv {model.stats.rmse_cv:.3f}")

    # only a molecule the rule can take apart can be a parent: the candidates are built by
    # replacing one of its groups, so the others have to be poseable as they are
    if args.parent:
        if args.parent not in names:
            raise SystemExit(f"no molecule called {args.parent!r} in {args.dataset}")
        p = names.index(args.parent)
        if p not in set(keep):
            raise SystemExit(f"{args.parent} cannot be cut into substituents by this core "
                             f"(it is one of the {len(mols) - len(keep)} that could not be "
                             f"posed), so it cannot be a parent; name another or give a core "
                             f"that comes off it at single acyclic bonds")
    else:
        p = int(keep[int(np.argmax(yy[keep]))])
        print(f"  parent: {names[p]}, the most active of those that can be posed "
              f"({yy[p]:.2f}); --parent picks another")
    frags = []
    if args.fragments in ("series", "both"):
        frags += sorted(at_site.get(label, []))
    if args.fragments in ("common", "both"):
        frags += read_fragments("common")
    if args.fragments not in ("series", "common", "both"):
        frags = read_fragments(args.fragments)
    seen = {fragment_smiles(f) for f in at_site.get(label, [])}

    res = design(model, mols[p], core, label, fragments=frags, labels=labels,
                 acquire=args.acquire, beta=args.beta, xi=args.xi, spec=spec,
                 parent_name=names[p], series=mols, series_names=names, series_y=yy,
                 known=seen, with_fields=args.fields_for)
    print()
    print(f"Parent {res.parent}: measured {res.parent_measured:.3f}, "
          f"predicted {res.parent_mean:.3f} +- {res.parent_sd:.3f}")
    print("  " + res.describe())
    for k, c in enumerate(res.top(args.top), start=1):
        print(f"  {k:3d}. " + c.describe())
        for row in c.fields:
            print("        " + row.describe())
    if res.failed:
        print(f"  could not be posed: {', '.join(res.failed[:6])}"
              + (" ..." if len(res.failed) > 6 else ""))
    print("  the poses are the topomer convention, not conformations: a suggestion is a "
          "statement about which group belongs here, not about how it will sit")
    if args.out:
        import csv
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["rank", "fragment", "position", "predicted", "sd", args.acquire,
                        "delta", "known", "made", "measured"])
            for k, c in enumerate(res.candidates, start=1):
                w.writerow([k, c.smiles, c.label, f"{c.mean:.4f}", f"{c.sd:.4f}",
                            f"{c.score:.6f}", f"{c.delta:+.4f}", int(c.known), c.made or "",
                            "" if not np.isfinite(c.measured) else f"{c.measured:.4f}"])
        print(f"  written to {args.out}")


def _design_invariant(args, ds, mols, names, yy, core, labels, at_site, physchem, atom_props,
                      spec):
    """The design loop on a model that needs no frame (plan item SC7).

    Nothing is superimposed and nothing is cut except the parent, whose group at the chosen
    position is the one being replaced; every molecule of the table is a training molecule,
    whether or not a scaffold comes off it.
    """
    from rdkit import Chem
    from cmfqsar.design import design, fragment_smiles, read_fragments
    from cmfqsar.evidence import log_evidence
    from cmfqsar.topomer import attachment_label, substituents

    fs = FieldSet.create(atom_properties=atom_props, physchem=physchem, alpha=1.0,
                         charge_model=args.charges, param_scheme=args.param)
    mf = [build_fields(m, fs, n) for m, n in zip(mols, names)]
    table = AtomTable.from_molecules(mf)
    model = CMFModel(fieldset=fs, method="krr", normalize=True,
                     kernel_source="autocorrelation", ac_sigma=args.ac_sigma,
                     ac_d_max=args.ac_dmax)
    K = model.training_kernel(table)
    best = None
    for lam in _floats(args.lams):
        ev = log_evidence(K, yy, float(lam), fit_bias=True)
        if np.isfinite(ev) and (best is None or ev > best[0]):
            best = (ev, float(lam))
    if best is None:
        raise SystemExit("the evidence could not be evaluated on any lambda")
    lam = best[1]
    model = CMFModel(fieldset=fs, method="krr", params={"lam": lam}, normalize=True,
                     kernel_source="autocorrelation", ac_sigma=args.ac_sigma,
                     ac_d_max=args.ac_dmax)
    model.fit(table, yy, cv_folds=args.folds, cv_seed=0)
    print(f"Invariant model on {len(mols)} molecules: lambda {lam:g} (by the evidence), "
          f"q2 {model.stats.q2:+.3f}, RMSEcv {model.stats.rmse_cv:.3f}")
    if args.parent:
        if args.parent not in names:
            raise SystemExit(f"no molecule called {args.parent!r} in {args.dataset}")
        p = names.index(args.parent)
    else:
        with_core = [i for i, m in enumerate(mols) if m.GetSubstructMatch(core)]
        if not with_core:
            raise SystemExit("no molecule of this table carries the core; give --parent or "
                             "another --core")
        p = int(with_core[int(np.argmax(yy[with_core]))])
        print(f"  parent: {names[p]}, the most active molecule that carries the core "
              f"({yy[p]:.2f}); --parent picks another")
    here = [f for f in substituents(mols[p], core)]
    if not here:
        raise SystemExit(f"{names[p]} does not come apart at this core, so there is no position "
                         f"to vary; name another parent or core")
    label = int(args.position) if args.position is not None else attachment_label(here[0])
    frags = []
    if args.fragments in ("series", "both"):
        frags += sorted(at_site.get(label, []))
    if args.fragments in ("common", "both"):
        frags += read_fragments("common")
    if args.fragments not in ("series", "common", "both"):
        frags = read_fragments(args.fragments)
    seen = {fragment_smiles(f) for f in at_site.get(label, [])}
    res = design(model, mols[p], core, label, fragments=frags, labels=labels,
                 acquire=args.acquire, beta=args.beta, xi=args.xi, spec=spec,
                 parent_name=names[p], series=mols, series_names=names, series_y=yy,
                 known=seen, with_fields=args.fields_for, pose="molecule", seed=args.seed)
    print()
    print(f"Parent {res.parent}: measured {res.parent_measured:.3f}, "
          f"predicted {res.parent_mean:.3f} +- {res.parent_sd:.3f}")
    print("  " + res.describe())
    for k, c in enumerate(res.top(args.top), start=1):
        print(f"  {k:3d}. " + c.describe())
        if c.molecule:
            print(f"        {c.molecule}")
    if res.failed:
        print(f"  could not be built: {', '.join(res.failed[:6])}"
              + (" ..." if len(res.failed) > 6 else ""))
    print("  each candidate is one embedded conformation of the whole molecule; the kernel is "
          "invariant to rotation, so nothing was superimposed on anything")
    if args.out:
        import csv
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["rank", "fragment", "molecule", "position", "predicted", "sd",
                        args.acquire, "delta", "known", "made", "measured", "group",
                        "group_of_total"])
            for k, c in enumerate(res.candidates, start=1):
                w.writerow([k, c.smiles, c.molecule, c.label, f"{c.mean:.4f}", f"{c.sd:.4f}",
                            f"{c.score:.6f}", f"{c.delta:+.4f}", int(c.known), c.made or "",
                            "" if not np.isfinite(c.measured) else f"{c.measured:.4f}",
                            "" if not np.isfinite(c.group_value) else f"{c.group_value:+.4f}",
                            "" if not np.isfinite(c.group_total) else f"{c.group_total:+.4f}"])
        print(f"  written to {args.out}")


def cmd_atoms(args):
    """What a file says about its atoms: a target that belongs to them (plan item LP1).

    There is no model over atoms yet -- the local kernel is the item that adds one -- so what
    this does is the part that has to be right first: read the target with its blanks, say what
    was measured and where, show the folds that hold out whole molecules, and write the whole
    thing back in the form every program can read.
    """
    from cmfqsar.atomtargets import AtomTargets, write_atom_predictions

    ds = load_dataset(args.dataset, activity_prop=args.activity)
    print(f"{len(ds)} molecules from {args.dataset}")
    if args.list:
        from cmfqsar.atomtargets import candidate_targets
        seen = candidate_targets(ds.mols)
        if not seen:
            print("  nothing here could be a per-atom target")
        for name, (count, atoms) in sorted(seen.items(), key=lambda kv: -kv[1][1]):
            print(f"  {name:24s} on {count} of {len(ds)} molecules, {atoms} atoms measured")
        return
    if not args.target:
        raise SystemExit("name the target with --target, or ask for --list")
    t = ds.set_atom_activity(args.target)
    print("  " + t.describe())
    if not len(t):
        raise SystemExit(f"no atom carries '{args.target}': --list says what the file has")
    counts = t.counts()
    worst = sorted(counts.items(), key=lambda kv: -kv[1])[:args.top]
    print(f"  the {len(worst)} molecules with the most measured atoms:")
    for k, n in worst:
        print(f"    {ds.names[k]:30s} {n:4d} atoms")
    folds = t.folds(args.folds, seed=args.seed)
    if folds:
        sizes = [len(f) for f in folds]
        print(f"  {len(folds)} folds holding out whole molecules: {min(sizes)} to {max(sizes)} "
              f"atoms each, and no molecule is split between two of them")
    if args.out:
        written = write_atom_predictions(args.out, ds.mols, t, names=ds.names)
        print(f"  {written} molecules written to {args.out}, the target on the atoms it "
              f"belongs to")


def cmd_local(args):
    """A model over atoms: the field around an atom against a count around it (plan item LP2).

    The sample is an atom in a molecule, not the molecule. The descriptor is the molecule's
    fields under a Gaussian envelope about the atom, turned into the rotation-invariant
    autocorrelation, so nothing has to be aligned. The folds hold out whole molecules, and
    `--reference` adds the atom-centred count that every such model has to beat.
    """
    from cmfqsar.localenv import (DEFAULT_RHO, LOCAL_SPEC, choose_lam, count_features,
                                  count_kernel, environments, envelope_width, kept_share,
                                  local_features, local_kernel, paired_interval,
                                  top_k_accuracy, types_of)
    from cmfqsar.locallarge import choose_lam_primal, normalised_rows
    from cmfqsar.triangles import (TriangleSpec, triangle_feature_matrix, triangle_kernel,
                                   triangle_scale)

    def fit(features, name, n_bins=1, flat=False, triangles=False):
        """One model on one feature matrix, by whichever route was asked for."""
        blocks = tri.block_sizes(n_fields) if triangles else None
        if args.primal:
            if triangles and args.power != 1:
                raise SystemExit("--primal needs --power 1: a power of the kernel has no "
                                 "finite feature map")
            scale = np.ones(features.shape[1]) if flat else None
            if triangles:
                scale = triangle_scale(features, tri, n_fields, args.scaling)
            rows, _s = normalised_rows(features, scale=scale, n_bins=n_bins, blocks=blocks)
            return choose_lam_primal(rows, t, folds=args.folds, seed=args.seed, name=name)
        if flat:
            k = count_kernel(features)
        elif triangles:
            k = triangle_kernel(features, spec=tri, n_fields=n_fields, power=args.power,
                                scaling=args.scaling)
        else:
            k = local_kernel(features)
        return choose_lam(k, t, folds=args.folds, seed=args.seed, name=name)

    def describe(envs, rho):
        """The feature rows of the environments, and the name of the model on them."""
        if args.triangles:
            return triangle_feature_matrix(envs, tri), f"three-distance field, rho {rho:g}"
        return local_features(envs), f"local field, rho {rho:g}"

    ds = load_dataset(args.dataset, activity_prop=args.activity)
    t = ds.set_atom_activity(args.target)
    print(f"{len(ds)} molecules from {args.dataset}")
    print("  " + t.describe())
    if not len(t):
        raise SystemExit(f"no atom carries '{args.target}': 'cmf atoms --list' says what the "
                         f"file has")
    physchem, atom_props = _split_fields(args.fields)
    cif = cif_types_in(ds.mols, "sybyl", args.cif_min) if args.cif else []
    if cif:
        print(f"  {len(cif)} indicator fields: " + ", ".join(cif))
    fieldset = FieldSet.create(physchem=physchem, atom_properties=atom_props, cif_types=cif,
                               charge_model=args.charges, param_scheme=args.param)
    fields = [build_fields(m, fieldset, name=n) for m, n in zip(ds.mols, ds.names)]
    n_fields = len(fieldset.specs)
    tri = TriangleSpec(r_max=args.r_max, step=args.grid_step, sigma=args.grid_sigma)
    if args.triangles:
        print(f"  three-distance autocorrelation: {tri.n_radii} radii to {tri.r_max:g} A, "
              f"{tri.n_distances} distances, {tri.n_channels(n_fields)} channels scaled per "
              f"{args.scaling}, kernel power {args.power}")

    reference = None
    if args.reference:
        types = types_of(fields, min_atoms=max(5, len(t) // 100))
        reference = fit(count_features(fields, t, types), "atom-centred counts", flat=True)
        print("  " + reference.summary())

    members = _conformations(args, ds, fieldset) if args.conformers > 1 else None
    best = None
    for rho in (args.rho or [DEFAULT_RHO]):
        if args.align:
            r, used, extra = _local_aligned(args, ds, fields, t, fieldset, rho, members)
        elif members is not None:
            from cmfqsar.localenv import ensemble_environment
            envs = [ensemble_environment(members[int(t.molecule[k])][0], int(t.atom[k]), rho,
                                         weights=members[int(t.molecule[k])][1])
                    for k in range(len(t))]
            X, name = describe(envs, rho)
            r = fit(X, name, n_bins=LOCAL_SPEC.n_bins, triangles=args.triangles)
            used, extra = t, (f"{np.mean([e.n_atoms for e in envs]):.1f} atoms per sample over "
                              f"{np.mean([e.n_conformers for e in envs]):.1f} conformations")
        else:
            envs = environments(fields, t, rho=rho)
            X, name = describe(envs, rho)
            r = fit(X, name, n_bins=LOCAL_SPEC.n_bins, triangles=args.triangles)
            used, extra = t, f"{np.mean([e.n_atoms for e in envs]):.1f} atoms per sample"
        kept = float(np.mean([kept_share(fields[int(used.molecule[i])], int(used.atom[i]), rho)
                              for i in range(len(used))]))
        print("  " + r.summary())
        print(f"    envelope width {envelope_width(rho):.2f} A, {extra}, "
              f"{kept:.1%} of the enveloped weight kept")
        if args.rank:
            print(f"    the true atom is first in {top_k_accuracy(used, r.predicted, 1):.1%} of "
                  f"the molecules and among the first two in "
                  f"{top_k_accuracy(used, r.predicted, 2):.1%}")
            if reference is not None and len(used) == len(t):
                print(f"    the counts put it first in "
                      f"{top_k_accuracy(t, reference.predicted, 1):.1%} and among the first two "
                      f"in {top_k_accuracy(t, reference.predicted, 2):.1%}")
        if reference is not None and len(used) == len(t):
            diff, lo, hi = paired_interval(r, reference, t, runs=args.bootstrap, seed=args.seed)
            word = ("beats" if lo > 0 else "loses to" if hi < 0 else "is no better than")
            print(f"    against the counts {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]: it {word} them")
        elif reference is not None:
            print("    not compared with the counts: the site rule left out some of the atoms "
                  "the reference was fitted on")
        if best is None or r.q2 > best[0].q2:
            best = (r, rho, used)
    if args.out and best is not None:
        from cmfqsar.atomtargets import write_atom_predictions
        written = write_atom_predictions(args.out, ds.mols, best[2], best[0].predicted,
                                         names=ds.names)
        print(f"  {written} molecules written to {args.out}: the measured value and the "
              f"out-of-fold prediction on the atom each belongs to")


def _conformations(args, ds, fieldset):
    """The fields of every molecule in each of its conformations, with their weights.

    A measured shift or acidity is an average over the conformations a molecule visits, and one
    geometry is a stand-in for that average (plan item LP4).  The weights are uniform or from the
    force field's energies; `benchmarks/run_local.py` measures what the averaging is worth, and
    on the sets there it costs rather than gains, so this is an option and not the default.
    """
    from cmfqsar.conformers import generate_conformers, get_conformer_energies, single_conformer

    out = []
    for k, m in enumerate(ds.mols):
        try:
            ens = generate_conformers(m, n=int(args.conformers), seed=args.seed + k)
        except Exception:
            ens = m
        n = max(ens.GetNumConformers(), 1)
        fields = [build_fields(single_conformer(ens, i) if ens.GetNumConformers() > 1 else ens,
                               fieldset, name=f"{ds.names[k]}#{i}") for i in range(n)]
        w = np.ones(n)
        if args.conformer_weighting == "boltzmann" and n > 1:
            e = get_conformer_energies(ens)
            if e is not None and len(e) == n and np.isfinite(e).all():
                w = np.exp(-(np.asarray(e, float) - float(np.min(e))) / 0.6)
        out.append((fields, w))
    print(f"  {np.mean([len(f) for f, _w in out]):.1f} conformations per molecule, weighted "
          f"{args.conformer_weighting}")
    return out


def _local_aligned(args, ds, fields, targets, fieldset, rho, members=None):
    """The posed overlap kernel of plan item LP3, and the co-field it allows."""
    from cmfqsar.localalign import (overlap_kernel, posed_ensemble, posed_environments,
                                    ring_frames)
    from cmfqsar.localenv import choose_lam

    frames_of = ring_frames if args.site == "ring" else None
    used = targets
    if frames_of is not None:
        from cmfqsar.localenv import environment
        keep = [r for r in range(len(targets))
                if frames_of(environment(fields[int(targets.molecule[r])],
                                         int(targets.atom[r]), rho))]
        if not keep:
            raise SystemExit("the ring site rule accepts none of these atoms: it wants an "
                             "aromatic carbon of a six-membered ring with two aromatic neighbours")
        if len(keep) < len(targets):
            print(f"  the ring site rule accepts {len(keep)} of {len(targets)} atoms; the rest "
                  f"are left out")
        used = targets.subset(keep)
    if members is not None:
        envs = [posed_ensemble(members[int(used.molecule[r])][0], int(used.atom[r]), rho,
                               weights=members[int(used.molecule[r])][1], frames_of=frames_of)
                for r in range(len(used))]
    else:
        envs = posed_environments(fields, used, rho=rho, frames_of=frames_of)
    model, table, K = overlap_kernel(envs, fieldset)
    r = choose_lam(K, used, folds=args.folds, seed=args.seed,
                   name=f"posed overlap, rho {rho:g}")
    poses = float(np.mean([e.n_conformers for e in envs]))
    extra = (f"{np.mean([e.n_atoms for e in envs]):.1f} atoms per sample, "
             f"{poses:.1f} poses averaged")
    if args.cofield:
        _write_local_cofield(args, model, table, envs, used, r.lam)
    return r, used, extra


def _print_modes(args, model, mol, names, wanted, atom_interactions, interaction_modes):
    """The atom interaction matrix of one molecule, as its leading modes and as a table."""
    import csv as _csv
    import numpy as np
    rows = []
    for f, name in enumerate(names):
        if name not in wanted:
            continue
        try:
            H, g = atom_interactions(model, mol, f)
            modes = interaction_modes(model, mol, f, k=args.modes)
        except ValueError as e:
            print(f"  {name:16s} {e}")
            continue
        off = H - np.diag(np.diag(H))
        print(f"  {name}: {mol.n_atoms} atoms, largest first-order effect {np.abs(g).max():.4g} "
              f"per unit of weight, largest curvature {np.abs(np.diag(H)).max():.4g}, largest "
              f"pair term {np.abs(off).max():.4g}")
        for i, md in enumerate(modes, 1):
            top = np.argsort(-np.abs(md.vector))[:6]
            atoms = ", ".join(f"{mol.symbols[k]}{k}:{md.vector[k]:+.2f}" for k in top)
            print(f"    mode {i}: curvature {md.value:+.4g}   {atoms}")
        for i in range(mol.n_atoms):
            for j in range(mol.n_atoms):
                rows.append((name, i, j, H[i, j]))
    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["field", "atom_i", "atom_j", "value"])
            for r in rows:
                w.writerow([r[0], r[1], r[2], f"{r[3]:.8g}"])
        print(f"written {args.csv}")


def _write_local_cofield(args, model, table, envs, targets, lam):
    """The co-field around the centre, as a cube file in the frame of the pose."""
    from cmfqsar.cofields import cofield_volume, export_cube, make_grid

    names = model.fieldset.names
    if args.cofield_field not in names:
        raise SystemExit(f"this model has no field called '{args.cofield_field}'; it has "
                         + ", ".join(names))
    model.params = dict(model.params)
    model.params["lam"] = float(lam)
    model.fit(table, np.asarray(targets.y, float), cv_folds=args.folds, cv_seed=args.seed,
              reuse_kernels=True)
    # a box around the centre, not around every atom the envelope kept: a co-field this far out
    # is read off a handful of atoms and says nothing
    reach = float(min(6.0, np.percentile(np.linalg.norm(
        np.vstack([e.coords for e in envs[:200]]), axis=1), 90)))
    grid = make_grid(np.array([[-reach, -reach, -reach], [reach, reach, reach]]), margin=0.0,
                     spacing=0.3)
    f = names.index(args.cofield_field)
    volume = cofield_volume(model, f, grid, include_scale=True)
    export_cube(args.cofield, grid, volume, envs[0])
    print(f"    co-field of the {args.cofield_field} field written to {args.cofield}, in the "
          f"frame of the pose: the centre is at the origin")


def cmd_hops(args):
    """A model over migration paths: the field around a hop against a count around it (BT7).

    The sample is a hop of the mobile ion between two sites of a crystal, with the ion itself
    removed; the descriptor is the cell's fields under a Gaussian envelope about the midpoint,
    in the frame of the hop and averaged over the rotation about it, which is a closed form.
    The folds hold out whole structures.  Labels come from the bond-valence landscape
    (`--bvse`) or from a table (`--labels`).
    """
    from cmfqsar.hops import (DEFAULT_RHO, HopModel, HopSet, bvse_barriers,
                              cross_validate_hop_model, format_profile, framed_environments,
                              hop_count_features, hop_types, read_hop_labels, spread_labels,
                              structure_percolation, write_hops)
    from cmfqsar.localenv import (choose_lam, count_kernel, local_features, local_kernel,
                                  paired_interval)
    from cmfqsar.periodic import elements_in, inorganic_fieldset, read_structures

    structures, names = [], []
    for path in args.structures:
        if os.path.isdir(path):
            from cmfqsar.vasp import structure_with_arrays
            structures.append(structure_with_arrays(path, require_bader=args.charges == "file"))
            names.append(os.path.basename(os.path.normpath(path)))
        else:
            for k, a in enumerate(read_structures(path)):
                structures.append(a)
                base = os.path.splitext(os.path.basename(path))[0]
                names.append(base if k == 0 else f"{base}#{k}")
    if not structures:
        raise SystemExit("no structures read")
    hs = HopSet.build(structures, names, mobile=args.mobile, d_min=args.min_hop,
                      d_max=args.max_hop)
    physchem, atom_props = _split_fields(args.fields)
    elements = [] if args.no_cif else elements_in(structures, min_structures=1)
    fieldset = inorganic_fieldset(elements, physchem=tuple(physchem)
                                  + tuple("prop:" + p for p in atom_props),
                                  charge_model=args.charges, other=False)
    crystals = hs.crystals(fieldset)
    reps = hs.annotate(crystals)
    print(hs.describe())
    print("  fields: " + ", ".join(fieldset.names))
    if args.list:
        for r in reps:
            h = hs.hops[r]
            print(f"  {h.label(names):40s} x{h.multiplicity:<3d} bottleneck {h.bottleneck:.2f} A "
                  f"({' '.join(h.bottleneck_atoms)})")
        return
    if args.labels:
        n = read_hop_labels(args.labels, hs)
        spread_labels(hs)
        print(f"  {n} hops labelled from {args.labels}")
    perc = {}
    if args.bvse:
        t0 = time.time()
        perc = bvse_barriers(hs, rows=reps, resolution=args.bvse_resolution)
        print(f"  bond-valence barriers of the distinct hops in {time.time() - t0:.0f} s")
    t = hs.targets(reps)
    if not len(t):
        raise SystemExit("no hop carries a barrier: use --bvse or --labels")
    print("  " + t.describe().replace("atoms", "hops").replace("molecules", "structures"))
    reference = None
    results = []
    for rho in (args.rho or [DEFAULT_RHO]):
        envs = hs.environments(crystals, rows=t.atom, rho=rho, r_max=args.r_max)
        if reference is None and args.reference:
            types = hop_types(envs, min_atoms=5)
            reference = choose_lam(count_kernel(hop_count_features(envs, types)), t,
                                   folds=args.folds, seed=args.seed, name="counts about the midpoint")
            print("  " + reference.summary())
        if args.invariant:
            r = choose_lam(local_kernel(local_features(envs)), t, folds=args.folds,
                           seed=args.seed, name=f"invariant local, rho {rho:g}")
            results.append((r, rho, None))
            print("  " + r.summary())
        fr = framed_environments(hs, crystals, rows=t.atom, rho=rho, r_max=args.r_max)
        model = HopModel.build(fr, fieldset, n_jobs=args.jobs)
        r = cross_validate_hop_model(model, t, folds=args.folds, seed=args.seed,
                                     name=f"rotation-averaged overlap, rho {rho:g}")
        results.append((r, rho, model))
        print("  " + r.summary())
        print(f"    {np.mean([e.n_atoms for e in envs]):.0f} atoms per environment")
        if reference is not None:
            for rr, _rho, _m in results[-(2 if args.invariant else 1):]:
                diff, lo, hi = paired_interval(rr, reference, t, runs=args.bootstrap, seed=args.seed)
                word = ("beats" if lo > 0 else "loses to" if hi < 0 else "is no better than")
                print(f"    {rr.name} against the counts {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]: "
                      f"it {word} them")
    best = max((x for x in results if x[2] is not None), key=lambda x: x[0].q2)
    r, rho, model = best
    predicted = {int(a): float(p) for a, p in zip(t.atom, r.predicted)}
    for h in hs.hops:                        # the equivalent hops take their representative's
        if h.representative in predicted and h.representative != -1:
            predicted.setdefault(hs.hops.index(h), predicted[h.representative])
    if args.profile:
        model.fit(t.y, lam=r.lam)
        zs = [-2.0, -1.0, 0.0, 1.0, 2.0]
        rs = [0.0, 1.0, 2.0, 3.0, 4.0]
        print(f"  co-field of the best model (rho {rho:g}) along the hop (z) and away from its "
              f"axis (r), with the error the out-of-fold residuals allow:")
        for f, name in enumerate(fieldset.names):
            v, sd = model.profile(f, zs, rs, sigma=r.error)
            print(f"  {name}:")
            print("    " + format_profile(v, zs, rs).replace("\n", "\n    "))
            print("    standard deviation " + ", ".join(f"{x:.2f}" for x in
                                                        [sd.min(), np.median(sd), sd.max()]))
    if args.percolate:
        print("  percolation thresholds per structure, eV above the lowest site: from the "
              "bond-valence saddles / from the out-of-fold predictions")
        from cmfqsar.hops import saddle_from_barrier
        for k, name in enumerate(names):
            ref_p = structure_percolation(hs, k)
            pred_p = structure_percolation(hs, k, saddle_from_barrier(hs, predicted))
            grid = perc.get(name, {})
            print(f"    {name:20s} " + "  ".join(
                f"{d}: {ref_p[d]:.2f}/{pred_p[d]:.2f}" for d in ("E_1D", "E_2D", "E_3D"))
                  + (f"   (landscape grid: " + ", ".join(f"{grid[d]:.2f}" for d in ("E_1D", "E_2D", "E_3D") if d in grid) + ")" if grid else ""))
    if args.out:
        n = write_hops(args.out, hs, predicted)
        print(f"  {n} hops written to {args.out} with their labels and out-of-fold predictions")


def _cofield_over_a_cell(args):
    """`cofield --cell`: the periodic co-field inside one cell (plan item MS7)."""
    from cmfqsar.interfaces import write_cofield_cube
    from cmfqsar.periodic import read_crystal_set

    model, _extra = load_model(args.model)
    if not bool(getattr(model, "pbc_overlap", False)):
        raise SystemExit(
            "--cell is for a model on the periodic overlap kernel, a series on one lattice "
            "(CMFModel(..., pbc_overlap=True)). This model uses "
            + ("the periodic autocorrelation, whose channels are invariant to where the "
               "structure sits, so it has no co-field at all; the map of `cmf sites` is what it "
               "offers instead" if model.kernel_source == "periodic"
               else f"the '{model.kernel_source or 'overlap'}' kernel, which is not periodic: "
                    "leave --cell out"))
    atoms, names = read_crystal_set(args.cell, pbc=None)
    if not len(atoms):
        raise SystemExit(f"no periodic structure was read from {args.cell}")
    prefix = args.out_prefix or "cofield"
    written = []
    for f, spec in enumerate(s for s in model.fieldset.specs if s.enabled):
        path = f"{prefix}_cell_{spec.name.replace(':', '_')}.cube"
        write_cofield_cube(model, path, field=f, spacing=args.spacing,
                           structure=atoms[0], name=names[0])
        written.append((spec.name, path))
        print(f"  {spec.name}: one cell of {names[0]} -> {path}")
    if not written:
        raise SystemExit("this model has no enabled field to draw")
    print(f"{len(written)} cube files over one cell of {names[0]}; the cube axes are its "
          f"lattice vectors, so each file is the periodic field itself.")


def cmd_transfer(args):
    """How much two models ask the same thing of the chemistry: item F3 of the plan."""
    from cmfqsar.transfer import cofield_overlap, describe_matrix, overlap_matrix

    models, names = [], []
    for path in args.models:
        model, extra = load_model(path)
        models.append(model)
        names.append(os.path.splitext(os.path.basename(path))[0])
    for name, model in zip(names, models):
        print(f"{name:20s} {model.train.n_mol:4d} molecules, "
              f"{', '.join(s.label for s in model.fieldset.specs if s.enabled)}, "
              f"alpha {', '.join('%g' % s.alpha for s in model.fieldset.specs if s.enabled)}")
    print()
    if len(models) == 2:
        res = cofield_overlap(models[0], models[1], names[0], names[1], strict=False)
        if res.notes and not np.isfinite(res.cosine):
            raise SystemExit("these two models cannot be compared: " + res.notes[0])
        print(res.describe())
        for row in res.fields:
            print("  " + row.describe())
        for note in res.notes:
            print("  note: " + note)
    else:
        M, pairs = overlap_matrix(models, names)
        print("Cosine of the co-fields, model against model:")
        print(describe_matrix(M, names))
        bad = [p for p in pairs if p.notes]
        for p in bad[:5]:
            print(f"  {p.name_a} / {p.name_b}: {p.notes[0]}")
        if args.fields:
            for f, spec in enumerate(models[0].fieldset.specs):
                if not spec.enabled:
                    continue
                Mf = np.full((len(models), len(models)), np.nan)
                for p in pairs:
                    i, j = names.index(p.name_a), names.index(p.name_b)
                    Mf[i, j] = Mf[j, i] = p.by_field().get(spec.name, float("nan"))
                np.fill_diagonal(Mf, 1.0)
                print()
                print(f"{spec.label}:")
                print(describe_matrix(Mf, names))
    print()
    print("  A cosine compares the shapes of two demands, not their sizes: it does not move "
          "when either activity is rescaled. It says nothing about whether either model is "
          "right, and it means anything at all only if the two training sets were posed in one "
          "frame.")
    if args.out and len(models) > 2:
        import csv
        M, _pairs = overlap_matrix(models, names)
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([""] + names)
            for i, n in enumerate(names):
                w.writerow([n] + [f"{v:.4f}" if np.isfinite(v) else "" for v in M[i]])
        print(f"  matrix written to {args.out}")


def cmd_sites(args):
    """A spatially resolved prediction: one number per atom, site or region (item MS2)."""
    from cmfqsar import sitemap as SM

    model, extra = load_model(args.model)
    if model.kernel_source == "particle":
        raise SystemExit("this model uses the particle surface kernel, which has no split into "
                         "sites here: `cmf sites` reads the autocorrelation and the overlap "
                         "kernels. `cmf predict` gives the prediction of each particle")
    periodic = _is_crystal_model(model)
    if periodic:
        from cmfqsar.periodic import crystal_table, read_crystal_set
        atoms, names = read_crystal_set(args.dataset, pbc=args.pbc)
        table = crystal_table(atoms, model.fieldset, names)
        structures = list(table.molecules)
        _check_contract(model, structures, allow=args.allow_mismatch, crystals=True)
    else:
        ds = load_dataset(args.dataset, activity_prop=None)
        structures = [build_fields(m, model.fieldset, n) for m, n in zip(ds.mols, ds.names)]
        names = list(ds.names)
        _check_contract(model, structures, allow=args.allow_mismatch)
    if args.structure:
        want = {w.strip() for w in args.structure.split(",")}
        keep = [i for i, n in enumerate(names) if n in want]
        if not keep:
            raise SystemExit(f"no structure named {args.structure} in {args.dataset}")
        structures = [structures[i] for i in keep]
        names = [names[i] for i in keep]

    site_model = SM.is_site_model(model)
    if site_model:
        if not periodic:
            raise SystemExit("this model was fitted on sites of a cell, so its input is a "
                             "periodic structure file and not a molecule file")
        print(f"This model was fitted on {model.train.n_mol} sites of a cell (plan item M5), so "
              f"the map is one prediction per site, in the units of the property.")
    else:
        if not SM.splits_prediction(model):
            # the refusal says which kernel this is and why it has no split
            try:
                SM._require_split(model)
            except ValueError as exc:
                raise SystemExit(str(exc))
        print(f"Splitting the prediction of {len(structures)} "
              f"{'cells over their sites' if periodic else 'molecules over their atoms'}. "
              f"The numbers are in the units of the activity and, with the fitted constant, add "
              f"up to the prediction.")
    regions = None
    if site_model and args.regions != "none":
        raise SystemExit("a map of predictions cannot be grouped: its numbers are one answer per "
                         "site and not shares of one answer, so adding them means nothing. "
                         "--regions applies to the split of a prediction")
    if args.regions == "elements":
        print("Grouping the places by element.")
    elif args.regions == "shells":
        edges = [float(v) for v in args.shells.split(",") if v.strip()]
        print(f"Grouping the places into shells around place {args.centre}, "
              f"with edges {', '.join(f'{e:g}' for e in edges)} A.")
    maps = []
    for structure, name in zip(structures, names):
        if site_model:
            m = SM.site_predictions(model, structure, name=name)
        else:
            m = SM.site_map(model, structure, name=name, check=not args.no_check)
            if args.regions == "elements":
                regions = SM.by_element(structure)
            elif args.regions == "shells":
                regions = SM.shells_around(structure, args.centre,
                                           [float(v) for v in args.shells.split(",")
                                            if v.strip()])
            if regions is not None:
                m = SM.region_map(m, regions)
        maps.append(m)
        head = (f"\n{name}: {len(m)} places"
                + ("" if site_model else f", prediction {m.prediction:+.4f}"
                                         f" = {m.bias:+.4f} + the places below"))
        print(head)
        for label, v in m.top(args.top):
            print(f"   {label:28s} {v:+10.4f}")
        for note in m.notes:
            print(f"   note: {note}")
    if args.out:
        SM.write_maps(maps, args.out)
        rows = sum(len(m) for m in maps)
        print(f"\nWrote {rows} places of {len(maps)} structures to {args.out}")
    if args.json:
        import json as _json
        with open(args.json, "w", encoding="utf-8", newline="\n") as fh:
            _json.dump([m.to_dict() for m in maps], fh, indent=1)
            fh.write("\n")
        print(f"Wrote the same maps as JSON to {args.json}")


def cmd_mixing(args):
    """The posterior over the field weights: item E6 of the plan."""
    from cmfqsar.mixing import drop_one, evidence_mixing, sample_mixing
    from cmfqsar.model import align_mixing

    model, extra = load_model(args.model)
    if not (model.is_linear and model.uses_fields):
        raise SystemExit("the mixing coefficients weigh the per-field overlap kernels; this "
                         "model uses another kernel and has none to weigh")
    if model.K_fields_train is None:
        model.K_fields_train = model._field_kernels(model.train, model.train, model.self_diag,
                                                    model.self_diag)
    Kf = np.asarray(model.K_fields_train, float)
    y = np.asarray(model.y, float)
    labels = [s.label for s in model.fieldset.specs]
    on = [s.enabled for s in model.fieldset.specs]
    print(f"Model {args.model}: {model.train.n_mol} molecules, {int(sum(on))} fields")
    print(f"  as fitted      {', '.join(f'{l} {s.h:g}' for l, s in zip(labels, model.fieldset.specs))}")
    print(f"  by alignment   {', '.join(f'{l} {h:.2f}' for l, h in zip(labels, align_mixing(Kf, y, model.scale, on)))}")
    print(f"  by the evidence {', '.join(f'{l} {h:.2f}' for l, h in zip(labels, evidence_mixing(Kf, y, model.scale, on)))}")
    print()
    print(f"Posterior over each field's share of the kernel ({args.draws} draws after "
          f"{args.burn} discarded):")
    post = sample_mixing(Kf, y, labels, model.scale, on, draws=args.draws, burn=args.burn,
                         seed=args.seed,
                         progress=(lambda m, f: None) if args.quiet else
                         (lambda m, f: print(f"  {m}", end="\r", flush=True)))
    if not args.quiet:
        print(" " * 60, end="\r")
    print(post.describe(level=args.level))
    small = post.carries_less_than_its_share(level=args.level)
    if small:
        print(f"  carrying less than an equal share, with {int(100 * args.level)} % confidence: "
              + ", ".join(small))
    print()
    print("How much log evidence the model loses without each field (the Bayes factor against "
          "'this field does nothing'):")
    for name, loss in sorted(drop_one(Kf, y, labels, model.scale, on).items(),
                             key=lambda kv: -kv[1]):
        verdict = ("it is carrying something no other field carries" if loss > 3 else
                   "worth keeping" if loss > 1 else
                   "the others already carry whatever it carries" if loss > -1 else
                   "the model is better off without it")
        print(f"  {name:18s} {loss:+7.1f}   {verdict}")
    print()
    print("  The shares are what the evidence can see, and on a congeneric series the field "
          "kernels are strongly correlated, so wide intervals are the usual answer rather than "
          "a failure: several mixtures explain the activities about equally well. A narrow "
          "interval is the informative case.")
    if args.out:
        import csv
        iv = post.interval(level=args.level)
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["field", "share_mean", "share_lo", "share_hi", "share_map"])
            for f, name in enumerate(labels):
                w.writerow([name, f"{post.mean[f]:.4f}", f"{iv[f, 0]:.4f}", f"{iv[f, 1]:.4f}",
                            f"{post.map_shares[f]:.4f}"])
        print(f"  written to {args.out}")


def cmd_explain(args):
    """Shapley decomposition of a prediction: works for linear and nonlinear kernels alike."""
    from cmfqsar.shapley import (atom_field_shapley, atom_shapley, common_core, field_shapley,
                                 substituent_groups)
    model, extra = load_model(args.model)
    ds = load_dataset(args.dataset, activity_prop=args.activity)
    mf = [build_fields(m, model.fieldset, n) for m, n in zip(ds.mols, ds.names)]
    _check_contract(model, mf, allow=args.allow_mismatch)
    if args.molecule is None:
        idx = list(range(len(ds)))
    else:
        want = {w.strip() for w in args.molecule.split(",")}
        idx = [i for i, n in enumerate(ds.names) if n in want]
        if not idx:
            raise SystemExit(f"no molecule named {args.molecule} in {args.dataset}")
    rows = []
    for i in idx:
        mol, name = mf[i], ds.names[i]
        if args.players == "fields":
            res = field_shapley(model, mol, interactions=args.interactions)
            base = "no fields"
        elif args.players == "atomfields":
            res = atom_field_shapley(model, mol, samples=args.samples, seed=args.seed,
                                     interactions=args.interactions)
            base = "the empty field"
        elif args.players == "groups":
            refs = [m for k, m in enumerate(ds.mols) if k != i][:20]
            if not refs:          # a single molecule was given: fall back to the training set
                from rdkit import Chem
                refs = [Chem.MolFromMolBlock(t.molblock, removeHs=False)
                        for t in model.train.molecules[:20]]
                refs = [m for m in refs if m is not None]
            if not refs:
                raise SystemExit("the common scaffold needs reference molecules; give a file with "
                                 "the series, or use --players atoms")
            core = common_core(ds.mols[i], refs)
            groups, labels = substituent_groups(ds.mols[i], core)
            if not groups:
                print(f"{name}: this molecule is the common scaffold itself; skipped")
                continue
            res = atom_shapley(model, mol, groups=groups, core=core, labels=labels,
                               samples=args.samples, seed=args.seed, interactions=args.interactions)
            base = f"the common scaffold of {len(core)} atoms"
        else:
            res = atom_shapley(model, mol, samples=args.samples, seed=args.seed,
                               interactions=args.interactions)
            base = "the empty field"
        how = "exact" if res.exact else f"{args.samples} permutations"
        print(f"\n{name}: prediction {res.prediction:.3f} = {res.baseline:.3f} for {base} "
              f"+ the values below ({how}, {res.n_evaluations} coalition evaluations)")
        for label, v, se in res.table()[:args.top]:
            print(f"   {label:24s} {v:+8.4f}" + ("" if np.isnan(se) else f"  +/- {se:.4f}"))
        for a, b, v in res.top_interactions(args.top):
            print(f"   interaction {a:18s} x {b:18s} {v:+8.4f}")
        for label, v, se in res.table():
            rows.append((name, label, v, se))
        if args.cube and res.player_fields is not None:
            from cmfqsar.cofields import export_cube, make_grid, shapley_volume
            vals = res.field_atom_values(mol.n_atoms, model.fieldset.n_fields)
            widths = [s.alpha if s.kind in ("gauss", "efield")
                      else s.alpha / float(mol.radii.max()) ** 2
                      for s in model.fieldset.specs]
            grid = make_grid(mol.coords, margin=max(3.0, 2.5 / np.sqrt(max(min(widths), 1e-3))),
                             spacing=args.cube_spacing)
            dv = grid.spacing ** 3
            for k, spec in enumerate(model.fieldset.specs):
                if not spec.enabled or not np.any(vals[k]):
                    continue
                vol = shapley_volume(mol, spec, vals[k], grid)
                out = f"{args.cube}_{name}_{spec.name.replace(':', '_')}.cube"
                export_cube(out, grid, vol, mol, title=f"CMF Shapley field {spec.name} of {name}")
                print(f"   {out}  integral {vol.sum() * dv:+.4f}")
    if args.out:
        import csv
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["molecule", "player", "shapley_value", "std_error"])
            for r in rows:
                w.writerow([r[0], r[1], f"{r[2]:.6f}", "" if np.isnan(r[3]) else f"{r[3]:.6f}"])
        print(f"\nShapley values written to {args.out}")


def _thread(coords, centre, axis):
    """A guest in a channel: centroid on the centre, longest axis along it (plan item SC3)."""
    pos = np.asarray(coords, float)
    pos = pos - pos.mean(axis=0)
    if len(pos) > 2:
        _u, _s, vt = np.linalg.svd(pos, full_matrices=False)
        v = np.cross(vt[0], axis)
        c = float(np.dot(vt[0], axis))
        if np.linalg.norm(v) > 1e-8 and c > -1 + 1e-8:
            k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
            pos = pos @ (np.eye(3) + k + k @ k / (1.0 + c)).T
    return pos + centre


def cmd_complement(args):
    """Field complementarity of a data set with a protein pocket."""
    from cmfqsar.complementarity import (cofield_agreement, occupancy, pocket_fields,
                                         series_scores)
    from cmfqsar.protein import fetch_pdb, find_pocket, read_structure
    ds = load_dataset(args.dataset, activity_prop=args.activity)
    path = args.structure
    if not path:
        codes = [m.GetProp("pdb") for m in ds.mols if m is not None and m.HasProp("pdb")]
        path = find_pocket(args.dataset, codes[0] if codes else None)
        if not path and codes:
            print(f"Fetching {codes[0].upper()} from RCSB")
            path = fetch_pdb(codes[0])
    if not path:
        raise SystemExit("give a structure with --structure, or use a data set that names a "
                         "PDB entry")
    prot = read_structure(path, keep_waters=False)
    print(f"Structure {prot.name}: {prot.n_atoms} atoms, {prot.n_residues} residues, from {path}")
    physchem, atom_props = _split_fields(args.fields)
    fs = FieldSet.create(atom_properties=atom_props, physchem=physchem, alpha=args.alpha, charge_model=args.charges)
    mf = [build_fields(m, fs, n) for m, n in zip(ds.mols, ds.names)]
    pocket = pocket_fields(prot, fs)
    print(f"Pocket fields: {pocket.n_atoms} atoms after adding hydrogens and ionising the "
          f"side chains")
    if args.place_in_cavity:
        from cmfqsar.docking import dock_coords
        from cmfqsar.protein import cavity_frame
        centre, axis = cavity_frame(prot)
        print(f"Placing {len(mf)} molecules in the cavity at "
              f"({centre[0]:.1f}, {centre[1]:.1f}, {centre[2]:.1f}), axis "
              f"({axis[0]:+.2f}, {axis[1]:+.2f}, {axis[2]:+.2f}): each one's centroid on the "
              f"centre and its longest axis along the channel, then refined in the site")
        moved = []
        for k, mol in enumerate(mf):
            mol.coords = _thread(mol.coords, centre, axis)
            coords, res = dock_coords(mol, pocket, fs, restarts=args.place_restarts, seed=0)
            mol.coords = coords
            moved.append(res.moved)
            if (k + 1) % 50 == 0:
                print("  [%5.1f%%] placed %d/%d" % (100.0 * (k + 1) / len(mf), k + 1,
                                                      len(mf)), flush=True)
        print(f"  the refinement moved a molecule by {np.median(moved):.2f} A (median)")

    def prog(msg, fr):
        print("\r  [%5.1f%%] %-48s" % (fr * 100, msg), end="", flush=True)

    res, stats = series_scores(mf, pocket, fs, activity=ds.activity,
                               surface=not args.no_surface, progress=prog)
    print()
    for c in res[:args.top]:
        print("  " + c.describe())
    if len(res) > args.top:
        print(f"  ... {len(res) - args.top} more")
    if stats:
        print("\nAgainst the activity:")
        for k, v in sorted(stats.items()):
            print(f"  {k:30s} {v:+.3f}")
    profiles = None
    if args.residues:
        from cmfqsar.complementarity import (InteractionProfile, _pearson, consensus_profile,
                                             interaction_profile, pocket_residues,
                                             profile_similarity)
        labels, order = pocket_residues(prot, pocket)
        profiles = [interaction_profile(m, pocket, fs, labels, order) for m in mf]
        cols = list(profiles[0].labels)
        print(f"\nBy residue: {len(order)} residues, {len(cols)} interaction types "
              f"({', '.join(cols)})")
        for p in profiles[:args.top]:
            print("  " + p.describe())
        if len(profiles) > args.top:
            print(f"  ... {len(profiles) - args.top} more")
        names_ds = list(ds.names)
        if args.reference:
            if args.reference not in names_ds:
                raise SystemExit(f"no molecule called {args.reference!r}; the file has "
                                 f"{', '.join(names_ds[:5])}...")
            query = profiles[names_ds.index(args.reference)]
            what = f"the profile of {args.reference}"
        else:
            freq, strength = consensus_profile(profiles, threshold=args.residue_threshold)
            query = InteractionProfile(
                name="consensus", residues=order, labels=cols,
                terms=np.nan_to_num(strength).reshape(len(order), len(cols)),
                contacts=profiles[0].contacts)
            what = f"the consensus of the {len(profiles)} molecules"
            shared = [(float(freq[k]), order[k // len(cols)], cols[k % len(cols)])
                      for k in range(len(freq)) if freq[k] > 0.5]
            shared.sort(key=lambda t: -t[0])
            print("  conserved in more than half of them: "
                  + (", ".join(f"{r} {c} ({f:.0%})" for f, r, c in shared[:10]) or "none"))
        sim = np.array([profile_similarity(p, query) for p in profiles])
        tani = np.array([profile_similarity(p, query, binary=True,
                                            threshold=args.residue_threshold)
                         for p in profiles])
        print(f"\nAgainst {what}:")
        for nm, s, t in list(zip(names_ds, sim, tani))[:args.top]:
            print(f"  {nm:30s} cosine {s:+.3f}   Tanimoto {t:.3f}")
        ok = np.isfinite(ds.activity)
        if ok.sum() >= 3:
            print(f"  against the activity: cosine r {_pearson(sim[ok], ds.activity[ok]):+.3f}, "
                  f"Tanimoto r {_pearson(tani[ok], ds.activity[ok]):+.3f}")
    if args.model:
        model, _ = load_model(args.model)
        if not model.is_linear:
            print("\nThe saved model is not linear, so it has no co-field to compare.")
        else:
            from cmfqsar.cofields import make_grid
            g = make_grid(model.train.coords, margin=3.0, spacing=args.spacing)
            w = occupancy(model.train.molecules, g).reshape(-1)
            pf = pocket_fields(prot, model.fieldset)
            agree = cofield_agreement(model, pf, g, w, statistic=args.statistic)
            print(f"\nCo-fields against the pocket ({args.statistic}):")
            for k, v in agree.items():
                print(f"  {k:30s} {v:+.3f}")
    if args.out:
        import csv
        with open(args.out, "w", newline="") as fh:
            writer = csv.writer(fh)
            keys = list(res[0].terms)
            surf = list(res[0].surface)
            writer.writerow(["molecule", "activity", "score", "burial", "clashes"] + keys
                            + [f"surface_{k}" for k in surf])
            for c, y in zip(res, ds.activity):
                writer.writerow([c.name, f"{y:.4f}", f"{c.score:.4f}", f"{c.burial:.4f}",
                                 c.clashes]
                                + [f"{c.terms.get(k, float('nan')):.4f}" for k in keys]
                                + [f"{c.surface.get(k, float('nan')):.4f}" for k in surf])
        print(f"\nScores written to {args.out}")
    if args.profile_out:
        if not profiles:
            raise SystemExit("--profile-out needs --residues")
        import csv
        with open(args.profile_out, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["molecule", "residue", "contact"] + list(profiles[0].labels))
            for p in profiles:
                t = np.asarray(p.terms, float)
                for i, res in enumerate(p.residues):
                    writer.writerow([p.name, res, f"{p.contacts[i]:.2f}"]
                                    + [f"{v:.5f}" for v in t[i]])
        print(f"Interaction profiles written to {args.profile_out}")


def cmd_mil(args):
    """Multi-instance learning over conformations: let the model choose the pose."""
    import time
    from cmfqsar.conformers import generate_for_dataset
    from cmfqsar.mil import (cv_predict as mil_cv, flatten_conformers, learn_weights,
                             predict_bags)
    from cmfqsar.model import r2_score, rmse
    t0 = time.time()
    ds = load_dataset(args.dataset, activity_prop=args.activity, activity_file=args.activity_file,
                      ensemble_by=(args.ensemble_by or None))
    from cmfqsar.ensembles import is_packed
    packed = [n for m, n in zip(ds.mols, ds.names) if is_packed(m)]
    if packed:
        raise SystemExit(f"{len(packed)} samples (first: {packed[0]}) group records with "
                         f"different atoms, and a bag of instances is a set of conformations of "
                         f"one molecule; use `cmf build --conformations ensemble` for them")
    ok = np.isfinite(ds.activity)
    tr = [int(i) for i in ds.train_indices if ok[i]]
    te = [int(i) for i in ds.test_indices if ok[i]]
    if len(tr) < 4:
        raise SystemExit("the training set needs at least four molecules with activities")
    print(f"Loaded {len(ds)} molecules: {len(tr)} training, {len(te)} test")
    mols = list(ds.mols)
    if args.conformers:
        print(f"Generating up to {args.conformers} conformations per molecule")

        def prog(msg, fr):
            print("\r  [%5.1f%%] %-44s" % (fr * 100, msg), end="", flush=True)

        mols, failures = generate_for_dataset(mols, n=args.conformers, seed=args.seed,
                                              prune_rmsd=args.prune_rmsd,
                                              align_to=args.conformer_align,
                                              window_rmsd=args.conformer_window, progress=prog)
        print()
        for line in failures[:5]:
            print("  " + line)
    if args.dock:
        from cmfqsar.complementarity import pocket_fields
        from cmfqsar.docking import dock_dataset, summarise
        from cmfqsar.protein import fetch_pdb, find_pocket, read_structure
        path = args.structure
        if not path:
            codes = [m.GetProp("pdb") for m in ds.mols if m is not None and m.HasProp("pdb")]
            path = find_pocket(args.dataset, codes[0] if codes else None)
            if not path and codes:
                path = fetch_pdb(codes[0])
        if not path:
            raise SystemExit("docking needs a structure: give --structure, or use a data set "
                             "that names a PDB entry")
        prot = read_structure(path, keep_waters=False)
        fs_dock = FieldSet.create(physchem=[f for f in args.fields.split(",") if f],
                                  alpha=0.5, charge_model=args.charges)
        pocket = pocket_fields(prot, fs_dock)
        print(f"Docking every conformation into {prot.name} ({pocket.n_atoms} atoms with "
              f"hydrogens), {args.dock_restarts} restart(s)")

        def dock_prog(msg, fr):
            print("\r  [%5.1f%%] %-44s" % (fr * 100, msg), end="", flush=True)

        mols, dock_res = dock_dataset(mols, pocket, fs_dock, restarts=args.dock_restarts,
                                      seed=args.seed, keep_best=args.dock_keep,
                                      progress=dock_prog)
        print()
        info = summarise(dock_res)
        if info:
            print(f"  score {info['score_before']:+.2f} -> {info['score_after']:+.2f}, "
                  f"clash {info['clash_before']:.1f} -> {info['clash_after']:.1f}, "
                  f"poses moved {info['moved']:.1f} A on average")
    counts = [mols[i].GetNumConformers() for i in tr]
    if max(counts) < 2:
        raise SystemExit("every molecule has one conformation; nothing to choose between. "
                         "Use --conformers N, or a multi-conformer file with --ensemble-by name")
    print(f"  {np.mean(counts):.1f} conformations per molecule on average, up to {max(counts)}")
    physchem, atom_props = _split_fields(args.fields)
    y = ds.activity[tr]
    rules = [("ensemble (beta = 0)", 0.0, "soft")]
    rules += [(f"soft, beta = {b:g}", float(b), "soft") for b in _floats(args.betas) if b > 0]
    if args.hard:
        rules.append(("hard selection", 0.0, "hard"))
    best = None
    for alpha in _floats(args.alphas):
        fs = FieldSet.create(atom_properties=atom_props, physchem=physchem, alpha=alpha, charge_model=args.charges,
                             param_scheme=args.param)
        flat_tr, bags_tr = flatten_conformers([mols[i] for i in tr], fs, [ds.names[i] for i in tr],
                                              max_conformers=args.max_conformers)
        model = CMFModel(fieldset=fs, method="krr", normalize=not args.raw_kernels)
        K_conf = model.joint_kernel(model.prepare_training_kernels(
            AtomTable.from_molecules(flat_tr)))
        for lam in _floats(args.lams):
            for label, beta, sel in rules:
                ycv = mil_cv(K_conf, bags_tr, y, beta=beta, lam=lam, folds=args.folds,
                             seed=args.seed, selection=sel, init=args.init, rounds=args.rounds)
                q2, err = r2_score(y, ycv), rmse(y, ycv)
                print(f"  alpha {alpha:<5g} lambda {lam:<6g} {label:22s} q2cv {q2:+.3f}  "
                      f"RMSEcv {err:.3f}", flush=True)
                if best is None or err < best[0]:
                    best = (err, q2, alpha, lam, beta, sel, label, ycv)
    err, q2, alpha, lam, beta, sel, label, ycv = best
    print(f"\nBest: alpha {alpha:g}, lambda {lam:g}, {label}: q2cv {q2:.3f}, RMSEcv {err:.3f}")
    fs = FieldSet.create(atom_properties=atom_props, physchem=physchem, alpha=alpha, charge_model=args.charges,
                         param_scheme=args.param)
    flat_tr, bags_tr = flatten_conformers([mols[i] for i in tr], fs, [ds.names[i] for i in tr],
                                          max_conformers=args.max_conformers)
    model = CMFModel(fieldset=fs, method="krr", normalize=not args.raw_kernels)
    K_conf = model.joint_kernel(model.prepare_training_kernels(AtomTable.from_molecules(flat_tr)))
    fit = learn_weights(K_conf, bags_tr, y, beta=beta, lam=lam, selection=sel, init=args.init,
                        rounds=args.rounds)
    eff = fit.effective_counts()
    print(f"  conformations that actually count: {eff.mean():.2f} of {np.mean(counts):.1f} "
          f"on average, {fit.rounds} rounds of re-weighting")
    if te:
        flat_te, bags_te = flatten_conformers([mols[i] for i in te], fs, [ds.names[i] for i in te],
                                              max_conformers=args.max_conformers)
        K_te = model.joint_kernel(model.test_kernels(AtomTable.from_molecules(flat_te)))
        pred = predict_bags(K_te, fit, bags_te)
        print(f"  Test set: R2pred {r2_score(ds.activity[te], pred):.3f}, "
              f"RMSEpred {rmse(ds.activity[te], pred):.3f}")
    if args.out:
        import csv
        chosen = fit.chosen()
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["molecule", "activity", "predicted_cv", "conformations",
                        "effective", "chosen_conformation"])
            for b, i in enumerate(tr):
                first = int(np.flatnonzero(bags_tr == b)[0])
                w.writerow([ds.names[i], f"{ds.activity[i]:.4f}", f"{ycv[b]:.4f}",
                            int(np.sum(bags_tr == b)), f"{eff[b]:.3f}",
                            int(chosen[b] - first)])
        print(f"  Chosen conformations written to {args.out}")
    print(f"Elapsed {time.time() - t0:.1f} s")


def cmd_topomer(args):
    """Model a series by its substituents, each posed by rule instead of superimposed."""
    from rdkit import Chem
    from cmfqsar.topomer import (TopomerSpec, choose_core, cuttable_fraction, series_labels,
                                 topomer_fields, unique_substituents)
    ds = load_dataset(args.dataset, activity_prop=args.activity,
                      activity_file=args.activity_file)
    y = np.asarray(ds.activity, float)
    ok = np.isfinite(y)
    mols = [m for m, g in zip(ds.mols, ok) if g]
    names = [n for n, g in zip(ds.names, ok) if g]
    yy = y[ok]
    core = Chem.MolFromSmiles(args.core) if args.core else None
    if core is None and args.core_smarts:
        core = Chem.MolFromSmarts(args.core_smarts)
    how = "given"
    if core is None:
        core, how = choose_core(mols, mode=args.core_mode)
    if core is None:
        raise SystemExit("no scaffold found: give one with --core or --core-smarts")
    labels = series_labels(mols, core)
    print(f"Loaded {len(mols)} molecules with activities from {args.dataset}")
    print(f"  core {Chem.MolToSmiles(core)} ({how})  ({len(labels)} attachment points, "
          f"{len(unique_substituents(mols, core))} distinct substituents)")
    print(f"  the core comes off cleanly in {cuttable_fraction(mols, core):.0%} of them")
    physchem, atom_props = _split_fields(args.fields)
    best = None
    for alpha in _floats(args.alphas):
        fs = FieldSet.create(atom_properties=atom_props, physchem=physchem, alpha=alpha,
                             charge_model=args.charges, param_scheme=args.param)
        mf, log = topomer_fields(mols, names, fs, core=core, labels=labels,
                                 spec=TopomerSpec(torsion=args.torsion, seed=args.seed))
        for line in log[:4]:
            print("   " + line[:150])
        keep = [i for i, f in enumerate(mf) if f is not None]
        if len(keep) < 5:
            raise SystemExit("too few molecules could be cut into substituents")
        model = CMFModel(fieldset=fs, method="krr", normalize=not args.raw_kernels)
        K = model.joint_kernel(model.prepare_training_kernels(
            AtomTable.from_molecules([mf[i] for i in keep])))
        for lam in _floats(args.lams):
            pred = cv_predict(K, yy[keep], "krr", {"lam": float(lam)}, folds=args.folds, seed=0)
            q2 = r2_score(yy[keep], pred)
            if best is None or q2 > best[0]:
                best = (q2, alpha, lam, len(keep), rmse(yy[keep], pred))
    q2, alpha, lam, kept, err = best
    print(f"Topomer model: alpha {alpha:g}, lambda {lam:g}")
    print(f"  q2 ({args.folds}-fold CV) {q2:+.3f}   RMSEcv {err:.3f}   on {kept}/{len(mols)} "
          f"molecules")
    print("  the poses are a convention, not conformations: the same substituent is always placed "
          "the same way, which is what makes this comparable without any alignment")


def cmd_difference(args):
    """What one molecule's fields have that another's do not."""
    from cmfqsar.cofields import difference_volume, export_cube, make_grid
    from cmfqsar.fielddiff import (difference_features, mismatch, rank_against, tversky,
                                   tversky_similarity)
    tv = None
    if args.tversky:
        parts = [p for p in str(args.tversky).replace(" ", "").split(",") if p]
        if len(parts) != 2:
            raise SystemExit("--tversky takes two numbers, as in --tversky 0,1")
        tv = (float(parts[0]), float(parts[1]))
    ds = load_dataset(args.dataset, activity_prop=args.activity)
    fs = FieldSet.create(physchem=[f for f in args.fields.split(",") if f], alpha=args.alpha,
                         charge_model=args.charges, param_scheme=args.param)
    mf = [build_fields(m, fs, n) for m, n in zip(ds.mols, ds.names)]
    names = list(ds.names)
    if args.reference not in names:
        raise SystemExit(f"no molecule called {args.reference!r}; the file has "
                         f"{', '.join(names[:5])}...")
    ref = mf[names.index(args.reference)]
    print(f"Reference: {args.reference}  ({len(ds)} molecules, fields "
          f"{', '.join(s.label for s in fs.specs)})")
    if not args.candidate:
        how = f"Tversky alpha={tv[0]:g}, beta={tv[1]:g}" if tv else "field cosine"
        print(f"  the {args.top} molecules whose fields come closest to it ({how}):")
        ranked = rank_against(ref, mf, fs, tv[0], tv[1]) if tv else rank_against(ref, mf, fs)
        for i, cos in ranked[:args.top]:
            mark = "  <- the reference itself" if names[i] == args.reference else ""
            print(f"    {cos:+6.3f}  {names[i]}{mark}")
        return
    if args.candidate not in names:
        raise SystemExit(f"no molecule called {args.candidate!r}")
    cand = mf[names.index(args.candidate)]
    grid = make_grid(np.vstack([cand.coords, ref.coords]), margin=args.margin,
                     spacing=args.spacing)
    rows = mismatch(cand, ref, fs, grid=grid)
    print(f"Candidate: {args.candidate}")
    for r in rows:
        print("   " + r.describe())
    tvrows = None
    if tv:
        tvrows = tversky(cand, ref, fs, tv[0], tv[1])
        overall = tversky_similarity(cand, ref, fs, tv[0], tv[1])
        print(f"  Tversky's index at alpha={tv[0]:g}, beta={tv[1]:g} "
              f"(all fields together: {overall:+.3f}):")
        for t in tvrows:
            print("   " + t.describe())
    feats = difference_features(cand, ref, fs, grid=grid, level=args.level,
                                max_features=args.top)
    if feats:
        print("  where they differ, strongest first:")
        for f in feats:
            print("   " + f.describe())
    if args.out:
        import csv as _csv
        with open(args.out, "w", newline="") as fh:
            w = _csv.writer(fh)
            head = ["field", "cosine", "distance", "norm_reference", "norm_candidate",
                    "missing", "added"]
            w.writerow(head + (["tversky"] if tvrows else []))
            for j, r in enumerate(rows):
                w.writerow([r.label, f"{r.cosine:.4f}", f"{r.distance:.4f}",
                            f"{r.norm_ref:.4f}", f"{r.norm_cand:.4f}",
                            f"{r.missing:.4f}", f"{r.added:.4f}"]
                           + ([f"{tvrows[j].index:.4f}"] if tvrows else []))
        print(f"  table written to {args.out}")
    if args.cube:
        for f, spec in enumerate(fs.specs):
            d = difference_volume(cand, ref, spec, f, grid)
            path = f"{args.cube}_{spec.name}.cube"
            export_cube(path, grid, d, cand)
            print(f"  {spec.label} difference written to {path}")


def cmd_pharmacophore(args):
    """Discretise the co-fields of a fitted model into typed features with tolerance spheres."""
    from cmfqsar.pharmacophore import (extract, pocket_exclusions, summary, write_csv,
                                       write_pdb, write_query)
    from cmfqsar.cofields import make_grid
    model = load_model(args.model)
    if isinstance(model, tuple):
        model = model[0]
    grid = make_grid(model.train.coords, margin=args.margin, spacing=args.spacing)
    print(f"Model {args.model}: {model.train.n_mol} training molecules, "
          f"grid {grid.shape[0]}x{grid.shape[1]}x{grid.shape[2]} at {grid.spacing:.2f} A")
    if args.min_z > 0:
        print(f"  lobes below {args.min_z:g} standard deviations of the activities' noise are "
              f"masked out before the features are read")
    feats = extract(model, grid=grid, level=args.level, max_features=args.max_features,
                    min_radius=args.min_radius, spacing=args.spacing, margin=args.margin,
                    min_z=args.min_z, sigma=args.sigma,
                    fields=[f for f in args.fields.split(",") if f] if args.fields else None)
    if args.structure:
        from cmfqsar.protein import read_structure
        prot = read_structure(args.structure, keep_waters=False)
        pocket = pocket_exclusions(prot, grid, max_spheres=args.pocket_spheres)
        print(f"  {prot.name}: {len(pocket)} exclusion spheres from the receptor")
        feats = feats + pocket
    print("  " + summary(feats))
    for f in feats:
        print("   " + f.describe())
    if args.out:
        write_csv(args.out, feats)
        print(f"  features written to {args.out}")
    if args.pdb:
        write_pdb(args.pdb, feats)
        print(f"  pseudo-atoms written to {args.pdb}")
    if args.query:
        try:
            left = write_query(args.query, feats, enable_top=args.enable_top)
        except ValueError as exc:
            raise SystemExit(str(exc))
        on = min(args.enable_top, sum(1 for f in feats
                                      if f.kind not in ("exclusion", "pocket")))
        print(f"  query written to {args.query}: {len(feats) - len(left)} features, "
              f"{on} of them switched on, the rest disabled for you to choose from")
        if left:
            kinds = sorted({f.kind for f in left})
            print(f"  left out, because a query has no way to say them: {', '.join(kinds)}. "
                  f"'bulk' asks for atoms of any kind, and the disfavoured features name a "
                  f"group that is undesired, which only an exclusion sphere could carry and it "
                  f"would exclude everything else with it.")
        print("  a hydrogen-bond feature is written without a direction: a co-field says that a "
              "donor here raises the activity, not where its hydrogen points")


def cmd_hetero(args):
    """The workflow for a series of several chemotypes, in the order the problem imposes."""
    import time
    from cmfqsar.chemotypes import (align_within_groups, chemotype_labels, evaluate,
                                    grouped_folds, place_groups, summarise_groups)
    t0 = time.time()
    ds = load_dataset(args.dataset, activity_prop=args.activity, activity_file=args.activity_file)
    labels, group_names = chemotype_labels(ds.mols, generic=args.generic_scaffolds,
                                           min_size=args.min_group)
    folds = grouped_folds(labels, max_folds=args.max_folds)
    print(f"Loaded {len(ds)} molecules from {args.dataset}")
    print("  " + summarise_groups(labels, group_names))
    print(f"  leave-one-chemotype-out folds: {[len(f) for f in folds]}")
    if len(folds) < 2:
        raise SystemExit("one chemotype only: this is a congeneric series, use 'build'")
    physchem, atom_props = _split_fields(args.fields)
    cif = cif_types_in(ds.mols, args.cif_scheme, args.cif_min) if args.cif else []
    if cif:
        print(f"  CIF atom types ({args.cif_scheme}): {', '.join(cif)}")
    fs = FieldSet.create(atom_properties=atom_props, physchem=physchem, cif_types=cif, alpha=1.0, charge_model=args.charges,
                         cif_scheme=args.cif_scheme, param_scheme=args.param)
    if args.align_within or args.place:
        from rdkit import Chem
        ds.mols = [Chem.Mol(m) for m in ds.mols]
    if args.align_within:
        print("Aligning inside every chemotype on its largest molecule")
        log = align_within_groups(ds.mols, labels)
        bad = [l for l in log if "FAILED" in l]
        print(f"  {len(log) - len(bad)} aligned, {len(bad)} failed")
        for line in bad[:3]:
            print("   " + line)
    if args.place:
        pocket = None
        if args.place == "dock":
            from cmfqsar.complementarity import pocket_fields
            from cmfqsar.protein import fetch_pdb, find_pocket, read_structure
            path = args.structure
            if not path:
                codes = [m.GetProp("pdb") for m in ds.mols if m is not None and m.HasProp("pdb")]
                path = find_pocket(args.dataset, codes[0] if codes else None)
                if not path and codes:
                    path = fetch_pdb(codes[0])
            if not path:
                raise SystemExit("placing by docking needs a structure: give --structure")
            pocket = pocket_fields(read_structure(path, keep_waters=False), fs)
            print(f"  pocket {pocket.n_atoms} atoms from {path}")
        print(f"Placing the chemotypes relative to one another ({args.place})")
        for line in place_groups(ds.mols, labels, fs, mode=args.place,
                                 reference_group=args.reference_group, pocket=pocket,
                                 restarts=args.restarts, seed=args.seed):
            print("   " + line[:120])
    if args.out_sdf:
        write_sdf(args.out_sdf, ds.mols, ds.names, ds.activity, ds.activity_prop or "activity")
        print(f"  realigned structures written to {args.out_sdf}")

    def prog(msg, fr):
        print("\r  [%5.1f%%] %-48s" % (fr * 100, msg), end="", flush=True)

    res = evaluate(ds.mols, ds.names, ds.activity, labels, group_names, fs,
                   alphas=_floats(args.alphas), lams=_floats(args.lams),
                   max_folds=args.max_folds, normalize=not args.raw_kernels,
                   baseline_alpha=args.baseline_alpha, progress=prog)
    print()
    print(f"Aligned model (alpha {res.alpha:g}, lambda {res.lam:g}):")
    print(f"  q2 with random folds            {res.q2_random:+.3f}   <- overstates the quality of a mixed series")
    print(f"  q2 leave-one-chemotype-out      {res.q2_grouped:+.3f}   RMSE {res.rmse_grouped:.3f}")
    how = f"alpha {args.baseline_alpha:g}" if args.baseline_alpha else "atom counts, the limit"
    print(f"  alignment-free fragment model   {res.q2_baseline:+.3f}   (indicator fields, {how})")
    print(f"  alignment-free, geometry-aware  {res.q2_invariant:+.3f}   (field autocorrelation: "
          f"rotation-invariant, no superposition)")
    print(f"  verdict: {res.verdict()}")
    if res.per_group:
        print("  per chemotype, held out in turn:")
        for g in sorted(res.per_group, key=lambda d: -d["n"])[:args.top]:
            print(f"    {g['n']:4d} molecules  RMSE {g['rmse']:5.2f}  bias {g['bias']:+6.2f}  "
                  f"{g['name'][:60]}")
    if args.out:
        import csv
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["molecule", "activity", "chemotype", "scaffold"])
            for i, nm in enumerate(ds.names):
                g = int(labels[i])
                w.writerow([nm, f"{ds.activity[i]:.4f}", g,
                            group_names[g] if g < len(group_names) else ""])
        print(f"  chemotype assignment written to {args.out}")
    print(f"Elapsed {time.time() - t0:.1f} s")


def cmd_polymers(args):
    """Repeat units written as SMILES with two attachment points (four for a ladder polymer),
    built as capped oligomers."""
    import csv

    from rdkit import Chem
    from cmfqsar.polymer import UNIT_PROP, build_many

    with open(args.table, newline="", encoding="utf-8-sig") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t") if sample else csv.excel
        rows = list(csv.DictReader(fh, dialect=dialect))
    if not rows:
        raise SystemExit(f"{args.table} has no rows")
    columns = list(rows[0])
    if args.smiles_column not in columns:
        raise SystemExit(f"{args.table} has no column {args.smiles_column!r}; its columns are "
                         f"{', '.join(columns)}. Name the repeat-unit column with --smiles-column")
    if args.name_column and args.name_column not in columns:
        raise SystemExit(f"{args.table} has no column {args.name_column!r}")
    if args.units < 1:
        raise SystemExit("--units must be at least 1")
    smiles = [r[args.smiles_column].strip() for r in rows]
    print(f"Building {len(smiles)} oligomers of {args.units} repeat units "
          f"({args.stereo}, the most extended of {args.conformers} conformations, MMFF94) "
          f"in {args.jobs} process(es) ...", flush=True)
    step = max(len(smiles) // 20, 1)

    def progress(done, total):
        if done % step == 0 or done == total:
            print(f"  {done}/{total}", flush=True)

    built = build_many(smiles, n=args.units, stereo=args.stereo, conformers=args.conformers,
                       seed=args.seed, jobs=args.jobs, progress=progress)
    w = Chem.SDWriter(args.out)
    failed = []
    spans = []
    for k, (row, (mol, info, err)) in enumerate(zip(rows, built)):
        name = (row.get(args.name_column) or "").strip() if args.name_column else ""
        name = name or f"polymer_{k + 1}"
        if mol is None:
            failed.append((name, row[args.smiles_column], err))
            continue
        mol.SetProp("_Name", name)
        for col, val in row.items():
            if col is None or val is None:
                continue
            mol.SetProp(col, str(val))
        mol.SetProp("repeat_unit", row[args.smiles_column])
        mol.SetProp("cmf_units", str(args.units))
        for key in ("span", "force_field"):
            if key in info:
                mol.SetProp(f"cmf_{key}", f"{info[key]:.3f}" if isinstance(info[key], float)
                            else str(info[key]))
        Chem.CreateAtomIntPropertyList(mol, UNIT_PROP)
        spans.append(info.get("span", float("nan")))
        w.write(mol)
    w.close()
    print(f"Written {len(built) - len(failed)} oligomers to {args.out}; every atom carries "
          f"'{UNIT_PROP}' (its repeat unit from 0, -1 for a cap).")
    if spans:
        import numpy as np
        print(f"End-to-end distance of the chain: median {np.median(spans):.1f} A, "
              f"range {np.min(spans):.1f}-{np.max(spans):.1f} A")
    if failed:
        print(f"{len(failed)} repeat unit(s) could not be built and are left out:")
        for name, smi, err in failed[:20]:
            print(f"  {name}: {smi}: {err}")
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more")


def cmd_unalign(args):
    """Give every molecule of a structure file a random pose (control for alignment methods)."""
    import numpy as np
    from rdkit import Chem
    from cmfqsar.align import random_rigid_transform

    ds = load_dataset(args.dataset, activity_prop=args.activity, activity_file=args.activity_file)
    rng = np.random.RandomState(args.seed)
    rot = None if args.max_rotation is None or args.max_rotation < 0 else args.max_rotation
    moved = []
    w = Chem.SDWriter(args.out)
    for m, name in zip(ds.mols, ds.names):
        mm = Chem.Mol(m)
        conf = mm.GetConformer()
        X0 = np.array(conf.GetPositions(), dtype=float)
        X = random_rigid_transform(X0, rng, max_rotation=rot, max_translation=args.max_translation)
        for i, xyz in enumerate(X):
            conf.SetAtomPosition(i, [float(v) for v in xyz])
        mm.SetProp("_Name", name)
        moved.append(float(np.sqrt(((X - X0) ** 2).sum(1).mean())))
        w.write(mm)
    w.close()
    print(f"Randomised {len(moved)} molecules ("
          + ("random orientation" if rot is None else f"rotation up to {rot:g} deg")
          + f", displacement up to {args.max_translation:g} A, seed {args.seed}): "
            f"RMSD {np.mean(moved):.2f} A on average, max {np.max(moved):.2f} A")
    print(f"Written to {args.out}")


def _fieldset_from(args, mols):
    """The field set a comparison or a clustering uses, built exactly as a model's would be."""
    physchem, atom_props = _split_fields(args.fields)
    cif = cif_types_in(mols, args.cif_scheme, args.cif_min) if args.cif else []
    return FieldSet.create(atom_properties=atom_props, physchem=physchem, cif_types=cif,
                           alpha=args.alpha, charge_model=args.charges,
                           cif_scheme=args.cif_scheme, param_scheme=args.param)


def cmd_compare(args):
    """Are two sets of molecules drawn from the same population?  A kernel two-sample test."""
    from cmfqsar.mmd import assemble, kernel_over, mmd_test, witness

    ds_a = load_dataset(args.dataset)
    if args.model:
        model, extra = load_model(args.model)
        fs = model.fieldset
        print(f"Model {args.model}: {model.train.n_mol} training molecules, "
              f"fields {', '.join(s_.label for s_ in fs.specs)}")
        mf = [build_fields(m, fs, n) for m, n in zip(ds_a.mols, ds_a.names)]
        table = AtomTable.from_molecules(mf)
        # all three blocks on the model's own field scale, so that they form one kernel
        K, mask = assemble(*_model_blocks(model, table))
        train_names = list(extra.get("train_names")
                           or getattr(model.train, "names", None) or [])
        if len(train_names) != model.train.n_mol:
            train_names = [str(i) for i in range(model.train.n_mol)]
        names = [f"train:{n}" for n in train_names] + list(ds_a.names)
        label_a, label_b = "the training set", args.dataset
    else:
        if not args.other:
            raise SystemExit("give a second data set, or --model to compare with a model's "
                             "training set")
        ds_b = load_dataset(args.other)
        fs = _fieldset_from(args, list(ds_a.mols) + list(ds_b.mols))
        K, mask = kernel_over(ds_a.mols, ds_a.names, ds_b.mols, ds_b.names, fs)
        names = list(ds_a.names) + list(ds_b.names)
        label_a, label_b = args.dataset, args.other
        print(f"Fields: {', '.join(s_.label for s_ in fs.specs)}, alpha = {args.alpha:g}")

    res = mmd_test(K, mask, permutations=args.permutations, seed=args.seed)
    print(f"\n{label_a} against {label_b}")
    print("  " + res.describe())
    if np.isfinite(res.null_sd):
        print(f"  the shuffled labels gave {res.null_mean:+.5f} +/- {res.null_sd:.5f}")
    w = witness(K, mask)
    order = np.argsort(w)
    print(f"\nMost unlike {label_a} (the witness, most negative first):")
    for i in order[:args.top]:
        print(f"  {names[i]:34s} {w[i]:+.4f}")
    print(f"Most typical of it:")
    for i in order[::-1][:args.top]:
        print(f"  {names[i]:34s} {w[i]:+.4f}")
    if args.out:
        import csv as _csv
        with open(args.out, "w", newline="") as fh:
            wr = _csv.writer(fh)
            wr.writerow(["name", "set", "witness"])
            for i, nm in enumerate(names):
                wr.writerow([nm, label_a if mask[i] else label_b, f"{w[i]:.6f}"])
        print(f"Witness written to {args.out}")
    if args.weights:
        from cmfqsar.shift import classifier_ratio, distance2, effective_size

        d = np.diag(K)
        ratio = classifier_ratio(distance2(K, d, d), ~mask, seed=args.seed)
        n_a = int(mask.sum())
        print(f"\nWeights that make {label_a} look like {label_b}:")
        print("  " + ratio.describe())
        print(f"  effective size {effective_size(ratio.w_train):.1f} of {n_a}: the weighted set "
              f"carries as much information as that many equally weighted molecules")
        w_all = np.empty(len(mask))
        w_all[mask] = ratio.w_train
        w_all[~mask] = ratio.w_library
        import csv as _csv
        with open(args.weights, "w", newline="") as fh:
            wr = _csv.writer(fh)
            wr.writerow(["name", "set", "density_ratio"])
            for i, nm in enumerate(names):
                wr.writerow([nm, label_a if mask[i] else label_b, f"{w_all[i]:.6g}"])
        print(f"Density ratio of every molecule written to {args.weights}")


def cmd_dependence(args):
    """Does the activity depend on the fields, and beyond a reference? (conditional HSIC test)"""
    from cmfqsar.descriptors import read_values
    from cmfqsar.hsic import hsic_test, strata_of

    ds = load_dataset(args.dataset, activity_prop=args.activity)
    y = np.asarray(ds.activity, float)
    keep = np.isfinite(y)
    z = None
    if args.given:
        z = np.array([read_values(m, [args.given])[0] for m in ds.mols], float)
        keep &= np.isfinite(z)
    mols = [m for m, k in zip(ds.mols, keep) if k]
    names = [nm for nm, k in zip(ds.names, keep) if k]
    y = y[keep]
    if len(y) < 8:
        raise SystemExit(f"{len(y)} molecules with an activity"
                         + (f" and a value of {args.given}" if args.given else "")
                         + ": too few to test anything")
    if keep.sum() < len(keep):
        print(f"{int(len(keep) - keep.sum())} molecules left out: no activity"
              + (f" or no value of {args.given}" if args.given else ""))
    fs = _fieldset_from(args, mols)
    mf = [build_fields(m, fs, nm) for m, nm in zip(mols, names)]
    probe = CMFModel(fieldset=fs, method="krr", normalize=True)
    K = probe.joint_kernel(probe.prepare_training_kernels(AtomTable.from_molecules(mf)))
    print(f"{len(y)} molecules; fields {', '.join(s_.label for s_ in fs.specs)}, "
          f"alpha = {args.alpha:g}; {args.permutations} permutations, "
          f"{args.kernel_y} kernel on the activity")
    plain = hsic_test(K, y, kernel_y=args.kernel_y, permutations=args.permutations,
                      seed=args.seed)
    print("\nDoes the activity depend on the fields at all?")
    print("  " + plain.describe())
    if z is None:
        return
    z = z[keep]
    strata, exact = strata_of(z, bins=args.bins or None)
    if exact and strata.max() + 1 > len(y) // 2 and not args.bins:
        print(f"\n{args.given} takes {strata.max() + 1} distinct values on {len(y)} molecules, so "
              f"most strata hold one molecule. Give --bins to cut it into quantile bins (the "
              f"test is then approximate), or choose a reference with fewer values.")
    if not exact and args.kernel_y != "linear":
        raise SystemExit("a binned reference needs the linear kernel on the activity, which "
                         "removes a straight line in the reference within each bin")
    cond = hsic_test(K, y, strata=strata, exact=exact, kernel_y=args.kernel_y,
                     permutations=args.permutations, seed=args.seed,
                     covariate=None if exact else z)
    print(f"\nDoes it depend on the fields beyond {args.given}?")
    print("  " + cond.describe())
    if cond.informative < len(y) // 2:
        print(f"  only {cond.informative} of {len(y)} molecules share a stratum with another; "
              f"the test has little to work with")
    if cond.p_value <= 0.05:
        print(f"  the fields carry information about the activity that {args.given} does not")
    else:
        print(f"  no evidence that the fields carry more than {args.given}; a field model may "
              f"be measuring {args.given} in another form. Absence of evidence is not evidence "
              f"of absence on a small set.")
    if not exact:
        print(f"  {args.given} was cut into {strata.max() + 1} bins and a straight line in it was "
              f"removed within each bin; the test is approximate (5 % or fewer false positives "
              f"at the 5 % level in benchmarks/run_hsic.py)")


def cmd_expected(args):
    """The expected field of a molecule with a given activity (conditional mean embedding)."""
    from cmfqsar.cme import expected_fields, fit_cme, pattern
    from cmfqsar.cofields import _point_chunk, export_cube, make_grid, per_molecule_fields

    ds = load_dataset(args.dataset, activity_prop=args.activity)
    y = np.asarray(ds.activity, float)
    keep = np.isfinite(y)
    mols = [m for m, k in zip(ds.mols, keep) if k]
    names = [nm for nm, k in zip(ds.names, keep) if k]
    y = y[keep]
    if len(y) < 8:
        raise SystemExit(f"{len(y)} molecules with an activity: too few to estimate an expected "
                         f"field")
    if keep.sum() < len(keep):
        print(f"{int(len(keep) - keep.sum())} molecules left out: no activity")
    if len(y) > EXPECTED_MAX_MOLECULES:
        raise SystemExit(f"{len(y)} molecules: the kernel over all of them would need "
                         f"{len(y) ** 2 * 8 * 6 / 1e9:.1f} GB; the limit is "
                         f"{EXPECTED_MAX_MOLECULES} molecules")
    fs = _fieldset_from(args, mols)
    table = AtomTable.from_molecules([build_fields(m, fs, nm) for m, nm in zip(mols, names)])
    probe = CMFModel(fieldset=fs, method="krr", normalize=True)
    K = probe.joint_kernel(probe.prepare_training_kernels(table))
    print(f"{len(y)} molecules, activity {y.min():.3g} to {y.max():.3g}; fields "
          f"{', '.join(s_.label for s_ in fs.specs)}, alpha = {args.alpha:g}")
    fits = {ky: fit_cme(K, y, ky) for ky in ("linear", "gauss")}
    fit = fits[args.kernel_y]
    print(f"\nThe conditional mean embedding: {fit.describe()}.")
    other = fits["gauss" if args.kernel_y == "linear" else "linear"]
    print(f"  with {'the Gaussian kernel' if other.kernel_y == 'gauss' else 'a straight line'} "
          f"instead: {100 * other.explained:.1f} %")
    if fit.explained <= 0:
        print("  the activity explains none of the field variance out of fold: the expected "
              "field at any activity is the mean field within its error")
    targets = expected_fields(fit, args.at) if args.at else []
    for ef in targets:
        print(f"\nExpected field at activity {ef.activity:g}:")
        if not (y.min() <= ef.activity <= y.max()):
            print(f"  {ef.activity:g} lies outside the training activities"
                  + ("; the straight line extrapolates to it" if fit.kernel_y == "linear" else
                     "; the Gaussian weights fade there and the field falls back to the mean"))
        if fit.kernel_y == "gauss":
            print(f"  {100 * ef.from_mean:.0f} % of the weight only restores the mean field")
        print(f"  an average of about {ef.effective_size:.0f} molecules; the largest weights: "
              + ", ".join(f"{nm} {w:+.3f}" for nm, w in ef.leading(names, 5)))
    if args.weights_out and targets:
        import csv
        with open(args.weights_out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["name", "activity"] + [f"weight at {ef.activity:g}" for ef in targets])
            for i, nm in enumerate(names):
                w.writerow([nm, f"{y[i]:.6g}"] + [f"{ef.weights[i]:.6g}" for ef in targets])
        print(f"\nweights written to {args.weights_out}")
    if not args.out_prefix:
        return
    grid = make_grid(table.coords, margin=args.margin, spacing=args.spacing)
    pts = grid.points()
    chunk = _point_chunk(len(y))
    print(f"\ngrid {grid.shape} at {grid.spacing:g} A = {grid.n_points} points")
    for f, spec in enumerate(fs.specs):
        basis = probe.training_field_basis(f)
        W = np.stack([ef.weights for ef in targets], axis=1) if targets else np.zeros((len(y), 0))
        mean = np.zeros(len(pts))
        pat = np.zeros(len(pts))
        exp_ = np.zeros((W.shape[1], len(pts)))
        for a in range(0, len(pts), chunk):
            X = per_molecule_fields(probe, f, pts[a:a + chunk], chunk=chunk, basis=basis)
            mean[a:a + chunk] = X.mean(axis=0)
            pat[a:a + chunk] = pattern(y, X)
            exp_[:, a:a + chunk] = W.T @ X
        written = [f"{args.out_prefix}_pattern_{spec.name}.cube"]
        export_cube(written[0], grid, pat, title=f"CMF pattern of {spec.name}: covariance of "
                                                 f"the field with the activity")
        for k, ef in enumerate(targets):
            tag = f"{ef.activity:g}"
            pe = f"{args.out_prefix}_expected_{tag}_{spec.name}.cube"
            pd = f"{args.out_prefix}_departure_{tag}_{spec.name}.cube"
            export_cube(pe, grid, exp_[k], title=f"CMF expected {spec.name} field at "
                                                 f"activity {tag}")
            export_cube(pd, grid, exp_[k] - mean, title=f"CMF expected {spec.name} field at "
                                                         f"activity {tag} minus the mean field")
            written += [pe, pd]
        print(f"  {spec.name}: " + ", ".join(os.path.basename(p) for p in written))


#: `cmf expected` builds the joint kernel over every molecule at once; above this many molecules
#: it refuses instead of filling memory
EXPECTED_MAX_MOLECULES = 5000


#: `cmf pick` builds the joint kernel over every molecule at once, five n by n matrices of
#: float64 for the default fields; above this many molecules it refuses instead of filling memory
PICK_MAX_MOLECULES = 5000


def cmd_pick(args):
    """A few molecules that stand for a library: kernel herding and its references."""
    from cmfqsar.herding import METHODS, herd, mmd2_subset, pick

    ds = load_dataset(args.dataset)
    made = load_dataset(args.made) if args.made else None
    mols = list(ds.mols) + (list(made.mols) if made else [])
    names = list(ds.names) + (list(made.names) if made else [])
    n_lib, n = len(ds), len(mols)
    if n > PICK_MAX_MOLECULES:
        raise SystemExit(f"{n} molecules: the kernel would need about "
                         f"{5 * 8 * n * n / 1e9:.1f} GB. Pick from a random part of the library, "
                         f"at most {PICK_MAX_MOLECULES} molecules")
    if not 0 < args.n <= n_lib:
        raise SystemExit(f"--n must lie between 1 and the {n_lib} molecules of the library")
    if made and args.method not in ("herding", "greedy"):
        raise SystemExit("--made continues a herding run; the other rules do not take it")
    fs = _fieldset_from(args, mols)
    print(f"{n_lib} molecules in the library"
          + (f", {len(made)} already made" if made else "")
          + f"; fields {', '.join(s_.label for s_ in fs.specs)}, alpha = {args.alpha:g}")
    mf = [build_fields(m, fs, nm) for m, nm in zip(mols, names)]
    probe = CMFModel(fieldset=fs, method="krr", normalize=True)
    K = probe.joint_kernel(probe.prepare_training_kernels(AtomTable.from_molecules(mf)))
    if args.kernel == "gauss":
        from cmfqsar.herding import distance2_matrix
        D2 = distance2_matrix(K)
        off = D2[np.triu_indices(n, 1)]
        K = np.exp(-D2 / max(float(np.median(off[off > 1e-12])) if np.any(off > 1e-12)
                             else 1.0, 1e-300))
    target = np.r_[np.ones(n_lib), np.zeros(n - n_lib)]
    if args.method in ("herding", "greedy"):
        chosen = herd(K, args.n, weights=target, method=args.method,
                      first=np.arange(n_lib, n) if made else None)
    else:
        chosen = pick(K[:n_lib, :n_lib], args.n, method=args.method, seed=args.seed)
    K_lib = K[:n_lib, :n_lib]
    steps = [mmd2_subset(K_lib, chosen[:t + 1]) for t in range(len(chosen))]
    rng = np.random.RandomState(args.seed)
    rand = [mmd2_subset(K_lib, rng.choice(n_lib, args.n, replace=False)) for _ in range(200)]
    print(f"\n{args.n} molecules by {args.method} ({', '.join(METHODS)} are available):")
    for t, j in enumerate(chosen):
        print(f"  {t + 1:4d}. {names[j]:34s} MMD^2 of the first {t + 1}: {steps[t]:.5f}")
    print(f"\nMMD^2 between the {args.n} chosen and the library: {steps[-1]:.5f}; random "
          f"choices of {args.n} give a median of {np.median(rand):.5f} "
          f"(5 to 95 %: {np.percentile(rand, 5):.5f} to {np.percentile(rand, 95):.5f})")
    if made:
        print("  (the MMD^2 values are of the new molecules alone; the herding rule counted the "
              "molecules already made as chosen)")
    if args.out:
        import csv as _csv
        with open(args.out, "w", newline="") as fh:
            wr = _csv.writer(fh)
            wr.writerow(["rank", "name", "mmd2_of_the_first"])
            for t, j in enumerate(chosen):
                wr.writerow([t + 1, names[j], f"{steps[t]:.6g}"])
        print(f"Written to {args.out}")
    if args.sdf_out:
        from rdkit import Chem
        with Chem.SDWriter(args.sdf_out) as w:
            for t, j in enumerate(chosen):
                m = Chem.Mol(mols[j])
                m.SetProp("pick_rank", str(t + 1))
                w.write(m)
        print(f"The chosen molecules, in order, written to {args.sdf_out}")


def cmd_cluster(args):
    """Cluster a set by the field kernel itself, and compare that with its scaffolds."""
    from cmfqsar.chemotypes import chemotype_labels
    from cmfqsar.spectral import adjusted_rand, spectral_clusters

    ds = load_dataset(args.dataset, activity_prop=args.activity)
    fs = _fieldset_from(args, list(ds.mols))
    print(f"{len(ds)} molecules, fields: {', '.join(s_.label for s_ in fs.specs)}, "
          f"alpha = {args.alpha:g}")
    mf = [build_fields(m, fs, n) for m, n in zip(ds.mols, ds.names)]
    probe = CMFModel(fieldset=fs, method="krr", normalize=True)
    K = probe.joint_kernel(probe.prepare_training_kernels(AtomTable.from_molecules(mf)))
    fit = spectral_clusters(K, k=args.clusters, k_max=args.max_clusters, seed=args.seed)
    print(fit.describe())
    print(f"  eigenvalues {np.round(fit.eigenvalues[:min(8, len(fit.eigenvalues))], 4)}")

    scaffolds, scaffold_smiles = chemotype_labels(ds.mols, min_size=args.min_scaffold)
    ari = adjusted_rand(fit.labels, scaffolds)
    print(f"\n{len(set(scaffolds.tolist()))} scaffold groups; agreement with the field clusters: "
          f"adjusted Rand index {ari:+.3f}")
    if ari > 0.5:
        print("  the two partitions largely agree, so grouping by scaffold groups the kernel too")
    elif ari > 0.2:
        print("  the two partitions agree in part: the scaffold split is not the kernel's split")
    else:
        print("  the two partitions disagree: what the chemist calls a series and what the model "
              "finds similar are different things here, and a leave-one-scaffold-out figure is "
              "not testing what it appears to")
    if np.isfinite(ds.activity).sum() >= 3:
        for c in sorted(fit.sizes):
            sel = fit.labels == c
            y = ds.activity[sel]
            y = y[np.isfinite(y)]
            if len(y):
                print(f"  cluster {c}: {int(sel.sum()):4d} molecules, activity "
                      f"{y.mean():+.2f} +/- {y.std():.2f}")
    if args.out:
        import csv as _csv
        with open(args.out, "w", newline="") as fh:
            wr = _csv.writer(fh)
            wr.writerow(["name", "field_cluster", "scaffold_group", "scaffold"])
            for i, nm in enumerate(ds.names):
                g = int(scaffolds[i])
                wr.writerow([nm, int(fit.labels[i]), g,
                             scaffold_smiles[g] if g < len(scaffold_smiles) else ""])
        print(f"Clusters written to {args.out}")


def cmd_kcca(args):
    """What the field sees that another view does not: item F6 of the plan."""
    import csv as _csv
    from cmfqsar import kcca as KC
    from cmfqsar.descriptors import fingerprint_kernel

    ds = load_dataset(args.dataset, activity_prop=args.activity)
    if len(ds) < 6:
        raise SystemExit("canonical correlation needs at least six molecules")
    fs = _fieldset_from(args, list(ds.mols))
    mf = [build_fields(m, fs, n) for m, n in zip(ds.mols, ds.names)]
    table = AtomTable.from_molecules(mf)
    probe = CMFModel(fieldset=fs, method="krr", normalize=not args.raw)
    K = probe.joint_kernel(probe.prepare_training_kernels(table))
    print(f"View A: {len(ds)} molecules, fields {', '.join(s_.label for s_ in fs.specs)}, "
          f"alpha = {args.alpha:g}" + ("" if args.raw else ", cosine-normalised"))

    probe_b = None
    fs_b = None
    if args.other == "ecfp4":
        L = fingerprint_kernel(ds.mols, radius=args.radius, bits=args.bits)
        print(f"View B: Tanimoto coefficient of {args.bits}-bit Morgan fingerprints of radius "
              f"{args.radius} (no shape, no pose)")
    else:
        other = argparse.Namespace(**vars(args))
        if args.other_fields:
            other.fields = args.other_fields
        if args.other_alpha is not None:
            other.alpha = args.other_alpha
        if args.other == "fields":
            if not args.other_fields:
                raise SystemExit("--other fields needs --other-fields with the fields of view B")
            mols_b, names_b, what = list(ds.mols), list(ds.names), "the same molecules"
        else:
            if not args.other_dataset:
                raise SystemExit("--other dataset needs --other-dataset with the file of view B")
            ds_b = load_dataset(args.other_dataset)
            where = {n: i for i, n in enumerate(ds_b.names)}
            missing = [n for n in ds.names if n not in where]
            if missing:
                raise SystemExit(f"{len(missing)} molecules of {args.dataset} are not in "
                                 f"{args.other_dataset} (matched by name): "
                                 f"{', '.join(missing[:5])}")
            mols_b = [ds_b.mols[where[n]] for n in ds.names]
            names_b = list(ds.names)
            what = os.path.basename(args.other_dataset)
        fs_b = _fieldset_from(other, mols_b)
        table_b = AtomTable.from_molecules([build_fields(m, fs_b, n)
                                            for m, n in zip(mols_b, names_b)])
        probe_b = CMFModel(fieldset=fs_b, method="krr", normalize=not args.raw)
        L = probe_b.joint_kernel(probe_b.prepare_training_kernels(table_b))
        print(f"View B: {what}, fields {', '.join(s_.label for s_ in fs_b.specs)}, "
              f"alpha = {other.alpha:g}")

    y = np.asarray(ds.activity, float)
    has_y = np.isfinite(y).sum() >= 6
    res = KC.analyse(K, L, y=y if has_y else None, ridge=args.ridge, components=args.components,
                     folds=args.folds, seed=args.seed, permutations=args.permutations,
                     progress=(lambda msg: print("  ...", msg, flush=True)) if not args.quiet
                     else None)
    print()
    print(res.describe())
    if not has_y:
        print("  (ii) needs an activity: give --activity to ask which directions carry it")

    k = min(args.components, res.fit.n_components)
    models_a = [KC.component_model(probe, res.fit.a[:, i], res.fit.u[:, i]) for i in range(k)]
    models_b = []
    if probe_b is not None:
        models_b = [KC.component_model(probe_b, res.fit.b[:, i], res.fit.v[:, i])
                    for i in range(k)]
        from cmfqsar.transfer import incompatible
        why = incompatible(models_a[0], models_b[0]) if models_a and models_b else "no components"
        if why is None:
            M = KC.component_cosines(models_a, models_b)
            diag, off = KC.cosine_summary(M)
            print()
            print("  (iii) cosine between the co-field of component i in view A and of "
                  "component j in view B:")
            print("        " + "".join(f"   B{j + 1:<4d}" for j in range(k)))
            for i in range(k):
                print(f"     A{i + 1:<3d}" + "".join(f"  {M[i, j]:+6.3f} " for j in range(k)))
            print(f"       the same component: {diag:+.3f} on average; different components: "
                  f"{off:.3f} (absolute); "
                  + ("the components are readable from either side" if diag > off else
                     "the two sides of a component do not draw the same picture"))
        else:
            print(f"  (iii) the co-fields of the two views cannot be compared by a cosine: {why}")
    elif args.other == "ecfp4":
        print("  (iii) a fingerprint has no co-field; only the field side of each component can "
              "be drawn")

    if args.save_components:
        os.makedirs(args.save_components, exist_ok=True)
        for view, models in (("A", models_a), ("B", models_b)):
            for i, m in enumerate(models):
                path = os.path.join(args.save_components, f"{view}{i + 1}.cmf")
                save_model(path, m, extra={"train_names": list(ds.names),
                                           "kcca_component": i + 1, "kcca_view": view,
                                           "rho": float(res.fit.rho[i])})
        if res.private_coef is not None:
            m = KC.component_model(probe, res.private_coef, res.ycv_private)
            m.y = y.copy()
            save_model(os.path.join(args.save_components, "private.cmf"), m,
                       extra={"train_names": list(ds.names), "kcca_view": "A",
                              "kcca_part": "the part of view A that view B does not contain",
                              "q2": float(res.q2_private)})
        first = os.path.join(args.save_components, "A1.cmf")
        print(f"\n  components written to {args.save_components} as model files; draw one with: "
              f"cmf cofield {first} --out-prefix A1"
              + ("; private.cmf is the activity model on the part of view A that view B does "
                 "not contain, and its co-field is where that part carries the activity"
                 if res.private_coef is not None else ""))
    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["name", "activity"] + [f"u{i + 1}" for i in range(k)]
                       + [f"v{i + 1}" for i in range(k)])
            for j, nm in enumerate(ds.names):
                w.writerow([nm, f"{y[j]:.6g}" if np.isfinite(y[j]) else ""]
                           + [f"{res.fit.u[j, i]:.6f}" for i in range(k)]
                           + [f"{res.fit.v[j, i]:.6f}" for i in range(k)])
        print(f"  canonical variates written to {args.out}")


def cmd_map(args):
    """Chemical space map and activity landscape (kernel PCA + GTM) from the CMF kernels."""
    import csv as _csv
    from cmfqsar.gtm import CMFMap, predict_from_landscape

    ds = load_dataset(args.dataset, activity_prop=args.activity, activity_file=args.activity_file)
    ok = np.isfinite(ds.activity)
    idx = [i for i in range(len(ds)) if ok[i]] if args.all else [i for i in ds.train_indices if ok[i]]
    if len(idx) < 8:
        raise SystemExit("a map needs at least eight molecules with activity values")
    physchem, atom_props = _split_fields(args.fields)
    cif = cif_types_in([ds.mols[i] for i in idx], args.cif_scheme, args.cif_min) if args.cif else []
    fs = FieldSet.create(atom_properties=atom_props, physchem=physchem, cif_types=cif, alpha=args.alpha, charge_model=args.charges,
                         cif_scheme=args.cif_scheme, param_scheme=args.param)
    print(f"{len(idx)} molecules, fields: {', '.join(s.label for s in fs.specs)}, alpha = {args.alpha:g}")
    mf = [build_fields(ds.mols[i], fs, ds.names[i]) for i in idx]
    cmap = CMFMap(n_components=args.components, grid=args.grid, rbf=args.rbf, normalize=True)
    cmap.fit(AtomTable.from_molecules(mf), fs,
             progress=lambda m_, f_: print("  " + m_, flush=True) if "iteration" not in m_ else None)
    ev = cmap.kpca.explained_variance_ratio
    ll = cmap.gtm.log_likelihood_
    print(f"kernel variance explained by the first components: {np.round(ev[:5], 3)} "
          f"(first two: {100 * ev[:2].sum():.0f} %)")
    print(f"log-likelihood {ll[0]:.0f} -> {ll[-1]:.0f} in {len(ll)} EM iterations")
    land = cmap.activity_landscape(ds.activity[idx])
    print(f"{int(np.isfinite(land).sum())} of {args.grid ** 2} nodes carry data; "
          f"landscape spans {np.nanmin(land):.2f}..{np.nanmax(land):.2f}")
    pred = predict_from_landscape(cmap.R_, land)
    good = np.isfinite(pred)
    if good.sum() > 2:
        from cmfqsar.model import r2_score, rmse
        print(f"landscape fit on the mapped molecules: R2 {r2_score(ds.activity[idx][good], pred[good]):.3f}, "
              f"RMSE {rmse(ds.activity[idx][good], pred[good]):.3f}")
    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["name", "subset", "activity", "x", "y"])
            for k, i in enumerate(idx):
                w.writerow([ds.names[i], ds.subset[i], f"{ds.activity[i]:.4f}",
                            f"{cmap.coords_[k, 0]:.4f}", f"{cmap.coords_[k, 1]:.4f}"])
        print(f"Map coordinates written to {args.out}")
    if args.landscape_out:
        with open(args.landscape_out, "w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["x", "y", "landscape", "density"])
            dens = cmap.density()
            for k, (x, y) in enumerate(cmap.gtm.latent):
                w.writerow([f"{x:.4f}", f"{y:.4f}",
                            "" if not np.isfinite(land[k]) else f"{land[k]:.4f}", f"{dens[k]:.4f}"])
        print(f"Landscape written to {args.landscape_out}")


def main(argv=None):
    p = argparse.ArgumentParser(description="CMF 3D-QSAR command line")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build a model")
    b.add_argument("dataset")
    b.add_argument("--activity", default=None, help="SD property with the activity values")
    b.add_argument("--activity-file", default=None,
                   help="text table 'name activity [set]' with the activities (and the train/test split: 1/2)")
    b.add_argument("--test-file", default=None, help="separate structure file with the test set")
    b.add_argument("--align-decoys", action="store_true",
                   help="place every decoy in the frame of the training set by maximising its field "
                        "similarity to it, so that no decoy is rejected merely for being posed badly")
    b.add_argument("--decoy-restarts", type=int, default=6,
                   help="random starting orientations per decoy (default 6)")
    b.add_argument("--decoy-conformers", type=int, default=1, metavar="N",
                   help="generate N conformations of every decoy and keep the one that poses "
                        "best, so that a decoy is not rejected for the conformation its file "
                        "happened to carry. The pose from the file is always among the "
                        "candidates, and the cost is N times the alignment")
    b.add_argument("--unlabelled", default=None, metavar="FILE",
                   help="molecules with fields but no activity, added to the training table for "
                        "--method lapkrr. They are rows of the kernel and terms of the model's "
                        "expansion, so the co-field sees them, but nothing is fitted or scored "
                        "against them. Unlike --decoys, which are never trained on at all")
    b.add_argument("--decoys", default=None,
                   help="structure file with background molecules (presumed inactive) used only to "
                        "evaluate a screening model: reports AUC and enrichment at the top 1/5/10 %%")
    b.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    b.add_argument("--cif", action="store_true", help="add continuous indicator fields")
    b.add_argument("--cif-scheme", default="sybyl", choices=["sybyl", "element", "element+aromatic", "pbh"])
    b.add_argument("--cif-min", type=int, default=5, help="min. number of molecules containing an atom type")
    b.add_argument("--cif-types", default=None,
                   help="explicit comma-separated list of CIF atom types (overrides the --cif-min selection)")
    b.add_argument("--pharm", action="store_true",
                   help="add indicator fields of the six pharmacophore features (donor, "
                        "acceptor, aromatic, hydrophobe, cation, anion), which unlike the Sybyl "
                        "indicators are each carried by most molecules of a series and read "
                        "directly as a pharmacophore")
    b.add_argument("--pharm-min", type=int, default=5, metavar="N",
                   help="a feature is used when at least this many training molecules carry it")
    b.add_argument("--pharm-features", default=None,
                   help="explicit comma-separated list of features (overrides --pharm-min)")
    b.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    b.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"],
                   help="parameterisation of the hydrophobic/H-bond fields: RDKit (Crippen + built-in rules) "
                        "or the Sybyl-type increments of the original CMF scripts (tripos; -legacy reproduces "
                        "the hydrogen-counting bug of the 2013 scripts)")
    b.add_argument("--method", default="krr",
                   choices=["krr", "gp", "kpls", "lapkrr", "svr", "nusvr", "ranksvm", "svc",
                            "nusvc", "gpc",
                            "kfda", "klr", "ocsvm", "ocmean", "ocknn", "ocgp", "ockpca",
                            "fuse-max", "fuse-min", "fuse-sum", "fuse-med",
                            "fuse-anz", "fuse-mnz", "fuse-euc", "fuse-rrf"],
                   help="kpls is kernel partial least squares, the kernel form of the PLS "
                        "regression CoMFA uses: with the linear kernel it is PLS in the space of "
                        "the fields, regularised by the number of components (--pls-components) "
                        "instead of lambda. "
                        "lapkrr is Laplacian-regularised kernel ridge regression: kernel ridge "
                        "regression with a second penalty that asks the prediction to change "
                        "slowly between molecules close in field space, so that molecules "
                        "without a measured activity (--unlabelled) take part in the fit. Its "
                        "two settings are the ridge (--lams) and the weight of that penalty "
                        "(--manifold-weights), with --neighbours deciding how local it is. "
                        "gpc is the Gaussian-process classifier (Laplace approximation): it "
                        "gives calibrated probabilities, a posterior variance per molecule and "
                        "the marginal likelihood, and takes its amplitude from the C grid. "
                        "kfda is the kernel Fisher discriminant: the classifier whose score is "
                        "linear in the field, so it is the only one of the three a co-field can "
                        "be drawn from. Its ridge comes from the lambda grid, its threshold from "
                        "the out-of-fold balanced accuracy and its probabilities from a logistic "
                        "fit on the out-of-fold scores. "
                        "klr is kernel logistic regression: the same posterior mode gpc finds, "
                        "with its ridge taken from the lambda grid instead of from the marginal "
                        "likelihood and with no posterior variance, so its probability is the "
                        "likelihood at the mode and its decision boundary is p = 0.5. The "
                        "fuse-* methods are the data-fusion rules for the one-class task: one "
                        "score from the similarities to the individual actives, with nothing "
                        "fitted; fuse-max is the similarity to the best-matching active and "
                        "fuse-sum is the centroid description under another name")
    b.add_argument("--prop-missing", default="error", choices=["error", "zero"],
                   help="what to do when a molecule carries no value for a prop: field; "
                        "'error' names the molecule, 'zero' treats it as having none")
    b.add_argument("--probes", default=None, metavar="P,Q",
                   help="GRID-like probe fields: what a water, methyl, carbonyl, amine or cation "
                        "probe would gain by sitting at each point. Each atom carries several "
                        "Gaussians fitted to that attraction, so the kernel stays analytic; the "
                        "repulsive wall is left to the steric field, which already is one")
    b.add_argument("--probe-terms", type=int, default=4, metavar="K",
                   help="Gaussians per atom in a probe field (default 4). The kernel costs the "
                        "square of this, so 3 is the fast setting and 5 the accurate one")
    b.add_argument("--descriptors", default=None, metavar="A,B",
                   help="molecule properties to use as non-field descriptors, beside the fields: "
                        "one number per molecule, standardised on the training set and added to "
                        "the kernel as a block of its own. For what a field cannot represent - a "
                        "measured logP, a medium, a temperature, an energy from a quantum "
                        "calculation. A name beginning with calc: is computed instead of read: "
                        "calc:mw, calc:clogp, calc:tpsa, calc:rotatable, or any of RDKit's own "
                        "descriptors by its RDKit name (calc:NumHAcceptors, calc:FractionCSP3, "
                        "calc:BalabanJ, ...). Do not pass anything derived from the activity")
    b.add_argument("--descriptor-h", type=float, default=1.0, metavar="H",
                   help="mixing coefficient of the descriptor block (default 1, like a field); "
                        "0 switches it off without removing it from the model")
    b.add_argument("--kernel", default="fields", choices=["fields", "autocorrelation", "surface"],
                   help="where the kernel comes from: the overlap integrals of the fields, which "
                        "needs the molecules to share a frame; the rotation-invariant "
                        "autocorrelation of those fields, which needs no alignment at all; or "
                        "the surface autocorrelation, for molecules over a surface at z = 0 "
                        "(normal +z): invariant in the plane, heights kept, no in-plane alignment")
    b.add_argument("--surface-z", type=float, nargs=3, default=(1.0, 6.0, 1.0),
                   metavar=("ZMIN", "ZMAX", "ZSTEP"),
                   help="surface kernel: the height channels, from ZMIN to ZMAX in steps of "
                        "ZSTEP angstrom (default 1 6 1)")
    b.add_argument("--ac-sigma", type=float, default=0.75, metavar="S",
                   help="autocorrelation: width in angstrom along the distance axis, which also "
                        "sets the spacing of the channels")
    b.add_argument("--ac-dmax", type=float, default=12.0, metavar="D",
                   help="autocorrelation: longest interatomic distance resolved")
    b.add_argument("--ac-chirality", action="store_true",
                   help="autocorrelation: add the three-point signed channels, which are what "
                        "makes enantiomers distinguishable. A distance distribution is the same "
                        "for a molecule and its mirror image; the signed volume spanned by three "
                        "field-weighted moments is not. Off by default, so a model built without "
                        "it is unchanged")
    b.add_argument("--ac-chirality-shells", type=int, default=4, metavar="S",
                   help="autocorrelation: radial shells the signed volume is resolved over; "
                        "1 gives the single global invariant per field triple")
    b.add_argument("--block-weights", default=None, metavar="W",
                   help="autocorrelation / surface: mixing coefficients of the channel blocks "
                        "(one block per pair of field types), the analogue of the h_f of the "
                        "overlap kernel. 'balanced' gives every kind of block -- within a group "
                        "of fields, across two groups -- the same share of the kernel; 'align' "
                        "or 'alignf' set them by centred kernel alignment of the per-block "
                        "kernels, re-derived inside every cross-validation fold; KIND=W,... "
                        "names them (e.g. indicator=0.3,indicator*physchem=0.5; unnamed kinds "
                        "weigh 1, 0 removes a kind). Default: every block weighs 1")
    b.add_argument("--block-groups", default=None, metavar="G",
                   help="the groups of fields the kinds of block are made of, as "
                        "'GROUP=field,field;GROUP=cif:*' (patterns allowed); fields not named "
                        "fall into the default grouping: the continuous indicator fields "
                        "('indicator') against the rest ('physchem')")
    b.add_argument("--block-rho", type=float, default=1.0, metavar="R",
                   help="--block-weights alignf: shrinkage towards equal block weights (0 = none)")
    b.add_argument("--oc-k", type=int, default=5, metavar="K",
                   help="ocknn: how many nearest actives the distance is taken to")
    b.add_argument("--oc-components", type=int, default=5, metavar="Q",
                   help="ockpca: dimension of the principal subspace of the actives")
    b.add_argument("--oc-lam", type=float, default=0.1, metavar="L",
                   help="ocgp: ridge on the constant target")
    b.add_argument("--oc-score", default="mean", choices=["mean", "mean_over_sd"],
                   help="ocgp: the predictive mean, or the mean divided by its standard "
                        "deviation, which also lowers the score of a molecule the model knows "
                        "nothing about")
    b.add_argument("--fusion-threshold", type=float, default=0.0, metavar="S",
                   help="fuse-anz / fuse-mnz: what counts as a match. These two rules divide and "
                        "multiply by the number of actives a molecule matches, so on a field "
                        "similarity, where nothing is near zero, the default of 0 makes that "
                        "count a constant and both rules collapse onto fuse-sum exactly; give a "
                        "threshold inside the range the similarities actually span")
    b.add_argument("--rrf-k", type=float, default=60.0, metavar="K",
                   help="fuse-rrf: the constant of reciprocal rank fusion")
    b.add_argument("--task", default="regression",
                   choices=["regression", "classification", "oneclass"],
                   help="regression (default), binary classification, or one-class / novelty detection "
                        "for similarity-based virtual screening")
    b.add_argument("--threshold", type=float, default=None,
                   help="classification: activity threshold separating active from inactive")
    b.add_argument("--active-below", action="store_true",
                   help="classification: active means activity <= threshold (e.g. for IC50 in nM)")
    b.add_argument("--class-property", default=None,
                   help="classification: SD property holding the class (1/-1, active/inactive)")
    b.add_argument("--normalize", action="store_true", help="cosine-normalise field kernels")
    b.add_argument("--raw-scale", action="store_true", help="do not rescale field kernels to unit mean diagonal")
    b.add_argument("--no-bias", action="store_true", help="KRR without bias term (b = 0)")
    b.add_argument("--alphas", default="0.2,0.3,0.5,0.7,1.0,1.5,2.0,3.0")
    b.add_argument("--lams", default="1e-4,1e-3,1e-2,0.1,1,10")
    b.add_argument("--pls-components", default="1,2,3,4,5,6,7,8,10,12", metavar="N,M,...",
                   help="--method kpls: the numbers of PLS components tried; the one with the "
                        "lowest RMSEcv is kept, as lambda is for KRR")
    b.add_argument("--manifold-weights", default="0,0.01,0.1,1", metavar="G,H,...",
                   help="--method lapkrr: the weights of the smoothness penalty tried; the one "
                        "with the lowest RMSEcv is kept, together with lambda. A weight of 0 is "
                        "plain kernel ridge regression on the labelled molecules, so it is the "
                        "reference the search can fall back to")
    b.add_argument("--neighbours", type=int, default=10, metavar="K",
                   help="--method lapkrr: how many closest molecules each molecule is asked to "
                        "resemble in the smoothness penalty (default 10). 0 keeps every pair, "
                        "which makes the penalty global instead of local")
    b.add_argument("--lam-search", default="grid", choices=["grid", "brent"],
                   help="brent: continuous minimisation of RMSEcv over lambda within [min, max] of --lams")
    b.add_argument("--alpha-search", default="grid", choices=["grid", "nelder-mead", "per-field"],
                   help="nelder-mead: simultaneous minimisation of RMSEcv over (alpha, lambda) with R's "
                        "Nelder-Mead simplex on kernels interpolated between the --alphas grid points "
                        "(protocol of the 2015 CIF paper); --lams is then ignored. "
                        "per-field: one attenuation per field by coordinate descent on the evidence, "
                        "starting from the best shared width (needs --select evidence)")
    b.add_argument("--nm-start", default="0.25,5",
                   help="starting point alpha,lambda of the Nelder-Mead search (default: that of the R scripts)")
    b.add_argument("--Cs", default="0.1,1,10,100")
    b.add_argument("--epsilons", default="0.05,0.1,0.2")
    b.add_argument("--nus", default="0.3,0.5,0.7")
    b.add_argument("--optimize-h", action="store_true", help="optimise mixing coefficients (model-selection bias!)")
    b.add_argument("--mkl", nargs="?", const="align", default=None,
                   choices=["align", "alignf", "evidence"],
                   help="multiple kernel learning: set the mixing coefficients h_f by centred "
                        "kernel alignment, either per field ('align', default) or jointly "
                        "('alignf'), or by maximising the marginal likelihood of the mixture "
                        "('evidence'); the kernel stays linear, so co-fields remain valid")
    b.add_argument("--mkl-rho", type=float, default=1.0,
                   help="shrinkage of the joint alignment towards equal weights (0 = none)")
    b.add_argument("--kernel-layer", default="linear",
                   choices=["linear", "gauss", "mixed", "arccos1", "arccos2"],
                   help="nonlinear layer on top of the CMF kernel: a radial basis function in the "
                        "field Hilbert space ('gauss'), the linear kernel plus such a function at "
                        "the median width with the two weights set by the evidence ('mixed': no "
                        "width is searched; regression with krr or gp, and --select evidence), or "
                        "the arc-cosine kernel of an infinitely wide network with one or two "
                        "hidden layers; co-fields and atom contributions are then unavailable")
    b.add_argument("--gammas", default="0.25,0.5,1,2,4",
                   help="bandwidth grid of the Gaussian layer in units of the inverse median "
                        "squared distance between the training molecules")
    b.add_argument("--conformations", default="single", choices=["single", "ensemble"],
                   help="how a molecule is represented: by one conformation (the default, as in "
                        "the papers) or by the weighted mean field of a conformational ensemble, "
                        "which is the fourth dimension of 4D-QSAR")
    b.add_argument("--conformers", type=int, default=0, metavar="N",
                   help="generate up to N conformations per molecule before building, keeping the "
                        "input pose as the first one")
    b.add_argument("--conformer-window", type=float, default=0.0, metavar="A",
                   help="keep only conformations within this heavy-atom RMSD of the pose the "
                        "molecule arrived in, measured where they are placed, so that the ensemble "
                        "covers the flexibility around an aligned pose rather than the whole "
                        "conformational surface (0 = no window)")
    b.add_argument("--prune-rmsd", type=float, default=0.5, metavar="A",
                   help="discard a generated conformation within this heavy-atom RMSD of a better one")
    b.add_argument("--conformer-align", default="self",
                   choices=["self", "core", "reference", "field"],
                   help="where the generated conformations are put, which is what the kernel "
                        "compares: 'self' superimposes them on the molecule's own input pose "
                        "(the default, as before), 'core' does the same but only over the "
                        "scaffold shared with the reference, so the published pose of the "
                        "scaffold survives and only the flexible part moves, 'reference' "
                        "superimposes every conformation on one reference molecule of the series "
                        "through their common substructure, and 'field' refines that by "
                        "maximising the CMF kernel with the reference")
    b.add_argument("--conformer-align-ref", type=int, default=-1, metavar="I",
                   help="molecule to align the conformations to (0-based index in the data set); "
                        "the default takes the largest molecule, whose common substructure with "
                        "the others is the most likely to be the scaffold of the series")
    b.add_argument("--conformer-weighting", default="uniform",
                   choices=["uniform", "boltzmann", "property", "given"],
                   help="weights of the conformations in the mean field; 'given' reads them "
                        "from the file (see --member-weight)")
    b.add_argument("--kt", type=float, default=0.6, metavar="KCAL",
                   help="kT for the Boltzmann weights (default 0.6 kcal/mol, about RT at 300 K)")
    b.add_argument("--second-endpoint", default=None, metavar="COLUMN",
                   help="model a second endpoint from this property of the same file together "
                        "with the activity (plan item SC1). The two share the molecules' kernel "
                        "and are tied by one correlation, so a molecule measured against one of "
                        "them informs the other; `predict` then reports both and their "
                        "difference, and `cofield --endpoint` draws either or the selectivity")
    b.add_argument("--task-rho", type=float, default=None, metavar="R",
                   help="the correlation between the two endpoints; the default chooses it by "
                        "the marginal likelihood")
    b.add_argument("--task-rhos", default=None, metavar="LIST",
                   help="the correlations the evidence chooses among (default: 25 values from "
                        "nearly -1 to 0.95)")
    b.add_argument("--increments", default=None, metavar="FILE",
                   help="read the atomic increments of the hydrophobic and hydrogen-bond fields "
                        "from a JSON table instead of the published one (plan item D5). Needs "
                        "--param tripos")
    b.add_argument("--learn-increments", action="store_true",
                   help="fit those increments on the training set instead of taking them from "
                        "the table. The q2 of the same cross-validation is then optimistic; "
                        "measure on a test set or with --nested")
    b.add_argument("--learn-increments-alpha", type=float, default=0.5, metavar="A",
                   help="the attenuation the increments are fitted at (default 0.5)")
    b.add_argument("--learn-increments-lam", type=float, default=0.1, metavar="L",
                   help="the ridge the increments are fitted at (default 0.1)")
    b.add_argument("--learn-increments-rho", type=float, default=1.0, metavar="R",
                   help="how strongly the fit is held near the published increments (default 1)")
    b.add_argument("--save-increments", default=None, metavar="FILE",
                   help="write the fitted increments to this JSON file")
    b.add_argument("--tautomers", default=None, choices=["score", "uniform", "given"],
                   help="represent every molecule by the mean field of its tautomers instead of "
                        "by the form the file gives (plan item D4). 'score' keeps the forms "
                        "RDKit scores highest, 'uniform' keeps all of them, 'given' reads "
                        "relative energies in kcal/mol from the molecule property "
                        "'tautomer_energies'. The first two are assumptions, not populations")
    b.add_argument("--tautomer-forms", type=int, default=8, metavar="N",
                   help="forms kept per molecule at most (default 8)")
    b.add_argument("--ph", type=float, default=None, metavar="PH",
                   help="represent every molecule by the pKa-weighted mean field of its "
                        "protonation states at this pH instead of by the state the file gives "
                        "(plan item D4). Needs Dimorphite-DL, whose patterns find the ionisable "
                        "sites and whose regression pKa values set the weights")
    b.add_argument("--ph-states", type=int, default=8, metavar="N",
                   help="states kept per molecule at most, the likeliest ones (default 8)")
    b.add_argument("--ph-min-population", type=float, default=0.01, metavar="F",
                   help="drop a state that holds less than this share of the molecule "
                        "(default 0.01)")
    b.add_argument("--max-conformers", type=int, default=0, metavar="N",
                   help="use at most the N conformations of each molecule with the largest weights "
                        "(0 = all)")
    b.add_argument("--ensemble-by", default=None, metavar="KEY",
                   help="group the records of a multi-record file into ensembles, by 'name' or "
                        "by the named property")
    b.add_argument("--member-weight", default=None, metavar="PROP",
                   help="the record property that holds each record's weight in its ensemble "
                        "(plan item MS5); implies --conformer-weighting given. With "
                        "--ensemble-by, records of one sample may have different atoms -- "
                        "solvation shells, frames of a mixture -- and are joined into one mean "
                        "field in --conformations ensemble")
    b.add_argument("--folds", type=int, default=10)
    b.add_argument("--cv-no-shuffle", action="store_true",
                   help="interleaved folds in file order (molecule i -> fold i mod k) instead of shuffled folds")
    b.add_argument("--test-fraction", type=float, default=0.0)
    b.add_argument("--align-train-variance", type=float, nargs="?", const=1.0, default=None,
                   metavar="MAX_RMSD",
                   help="before the final fit, realign the TRAINING set by minimising the posterior "
                        "variance, cross-validated so that no molecule is aligned against a model that "
                        "contains it; the value is the displacement limit in A (default 1.0, <=0 none). "
                        "The gain is not reliable - judge it on a test set, not on q2")
    b.add_argument("--align-train-rounds", type=int, default=1)
    b.add_argument("--align-train-folds", type=int, default=5)
    b.add_argument("--y-scramble", type=int, default=0, metavar="N",
                   help="y-randomisation: refit the model on N shuffles of the activities and "
                        "report where the real q2 falls among them. 20 is enough to see a "
                        "chance model, 100 for a p-value worth quoting")
    b.add_argument("--y-scramble-select", action="store_true",
                   help="repeat the whole search inside every shuffle instead of keeping the "
                        "chosen hyper-parameters, so that y-randomisation tests the procedure "
                        "and not only the fit. One cross-validation per grid point per shuffle; "
                        "the kernels are computed once because they do not depend on the "
                        "activities")
    b.add_argument("--low-rank", default=None, metavar="KIND:SIZE",
                   help="fit in the space of a few hundred landmarks instead of the space of "
                        "the molecules, for a training set too large for the exact kernel "
                        "(plan item B6). grid:SPACING puts Gaussian centres that many "
                        "angstroms apart over the frame; atoms:SPACING puts one on every atom "
                        "of up to 200 of the molecules, thinned to that spacing, which is what "
                        "a narrow field wants because a grid only spans a field while its "
                        "spacing is not much larger than the field's own width; molecules:N "
                        "takes N of the training molecules. fourier:N takes random Fourier "
                        "features of the field kernel instead of landmarks, N Sobol "
                        "frequencies per field (default 512, two columns each); they do not "
                        "depend on the training set and keep working at a narrow field. "
                        "lattice:TOL puts the frequencies on a lattice, which reproduces the "
                        "exact kernel to the tolerance TOL (default 0.001) but needs many "
                        "thousands of columns at an attenuation above about 1. The model is "
                        "saved and predicted from like any other, and it scores a test set and "
                        "calibrates a conformal interval when it is asked to; what this path "
                        "does not do is "
                        "a second endpoint or the JSON report")
    b.add_argument("--low-rank-block", type=int, default=256, metavar="N",
                   help="molecules per block while the features are built; the memory of the "
                        "fit does not depend on it (default 256)")
    b.add_argument("--bootstrap", type=int, default=0, metavar="N",
                   help="percentile confidence intervals for q2 and R2pred from N bootstrap "
                        "resamples of the (observed, predicted) pairs")
    b.add_argument("--bootstrap-refit", type=int, default=0, metavar="N",
                   help="Cramer's bootstrap as well: N resamples of the training set, each "
                        "refitted and scored on the molecules left out of the bag")
    b.add_argument("--select", default="cv", choices=["cv", "evidence"],
                   help="how alpha and lambda are chosen: by cross-validation, or by the Gaussian-process marginal likelihood, which costs one factorisation per candidate instead of one per fold and holds nothing out (regression with krr or gp only)")
    b.add_argument("--rank-gap", type=float, default=0.0, metavar="D",
                   help="ranksvm: ignore pairs whose activities differ by less than this. A pair "
                        "closer than the experimental error is a matter of chance, and learning it is "
                        "learning noise; half a log unit suits pooled literature data")
    b.add_argument("--rank-pairs", type=int, default=4000, metavar="N",
                   help="ranksvm: the largest number of pairs used. The solver works on the "
                        "kernel between pairs, so the cost is quadratic in this number and the "
                        "default already asks for 128 MB; a larger set is subsampled once, "
                        "reproducibly")
    b.add_argument("--rank-groups", default=None, metavar="PROP",
                   help="ranksvm: a molecule property naming the assay, paper or series. Pairs "
                        "are then formed only inside a group, so an offset between two sources "
                        "cancels instead of being learnt")
    b.add_argument("--conformal", type=float, default=None, metavar="LEVEL",
                   help="calibrate a prediction interval at this level (0.9) on the errors of "
                        "the cross-validation, and store it with the model")
    b.add_argument("--warp", type=int, default=0, metavar="TERMS",
                   help="learn a monotone transform of the activity together with the fit "
                        "(plan item ND11), with this many tanh terms; 2 is the usual choice and "
                        "0 none. A skewed or floored activity scale is modelled in the warped "
                        "units and every prediction and interval is carried back to the "
                        "original ones; the co-field and the atom contributions are then read "
                        "in the warped units, which the output says. The transform is kept only "
                        "if its evidence beats the penalty for its parameters, so a series "
                        "already close to normal is left alone")
    b.add_argument("--calibration", action="store_true",
                   help="check on the folds that the predictive standard deviation means what it "
                        "says: the root mean square of the standardised residual, the shares "
                        "inside one and two standard deviations, and the correction factor")
    b.add_argument("--error-predictors", action="store_true",
                   help="score the GP variance, the applicability domain and the conformal width "
                        "against the errors actually made on the test set, by rank correlation, "
                        "risk-coverage efficiency and the RMSE of the trusted against the "
                        "doubted half")
    b.add_argument("--conformal-normalise", action="store_true",
                   help="with --conformal: widen the interval for molecules far from the "
                        "training set, instead of one width everywhere")
    b.add_argument("--domain", action="store_true",
                   help="report the applicability domain of the molecules outside the training "
                        "set: their similarity to it, against a threshold taken from the "
                        "training set's own spread")
    b.add_argument("--domain-k", type=int, default=3, metavar="K",
                   help="how many nearest training molecules the similarity is averaged over")
    b.add_argument("--domain-quantile", type=float, default=0.05, metavar="Q",
                   help="the quantile of the training set's own similarities that becomes the "
                        "threshold (default 0.05)")
    b.add_argument("--nested", action="store_true", help="external (nested) cross-validation")
    b.add_argument("--nested-on", default="train", choices=["train", "all"],
                   help="run the external CV on the training set or on all molecules (train + test)")
    b.add_argument("--outer-folds", type=int, default=5)
    b.add_argument("--repeats", type=int, default=1)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--save", default=None)
    b.add_argument("--predictions", default=None)
    b.add_argument("--json", default=None, help="write all statistics and predictions to a JSON file")
    b.set_defaults(func=cmd_build)
    bc = sub.add_parser("build-crystals",
                        help="build a model on periodic structures (CIF, POSCAR, extended XYZ, "
                             "ASE JSON): the periodic field autocorrelation of cmfqsar/periodic.py")
    bc.add_argument("dataset", help="an ASE-readable file with one or more structures, or a "
                                    "folder of such files (one structure per file, named after "
                                    "it)")
    bc.add_argument("--target", default=None, metavar="KEY",
                    help="per-structure info key with the property (extended XYZ, or a key of "
                         "the rows of an ASE database); without --target and --target-file the "
                         "one numeric info field the files carry is taken")
    bc.add_argument("--target-file", default=None, metavar="CSV",
                    help="CSV 'name,value' with the property, matched on the structures' 'name' "
                         "info key (default name: <formula>_<index>)")
    bc.add_argument("--target-column", default=None, metavar="TITLE",
                    help="with --target-file, the title of the column to read instead of the "
                         "second one, for a table that holds several properties; with "
                         "--site-file, instead of the third one")
    bc.add_argument("--site-file", default=None, metavar="CSV",
                    help="a value per site instead of per structure (plan item NT7): CSV "
                         "'structure,site,value' with a header row, the site being the index of "
                         "the atom counted from 0. One sample per measured site; the folds hold "
                         "out whole structures. `cmf sites` then predicts every site of a "
                         "new structure")
    bc.add_argument("--fields", default="electrostatic,steric,prop:electronegativity",
                    help="physico-chemical fields: electrostatic (oxidation states), steric (atomic "
                         "volume), prop:electronegativity, prop:mass, prop:inverse_sqrt_mass (the "
                         "field of the light atoms), prop:coordination, "
                         "prop:generalized_coordination and prop:exposure (where each atom sits: "
                         "its neighbours and its accessible fraction, computed from the "
                         "positions), or prop:<array> for any per-atom array of the file (Bader "
                         "charges, magnetic moments, ...)")
    bc.add_argument("--elements", default="auto",
                    help="indicator fields: 'auto' (one per element in at least --min-structures "
                         "training structures, plus one for the rest), 'none', or a list Na,Cl,O")
    bc.add_argument("--min-structures", type=int, default=5, metavar="N")
    bc.add_argument("--descriptors", default=None, metavar="A,B",
                    help="numbers beside the channels, one per structure, standardised on the "
                         "training set and added to the kernel as a block of their own. The "
                         "periodic channels are per atom, so the size of a particle reaches the "
                         "model only this way. Computed: calc:atoms, calc:diameter, "
                         "calc:gyration_radius, calc:aspect_ratio, calc:surface_fraction, "
                         "calc:surface_area, and the electrode quantities calc:capacity, "
                         "calc:density, ...; any other name is read from the structures' info "
                         "fields or from --descriptor-file. Do not pass anything derived from "
                         "the target")
    bc.add_argument("--descriptor-file", default=None, metavar="CSV",
                    help="a table of measured values (hydrodynamic size, zeta potential, ...): "
                         "the first column holds the structure names, every other numeric "
                         "column is one quantity. Without --descriptors every such column "
                         "becomes a descriptor")
    bc.add_argument("--descriptor-h", type=float, default=1.0, metavar="H",
                    help="mixing coefficient of the descriptor block (default 1)")
    bc.add_argument("--charges", default="oxidation",
                    choices=["oxidation", "electronegativity", "file", "dft"],
                    help="electrostatic weights: oxidation states guessed from the composition, the "
                         "electronegativity proxy, the 'oxi_states'/'charges' array of the file, or "
                         "'dft', which takes the Bader charges of a calculation where the structure "
                         "carries them and the guess where it does not")
    bc.add_argument("--cutoff", type=float, default=10.0, metavar="R",
                    help="neighbours are summed out to this radius (angstrom)")
    bc.add_argument("--sigma", type=float, default=0.5, metavar="S",
                    help="width and spacing of the distance channels (angstrom)")
    bc.add_argument("--taper", type=float, default=2.0, metavar="T",
                    help="width of the cosine taper below the cutoff; 0 for a hard cutoff")
    bc.add_argument("--no-background", action="store_true",
                    help="keep the uniform-density term instead of subtracting it")
    bc.add_argument("--pbc", default=None, metavar="AXES",
                    help="which lattice directions are periodic, as letters: 'abc' for a crystal "
                         "(the default of most files), 'ab' for a layer with the vacuum along c, "
                         "'a' for a chain, 'none' for a particle or a molecule with open "
                         "boundaries. The background is then taken per unit volume, area or "
                         "length and no pair is counted across the vacuum; a layer split across "
                         "the cell boundary is gathered")
    bc.add_argument("--kernel", default="autocorrelation",
                    choices=["autocorrelation", "particle-surface"],
                    help="'autocorrelation': the periodic field autocorrelation, for crystals, "
                         "layers, chains and particles. 'particle-surface': for coated "
                         "particles (plan item NT5): the fields of the ligand shell, measured "
                         "on the surface of the core, with the height above that surface and "
                         "the distance along it as the two axes")
    bc.add_argument("--core", default="metals", metavar="RULE",
                    help="--kernel particle-surface: which atoms are the core. 'metals' (every "
                         "metal atom), a list of elements (Au or Cd,Se), or 'array:NAME' for a "
                         "per-atom array of the file that is non-zero on the core")
    bc.add_argument("--core-shape", default="sphere", choices=["sphere", "cylinder", "plane"],
                    help="--kernel particle-surface: the surface fitted through the outer core "
                         "atoms: a sphere (a particle), a cylinder (a rod or a wire) or a plane "
                         "(a flat facet or a slab)")
    bc.add_argument("--shell-heights", default="2,12", metavar="MIN,MAX",
                    type=lambda s: tuple(float(x) for x in s.split(",")),
                    help="--kernel particle-surface: the heights above the core surface the "
                         "channels resolve, in angstrom (default 2,12), every --height-step")
    bc.add_argument("--heights", type=float, default=0.0, metavar="Z",
                    help="layers only: resolve the channels by the heights of both atoms above the "
                         "mean plane of the layer, from -Z to Z angstrom (0: distances only)")
    bc.add_argument("--height-step", type=float, default=1.0, metavar="DZ",
                    help="spacing and width of the height channels (angstrom), of --heights "
                         "and of --shell-heights")
    bc.add_argument("--oriented", action="store_true",
                    help="the third lattice vector is a physical 'up' (a layer on a substrate, a "
                         "Janus layer with a known face); otherwise the two faces are averaged")
    bc.add_argument("--block-weights", default=None, metavar="W",
                    help="mixing coefficients of the channel blocks (one per pair of field "
                         "types): 'balanced' gives the physico-chemical pairs, the indicator "
                         "pairs and the pairs across the two the same share of the kernel "
                         "however many blocks each kind has; 'align' / 'alignf' set every "
                         "block's weight by centred kernel alignment, re-derived inside every "
                         "cross-validation fold; KIND=W,... names them "
                         "(indicator=0.3,indicator*physchem=0.5; 0 removes a kind). "
                         "Default: every block weighs 1")
    bc.add_argument("--block-groups", default=None, metavar="G",
                    help="the groups the kinds of block are made of, 'GROUP=field,field;"
                         "GROUP=cif:*' (patterns allowed); unnamed fields fall into the default "
                         "grouping, the indicator fields ('indicator') against the rest "
                         "('physchem')")
    bc.add_argument("--block-rho", type=float, default=1.0, metavar="R",
                    help="--block-weights alignf: shrinkage towards equal block weights")
    bc.add_argument("--method", default="krr", choices=["krr", "gp", "svr", "nusvr"])
    bc.add_argument("--kernel-layer", default="linear",
                    choices=["linear", "gauss", "mixed", "arccos1", "arccos2"],
                    help="nonlinear layer on top of the kernel; 'mixed' is the linear kernel plus a "
                         "Gaussian one at the median width, weights by the evidence (regression "
                         "with krr or gp, and --select evidence)")
    bc.add_argument("--select", default="cv", choices=["cv", "evidence"],
                    help="how lambda is chosen: by cross-validation or by the evidence (regression "
                         "with krr or gp only; the mixed layer needs the evidence)")
    bc.add_argument("--lams", default="1e-4,1e-3,1e-2,0.1,1")
    bc.add_argument("--epsilons", default="0.1")
    bc.add_argument("--nus", default="0.5")
    bc.add_argument("--gammas", default="0.25,0.5,1,2,4")
    bc.add_argument("--folds", type=int, default=10)
    bc.add_argument("--external-cv", type=int, default=0, metavar="K",
                    help="external K-fold cross-validation with the regularisation chosen inside")
    bc.add_argument("--external-repeats", type=int, default=1)
    bc.add_argument("--test-fraction", type=float, default=0.0)
    bc.add_argument("--seed", type=int, default=0)
    bc.add_argument("--cv-no-shuffle", action="store_true")
    bc.add_argument("--top", type=int, default=15, help="channels of the co-pattern to print")
    bc.add_argument("--predictions", default=None, help="CSV with the fitted/test predictions")
    bc.add_argument("--save", default=None)
    bc.set_defaults(func=cmd_build_crystals)
    dg = sub.add_parser("diagnose", help="ask a data set what it can support, before modelling it")
    dg.add_argument("dataset")
    dg.add_argument("--activity", default=None, help="the activity property to use")
    dg.add_argument("--activity-file", default=None, help="a table of activities")
    dg.add_argument("--routes", nargs="*", default=None,
                    choices=["aligned", "counts", "invariant", "descriptors"],
                    help="which comparisons to run (all four by default)")
    dg.add_argument("--alphas", default=None, help="comma-separated attenuations to search")
    dg.add_argument("--descriptors", default=None,
                    help="comma-separated columns of the file that are real descriptors (for "
                         "example pH,T); they join the computed descriptors in the baseline. "
                         "Columns that are not named are reported and not used")
    dg.add_argument("--folds", type=int, default=10)
    dg.add_argument("--seed", type=int, default=0)
    dg.add_argument("--charges", default="gasteiger", help="gasteiger | mmff | file")
    dg.add_argument("--params", default="rdkit", help="rdkit | tripos | tripos-legacy")
    dg.add_argument("--json", default=None, help="write the diagnosis to this file as well")
    dg.add_argument("--verbose", action="store_true")
    dg.set_defaults(func=cmd_diagnose)

    q = sub.add_parser("predict", help="predict with a saved model, on molecules or on crystals")
    q.add_argument("model")
    q.add_argument("dataset", help="the structures to predict: a molecule file, or -- for a "
                                   "model fitted with `build-crystals` -- one structure file "
                                   "(CIF, POSCAR, extended XYZ, ASE JSON) or a folder of them")
    q.add_argument("--activity", default=None,
                   help="where the measured value is, when the file carries one: an SD property "
                        "of the molecules, or a per-structure info key of a crystal file")
    q.add_argument("--activity-file", default=None,
                   help="CSV 'name,value' with the measured values instead")
    q.add_argument("--activity-column", default=None, metavar="TITLE",
                   help="with --activity-file, the title of the column to read instead of the "
                        "second one")
    q.add_argument("--pbc", default=None, metavar="AXES",
                   help="crystals only: which lattice directions are periodic, as letters "
                        "('abc' for a crystal, 'ab' for a layer with the vacuum along c, 'a' "
                        "for a chain); without it the files decide. Use the same setting the "
                        "model was fitted with")
    q.add_argument("--ensemble-by", default=None, metavar="KEY",
                   help="group the records into ensembles as the model was built with: by "
                        "'name' or by the named property (plan item MS5)")
    q.add_argument("--member-weight", default=None, metavar="PROP",
                   help="the record property that holds each record's weight in its ensemble, "
                        "as the model was built with")
    q.add_argument("--out", default=None)
    q.add_argument("--align-variance", type=float, nargs="?", const=2.0, default=None, metavar="MAX_RMSD",
                   help="before predicting, align every molecule by minimising the posterior variance "
                        "of its prediction (Baskin & Zhokhova 2019); the optional value is the maximum "
                        "displacement in A from the input pose (default 2.0, <=0 for no limit)")
    q.add_argument("--align-restarts", type=int, default=2,
                   help="random restarts of the alignment search (default 2)")
    q.add_argument("--align-any-orientation", action="store_true",
                   help="let every restart try a completely different orientation, instead of "
                        "turning the input pose by at most about 63 degrees. This is for "
                        "molecules whose orientation is not known, for example structures built "
                        "from SMILES; it needs more --align-restarts than the default 2, and it "
                        "needs --align-variance 0, because a reorientation is a large "
                        "displacement. On the pose benchmark, with 20 restarts and no limit, it "
                        "is the difference between a median 1.35 A from the crystal pose and "
                        "0.11 A")
    q.add_argument("--align-flexible", action="store_true",
                   help="turn the rotatable bonds as well as moving the molecule, with the force "
                        "field as a prior on the conformation (the 2019 proposal in full); the "
                        "displacement limit then applies to the rigid motion only, since the "
                        "strain prior is what governs the conformation")
    q.add_argument("--align-conformers", type=int, default=5, metavar="N",
                   help="with --align-flexible, start the search from N generated conformations "
                        "besides the input one (default 5, 0 for the input one alone); a torsion "
                        "search is local, and on the FEP benchmark these are what remove the "
                        "conformational part of the error -- 0.86 A against 1.41 A median, and "
                        "better on 15 of 16 sets")
    q.add_argument("--align-energy-slack", type=float, default=10.0, metavar="KCAL",
                   help="with --align-flexible, how far the conformation may rise above the one "
                        "it started in before the strain prior penalises it (default 10)")
    q.add_argument("--align-energy-weight", type=float, default=1.0,
                   help="with --align-flexible, the weight of that penalty (0 switches it off)")
    q.add_argument("--align-max-torsions", type=int, default=12,
                   help="with --align-flexible, the largest number of rotatable bonds to search")
    q.add_argument("--aligned-out", default=None, help="write the aligned structures to this SDF")
    q.add_argument("--allow-mismatch", action="store_true",
                   help="predict even when the molecules were not prepared the way the model's "
                        "training set was (the check that otherwise refuses is printed either way)")
    q.add_argument("--align-pocket", default=None, metavar="STRUCTURE",
                   help="with --align-variance: put the receptor in the objective as well, so a "
                        "pose must both fit the pocket and sit inside the model's domain (PDB "
                        "or mmCIF of the complex or the site)")
    q.add_argument("--pocket-weight", type=float, default=1.0, metavar="W",
                   help="how much a unit of pocket complementarity is worth against a unit of "
                        "posterior variance; 0 is the confidence alignment alone")
    q.add_argument("--conformal", type=float, default=None, metavar="LEVEL",
                   help="report the model's calibrated interval at this level instead of the "
                        "one it was calibrated at; the model must carry a calibration")
    q.add_argument("--host-conc", type=float, default=None, metavar="MOL_PER_L",
                   help="read every prediction as the association constant of a 1:1 host-guest "
                        "complex and report, at this total host concentration (mol/L), the "
                        "solubility gain, the fraction of the guest bound after --dilution and "
                        "the release half-life (plan item SC2), with the conformal interval of "
                        "the model carried through when it has one")
    q.add_argument("--activity-scale", default="log10K", choices=["log10K", "lnK", "K", "dG"],
                   help="with --host-conc, what the activity is: log10 of K in L/mol (the "
                        "default, the scale of the cyclodextrin sets), its natural logarithm, "
                        "K itself, or the binding free energy dG in kJ/mol")
    q.add_argument("--intrinsic-solubility", type=float, default=None, metavar="MOL_PER_L",
                   help="with --host-conc, the solubility of the guest without host (mol/L): "
                        "the solubility gain is then that of an A_L phase-solubility diagram; "
                        "without it the gain is the upper bound 1 + K [host]")
    q.add_argument("--guest-conc", type=float, default=None, metavar="MOL_PER_L",
                   help="with --host-conc, the total guest concentration of the formulation "
                        "before dilution (mol/L); without it, the solubility the host gives the "
                        "guest when --intrinsic-solubility is known, else a guest much more "
                        "dilute than the host")
    q.add_argument("--dilution", type=float, default=1.0, metavar="D",
                   help="with --host-conc, how many times the formulation is diluted before the "
                        "fraction bound is reported (default 1: not diluted)")
    q.add_argument("--kon", type=float, default=None, metavar="RATE",
                   help="with --host-conc, the association rate constant in L/(mol s); without "
                        "it, the diffusion limit 8RT/(3 eta), which makes the half-life a lower "
                        "bound")
    q.add_argument("--temperature", type=float, default=298.15, metavar="KELVIN",
                   help="with --host-conc, the temperature of the diffusion limit and of the dG "
                        "scale (default 298.15 K)")
    q.add_argument("--viscosity", type=float, default=0.890, metavar="MPA_S",
                   help="with --host-conc, the viscosity of the solvent in mPa s for the "
                        "diffusion limit (default 0.890, water at 25 C)")
    q.add_argument("--shift", action="store_true",
                   help="weight the model's calibration errors by how typical each training "
                        "molecule is of the molecules being predicted (weighted conformal "
                        "prediction under covariate shift). Use it when the library differs from "
                        "the training set; a molecule unlike every training molecule gets an "
                        "infinite interval. Needs a model built with --conformal")
    q.add_argument("--sd", action="store_true",
                   help="print the predictive standard deviation of every structure in the units "
                        "of the activity (the GP variance put on the scale of the fit's noise) "
                        "and write it to the CSV as predicted_sd")
    q.add_argument("--tolerance", type=float, default=None, metavar="SD",
                   help="mark every structure whose predictive standard deviation exceeds this "
                        "value as one to pass to the fine level (a DFT calculation, a measurement) "
                        "instead of using the model's answer; implies --sd")
    q.add_argument("--rank-bound", type=float, default=0.0, metavar="BETA",
                   help="rank the molecules by a confidence bound, prediction minus BETA "
                        "posterior standard deviations, instead of by the prediction itself. A "
                        "screening library is mostly unlike the training set, and a kernel "
                        "method returns the training mean presented as a prediction for those "
                        "molecules; "
                        "subtracting the spread demotes them. One standard deviation is the "
                        "conventional starting point")
    q.add_argument("--smaller-is-better", action="store_true",
                   help="with --rank-bound, the activity is one where a smaller value is more "
                        "active, so the bound is added rather than subtracted")
    q.set_defaults(func=cmd_predict)
    u = sub.add_parser("unalign", help="give every molecule a random pose (control experiment)")
    u.add_argument("dataset")
    u.add_argument("out", help="output SDF")
    u.add_argument("--activity", default=None)
    u.add_argument("--activity-file", default=None)
    u.add_argument("--max-rotation", type=float, default=None, metavar="DEG",
                   help="maximum rotation angle in degrees; omitted means a uniformly random "
                        "orientation, which destroys the alignment completely")
    u.add_argument("--max-translation", type=float, default=2.0, metavar="A",
                   help="maximum displacement in A (default 2.0)")
    u.add_argument("--seed", type=int, default=0)
    u.set_defaults(func=cmd_unalign)
    po = sub.add_parser("polymers", help="build capped oligomers from repeat units written as "
                                         "SMILES with two attachment points (four for a "
                                         "ladder polymer), as an SDF")
    po.add_argument("table", help="a CSV (or tab- or semicolon-separated) table with one repeat unit "
                                  "per row; every column is copied to the SDF as a property")
    po.add_argument("out", help="output SDF")
    po.add_argument("--smiles-column", default="smiles", metavar="NAME",
                    help="the column with the repeat unit, written with two attachment points "
                         "(four for a ladder polymer) as * or [*] (default: smiles)")
    po.add_argument("--name-column", default=None, metavar="NAME",
                    help="the column with the polymer's name (default: polymer_1, polymer_2, ...)")
    po.add_argument("--units", type=int, default=3,
                    help="repeat units in the oligomer (default 3); an odd number has a middle "
                         "unit, which the descriptor of one repeat unit needs")
    po.add_argument("--stereo", default="isotactic", choices=["isotactic", "random"],
                    help="isotactic: every stereocentre the repeat unit leaves open is fixed once "
                         "and copied into every unit, so the build is reproducible; random: the "
                         "embedding chooses each one (default: isotactic)")
    po.add_argument("--conformers", type=int, default=4,
                    help="ETKDG conformations made per oligomer; the most extended one is kept "
                         "and optimised with MMFF94 (default 4)")
    po.add_argument("--seed", type=int, default=0)
    po.add_argument("--jobs", type=int, default=1, help="processes to build in (default 1)")
    po.set_defaults(func=cmd_polymers)
    g = sub.add_parser("map", help="chemical space map and activity landscape (kernel PCA + GTM)")
    g.add_argument("dataset")
    g.add_argument("--activity", default=None)
    g.add_argument("--activity-file", default=None)
    g.add_argument("--all", action="store_true", help="map every molecule, not only the training set")
    g.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    g.add_argument("--cif", action="store_true")
    g.add_argument("--cif-scheme", default="sybyl", choices=["sybyl", "element", "element+aromatic", "pbh"])
    g.add_argument("--cif-min", type=int, default=5)
    g.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    g.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"])
    g.add_argument("--alpha", type=float, default=0.5,
                   help="attenuation factor; a small value (0.02) with --cif gives an "
                        "alignment-free map, because CIFs then tend to atom counts")
    g.add_argument("--grid", type=int, default=20, help="map nodes per side (default 20)")
    g.add_argument("--rbf", type=int, default=5, help="radial basis functions per side (default 5)")
    g.add_argument("--components", type=int, default=15,
                   help="functional principal components kept before mapping (default 15)")
    g.add_argument("--out", default=None, help="CSV with the map coordinates of every molecule")
    g.add_argument("--landscape-out", default=None, help="CSV with the landscape on the node grid")
    g.set_defaults(func=cmd_map)

    cp = sub.add_parser("compare", help="are two sets of molecules the same population? (MMD)")
    cp.add_argument("dataset")
    cp.add_argument("other", nargs="?", default=None,
                    help="the second data set; omit it and give --model instead")
    cp.add_argument("--model", default=None,
                    help="compare the data set with a saved model's training set, using that "
                         "model's own fields")
    cp.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    cp.add_argument("--cif", action="store_true")
    cp.add_argument("--cif-scheme", default="sybyl",
                    choices=["sybyl", "element", "element+aromatic", "pbh"])
    cp.add_argument("--cif-min", type=int, default=5)
    cp.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    cp.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"])
    cp.add_argument("--alpha", type=float, default=0.5)
    cp.add_argument("--permutations", type=int, default=999,
                    help="shuffles of the labels that make the null distribution")
    cp.add_argument("--seed", type=int, default=0)
    cp.add_argument("--top", type=int, default=8, help="molecules listed at each end")
    cp.add_argument("--out", default=None, help="CSV of the witness value of every molecule")
    cp.add_argument("--weights", default=None, metavar="CSV",
                    help="estimate the density ratio p_second(x) / p_first(x) by kernel logistic "
                         "regression and write it for every molecule. On the first set (the "
                         "training set with --model) these are the weights that make it look "
                         "like the second")
    cp.set_defaults(func=cmd_compare)

    cl = sub.add_parser("cluster", help="cluster a set by its field kernel (spectral clustering)")
    cl.add_argument("dataset")
    cl.add_argument("--activity", default=None)
    cl.add_argument("--clusters", type=int, default=None,
                    help="how many; by default the eigengap decides")
    cl.add_argument("--max-clusters", type=int, default=10,
                    help="the largest number the eigengap may choose")
    cl.add_argument("--min-scaffold", type=int, default=3,
                    help="scaffold groups smaller than this are merged before the comparison")
    cl.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    cl.add_argument("--cif", action="store_true")
    cl.add_argument("--cif-scheme", default="sybyl",
                    choices=["sybyl", "element", "element+aromatic", "pbh"])
    cl.add_argument("--cif-min", type=int, default=5)
    cl.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    cl.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"])
    cl.add_argument("--alpha", type=float, default=0.5)
    cl.add_argument("--seed", type=int, default=0)
    cl.add_argument("--out", default=None, help="CSV of the cluster of every molecule")
    cl.set_defaults(func=cmd_cluster)

    pk = sub.add_parser("pick", help="a few molecules that stand for a library (kernel herding)")
    pk.add_argument("dataset", help="the library to choose from")
    pk.add_argument("--n", type=int, required=True, help="how many molecules to choose")
    pk.add_argument("--method", default="herding",
                    choices=["herding", "greedy", "maxmin", "kmedoids", "pivoted_cholesky",
                             "random"],
                    help="herding: the subset whose mean field is closest to the library's "
                         "(Chen, Welling and Smola 2010); greedy: the same with the exact greedy "
                         "step; maxmin: furthest-first diversity picking; kmedoids: the medoids "
                         "of k clusters in field space; pivoted_cholesky: always the molecule "
                         "least explained by those chosen; random")
    pk.add_argument("--kernel", default="linear", choices=["linear", "gauss"],
                    help="linear: the joint field kernel, so the mean field is matched; gauss: a "
                         "Gaussian of the field distance, which matches the whole distribution")
    pk.add_argument("--made", default=None,
                    help="a file of molecules already made or measured; herding continues from "
                         "them and does not choose molecules like them again")
    pk.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    pk.add_argument("--cif", action="store_true")
    pk.add_argument("--cif-scheme", default="sybyl",
                    choices=["sybyl", "element", "element+aromatic", "pbh"])
    pk.add_argument("--cif-min", type=int, default=5)
    pk.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    pk.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"])
    pk.add_argument("--alpha", type=float, default=0.5)
    pk.add_argument("--seed", type=int, default=0, help="for random choice and its reference")
    pk.add_argument("--out", default=None, help="CSV of the chosen molecules, in order")
    pk.add_argument("--sdf-out", default=None, help="SD file of the chosen molecules, in order")
    pk.set_defaults(func=cmd_pick)

    dp = sub.add_parser("dependence", help="does the activity depend on the fields, and beyond a "
                                           "reference such as a count? (conditional HSIC test)")
    dp.add_argument("dataset")
    dp.add_argument("--activity", default=None)
    dp.add_argument("--given", default=None, metavar="NAME",
                    help="the reference: a property of the file or a computed descriptor such as "
                         "calc:HeavyAtomCount or calc:clogp. The activities are permuted within "
                         "the molecules of equal value, which makes the test exact for a count")
    dp.add_argument("--bins", type=int, default=0,
                    help="cut a continuous reference into this many quantile bins and remove a "
                         "straight line in it within each bin (the test is then approximate)")
    dp.add_argument("--kernel-y", default="linear", choices=["linear", "gauss"],
                    help="linear: does the mean activity depend on the fields (default); gauss: "
                         "any dependence, the spread included")
    dp.add_argument("--permutations", type=int, default=999)
    dp.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    dp.add_argument("--cif", action="store_true")
    dp.add_argument("--cif-scheme", default="sybyl",
                    choices=["sybyl", "element", "element+aromatic", "pbh"])
    dp.add_argument("--cif-min", type=int, default=5)
    dp.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    dp.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"])
    dp.add_argument("--alpha", type=float, default=0.5)
    dp.add_argument("--seed", type=int, default=0)
    dp.set_defaults(func=cmd_dependence)

    ex = sub.add_parser("expected", help="the expected field of a molecule with a given "
                                         "activity, and the pattern of the field with the "
                                         "activity (conditional mean embedding)")
    ex.add_argument("dataset")
    ex.add_argument("--activity", default=None)
    ex.add_argument("--at", type=float, action="append", default=[], metavar="VALUE",
                    help="an activity at which to give the expected field; repeat for several")
    ex.add_argument("--kernel-y", default="gauss", choices=["gauss", "linear"],
                    help="gauss: a smoothed average of molecules with activities near the one "
                         "asked for, falling back to the mean field outside the training range "
                         "(default); linear: the mean field plus a straight line in the activity, "
                         "which extrapolates")
    ex.add_argument("--out-prefix", default=None, metavar="PREFIX",
                    help="write <prefix>_pattern_<field>.cube, and for every --at "
                         "<prefix>_expected_<value>_<field>.cube and "
                         "<prefix>_departure_<value>_<field>.cube (the expected field minus "
                         "the mean field)")
    ex.add_argument("--weights-out", default=None, metavar="CSV",
                    help="write the weight of every training molecule at every --at")
    ex.add_argument("--spacing", type=float, default=0.5, metavar="A")
    ex.add_argument("--margin", type=float, default=3.0, metavar="A")
    ex.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    ex.add_argument("--cif", action="store_true")
    ex.add_argument("--cif-scheme", default="sybyl",
                    choices=["sybyl", "element", "element+aromatic", "pbh"])
    ex.add_argument("--cif-min", type=int, default=5)
    ex.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    ex.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"])
    ex.add_argument("--alpha", type=float, default=0.5)
    ex.set_defaults(func=cmd_expected)

    kc = sub.add_parser("kcca", help="what the field sees that another view does not (kernel "
                                     "canonical correlation analysis)")
    kc.add_argument("dataset")
    kc.add_argument("--activity", default=None,
                    help="activity property, for asking which directions carry it")
    kc.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd",
                    help="the fields of view A")
    kc.add_argument("--cif", action="store_true")
    kc.add_argument("--cif-scheme", default="sybyl",
                    choices=["sybyl", "element", "element+aromatic", "pbh"])
    kc.add_argument("--cif-min", type=int, default=5)
    kc.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    kc.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"])
    kc.add_argument("--alpha", type=float, default=0.5)
    kc.add_argument("--raw", action="store_true",
                    help="do not cosine-normalise the field kernels (the default normalises)")
    kc.add_argument("--other", default="ecfp4", choices=["ecfp4", "fields", "dataset"],
                    help="view B: the ECFP4 Tanimoto kernel of the same molecules (default), "
                         "another set of fields of the same molecules (--other-fields), or the "
                         "same molecules from another file, matched by name (--other-dataset)")
    kc.add_argument("--other-fields", default=None,
                    help="the fields of view B, for --other fields or --other dataset")
    kc.add_argument("--other-alpha", type=float, default=None,
                    help="the attenuation of view B (default: the same as view A)")
    kc.add_argument("--other-dataset", default=None, metavar="FILE",
                    help="the file of view B, for --other dataset")
    kc.add_argument("--radius", type=int, default=2, help="Morgan radius of the fingerprint")
    kc.add_argument("--bits", type=int, default=2048, help="length of the fingerprint")
    kc.add_argument("--ridge", type=float, default=None,
                    help="the ridge, as a multiple of the mean eigenvalue; by default chosen "
                         "on held-out molecules from a grid")
    kc.add_argument("--components", type=int, default=3,
                    help="leading components to report, and directions per activity model")
    kc.add_argument("--folds", type=int, default=5)
    kc.add_argument("--permutations", type=int, default=200,
                    help="shuffled pairings that make the null distribution; 0 skips it")
    kc.add_argument("--seed", type=int, default=0)
    kc.add_argument("--save-components", default=None, metavar="DIR",
                    help="write each leading component as a model file, to draw its co-field")
    kc.add_argument("--out", default=None, metavar="FILE",
                    help="CSV of the canonical variates of every molecule")
    kc.add_argument("--quiet", action="store_true", help="no progress lines")
    kc.set_defaults(func=cmd_kcca)

    e = sub.add_parser("explain", help="Shapley decomposition of a prediction (any kernel)")
    e.add_argument("--allow-mismatch", action="store_true",
                   help="go on when the molecules were not prepared the way the model's training set was")
    e.add_argument("model")
    e.add_argument("dataset")
    e.add_argument("--activity", default=None)
    e.add_argument("--molecule", default=None,
                   help="name of the molecule to explain, or several separated by commas "
                        "(default: every molecule of the file)")
    e.add_argument("--players", default="atoms",
                   choices=["atoms", "groups", "fields", "atomfields"],
                   help="what the prediction is divided between: atoms, the substituents of the "
                        "common scaffold of the file, the field types, or atoms crossed with "
                        "field types, which is the basis of a Shapley field")
    e.add_argument("--cube", default=None, metavar="PREFIX",
                   help="with --players atomfields, write one Gaussian cube per field type, "
                        "named <PREFIX>_<molecule>_<field>.cube")
    e.add_argument("--cube-spacing", type=float, default=0.5, metavar="A")
    e.add_argument("--samples", type=int, default=400,
                   help="permutations sampled when the players are too many to enumerate")
    e.add_argument("--interactions", action="store_true",
                   help="also report second-order Shapley interaction indices")
    e.add_argument("--top", type=int, default=15, help="rows printed per molecule")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", default=None, help="CSV with all values")
    e.set_defaults(func=cmd_explain)

    i = sub.add_parser("mil", help="multi-instance learning over conformations (4D, selection)")
    i.add_argument("dataset")
    i.add_argument("--activity", default=None)
    i.add_argument("--activity-file", default=None)
    i.add_argument("--ensemble-by", default=None, metavar="KEY",
                   help="group the records of a multi-conformer file into bags, by 'name' or by "
                        "the named property")
    i.add_argument("--conformers", type=int, default=0, metavar="N",
                   help="generate up to N conformations per molecule first, keeping the input "
                        "pose as the first one")
    i.add_argument("--prune-rmsd", type=float, default=0.5, metavar="A")
    i.add_argument("--conformer-align", default="self",
                   choices=["self", "core", "reference", "field"],
                   help="where the generated conformations are placed")
    i.add_argument("--conformer-window", type=float, default=0.0, metavar="A",
                   help="keep only conformations within this distance of the arrival pose")
    i.add_argument("--max-conformers", type=int, default=0, metavar="N",
                   help="use at most the first N conformations of every molecule")
    i.add_argument("--dock", action="store_true",
                   help="place every conformation in the pocket by rigid-body optimisation "
                        "before learning, so that the bag is bound-like rather than gas-phase")
    i.add_argument("--structure", default=None,
                   help="PDB or mmCIF file of the protein; by default the pocket stored beside "
                        "the data set is used, or the entry it names is fetched")
    i.add_argument("--dock-restarts", type=int, default=1, metavar="N",
                   help="bounded random restarts per conformation (0 = optimise from where it is)")
    i.add_argument("--dock-keep", type=int, default=0, metavar="N",
                   help="keep only the N best-scoring poses of each molecule (0 = all)")
    i.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    i.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    i.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"])
    i.add_argument("--raw-kernels", action="store_true",
                   help="do not cosine-normalise the conformation kernels")
    i.add_argument("--alphas", default="0.3,0.5,1.0")
    i.add_argument("--lams", default="1e-2,0.1,1")
    i.add_argument("--betas", default="1,3,10",
                   help="hardness of the weighting; 0, the plain ensemble, is always included "
                        "and a large value approaches choosing one conformation")
    i.add_argument("--hard", action="store_true",
                   help="also try hard selection: exactly one conformation per molecule")
    i.add_argument("--init", default="first", choices=["first", "uniform"],
                   help="where the alternation starts: the arrival pose, or equal weights")
    i.add_argument("--rounds", type=int, default=10,
                   help="maximum rounds of fit and re-weight")
    i.add_argument("--folds", type=int, default=10)
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--out", default=None,
                   help="CSV with the chosen conformation of every training molecule")
    i.set_defaults(func=cmd_mil)

    h = sub.add_parser("hetero", help="series of several chemotypes: cluster, align, place, judge")
    h.add_argument("dataset")
    h.add_argument("--activity", default=None)
    h.add_argument("--activity-file", default=None)
    h.add_argument("--generic-scaffolds", action="store_true",
                   help="group by the generic framework, ignoring elements and bond orders, "
                        "which merges chemotypes that differ only in heteroatoms")
    h.add_argument("--min-group", type=int, default=3, metavar="N",
                   help="scaffolds with fewer than N molecules are pooled into one group")
    h.add_argument("--max-folds", type=int, default=0, metavar="N",
                   help="bundle the chemotypes into N folds instead of holding out one at a time")
    h.add_argument("--align-within", action="store_true",
                   help="superimpose the molecules of each chemotype on its largest member")
    h.add_argument("--place", default=None, choices=["field", "fieldgraph", "dock"],
                   help="place the chemotypes relative to one another, each moved as a rigid "
                        "body: by field similarity with the reference chemotype, by matching "
                        "their typed field extrema, which needs no overlap to start from, or by "
                        "docking its reference into the binding site")
    h.add_argument("--reference-group", type=int, default=0, metavar="G",
                   help="which chemotype stays still when placing by field similarity")
    h.add_argument("--structure", default=None, help="protein structure for --place dock")
    h.add_argument("--restarts", type=int, default=2)
    h.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd",
                   help="physico-chemical fields; the hydrophobic and hydrogen-bond ones are "
                        "atomic increments fitted to logP and Abraham's constants, so they are "
                        "property fields. Pass an empty list to compare with --cif alone")
    h.add_argument("--cif", action="store_true",
                   help="also use continuous indicator fields, one per atom type")
    h.add_argument("--cif-min", type=int, default=5, metavar="N",
                   help="an indicator field needs atoms of its type in at least N molecules")
    h.add_argument("--cif-scheme", default="sybyl",
                   choices=["sybyl", "element", "element+aromatic", "pbh"])
    h.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    h.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"])
    h.add_argument("--raw-kernels", action="store_true")
    h.add_argument("--alphas", default="0.3,0.5,1.0")
    h.add_argument("--lams", default="1e-2,0.1,1")
    h.add_argument("--baseline-alpha", type=float, default=None, metavar="A",
                   help="attenuation of the alignment-free indicator fields; omitted, the "
                        "baseline is the limit these fields tend to, taken from the atom counts "
                        "themselves, which is exactly pose-free and much faster. A value takes "
                        "the Gaussian route at that attenuation instead, which has to be far "
                        "smaller than a modelling one, since the dependence on the poses decreases "
                        f"only linearly in it ({BASELINE_ALPHA:g} is close enough)")
    h.add_argument("--top", type=int, default=10)
    h.add_argument("--seed", type=int, default=0)
    h.add_argument("--out", default=None, help="CSV with the chemotype of every molecule")
    h.add_argument("--out-sdf", default=None, help="write the realigned structures")
    h.set_defaults(func=cmd_hetero)

    ph = sub.add_parser("pharmacophore",
                        help="read a pharmacophore out of the co-fields of a fitted model")
    ph.add_argument("model", help="a model saved with 'build --save'")
    ph.add_argument("--level", type=float, default=0.5, metavar="F",
                    help="a feature is a region where the co-field exceeds this fraction of its "
                         "largest value; larger means tighter and fewer features")
    ph.add_argument("--max-features", type=int, default=12, metavar="N",
                    help="how many favourable features to keep, strongest first (exclusion "
                         "volumes are counted separately)")
    ph.add_argument("--min-radius", type=float, default=0.6, metavar="R",
                    help="ignore lobes smaller than this tolerance radius")
    ph.add_argument("--query", default=None, metavar="FILE",
                    help="write the features as a pharmacophore query a screening program can "
                         "read: .json for a Pharmit session, .pml for the LigandScout-style XML")
    ph.add_argument("--enable-top", type=int, default=4, metavar="N",
                    help="with --query: how many features to switch on in the written query. A "
                         "query is a conjunction, so a dozen at once matches nothing; the rest "
                         "are written disabled, to be switched on in the other program")
    ph.add_argument("--min-z", type=float, default=0.0, metavar="Z",
                    help="mask the co-field where it lies less than Z standard deviations "
                         "from zero before reading features off it, so that a lobe the noise in "
                         "the activities could have produced never becomes a feature (try 2)")
    ph.add_argument("--sigma", type=float, default=None, metavar="S",
                    help="with --min-z: the noise level of the activities (default: the "
                         "model's own out-of-fold RMSE)")
    ph.add_argument("--fields", default=None,
                    help="restrict to these field types (default: every enabled field)")
    ph.add_argument("--spacing", type=float, default=0.6)
    ph.add_argument("--margin", type=float, default=3.0)
    ph.add_argument("--structure", default=None,
                    help="a protein structure; its atoms inside the box become exclusion volumes "
                         "of the harder kind, the ones a ligand-only model cannot know")
    ph.add_argument("--pocket-spheres", type=int, default=30, metavar="N")
    ph.add_argument("--out", default=None, help="write the features as CSV")
    ph.add_argument("--pdb", default=None, help="write the features as pseudo-atoms in PDB")
    ph.set_defaults(func=cmd_pharmacophore)

    df = sub.add_parser("difference",
                        help="what one molecule's fields have that another's do not")
    df.add_argument("dataset")
    df.add_argument("--reference", required=True, metavar="NAME",
                    help="the molecule to be imitated")
    df.add_argument("--candidate", default=None, metavar="NAME",
                    help="the molecule to compare with it; without this the whole file is "
                         "ranked by how closely its fields match the reference")
    df.add_argument("--activity", default=None)
    df.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    df.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    df.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"])
    df.add_argument("--alpha", type=float, default=0.5)
    df.add_argument("--level", type=float, default=0.5,
                    help="contour bounding a lobe of the difference map, as a fraction of its "
                         "largest value")
    df.add_argument("--spacing", type=float, default=0.5)
    df.add_argument("--margin", type=float, default=3.0)
    df.add_argument("--top", type=int, default=10)
    df.add_argument("--tversky", default=None, metavar="ALPHA,BETA",
                    help="also report Tversky's index with these weights, and rank by it: "
                         "ALPHA penalises the candidate for what the reference has and it lacks, "
                         "BETA for what it adds.  1,1 is Tanimoto, 0.5,0.5 Dice, and 0,1 asks "
                         "how much of the candidate the reference accounts for, which is the "
                         "setting for a library of molecules smaller than the reference")
    df.add_argument("--out", default=None, help="write the per-field table as CSV")
    df.add_argument("--cube", default=None, metavar="PREFIX",
                    help="write the difference map of every field as a Gaussian cube")
    df.set_defaults(func=cmd_difference)

    tp = sub.add_parser("topomer",
                        help="model a series by its substituents, each posed by rule "
                             "(topomer CMF, after Cramer's topomer CoMFA)")
    tp.add_argument("dataset")
    tp.add_argument("--activity", default=None)
    tp.add_argument("--activity-file", default=None)
    tp.add_argument("--core", default=None, metavar="SMILES",
                    help="the scaffold to cut the substituents from; without it the maximum "
                         "common substructure of the series is used")
    tp.add_argument("--core-smarts", default=None, metavar="SMARTS")
    tp.add_argument("--core-mode", default="framework", choices=["framework", "mcs"],
                    help="how to find the core when none is given: 'framework' (the default) "
                         "takes the Bemis-Murcko framework of the largest chemotype, which is "
                         "the scaffold of one series; 'mcs' takes the maximum common "
                         "substructure of everything, which suits a congeneric set and fails on "
                         "a mixture of chemotypes - on GPB it is CCO and cuts nothing off")
    tp.add_argument("--torsion", type=float, default=180.0,
                    help="the angle every rotatable torsion is set to (Cramer's anti rule)")
    tp.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    tp.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    tp.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"])
    tp.add_argument("--alphas", default="0.3,0.5,1.0")
    tp.add_argument("--lams", default="1e-2,0.1,1")
    tp.add_argument("--folds", type=int, default=10)
    tp.add_argument("--raw-kernels", action="store_true")
    tp.add_argument("--seed", type=int, default=0xC0FFEE)
    tp.set_defaults(func=cmd_topomer)

    k = sub.add_parser("complement", help="field complementarity with a protein pocket")
    k.add_argument("dataset")
    k.add_argument("--structure", default=None,
                   help="PDB or mmCIF file of the protein; by default the pocket stored beside "
                        "the data set is used, or the entry it names is fetched")
    k.add_argument("--model", default=None,
                   help="saved model whose co-fields are compared with what the pocket offers")
    k.add_argument("--activity", default=None)
    k.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    k.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    k.add_argument("--alpha", type=float, default=0.5)
    k.add_argument("--spacing", type=float, default=0.6, metavar="A",
                   help="grid spacing for the co-field comparison")
    k.add_argument("--statistic", default="sign", choices=["sign", "cosine", "pearson"],
                   help="how a co-field is compared with the pocket (default: sign agreement)")
    k.add_argument("--place-in-cavity", action="store_true",
                   help="put every molecule in the cavity before scoring: centroid on the "
                        "centre of the ring of units, longest axis along the channel, then the "
                        "local rigid-body refinement. For a macrocyclic host read from a "
                        "molecule file, whose guests are not already in the site (plan item SC3)")
    k.add_argument("--place-restarts", type=int, default=2, metavar="N",
                   help="perturbed restarts of that refinement (default 2)")
    k.add_argument("--no-surface", action="store_true",
                   help="skip the surface scores, which are the slow part")
    k.add_argument("--top", type=int, default=15, help="molecules printed")
    k.add_argument("--residues", action="store_true",
                   help="resolve every score by receptor residue: the interaction profile of "
                        "each molecule, the pattern conserved across the series, and the "
                        "similarity of each molecule to that pattern")
    k.add_argument("--reference", default=None, metavar="NAME",
                   help="with --residues, compare every profile with this molecule's instead "
                        "of with the consensus of the series")
    k.add_argument("--residue-threshold", type=float, default=0.02, metavar="X",
                   help="a term above this counts as an interaction when a profile is reduced "
                        "to bits for the consensus and the Tanimoto comparison")
    k.add_argument("--out", default=None, help="CSV with every score")
    k.add_argument("--profile-out", default=None, metavar="FILE",
                   help="CSV of the interaction profiles: one row per molecule and residue")
    k.set_defaults(func=cmd_complement)

    al = sub.add_parser("align", help="put a set of molecules in one frame, by substructure, "
                                      "by field similarity, by prediction confidence, in a "
                                      "pocket or on a surface")
    al.add_argument("dataset")
    al.add_argument("--by", default="mcs", choices=list(ALIGN_WAYS),
                    help="mcs: superimpose on the maximum common substructure with a reference "
                         "molecule. field: maximise the CMF field similarity to a reference. "
                         "variance: minimise the posterior variance of the prediction, which "
                         "needs a model. pocket: the confidence criterion with a complementarity "
                         "term, which needs a model and a structure. plane: pose every molecule "
                         "on a surface z = 0 by rule (--pose), with no reference needed. cavity: put "
                         "every host in the frame of its own macrocycle (origin at the "
                         "centroid of the O, N and S atoms of the ring, z along their unique "
                         "axis), with no reference needed")
    al.add_argument("--pose", default="flat", choices=["flat", "flat-up", "upright", "auto"],
                    help="with --by plane: flat (the flattest face down, lowest heavy atom at "
                         "--height), flat-up (the other face down), upright (the most basic "
                         "nitrogen down at --anchor-height), "
                         "or auto (flat on either face or upright, whichever is most similar in "
                         "field to the reference, whose input pose is kept)")
    al.add_argument("--height", type=float, default=2.2, metavar="A",
                    help="with --by plane: height of the lowest heavy atom in a flat pose (2.2)")
    al.add_argument("--anchor-height", type=float, default=2.0, metavar="A",
                    help="with --by plane: height of the anchor atom in an upright pose (2.0)")
    al.add_argument("--refine", default=None, choices=["plane", "plane+tilt"],
                    help="with --by plane: refine each pose on the field similarity to the "
                         "reference, moving it in the plane and about the normal only, or also "
                         "tilting and lifting it")
    al.add_argument("--out", default=None, metavar="SDF",
                    help="where to write the aligned structures; without it nothing is kept")
    al.add_argument("--model", default=None, metavar="FILE",
                    help="a saved model: its field set is used, and --by variance and pocket "
                         "align by what it predicts")
    al.add_argument("--reference", default=None, metavar="INDEX|NAME",
                    help="the molecule the others are aligned onto (default: the first of the "
                         "most active quarter, or the first molecule)")
    al.add_argument("--pocket", default=None, metavar="STRUCTURE",
                    help="a PDB or mmCIF file, for --by pocket")
    al.add_argument("--pocket-weight", type=float, default=1.0, metavar="W")
    al.add_argument("--max-rmsd", type=float, default=2.0, metavar="A",
                    help="how far a molecule may move from its input pose; <=0 for no limit")
    al.add_argument("--restarts", type=int, default=2)
    al.add_argument("--any-orientation", action="store_true",
                    help="with --by variance or pocket: let every restart try a completely "
                         "different orientation, instead of turning the input pose by at most "
                         "about 63 degrees. This is for molecules whose orientation is not known, "
                         "for example structures built from SMILES; it needs more restarts than "
                         "the default 2, and it needs --max-rmsd 0, because a reorientation is a "
                         "large displacement. On the pose benchmark, with 20 restarts and no "
                         "limit, it is the difference between a median 1.35 A from the crystal "
                         "pose and 0.11 A")
    al.add_argument("--flexible", action="store_true",
                    help="with --by variance, also turn the rotatable bonds")
    al.add_argument("--conformers", type=int, default=5, metavar="N",
                    help="with --flexible, how many conformations to start from")
    al.add_argument("--field-refine", action="store_true",
                    help="with --by mcs, refine the substructure fit on the field similarity")
    al.add_argument("--fields", default=None,
                    help="field set to measure with when no model is given (default: the five)")
    al.add_argument("--alpha", type=float, default=0.5)
    al.add_argument("--activity", default=None)
    al.add_argument("--activity-file", default=None)
    al.add_argument("--judge", action="store_true",
                    help="also report the mean field similarity within the set afterwards")
    al.add_argument("--seed", type=int, default=0)
    al.set_defaults(func=cmd_align)

    cf = sub.add_parser("cofield", help="the co-fields of a saved model on a grid, as cube files "
                                       "and as numbers, without the application")
    cf.add_argument("model", help="a model file written by build --save")
    cf.add_argument("--out-prefix", default=None, metavar="PREFIX",
                    help="write <prefix>_<kind>_<field>.cube for every field")
    cf.add_argument("--csv", default=None, metavar="FILE",
                    help="write the peak of every field as a table")
    cf.add_argument("--cell", default=None, metavar="STRUCTURE",
                    help="for a model on the periodic overlap kernel, which is a series on one "
                         "lattice (CMFModel(..., pbc_overlap=True) in the library; this command "
                         "line cannot fit one yet): write the co-field over one cell of this "
                         "structure (CIF, POSCAR, extended XYZ, ASE JSON) instead of a box "
                         "around the training atoms. The cube's axes are the lattice vectors, so "
                         "the file is the periodic field itself and tiles to as much of the "
                         "crystal as a viewer is asked for")
    cf.add_argument("--kind", default="cofield",
                    choices=["cofield", "molecule", "overlap", "local", "spread", "pair",
                             "curvature", "modes"],
                    help="cofield: the model's own map. molecule: one molecule's field in the "
                         "model's frame. overlap: that molecule's field weighted by the co-field, "
                         "which is where it agrees with the model. local: the co-field of the "
                         "linear model tangent to this one at --molecule, which is the co-field "
                         "a model with a nonlinear kernel layer has at that molecule. spread: "
                         "the standard deviation of those over the training molecules, a map of "
                         "where the model is not additive, with their mean written beside it; "
                         "for the spread kind the peak column is the spread's and signed_peak "
                         "the mean map's largest absolute value. pair: the pair-interaction "
                         "field of --molecule, the second derivative of its prediction with "
                         "respect to a probe fixed on atom --probe-atom and a probe at every "
                         "grid point. curvature: the second derivative along one probe at every "
                         "point. modes: the atom interaction matrix of --molecule and its "
                         "leading eigenmodes, printed (and written with --csv); no cube")
    cf.add_argument("--probe-atom", type=int, default=None, metavar="K",
                    help="for --kind pair: the atom of --molecule (0-based) the fixed probe sits "
                         "on; it carries that atom's weight in the probe field")
    cf.add_argument("--probe-field", default=None, metavar="NAME",
                    help="for --kind pair: the field of the fixed probe (default: the field "
                         "being drawn)")
    cf.add_argument("--modes", type=int, default=3, metavar="K",
                    help="for --kind modes: how many leading modes to print per field")
    cf.add_argument("--molecule", default=None, metavar="FILE",
                    help="a structure file whose first molecule --kind molecule, overlap and "
                         "local use")
    cf.add_argument("--fields", default=None, help="only these fields (default: all of them)")
    cf.add_argument("--spacing", type=float, default=0.5, metavar="A")
    cf.add_argument("--margin", type=float, default=3.0, metavar="A")
    cf.add_argument("--z", type=float, default=2.0, metavar="Z",
                    help="zero the co-field where it lies closer than this many standard "
                         "deviations to zero; 0 draws the unmasked map")
    cf.add_argument("--endpoint", default="primary",
                    choices=["primary", "second", "selectivity"],
                    help="for a model built with --second-endpoint: whose co-field to draw. "
                         "'selectivity' is the difference of the two, which is the map of what "
                         "separates them (plan item SC1)")
    cf.set_defaults(func=cmd_cofield)

    lr = sub.add_parser("lowrank",
                        help="fit in the space of a few hundred landmarks instead of the "
                             "molecules, for a set too large for the exact kernel (item B6)")
    lr.add_argument("dataset")
    lr.add_argument("--activity", default=None, metavar="PROP")
    lr.add_argument("--landmarks", default="grid:2.0", metavar="KIND:SIZE",
                    help="grid:SPACING for a grid of Gaussian centres that many angstroms "
                         "apart, atoms:SPACING for one on every atom of up to 200 molecules "
                         "thinned to that spacing, molecules:N for N of the molecules "
                         "themselves, fourier:N for random Fourier features with N Sobol "
                         "frequencies per field, or lattice:TOL for Fourier features on a "
                         "lattice of frequencies cut at the tolerance TOL. A grid spans the field only while its spacing is not "
                         "much larger than the field's own width, so a narrow field wants the "
                         "atoms or the molecules (default grid:2.0)")
    lr.add_argument("--alpha", type=float, default=0.5,
                    help="the attenuation; one value, since the point of this path is a large "
                         "set and not a grid search (default 0.5)")
    lr.add_argument("--lams", default=None, metavar="L1,L2",
                    help="the ridges to try (default 0.001,0.01,0.1,1)")
    lr.add_argument("--select", default="evidence", choices=["evidence", "cv"],
                    help="how the ridge is chosen (default evidence, which costs no folds)")
    lr.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    lr.add_argument("--charges", default="gasteiger")
    lr.add_argument("--param", default="default")
    lr.add_argument("--folds", type=int, default=10)
    lr.add_argument("--seed", type=int, default=0)
    lr.add_argument("--block", type=int, default=256, metavar="N",
                    help="molecules per block when the features are built; the memory of a fit "
                         "does not depend on it (default 256)")
    lr.add_argument("--csv", default=None, metavar="FILE")
    lr.add_argument("--features", default=None, metavar="FILE",
                    help="write the feature row of every molecule, whose inner products are "
                         "the kernel: the fields as a vector for any method that takes vectors "
                         "(plan item ND1). A .csv file gets one row per molecule; any other "
                         "name gets a NumPy .npz file with names, source, measured, features")
    lr.add_argument("--train", default=None, metavar="WHAT",
                    help="train settings of the fields by gradient before the fit (plan item "
                         "ND2; needs PyTorch and --landmarks molecules:N): widths (the "
                         "attenuation of every field), weights (the mixing weight of every "
                         "field) or widths,weights. The ridge is trained with them. --alpha "
                         "is the start")
    lr.add_argument("--train-steps", type=int, default=30, metavar="N",
                    help="with --train: the largest number of iterations (default 30)")
    lr.add_argument("--train-holdout", type=float, default=0.15, metavar="SHARE",
                    help="with --train: the share of the molecules held out for early "
                         "stopping; the settings with the lowest error on them are kept, and "
                         "the model is then fitted on all molecules. 0 keeps the settings "
                         "with the lowest error inside the training part (default 0.15)")
    lr.add_argument("--cofield", default=None, metavar="PREFIX",
                    help="write the co-field of every field of the fitted model as a Gaussian "
                         "cube file PREFIX_<field>.cube")
    lr.add_argument("--features-for", default=None, metavar="FILE",
                    help="with --features or --atom-cofield: also write the rows of the "
                         "molecules of this file, which must be in the frame of the data set; "
                         "they are made with the same landmarks")
    lr.add_argument("--atom-cofield", default=None, metavar="FILE",
                    help="write the co-field of every field at every atom of every molecule, as "
                         "atom features for a network that reads atoms (plan item ND14c). The "
                         "manual calls such a network an atom network: one network with shared "
                         "weights reads the numbers of every atom, its outputs are summed over "
                         "the atoms, and a second network maps the sums to the activity; it "
                         "sees no bonds (cmfqsar.device.train_device trains one, with PyTorch). "
                         "A molecule of the data set reads a model fitted without its fold "
                         "(--folds), so that its values do not hold its own activity. A .csv "
                         "file gets one row per atom; any other name gets a NumPy .npz file "
                         "with names, source, counts, fields, xyz, values")
    lr.set_defaults(func=cmd_lowrank)

    bi = sub.add_parser("isosteres",
                        help="which groups are interchangeable at a position, by the co-field "
                             "(plan item MC1)")
    bi.add_argument("model", help="a model file written by build --save")
    bi.add_argument("--molecules", required=True, metavar="FILE",
                    help="the molecules the groups are taken from, in the model's own frame")
    bi.add_argument("--activity", default=None, metavar="PROP",
                    help="the activity property, only used to read the file")
    bi.add_argument("--core", default=None, metavar="SMILES",
                    help="the position to tabulate, as the core SMILES with its attachment "
                         "point; the default is the core carrying the most different groups")
    bi.add_argument("--least", type=int, default=3, metavar="N",
                    help="a core needs this many different groups to be chosen (default 3)")
    bi.add_argument("--max-group", type=int, default=12, metavar="N",
                    help="a piece larger than this many heavy atoms is not a group (default 12)")
    bi.add_argument("--level", type=float, default=0.9,
                    help="the confidence level of the conformal half width (default 0.9)")
    bi.add_argument("--within", type=float, default=None, metavar="LOG",
                    help="call two groups interchangeable when the predicted change is at most "
                         "this; the default is twice the conformal half width, which is what "
                         "the model cannot tell apart")
    bi.add_argument("--show", type=int, default=6, metavar="N",
                    help="how many of the nearest partners to print per group (default 6)")
    bi.add_argument("--groups", type=int, default=12, metavar="N",
                    help="how many groups to print; the table written by --csv holds them all "
                         "(default 12)")
    bi.add_argument("--csv", default=None, metavar="FILE",
                    help="write the whole square table, one row per ordered pair")
    bi.set_defaults(func=cmd_isosteres)

    rs = sub.add_parser("restriction",
                        help="score a ring closure: how much of the field that matters stops "
                             "moving (plan item MC9)")
    rs.add_argument("model", help="a model file written by build --save; its co-field is the "
                                  "weight that says which field matters")
    rs.add_argument("--molecules", required=True, metavar="FILE",
                    help="the molecules to look for pairs in, in the model's own frame. A pair "
                         "is a flexible molecule and an analogue with one ring more, nearly the "
                         "same atoms and most of the structure in common")
    rs.add_argument("--activity", default=None, metavar="PROP",
                    help="the property holding the potency; without it the pairs are scored but "
                         "nothing is correlated")
    rs.add_argument("--conformers", type=int, default=3, metavar="N",
                    help="conformations per molecule; both members of a pair get the same "
                         "number, since the comparison is between two ensembles (default 3)")
    rs.add_argument("--floor", type=float, default=1e-2,
                    help="drop the atom pairs of the variance field below this weight "
                         "(default 0.01)")
    rs.add_argument("--spacing", type=float, default=1.0, metavar="A")
    rs.add_argument("--margin", type=float, default=3.0, metavar="A")
    rs.add_argument("--seed", type=int, default=1)
    rs.add_argument("--csv", default=None, metavar="FILE",
                    help="write one row per pair")
    rs.set_defaults(func=cmd_restriction)

    at = sub.add_parser("atoms", help="a target that belongs to the atoms: what a file carries "
                                      "and how it would be split")
    at.add_argument("dataset")
    at.add_argument("--target", default=None,
                    help="the per-atom target: a property on the atoms, or a molecule property "
                         "holding one field per atom with a blank where the atom was not "
                         "measured")
    at.add_argument("--list", action="store_true",
                    help="what per-atom properties the file carries, and on how many molecules")
    at.add_argument("--folds", type=int, default=10,
                    help="folds to describe; they hold out whole molecules (default 10)")
    at.add_argument("--seed", type=int, default=0)
    at.add_argument("--top", type=int, default=5, help="molecules listed (default 5)")
    at.add_argument("--activity", default=None, help="the molecule-level activity, if any")
    at.add_argument("--out", default=None, metavar="FILE",
                    help="write an SDF carrying the target on its atoms")
    at.set_defaults(func=cmd_atoms)

    lo = sub.add_parser("local", help="a model over atoms: the field around an atom against a "
                                      "count around it")
    lo.add_argument("dataset")
    lo.add_argument("--target", required=True,
                    help="the per-atom target, as 'cmf atoms --list' reports it")
    lo.add_argument("--rho", nargs="*", type=float, default=None, metavar="RHO",
                    help="envelope width parameters to try, in A^-2; the envelope falls to 1/e "
                         "at 1/sqrt(rho), so a larger value looks less far (default 0.5)")
    lo.add_argument("--reference", action="store_true",
                    help="also fit the atom-centred count model on the same folds and bootstrap "
                         "the difference over molecules")
    lo.add_argument("--align", action="store_true",
                    help="pose every environment by a rule and use the overlap kernel instead of "
                         "the rotation-invariant one (plan item LP3); this is what makes a "
                         "co-field around the atom possible")
    lo.add_argument("--site", default="ring", choices=["ring", "any"],
                    help="which rule poses the environment: 'ring' is an aromatic carbon of a "
                         "six-membered ring, with the bond leaving the ring on +x, and leaves out "
                         "every atom it does not fit; 'any' uses the centre's first shell "
                         "whatever it is (default ring)")
    lo.add_argument("--cofield", default=None, metavar="FILE.cube",
                    help="with --align: write the co-field around the centre as a cube file, in "
                         "the frame of the pose")
    lo.add_argument("--cofield-field", default="electrostatic", metavar="NAME",
                    help="which field's co-field to write (default electrostatic)")
    lo.add_argument("--folds", type=int, default=10,
                    help="folds; they hold out whole molecules (default 10)")
    lo.add_argument("--seed", type=int, default=0)
    lo.add_argument("--bootstrap", type=int, default=2000,
                    help="bootstrap samples for the interval (default 2000)")
    lo.add_argument("--primal", action="store_true",
                   help="solve in the space of the 255 features instead of the space of the "
                        "samples: the same model, but memory that grows with the samples rather "
                        "than with their square (needed above about ten thousand atoms)")
    lo.add_argument("--triangles", action="store_true",
                    help="resolve every neighbour pair over its two distances from the centre "
                         "as well as the distance between them (the three-distance "
                         "autocorrelation of cmfqsar.triangles). It carries the angle at "
                         "the centre, which the two-point descriptor does not, and its "
                         "channels are the fields")
    lo.add_argument("--r-max", type=float, default=4.0, metavar="R",
                    help="with --triangles: how far from the centre the radial grid reaches, "
                         "in A, which is the cutoff of the descriptor (default 4)")
    lo.add_argument("--grid-step", type=float, default=0.5, metavar="S",
                    help="with --triangles: spacing of the radial and the distance grid, in "
                         "A (default 0.5)")
    lo.add_argument("--grid-sigma", type=float, default=0.35, metavar="W",
                    help="with --triangles: width of the Gaussian window on every grid "
                         "point, in A (default 0.35)")
    lo.add_argument("--scaling", default="field", choices=["field", "pair", "none"],
                    help="with --triangles: how the channel blocks are scaled before the "
                         "kernel: per field, per pair of fields as the two-point kernel "
                         "does, or not at all (default field)")
    lo.add_argument("--power", type=int, default=1, metavar="P",
                    help="with --triangles: raise the cosine-normalised kernel to this "
                         "integer power, which sharpens it (the exponent SOAP calls zeta); "
                         "not with --primal (default 1)")
    lo.add_argument("--rank", action="store_true",
                   help="for a target that is one on the atom and zero elsewhere, also report "
                        "the share of molecules whose true atom is among the first and the "
                        "first two the model ranks")
    lo.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd",
                    help="the fields the environment is built from; prop:NAME takes a per-atom "
                         "property of the file, a quantum charge or a Fukui index")
    lo.add_argument("--conformers", type=int, default=1, metavar="N",
                    help="average the environment over N conformations of each molecule instead "
                         "of using the one in the file (plan item LP4). On the sets measured in "
                         "benchmarks/run_local.py this costs accuracy rather than gaining it")
    lo.add_argument("--conformer-weighting", default="uniform",
                    choices=["uniform", "boltzmann"],
                    help="how the conformations are weighed: equally, or by the force field's "
                         "energies at about room temperature")
    lo.add_argument("--cif", action="store_true",
                    help="add one continuous indicator field per atom type. With --align this is "
                         "what lets a co-field say what an atom of a given type at a given place "
                         "does, which a charge cannot: a donor and an acceptor carry opposite "
                         "charges and move a shift the same way (plan item LP3)")
    lo.add_argument("--cif-min", type=int, default=10, metavar="N",
                    help="an indicator field is made for a type carried by at least N molecules")
    lo.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    lo.add_argument("--param", default="rdkit", choices=["rdkit", "tripos", "tripos-legacy"])
    lo.add_argument("--activity", default=None, help="the molecule-level activity, if any")
    lo.add_argument("--out", default=None, metavar="FILE",
                    help="write an SDF carrying the measured and the predicted value on the "
                         "atoms they belong to")
    lo.set_defaults(func=cmd_local)

    ho = sub.add_parser("hops", help="a model over migration paths of a mobile ion in crystals: "
                                     "the field around a hop against a count around it")
    ho.add_argument("structures", nargs="+",
                    help="structure files ASE reads (CIF, POSCAR, extended XYZ) or VASP run "
                         "directories (CONTCAR with ACF.dat and OUTCAR); a CIF with partial "
                         "occupancies is read with them, and every site the mobile ion can hold "
                         "is a site a hop can start from (plan item M2)")
    ho.add_argument("--mobile", default="Li", help="the mobile species (default Li)")
    ho.add_argument("--min-hop", type=float, default=1.5, help="shortest hop, A (default 1.5)")
    ho.add_argument("--max-hop", type=float, default=4.5, help="longest hop, A (default 4.5)")
    ho.add_argument("--list", action="store_true",
                    help="print the symmetry-distinct hops with their bottlenecks and stop")
    ho.add_argument("--bvse", action="store_true",
                    help="label the distinct hops with the bond-valence site-energy barrier "
                         "(needs the bvlain package)")
    ho.add_argument("--bvse-resolution", type=float, default=0.25,
                    help="grid spacing of the bond-valence landscape, A (default 0.25)")
    ho.add_argument("--labels", default=None, metavar="FILE.csv",
                    help="barriers from a table with the columns structure, a, b, "
                         "[offset_x, offset_y, offset_z], barrier[, barrier_reverse]")
    ho.add_argument("--rho", nargs="*", type=float, default=None, metavar="RHO",
                    help="envelope width parameters to try, in A^-2 (default 0.1, which falls "
                         "to 1/e at 3.2 A from the midpoint)")
    ho.add_argument("--r-max", type=float, default=None,
                    help="leave out every atom further than this from the midpoint, A")
    ho.add_argument("--fields", default="electrostatic,steric,prop:electronegativity",
                    help="the physico-chemical fields; prop:NAME takes a per-atom array of the "
                         "structure (Bader charges, magnetic moments)")
    ho.add_argument("--no-cif", action="store_true",
                    help="no indicator field per element (one per element is the default)")
    ho.add_argument("--charges", default="oxidation",
                    choices=["oxidation", "file", "electronegativity", "dft"],
                    help="where the electrostatic weights come from: an oxidation-state guess, "
                         "the structure's own arrays (Bader charges from a VASP run), the "
                         "electronegativity proxy, or 'dft', which prefers the arrays and falls "
                         "back to the guess")
    ho.add_argument("--invariant", action="store_true",
                    help="also fit the rotation-invariant local kernel, which needs no frame")
    ho.add_argument("--reference", action="store_true",
                    help="also fit the count model about the midpoint and bootstrap the "
                         "difference over structures")
    ho.add_argument("--profile", action="store_true",
                    help="print the co-field of the best model along and around the hop")
    ho.add_argument("--percolate", action="store_true",
                    help="percolation thresholds of every structure from the bond-valence "
                         "saddles and from the predicted barriers")
    ho.add_argument("--folds", type=int, default=10,
                    help="folds; they hold out whole structures (default 10)")
    ho.add_argument("--jobs", type=int, default=1,
                    help="processes for the rotation-averaged kernel (default 1)")
    ho.add_argument("--seed", type=int, default=0)
    ho.add_argument("--bootstrap", type=int, default=2000)
    ho.add_argument("--out", default=None, metavar="FILE.csv",
                    help="write every hop with its labels and out-of-fold prediction")
    ho.set_defaults(func=cmd_hops)

    bm = sub.add_parser("benchmark", help="run, list or check the benchmarks of the checkout")
    bm.add_argument("name", nargs="*", help="which benchmarks to run (default: all of them)")
    bm.add_argument("--list", action="store_true", help="what there is and what it needs")
    bm.add_argument("--check", action="store_true",
                    help="do the tables and the documents match the stored results?")
    bm.add_argument("--tables", action="store_true", help="rebuild every table from its results")
    bm.add_argument("--manifest", action="store_true",
                    help="record the hashes of the data and result files")
    bm.add_argument("--readme", action="store_true",
                    help="rebuild every table and refresh the passages spliced into the "
                         "documents, the README among them: the same as --tables")
    bm.add_argument("--data-root", default=None, metavar="DIR",
                    help="where the data a benchmark needs but the repository does not ship is")
    bm.add_argument("--cif-root", default=None, metavar="DIR",
                    help="where the data of the 2015 CIF paper is")
    bm.add_argument("--orca", action="store_true", help="also run the benchmarks that need ORCA")
    bm.add_argument("--fresh", action="store_true",
                    help="measure the named benchmarks again instead of keeping the result "
                         "files that are already there")
    bm.add_argument("--no-rebuild", dest="rebuild", action="store_false",
                    help="leave the tables and the manifest as they are, so that a --check "
                         "afterwards compares them with what the new results give")
    bm.add_argument("--reproduce", default=None, metavar="GROUP",
                    help="measure one group of the reproduction run again and leave the "
                         "comparison to a --check afterwards (see docs/release_checklist.md)")
    bm.add_argument("--against-commit", action="store_true",
                    help="with --check: compare every table with the one the repository "
                         "carries instead of with the file on disk, which is what a "
                         "reproduction run asks, since a script rewrites its own table "
                         "while it measures")
    bm.set_defaults(func=cmd_benchmark)

    sc = sub.add_parser("screen", help="score a library against a saved model, reading it in "
                                       "blocks so that its size does not matter")
    sc.add_argument("model", help="a model file written by build --save")
    sc.add_argument("library", help="the molecules to score: an SD file, read as a stream, or a "
                                    "SMILES file, whose molecules are embedded as they are read")
    sc.add_argument("--out", default=None, metavar="FILE",
                    help="CSV of name, score, prediction and standard deviation, written as the "
                         "run goes, so an interrupted run keeps what it had scored")
    sc.add_argument("--chunk", type=int, default=SCREEN_CHUNK, metavar="N",
                    help=f"molecules per block (default {SCREEN_CHUNK}); the peak memory is one "
                         f"block of fields and one N x n_train kernel")
    sc.add_argument("--top", type=int, default=25, metavar="N",
                    help="how many of the best molecules to print and keep in memory")
    sc.add_argument("--beta", type=float, default=0.0, metavar="B",
                    help="rank by the lower confidence bound mean - B * sd instead of by the "
                         "prediction; 1.0 is the conventional starting point and is what keeps a "
                         "molecule the model knows nothing about out of the top of the list")
    sc.add_argument("--smaller-is-better", action="store_true",
                    help="the endpoint improves as it falls, so the bound is mean + B * sd")
    sc.add_argument("--pose", action="store_true",
                    help="place every molecule in the training set's frame first, by maximising "
                         "its field similarity to the training molecules; about half a second per "
                         "molecule, and optimistic, since a real library has to choose a pose "
                         "without knowing the actives")
    sc.add_argument("--pose-restarts", type=int, default=4, metavar="N")
    sc.add_argument("--pose-conformers", type=int, default=0, metavar="N",
                    help="generate N conformations of each molecule and pose every one, keeping "
                         "the best (the conformation in the file is always among them)")
    sc.add_argument("--cutoff", default=None, metavar="AUTO|R",
                    help="drop atom pairs further apart than R angstroms, or let 'auto' decide "
                         "per field whether a neighbour list is faster. The kernel is then an "
                         "approximation whose dropped pairs were each below 1e-6 of a peak "
                         "overlap; without this the sum is exact")
    sc.add_argument("--engine", default="auto", choices=["numpy", "numba", "auto"],
                    help="which atom-pair sum to use: 'numpy' (the reference, single-threaded), "
                         "'numba' (a compiled threaded loop, six to ten times faster on a "
                         "many-core machine, differing by about 4e-15), or 'auto', the default "
                         "here, which uses the compiled one where Numba is installed")
    sc.add_argument("--allow-mismatch", action="store_true",
                    help="score molecules the model's contract would reject")
    sc.set_defaults(func=cmd_screen)

    rp = sub.add_parser("report", help="one HTML file describing a saved model, for a colleague "
                                       "who will never start the application")
    rp.add_argument("model", help="a model file written by build --save")
    rp.add_argument("--out", default=None, metavar="FILE",
                    help="where to write it (default: the model's name with .html)")
    rp.add_argument("--title", default=None, help="the heading of the report")
    rp.add_argument("--spacing", type=float, default=0.6, metavar="A",
                    help="grid spacing for the co-field projections and the pharmacophore")
    rp.add_argument("--margin", type=float, default=3.0, metavar="A",
                    help="margin around the training molecules for the same grid")
    rp.add_argument("--level", type=float, default=0.5, metavar="F",
                    help="fraction of a co-field's peak that bounds a pharmacophore feature")
    rp.add_argument("--max-features", type=int, default=12)
    rp.add_argument("--cofield-z", type=float, default=2.0, metavar="Z",
                    help="draw only the part of each co-field that lies this far from zero "
                         "once the noise in the activities is propagated through the fit, and "
                         "read the pharmacophore from what is left; 0 draws everything")
    rp.add_argument("--top-atoms", type=int, default=8,
                    help="atom contributions listed for each of the two extreme molecules")
    rp.add_argument("--no-cofields", action="store_true",
                    help="leave out the co-field pictures, which are the slow part")
    rp.add_argument("--no-pharmacophore", action="store_true")
    rp.add_argument("--open", action="store_true", help="open it in the default browser")
    rp.set_defaults(func=cmd_report)

    sg = sub.add_parser("suggest", help="which posed candidate to make next (active learning)")
    sg.add_argument("model", help="a model saved with 'build --save'")
    sg.add_argument("dataset", help="posed candidates, in the training set's own frame")
    sg.add_argument("--acquire", default="ei",
                    choices=["ei", "ucb", "greedy", "variance", "maxmin", "random"],
                    help="ei: expected improvement over the best made so far (the usual choice "
                         "for finding actives); ucb: prediction plus beta standard deviations; "
                         "greedy: the prediction alone; variance: what most improves the model; "
                         "maxmin: furthest in field space from everything made, no model needed; "
                         "random: the baseline")
    sg.add_argument("--top", type=int, default=10, help="how many to print")
    sg.add_argument("--beta", type=float, default=1.0, metavar="B",
                    help="with --acquire ucb: how many standard deviations of optimism")
    sg.add_argument("--xi", type=float, default=0.0, metavar="X",
                    help="with --acquire ei: how much a candidate must exceed the best made by "
                         "before the improvement counts")
    sg.add_argument("--batch-rule", default="cosine", choices=["cosine", "covariance"],
                    help="how a batch of more than one is chosen (plan item MC2). cosine: the "
                         "best scores in order, skipping what looks too similar. covariance: "
                         "the score recomputed after every pick from the posterior covariance, "
                         "which needs no similarity threshold")
    sg.add_argument("--max-similarity", type=float, default=0.98, metavar="C",
                    help="a candidate more similar than this to one already picked is skipped, "
                         "so that a batch is not one molecule several times")
    sg.add_argument("--activity", default=None)
    sg.add_argument("--allow-mismatch", action="store_true")
    sg.add_argument("--seed", type=int, default=0)
    sg.add_argument("--out", default=None, metavar="FILE", help="CSV of the ranked candidates")
    sg.set_defaults(func=cmd_suggest)

    dg = sub.add_parser("design",
                        help="what to put at a position of a parent compound, ranked by the "
                             "model (co-field-guided design)")
    dg.add_argument("dataset", help="the series, with activities")
    dg.add_argument("--parent", default=None,
                    help="the compound to modify (default: the most active)")
    dg.add_argument("--position", type=int, default=None, metavar="LABEL",
                    help="which attachment point to vary (default: the one the series varies "
                         "most); the numbers are core atom indices and are printed above")
    dg.add_argument("--fragments", default="both",
                    help="'common' (a built-in list of medicinal-chemistry substituents), "
                         "'series' (the groups this series already uses at that position), "
                         "'both' (the default), or a file of one SMILES per line")
    dg.add_argument("--acquire", default="ei",
                    choices=["ei", "ucb", "greedy", "variance", "random"],
                    help="how to rank: expected improvement by default (see 'suggest')")
    dg.add_argument("--beta", type=float, default=1.0)
    dg.add_argument("--xi", type=float, default=0.0)
    dg.add_argument("--top", type=int, default=15, help="how many to print")
    dg.add_argument("--fields-for", type=int, default=3, metavar="N",
                    help="print the field-by-field difference from the parent for the top N")
    dg.add_argument("--core", default=None, help="the scaffold as SMILES")
    dg.add_argument("--core-smarts", default=None, help="the scaffold as SMARTS")
    dg.add_argument("--core-mode", default="framework", choices=["framework", "mcs"])
    dg.add_argument("--torsion", type=float, default=180.0,
                    help="the convention angle every rotatable torsion is set to")
    dg.add_argument("--fields", default="electrostatic,steric,hydrophobic,hba,hbd")
    dg.add_argument("--charges", default="gasteiger", choices=["gasteiger", "mmff", "file"])
    dg.add_argument("--param", default="rdkit", choices=["rdkit", "tripos"])
    dg.add_argument("--alphas", default="0.3,0.5,1.0,2.0")
    dg.add_argument("--lams", default="1e-3,1e-2,0.1,1")
    dg.add_argument("--kernel", default="fields", choices=["fields", "autocorrelation"],
                    help="fields: a topomer model, which poses every candidate by the topomer "
                         "rule. autocorrelation: the rotation-invariant kernel, which needs no "
                         "frame, so the series needs no common scaffold and a candidate is built "
                         "as a whole molecule and embedded once (plan item SC7)")
    dg.add_argument("--ac-sigma", type=float, default=0.75, metavar="A",
                    help="with --kernel autocorrelation: the width along the distance axis")
    dg.add_argument("--ac-dmax", type=float, default=12.0, metavar="A",
                    help="with --kernel autocorrelation: the longest distance resolved")
    dg.add_argument("--folds", type=int, default=10)
    dg.add_argument("--activity", default=None)
    dg.add_argument("--activity-file", default=None)
    dg.add_argument("--seed", type=int, default=0)
    dg.add_argument("--out", default=None, metavar="FILE", help="CSV of every candidate")
    dg.set_defaults(func=cmd_design)

    tr = sub.add_parser("transfer",
                        help="compare models by their co-fields: do they ask the same thing of "
                             "the chemistry?")
    tr.add_argument("models", nargs="+", help="two or more model files written by build --save")
    tr.add_argument("--fields", action="store_true",
                    help="with more than two models, print one matrix per field as well")
    tr.add_argument("--out", default=None, metavar="FILE", help="CSV of the matrix")
    tr.set_defaults(func=cmd_transfer)

    mx = sub.add_parser("mixing",
                        help="the posterior over the field weights: which fields this series "
                             "needs, with an interval")
    mx.add_argument("model", help="a model saved with 'build --save'")
    mx.add_argument("--draws", type=int, default=400, help="posterior draws to keep")
    mx.add_argument("--burn", type=int, default=100, help="draws to discard first")
    mx.add_argument("--level", type=float, default=0.9, help="credible level of the intervals")
    mx.add_argument("--seed", type=int, default=0)
    mx.add_argument("--quiet", action="store_true", help="no progress line")
    mx.add_argument("--out", default=None, metavar="FILE", help="CSV of the shares")
    mx.set_defaults(func=cmd_mixing)

    st = sub.add_parser("sites",
                        help="a spatially resolved prediction: one number per atom, site or "
                             "region, as a coarser model reads it")
    st.add_argument("model", help="a model saved with 'build --save' or 'build-crystals --save'")
    st.add_argument("dataset", help="the structures to map: a molecule file, or one structure "
                                    "file or a folder of them for a periodic model")
    st.add_argument("--out", default=None, metavar="FILE",
                    help="CSV of the map: one row per place, with where the place is")
    st.add_argument("--json", default=None, metavar="FILE",
                    help="the same maps as JSON, with every number and position")
    st.add_argument("--structure", default=None, metavar="NAMES",
                    help="map only these structures, by name, separated by commas")
    st.add_argument("--regions", choices=("none", "elements", "shells"), default="none",
                    help="group the places before reporting them: 'elements' collects each "
                         "element, 'shells' collects them by distance from one place "
                         "(--centre). The groups still add up to the prediction")
    st.add_argument("--centre", type=int, default=0, metavar="INDEX",
                    help="with --regions shells, the place the shells are measured from "
                         "(default 0)")
    st.add_argument("--shells", default="2.4,3.5,5.0", metavar="A",
                    help="with --regions shells, the shell edges in angstrom, separated by "
                         "commas (default 2.4,3.5,5.0)")
    st.add_argument("--top", type=int, default=10, metavar="N",
                    help="how many places to print per structure, largest first (default 10)")
    st.add_argument("--no-check", action="store_true",
                    help="do not verify that the places and the fitted constant add up to the "
                         "prediction; the check is exact and costs one prediction")
    st.add_argument("--pbc", default=None, metavar="AXES",
                    help="periodic models only: which lattice directions are periodic, as "
                         "letters ('abc', 'ab', 'a'); without it the files decide")
    st.add_argument("--allow-mismatch", action="store_true",
                    help="map even when the structures were not prepared the way the model's "
                         "training set was")
    st.set_defaults(func=cmd_sites)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
