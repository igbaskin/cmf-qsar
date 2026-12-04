# Development and extension plan for CMF

*Drafted 22 October 2026. The companion of `docs/publication_plan.md`: that document says what gets
written and where it is sent; this one says what gets built, in what order, and what each piece has
to prove before it is allowed to stay. File references point at the code the work starts from.*

## Where the program stands

The repository holds, as of 7 November 2026 (the lists below were written on 22 October and are
kept current; the counts are the ones the repository gives today):

* A library of 113 modules and about 64,900 lines (`cmfqsar/`, counting every line of its
  `.py` files), of which a PySide6 application is 9 modules and 10,100 lines
  (`cmfqsar/gui/`), a command-line tool with thirty-one subcommands (`build`, `build-crystals`, `diagnose`,
  `align`, `predict`, `screen`, `cofield`, `report`, `benchmark`, `unalign`, `map`, `compare`,
  `cluster`, `explain`, `mil`, `hetero`, `pharmacophore`, `difference`, `topomer`,
  `complement`, `suggest`, `design`, `transfer`, `mixing`, `atoms`, `local`, `hops`, `restriction`, `isosteres`, `lowrank`, `kcca`), 2450 tests, a typeset manual and a
  README that doubles as the record of every measurement made so far.
* Closed-form kernels for the five physico-chemical fields, the indicator fields, fields from any
  per-atom property, fitted probe fields, conformational, protonation and tautomer ensembles (mean-map kernels), the
  rotation-invariant autocorrelation kernel and topomer fields; a Gaussian or arc-cosine layer on
  top, and multiple kernel learning for the mixing coefficients.
* Learners: kernel ridge regression, kernel partial least squares, SVR, Gaussian-process regression
  with variances, SVC, a Laplace Gaussian-process classifier, kernel Fisher discriminant analysis
  (the classifier that has a co-field), kernel logistic regression, the Laplacian-regularised ridge
  (the only learner here that fits molecules carrying no activity), five one-class descriptions, and a multi-task model on a shared
  kernel whose selectivity is a difference of co-fields (`cmfqsar/multitask.py`, measured on the
  corrosion series in `benchmarks/results/multitask/`).
* Interpretation: co-fields, contributions, exact Shapley values under nonlinear kernels, field
  differences, pharmacophores read out of a co-field, pocket complementarity, kernel GTM maps.
* Validation: nested cross-validation, leave-one-chemotype-out, y-randomisation, applicability
  domain, bootstrap intervals, posed decoys with the early-recognition metrics.

The measurements already in hand settle several questions, and the plan treats them as settled:

| Question | Verdict | Where |
|---|---|---|
| Does the kernel matter? | A Gaussian layer gains on average, but per set the gain is no better than chance; the alignment decides fifteen times as much | `docs/benchmark.md`, third part |
| Do conformational ensembles help? | Five routes, none beats one well-chosen conformation on an aligned series | README, "The verdict on the fourth dimension" |
| Do probe fields improve accuracy? | No; they are justified by interpretation only | README, "GRID-like probe fields" |
| Do quantum-chemical fields help? | Not on the corrosion series or on Am/Eu; yes on Hammett, where resonance needs whole-molecule charges | `benchmarks/results/corrosion_qm/`, `am_eu/`, `hammett/` |
| Does complementarity with a cyclodextrin cavity predict the constant? | No: -0.348 on 1162 beta-CD guests, against +0.348 for the guest's size alone; a one-body score has no term for the water that leaves the cavity | `cmfqsar/protein.py`, `benchmarks/results/host_pocket/` |
| Can a model with no frame say what to make next? | On the beta-cyclodextrin guests, at the top of the list: with every guest carrying it removed, adamantyl comes first of 11 and Spearman is +0.709, but a held-out group is pulled towards the mean (-0.73) | `cmfqsar/design.py`, `benchmarks/results/guest_design/` |
| Does a second endpoint help, and is the selectivity predictable? | Sharing gains nothing on three cyclodextrin pairs (every interval contains zero), but the selectivity is predictable (q2 +0.273 to +0.389) and follows the size of the guest | `cmfqsar/multitask.py`, `benchmarks/results/two_endpoints/` |
| Does an alignment-free model know which group of a guest binds? | On beta-cyclodextrin yes (the three cavity groups +0.0394 per atom against the rest of their molecule, the three polar ones -0.0723), on alpha and gamma no | `cmfqsar/invariant.py`, `benchmarks/results/guest_atoms/` |
| Do increments fitted on one series transfer to another? | No (+0.363 on the test set against +0.383 for the published table; the vectors fitted on two sets agree to +0.89 at best) | `cmfqsar/learnincrements.py`, `benchmarks/results/increments/` |
| Does a pKa-weighted protonation ensemble beat one chosen state? | No on the corrosion series in HCl (+0.261 against +0.324): at pH 0 only 1% of the molecules are mixtures, and independent-site pKa picks the state badly | `cmfqsar/protonation.py`, `benchmarks/results/protonation/` |
| Do six pharmacophore features beat twenty Sybyl indicators? | Below 40 molecules yes (+0.027 against +0.002 added to the five fields), above it no | `cmfqsar/pharmtypes.py`, `benchmarks/results/pharmfields_mittal/` |
| Can a Fukui function be a sum of atom Gaussians? | No (relative fit error 0.8 to 0.9), and the model does not care | `cmfqsar/cdft.py`, `benchmarks/results/cdft_kernels/` |
| Does giving every atom a direction fix that? | The fit, yes (84% -> 64%); the model, no (-0.004 q2) | `cmfqsar/anisotropic.py`, `benchmarks/results/anisotropic/` |
| When do indicator fields help? | Above about forty molecules | `docs/benchmark.md` |
| Is the one-class ball a good description of the actives? | It comes last of five | README, "One-class models" |
| Does realigning the training set by confidence help? | Not reliably; one round with a 1 Å guard is the safe default | README, "Alignment by prediction confidence" |

What is implemented but has no measurement behind it: Shapley attribution, field differences,
pharmacophore extraction, complementarity, the GP classifier, the one-class descriptions on a real
screening benchmark, and kernel GTM. What is missing as software: packaging,
continuous integration, a release, a versioned model file, gradients of probe fields
(`cmfqsar/kernels.py` raises `NotImplementedError` there), the marginal likelihood for regression
(it exists for the classifier only, in `cmfqsar/gpc.py`), and a way to screen more molecules than
fit in memory.

## Rules the plan follows

1. **Every extension is measured against the five-field, single-conformation model on the same
   folds before it becomes a default.** The fourth-dimension study is the template: five routes
   tried, all reported, the mode kept because it is exact and costs nothing when unused.
2. **The model stays linear in the field wherever a co-field is wanted.** Anything nonlinear gets
   Shapley values instead, and anything that cannot produce either is not a CMF model.
3. **The kernel stays in closed form.** Grids are for measurement and display; the conceptual-DFT
   study showed that an exact grid kernel does no better than a fitted one.
4. **A difference below the bootstrap interval is not a result.** On a series of twenty to thirty
   molecules that is about 0.1 in q²; every comparison on such a set is reported with its interval.
5. **A module without a benchmark script is a candidate for removal.** The benchmark directory
   is the proof that a feature does something; a feature that cannot be measured is documented as
   a display tool, as the probe fields are.
6. **The rebuild is one command.** Every table in the documentation is produced by a script under
   `benchmarks/`, and the numbers reproduce on a machine that is not this one.

## A. The platform (months 0 to 3)

This is what the software paper needs, and nothing in the later parts should wait for it.

* **A1. Packaging.** Done 22 October 2026 for the part that lives in the repository:
  `pyproject.toml` with the version read from `cmfqsar/__init__.py`, the commands `cmf` and
  `cmf-app`, extras `gui`, `docs`, `dev`, `examples` and `all` so the library installs without Qt
  (there is no `orca` extra, since ORCA is a program and not a package), the command-line tool
  moved into the package as `cmfqsar/cli.py` with `cmf_cli.py` left as a launcher,
  `requirements-lock.txt` with the versions the benchmarks were run under, and `CITATION.cff`.
  Still to do, once the repository is public: the v1.0 tag and the Zenodo DOI.
* **A2. Continuous integration.** Done 22 October 2026: `.github/workflows/ci.yml` runs the
  suite on Ubuntu, Windows and macOS with Python 3.10 and 3.13 from `pyproject.toml`, once more
  from `requirements-lock.txt` with the manual typeset, and the GUI autotest under the offscreen
  Qt platform on every job, failing unless it reports success. The suite takes 23 s and its
  slowest tests are numerical integrations, not embeddings, so the shared fixture this item
  foresaw was not needed. Verified locally on Windows step by step; the Linux and macOS legs run
  for the first time on the first push.
  **The six failures of the first runs on other machines, 7 November 2026.** Every job except the
  author's own platform failed, on eight tests. Two were the xtb program path and were repaired
  separately. The other six are repaired here, and none of them came from the linear algebra of
  the runners: this machine and the runners use the same OpenBLAS 0.3.30, which the numpy wheels
  carry, so the first guess was wrong. What the runners exposed was one path bug, one real
  numerical instability, and four tests that asserted more than their input allows.
  * *Two drives.* `tests/test_documents.py` and `tests/test_hammett_example.py` failed on Windows
    with "path is on mount 'C:', start on mount 'D:'": the runner's temporary directory is on C:
    and the working copy on D:, and `os.path.relpath` has no answer for two drives. A path written
    relative to the repository is a convenience for the reader and must never stop a run, so
    `cmfqsar.dataio.relative_path` returns the absolute path when there is no relative one. The
    benchmark scripts and the figure and screenshot builders use it. `docs/make_manual.py`
    carries its own copy of the three lines, because that builder uses nothing from the package:
    it needs reportlab and the standard library only. Three files are left as they are.
    `docs/make_api.py` and `benchmarks/run_all.py` use the standard library only as well, and
    every path they print lies inside the working copy. The ten scripts under `examples/` still
    call `os.path.relpath` directly, because the manifest records the content of every tracked
    file under `examples/`: changing their text means rebuilding the manifest, which belongs in a
    commit that has its own reason to rebuild it. No continuous-integration job runs them.
  * *The frame of a molecule with a three-fold axis was not exact* (`tests/test_pbh.py`, triphenylene).
    For such a molecule the two in-plane moments are equal and the direction of $x$ comes from the
    largest third, fourth or sixth moment of the heavy atoms. That direction was found by a search
    over the angle that compares values of the moment, and a maximum is flat: moving the angle by
    1e-8 radians changes the moment by less than one part in 1e16, so no such search can place the
    angle better than the square root of the machine precision. The frame therefore differed by up
    to 5e-8 A between machines, and applying it twice was not the identity -- 3.9e-8 A on the
    Windows runner against 8.5e-14 A here. The derivative of the moment is not flat at the
    maximum, so `cmfqsar/pbh.py` now solves `derivative = 0` by Newton's method from the angle the
    search found. Applying the frame twice is now the identity to 1.8e-15 A, and the test asks for
    1e-10 instead of 1e-8. No stored number moves: of 1,500 molecules of each COMPAS set only two
    or three have equal in-plane moments, the largest coordinate change is 3.5e-8 A on COMPAS-1x
    and 1.1e-6 A on COMPAS-3D (coronene), and no sign choice of the frame changes.
  * *The cavity of a cyclodextrin was measured on an embedded conformer* (`tests/test_host_pocket.py`).
    The test asked for 2.0 A of room at the centre of the host and the runners gave 1.87 A. The
    width is a property of the conformer, not of the code: over the embedding seeds 1 to 5 the
    nearest heavy atom came out between 0.88 and 3.14 A from the centre. The embedding is seeded,
    but its random stream is not the same in every RDKit build, so the bound measured the build.
    The test now reads the stored host, `examples/cyclodextrin/hosts/alpha_cyclodextrin.sdf`,
    which gives 2.80 A on every machine, and skips when the examples are absent.
  * *Scrambling the activities does not have to raise the error* (`tests/test_coalign.py`). The
    objective is a fold-out error and the test checked that it rises when the activities are
    scrambled. On the twelve substituted benzenes of that test the model predicts no better than
    the mean activity -- fold-out error 0.204 against a standard deviation of the activity of
    0.160 -- so there was nothing for scrambling to destroy: the scrambled error came out at 0.204
    as well, and over five scrambles it ranged from 0.146 to 0.219, that is on both sides of the
    honest error. The test passed here by 0.0002 and failed on every runner. What the test claims
    is that no molecule is predicted from its own activity, and the comparison that says so is
    with the in-sample error of the same model fitted on every molecule, which is what a leaky
    objective would report: 0.204 against 0.086, and the ratio stayed between 1.8 and 2.8 over
    four activity noise seeds, three fold counts and coordinate shifts up to 0.1 A.
  * *A pseudo-inverse is exact only up to the conditioning* (`tests/test_locallarge.py`). With
    every molecule a landmark, the Nystrom approximation $K K^+ K$ is $K$ again, and the test
    asked for a relative error below 1e-6. `nystrom_kernel` keeps the eigenvalues above
    `NYSTROM_CUTOFF = 1e-12` of the largest, so the kept part of that kernel has a condition
    number of 1e11 and dividing by its smallest kept eigenvalue loses about 2e-5 of relative
    accuracy. A fixed bound of 1e-6 lies inside that range and so held on some machines and not on
    others: 7.2e-7 here, 1.5e-6 on the pinned-version job. The cut-off is now a named constant and
    the test derives its bound from the eigenvalues of the kernel it is given. The bound still
    fails by a wide margin if the pseudo-inverse is wrong, which is what the test is for.

  **What the first run with a passing suite exposed, 7 November 2026.** With the six repaired,
  every job reports 2,275 passed and 66 skipped -- the skips are the tests that need a program
  the runners do not have, xtb and ORCA -- and two further faults became visible behind them.
  Neither is a test.
  * *The manual needs svglib and the lock file did not name it.* The job with the pinned versions
    had never reached its own steps before. It now fails at `python docs/make_manual.py` with
    "No module named 'svglib'": `pyproject.toml` lists `svglib` in the `docs` extra, but
    `requirements-lock.txt`, which that job installs instead, pinned only reportlab and
    matplotlib. `svglib==2.2.0` is added, which is the version the figures of the committed PDF
    were embedded with. The rule the file states -- only the packages the program imports are
    pinned -- covers it, since `docs/make_manual.py` imports it directly to place an SVG figure.
  * *The test step ends non-zero after a clean run.* On five of the six suite jobs the summary
    line reads 2,275 passed and the step still fails: on Ubuntu and macOS the process ends with
    a segmentation fault and Qt prints "QObject: shared QObject was deleted directly. The program
    is malformed and may crash."; on Windows it returns 1 with no message. It happens after the
    last test, while the interpreter shuts down. Seven test modules each build their own
    `QApplication.instance() or QApplication([])`, two of them without keeping the object, so the
    only Python reference to the shared application can be dropped while Qt objects still live.
    This is older than the six -- the run of 7 November before them crashed the same way on four
    jobs -- and it does not show on Windows outside the runners, where the suite exits 0.
    **Done.** There is now one application for the whole run. `tests/conftest.py` holds it in a
    module-level name and hands it out through a session fixture, the five module-scoped `app`
    fixtures take it from there instead of building one, and the three tests that built one in
    their own body take the fixture as an argument. The seven modules lost nothing: only the first
    of those calls ever created an application, so there was never more than one -- what was wrong
    was who owned it. A detail that follows: four modules no longer import `QApplication` at all,
    and each already skips itself without Qt through `pytest.importorskip("PySide6")`.
    The invariant is checked twice. `tests/test_qt_application.py` holds that the run has one
    application, that `conftest` and not a fixture owns it, and that the C++ object behind the
    wrapper exists; and `pytest_sessionfinish` in `conftest.py` asks the same question after the
    last test and fails the run with the reason if the answer is no. That check belongs there and
    not in a test, because the deletion happened after every test had finished, which is why
    nothing in the suite noticed a crash on a run whose every test had passed. The check was
    driven into failure on a plain `QObject` deleted through `shiboken6.delete`, since deleting
    the real application would end the process.
    That took five of the six suite jobs green, and the check is what explained the two that
    stayed red: it found the application alive after the last test, so what fails is Python's own
    shutdown afterwards. Holding the application in a module-level name does not reach that far,
    because the names of a module are cleared during shutdown. Leaking a reference to it with
    `Py_IncRef` was tried next and is not the answer either: Ubuntu with Python 3.10 then ended
    with "Fatal Python error: none_dealloc: deallocating None" instead of a segmentation fault,
    and Windows with Python 3.13 kept returning 1 with no message at all -- both after 2,279
    tests had passed. Taking PySide6 apart at interpreter shutdown is simply not reliable on
    every machine, and no test can catch what happens there, since it happens after the last one.
    So the run ends with the status pytest arrived at: `pytest_unconfigure` in
    `tests/conftest.py` flushes the output and ends the process. A failing run still fails,
    because that status is what is passed on, and what is skipped is only what Python does after
    the report is written. `CMF_TESTS_FULL_SHUTDOWN=1` keeps the ordinary shutdown, for a tool
    that writes its output after the run, coverage for instance.
    Two details worth keeping. The exit must not be done in `pytest_sessionfinish`: the terminal
    reporter writes the summary in a hook *wrapper* around that hook, so a run ending there
    printed its results nowhere -- which the first attempt did, and it was caught at once. And
    the status this passes on is itself tested, in a run of its own: `conftest.py` is copied next
    to one deliberately failing test and pytest is started on the pair as a subprocess, which
    must return 1 and must print its summary. The suite is 2,437 passed and 4 skipped here.
* **A3. The data statement.** Done 22 October 2026 as the record: `docs/public_3dqsar_datasets.md`
  gives every set under `examples/` its origin, terms, script, size, users and a status (free,
  derived, unclear). Four items are of unclear status, `sutherland/`, `steroids_cbg.sdf` and the
  two derived from the first; the document says what replacing each copy by its script would
  cost, and the decision to remove them before the repository is public is the author's, not
  taken here. Two further gaps it named: the corrosion exports lack per-compound references, which remains the case;
  and the Hammett constants were transcribed from memory, **checked 25 October 2026**. The rows
  of Table I were recovered from the scan by the coordinates of its words, since its text layer
  comes out column by column; 39 of the 95 substituents were matched to a row and 38 agreed to
  the last digit. CH2OCH3 did not -- written as 0.02 / 0.03, given by row 223 as 0.08 / 0.01,
  confirmed on the page image -- and is corrected in the script and in all five SDF files, with
  the benchmark re-run. The remaining 56 could not be matched automatically, because the scan's
  character recognition corrupts the names. The hydrophobic constant pi turned out not to be in
  that paper at all: it tabulates sigma, F and R, so the attribution is corrected and pi remains
  unchecked.
* **A4. One entry point for the tables.** Done 22 October 2026. `benchmarks/run_all.py` lists
  the eleven benchmarks with their inputs, runs them (`--compute`), rebuilds every
  `results/*/table.md` from the result files (`--tables`; the two scripts that had no table
  builder got one), splices the two tables of `docs/benchmark.md` and the two-endpoint table of
  the README between markers, writes `benchmarks/manifest.json` with the package versions, platform,
  commit and the hash of every data and result file, and `--check` fails when a rebuilt table or
  spliced document differs from what is on disk or a data file from the manifest; the locked CI
  job runs it. `benchmarks/kernel_cache.py` caches the training kernels on disk, keyed exactly by
  the atom table, the field set and the model settings, and the six scripts that build kernels go
  through it. Not done: the other result tables of the README stay written by hand, since each is
  a summary in its own words of a result file the registry names.
* **A5. A versioned model file.** Done 22 October 2026. The model file is version 2 and carries
  its provenance (program, Python, NumPy and RDKit versions, date, the field list, parameterisation
  and charge model, where every training molecule's charges actually came from, the fraction with
  explicit hydrogens, the box of the training atoms, the activity range); a file from a newer
  program is not opened, a version-1 file loads with a note. `cmfqsar/contract.py` checks
  molecules about to be predicted against the record: file charges missing is a refusal (the
  silent fall-back to Gasteiger charges, found on the way, is now reported by `MoleculeFields.
  charge_source`), hydrogens, frame and empty property fields are warnings. `cmf predict` and
  `cmf explain` stop on a refusal unless `--allow-mismatch`; the application logs the findings
  and refuses in a dialog. Two faults of the file were found on the way and fixed: a loaded
  model could not give predictive variances (its training kernels are not stored and were not
  recomputed), and a loaded model with a descriptor block dropped the block silently, since the
  descriptor statistics were not written; they are now, and a version-1 file refits them. **Done 25 October 2026**: a molecule inside
  the training box but wrongly oriented, which the box test cannot see because a rotation about a
  molecule's own centre moves no centroid. The check compares the molecule with the *shape* the
  training set occupies instead of its box -- the share of its atoms within 1.5 A of some training
  atom, against the fifth percentile of the same quantity measured on each training molecule
  against the others, less a slack, so the rule comes from the set as the applicability domain's
  threshold does. On the eight Sutherland sets it catches 95.5 % of held-out molecules turned 90
  degrees about their own centre, for a false-positive rate of 2.6 % on the molecules left alone.
* **A6. Commit the multi-task model.** Done 22 October 2026: `cmfqsar/multitask.py`, its test, the
  selectivity dialog and `benchmarks/run_multitask.py` are committed with the result on the
  corrosion series (README, "Two endpoints on one kernel"; `benchmarks/results/multitask/table.md`).
  The first run of the benchmark had a correlation grid of non-negative values against a pair of
  anti-correlated endpoints and could not have found the sharing; the grid now covers both signs.

## B. Scale and speed (months 2 to 6)

The kernels are vectorised NumPy over atom pairs (`cmfqsar/kernels.py`): a 300-molecule set takes
seconds per α, the 86-set benchmark hours, and the 130 decapeptides of `mittal/AMPH1` cost fourteen
times a normal set. None of this blocks a congeneric series; all of it blocks screening and the
larger searches in parts C and E.

* **B1. Share the distance matrix across α.** The grid search computes a kernel per α; the
  squared distances do not change. Compute them once per molecule pair and take the exponentials for
  every α from the same array; for the steric field the width enters through `b = α/R²`, which is
  the same block with a different scalar.
  **Done 26 October 2026, and the premise was wrong, which is the useful part.** The distance
  matrix is **3 %** of a kernel block, measured on one 40-atom molecule against a 200-molecule
  table, so sharing it across the grid could never have been the factor the item expected. The
  measurement found the cost elsewhere and all three changes are in `cmfqsar/kernels.py`:
  the **symmetry of the training kernel** (only the atom pairs with j >= i, then mirrored:
  56 % of what was left, and it makes the matrix exactly symmetric, which it
  was not), the **radius-scaled prefactor as `z*sqrt(z)` rather than `z**1.5`**
  (27 % of the whole kernel, because a general power is a library call per
  element and the steric field evaluates it for every atom pair), and finally the shared distances
  the item asked for (16 %), through `kernel_matrices_multi` and
  `CMFModel.prepare_training_kernels_grid`, which `grid_search` now uses for a grid of more than
  one α.
  **Measured** (`benchmarks/run_speed.py`): six attenuations on 200 congeneric
  molecules 14.3 s -> 3.8 s
  (3.7x), on 60 decapeptides
  42.2 s -> 15.3 s
  (2.8x); a whole `grid_search` with five-fold cross-validation
  13.8 s -> 4.1 s (**3.4x**) with the same α
  and the same q2cv to six decimals. Every shortcut is exact; the largest difference any of them
  makes to a kernel entry is 1e-15 relative, which is round-off.
  **Not done:** the atom-pair block itself is still one dense NumPy expression per field group,
  and the exponential is now the floor (32 %
  of the original time is in exp and the per-field multiplies). B5 is the item for going below
  that.
* **B2. A cutoff with a neighbour list.** A Gaussian overlap is below 10⁻⁶ of its peak beyond
  about `7/√α` Å. A KD-tree neighbour list per molecule pair turns the atom-pair sum from quadratic
  in atoms to linear for large molecules, with an exact fallback and a test that the two agree.
  **Done 26 October 2026, and it helps only in one case.** `cutoff_radius`, `surviving_share`
  and the neighbour-list branch of `atom_kernel_block` are in `cmfqsar/kernels.py`; `CMFModel`
  carries a `cutoff` and `screen --cutoff auto|R` exposes it. The dense sum is the default and the
  exact reference, and `tests/test_kernel_speed.py` holds the two to the tolerance the cutoff was
  derived from.
  **Why it is off by default.** The molecules of a congeneric series are superimposed in one frame
  about 14 A across, and at the usual α = 0.5 the cutoff is 10.5 A for a shared-width field and
  19 A for the radius-scaled steric one, so it keeps
  98% and 100% of the atom pairs and
  a neighbour list only adds cost -- forcing it on there makes the kernel five times slower.
  The item's
  "linear for large molecules" is right only for large molecules: on
  60 decapeptides at α = 5 the cutoff
  keeps 4% of the pairs and
  `auto` is 2.18x faster.
  **How `auto` decides**: it samples 2048 real atom-pair distances and uses a list only when the
  surviving share is below a threshold that depends on the block size. A geometric estimate from
  the bounding box was tried first and was wrong by a factor of three, because the molecules of a
  series are concentrated in the middle of the box rather than spread through it; and the first
  sampling was nine times larger and showed up as a 12 % overhead where the answer is "do not
  bother".
  **Not done:** the cutoff is per field group, not per molecule pair, so two molecules that do not
  overlap at all are still evaluated; and the error it introduces (3e-07 relative) has not
  been propagated to a q2, only bounded.
* **B3. Prediction out of core.** Predicting needs only the rows `K(X, X_train)`, so a screening
  run over 10⁵ posed molecules should stream through an SDF and never hold more than one block. The
  CLI gets a `screen` subcommand that does this, with the decoy posing of `cmfqsar/decoys.py`.
  **Done 26 October 2026.** `cmfqsar/screen.py` reads the library with a forward supplier (so the
  file is never indexed), builds one block of fields at a time, computes that block's kernel rows,
  writes the scores to a CSV as it goes and keeps only the best in memory; `screen MODEL LIBRARY`
  is the subcommand, with `--chunk`, `--top`, `--beta`, `--pose`, `--pose-conformers` and
  `--cutoff`. A SMILES library is read and embedded as it streams. The posterior standard
  deviation is in every row, because a library is mostly molecules unlike the training set and a
  point estimate cannot be told from the training mean; `--beta` turns the score into the lower
  confidence bound.
  **Measured** on a library of the example sets concatenated, scored against a
  200-molecule model: 16664 molecules
  (87 MB) in 237 s at **237 MB peak
  process memory**, against 178 s and **1706 MB** loading the
  file whole. Over a four-fold library the whole-file path grows 571 ->
  1706 MB (3.0x) and the streamed one 232 ->
  237 MB (1.02x), which is the claim of the item: the memory does not
  grow with the file. The cost is 33 % of wall clock.
  **A reference for the bound, added 15 November 2026,** while the fifth tutorial was extended.
  `run_bound.py --reference` (half a minute) ranks with the distance of a molecule to its nearest
  training molecule in the feature space in place of the posterior standard deviation, rescaled to
  the same mean over the held-out part. It is the one-number version of the uncertainty. The random
  split is repeated with five seeds, and the differences get 95 % bootstrap intervals over the eight
  sets. The bound with two deviations raises BEDROC by +0.024 [+0.003, +0.048] (random folds) and
  +0.027 [+0.006, +0.051] (chemotype folds) over the prediction. The distance raises it by +0.037
  [+0.014, +0.070] and +0.011 [-0.029, +0.054]. Deviation minus distance is -0.013 [-0.028, +0.000]
  with random folds and +0.016 [-0.017, +0.053] with chemotype folds, so the two cannot be
  separated, and their rank correlation over a held-out part is +0.78 and +0.74. On the thrombin
  library of the fifth tutorial the distance ranks better than the bound (BEDROC 0.764 against
  0.685). What the bound adds is a penalty for being far from the training set; the posterior
  deviation is one way to state it and the distance, which needs no fit, another. The numbers of the
  table above come from one random split; with five seeds the prediction has a BEDROC of 0.920 and
  the bound with two deviations 0.944.
  **One fix that came out of it**: the GP posterior variance factorised the training kernel on
  every call, so a streamed run did it once per block and alignment by confidence once per pose.
  It is cached on the model now (`_variance_factor`), keyed on the matrix so a realignment or
  another fold still refactorises.
  **Not done:** 10^5 molecules has not actually been run, only extrapolated from 12 848; the
  posing is still a Python loop at about half a second a molecule, which dominates any run that
  uses it; and nothing parallelises over blocks.
* **B4. Hyper-parameters by evidence rather than cross-validation.** The GP marginal likelihood is
  implemented for the classifier (`select_by_evidence` in `cmfqsar/gpc.py`) and not for regression,
  where it is one determinant and one quadratic form on the factorisation KRR already does.
  Selecting α and λ by evidence costs one factorisation per candidate instead of ten, and it makes
  per-field α possible, which the 2013 protocol shared across fields because a grid over five widths was
  unaffordable. Measure on the 86 sets: evidence against cross-validation, shared α against per-field
  α, with the usual intervals.
  **Done 25 October 2026**: `cmfqsar/evidence.py` and `--select evidence` on `build`. The bias is
  marginalised under a flat prior rather than fitted, since the matching Gaussian process has an
  unknown constant mean and fitting it before scoring would count it twice; the kernel amplitude
  is profiled out at its closed-form optimum, so the criterion depends on α and λ alone and its
  ranking is unmoved by the units of the activity. Both forms are checked against the textbook
  expression in the tests.
  **Measured on the eight Sutherland sets**, five 70/30 splits each, both criteria searching the
  same grid on the training part: R²pred +0.471 chosen by cross-validation against +0.479 chosen
  by the evidence, a paired difference of **+0.007** with a 95 % interval of [−0.013, +0.028],
  better on six of eight sets. Indistinguishable in quality, four times faster at selecting.
  The more useful finding is next to it: the two criteria choose the **same point of the grid
  in 0 to 60 % of splits** and predict equally well regardless, so the surface is flat near its
  optimum and the cost of the search matters more than the point it picks.
  **Not done:** the 86-set measurement of the item's own text. The per-field α this makes
  affordable was the reason the item was worth doing, and it was used at once: D6 below, where
  the saved time is used for five widths instead of one, the evidence improves on every split and external
  prediction does not move. The second finding is the more useful of the two.
* **B5. Optional compiled kernels.** Only if B1 and B2 leave screening too slow: a Numba path for the
  atom-pair block, behind the same function signature, with the NumPy path as the reference.
  **Done 26 October 2026, and what it adds is threads, not speed per core.**
  `cmfqsar/fastkernel.py` is one fused loop over the atom pairs -- every field accumulated while
  the pair's distance is still in a register, so no temporaries and one pass over memory instead
  of ten -- compiled with Numba and threaded over the molecules of the first table, which is safe
  because each iteration writes its own row. `kernels.ENGINE`, `kernel_matrices(engine=...)`,
  `CMFModel.engine` and `screen --engine` select it; `plan()` declines probe fields and small
  problems and the call falls back to NumPy by itself.
  **The first finding is negative and worth recording.** Written serially the compiled loop is
  *slower* than NumPy: 0.90 s against 0.67 s on 200 molecules. NumPy's `np.exp` over an array is
  vectorised and the same calls one at a time in a compiled loop are not, unless Intel's SVML is
  installed, which it is not here. The exponentials are about half the kernel, so no amount of
  loop-level cleverness wins on one core. What the fused loop does remove is the memory traffic,
  and `fastmath` recovers the rest: serial with fastmath, 0.55 s against 0.67 s.
  **The threads are the result.** On 32 cores: one kernel of
  200 congeneric molecules 0.50 s ->
  0.09 s (**5.6x**), of 60 decapeptides
  1.99 s -> 0.12 s (**16.6x**, more because
  each thread then has more work to amortise its own start-up); a whole grid search
  2.9 s -> 0.7 s (4.0x) with the
  same attenuation and the same q2cv to six decimals; a screening run over
  4166 molecules 46 s ->
  12 s (3.8x, 91 ->
  347 molecules a second).
  **NumPy stays the default** everywhere except `screen`, which has no published numbers to
  reproduce. The two paths differ by 2e-14 relative, which is the order of the round-off
  between two orderings of the NumPy sum itself; that is not a reason to let a table depend on
  whether an optional package is installed. `tests/test_fastkernel.py` holds the two to agreeing
  and skips itself without Numba.
  **A side benefit**: inside the loop the cutoff of B2 is one comparison per pair and needs no
  neighbour list, so the compiled path gets B2 on exactly the sets where the NumPy neighbour list
  is not worth building.
  **Not done:** SVML (which would make the serial loop competitive and is a packaging question,
  not a code one), a GPU path, and threading the field construction, which is now the larger half
  of a screening run.
* **B6. Low-rank kernels for large training sets.** The exact model holds one n × n matrix per
  field and factorises the n × n joint kernel. On a 32 GB machine that stops at ten to twenty
  thousand molecules: five field kernels of 10 000 molecules take 4 GB, and the alpha grid of B1
  keeps six of them. Memory is the limit, not time: extrapolating from the 0.09 s of B5 for 200
  molecules, the compiled kernel of 10 000 molecules takes about four minutes and that of
  100 000 about six hours.
  **Assessed and measured 26 October 2026, before the implementation reported below.** Of the methods for kernel models
  on large sets, one fits this kernel and the others do not.
  *The Nyström approximation (inducing points) fits.* It replaces every field kernel by
  `K(X, Z) K(Z, Z)^+ K(Z, X)`, a matrix of rank m built from the kernels against m landmarks Z.
  The blocks `K(X, Z)` are what `kernel_matrices(P, Q)` computes and what `screen.py` streams,
  so no new kernel code is needed. The landmarks can be a subset of the training molecules, or
  Gaussians in space: the molecule kernel is the Gram matrix of a Gaussian kernel on R³
  contracted with the atom weights, so a basis of Gaussian centres in the common frame spans the
  field of every molecule that fits in the frame, and the rank it needs depends on the frame and
  the width, not on the number of molecules. Everything downstream has a standard low-rank
  form: the ridge fit in O(n m²), the variance and the evidence through the Woodbury identity
  (in the variational form of Titsias 2009, because the plain Nyström variance goes to zero far
  from the data, which is the opposite of what a lower confidence bound needs), LinearSVR and
  LinearSVC on the features instead of libsvm, the kernel alignment of the mixing coefficients
  from m × m Gram matrices, Nyström kernel PCA for the maps. The interpretation survives: with
  landmark molecules the co-field is a sum over their fields, with Gaussian centres it is
  directly a sum over the basis, so the contributions, the Shapley values, the pharmacophore and
  the co-field error bars keep their form with the index set changed from training molecules to
  landmarks.
  *Random Fourier features fit after all (corrected 16 November 2026).* This note first said
  that they need a shift-invariant kernel on vectors and that the CMF kernel has no vector
  input. That was wrong: the atom positions are the vector input. By Parseval's theorem the
  overlap of two fields is an integral over frequencies of their Fourier transforms. Each
  frequency gives a molecule a cosine and a sine feature, a sum over its atoms, so no grid in
  space is needed. Like the Nyström features, they approximate the closed-form kernel and do not
  replace it, so rule 3 holds. `cmfqsar/rff.py` builds the features,
  `cmf build --low-rank fourier:N` fits on them, and `benchmarks/run_rff.py` measured them (manual,
  "Random Fourier features: features without landmarks"). With the frequencies on a lattice they
  reproduce the exact q² to the fourth decimal. They need more columns than landmark molecules:
  to come within 0.01 of the exact q², a field needs 64 to 1024 columns (32 to 512 Sobol
  frequencies, two columns each) against 10 to 40 landmark molecules. Their advantages are that
  they do not depend on any data set and that they keep working at a narrow field, where a grid
  of centres fails.
  *Matrix-free iterative solvers do not fit.* Every matrix-vector product is a full kernel pass,
  about six hours at 100 000 molecules, and conjugate gradient needs tens of them. Falkon, which
  is Nyström with a preconditioned conjugate gradient, is worth it only when m must exceed about
  10 000, and it needs PyTorch and a GPU.
  **Measured** (`benchmarks/run_nystrom.py`, `benchmarks/results/nystrom/table.md`) on the eight
  Sutherland sets, at the attenuation and ridge the exact grid search chose, on the same ten
  folds:
  - Gaussian centres 2 Å apart (170 to 350 of them) reproduce the exact q²cv to within 0.002 on
    the five sets whose attenuation is 1 or below (BZR, COX2, DHFR, THR, THER), with a relative
    error of the joint kernel between 2e-7 and 2e-2. On the three sets that chose alpha 2 or 5
    (ACE, AChE, GPB) the same grid loses 0.01 to 0.04 of q², and centres 1.5 Å apart (430 to
    630) bring it back to within 0.005 or above the exact value.
  - The reason is the width. A fixed 2 Å grid on COX2 has a kernel error of 2e-6 at alpha 0.1
    (Gaussian width 3.2 Å) and 1e-1 at alpha 5 (width 0.45 Å). A grid of centres spans the field
    only while its spacing is not much larger than the width, so at alpha 5 the frame of a
    Sutherland set would need about 0.5 Å spacing, some 27 000 centres. The rank argument holds
    for broad fields only, and three of the eight sets chose a narrow one.
  - Landmark molecules need no grid and have no width problem: 20 to 80 of them put every one
    of three random draws within 0.02 of the exact q² on seven sets; THER needed all 76. The
    joint kernel is still 1 to 10 % wrong there, so the model needs far less of the kernel than
    the kernel error suggests.
  - The whole grid search on the 2 Å kernels chooses the same attenuation and ridge on five of
    eight sets with the same q² to 0.006. The three it misses are the two alpha ≥ 2 sets (ACE
    chose 5 instead of 2, AChE 2 instead of 5) and THER's ridge (0.01 instead of 0.03, q² equal
    to 0.002). It is faster already at these sizes: DHFR's search 22.5 s → 3.3 s, COX2's
    13.5 s → 1.3 s.
  **What this settles.** For the attenuations most sets choose, 1 and below, a few hundred
  Gaussian centres give the exact model for every practical purpose whatever the number of
  molecules, and the item is safe to implement. At alpha 2 and above the inducing set must be
  finer or must follow the atoms; the atoms of a subset of molecules used as centres, which is
  between the two kinds measured, is the candidate. The implementation is two to four weeks: a
  feature module (the Nyström map per field, streamed over blocks of molecules), a primal path
  in `_Learner` with the Woodbury variance and evidence, the kernel alignment on features, the
  interpretation tools indexed by landmarks, and a model state that stores the landmarks and
  their coefficients instead of the whole training table, which also makes the model files
  smaller.
  **Two limits of the whole question.** A training set of 100 000 molecules needs all of them
  in one frame, so the alignment problem of part C, not the solver, is what stands between CMF
  and large training sets; posed libraries of that size are already handled by `screen.py`. And
  the one kernel built for many molecules without a frame, the autocorrelation kernel of
  `invariant.py`, already has explicit features of a few hundred columns: for it no
  approximation is needed, only a learner that accepts a feature matrix, which is the cheaper
  route for LP5.
  **Implemented 27 October 2026.** `cmfqsar/lowrank.py` and the subcommand `cmf lowrank`.
  `build` makes the feature map of a landmark set -- the whitener `W` with `W W^T = K(Z,Z)^+`
  from a thresholded eigendecomposition, so a landmark set with near-duplicate members cannot
  blow it up -- `transform` turns molecules into feature rows a block at a time, and `gram`
  accumulates `Phi^T Phi` and `Phi^T y` over those blocks, so the features of the whole set are
  never held at once and the memory of a fit is the rank squared whatever n is. `fit` solves
  the bordered primal system that matches the exact solver's bias, `variance` is the
  Gaussian-process variance with the **exact** self-kernel kept (the deterministic
  training-conditional form, which is what stops it collapsing away from the landmarks),
  `log_evidence` is the same quantity as `cmfqsar/evidence.py` through the Woodbury identity at
  m^3 instead of n^3, and `gaussian_centres` and `landmark_molecules` are the two kinds of
  landmark. `cofield_gaussians` returns the same (centres, coefficients, widths) that
  `CMFModel.cofield_coefficients` returns, with the index set changed from training molecules to
  landmarks, so the co-field and everything read off it keep their form. 19 tests.
  **Measured** by `benchmarks/run_lowrank.py` on the eight Sutherland sets at an attenuation of
  0.5 and a ridge of 0.1: with every molecule its own landmark the kernel, the predictions, the
  log evidence, the posterior variance and the co-field on a grid agree with the exact path to
  2e-11; a grid of Gaussian centres 2 A apart is within 0.004 of the exact q2 on every set and
  1.5 A within 0.001; 20 to 80 landmark molecules within 0.076. At 361 molecules the exact
  kernels are 6 MB and the low-rank fit 13 MB -- the rank of a 2 A grid over that frame is 1275,
  so the two cross at about 1275 molecules -- while the fit is already eight times faster, since
  a kernel entry against a one-atom centre costs a thirtieth of one against a whole molecule. On
  held-out molecules the landmarks do not reach, the variance that keeps the self-kernel is off
  by 0.013 against 0.025 for the form that drops it.
  **The flag on `build`, 27 October 2026.** `CMFModel.fit_low_rank` holds the landmarks, the
  whitening and one weight per feature instead of one coefficient per training molecule;
  `predict`, `predict_with_variance` and `cofield_coefficients` take the low-rank route when it
  is there, and `state`/`from_state` carry it, so `cmf build --low-rank grid:2.0 --save` writes
  a file that `cmf predict` and `cmf cofield` read like any other. The training table still
  travels with the file, because it is linear in the number of molecules and the provenance and
  the contract are read off it; the n by n kernel is never built at any point. 28 tests.
  **Landmark atoms, 27 October 2026.** `lowrank.landmark_atoms` puts one landmark on every atom
  of a subset of the molecules, thinned to a spacing, each with the radius of the atom it
  stands on and unit weight in every field; `--low-rank atoms:SPACING` and
  `--landmarks atoms:SPACING` take it. This is the case the assessment named for narrow fields
  and it does what it was expected to: measured by the narrow-field stage of
  `benchmarks/run_lowrank.py` on GPB, THR and AChE at attenuations 0.5, 2 and 5, a grid 2 A
  apart reproduces the kernel to 5e-01 at an attenuation of 2 and above while the atoms of the
  same molecules thinned to 0.5 to 0.75 A reach 2e-02 with a landmark count of the same order.
  On GPB at an attenuation of 5 that is 6.5e-01 against 1.8e-02 for 259 landmark atoms, and q2
  +0.548 against +0.593 where the exact model gives +0.594. The kernel error is the number to
  read: these sets are small and their q2 moves by more than the approximation does. 35 tests.
  **A test set and the conformal interval, 27 October 2026.** The low-rank branch of `build`
  now scores a test set left out by `--test-fraction` and calibrates a prediction interval with
  `--conformal LEVEL`. Neither needed new mathematics: `evaluate_test` asks only for a
  prediction, and the conformal rule asks only for the out-of-fold errors, both of which the
  low-rank fit already produces. The interval is stored in the model file, so
  `cmf predict --conformal` reports it from a saved low-rank model, and `--predictions` writes
  both subsets with `lower` and `upper` columns. `--conformal-normalise` is refused with the
  reason: the distance it divides each error by is read off the n by n kernel this path exists
  to avoid, and measured in `benchmarks/run_conformal.py` normalising gains no sharpness. 42
  tests, including one that checks the test score of the low-rank path equals the exact one
  when every training molecule is a landmark.
  **Still not done:** the low-rank branch of `build` does not take a second endpoint or write
  the JSON report; the application has no control for it; a width for the inducing
  Gaussians other than the field's own; LinearSVR and LinearSVC on the features, the kernel
  alignment from m by m Gram matrices and Nystrom kernel PCA, all of which the assessment names
  as following the same way; and any set larger than 361 molecules, which is where the point of
  the item lies and where nothing in the repository is aligned.

## C. The alignment problem (months 3 to 12)

This is the scientific centre of the plan. The 2019 paper's *Future perspective* names alignment and
flexibility as the unsolved problem of 3D-QSAR and proposes solving it by maximising prediction
confidence; the benchmarks since then show that the alignment decides more than anything else; and the
confidence criterion is implemented, recovers scrambled test poses to 0.27 Å on thrombin, but does not
reliably improve a training set. The work is to turn one criterion into a method with a protocol that
can judge it.

* **C1. A protocol that can judge an alignment.** q² cannot, because realigning changes the
  geometry q² is computed on, and the README records q² and external R²pred moving in opposite
  directions. The reference is the crystal pose: the FEP sets with pockets (`examples/openff`,
  `schindler`, `ross`) have one for every ligand. Metrics: RMSD of the recovered pose to the crystal
  pose, and prediction error on held-out molecules posed without their activity. Both, always, and the
  unalign control (`cmf_cli.py unalign`) before every run.
  **Done 22 October 2026** (`e44b271`): `cmfqsar/poses.py` -- `pose_rmsd`, `POSERS`, `judge`,
  `judge_training_frame` -- and `benchmarks/run_poses.py`, with 88 result files and
  `benchmarks/results/poses/table.md`. A model is fitted on the training molecules in their
  crystal poses, the held-out poses are destroyed, and each method recovers them without ever
  seeing a held-out activity; the table carries the RMSD and the external R2pred of the same run
  in one row, and `scrambled` is the first method of every run, so the floor is always there.
  The RMSD is symmetry-aware and taken **without superposition**: `GetBestRMS` would report
  0.00 A for a ligand placed in the wrong site, and `CalcRMS` reports the 1.0 A it has moved.
  **Still to do:** the protocol has been exercised on `examples/openff` only, 16 of its sets.
  `schindler` and `ross` are in the repository with their pockets, and `run_poses.py` hard-codes
  `DATA = examples/openff`; extending it to them is a data path and a run, not new work.
  **Corrected 30 October 2026, and the correction is larger than this item.** The protocol
  destroys a pose by placing the molecule at random within 2 A of the site **and giving it a
  uniformly random orientation**. Three of the four searches it judges restarted from a turn of at
  most about 63 degrees around the pose they had arrived at, and restarted twice. A bounded turn
  cannot undo an orientation drawn uniformly, however many restarts are spent on it, so the
  protocol was measuring the starting points of those searches and not the criteria they optimise.
  `varalign.py`, `pocketalign.py` and `flexalign.py` now take `any_orientation`, which
  `cmfqsar/poses.py` sets whenever the protocol has destroyed the orientation; the protocol's own
  defaults are 20 restarts from any orientation, while the docking keeps the 30 degrees a series
  already placed in the site needs. A user reaches it as
  `align --any-orientation`, `predict --align-any-orientation` and a tick box in *Align by
  prediction confidence...*, which also removes the displacement limit and raises the restarts,
  since a setting nobody can switch on is of no use to anyone.
  **Both halves are needed, and a control measures them apart**: the number of restarts and the
  turn they are allowed, varied separately on two sets (`mcl1_r2.json`, `mcl1_r20_rot30.json`,
  `thrombin_r2.json`, `thrombin_r20_rot30.json`, beside the two files at the defaults). Each
  change on its own brings the median down -- on thrombin from 5.00 A to 0.11 A with the
  orientation alone and to 0.10 A with the restarts alone -- and neither removes the last
  misplaced molecule: one ligand of the seven stays 7.62 A out in all three of those corners, and
  that one ligand holds R2pred at about zero (-2.804, -0.014, -0.011). With 20 restarts from any
  orientation its worst molecule is 0.33 A and the same model predicts at +0.440. On mcl1, which
  never failed outright, 20 restarts are enough whichever turn they are allowed (0.17 A, +0.387).
  So the median is the wrong number to read here, which is why the protocol reports the error of
  the prediction beside it. The bounded
  branch draws the same random numbers as before, so every number measured with it reproduces
  exactly; those files keep their names, a run at other settings writes its own file
  (`*_r20.json`) and its own table section, and every record stores the settings it was measured
  with.
  **What it changes.** The confidence criterion alone (`variance`) on the 16 FEP sets, mean over
  the sets: median RMSD 1.35 A -> **0.11 A**, within 1 A 64 % -> **100 %**, recovery 74 % ->
  **98 %**, external R2pred -0.219 -> **+0.312** against the crystal poses' +0.334. It is now
  level with substructure alignment (0.25 A, +0.329) and needs no substructure to align on. No set
  is worse, and the four sets it had failed on are the four it gains most: syk 6.26 -> 0.13,
  thrombin 5.00 -> 0.10, jnk1 3.49 -> 0.10, pde2 3.14 -> 0.12 A.
  **What it does not change.** `mcs+variance`, which starts from a substructure frame, was already
  at 0.11 A and stays there; and the field-similarity refinement of `cmfqsar/align.py` always drew
  a full random orientation, which is why that search never showed this failure.
  23 tests for the correction, over the four searches, the file naming and the two user routes to
  the option.
* **C2. Flexible alignment by confidence.** The present search is rigid-body with analytic
  gradients. Add the torsions, with the conformer generator supplying starting points and the
  kernel gradient already in `kernel_gradient` extended by the chain rule over rotatable bonds. The
  objective becomes posterior confidence times a prior on the conformer energy, which is the
  proposal of the 2019 paper in full. Probe-field gradients, now `NotImplementedError`, are filled in
  on the way so every field can take part.
  **Done 22 October 2026** (`e44b271`): `cmfqsar/flexalign.py` turns the rotatable bonds with the
  torsion chain rule `dx_i/dtheta_j = a_j x (x_i - p_j)`, under a one-sided MMFF strain prior and
  from several generated starting conformations; the probe-field branch of `kernel_gradient` is
  filled in and agrees with finite differences to 7e-10. `--align-flexible`,
  `--align-conformers`, `--align-energy-slack`, `--align-energy-weight`, and a tick box in
  *Align by prediction confidence...*. The displacement guard now applies to the rigid motion
  only, since a turning bond is not a translation.
  Judged under C1, with the held-out **conformations regenerated**: median 0.86 A and R2pred
  +0.264, against 1.94 A / -0.391 for substructure alignment and **2.27 A / -0.396 for the rigid
  confidence search**, which is worse than not refining at all. That failure is what the protocol
  was built to expose, and freeing the torsions is what makes the criterion work. The five conformer starts
  account for 0.55 A of that improvement, better on 15 of 16 sets.
  **What remains is the conformation, not the pose:** +0.264 against the crystal poses' +0.334,
  with a conformational residue of 0.71 A.
  **Re-measured 30 October 2026 with the widened search of C1**, from the generated conformation
  alone: `flex` 2.47 A -> **1.51 A** median, within 1 A 21 % -> 40 %, R2pred -0.160 -> +0.027,
  better on fifteen of sixteen sets and worse on none (pde2 5.94 -> 2.27, eg5 3.44 -> 1.51,
  pde10 3.17 -> 1.27, bace 1.39 -> 0.53 A). After a substructure frame it changes nothing for the
  better: `mcs+flex` 1.41 A -> 1.48 A, the wider search leaving a good start as often as it
  improves one. The statement above survives the correction: the rigid confidence search on
  regenerated conformations is 2.27 A at 2 bounded restarts and 2.32 A at 20 unbounded ones, so
  what defeats it there is the conformation and not the pose search, which is what this item was
  about. The five-conformer runs, the 0.86 A among them, were measured with the narrow search and
  have not been repeated.
  **A reference that needs no pose, added 15 November 2026,** while the eighth tutorial was written.
  Every row above asks how near a method comes to the crystal pose and what the model then predicts.
  None asks whether a model that needs no pose at all predicts the held-out molecules as well.
  `run_poses.py --posefree` (about 15 seconds) fits three models on the same random splits: the field
  model of the protocol in the crystal poses, which is the ceiling of every pose recovery, the
  rotation-invariant kernel of the same five fields, and the Tanimoto kernel of Morgan fingerprints.
  Each is a kernel ridge regression with the training mean as its bias, on 20 random 70/30 splits of
  every set, once with the ridge of the protocol (0.1) and once with the ridge chosen by five inner
  folds, because the joint field kernel has a diagonal of five and the other two of one. Mean
  external R2pred over the 16 sets: with the ridge at 0.1, crystal poses +0.307, invariant kernel
  +0.258, fingerprints +0.345; with the ridge chosen inside, +0.235, +0.191 and +0.328. Fingerprints
  minus the crystal poses: +0.038 [-0.042, +0.117] with the fixed ridge and +0.094 [+0.013, +0.171]
  with the chosen one (bootstrap over the sets), ahead on 9 and 10 of the 16 sets. So on these
  congeneric series a model that needs no pose predicts the held-out ligands at least as well as the
  field model in the true poses, and the recovered poses (+0.264 on the split of the pose runs)
  cannot be worth more than those. The protocol measures how well a pose is recovered; this says
  that, on these sets, the recovered pose does not raise the prediction above a fingerprint.
* **C3. Alignment inside the pocket.** `cmfqsar/docking.py` places conformations rigidly and
  `cmfqsar/complementarity.py` scores them against the pocket fields. Use complementarity as the
  prior and confidence as the likelihood: the pose must fit the pocket and sit inside the model's
  domain. Measure against the curated frames on the FEP sets, where the curated frame is the
  crystal pose and the ceiling is known.
  **Done 26 October 2026, and the combination does not help.** `cmfqsar/pocketalign.py` joins the
  two halves -- `sigma^2(pose) - w [complementarity - clash]` over the six rigid-body parameters,
  with the displacement guard of the confidence aligner -- `predict --align-variance
  --align-pocket STRUCTURE` runs it, and three posers (`pocket`, `pocket+variance`,
  `mcs+pocket+variance`) join `cmfqsar/poses.py` so that the joint objective is judged by the C1
  protocol that judges everything else (`run_poses.py --pocket`).
  **Measured on 4 FEP sets with a receptor structure** (mcl1, p38, thrombin, tnks2), held-out poses
  scrambled and recovered. From a scrambled start: confidence alone
  0.30 A median, the receptor alone 3.93 A, the
  two together 2.50 A -- **adding the receptor makes the
  confidence criterion worse on two of the four sets and better on none.** After a substructure
  frame: 0.10 A against
  0.13 A, R2pred +0.286 against
  +0.265 -- indistinguishable, at about ten times the cost,
  since the pocket term has no analytic gradient and the search falls back on Powell.
  **The control that makes this a result rather than a bug report**: at weight zero the joint
  aligner is the confidence objective optimised by a different method, and it recovers the pose
  as well as the gradient search does (0.29 A on p38 against 0.32 A). Turning
  the weight up is what makes it fail -- on p38, 0.25, 1 and 4 all give 3.5 to 3.7 A -- so what fails
  is the term and not the search.
  **Why.** Complementarity is a weak prior over six dimensions: a ligand that fits a site fits it
  in many placements, so the term adds a broad multi-modal surface to an objective that was
  already multi-modal, and its optimum is not the crystal pose -- not with a scoring function
  that has no desolvation, no entropy and no torsional search.
  So the item is built as it was specified and the specification was optimistic. What is left is
  a narrow use -- a pose that must be defensible to the receptor as well as to the model -- and a
  measurement that says the prior is too weak to improve the likelihood.
  **Corrected 30 October 2026: most of the failure above was the search and not the term.** The
  numbers above were measured with the search C1's correction describes, 2 restarts of a turn of
  at most 63 degrees, which cannot recover an orientation the protocol drew uniformly. Repeated on
  the same four sets with 20 restarts from any orientation (`*_pocket_r20.json`): the receptor
  alone 4.22 A -> **1.12 A** median, 31 % -> **74 %** within 2 A, recovery 14 % -> **78 %**,
  R2pred -0.805 -> -0.241; the two together 3.22 A -> **0.15 A**, recovery 32 % -> **97 %**. These
  figures are means over the four sets, as `benchmarks/results/poses/table.md` prints them, while
  the RMSD figures in the paragraphs above are medians over the sets and their percentages are
  means; that is why the receptor alone reads 3.93 A there and 4.22 A here, from one measurement.
  **The verdict of the item is unchanged and the evidence for it is now much smaller.** At a search
  that can find the pose, the receptor term still adds nothing to the confidence criterion: 0.15 A
  against 0.11 A for confidence alone on these four sets, worse on all four of them by 0.03 to
  0.05 A, with a worse R2pred (-0.110 against +0.286) and about ten times the cost. So "adding the
  receptor makes the confidence criterion worse" stands, but the sentence **"what fails is the
  term and not the search" is wrong**: the term costs 0.04 A and the search cost 3.07 A. The
  weight-zero control remains valid as what it was, a comparison of two optimisers of one
  objective at one search setting.
  **The two criteria answer the two settings differently, and a control on mcl1 separates them**
  (`mcl1_pocket.json`, `mcl1_pocket_r20_rot30.json`, `mcl1_pocket_r20.json`, 8 held-out ligands).
  The receptor alone gains most from the number of restarts: 3.00 A at 2 restarts of a bounded
  turn, 1.00 A at 20 restarts of the same turn, 0.93 A at 20 restarts from any orientation. One
  ligand stays about 8 A out in all three, which is where the receptor term's own optimum is. The
  two criteria together answer the other way round: 20 bounded restarts change nothing at all
  (0.31 A either way, the same ligand 7.89 A out), and only a restart from a completely different
  orientation brings that ligand back (0.37 A, median 0.22 A). So the receptor term holds a pose in
  an orientation that a bounded turn cannot leave, while the confidence criterion alone on this set
  is recovered by 20 bounded restarts. This is a second reason to keep the free orientation on
  wherever the receptor term is used.
  **The weight sweep repeated at the corrected search, 30 October 2026**
  (`{p38,tnks2}_pocket_w{0,025,4}_r20.json`, the joint aligner only, since the weight changes no
  other method). Median distance, narrow search then corrected search: p38 0.29 -> 0.09 A at weight
  0, 3.52 -> 0.10 at 0.25, 3.73 -> 0.12 at 1, 3.63 -> 0.24 at 4; tnks2 0.07 -> 0.07, 0.11 -> 0.09,
  1.26 -> 0.11, 1.32 -> 0.27. So the first sweep measured the search and not the weight, and the
  answer to the question the item asked is that the weight no longer matters for the median. It
  still matters for one molecule: on tnks2 the worst of the eight distances is 0.33 A at weight zero
  and 2.59 A at weight 0.25, and that single ligand takes R2pred from +0.212 to -0.422 (-0.517 at
  weight 4), against +0.291 for the crystal poses. On p38 no weight loses a molecule and R2pred
  stays at the crystal value. Weight zero also serves as the control of the two optimisers at the
  corrected search: 0.09 A on p38 and 0.07 A on tnks2 are the numbers the confidence criterion alone
  gives, so the joint optimiser is not what fails.
  **Not done:** the flexible version (freeing the torsions made the confidence criterion work in C2 and
  might do the same here), an analytic gradient for the pocket term, the sets without a receptor,
  which is most of them, and the two kinds of section of the pose table that are
  still measured at the narrow search alone: the five-conformer flexible runs and the `_fg`
  field-point runs.
* **C4. Training-set co-alignment done properly.** The present iteration (fit, realign, refit)
  contracts the ensemble and degrades one set in four. Treat it as what it is, an expectation-
  maximisation over poses, and regularise it: the displacement guard, a leave-one-out variance so no
  molecule is aligned against itself, and an annealed λ. Judge under C1 only.
  **Done 24 October 2026** (`6d85fd2`), and the result is negative. `cmfqsar/coalign.py` is the
  expectation-maximisation with all three regularisers -- a leave-fold-out error so no molecule
  is aligned against itself, an annealed lambda, and an acceptance test that keeps a round only
  when it improves that error by 1 % relative, with exact rollback otherwise. Judged under C1 on
  16 FEP sets (`*_frame.json`, four rounds, guard 1.0 A): starting from scrambled training poses
  it recovers **nothing** -- 5.56 A against the 5.55 A floor, recovery -0 %, R2pred -2.325 -- and
  on top of a substructure alignment it is marginally **worse** than leaving it alone, 0.15 A
  against 0.14 A and R2pred +0.267 against +0.305.
  So the regularisation does what it was asked to do, which was to stop the iteration degrading
  one set in four, and the method still does not find a frame. The remaining value of the item is
  the negative result and the acceptance test, which any later co-alignment should keep.
* **C5. A richer invariant kernel.** The field autocorrelation kernel (`cmfqsar/invariant.py`) is
  alignment-free and geometry-aware but two-point, so it is blind to chirality and to the
  orientation of one field with respect to another. A three-point extension (field triples, or the
  cross-correlation of two field types) keeps the closed form and is the natural next term. Measure
  on the five chemotype-split sets under leave-one-chemotype-out, where the alignment-free baseline
  is already the reference.
  **Built, not measured.** The three-point extension is in `cmfqsar/invariant.py` -- `chirality`,
  `chirality_triples`, the `chirality` and `chirality_shells` fields of `AutocorrelationSpec`, the
  signed triple product resolved over radial shells, with tests and the block scaling that the
  signed channels need more than anything else does (a volume carries the cube of a length). It
  is reachable as `--ac-chirality` and `--ac-chirality-shells`.
  **Measured 25 October 2026**, and the answer is no. `benchmarks/run_chirality.py` runs the five
  chemotype-split sets under leave-one-chemotype-out, three regularisations by three distance
  grids chosen inside the training part of every fold, with the number of shells held out of the
  search so the signed channels never get more freedom than the kernel they extend. Mean q2 over
  the sets: two-point +0.063, signed +0.082 / +0.095 / +0.108 at one, two and four shells. Every
  paired interval over the five sets contains zero ([-0.028, +0.121] at four shells, better on
  three of five), and **COX2 accounts for +0.187 of the +0.045 mean difference while the other four
  average +0.009**; AChE and BZR are made worse. One set out of five is not a result.
  **And the experiment those sets cannot do was then run on synthetic data**, which is what
  settles it. Twenty molecules with their exact mirror images -- one conformation reflected, so a
  pair differs in handedness and in nothing else and their two-point channels agree to one part
  in 1e15 -- with the activity mixed between composition and the CIP handedness. At w = 0 the
  model reaches q2 +0.97; at w = 1 **no variant learns it**, two-point -0.391 and the signed
  channels -0.34 to -0.37 whatever the shells and even scaled up to half the kernel.
  The reason is measurable and is the real result of C5: the signed channels of a molecule and
  its own mirror image are exact negatives, but between *different* molecules they share nothing
  -- cosine -0.016 for two molecules of the same handedness against +0.016 for opposite, a
  difference of 0.03 against a spread of 0.55, and 0.10 against 0.48 within one scaffold family.
  Handedness is not a direction in this space, so a linear model has nothing to transfer, and the
  two negative results are one result seen twice.
  **Closed, negatively.** The block is correct about a molecule and its mirror image and useless
  for carrying handedness between molecules. Making it useful needs a construction anchored on
  the stereocentre rather than summed over the whole molecule: that is **C7**, opened out of this
  result, and it inherits this item's two measurements as the gate it has to pass before it is
  tried on a real set.
  **The other three-point term, 31 October 2026.** The angle at the centre of a local
  environment, which is the part of a triangle the two-point kernel does not resolve and
  which is not handedness, is built as `cmfqsar/triangles.py` and measured under LP5 below:
  it matches SOAP on the carbon shifts with the fields as channels.
* **C6. A diagnosis of the data set.** Three diagnostics exist in pieces: α at the grid edge, the
  descriptor-only baseline that beat the 3D model on ACE, and the alignment-free baseline. Package
  them as `cmf diagnose`, which says before any modelling whether the frame carries signal, whether
  the series is congeneric enough for a frame to exist, and which of the three routes (aligned,
  topomer, invariant) the set should take. This is also the measurement that papers 3 and 4 share.
  **Done 24 October 2026** (`a980194`): `cmfqsar/diagnose.py`, the `cmf diagnose` command,
  `benchmarks/run_diagnose.py` and a chapter of the manual. Five routes -- aligned, counts,
  autocorrelation, topomer, descriptors -- each choosing its hyper-parameters inside the training
  fold and scored outside it, which costs the aligned model 0.05 on ACE and the topomer route
  0.07 and is the size of the bias that scoring at each route's own best point would hide. Two
  guards it needed: the activity is usually a molecule property, so the descriptor baseline is
  given the answer, and on the corrosion files two laboratory-adjusted columns reconstruct the
  potency between them, which no per-column test can see -- so the outcome is judged as well.
  **Validated by following the advice**, which is the only check that matters for a
  recommendation: diagnose 70 % of a set, build what it recommends, score it on the rest. The
  advice names the best of the five routes on 21 of 39 splits and falls 0.096 short of the best
  on average; always taking the aligned model names it on 12 and costs 0.201. Per set, the correct
  unit, the advice costs 0.105 less (95 % interval -0.259 to +0.019), better on six of thirteen
  sets and worse on four: insurance against a meaningless frame, not an advantage.
  **Corrected 14 November 2026**, found while a tutorial on the command was written. (1) In five
  of the 39 splits the advice was `descriptors` on a corrosion set whose columns read the
  activity; on the smaller training part the leak scored a little below the 0.95 of the guard,
  and its held-out score of 0.96 to 0.99 had been counted as a success of the advice. Without
  those splits: the best route named on 15 of 34, cost 0.109 against 0.136 for always aligning,
  and per set +0.053 [-0.040, +0.189] in place of +0.105. `advice.md` now gives both counts.
  The validation was run again for this; its stored results were one day older than the last
  change of the topomer route, and with all splits the counts are now 20 and 11 (were 21 and 12).
  (2) The invariant route searched six attenuations that its kernel does not depend on and
  reported the first as chosen; it now builds one kernel and reports its width, which is not
  searched. No score of the benchmark changed.
  **The leak guard redesigned, 14 November 2026.** The guard was a threshold on q2, and it
  passed on small sets or with five folds. A survey of the example files showed that no rule
  can sort the columns of a file: the corrosion tables hold the activity in other forms, the
  cyclodextrin tables hold the number of measurements beside the pH and the temperature, and
  the Hammett file holds a second measured constant. So the rule is now that the descriptor
  baseline takes the descriptors computed from the structure and the columns that the user
  names (`descriptors=`, `--descriptors`). The other columns of the file are scored beside it
  as a route `file columns`, which is printed with its gain over the baseline and is never
  recommended. Nine of the thirteen sets have no columns of their own, and their results did
  not change. On the four corrosion tables the descriptor baseline fell from 0.96 to 0.99 to
  +0.15, -0.13, +0.35 and +0.71, and the file columns score 0.97 to 0.99 beside it. The
  validation, run again: no split advises a route that reads the activity; the best route
  named on 16 of 39 splits, cost 0.117 against 0.175 for always aligning; per set
  +0.058 [-0.048, +0.225], better on five sets and worse on five. The gain rests on one set,
  the benzothiazoles (+0.95, where the aligned model falls to R2 -1.26 on one split); the
  mean over the other twelve is -0.02. The reading stays: insurance and not an advantage.
  **Still hand-chosen:** the q2 < 0.1 cutoff below which the command recommends no route at all.
  It is triggered on three of the 39 splits, all of the thiadiazoles (the earlier text of this
  item said never; the stored results have held this advice since 24 October). The validation
  scores such a split as the aligned model. In two of the three no route reached 0.05 on the
  held-out molecules, and in one the aligned model reached 0.33 on nine molecules. Three
  splits of one set cannot set the cutoff.
* **C7. A chirality descriptor anchored on the stereocentre.** Opened and built 25 October
  2026, out of C5's failure. The question C5 was asked -- can a field kernel see handedness -- is still a real
  one: a series in which both enantiomers are measured and differ in potency is an ordinary
  situation in medicinal chemistry, and nothing in this program can model it. What C5 settled is
  only that *its* construction cannot, and why: the signed triple products are summed over every
  triple of atoms in the molecule, so the sign pattern is a property of the whole shape, and two
  molecules of the same CIP handedness are no more aligned in that block than two of opposite
  handedness (cosine -0.016 against +0.016, spread 0.55).
  The construction that could work is local. Around a chiral atom, take the three or four
  substituent directions in a fixed order -- by CIP priority, or by the field weights themselves
  so that the descriptor stays a property of the fields and not of a chemist's convention -- and
  form the signed volume of that small frame, one number per centre per field triple, carried as
  a channel attached to the centre's atom type rather than smeared over radial shells. Two
  molecules with the same configuration at a comparable centre then produce the same sign, which
  is the thing C5's block does not do.
  **Built and gated, 25 October 2026**: `cmfqsar/stereo.py`. Every atom with at least three
  neighbours, the neighbours ordered by their weight in a field, the signed volume of that
  ordered frame; one channel per (ordering field, weighting field), 25 for the five
  physico-chemical fields. A centre whose top three priorities lie within `min_separation` of
  each other contributes nothing rather than a guessed sign, and that guard is not a formality:
  it takes the same-handedness separation from 0.18 to 0.86.
  **It passes both gates, and by a margin.** The cosine between molecules of the same handedness
  is +0.468 against -0.468 for opposite, a difference of **0.935** against a spread of 0.702,
  where C5 manages -0.033. On the synthetic set where the activity is handedness and nothing
  else it reaches **q2 +0.721** where every variant of C5 sits at -0.35; at every mixture from a
  quarter handedness upward it is ahead of the two-point kernel, and at none of it costs little
  (+0.924 against +0.970).
  **On the five real sets it adds nothing**, +0.039 against the two-point kernel's +0.063, which
  is the expected answer and not a disappointment: no set has an enantiomeric pair, so the
  channels carry no signal and their 25 columns dilute the kernel. Off by default, on for a
  series whose stereochemistry varies.
  **What is still open** is the thing neither item can settle from this repository: a real series
  containing enantiomeric pairs that differ in activity. Finding or building one remains part of
  this item, and it is now the only part left.

## D. Fields and kernels (months 3 to 9)

* **D1. Anisotropic atom functions.** The conceptual-DFT study found that isotropic Gaussians on
  atoms cannot represent a Fukui function. Gaussians times first-order polynomials (p-type functions)
  still have closed-form overlaps; one set per atom along the bond directions is the smallest
  extension that can represent a lobe. Repeat the fit-error measurement on the four corrosion series
  with ORCA results, and keep the extension only if the fit error drops and the model notices.
  **Done 26 October 2026: the first condition passes, the second fails, so the extension is
  implemented and not adopted.** `cmfqsar/anisotropic.py` carries the basis (one s and three
  Cartesian p functions per atom per width), the four closed-form overlap blocks, the fitter and
  the kernel; `tests/test_anisotropic.py` holds every overlap against numerical quadrature, which
  is how the formulas were derived, and checks that the s block reproduces the isotropic overlap
  the program already uses to twelve digits. Cartesian p rather than one p along each bond:
  three components span every direction, so the fit chooses the orientation and a bond direction
  is a special case, at the same cost.
  **The fit improves decisively.** On 4 corrosion series with finished ORCA runs
  (101 molecules, valence part of the field, `benchmarks/run_anisotropic.py`): relative error
  **84% -> 64%**, best case 61%
  (fukui_plus on 13_c1c_nH_nn1), and the correlation between the fitted kernel and the exact
  grid kernel +0.920 -> +0.977. The diagnosis the item was built on was right: what
  the isotropic basis lacked is a direction.
  **The model does not notice.** Over 8 series-field pairs the p functions change q2
  of the field alone by **-0.017** (2 of 8 better) and of the field
  added to the five ordinary fields by **-0.004**, for four times the coefficients per
  atom and sixteen times the terms per atom pair.
  **Why, and it is the same reason as for the isotropic fit:** a kernel is an inner product
  between molecules, so an error that falls the same way for every molecule cancels in it. The p
  functions recover the pi lobes above and below a ring; every molecule of a congeneric series has
  a ring in the same place; every field improves by about the same amount and the distances
  between the molecules do not move.
  So by the item's own test the extension is not adopted: the ordinary field machinery still puts
  one isotropic Gaussian on each atom, and the module is there for the case that would earn its
  cost -- a series whose members differ in the shape of a frontier orbital rather than in where
  their atoms are.
  **Not done:** d functions (the next shell, and the first that could represent a quadrupolar
  lobe without a direction); the p-type basis in the ordinary physico-chemical fields, which is
  what adoption would mean; and a series chosen because its SAR *is* orbital shape, which is the
  experiment that could still overturn this.
* **D2. Pharmacophoric indicator fields.** Sybyl-type indicator fields help only above about forty
  molecules because there are many types and each is rare. A vocabulary of six pharmacophore
  features (donor, acceptor, aromatic, hydrophobe, cation, anion) is learnable on small series and
  reads directly as a pharmacophore. Measure on the Sutherland sets against the five fields and
  against the Sybyl indicators, split by set size as before.
  **Done 26 October 2026, and the item is right -- below forty molecules.** `cmfqsar/pharmtypes.py`
  carries the vocabulary, taken from RDKit's `BaseFeatures.fdef` rather than from SMARTS written
  here, and `pharm:<feature>` is a field like `cif:<type>`:
  `FieldSet.create(pharm_features=...)`, `build --pharm` with `--pharm-min` and
  `--pharm-features`, or `--fields pharm:donor,steric`. The weight is an indicator on every atom
  of a matching group -- six for a benzene ring, three for a carboxylate -- and
  `cmfqsar/pharmacophore.py` knows the six names, so the second half of the item is literal: a
  lobe of the `pharm:donor` co-field comes out as a donor feature with its own meaning.
  **The Sutherland sets cannot answer the question the item asks**, which is worth recording
  because the item asks for them: the smallest of the eight has 66 molecules and the
  claim is about series below forty. So the measurement was repeated on the 38 Mittal
  sets, 15 of which are smaller than that (`run_pharmfields.py --mittal`).
  **Below 40 molecules (15 sets):** five +0.342, five + pharm
  **+0.368** (+0.027), pharm alone
  +0.358, five + cif +0.344
  (+0.002), cif alone +0.335. The six features beat
  the Sybyl indicators, and on their own they beat the five physico-chemical fields.
  **At or above 40 (23 sets):** five +0.299, five + pharm
  +0.305 (+0.006), pharm alone
  +0.228, five + cif **+0.345**
  (+0.047), cif alone +0.321. The order reverses, and
  the eight Sutherland sets agree with this half (+0.023 for cif against
  +0.012 for pharm).
  **The mechanism is not the one the item gave.** It blamed the rarity of individual Sybyl types,
  but `--cif-min` was already dropping those: 11 of 14 types are kept on these
  sets and the median coverage of what is kept is 88%, against 70% for a
  pharmacophore feature. What changes with set size is molecules per field --
  3.4 per Sybyl field below forty against
  6.4 per pharmacophore field, 8.9 against
  20.9 above. At three molecules per field no vocabulary can be
  estimated however common its members are; at nine the more descriptive one wins because it is
  more descriptive.
  **Not done:** the definitions are RDKit's and have not been compared with another program's;
  features are assigned on the molecule as it stands, so a cation or anion depends on how the file
  was protonated; and nothing uses the features' *centres*, which is what a pharmacophore search
  would match -- here they are atom weights like any other field.
* **D3. A cheap quantum stage.** ORCA takes two to three minutes per molecule serially, so the
  quantum fields have been tried on a few series only. GFN2-xTB through `tblite` gives charges and
  Fukui indices in seconds, which makes a quantum stage on all 86 sets feasible. The Hammett
  result says where to expect a gain (resonance) and the corrosion result says where not to; the
  question is whether the 86 sets contain any series of the first kind.
  **Done 27 October 2026, and the answer is yes for a minority of series.** `cmfqsar/xtb.py`
  and `examples/xtb_atom_properties.py`. One call of xtb per molecule
  (`--gfn 2 --vfukui`) gives the GFN2 partial charge `q_xtb`, the atomic polarisability
  `alpha_xtb` and the condensed Fukui indices, cached per molecule, failures reported and
  skipped, the geometry never relaxed unless asked. The Fukui names mean exactly what
  `cmfqsar/orca.py` means by them -- a test runs the three charge states separately and checks
  that xtb's printed f+ is q(N) - q(N+1) of its own charges -- so one `prop:` field can be
  filled by either program; `q_xtb` carries a name of its own because a tight-binding
  population is not a Hirshfeld charge. What is deliberately not computed is the ionisation
  potential and the electron affinity: the energies xtb prints for the ionic states of a Fukui
  run are electronic energies, not total ones, and `--vipea` needs a different Hamiltonian,
  which would describe one molecule with two methods. 19 tests.
  **Measured** by `benchmarks/run_xtb.py` in three stages. *Cost:* on the 40 molecules ORCA was
  run on here, **0.25 s** per molecule against **360 s**, a factor of 1437, both including the
  ionic states. The premise of the item holds. *Agreement:* over every atom of 101 corrosion
  molecules that have both, the charges correlate at +0.95 with the Hirshfeld ones, the dual
  descriptor at +0.78, f+ at +0.78 and f- at +0.71. *Gain:* over **52 series of 3511
  molecules** -- the eight Sutherland sets, the Hammett sets and the FEP collections, every
  series with at least 15 molecules -- the three reactivity fields added to the five
  physico-chemical ones raise q2 beyond the bootstrap interval of rule 4 on **7 series** and
  lower it on 1, where a 95% interval would be cleared by about 1.3 of 52 by chance. The median
  change is +0.014. The largest gains are tnks2 +0.181 [+0.061, +0.330], thrombin with the nozob
  ligands +0.129 [+0.025, +0.238], mcl1 +0.092 [+0.020, +0.164], ACE +0.067 [+0.033, +0.107],
  the symmetrised Hammett set +0.040 [+0.023, +0.058] and DHFR +0.042 [+0.026, +0.059] on 361
  molecules. The Hammett sets were the positive control and they gain, which is what the item
  predicted.
  *Measured again 14 November 2026* for the three Hammett files, after the SF5 record was
  repaired: the symmetrised set gains +0.029 [+0.019, +0.041] and the ensemble set
  +0.023 [+0.013, +0.034] with the reactivity fields. The counts of series ahead and behind and
  the median change are unchanged.
  **What this settles.** A quantum field helps a minority of series and costs the rest a little,
  and the cheap stage is good enough to find which. That could not be known before, because the
  expensive stage could not be run on more than four series.
  **Not done:** the 46 FEP series with fewer than 15 molecules, which cannot carry a 10-fold
  cross-validation; the application has no dialog for xtb as it has for ORCA; a solvent model
  (`--alpb` is implemented and was not measured); and the per-atom polarisability `alpha_xtb` is
  written but was not put in a field of its own in the comparison.
* **D4. Protonation and tautomer ensembles.** The corrosion series in HCl are modelled in one
  protonation state. The mean-map kernel needs only bilinearity, so an ensemble over protonation
  states weighted by pKa is the same mathematics as a conformer ensemble; but `ensemble_fields` in
  `cmfqsar/fields.py` tiles one atom list over the members (`atoms_per_conformer`), and the atom
  contributions and the GUI read it that way. Generalise the builder to members with their own
  atoms, with a conformer ensemble as the special case that must reproduce the present numbers
  exactly, then measure on `examples/corrosion_hcl` against the single state.
  **Done 26 October 2026. The builder works, the ensemble does not pay here, and the reason is the
  pKa model rather than the ensemble.** `combine_members` in `cmfqsar/fields.py` builds one field
  from members that have their own atoms, with `member_sizes`, `member_atom_map` and `member_kind`
  beside the `atoms_per_conformer` the conformational case keeps; `per_atom` follows the map and
  `unmapped_share` reports what it could not place, so nothing is lost silently. A test asserts
  the gate the item sets: a conformational ensemble built through the general builder reproduces
  the tiled one atom for atom and kernel for kernel. `cmfqsar/protonation.py` enumerates the
  states with Dimorphite-DL's patterns and weighs them by the Henderson-Hasselbalch fraction at
  each site's regression pKa, on the molecule's own heavy-atom geometry, so an aligned series stays
  aligned; `cmfqsar/tautomers.py` does the same for tautomers. `build --ph 0`, `--tautomers score`.
  **Measured on all 23 series of `examples/corrosion_hcl` (997 molecules), same fields,
  grids, folds and scaffold alignment as `run_corrosion.py`:** the state the file gives
  +0.324, the likeliest state by pKa +0.260, the pKa-weighted
  ensemble +0.261, the tautomer mean +0.314. The file's
  state is best on 13 of the 23 series.
  **Two numbers explain that.** At pH 0 only 1% of the molecules
  are a real mixture -- a pKa two units from the pH settles the question -- so the averaging itself
  is worth +0.001 and the whole difference is the choice of state.
  And that choice is wrong more often than the curator's: the likeliest state by pKa carries the
  file's charge for 52% of the molecules, with a mean charge of
  +1.57 against +0.77, because
  independent sites protonate a second and a third basic nitrogen that would not both carry a
  proton. **Nor is it the lack of mixtures.** The same measurement at pH 3, where
  83% of the molecules are mixtures with 3.0 states on average, gives
  +0.324 for the file's state, +0.255 for the likeliest and +0.246 for the ensemble --
  -0.009 for the averaging itself. The ensemble mathematics is sound and cheap; the pKa input
  is what fails.
  **Not done:** the two kinds of ensemble cannot be combined with a conformational one (the program
  refuses rather than build the product); site-site interaction is ignored, which is exactly the
  error the mean charge shows; the pKa values cannot be replaced from the command line, so a set
  with measured pKa values cannot yet be modelled with them (the tautomer path does accept given
  energies); the tautomer weights are an assumption, not populations, and would need the energies
  D3 would give; and neither option is in the GUI, only on the command line.
* **D5. Learned increments.** The two parameterisations differ by 0.20 in q² on AChE, which says
  the hydrophobic and hydrogen-bond increments are not settled. Fit the per-type increments jointly
  with the model (gradient of the cross-validation loss through the kernel, with the published
  increments as the prior and a penalty on the distance from them), and ask the only question that
  matters: do increments learned on one set transfer to another? If they do not, the result is that
  the increments are a per-set nuisance parameter and the plan says so.
  **Done 26 October 2026, and they do not transfer: the increments are a per-set nuisance
  parameter.** `cmfqsar/learnincrements.py` uses the one property that makes this affordable: an
  increment gives every atom of a type the same weight, so the kernel is a quadratic form in the
  increments and the tensor of overlap integrals summed over type pairs does not depend on them.
  It is built once per attenuation (25 types on these sets, the largest tensor 380 MB),
  every candidate kernel is one contraction, and the gradient of the cross-validated squared
  error -- the number the model is selected on, with the bias term of Eq. 12 -- is exact through
  the fold solves and the cosine normalisation. Tests compare each link with finite differences
  and the quadratic form with the kernel the program builds the ordinary way. `build
  --learn-increments`, `--increments FILE`, `--save-increments FILE`.
  **Measured on the eight Sutherland sets, on their published train/test split:** published
  increments q2 +0.596 and R2pred **+0.383**; fitted on the set
  itself q2 **+0.816** and R2pred +0.310; fitted on another set and
  transferred here +0.363, the best of the seven donors
  +0.449. Fitted increments predict better than the table on 2
  of the 8 sets, transferred ones on 3. The best-of-seven column is picked
  with the test set in hand, so it is an upper bound rather than a rule.
  **The fitted vectors do not agree with one another**, although every fit starts from the same
  table: the mean cosine between two sets' fitted increments is +0.89
  (hydrophobic), +0.72 (acceptor), +0.54 (donor), and those figures
  are generous because every fit starts from the same table. The fit moves the two hydrogen-bond
  fields much further than the hydrophobic one (+0.99, +0.86,
  +0.70 mean cosine with the published values), which is where the two published
  parameterisations differ most. How far a set moves them does not predict what it loses:
  the correlation between the two over the eight sets is -0.25.
  **Two things the measurement needed.** Only the relative increments of a field are identifiable,
  because a cosine-normalised kernel does not change when they are all multiplied by the same
  number; the fitted values are reported at the published length, which changes no kernel. And the
  penalty cannot be chosen on the cross-validation being minimised, which always prefers the
  freest fit, so it is chosen on training molecules the fitting does not see (the chosen values
  range over 0.3, 30, 300 across the sets).
  **Not done:** the fit is at one attenuation and ridge, the ones the published model selects, not
  jointly with them; the increments of the steric and electrostatic fields are not fitted; and
  nothing in the GUI fits them.
* **D6. Per-field widths.** Follows from B4: once the evidence selects hyper-parameters, α per field
  is five numbers instead of one, and the co-fields become sharper for the field that needs it.
  **Done 25 October 2026, and the answer is no**: `cmfqsar/perfield.py` and
  `--alpha-search per-field`, a coordinate descent on the evidence over one α per field, starting
  from the best shared width. It is affordable for the two reasons B4 promised — the per-field
  kernels are independent, so every one of the 5⁵ assignments is assembled from the matrices the
  shared grid already built, and a candidate costs one factorisation — and it costs a few hundred
  factorisations in practice.
  **Measured on the eight Sutherland sets**, five 70/30 splits each: the descent gains **+2.6 in
  log evidence on every one of the 40 splits**, moves **3.5 of the 5 widths** on average, settles
  on widths that read correctly (steric sharpest at mean α 2.33, donor widest at 1.16) — and
  changes external prediction by **−0.001 R²pred**, 95 % interval [−0.020, +0.018], ahead on four
  of eight sets and on **20 of 40 splits**. The correlation between what a split gained in
  evidence and what it gained in R²pred is **−0.07**.
  So the item is implemented and the hypothesis behind it is refuted: the extra freedom is real,
  the criterion prefers it, and the held-out molecules show no difference. Read together with B4 — where
  two criteria disagreed about the shared width and predicted equally well — this says the
  attenuation surface is flat around its optimum, and that the search is not what decides a CMF model's
  accuracy. The flag stays for asking the question of a new series; it is not a default,
  and nothing else in the plan should be built on the assumption that a finer α grid helps.
  The co-field half of the item is untouched: whether a per-field width makes a co-field easier to
  read is a question about interpretation, not accuracy, and it needs visual judgement rather than a
  benchmark.

**Molecular dynamics as the source of the ensemble (D7 to D10).** The fourth-dimension study used
conformations generated from one input pose, and its verdict is that none of five routes beats one
well-chosen conformation. A trajectory is a different kind of ensemble: its frames are already
Boltzmann-sampled, it holds induced-fit poses when the ligand was simulated in the receptor, and
it carries solvent. Nothing in the formalism needs a single conformation: the kernel is bilinear in
the fields, so a time-averaged field enters it as exactly as a minimised one, and the ensemble
mode, the multi-instance weighting (`cmfqsar/mil.py`) and `charge_model="file"` already accept
frames, weights and force-field charges. What is missing is the reader, and the measurement that
says whether a trajectory does what a generated ensemble could not.

* **D7. A trajectory reader.** One function that takes a topology and a trajectory (XTC, DCD,
  NetCDF, through `mdtraj` or `MDAnalysis` as an optional dependency, in the same way as ORCA and
  xTB), strips solvent and ions, superimposes the frames on the binding-site backbone when there is
  a receptor and on a common core otherwise, subsamples by RMSD clustering to a few dozen
  representatives, and returns one RDKit molecule with the frames as conformers, the frame
  population as `conformer_weights` and the force-field charges as a per-atom property. Weights
  are the cluster populations, never Boltzmann factors of the frame energies: an equilibrated
  trajectory has sampled the distribution once, and weighting it again squares it. The kernel
  costs k² atom-pair integrals for k frames per molecule, which is why the subsampling is part of
  the reader and not left to the user. `max_conformers` and the RMSD pruning in
  `cmfqsar/conformers.py` do the rest once the frames are loaded.
  **Done 27 October 2026.** `cmfqsar/trajectory.py` and `examples/trajectory_ensemble.py`.
  `read_trajectory` is the one function the item asks for and does the five steps in order:
  read through mdtraj or MDAnalysis (XTC, DCD, NetCDF, TRR, multi-model PDB), strip the solvent
  and the ions, superimpose every frame on the binding-site backbone when the topology holds a
  receptor and on the ligand itself when it does not (the result says which), thin the frames by
  leader clustering with the radius raised until the cap is met, and return one RDKit molecule
  whose conformations are the representatives and whose `conformer_weights` property is their
  cluster populations. The weights are populations and never Boltzmann factors, for the reason
  the item gives; a test checks that no energies are written, so none can be used by mistake.
  Force-field charges are written as `q_mm` where the topology carries them. The script writes
  an SDF of one record per conformation under one title, which `--ensemble-by name` collapses
  again, so the whole path from a trajectory to a fitted ensemble model is one command line.
  44 tests, on trajectories the tests build themselves, so they need no simulation package and
  no downloaded data.
  **Measured** by `benchmarks/run_trajectory.py`, on what belongs to the reader rather than to
  D8. *The two readers agree*: on 36 trajectories read by both, the largest difference in any
  coordinate is 4e-7 A, so which one is installed does not change a result. *The superposition
  works*: a system whose frames differ by nothing but a rigid rotation collapses to a single
  conformation, which is the test that would fail if the binding-site fit did not. *The
  thinning* trades accuracy for time in a straight line with no free radius: over 36 molecules
  of 60 frames the joint kernel is 1.0e-02 from the all-frames one at 0.25 A (34 conformations
  kept, 87 s), 4.7e-02 at 1 A (21 kept, 44 s) and 1.2e-01 at 3 A (2 kept), against 176 s for all
  sixty. *The cost* follows the square of the number kept: 27 times as many conformations is 658
  times the kernel time against 734 for an exact square, which is why the thinning is inside the
  reader.
  **Corrected 28 October 2026 by D8, which found two faults in this reader.** Both would have
  produced a confident false negative there. The superposition had **no common frame**: each
  trajectory was fitted to its own first frame, which is that run's equilibrated protein, so
  several trajectories of one series came back in as many frames as there were molecules;
  `read_trajectory` now takes a `reference`, the one structure every run was built from, and
  checks atom by atom that it describes the same protein. And **periodic images were ignored**:
  a trajectory is written with every atom wrapped into the cell, so a ligand that crossed a face
  appeared a box length away -- 17 of 25 mcl1 ligands looked 58 A from their crystal poses, all
  at the same distance, which is the box size and not chemistry. `make_whole` puts a split
  molecule back together and `reimage` brings the ligand to the image beside the protein, both
  before anything is fitted, and both are tested on constructed cases. With the two fixed the
  ligands sit 0.93 A from their crystal poses in the median, which is what a 2 ns simulation of
  a bound ligand should give. 48 tests.
  **Not done:** a dialog in the application, and a reader for a trajectory too large to hold in
  memory (the stride is the only control over that today).
* **D8. The measurement.** Short ligand-in-pocket simulations (a few nanoseconds each, GAFF or
  OpenFF through OpenMM) on one FEP set with a crystal pose for every ligand, so that the
  curated frame is known. Three comparisons on the same folds, with intervals: the crystal pose
  alone; the trajectory mean field, uniform over clusters; the multi-instance fit over the
  clusters. The first is the ceiling the fourth-dimension study never had, because its ensembles
  were built from one pose. The second question is whether the receptor frame removes the
  alignment problem for a flexible series: `mittal/AMPH1` (H) is the test case if the first set
  shows anything, since its 3.2 Å superposition error is what a shared receptor frame would
  remove. If the trajectory mean does not beat the crystal pose, the result joins the verdict in
  the README and D9 and D10 are not built.
  **Done 28 October 2026, and the answer is no.** `cmfqsar/md.py` builds and runs one
  ligand-in-pocket simulation, `examples/make_md_trajectories.py` is the whole recipe from the
  entry code to the ensemble file, `benchmarks/run_md.py` is the comparison and
  `examples/md/mcl1_md.sdf` is the data it needs, so the table rebuilds on a machine with no
  simulation software.
  **What was run.** The 25 ligands of `examples/openff/mcl1.sdf` in the site of PDB entry 4HW3,
  2 ns each at 300 K and 1 bar after 200 ps of equilibration with the alpha carbons restrained,
  GAFF-2.11 with AM1-BCC charges, Amber ff14SB, TIP3P water and 0.15 M of ions. 20,284 atoms,
  658 ns/day on one consumer GPU, 351 s per ligand including the charges. Two deviations from
  the item's wording, both deliberate: the **whole protein** rather than the trimmed pocket of
  `examples/pockets/`, because every cut leaves a broken peptide bond that preparation turns
  into a charged terminus; and **only the chain lining the site**, because 4HW3 holds twelve
  copies of Mcl-1. The ligands stayed in their poses -- 0.93 A from the crystal pose in the
  median, 1.39 A at worst -- so all 25 are kept and the measurement is about an ensemble around
  a correct pose rather than about finding a pose.
  **Measured.** Six models, same molecules, same folds, same grids, each against the crystal
  pose with the interval of rule 4: the crystal pose **+0.575**; generated conformations +0.556
  (-0.019 [-0.271, +0.279]); the trajectory with clusters equal +0.391 (-0.184 [-0.526,
  +0.136]); by population +0.180 (-0.395 [-0.830, -0.053]); multi-instance +0.463 (-0.112
  [-0.384, +0.169]); and, as a control on the method rather than the science, the same frames
  with each trajectory in its own frame +0.277.
  **What it settles.** No reading of the trajectory beats the crystal pose. The best is
  indistinguishable from it and the population weighting is behind it beyond the interval. The
  control says this is not about molecular dynamics in particular: generated conformations
  change nothing either, which reproduces D6's fourth-dimension result on a set where the pose
  is known. Around a pose that is already right, averaging over the ligand's motion adds no
  information and weighting that average badly subtracts some. The multi-instance search chose
  beta = 0, the plain ensemble, so no frame was worth singling out. **Therefore D9 does not
  follow from this result**, which is what the item said; D10 was built earlier on conformer
  ensembles and its own verdict stands.
  **Two findings about the method, not the question.** How the clusters are weighted matters
  more than whether the trajectory is used: equal weights and weights by population differ by
  0.211, which is larger than the 0.184 between the better of them and the crystal pose. That
  contradicts the physical argument for population weights in `cmfqsar/trajectory.py` and the
  contradiction is reported rather than resolved. And the common frame is what makes any of this
  measurable: 0.114 of q2 is lost when each trajectory is fitted to its own first frame instead
  of to the one structure every run was built from, a misalignment of a few tenths of an
  angstrom. A field kernel notices less than part C is about.
  **Two faults in D7's reader were found by this item and fixed**, both of which would have
  turned into a confident false negative: the superposition had no common frame across
  trajectories, and periodic images were ignored, which made 17 of 25 ligands appear 58 A -- one
  box length -- from their poses. `read_trajectory` now takes a `reference`, and `make_whole`
  and `reimage` undo the wrapping before anything is fitted; both are tested on constructed
  cases. 48 tests for the reader.
  **Two more sets, 29 October 2026, and the answer is not the same on every set.** The
  trajectories built for D9 cover two further free-energy sets, so the same five models were
  measured on them with no new simulation: **p38**, 29 ligands in PDB entry 3FLY, and **hif2a**,
  36 ligands in 5TBM. One ligand of hif2a has no trajectory, because its charges could not be
  computed, so 36 of 37 are compared.
  **p38**, crystal pose +0.261: conformations +0.082 (-0.178 [-0.414, +0.182]), clusters equal
  +0.239 (-0.022 [-0.310, +0.299]), by population +0.091 (-0.169 [-0.402, +0.181]),
  multi-instance +0.455 (**+0.195 [-0.133, +0.522]**, beta = 1).
  **hif2a**, crystal pose +0.342: conformations +0.311 (-0.031 [-0.246, +0.433]), clusters equal
  +0.471 (+0.129 [-0.076, +0.365]), by population +0.534 (+0.192 [-0.068, +0.561]),
  multi-instance +0.520 (**+0.178 [+0.003, +0.465]**, beta = 0).
  **What that changes.** On mcl1 no reading of the trajectory was ahead of the crystal pose. On
  these two the best reading is about +0.19 ahead, and on hif2a one reading clears the interval.
  So "the answer is no" was a statement about mcl1 and not about the method, which is what one
  set can say. It is also the first time the multi-instance search chose a beta above zero: on
  p38 it chose beta = 1, so the model did concentrate the weight on some frames.
  **What the three sets support together is weak, and the item says so.** Nine readings of a
  trajectory were compared with their crystal pose over the three sets and one of them clears
  its interval, with the near edge +0.003 from zero, which is about what nine comparisons produce
  on their own. That one reading is also the uniform ensemble: at beta = 0 the multi-instance
  fit weighs every conformation alike, and "clusters equal" on the same set reaches +0.129
  [-0.076, +0.365] and does not clear. The two are the same model.
  **What separates them is where the kernel is normalised**, measured with `--normalisation` at
  one attenuation and one lambda on all three sets, because a result rests on it: the ensemble
  path normalises the kernel of the whole ensemble, the multi-instance path normalises every
  conformation and then averages. The gap between the two paths is 0.019 to 0.049 of q2 and
  falls to 0.002 to 0.015 when the normalisation is switched off, so most of it is the
  normalisation; up to 0.015 is left over, so not all of it. Both places are defensible, which
  is why a gain of this size can come from the choice alone.
  **Where that left the gate.** Read as the best of three readings, the gate of this item was no
  longer a plain no: on hif2a some reading was ahead beyond the interval, weak as that reading
  is. The paragraph after the next one fixes the reading in advance instead, and closes the gate
  as a no again. D9 was built in any case, at the author's instruction, and failed on its own
  evidence -- two readings of its definition sweep were written down beforehand and both failed
  on a set they were not read from -- so nothing here changes anything about D9.
  **The own-frame control on all three sets, 29 October 2026, and it does not say what one set
  said.** The control reads the same frames with each trajectory superimposed on its own first
  frame instead of on the one structure all the runs of its set were built from, so every ligand
  sits in a frame of its own. It now exists for the two new sets as well, built from the
  trajectories already on disk, and the change it causes has an interval of its own, taken
  against the common-frame ensemble on the same molecules and with the same weighting:
  **hif2a** +0.471 to +0.297 (**-0.175 [-0.391, -0.020]**), **mcl1** +0.391 to +0.277 (-0.114
  [-0.386, +0.081]), **p38** +0.239 to +0.368 (+0.129 [-0.207, +0.369]).
  **Only hif2a loses beyond the interval.** On mcl1 the drop of 0.114 reported above does not
  clear the interval, now that the control has one; on p38 the own frame reads 0.129 *higher*
  than the common one. So the sentence above -- that the common frame is what makes any of this
  measurable -- was a reading of one set, and these three do not support it as a statement about
  the method. What an alignment of a few tenths of an angstrom is worth is decided set by set
  here. On p38 the control is also +0.107 [-0.351, +0.498] above the crystal pose, which is one
  more reason to read the gains of that set with care: there a reading built to be wrong does no
  worse than the pose it was meant to lose to.
  **The control is kept out of the counting.** It is not one of the nine readings compared with
  their crystal pose, and a set is not counted as ahead because the control clears an interval;
  `CONTROLS` in `benchmarks/run_md.py` is what leaves it out, with a test for each. A reading
  built to be wrong must make the evidence look neither stronger nor weaker than it is. An
  own-frame run also no longer overwrites `examples/md/provenance.json`, which describes the
  common-frame ensemble and not this control.
  **One reading fixed in advance, 29 October 2026, and it answers the item: no gain.** Every
  number above is the largest of three readings of the same frames, which is what makes a single
  interval at the edge of zero so weak. The three sets are therefore read once more with one
  reading, the plainest: the trajectory with every conformation weighing the same. It contains
  no choice -- there is no weighting to pick and no beta to search -- and it is not the largest
  gain on any of the three sets, so the rule does not name a winner. **hif2a** +0.342 to +0.471
  (+0.129 [-0.076, +0.365]), **mcl1** +0.575 to +0.391 (-0.184 [-0.526, +0.136]), **p38** +0.261
  to +0.239 (-0.022 [-0.310, +0.299]). None of the three clears its interval.
  **Combined over the three sets: -0.006 [-0.157, +0.163]**, over 90 molecules, each set
  weighted by the molecules it contributes and the molecules resampled inside their own set
  because three targets do not share an activity scale. So a trajectory ensemble around a
  crystal pose is worth nothing once the reading is fixed first, and the interval is now narrow
  enough to say so rather than to leave it open: 0.32 of q2 wide over 90 molecules, against 0.66
  on the 25 molecules of mcl1 alone. **This is the reading the item should be read as giving, and the gate is a no.** The
  +0.003 edge on hif2a is what choosing the best of three readings produces.
  **What this is not.** It is not a pre-registration: the sets had been measured before the rule
  was written down, and no rule written afterwards undoes that. What it avoids is the other
  fault, deciding which of several readings to believe after seeing which one won. The
  attenuation and lambda are still chosen by cross-validation inside every model, which the
  crystal pose gets in the same measure, so that choice is not what separates the columns. The
  combined number pools three targets, which is why the three sets are also given on their own.
  **A set whose poses are not known, 29 October 2026, and the ensemble is worse there rather
  than better.** Every number above starts from a crystal pose, which the item itself names as
  the gap. mcl1 was therefore turned into the other case without a new set:
  `examples/make_docked_poses.py` poses every ligand while it is held out. The pose is destroyed
  -- a random rigid placement within 2 A of the site and a uniformly random orientation -- and
  then the pocket docking of C3 puts it
  back where the receptor's own fields prefer it, with no model, no activity of its own and no
  crystal frame of any kind, which is the protocol C1 defines. Each ligand was then simulated
  from the pose that was found, 2 ns on the same receptor frame as everywhere above, and read in
  the same three ways.
  **What the posing produced is two groups rather than a spread.** The 25 poses sit a median
  1.12 A from the crystal poses, but the median hides the shape: 14 ligands are within 1.3 A,
  and on the other 11 the docking missed the site, 4.0 to 8.3 A away. So this test is harder
  than its median suggests, and a reading of it is also a reading of how often that docking
  fails.
  **That docking has since been fixed (C1, 30 October 2026).** Missing the site on 11 of 25 was
  the bounded restart and not the scoring function: with 20 restarts from any orientation all 25
  mcl1 ligands come back within 2 A of their crystal poses, on two seeds. The poses used here are
  the old ones, so every number in this paragraph and the next three is about them. Re-posing the
  set and simulating from the better poses is 3.4 hours of one consumer GPU and has not been
  done.
  **Measured**, every model against the pose a modeller would actually have -- the one that was
  found -- and then against the crystal pose as the ceiling: the crystal pose +0.575; the
  **found pose +0.402** (-0.173 [-0.567, +0.144] against the crystal pose, which does not clear
  the interval); the trajectory from it with **clusters equal -0.040** (-0.442 [-1.461, +0.272]
  against the found pose, -0.615 [-1.470, -0.107] against the crystal pose); by population
  +0.024 (-0.378 [-0.833, +0.185]); multi-instance -0.012 (-0.413 [-1.134, +0.198], beta = 1).
  **What it settles: the ensemble does not cover for a pose that is wrong.** It is 0.44 of q2
  below the single pose it started from, and it is below the crystal pose beyond the interval,
  which the found pose itself is not. A pose error of a median 1.12 A costs 0.173 of q2; two
  nanoseconds of motion around those poses cost 0.442 more. The multi-instance fit chose
  beta = 1 here, which is the second time it put weight on some frames rather than none, and it
  did not recover the loss. Read strictly, the comparison against the found pose does not clear
  its own interval, because 25 molecules and an ensemble this scattered make a wide one; the
  statement that does clear its interval is the one against the crystal pose. Either way the
  direction is the opposite of the one this item expected, so the gap is answered and not left
  open.
  **Did the simulation repair the pose?** Partly, and not in a way the model could use. The
  nearest kept conformation of a ligand is a median 0.79 A from its crystal pose, against 1.12 A
  for the pose the run started from, but the nearest of 11.4 conformations is a smallest of
  several and not a repair, and the middle conformation sits at 1.51 A, farther out than the
  start. The 11 ligands the docking placed wrongly did move in, from a median 5.17 A to 3.70 A,
  and none of them came back under 2 A in 2 ns; the 14 that started near drifted out a little,
  from 0.95 A to 1.21 A. The cost was 3.4 hours of one consumer GPU for the 25 simulations and
  232 s for the measurement.
  60 tests for this item.
  **Not done:** one force field and one length on all three sets; poses that are not known on a
  second set, and the same measurement at the poses the corrected docking finds, since the result
  above is as much about the old docking as about the ensemble; why the own frame costs q2
  on hif2a and not on the other two, which is a question about the sets rather than about the
  method; a combined estimate that treats the sets as a sample of
  targets rather than weighting them by size; and the flexible-series question the item names,
  `mittal/AMPH1`, which the item made conditional on a set showing something and which the
  best-of-three reading permits but this one does not support.
* **D9. Solvent as a field.** The 2015 indicator-field formalism accepts any continuous density,
  and a water occupancy map from the trajectory is one. Fit the occupancy by Gaussians on a grid
  of hydration sites (the fitting machinery of `cmfqsar/probes.py` does this for probe fields) and
  add it as a sixth field with its own mixing coefficient, so that the co-field says where
  displacing or keeping a water helps. It is the first CMF field that is not centred on an atom of
  the molecule, which is what D4's `combine_members` builder, now in place, allows.
  **Done 28 October 2026, against the gate of D8, at the author's instruction.** D8 said this
  item does not follow if a trajectory does not beat the crystal pose, and it did not. It was
  built anyway because the quantity is not the same one: D8 averaged the *ligand's* motion into
  a mean field, while this uses the trajectory for something the ligand's field cannot express
  at all, namely where the water sits. The measurement below is therefore its own, with the five
  fields as the reference of rule 1 rather than anything inherited from D8.
  **What it is.** `cmfqsar/solvent.py`. For every point of a grid around the ligand, the share
  of frames in which a water oxygen lies within 1 A of it: an occupancy in [0, 1] whose reading
  needs no normalisation, with bulk water at about 14% of it. The peaks above 50% are taken
  greedily, strongest first, no two closer than 2.4 A, so a site is a place a water occupies and
  not a cluster of molecules; the coefficients are then fitted to the whole map by a
  **non-negative** least squares rather than read off the peak heights, because an occupancy
  cannot be negative and a negative coefficient would read as a place water avoids. The result
  is an ordinary `MoleculeFields` whose atoms are hydration sites, so the existing kernel code
  takes it unchanged -- the same arrangement `cmfqsar/fluctuation.py` uses for D10. It cannot
  share a table with the molecule's own fields, because a table holds one set of atoms and a
  hydration site is not one of the molecule's, so it is a block of its own mixed in with one
  coefficient. On mcl1 it gives 7.8 sites per ligand, from 4 to 12, the strongest averaging 73%.
  30 tests, the two that matter being that a water held at a known place in every frame raises a
  site there within 1 A and that a water which moves every frame raises none.
  **Measured** by `benchmarks/run_solvent.py`, every model at its own best attenuation so that
  the reference is not held back by a choice made to suit the water: the five fields alone
  **+0.575**, the five fields and the water +0.560 (**-0.015 [-0.178, +0.186]**), the water
  alone +0.263, random sites alone -0.028, one shared set of sites alone -0.138.
  **What it settles, and it is not nothing.** The water field does not improve the model, and
  the interval is too wide for 25 ligands to show a small gain either way. But the water field
  **on its own** reaches +0.263 while both controls are below zero, which is what a block that
  cannot tell the ligands apart must give. So at this definition of a site, where the water sits
  does carry information about activity; it is information the ligand's own fields already
  carry, since adding it gains nothing. That is a sharper statement than D8's gate anticipated,
  and it is the reason the item was worth building against the gate.
  **How much the definition decides, 28 October 2026**, measured with `--sweep` over the two
  numbers that define a site -- the share of frames a point must be occupied and how close two
  sites may be -- because neither follows from anything. The two conclusions come apart. *The
  first is firm:* of the sixteen definitions that leave every ligand a site, none beats the five
  fields beyond the interval and none falls behind, the change running from -0.130 to +0.087.
  *The second is not:* the water alone runs from **-0.124 to +0.607** and is not positive at
  three of the sixteen. The sensitivity has a direction -- averaged over the spacings the water
  alone goes 30% +0.080, 40% +0.052, 50% +0.197, 60% +0.568 -- so the signal sits in the few
  places a water really occupies and weakly occupied points dilute it. At the strictest
  threshold that still leaves every ligand a site, 60% with 3.6 sites per ligand, the water
  alone reaches +0.554 to +0.607 against a control of -0.096 to -0.055, at all four spacings.
  **Two cautions the sweep itself produced.** At the loosest definition tried, 30% occupancy and
  3.6 A spacing with about 25 sites per ligand, the **random-site control reaches +0.438 against
  -0.022 for the measured sites**: a block of two dozen plausible numbers carries what a block
  of two dozen random numbers carries, so a claim about positions is only worth making where the
  control is beaten. And +0.607 is the largest of sixteen values tried on 25 molecules after
  seeing them and is not an estimate of anything; the defaults, 50% and 2.4 A, were fixed before
  this was measured and are left alone. One fault of mine was found on the way: a site's
  coefficient is fitted against Gaussians of one width, and the stored file fixed that width at
  0.5 whatever width the kernel then used, so the file now carries a coefficient for every
  attenuation of the grid and the two tables agree where they overlap.
  **The co-field** over the sites is in the table: the sites of every ligand gathered into
  places, each with the weight the block puts on it, positive for more water and negative for
  less. Under rule 5 it is a display tool, because the block does not improve the model.
  **A held-out second set, 28 October 2026, and the pre-registered claim failed.** The strict
  end of the mcl1 sweep was the largest of sixteen values tried, so it was put to a test that
  could fail: the definition was fixed at **60% occupancy and 2.4 A** before anything was run,
  the protocol was left unchanged, and the whole chain ran on **p38** -- 29 ligands, receptor
  3FLY, one chain of 3,113 atoms, 67,423 atoms solvated, 273 ns/day, 13 minutes a ligand, all 29
  ligands keeping their poses. At that definition the water alone reaches **-0.043** against a
  random-site control of **+0.002**: nothing at all, where mcl1 gave +0.554. The number did not
  transfer and would have been wrong to quote.
  **The sweep on p38 explains it and finds what mcl1 did not.** At 60% p38 keeps **11.4 sites a
  ligand** where mcl1 kept 3.6, because its site holds far more ordered water, so the same share
  of frames is a much looser filter there. At **70%**, leaving 6.3 to 6.7 sites, the water alone
  reaches **+0.312 to +0.341** against controls near -0.02, and the mixture reaches +0.536 to
  +0.560: **+0.276 [+0.037, +0.560] to +0.299 [+0.063, +0.593]** against the five fields, which
  **clears the interval** at all four spacings. Those are the only definitions anywhere in this
  item where a water block has cleared it, and they also overturn the first conclusion as a
  general statement: on mcl1 no definition beat the five fields, on p38 four do.
  **What the two sets appeared to agree on, stated as a count rather than a threshold.** The
  threshold looked like a proxy for how few sites survive, and the proxy is target-specific. In
  terms of the count, both sets appeared to say the same: the water field carries something where
  the definition leaves roughly four to seven strongly occupied sites a ligand (mcl1 +0.554 at
  3.6, p38 +0.312 to +0.341 at 6.3 to 6.7) and nothing where it leaves ten or more. That was
  formulated after seeing both sets, so it was a hypothesis with two observations behind it and
  no estimate.
  **A third set, with the definition fixed as a count, 28 October 2026, and the hypothesis
  failed.** A count is testable where a threshold is not, because a count means the same thing
  on two targets. The definition was written down before anything was run: the **five most
  occupied sites a ligand**, an occupancy floor of 30% so that the count and not the floor
  decides, and the module's spacing of 2.4 A. The set was **hif2a**, chosen as the largest one
  available with the smallest receptor: 37 ligands, chain A of entry 5TBM, 1,749 atoms after
  preparation, 22,717 atoms solvated, about 540 ns/day, 5.3 minutes a ligand, 235 minutes in
  all; `antechamber` could not charge lig_43, so 36 ligands remain. The two earlier
  sets were measured again at the same count from the trajectories they already had.
  **The three rows**, each model at its own best attenuation, the change against the five
  fields with the interval of rule 4: **hif2a** (held out) 36 ligands, the five fields +0.342,
  with the water +0.262, **-0.079 [-0.287, -0.007]**, the water alone +0.058, random sites
  +0.177, one shared set -0.078. **mcl1** +0.575, +0.455, -0.120 [-0.316, +0.074], alone +0.172,
  random -0.134, shared -0.138. **p38** +0.261, +0.267, +0.006 [-0.100, +0.133], alone -0.043,
  random +0.089, shared -0.051.
  **What the test says.** On the held-out set the water alone reaches +0.058 while the same five
  sites moved at random reach +0.177, so the measured positions do worse than random ones; and
  the mixture is the first case in this item where adding the water makes a model **worse beyond
  the interval**. The count also loses each earlier set its own result: mcl1 +0.172 where its
  60% floor gave +0.607 at 3.6 sites, p38 -0.043 where its 70% floor gave +0.341 at 6.3 sites.
  A reformulation that loses the result on both of the sets it was formed on is a mistake in
  reading the sweep, not a property that failed to transfer to a third target.
  **Why the count was the wrong variable.** The random-site control keeps each ligand's number
  of sites and moves them, so the count was already held fixed in every comparison in this item:
  at mcl1's 60% floor the measured sites reach +0.554 and that control -0.096, which places the
  difference in the positions of strongly occupied sites and not in how many there are. What the
  two working definitions have in common is the floor itself, that every site kept is occupied
  in most frames; how many survive follows from the floor and differs between targets, 3.6 on
  one and 6.3 on the other. Fixing the count does the opposite: a ligand with one strongly held
  water is made to take four weak places as well, so a count behaves like a loose threshold,
  which is the end of the sweep where the field carries least.
  **The honest status of the item.** A water field does not improve a model at any definition
  that can be fixed in advance, and at one such definition on one set it makes the model
  measurably worse. A high occupancy floor is the only setting in which the field carries
  anything, the floor that works differs between targets, and nothing here explains why. Across
  the two sweeps 36 definitions were tried and one cleared the interval, which is also what
  trying 36 definitions produces on its own. The field and its co-field stay in the program as a
  display tool under rule 5.
  **The rule behind those definitions, tested as a rule, 28 October 2026, and it failed too.**
  One statement survived the count: both definitions where the water alone carried anything
  looked like the **strictest occupancy floor that still leaves every ligand at least one
  site**, 60% on mcl1 and 70% on p38. That is a rule and not a number, so it can be carried to
  a new set, and it reads only the occupancy maps -- no activity and no q2 -- so the choice
  cannot be a search in disguise. `strictest_floor` and `stage_rule` in the benchmark do exactly
  that: raise the floor in steps of 10% while every ligand still has a site, then measure the
  five models once.
  **The three rows.** **hif2a** (held out), floor 60%, 4.6 sites a ligand: the five fields
  +0.342, with the water +0.396, +0.054 [-0.216, +0.330], the water alone **-0.074**, random
  sites **+0.277**. **mcl1**, floor 60%, 3.6 sites: +0.575, +0.617, +0.042 [-0.190, +0.299],
  alone +0.554, random -0.096. **p38**, floor 80%, 3.0 sites: +0.261, +0.301, +0.040 [-0.176,
  +0.220], alone +0.169, random +0.100.
  **The rule is refuted by its own evidence, before the held-out set is consulted.** On p38 it
  picks 80% and not the 70% the sweep had found, and at 80% the water alone reaches +0.169
  against a control of +0.100: nothing. The cause is a mistake in reading the sweep: its grid
  stopped at 70%, so a floor that was the strictest **tried** was taken for the strictest
  **possible**. Applied as stated, the rule walks past the definition the sweep had found. It
  reproduces its evidence only on mcl1, where 70% does leave seven ligands without a site.
  **It failed on the held-out set as well.** At the 60% floor the rule picks for hif2a the water
  alone reaches -0.074 while the same sites moved at random reach +0.277 -- the control ahead by
  a wide margin, the same inversion the loosest definitions of the sweep produced. The mixture
  is +0.054 [-0.216, +0.330], and every interval in the table contains zero.
  **Where this leaves the item.** Two readings of the sweep were written down and tested on a
  set they were not read from, and both failed. A water field does not improve a model at any
  definition that can be fixed in advance. The one place in this item where a water block
  cleared the interval, p38 at a 70% floor with +0.276 [+0.037, +0.560], cannot be reached by
  any rule stated beforehand, and it is one result from 36 definitions tried on two sets, which
  is about what 36 attempts produce on their own. The field and its co-field stay in the program
  as a display tool under rule 5.
  **Not done:** the hydrogens of the water are ignored, so the field says where a water is and
  not which way it points; there is no control for the simulation length, which is what would
  say whether 2 ns places the sites surely enough; and no definition of a hydration site has
  been found that carries the same meaning on two targets, which is what the two failed tests
  were looking for.
* **D10. Fluctuation as information.** The ensemble mode uses the mean field only. The variance of
  the field across frames is a flexibility map, and the kernel of two variance fields is in closed
  form by the same algebra as the mean (a product of Gaussians is a Gaussian). Add it as a block
  with its own coefficient under multiple kernel learning, and let the mixing coefficient say
  whether it is worth anything; rule 1 applies, and the expectation is that it is a display tool.
  **Done 27 October 2026, and the expectation in the item was right: it is a display tool.**
  `cmfqsar/fluctuation.py`. The variance of a field across the conformations of an ensemble is a
  field of the same class, which is the whole point: every term of
  ``(1/k) sum_m X_m^2 - ((1/k) sum_m X_m)^2`` is a product of two Gaussians, and a product of two
  Gaussians is a Gaussian, so the variance is a sum of Gaussians at the midpoints of atom pairs,
  at twice the width, with a coefficient that falls off with the distance between the two atoms.
  `variance_field` builds it, `variance_fieldset` doubles the widths it has to be evaluated with
  and refuses a field whose width is not the same on every atom (the steric field, b = alpha/R^2,
  cannot be written this way), and `kept_share` reports what the pair floor dropped. 11 tests,
  the first of which is the one the item rests on: evaluated on a grid, the field is the variance
  across the frames to a part in a thousand.
  **What it costs.** k conformations of n atoms give k^2 n^2 pseudo-atoms before the floor, so the
  field grows with the square of the molecule and the kernel with the fourth power. On the sets measured here that is 1065 to 2119 pseudo-atoms per molecule at an attenuation of 2 and a floor of 0.01, keeping 99% of the pair weight, and a kernel over a set takes 286 seconds at most. That is
  affordable on sets of this size and is the reason the measurement below uses three conformations,
  heavy atoms and an attenuation of 2 rather than the defaults.
  **Measured** by `benchmarks/run_fluctuation.py` on 3 aligned sets, the mean field as the
  reference of rule 1 and the same conformations, folds and ridge search for every row:
  steroids (31 molecules) mean +0.794, variance alone +0.425, best mixture +0.785 at 0.10, -0.009 [-0.079, +0.062]; GPB (66 molecules) mean +0.460, variance alone +0.180, best mixture +0.462 at 0.10, +0.002 [-0.015, +0.020]; THR (88 molecules) mean +0.308, variance alone -0.013, best mixture +0.302 at 0.10, -0.006 [-0.032, +0.023].
  **What the variance carries by itself runs out as the series grows**: alone it reaches
  q2 +0.425 on the 31 steroids, +0.180 on the 66 of GPB and -0.013 on the 88 of thrombin,
  something on a small set of one rigid scaffold and nothing on a larger and more varied one. Under rule 1 that closes the
  item as the plan expected: **keep it as a map, not as a block**. A flexibility map answers a
  different question from a co-field -- where the series is rigid, not where it is active -- and
  the two are worth looking at together.
  **Not done:** no multiple kernel learning proper. The mixing coefficient here is a grid searched
  inside the cross-validation, not the kernel alignment of `cmfqsar/mixing.py`; with every
  measured mixture at or below the mean alone, a better search for the coefficient would not
  change the answer. And no display in the application: the variance field comes out as a field
  object and `cmfqsar/cofields.py` will draw it, but no panel offers it.

Two uses of the kernel on a trajectory need no new field and can be built alongside D7 as
analysis tools: the kernel similarity between frames, with the invariant kernel of
`cmfqsar/invariant.py` when the frames are not superimposed, as a chemically weighted alternative
to RMSD for clustering conformations; and the per-residue complementarity profile of
`cmfqsar/complementarity.py` evaluated frame by frame, which is a field-based interaction
fingerprint along the trajectory. Both are reported, not measured, under rule 5.

**Small (one to three days, but it moves published tables)**

* **D11. A charge model that no element can void (5 November 2026).** The Gasteiger scheme has no
  parameters for some elements, and one such atom makes RDKit return "not a number" for *every*
  atom of the molecule, so the electrostatic field of that molecule is identically zero: not an
  error, not a warning, and not a field. Item EC4 found this for the d-block metals and repaired
  it there, by computing the charges with the metal atoms removed and giving each metal its formal
  charge. Item EC3 then found the same fault outside the d block, on the selenomethyl substituent
  of the Hammett series.
  *The scope is measured, and it is smaller than the element list suggests.* The elements the
  scheme cannot do at all are **selenium, tellurium, arsenic, tin, lithium and zinc** (each tested
  on a small molecule: every atom comes back "not a number"). But the fault needs the element to
  be **covalently bonded inside a fragment**: the scheme runs per connected fragment, so a
  disconnected ion gets its formal charge and its neighbours are computed normally. That halves
  the exposure and it was measured, not assumed:
  * **voided**, 5 molecules in all: two selenoethers in `examples/corrosion/0_c1ccccc1.csv` and
    the same two in its `corrosion_hcl` twin (of 244 each); a tetraphenylarsonium cation and an
    arsenic-dithiol compound in `examples/cyclodextrin/beta_cyclodextrin.csv` and
    `beta_with_alpha.csv` (of 1162 each); and the selenomethyl substituent of
    `examples/hammett/` (of 95).
  * **not affected**, although the element is present: `examples/electrolyte/shells/`, where the
    lithium is a separate fragment. Its shells keep an electrostatic field of ordinary size, so
    items BT4 and BT5 are not touched by this. That was worth checking rather than assuming,
    because both use `charge_model="gasteiger"` on lithium-containing files.
  So the repair reaches the corrosion, cyclodextrin and Hammett families, whose tables are
  published, but through five molecules; the likely measured effect is in the third decimal.
  *What to build.* Generalise EC4's repair to any atom the scheme cannot do: compute the charges
  with those atoms removed and give each of them its formal charge, reporting the source as
  something other than `gasteiger` so that a model fitted before and after cannot be confused.
  The electrolyte shells may need nothing, since they read charges from their files; that has to
  be checked rather than assumed.
  *Gate, and it is a reporting gate rather than an accuracy one.* The repair is correct by
  construction -- a field that was identically zero becomes a field -- so what has to be measured
  is **what it moves**. A table that moves is re-measured and said to have moved, never quietly
  rewritten; rule 6 is the reason this cannot be folded into another item's commit.
  **Done 5 November 2026, and the gate's answer is not the one this entry predicted.** The repair
  is in `cmfqsar/fields.py`: the plain scheme is asked first, so every molecule it can do is
  answered exactly as before, and only a molecule that comes back "not a number" is repaired.
  `GASTEIGER_ELEMENTS` is the measured list of fourteen, `_gasteiger_with_unknown_atoms` removes
  the atoms outside it and gives each its formal charge, and an atom left over -- an uncovered
  valence state -- keeps its formal charge too. `tests/test_charges.py` has 22 tests, including one
  that demonstrates the fault in the scheme itself, so the repair cannot outlive the thing it
  repairs.
  *What moved, benchmark by benchmark.* Five of six affected measurements moved by almost nothing,
  as five molecules should: Hammett sigma_m with the electrostatic field alone +0.66 to +0.67 q2
  (and the chosen attenuation 0.5 to 0.3, the fitted r2 0.82 to 0.80); the corrosion root series,
  1 of 23, aligned +0.386 to +0.388 and the invariant kernel +0.478 to +0.479, with the series
  means unchanged; the same series in `corrosion_hcl`, +0.413 to +0.415; the beta-cyclodextrin
  host, 1 of 7, invariant +0.447 to +0.451; and the slab benchmark's corrosion stage not at all.
  No verdict in any of them changed.
  *Three benchmarks were missing from this list.* `efield`, `anchors` and `nonlinearity` read the
  Hammett files too and kept the results of the fault until 14 November 2026, when they were
  rerun together with the repair of the SF5 record of those files. The entries of items EC5 and
  EC3 give the numbers. No verdict of a gate changed there either; some secondary readings did.
  *And item BT5 moved a great deal, which is why this item earned its place.* 717 of its 989
  solvation shells carried a **net charge of +1** in the electrostatic field, because the
  phosphorus of hexafluorophosphate is a valence state the scheme cannot do and was being set to
  zero while the lithium kept its +1. The corrected cosine kernel correlates only **+0.507** with
  the old one, so the electrostatic description of those shells was substantially wrong rather
  than slightly. Three of BT5's 80 paired comparisons change their verdict, all against the
  shells, and one of them is its headline: the gain of sampled shells over one optimised complex
  on the activation energy goes from +0.480 kJ/mol [0.096, 0.960] to +0.323 [-0.082, +0.786] on
  random folds, which no longer excludes zero. The grouped-fold reading survives (+0.546
  [+0.137, +1.038]) and both fold-chosen-weight variants did not move at all, which says the
  weight search had been absorbing part of the fault. BT5's co-field reading improved: its
  electrostatic peak was +3.62 at 0.69 angstrom from the ion, which is on the cation itself, and
  is now -3.51 at 3.03 angstrom from the ion and 0.81 from a donor atom. BT5's entry, its manual
  section, the README and the publication plan were revised with these numbers and say that D11
  revised them.
  *Two things found in passing and left for their own items.* The repair's approximation: removing
  a bonded atom leaves its neighbours an open valence, so the remaining fragment is charged as a
  radical and the total comes out within about 0.25 of an electron of the molecule's formal charge
  rather than exactly on it; capping the open valence with hydrogen would fix that and was not
  done. And the Hammett benchmark's four documented compute runs overwrite each other's output
  files -- two of them write `summary.csv`, and one variant's summary was missing from the
  committed results entirely -- which is a fault in that benchmark's own bookkeeping and not in
  the charges. **Item G6 took the second one on 5 November 2026** and found it to be larger than
  this paragraph says: the registry rebuilt three of the six stored results. It also recomputed the
  two ensemble variants that this item had left with the old charges.

## E. Learning (months 4 to 10)

* **E1. Multi-task beyond two tasks.** After A6: a free-form low-rank task covariance for several
  endpoints, task descriptors (the medium, the metal, the temperature) so that an endpoint with no
  measurements at all can be predicted from its neighbours, and the selectivity co-field in the GUI
  as the difference of two co-fields. The Am/Eu problem is the first application; separations of
  other lanthanide and actinide pairs the next.
  **Done 26 October 2026, and this one helps.** `cmfqsar/multitask.py` gains the multi-endpoint
  **marginal likelihood** (the mean marginalised over the design columns, the amplitude profiled
  out, one factorisation per candidate instead of ten folds), a **free-form low-rank covariance**
  `L L' + diag(d)` -- positive definite for every parameter value, containing the one-rho model at
  rank 1, with a free diagonal so that endpoints in different units get their own amplitudes --
  and a **covariance from task descriptors** `T(t,s) = k(z_t, z_s)` whose length scale and nugget
  the evidence chooses. `Observations` takes `task_features`, which replaces the indicator columns
  of the bias with the descriptors so that the mean extrapolates, and
  `MultiTaskFit.predict_new_task` predicts an endpoint that was never measured (with
  `new_task_coefficients` giving it a co-field like any other). In the GUI the selectivity dialog
  now fits any number of ticked endpoints, offers the covariance as a choice, prints the
  correlation matrix, and lists every endpoint plus the named pair's difference in the Endpoint
  box.
  **Measured on `examples/cyclodextrin/`** (`benchmarks/run_tasks.py`), which has seven real
  endpoints and descriptors for them -- 1669 guests, 2671 association constants
  against seven hosts, and the host is itself a molecule, so the task descriptors are a structure.
  One shared kernel, 10-fold cross-validation over guests: independent
  +0.412 mean q2, one rho by cross-validation +0.454, free rank 2
  +0.488, descriptors +0.448 --
  **sharing is worth +0.076**, the opposite of the corrosion result of A6, and for a reason:
  there two endpoints each had their own molecules, here five small endpoints sit beside two large
  ones.
  **An endpoint with no measurements.** Each host removed entirely and predicted from the other six: mean Spearman
  rho **+0.457** through the descriptor covariance against **+0.421** for the nearest
  host's own model -- so the descriptors carry real information about an endpoint never measured --
  and **+0.670** for simply averaging the other hosts' values of the same guest, which it
  does *not* beat. That baseline is not a model and can only say something about a guest some other host
  was measured against; but it is the number to beat and it has not been beaten. q2 is
  negative on 1 of the 7 hosts,
  so what this produces is a ranking rather than a binding constant. The spread has one cause.
  Five of the seven hosts have seven glucose units (beta and its derivatives), alpha has six and
  gamma has eight: remove one of the five and the covariance interpolates, remove alpha or gamma
  and it must extrapolate outside the range it was built on. The five interpolated hosts average
  rho **+0.611** against **+0.473** for the nearest host alone; the two extrapolated ones give
  +0.431 (alpha) and **-0.284** (gamma, q2 -5.50). **Interpolation between endpoints that were
  measured is what this supports**, and the item's wording -- "an endpoint with no measurements at
  all can be predicted from its neighbours" -- is right exactly to the extent that it has
  neighbours. Seven endpoints are also too few for the evidence to localise the task kernel's
  length scale: it came out at 4 standardised units on all seven fits, the top of the grid, so the
  criterion would prefer it wider still, with every host treated as a neighbour of every other.
  **Not done:** the Am/Eu application itself (the 46 extractants carry one endpoint, lg SF, not the
  two affinities; getting those is a data task, not a modelling one), task descriptors for the
  corrosion media, and a covariance whose descriptors are *fitted* rather than given, which is the
  obvious next parameterisation and the one that would need more than seven endpoints to justify.
* **E2. Active learning: which molecule to make next.** The GP variance is in hand. An acquisition
  loop over a set of posed candidates (expected improvement, or variance alone for exploration)
  turns the 2019 statement "maximising the overlap tells how to modify the molecule" into an
  operation with a number. Retrospective benchmark on the Sutherland sets: start from twenty
  molecules, add one at a time by acquisition or at random, and plot the learning curves with
  their intervals.
  **Done 25 October 2026**: `cmfqsar/active.py`, the `suggest` subcommand, and
  `benchmarks/run_active.py`. Six rules — expected improvement, the upper confidence bound,
  the prediction alone, the posterior standard deviation, furthest-first in field space, and
  random — with the expected improvement in closed form and a cosine filter so that a batch is
  not one molecule several times over.
  **The framing that the measurement forced.** An acquisition rule cannot be judged without
  saying what the acquiring is for, so the benchmark reports two things and keeps them apart:
  how good the best molecule acquired is (finding an active) and the RMSE on everything not yet
  acquired (improving the model). The q² of the pool is taken against the variance of the whole
  set, since a rule that acquires the extremes shrinks the pool's variance and would otherwise be
  rewarded for making the remaining molecules harder to tell apart.
  **Measured on the eight Sutherland sets**, ten runs each, starting from twenty molecules that
  hold no hit and acquiring a quarter of what is left, with α and λ reselected by the evidence at
  every step from what has been acquired and nothing else (item B4 is what makes that affordable):
  for **finding an active**, `ucb` reaches **96.6 %** of the best activity in the set against
  **92.2 %** for random, hits in a median of **4** acquisitions against 6, and gains
  **+0.163 [+0.062, +0.275]** in hit rate; `ei` hits soonest, in 3. For **improving the model**,
  the best exploration rule gains **−0.014 RMSE [−0.034, +0.006]** over random — zero is inside
  it, so **exploring gains nothing measurable** — while `greedy` loses **+0.057 [+0.038, +0.078]**.
  **Two findings worth more than the ranking.** `variance` and `maxmin` end within **0.000 RMSE**
  of each other and within 0.3 % of the same activity found: the posterior standard deviation of a
  CMF model is the distance to the training set in other units, which is item E5 seen from a different
  direction, so there is no separate "uncertainty sampling" here. And `greedy` does better
  than it would in general, because a series of analogues never puts a candidate far enough away for
  the training mean to be returned in place of a prediction; on a diverse library that protection
  is gone, and `ei` is the rule to use.
  **Not done:** a batch rule that refits between picks (the cosine filter is the cheap substitute),
  the loop closed over generated candidates rather than a given file (that is E3), and any
  prospective test, which only a laboratory can give.
* **E3. Co-field-guided design.** The field difference says what a candidate is missing and the
  pharmacophore says where. Close the loop: enumerate replacements of a substituent at a position
  from a fragment library, pose them by the topomer rule (`cmfqsar/topomer.py`) so no alignment is
  needed, score by predicted activity and posterior variance, and present the ranked list with the
  field difference of the top candidates. This is the first feature that makes a prediction the
  user did not ask for, and the GUI needs a panel for it.
  **Done 25 October 2026**: `cmfqsar/design.py`, the `design` subcommand and
  `benchmarks/run_design.py`. The command does the whole loop from the series: it finds the
  scaffold, builds a topomer model, chooses alpha and lambda by the evidence, reports the q2 the
  suggestions rest on, enumerates one position against a library (a built-in list of about forty
  ordinary substituents, the groups the series already uses, both, or a file), scores by
  prediction and posterior standard deviation through the acquisition rules of E2, and annotates
  each suggestion: whether the series already uses that group there, whether the whole molecule
  has been made and what it measured, and what its fields have that the parent's do not.
  **Measured by leaving one substituent out** -- every molecule carrying a group at the varied
  position removed, the model refitted, the whole library ranked from one fixed parent: over
  87 held-out groups on 2 sets (GPB, THER) the ranking agrees with the
  measurements at a mean Spearman rho of **+0.397**, and the group the
  loop puts first is on average **+1.37** log units better than the library
  average, and lies in the best 20 % of the library
  **48 %** of the time. Of the five best groups held out on each set, the median
  rank is 7 of 42 on GPB and 12 of 46 on THER: the loop finds most of what is worth finding and
  misses one.
  **How far it reaches is the other half of the answer.** Only 2 of the eight
  Sutherland sets have a scaffold that comes off at acyclic single bonds; on the rest the
  Bemis-Murcko framework is fused into the molecules and what comes off is not a substituent.
  The benchmark reports those by name rather than ranking the pieces anyway. A design loop over
  substituents needs a congeneric series, and most public QSAR sets are not one.
  **A defect it revealed, and the numbers that changed.** Gasteiger charges come back as nan for
  every atom of a molecule that carries an attachment point, and the field builder read nan as
  zero -- so every topomer model in the program, and every benchmark built on one, was fitted
  **without its electrostatic field**. `_cap_dummies` in `cmfqsar/fields.py` now caps the open
  valence with hydrogen before the charges are computed, which is what a fragment's charges mean
  anyway, and `benchmarks/run_topomer.py` (both collections), `run_corrosion.py` and
  `run_diagnose.py` were re-run. On the Sutherland sets the mean loss from giving up the
  alignment moved from +0.073 to +0.101 q2, and more usefully the pose rule's cost became
  visible: it was 0.015 q2 on four fields and is 0.066 on five, because electrostatics is the
  field most sensitive to where an atom sits and a model with no charges could not be penalised for
  misplacing them.
  **Not done:** the GUI panel the item asks for, growing candidates at more than one position at
  a time, and any library beyond substituent replacement -- scaffold hopping needs a different
  construction, since the topomer frame is defined relative to a scaffold that is being held
  fixed.
* **E4. Screening done on a public benchmark.** The one-class, GP-classifier and decoy machinery has
  been measured on the actives of the Sutherland sets against generated decoys only. Paper 8 needs
  DUD-E or LIT-PCBA subsets with posed decoys, the comparison with fingerprint similarity on the
  same task, and positive-unlabelled learning, since the inactives of a screening set are unlabelled
  rather than inactive.
  **Done 26 October 2026, and it is the least favourable measurement in the repository.**
  DUD-E is unreachable (`dude.docking.org` does not answer), so LIT-PCBA supplied the negatives:
  `examples/make_litpcba_examples.py` reads the AVE-unbiased archive, embeds the molecules with
  ETKDG and MMFF and poses **both classes by one rule** -- maximum field similarity to the
  target's crystal ligand, which knows nothing about which of them is active. `cmfqsar/pu.py`
  adds bagging PU (Mordelet & Vert 2014) on the precomputed kernel, and
  `benchmarks/run_screening.py` scores seven methods on the same split.
  **Measured on two targets** (ESR1_ant, TP53), 152 measured actives and 2999 measured
  inactives, the one-class methods and the fingerprint seeing the training actives alone:
  the best one-class field description reaches **0.544 AUC** against
  **0.685** for the maximum ECFP4 Tanimoto to the same actives.
  **The sweep that makes this a result.** Every setting that can reorder the ranking was tried --
  the attenuation over 0.3, 0.5, 1 and each description's own parameter, 45 fits per set -- and
  the best kept *on the test set*, a bound no protocol could reach. It lifts the best description
  only to 0.574, still short of the fingerprint at its one default
  setting. nu is absent from the sweep on purpose: it places the threshold, shifting every
  decision value by a constant, so no ranking metric can depend on it.
  Some descriptions are **worse than chance** (distance to the centre of the actives at 0.365 on TP53),
  which is what the AVE embedding was built to produce: it removes the analogue bias, and a method
  whose whole content is "this molecule resembles the actives" then has nothing left.
  **The kernel is not what fails.** The same CMF kernel used discriminatively, with the inactives
  treated as unlabelled, reaches **0.689 AUC** --
  +0.110 against calling them negative, and level
  with the fingerprint. What fails against measured inactives is the one-class *description* of
  the active class, not the field similarity it is built from.
  **And the posing is half of any such number.** The same 1500 TP53 inactives posed to maximise
  their similarity to the actives instead -- the generous placement the background sets elsewhere
  in this repository are given -- move the one-class AUCs by +0.141 on average while leaving the
  fingerprint at +0.000, because it never looks at a coordinate. A screening figure measured
  against a similarity-posed background is a statement about the posing.
  **Not done:** the other thirteen LIT-PCBA targets (the two kept are the ones whose inactive
  pools can be posed without a token sample), DUD-E if the site returns, and the follow-up this
  measurement argues for -- a screening score that is discriminative rather than one-class, since
  that is the only use of the kernel which survived.
* **E5. Error prediction compared.** Three quantities claim to predict the error of a prediction:
  the GP variance, the kernel applicability-domain measure, and (to be added) a conformal interval
  on top of KRR. Compare them on the 86 sets as predictors of the actual external error, which is
  the measurement paper 8 is missing.
  **Done 25 October 2026**: `cmfqsar/errorpred.py`, `build --error-predictors` and
  `benchmarks/run_errorpred.py`. The conformal interval the item said was still to be added
  arrived with the conformal work earlier in the session, so all three were available to compare.
  Each estimate is scored against the absolute error on held-out molecules three ways: Spearman ρ
  for the order, the risk–coverage efficiency (1 = the ordering the errors themselves give, 0 = no
  better than ignoring the estimate) for what is gained by acting on it, and the RMSE of the trusted half
  against the doubted half for what a two-bin rule would do.
  **Measured on the eight Sutherland sets**, five 70/30 splits each, α and λ by the evidence:
  efficiency **+0.198** for the GP variance, **+0.186** for the distance to the training set,
  **+0.181** for the domain dissimilarity and the normalised conformal width. The GP variance
  leads by +0.011 with a 95 % interval of [−0.021, +0.044], so **the three are indistinguishable
  as orderings** and the choice between them does not matter.
  Two findings matter more than that. The normalised conformal width and the domain measure **score
  identically and must**: the normalisation divides the interval by the difficulty, which is the
  distance to the training set, so the width is a monotone function of the domain. There are three
  estimates here, not four, and the conformal rule's contribution is calibration, not ordering.
  The remaining two are also nearly the same: the estimates agree with each other at a mean Spearman
  ρ of +0.80 to +0.86 (the conformal width against the domain measure at exactly +1.000), so what
  is being measured three times is one geometric fact — how far the molecule sits from the
  training set — in three sets of units. That is why no ranking between them could be found.
  And all of them are weak: the best captures about a fifth of what a perfect ordering would, the trusted
  half's RMSE is 0.84 against 1.02 for the doubted half (a ratio of 1.4, which is genuinely useful
  for deciding what to measure first), and on THER every estimate is negative. An estimate of
  error is a model and can be wrong about a series.
  **Not done:** the 86 sets of the item's text, and the classification analogue (a probability's
  reliability is a different measurement). This is the measurement paper 8 was missing; what it
  says is that paper 8 should quote the conformal interval for a number and any one of the three
  for an ordering.
* **E6. Bayesian mixing.** Multiple kernel learning picks one set of mixing coefficients. A
  hierarchical prior over `h_f` with the evidence as the objective gives a posterior over the field
  weights, and with it an answer to "does this series care about the steric field at all" with an
  interval rather than a point.
  **Done 26 October 2026**: `cmfqsar/mixing.py`, the `mixing` subcommand and `--mkl evidence`.
  A sum of kernels is the kernel of a sum of independent processes, so h_f is the prior variance
  of the part of the model that field f carries. What is sampled is each field's *share* of the
  kernel, h = F softmax(u), with an exchangeable N(0, 1.5^2) prior on u and log lambda sampled
  beside it; the sampler is a slice sampler, which has no step size for a user to get wrong.
  Three readings: the shares with their intervals, the fields whose whole interval lies below
  1/F, and the drop-one Bayes factor against *this field does nothing*.
  **Measured on the eight Sutherland sets**, five 70/30 splits each
  (`benchmarks/run_mixing.py`). R2pred by equal weights +0.481, by
  per-field alignment +0.487, by joint alignment
  +0.485, by the evidence optimum +0.485: the
  evidence optimum is **+0.003** against equal weights with a 95 % interval of
  [-0.026, +0.035]. That is item D6 again, on the other axis of the kernel: **the evidence
  takes whatever freedom it is given over the shape of the kernel, improves its own number and
  leaves the prediction unchanged.** Choosing the weights is not how a CMF model is made better,
  and the item's premise -- that MKL picking one set of coefficients is a limitation worth
  fixing -- is wrong about accuracy.
  **The interpretation claim is the one that survives, in a qualified form.** Over the
  200 (set, split, field) cases the drop-one Bayes factor and the cost of actually
  removing the field correlate at Spearman rho **+0.143** (+0.121 before the repair of the ridge search on 10 November 2026, see SP1): the Bayes factor orders the fields by what the training activities can see, which is not the same as what the held-out molecules need.
  **The useful finding is the width of the intervals.** A field's 90 % interval spans
  0.42 of the unit simplex on average, where an equal share is 0.20:
  on a congeneric series the field kernels are strongly correlated, several quite different
  mixtures explain the activities about equally well, and every point estimate of h -- the
  alignment's included -- is claiming a precision the data do not support. That is what the
  posterior adds, and it is an argument against trusting any of the point estimates rather than
  for replacing them.
  **Pooled across series, 1 November 2026.** The one reading of "hierarchical kernel model"
  that could help prediction is a second level over the series: a series of thirty molecules
  cannot set five weights, but the collection it belongs to can say what a typical series needs
  and how much series differ. `pool_priors` in `cmfqsar/mixing.py` learns `u_s ~ N(mu, tau^2 I)`
  over the centred log-shares by empirical Bayes from the posterior draws of many series (a
  Gaussian summary of each series' likelihood, which is the random-effects model of
  meta-analysis; an importance-reweighting estimate is kept as the check), and
  `evidence_mixing(prior_mean=mu, prior_sd=tau)` gives a series its weights under that prior.
  **Measured on the 38 Mittal sets** (`benchmarks/run_pooled_mixing.py`), each set's prior
  learned from the other 37, ten 70/30 splits per set. The collection does have an opinion:
  a typical series gives the steric field 0.50 of the kernel, the hydrophobic 0.24, the
  electrostatic 0.11, the acceptor 0.10 and the donor 0.06, with a spread between series of
  tau = 0.79 in the log-shares (the fixed prior has 1.5), and both estimators agree on it.
  Prediction does not follow: pooled against equal weights is **-0.002** in R2pred with a 95 %
  interval of [-0.026, +0.019] over the sets, +0.008 [-0.022, +0.040] on the 15 sets below
  forty molecules where a prior should matter most, and the population weights alone are
  +0.011 [-0.013, +0.033]. What pooling does do is repair the per-series fit: the evidence
  optimum on the series alone is -0.025 [-0.055, -0.001] against equal weights on this
  collection, and the pooled weights are +0.024 [+0.004, +0.048] against it, better on 26 of
  the 38 sets. (Measured again on 14 November 2026 after `DHFR_364` was built again; before
  that: 0.49, 0.25, tau 0.76, -0.003, +0.009, +0.010, +0.022, 25 of 38. Another seed of the
  300-draw sampler changes the DHFR posterior as much as the repair did, so these last digits
  are inside the sampling error.) So the hierarchy removes the variance that fitting five weights on one series
  adds, and ends where equal weights already were. The reason is the one the intervals gave:
  the field kernels of a congeneric series are so correlated that the weights hardly change
  the prediction, so no prior over them, however well informed, can move it. One set is an
  outlier in the other direction: ACE has a clearly different answer (its own evidence weights
  gain +0.075), and the prior learned without it is the only one with tau = 0.32.
  **Not done:** the same treatment of the attenuations (D6 settled that by measurement), a
  GUI reading of the intervals, and a `--mkl pooled` flag (there is no reason to add one until
  a collection is found where the weights matter).

* **E7. Kernel partial least squares.** CoMFA's learner, in its kernel form, on the continuous
  field: with the linear kernel it is PLS in the space of the fields, so a CoMFA-against-CMF
  comparison then differs in the representation alone. Regularised by the number of components,
  chosen by cross-validation as λ is.
  **Done 28 October 2026.** `kpls_fit` in `cmfqsar/model.py` (`--method kpls`,
  `--pls-components`, the GUI's method list, the report); the centring is folded into the dual
  coefficients and a bias, so every reader of a kernel expansion works unchanged.
  `benchmarks/run_kpls.py` measures it against kernel ridge regression on the eight Sutherland
  sets under one protocol (`results/kpls/table.md`; the numbers are in the manual, *The learners*).
* **E8. Kernel Fisher discriminant analysis.** The classification counterpart of kernel ridge
  regression: the direction of field space along which the two classes are furthest apart
  relative to their spread. In the dual it is one linear solve, α = (N + λI)⁻¹(m₊ − m₋) with the
  class means and within-class scatter written on the kernel, and it is known to coincide with
  kernel ridge regression on ±1 targets weighted by class size, so the learner costs nothing new
  and the whole chain that reads a kernel expansion (co-field, contributions, Shapley values,
  domain) applies to a classifier without change. The threshold is chosen by cross-validated
  balanced accuracy; probabilities, when wanted, by a one-dimensional logistic fit on the
  cross-validated scores. **Gate:** measured against C-SVC and the Laplace GP classifier on the
  classification sets of E4 under one protocol; the co-field of the discriminant compared with the
  SVC's by the cosine of F3. Kept as a method if its balanced accuracy is within the interval of
  the two; kept as the default classifier only if it is also ahead on calibration.
  **Done 28 October 2026.** `kfda_fit`, `kfda_frame` and `kfda_calibrate` in `cmfqsar/model.py`
  (`--method kfda`, the λ grid, the GUI's classification list, the report), `tests/test_kfda.py`,
  `benchmarks/run_kfda.py`. The score is a kernel expansion, so the co-field, the contributions,
  the Shapley values, the domain and `cmf cofield` read a fitted classifier unchanged, which is
  the whole point of the item. Three implementation decisions the entry did not specify, each
  taken for a reason written down in the docstrings: λ is **relative** (the ridge is λ times the
  mean diagonal of the within-class scatter), so one λ grid means the same amount of
  regularisation whatever the kernel; the coefficients are scaled to unit within-class standard
  deviation of the training scores, without which the scores of different folds carry different
  arbitrary lengths and cannot be pooled (measured: at a weak ridge on GPB the out-of-fold scores
  spread six times as widely as the full fit's); and the balanced-accuracy cut is taken at the
  middle of its plateau rather than at its lower edge, which is where the step function first
  reaches its maximum and moves with one molecule's score.
  **Measured on the two LIT-PCBA sets of E4** (1587 and 1564 molecules, 88 and 64 measured
  actives), one kernel per set, one 5-fold split stratified by class, each of four learners
  choosing its own setting inside every fold by cross-validated AUC. The fourth learner is kernel
  ridge regression on ±1 labels, the simplest reference rule 1 asks for, and it is not a straw
  man: as λ goes to zero the discriminant is that regression with the labels weighted by class
  size, which `tests/test_kfda.py` checks.
  **The gate's condition is met and the result is still a negative one.** Balanced accuracy under
  one threshold rule for all four learners: **+0.012 [−0.047, +0.070]** against C-SVC,
  **+0.003 [−0.037, +0.045]** against the GP classifier, **−0.001 [−0.066, +0.067]** against the
  ridge — inside the interval of the two, so the method is kept. But the AUC differences are
  **−0.003 [−0.071, +0.065]**, **+0.038 [−0.032, +0.108]** and **+0.005 [−0.051, +0.063]**: the
  discriminant does not order the molecules better than any of the three. The ordering is the
  kernel's, and all four share it.
  **The one large difference is a threshold effect, and naming it is the useful part.** Left at
  each learner's own boundary the discriminant leads by +0.067, +0.082 and +0.087 balanced
  accuracy with intervals excluding zero. That is not a better model: it is the only one of the
  four that places a boundary at all, and a boundary left at the fit's own zero calls nearly every
  molecule inactive on a set with one active in twenty, scoring 0.50 whatever lies behind it. The
  advice this measurement produces is to move the threshold of whichever classifier is used on an
  imbalanced set.
  **Calibration: ahead, and not for a good reason.** The Brier score beats the GP classifier's by
  **0.025 [−0.029, −0.021]** on both sets, which satisfies the gate's wording for promotion to
  default. It should not be read that way. Predicting the share of actives for every molecule
  scores 0.0458 over the two sets and the discriminant scores **0.0457** — the base rate to three
  decimal places — while the GP classifier at 0.0707 is *worse* than the base rate. The
  discriminant is better calibrated only in being less overconfident; neither carries usable
  probability information here. **C-SVC therefore stays the default classifier**, a departure from
  the gate as written, taken because the measurement that would trigger the promotion is not
  evidence of anything.
  **The co-field comparison of F3:** cosine **+0.681** on ESR1_ant and **+0.233** on TP53 against
  the SVC's kernel expansion, positive in all five fields on both sets.
  **A second measurement the entry implied but did not ask for.** The threshold rule the entry
  prescribes (out-of-fold balanced accuracy) was compared with the plain Fisher midpoint of the
  two class means on eight balanced two-class problems from the Sutherland sets, cut at each set's
  median: mean balanced accuracy **0.773** against **0.770**, difference **−0.003** with an
  interval containing zero on seven of the eight sets. The search gains nothing measurable over
  the rule that fits nothing. It stays the default because it assumes nothing about the class
  priors, and `kfda_threshold="midpoint"` selects the other.
  **So E8 is kept under rule 5:** it does not beat a simpler reference on accuracy and is labelled
  as what it is — the classification model this program can draw, not a gain in classification.
  Numbers in `benchmarks/results/kfda/table.md`, the manual (*A classifier with a co-field*) and
  the README.
  **Not done:** the multi-class case (one discriminant against the rest), and a probability that
  widens for a molecule outside the training set, which the GP classifier's latent variance gives
  and a logistic map on the score cannot.
* **E9. Kernel logistic regression.** The probabilistic classifier that is linear in the field:
  logistic loss plus λ‖f‖², fitted by Newton's method on the dual. This is the mode that
  `cmfqsar/gpc.py` already finds in its Laplace step, so the learner is that step with λ chosen by
  cross-validation instead of the evidence and without the posterior variance; a method `klr`
  beside `gpc`, cheaper by the variance it does not compute. Several classes by one model per
  class against the rest, when a data task asks for it. **Gate:** Brier score and AUC against
  `gpc` and `svc` on the same sets as E8; expected to tie `gpc` on accuracy and to be the
  reference its probabilities are judged against, since the two share the likelihood and differ
  only in what λ is chosen by.
  **Done 28 October 2026.** `klr_fit` in `cmfqsar/gpc.py` beside the Laplace step it *is*
  (`--method klr`, the λ grid, the GUI's classification list, the report), `klr_threshold` and
  the shared `out_of_fold_scores` in `cmfqsar/model.py`, `tests/test_klr.py` (20 tests),
  `benchmarks/run_klr.py`. The entry said the learner is the Laplace step with λ chosen on the
  folds, so it runs that step rather than a second Newton iteration: `LaplaceGPC` gained an
  `evidence=False` flag that stops before the factorisation the posterior variance and the
  marginal likelihood are read from, and `klr_fit` calls it with the logistic likelihood at
  amplitude 1/λ. The tests check the identity against `LaplaceGPC`, against linear logistic
  regression on explicit features, and against the objective itself (the gradient vanishes and no
  perturbation improves it). The decision boundary is left at f = 0, which is p = 0.5, so the
  class and the probability never disagree — the one wart E8's threshold rule has; `klr_threshold`
  moves it when an imbalanced set needs that, and is off by default.
  **The comparison the gate asks for needed one correction before it could be made.** The entry's
  reasoning rests on `klr` and `gpc` sharing the likelihood, and `gpc` defaults to **probit**.
  Run that way the two differ in three things at once and nothing can be attributed. So the
  benchmark runs `gpc` with the logistic likelihood, and runs it **twice** — amplitude by
  cross-validation and amplitude by the marginal likelihood — which separates the two real
  differences: averaging over the posterior variance, and choosing the hyper-parameter without
  holding anything out. Everything else is E8's protocol, imported from `run_kfda.py`.
  **The expected tie on accuracy holds**: AUC against `gpc` at the same likelihood and the same
  selection is **−0.001 [−0.012, +0.010]** and **+0.019 [−0.059, +0.085]**; against `svc` the mean
  is **−0.011 [−0.061, +0.041]** and against `kfda` **−0.008 [−0.065, +0.048]**. They are the same
  mode, so they are the same classifier, and no reference is beaten on accuracy.
  **The expectation about the probabilities fails, and taking it apart is the result.** The two
  differences pull opposite ways. Dropping the variance averaging gains: Brier
  **−0.0034 [−0.0056, −0.0010]** and **−0.0046 [−0.0075, −0.0015]** against the cross-validated
  Gaussian process, excluding zero on both sets. Choosing the amplitude by the evidence gains
  more in the other direction: the evidence-selected Gaussian process beats `klr` by
  **+0.0041 [+0.0020, +0.0064]** and **+0.0053 [+0.0025, +0.0083]**. **The evidence is the better
  selector for calibration on these sets**, so `klr` does not become the reference the entry
  expected; that is a point for `gpc`, and the second time its evidence has held its own against a
  cross-validated search here (B4 was the first, on ranking).
  **And no classifier's probabilities beat the base rate.** Predicting the share of actives for
  every molecule scores **0.0458** over the two sets; `klr` scores 0.0519, `gpc` by CV 0.0559,
  `gpc` by evidence 0.0472 and `kfda` 0.0457. The reliability table says why: every learner puts
  almost every molecule in the lowest bin, where about 5 % are active, and the few it places
  higher are active about one time in ten rather than the one in two or three predicted. These
  probabilities are a ranking, not a frequency, and the manual says so.
  **"Cheaper" is worth a measured number, and it is not where the entry implies.** On these
  ~1570-molecule kernels one fit takes 490 ms against 567 ms and 499 ms against 531 ms, a gain of
  6 to 16 %, because Newton's method takes the same number of steps either way and only the last
  factorisation is saved. Scoring every molecule takes 0.6 ms against 37.9 ms and 0.3 ms against
  30.2 ms — **61 and 112 times less** — because the variance costs a triangular solve per
  molecule. The saving is at prediction time, which is what a screen spends its time on.
  **So E9 is kept under rule 5**, as E8 was: no accuracy gain, no calibration gain, labelled as
  the plain regularised logistic regression in field space and as the cheap way to put a
  probability on a library. `svc` stays the default classifier and `gpc` stays the method for a
  probability that admits ignorance. Numbers in `benchmarks/results/klr/table.md`, the manual
  (*Kernel logistic regression*) and the README.
  **Not done:** several classes by one model per class against the rest, which the entry made
  conditional on a data task asking for it and none has; and a probability that widens away from
  the training set, which is exactly what this learner gives up and `gpc` keeps.
* **E10. Laplacian-regularised kernel ridge regression.** Molecules without an activity — the
  library being screened, the decoys, the inactives that carry no value — enter the fit through
  the graph Laplacian of the kernel over labelled and unlabelled molecules together (manifold
  regularisation, Belkin, Niyogi and Sindhwani 2006): the penalty γ fᵀLf asks the prediction to
  change slowly between molecules that are close in field space, whether or not they are
  labelled. The dual is one solve over all n molecules, α = (JK + λI + γLK)⁻¹Jy with J the
  indicator of the labelled ones, so the model stays a kernel expansion and every co-field reader
  works; the expansion now includes unlabelled molecules, which is what makes the co-field see the
  library. The normalised Laplacian of `cmfqsar/spectral.py` is the one to use, with the
  neighbourhood truncated so that the penalty is local. **Gate, in two parts:** (i) on the eight
  Sutherland sets hide the activities of half the training molecules and compare with ridge on
  the labelled half alone and with ridge on all of them, the second being the ceiling; (ii) on
  the screening sets of E4 fit with the library unlabelled and score the actives among the
  decoys, against the plain model. Kept if (i) recovers a measurable part of the gap to the
  ceiling on most sets and (ii) does not lose enrichment. The assumption to state is that the
  activity varies smoothly along the data, which an activity cliff breaks; report, per set, how
  many labelled pairs are cliffs by the F3 measure, so that a loss can be read against them.
  **Done 29 October 2026. Part (i) of the gate fails, part (ii) passes, and the method is kept
  under rule 5 as what the measurement makes it.**
  **What was built.** `lapkrr_fit` in `cmfqsar/model.py` -- the dual the entry states,
  `(JK + lam I + gamma L K) a = J y`, with one extra row and column for the bias, as `krr_fit`
  has -- and `knn_laplacian` in `cmfqsar/spectral.py`, the normalised Laplacian of the entry with
  two additions the entry does not state and that both matter: the affinity is the **cosine** of
  the kernel, so that a neighbour is a similar molecule and not a big one, and every molecule
  keeps its ten closest neighbours, which is the truncation the entry asks for.
  **The penalty is taken over the model without its bias**, that is over `K a` and not over
  `K a + b`, and the entry's `γ fᵀLf` is read in that sense throughout. Adding the same constant
  to every activity does not make a model vary faster, so a bias should not be charged for. It is
  worth stating because `L 1` is not zero for a normalised Laplacian, while it is zero for the
  unnormalised one: a bias inside the penalty would be charged for being a constant, and the dual
  above would carry a further `γ L 1 b` term in its extra column. `tests/test_lapkrr.py` fixes the
  choice in both directions.
  `--method lapkrr` with `--unlabelled`, `--manifold-weights` and `--neighbours`;
  `tests/test_lapkrr.py` (27 tests); `benchmarks/run_lapkrr.py`, registered in `run_all.py`.
  **The one design decision the entry leaves open, and it is the reason every co-field reader
  still works.** The activity of an unlabelled molecule is **nan**. A learner needing more than
  `(K, y)` is new in this program, and the alternative -- a second block of molecules handed to
  the learner on the side -- would have put the unlabelled molecules outside the training table,
  where `cofield_coefficients`, `training_contributions` and `atom_contributions` could not reach
  them. Marking the missing values keeps one training table and one expansion over it, so those
  three read the model unchanged and their sums still equal the prediction over all n terms.
  What that convention cost elsewhere was small and is all of it: `_cv_splits` builds the folds
  over the labelled molecules and keeps the unlabelled ones in the training part of every fold;
  `cv_loss`, `CMFModel.fit` and `nested_cv` take their statistics on the labelled molecules;
  `align_mixing` derives the field weights from the labelled molecules; and
  `dual_covariance_factor` gained the system above with one column per labelled molecule, so the
  co-field error band works on this learner too.
  **Part (i) fails, and it is the method that fails.** Half of the published training activities
  hidden, the three models scored on the published test set that none of them saw, settings chosen
  by cross-validation inside what each may see, means over five halvings: ridge on the visible
  half **+0.258** of R2pred, lapkrr with the hidden half unlabelled **+0.235**, ridge on every
  activity **+0.376**. So the hidden measurements are worth **+0.118** and the penalty recovers
  **-0.023** of it -- none. It is ahead on two of the eight sets, its interval excludes zero above
  on none, and on BZR (**-0.032 [-0.062, -0.007]**) and GPB (**-0.051 [-0.177, -0.004]**) it
  measurably loses. **Choosing both settings on the test set**, an oracle that cannot be used and
  is reported only to separate the two explanations, gains **+0.009** with the interval excluding
  zero on no set: there is no weight at which this penalty is worth anything on these series, so
  the failure is not the cross-validation missing it.
  **The cliffs the entry asked for do not explain the loss.** A pair of labelled molecules counts
  as similar at a field cosine of 0.9 or more -- the cosine of F3, applied to two molecules
  instead of two co-fields; F3 fixes the measure and not a cutoff, so the cutoffs are the
  benchmark's and are stated with the counts -- and as a cliff when it is similar and the
  activities also differ by at least one log unit. Between **22 %** (BZR) and **63 %** (THER) of
  the similar pairs are cliffs, but the rank correlation between that share and the gain is
  **-0.33**, and between the mean activity difference of a similar pair and the gain **-0.38**.
  What lines up instead is the **size of the set**: rank correlation **+0.74** between the number
  of labelled molecules and the gain. The penalty loses most on the smallest sets and nothing at
  all on the largest. The smoothness assumption is not what these sets break; there are simply
  too few molecules for a second regularisation parameter to be chosen on.
  **Part (ii) passes, quietly.** The two LIT-PCBA sets under the protocol of E4 and E8, with the
  held-out fold given to the learner as the unlabelled library: no difference in AUC, in the
  enrichment factor at the top 1 % or 5 %, or in BEDROC against either `krr` on +-1 labels or
  `svc` excludes zero below it, so no enrichment is lost. It passes partly because the method
  reduces to its reference: on ESR1_ant the folds chose a penalty weight of zero in all five
  folds, so the model fitted there *is* kernel ridge regression and every difference against it
  is exactly zero. Over part (i) the weight zero was chosen in half of the forty fits.
  **Neither does the neighbourhood size rescue it**: 5, 10, 20 neighbours and the untruncated
  graph give +0.452/+0.410/+0.428/+0.419 on GPB and +0.506/+0.506/+0.506/+0.514 on DHFR, none of
  them reaching ridge on the labelled half.
  **Why it is kept.** The implementation is right, which the tests show rather than claim: on two
  thin curved bands of points with one label each -- the situation manifold regularisation was
  written for -- it turns an R2 of +0.02 into +0.91. What fails is the match between that
  situation and an aligned congeneric series of a few dozen molecules, which is what every data
  set in this repository is. Two things make it worth having anyway. It is the only learner here
  whose co-field is built from molecules that were never measured, so a picture can be drawn over
  a library instead of over a training set. And the weight zero is inside its grid, so trying it
  on a larger or less congeneric collection risks nothing: the cross-validation can switch the
  penalty off, and half the time it did. **Kernel ridge regression stays the default.** Numbers in
  `benchmarks/results/lapkrr/table.md`, the manual (*Molecules without an activity*) and the
  README.
  **Not done:** the graphical interface, which has nowhere to name a second set of molecules, so
  the learner is on the command line and in the library only; the one setting of
  `--unlabelled` where the item might still pay, namely a library far larger and more varied than
  the labelled set, for which this repository has no set with measured activities to test against;
  and the untested guess that a weight shared across sets, or a weight chosen by the evidence
  rather than by the folds, would avoid the loss on the small sets.

* **E11. A field autoencoder with an analytic decoder.** Kernel PCA on the CMF kernel is the
  linear autoencoder of the field space, and the program has it twice: as the coordinates of the
  GTM map (`cmfqsar/gtm.py`) and as the `kpca` applicability-domain score of `cmfqsar/oneclass.py`.
  What it cannot give is a pre-image. A field reconstructed by kernel PCA is a sum of training
  fields: it can be drawn on the grid, but it is not a set of atoms, and nothing can be sampled
  from it. This item adds the nonlinear autoencoder without leaving the field space. The
  *encoder* maps a molecule to a code of a few dimensions. Its input is the whitened kernel to a
  few hundred landmarks, the feature vector of `cmfqsar/lowrank.py`, so the encoder sees the
  molecule exactly as the kernel does and needs neither a grid nor an atom order. The *decoder*
  maps a code to a fixed number of pseudo-atoms, each with a position and one weight per field
  type, so its output has the same form as every other field in the program. The *loss* is the
  squared distance between the input field and the decoded field in the field Hilbert space,

      ||f - f'||^2 = k(f, f) - 2 k(f, f') + k(f', f'),

  and all three terms are sums of overlap integrals of atom-centred Gaussians. The loss is
  therefore in closed form and is differentiable in the positions and weights of the pseudo-atoms;
  `cmfqsar/gradients.py` already holds the derivative of a Gaussian overlap with respect to the
  atom positions and weights. Rule 3 holds: no grid enters the training. The pseudo-atoms are the
  pre-image that kernel PCA lacks. They are not a molecule, but they are the field a molecule
  would have to place, and that is what the design items consume: E3, MC5 and MC7 all score a
  candidate by its overlap with a target field.
  Four versions, in the order they are built:
  (i) *plain*: the reconstruction error of a new molecule is a nonlinear applicability-domain
  score, compared with the five scores of `cmfqsar/oneclass.py` under the protocol of E5;
  (ii) *denoising*: the decoder is trained to reconstruct the single-conformation field of a
  molecule from each member of its conformer ensemble (`cmfqsar/conformers.py`), or from the
  field with atoms removed at random, so that the decoded field is a consensus field with the
  pose noise averaged out. Judged by whether a model fitted on decoded fields beats the model on
  the raw fields on the same folds (rule 1). The fourth-dimension verdict says ensembles do not
  help on an aligned series, so the expected outcome is a null result, reported as such;
  (iii) *variational*: a Gaussian prior on the code, so that codes can be sampled and
  interpolated and a decoded sample is a hypothesis field. The overlap of a decoded field with a
  co-field is a differentiable function of the code, because the co-field is linear in the field
  (rule 2), so a code can be moved along the gradient of the predicted activity, decoded, and
  matched against the fragment libraries of E3 and MC7 to find a group whose field fits the
  decoded one. This is the inverse-QSAR step the plan does not have;
  (iv) *semi-supervised*: the encoder is trained on molecules that carry no activity, in the same
  frame, and the code then enters the predictive model as one more kernel view, a Gaussian
  kernel on the codes mixed with the five field kernels by the mixing of E6. The predictive
  model stays a kernel model and rule 2 holds. It is the neural counterpart of E10, whose
  result, that unlabelled molecules gain nothing on a congeneric series of a few dozen, is the
  expected outcome unless the unlabelled set is large and varied.
  **What does not change: the activity model.** The autoencoder is never the regressor. A code
  that enters a prediction enters it as a kernel, so the co-field, the Shapley values and every
  interpretation tool are untouched. That is why this item is not the convolutional network that
  "What is not planned" excludes: there the grid replaces the kernel and the network replaces the
  model; here the loss *is* the closed-form kernel and the model is the one the program has.
  **Needed:** a module `cmfqsar/fieldae.py` with the landmark encoder, the pseudo-atom decoder,
  the reconstruction, denoising and variational losses, and a `sample` and `pre_image` entry
  point; the overlap-kernel derivatives of `cmfqsar/gradients.py` exposed for a set of
  pseudo-atoms against a molecule; PyTorch as an optional dependency, in the same way as ORCA
  and xTB, with the module absent rather than broken when it is not installed; a benchmark script
  `benchmarks/run_fieldae.py`; a `cofield`-style grid export of a decoded field for the viewer.
  No graphical interface until a gate is passed (rule 5).
  **Data.** The item cannot be judged on a series of thirty molecules, where kernel PCA has as many
  components as it needs and any network is underdetermined. The training data are the sets of
  this repository that are large and share a frame: the COMPAS sets of part H (8,678 to 34,072
  molecules in a frame given by rule) and the docked pose sets of C1 where a series has more
  than a few hundred ligands. The invariant kernel of C5 has no decoder of this form, because the
  autocorrelation is not a field that pseudo-atoms can reproduce, so the item is for aligned
  tables only.
  **Gates**, one per version, each with the interval of rule 4:
  (a) on held-out COMPAS-1D molecules the relative reconstruction error
  `||f - f'|| / ||f||` of a decoder with M pseudo-atoms is below the kernel PCA reconstruction
  with the same number of latent dimensions; if it is not, there is no nonlinearity to use, and
  the item closes here;
  (b) the reconstruction error ranks the absolute residuals of a held-out fold at least as well
  as the best of the five one-class scores, by the rank correlation of E5;
  (c) on a series with a held-out active chemotype, a code sampled near the training actives,
  decoded and matched against the fragment library, puts a group of the held-out active in the
  first ten, which is the gate of MC7 used in reverse;
  (d) the semi-supervised kernel view is judged on the folds of E10 and gains nothing until its
  interval excludes zero.
  A version that fails its gate is reported and the module is kept, if at all, for the pre-image
  of (iii) alone, labelled under rule 5 as a display tool.
  **Risks.** The number of pseudo-atoms is fixed and their set is unordered; the overlap loss is
  invariant to their order, which is right, but it lets pseudo-atoms collapse onto one position,
  so a repulsion term or a cap on the weights will probably be needed. The optimiser can place a
  pseudo-atom where no atom could stand, inside another, and the design use of (iii) must filter
  such fields before matching. The whole item depends on PyTorch, which is the first such
  dependency in the library and must stay optional.
  **Version (i) built and measured 31 October 2026, and gate (a) passes at every width, which is
  what keeps the item open.** `cmfqsar/fieldae.py`: `FieldGeometry` and `geometry` (what the
  closed-form overlap needs to know about a field set), `overlap` (the Gaussian pair overlap of
  `kernels.py` written for PyTorch tensors, grouped by width exactly as `atom_kernel_block`
  groups it), `FieldTensors`/`tensors` (every molecule as padded arrays -- a padded atom carries
  zero weight and a zero-weight atom contributes nothing, so a batch of molecules of different
  size needs no mask), `LandmarkEncoder`, `PseudoAtomDecoder` (positions as `box * tanh`, so a
  pseudo-atom cannot leave the frame), `FieldAutoencoder` with `codes`, `pre_image` and `sample`,
  `fit`, `relative_errors`, `fit_pseudo_atoms` (the floor), `kpca_errors` (what it is compared
  with), `decoded_volume` and `export_decoded` (the grid export the item asks for, through the
  cube writer `cofields.py` already had). PyTorch is optional in the way Numba is: the module
  imports without it, `fieldae.available()` is false, and `pyproject.toml` carries a `fieldae`
  extra.
  **The measurement** (`benchmarks/run_fieldae.py`, `results/fieldae/table.md`): COMPAS-1D with
  the field set, attenuations, field scaling and random0 split of the model of record of
  `run_compas.py` (6,942 / 868 / 868). The module's closed-form self-overlap agrees with the
  diagonal of that benchmark's stored kernel to 7e-08 relative over all 8,678 molecules, which is
  the precision of the stored float32 kernel. Gate (a), the relative reconstruction error on the
  held-out part at 32 pseudo-atoms, decoder against kernel PCA at the same number of latent
  dimensions: **2 dimensions 0.291 against 0.340; 4: 0.217 against 0.285; 8: 0.132 against 0.216;
  16: 0.083 against 0.145; 32: 0.070 against 0.082.** The decoder is ahead at every width, by
  most at eight, by least at thirty-two where kernel PCA has components enough; and the
  comparison favours kernel PCA, which gets the training mean free on top of its components and
  need not produce atoms.
  **The floor, which the item did not ask for and the gate cannot be read without.**
  `fit_pseudo_atoms` fits pseudo-atoms to one molecule directly, with no code: 8 pseudo-atoms
  reach 0.188, 16 reach 0.092, 32 reach 0.043 and 64 reach 0.073 on 40 held-out molecules of 56
  atoms. So at 8 pseudo-atoms the decoder (0.200) is at the floor and the pseudo-atoms are the
  limit; at 32 (0.132 against 0.043) the code is the limit; and beyond 32 the direct fit itself
  stops improving, which is the optimiser, not the representation -- the risk the item names
  about pseudo-atoms collapsing, for which `min_pseudo_distance` is the diagnostic and the
  repulsion term of `_repulsion` the remedy.
  **Gate (b) fails, and it is the more informative of the two.** The reconstruction error as an
  applicability-domain score, against the five one-class scores of `cmfqsar/oneclass.py` under
  the protocol of E5 (`cmfqsar/errorpred.py`), scored on the errors the model of record of
  `run_compas.py` made on its own held-out part (R2 +0.593, RMSE 0.263 eV): rank correlation
  **-0.059** for the autoencoder against +0.120 for the distance to the centre of the training
  set, +0.061 for the fifth nearest neighbour, +0.052 for the 1-SVM, +0.050 for the one-class
  Gaussian process and +0.001 for the kernel PCA distance; risk-coverage efficiency 0.467 against
  0.566 for the best. The autoencoder is last of the seven. The explanation is the property that
  wins gate (a): the decoder is trained to reconstruct every molecule of the field space and a
  nonlinear decoder generalises that to molecules unlike the training set, so reconstructing well
  stops being evidence of being near it. Note also that on this task every estimate is weak --
  the best rank correlation is +0.120 and the efficiencies lie between 0.50 and 0.57 -- so what
  the gate establishes is an ordering, not that any of them works well.
  **What the worst case is.** The single worst reconstruction of the held-out part is benzene, at
  a relative error of 1.68: the one molecule of one ring where 652 of the 868 have ten. The
  number of pseudo-atoms is fixed, so a molecule far smaller than the set gets many more of them
  than its field needs. Within the sizes the set is made of the error is steady and grows mildly
  (0.09 at seven rings, 0.14 at ten, rank correlation with the ring count +0.25). A decoder whose
  pseudo-atom count follows the size of the molecule is the obvious remedy and is not built.
  **Not done on 31 October 2026 (versions (ii) to (iv) were measured on 4 December 2026, in the
  paragraph below):** versions (ii) denoising, (iii) variational and (iv) semi-supervised, so gates (c)
  and (d) were not approached and `sample` draws from a Gaussian fitted to the training codes
  rather than from a variational prior -- it is the pre-image entry point the design items need
  and is labelled as what it is; no subcommand and no panel, which rule 5 now allows since gate
  (a) passes; the loss is minimised in single precision, which is reliable while the relative
  error is above about 1e-3 (two orders of magnitude below anything measured here) and would
  need double precision below that; and continuous integration does not exercise the module,
  because installing PyTorch there costs a large download for one optional module.
  **Versions (ii) to (iv) measured 4 December 2026. Gate (ii) is not met. Gate (iii) is met by
  small margins. Gate (iv) is met as written, and two controls show that the autoencoder is not
  what produces it.** `cmfqsar/fieldae.py` gained a variational encoder (`variational=True`, a
  weight `beta` on the Kullback-Leibler distance to the standard normal, and `sample` from that
  prior), denoising training (`corrupt` removes atoms and moves the others, and `fit` takes the
  features of the corrupted copies as `noisy`), `overlap_matrix` (the closed-form overlap of
  every set of atoms with every other, with a gradient) and `code_kernel`. 13 new tests.
  `benchmarks/run_fieldae_versions.py` states the gates in its docstring before any number; the
  data are COMPAS-1D with the model of record and the split of `run_fieldae.py`, and every
  autoencoder has 16 code dimensions and 32 pseudo-atoms
  (`results/fieldae_versions/table.md`).
  (ii) *Denoising.* The corruption is atoms removed with probability 0.1 and a step of 0.1 A for
  the others, two copies per training molecule. On a corrupted input the reconstruction error is
  0.118 against 0.172 for the plain autoencoder, and on a clean input 0.096 against 0.083. The
  gate is the one the entry states: a kernel ridge model on the decoded fields of 2,000 training
  molecules beats the model on the raw fields. It does not. The mean absolute error on the 868
  test molecules is 0.176 eV for the denoising decoder, 0.170 for the plain decoder and 0.145 for
  the raw fields; denoising minus raw is +0.030 eV (interval +0.018 to +0.043). The decoded kernel
  agrees with the raw kernel (correlation 0.993 to 0.997), and the small differences cost
  accuracy. COMPAS-1D has one conformation per molecule, so the plan expected a null result.
  (iii) *Variational.* Three weights, 1e-4, 1e-3 and 1e-2, were trained, and the rule chose 1e-4:
  the largest weight whose validation error is at most 1.2 times that of the plain autoencoder
  (0.0845 against 0.0838; 1e-3 gives 0.105). The prior and the reconstruction pull against each
  other: at 1e-4 the code stays far from the prior (distance 41) and at 1e-2 it is near (5.0) but
  the reconstruction error is 0.210. Part (c1): 500 decoded samples from the prior have a largest
  cosine overlap with the training set of 0.970, against 0.961 for samples from the Gaussian
  fitted to the codes of the plain autoencoder (difference +0.009, interval +0.007 to +0.010);
  met, by a small margin. The pseudo-atoms of a sample can stand almost on each other (smallest
  distance 0.14 A), so a sample is a field and not a molecule. Part (c2): 100 validation
  molecules, 20 steps of 0.1 along the gradient of the prediction of a ridge model on the raw
  fields (the gradient passes through the decoded pseudo-atoms, so no grid enters), decoded and
  matched to the 868 test molecules. The predicted gap falls from 3.14 to 1.59 eV; the measured
  gap of the matched molecule falls from 3.197 to 3.120 eV, a change of -0.076 (interval -0.134
  to -0.020), and a move in a random direction changes it by +0.018 (-0.040 to +0.079). The
  direction is right and the size is far below the prediction: the steered fields leave the
  region of real molecules (cosine overlap with the match 0.972 before, 0.964 after), where the
  model extrapolates. The fragment library of the entry was replaced by the 868 test molecules,
  because MC7 did not pass its own gate and COMPAS has no fragments to hold out.
  (iv) *Semi-supervised.* A Gaussian kernel on the codes, with the median distance as its width,
  is mixed with the joint kernel of record by evidence mixing. 200 and 1,000 molecules carry a
  label (ten draws each) and the other training molecules do not. The error on the test molecules
  is 0.199 and 0.163 eV for the fields alone and 0.189 and 0.146 with the code; the differences
  are -0.010 (-0.013 to -0.008) and -0.017 (-0.023 to -0.012), so the gate of E10, an interval
  below zero at both sizes, is met. Two controls were added after that first run and are not part
  of the gate. A Gaussian kernel on the field distance, with no autoencoder, gives 0.181 and 0.127
  (-0.018 and -0.035). A Gaussian kernel on 16 kernel PCA coordinates gives 0.185 and 0.135. Both
  gain more than the code, so the gain comes from adding a Gaussian-shaped kernel to the overlap
  kernel and not from anything the autoencoder learned. The variational code gives 0.186 and
  0.139, which is also behind the first control.
  **What follows.** Under rule 5 nothing is built on (ii) or (iv). The variational option and the
  pre-image stay in the module as a research tool. The control of (iv) raises a question that is
  not part of this item: a Gaussian kernel on the field distance, mixed in by evidence, lowers
  the error by 9 % at 200 labels and 22 % at 1,000 on COMPAS-1D. It has not been tried on any
  other set, and no claim is made until it has.
  **The Gaussian view on eight sets, measured 4 December 2026.** The Gaussian layer was already
  known (`docs/benchmark.md`: +0.027 in q2 on about 86 sets), so the open part was the form of
  the control: a Gaussian kernel as one more term, with its weight set by the evidence and no
  width searched. `benchmarks/run_gauss_view.py` measures it against the linear kernel and
  against the searched layer on eight logP, solubility, boiling-point and vapour-pressure sets
  (1,002 to 4,059 compounds), with 100, 300 and 1,000 labelled compounds and ten draws each,
  the cosine-normalised field autocorrelation kernel of the logP benchmark at one width per
  set. The gate was written before the first run: the interval of mixed view minus linear
  below zero on at least 6 of 8 sets, a mean relative change of at most -3 %, and at most 2 %
  behind the searched layer. **The gate is met:** 8 of 8 sets, -8.6 % at the largest size of
  each set, +0.1 % against the searched layer (-8.7 % against linear). The gain grows with the
  labels: -1.7 % at 100, -6.5 % at 300, -9.7 % at 1,000 (three sets), from -18.6 % on the
  PHYSPROP boiling points to -2.6 % on the eChemPortal vapour pressures. So the form works as
  the searched layer does and needs no width search; it is not better than the layer. A
  program option for it is possible and is not built (`results/gauss_view/table.md`).
  **The option, built 4 December 2026.** `--kernel-layer mixed` (`CMFModel`, the window, `cmf build`
  and `cmf build-crystals`). The weights come from `mixed_layer_weights`, the same evidence mixing as
  the benchmark, on at most 2,000 training molecules. They come from the activities, so `fit`
  cross-validates with weights derived inside every fold, the search is by the evidence only
  (`--select evidence`; a cross-validated search is refused), and classification, the
  support-vector learners, a warped activity and site models are refused. The derivative code
  (`gradients.py`, `nonlinearity.py` including the second derivatives, `shapley.py`) covers the
  layer, and the finite-difference tests of those modules run with it. 13 new tests.

## F. Interpretation (months 4 to 9)

* **F1. Case studies.** Shapley values, field differences, pharmacophores and complementarity have
  tests but no worked example. Three FEP series with crystal pockets, each worked through end to end in a
  script under `examples/` and a section of the manual, judged by a medicinal chemist. Paper 7 is
  written from these.
  **Done 26 October 2026, except the part that needs a chemist.** `examples/case_studies.py` runs
  one of three series from end to end -- model, the three checks, co-fields masked at two standard
  deviations, pharmacophore, Shapley decomposition by rings and the pieces between them, field
  difference between the weakest and the strongest molecule, complementarity with the crystal
  pocket, and the HTML report -- and `benchmarks/run_cases.py` keeps the numbers so the manual's
  three sections can be rebuilt from them (`docs/manual.md`, "Three series, worked through").
  **The three cases** were chosen by measuring every set in `examples/openff` and
  `examples/schindler` that ships a pocket and keeping the best models among different target
  families: `openff/ptp1b` (a phosphatase, 22 ligands),
  `openff/mcl1` (a protein-protein interaction groove, 25) and
  `schindler/cdk8` (a kinase, 33, the widest activity range at
  4.18 log units).
  **What they produced**, and the first one is the most useful:
  - `ptp1b` **does not survive its own y-randomisation**: q2cv +0.499
    against a best-of-thirty shuffle of +0.539, p =
    0.065. It is kept as the case that stops at the check, with the
    two warning signs named: a training fit of R2 +0.975, and
    R2pred +0.147 on the held-out third where the selection fold gave
    +0.824.
  - `mcl1` reads cleanly: q2cv +0.548, R2pred
    +0.581, best shuffle +0.098. The
    hydrophobic and steric fields carry it and the donor field is *worse* than useless
    (electrostatic +0.032, steric +0.062, hydrophobic +0.071, hba +0.037, hbd -0.077). **Burial alone correlates with activity at
    +0.698 while the full complementarity score reaches
    +0.254**: a score that averages five terms is three
    times worse than one of them.
  - `cdk8` is acceptor-driven (electrostatic +0.043, steric -0.015, hydrophobic -0.024, hba +0.099, hbd -0.061), and almost none of its map survives its own error
    bar (electrostatic 4%, steric 6%, hydrophobic 4%, hba 7%, hbd 0%). Its pocket file says nothing, because a site trimmed at 8 A around a
    shallow hinge leaves most of a ligand outside it (burial 0.014
    against 0.588 on `mcl1`).
  **One method fix came out of it.** "Which fields does this series need" was being answered by a
  kernel norm, which cannot answer it: the field kernels are scaled to unit mean diagonal before
  they are mixed, so all five come out at about 20 % whatever they contribute. The script removes
  each field and refits instead, and that is the number quoted above.
  **Not done, and it is the half the item cares about:** no medicinal chemist has judged any of
  this. Paper 7 is written from a chemist's reading of these maps, and what exists now is the
  material for that reading, not the reading. Also not done: the other 70 sets that have a pocket,
  and a case where the pharmacophore is tested by screening rather than by inspection.
* **F2. The uncertainty of a co-field.** The co-field is `Σ a_j X_j(r)`; under the GP the dual
  coefficients have a posterior covariance, so the co-field has a posterior variance at every grid
  point in closed form. Render only the regions where the co-field exceeds twice its standard
  deviation; the rest of the isosurface is noise and should not be shown. This is cheap, new, and
  changes what every co-field picture means.
  **Done 25 October 2026**, with one correction to the item's own wording. `cofield_variance`,
  `cofield_with_error` and `mask_noise` in `cmfqsar/cofields.py`; the **hide noise** tick in the
  3D view, `pharmacophore --min-z`, and the report masking its pictures and its pharmacophore by
  default (`report --cofield-z`, 2 by default, 0 to draw everything).
  **The correction.** What is computed is not a posterior variance. Under the Gaussian process
  whose kernel this is, the prior on the field weight function is white noise on L2: the value at
  a point is not a random variable, and the pointwise posterior variance is infinite everywhere.
  The finite Bayesian quantity is the variance of the overlap with a probe field of non-zero
  width, which is the GP variance of a prediction for a one-atom molecule placed there and is
  already implemented. What is computed instead is the other half of the question: the molecules
  and the kernel held fixed, the noise in the activities propagated through the fit, which is the
  question a co-field picture actually provokes. The item's own formula -- the dual coefficients
  carry a covariance, so the co-field carries a variance -- is right; only the word "posterior"
  was wrong. A unit test checks the closed form against three hundred refits on noisy activities
  and the two agree to a few per cent.
  **Measured on the eight Sutherland sets** (`benchmarks/run_cofield_error.py`), co-fields on a
  0.8 A grid, the training set then resampled with replacement thirty times and refitted -- a
  harder perturbation than the formula models, since it moves the molecules too: the mask keeps
  **30 %** of what would have been drawn, and what it keeps holds its sign under resampling
  **97.8 %** of the time against **90.6 %** for what it cuts, a difference of **+0.072** with a
  95 % interval of [+0.064, +0.083], in the same direction on **8 of 8** sets.
  Two things the measurement adds. The threshold is **conservative**: the bootstrap moves the co-field
  only 0.6 times as far as the closed form allows for, so cutting at two standard deviations is
  really cutting at about 3.2 of the bootstrap's, which follows from taking sigma to be the
  out-of-fold error rather than the assay's noise alone (`--sigma` sets it directly). And the
  thing it gets right is *where* the uncertainty is, the two orderings agreeing across the grid
  at a rank correlation of **+0.82** -- which is what a mask needs, a mask being an ordering with
  a cut-off.
  So the item's claim holds: it is cheap, it is new, and it changes what every co-field picture
  in the program means, the report's included. Between a half and five sixths of a drawn co-field,
  depending on the field, is shape the measurement error could have produced.
* **F3. Co-fields compared.** The overlap of two co-fields is a closed-form similarity between two
  models: two targets (selectivity, again), two series on one target, or one series across rounds
  of active learning. A table of co-field overlaps is a map of SAR transfer.
  **Done 25 October 2026**: `cmfqsar/transfer.py` and the `transfer` subcommand, which takes two
  model files and prints the per-field cosines, or several and prints the matrix. The overlap is
  `a^T K_f(A,B) b` -- one matrix product on the kernel block between the two training sets -- and
  the cosine is the number to read, since it is invariant to the units of either activity, to the
  mixing coefficients and to the field scaling, and so compares the shapes of two demands rather
  than their sizes. A test checks the closed form against the same integral on a 175 000-point
  grid; they agree to four decimals.
  **Measured** (`benchmarks/run_transfer.py`): every Sutherland set split into its chemotypes, a
  model on each group of fifteen or more with the attenuation shared across the set, every
  ordered pair scored by the cosine and by how well one model orders the other group's molecules.
  Two halves of one chemotype -- the control, where the SAR is the same by construction -- agree
  at a mean cosine of **+0.401** and transfer at rho **+0.673**; two different chemotypes of one
  target agree at **+0.178** and transfer at **+0.334**. The cosine separates the two cases by
  **0.22**, and within the chemotype pairs the cosine and the transfer correlate at rho
  **+0.667** over 64 pairs. The item's claim holds: a table of co-field overlaps is a map of SAR
  transfer.
  **What it depends on.** Two co-fields are functions on one space only if their molecules were
  posed in one frame. `incompatible` checks what the model files allow -- both linear, both on
  the overlap kernel, the same fields with the same attenuations, overlapping training boxes --
  and refuses with the reason; it cannot check whether two alignments mean the same thing, and
  nothing in the cosine would reveal that they did not.
  **Not done:** the same comparison for models in different frames, which needs the two training
  sets aligned to each other first and is really the alignment problem again; and the GUI, where
  a matrix of co-field cosines would belong beside the chemical-space map.
* **F4. A model report.** One command that writes an HTML or PDF report of a model: statistics,
  the three validation checks, the co-field pictures from fixed viewpoints, the Shapley table for
  the extremes of the series, and the pharmacophore. This is what a user hands to a colleague who
  will never start the application.
  **Done 25 October 2026**: `cmfqsar/report.py` and `cmf_cli.py report model.cmf`. One
  self-contained HTML page — every picture a base64 PNG inside it, so it survives being emailed or
  attached, and it prints to PDF from any browser. Seven sections: what the model is; the
  statistics with the observed-against-predicted plots beside them; the validation that was
  actually run; the mean absolute contribution of each field; the co-fields projected onto the
  three coordinate planes (the signed extremum along each viewing axis, with the training atoms
  for scale — a projection rather than an isosurface, since a report has no camera); the two
  extreme molecules with their exact field Shapley values and largest atom contributions; the
  pharmacophore and the provenance.
  Two rules it keeps and that are the point of it. Everything is read from the model file, so a
  report costs no refitting and **cannot disagree with the model it describes** (`evaluate_test`
  now keeps the test activities beside their predictions so that the file alone is enough to draw
  the scatter). And **a check that was not run is reported as not run**, never silently omitted,
  which is the difference between a report and an advertisement. For everything else a missing part is reported rather
  than causing a failure: a nonlinear kernel loses the co-fields, the contributions and the pharmacophore and
  keeps the rest.
  About three seconds for a 50-molecule model with the co-field pictures, under one with
  `--no-cofields`.
  **Not done:** the PDF writer of the item's text (a browser prints the page, which is enough),
  the 3D isosurface renders a GUI screenshot would give, and F1's case studies, which are what
  would make a report explain a model rather than only state facts.
* **F5. Pharmacophore export.** The typed features with tolerance spheres of
  `cmfqsar/pharmacophore.py` in a format a pharmacophore-screening program can read, so the
  co-field can be used as a query outside CMF.
  **Done 26 October 2026**: `write_pharmit`, `write_pml` and `write_query` in
  `cmfqsar/pharmacophore.py`, reached from `pharmacophore --query FILE` (the extension picks the
  format: `.json` a Pharmit session, `.pml` the LigandScout-style XML). Three things the export
  is explicit about rather than silent on. A query is a conjunction, so only the strongest
  `--enable-top` features are written switched on and the rest are written disabled. A
  hydrogen-bond feature is written without a direction, because a co-field has none. And three of
  this program's feature types cannot be expressed at all -- `bulk`, which asks for atoms of any
  kind, and the disfavoured `polar`, `acceptor_bad` and `donor_bad`, which name one kind of group
  as unwelcome where a query has only the exclusion sphere, which forbids every atom -- so they
  are reported as left out.
  **Measured** (`benchmarks/run_query.py`): the query, matched by the rule a screening program
  uses, separates the most active quarter of the held-out molecules at an AUC of
  **0.665** against **0.495** for the same features moved to
  random places in the same box -- a paired difference of +0.170, 95 %
  interval [+0.102, +0.238], ahead on 36 of 40 splits. The model
  it was read from reaches **0.861** on the same molecules.
  So the places the co-field picks are better than chance and much worse than the model: the
  export is a lossy summary whose value is that it can be used outside the program. That is what the item
  asked for, and the measurement says what it costs.
  **Not done:** a conformer-generating matcher (the benchmark matches molecules already posed in
  the training frame, which overstates the quality of any query), and the MOE and Phase formats.
* **F6. Kernel canonical correlation analysis: what the field sees that another view does not.**
  A view is one description of the same molecules -- one kernel over them. The program builds
  several: the five-field CMF kernel, the quantum fields of `cmfqsar/cdft.py`, the ECFP4
  Tanimoto kernel of `benchmarks/run_fusion.py`, the pocket complementarity of
  `cmfqsar/complementarity.py`. What no tool here answers is how much two of them say the same
  thing, and, more useful, **which part of the field is the part a second view does not
  contain**. Canonical correlation analysis (CCA) answers exactly that question: given two
  descriptions of the same objects it finds the pair of directions, one in each description,
  whose projections correlate most strongly, then the next such pair uncorrelated with the
  first, and so on. The kernel form (KCCA) does it with kernels in place of coordinates, which
  is what CMF needs because its description of a molecule has no coordinate vector.
  With centred kernels `K` and `L` on the same molecules, the pairs are the solutions of the
  generalised eigenproblem `[[0, KL], [LK, 0]] v = rho [[K^2 + c K, 0], [0, L^2 + c L]] v`,
  where `rho` is the canonical correlation and `c` is a ridge. The ridge is not an option. With
  `c = 0` and invertible kernels every canonical correlation is exactly 1 and the directions
  are arbitrary, which is the classical failure of KCCA and the reason this item is measured
  against a permutation control rather than against its own correlations.
  Two properties make it a CMF tool rather than a general one. A canonical direction on the
  field side is a vector of dual coefficients, the same object as a fitted model's, so
  `CMFModel.cofield_coefficients` turns each component into a co-field with no new
  interpretation code; rule 2 is satisfied because the direction is linear in the field. And
  with the features of B6 both sides become matrices of m columns and the eigenproblem is m by
  m, so the cost does not grow with the number of molecules.
  **The degenerate case has to be stated first, because it is the obvious way to misuse the
  method.** With the activity as the second view, that view has one dimension, and CCA with a
  one-dimensional second view returns the ridge regression of the activity on the first view,
  up to a scale factor. "KCCA-QSAR" in that sense is kernel ridge regression under another
  name and predicts nothing new; the only use of the case here is as a correctness check, that
  the first canonical direction reproduces what `cmf build` fits at a matched ridge. The method
  earns its place only when both views are rich.
  **The pairing to measure first** is the CMF kernel against the ECFP4 Tanimoto kernel, because
  it puts CMF's own premise to the test. The field is three-dimensional and the fingerprint is
  not; the canonical correlations say how much of the field space the fingerprint already
  holds, and the field directions that correlate with nothing on the fingerprint side are the
  part that is genuinely three-dimensional. Those directions have co-fields, so the answer is
  not a number but a picture of where the three-dimensional information sits. Both kernels
  exist today, neither needs an alignment that the repository does not have, and the eight
  Sutherland sets carry them.
  Needed: `cmfqsar/kcca.py` with the centred regularised eigenproblem, solved on the n by n
  kernels for a small set and in B6's feature space for a large one, with the ridge chosen on
  folds by the **held-out** correlation and never by the training correlation; a whole-molecule
  Tanimoto kernel in the library (`cmfqsar/bioisostere.py` has one for substituents only, and
  `benchmarks/run_fusion.py` has `ecfp4_similarity` which should move into the library); a
  permutation null; the F3 cosine to compare the two co-fields of one component; and
  `benchmarks/run_kcca.py`. Two to three weeks, most of it measurement.
  Gate, in three parts, each with the interval of rule 4. (i) **The correlations are real**: the
  canonical correlations on held-out molecules stay above the correlations obtained when the
  pairing between the two views is shuffled. (ii) **The uncorrelated part carries activity**: a
  model built on the field directions that the fingerprint does not contain predicts activity
  better than a model built on the same number of directions that it does contain. (iii) **The
  components are readable**: the two co-fields of one shared component resemble each other, by
  the F3 cosine, more than the co-fields of two components taken at random do.
  What a failure settles is worth as much as a success. If every field direction that carries
  activity is also in the fingerprint, then on these sets the three-dimensional field adds
  nothing a two-dimensional descriptor does not, which is a measured answer of the same kind as
  D5 and belongs in the README whichever way it comes out. If part (i) fails, the ridge was too
  small and the correlations were the degeneracy above, not chemistry.
  **Other pairings, in the order they become possible.** The quantum fields against the
  empirical ones, on the corrosion sets where both are computed and cached
  (`benchmarks/run_cdft_kernels.py`), which asks what the conceptual-DFT field adds beyond the
  shape and charge the empirical fields already carry. The ligand field against the pocket
  field, which is the classical chemogenomics use and the most valuable one, and which this
  repository cannot do yet: `examples/pockets/` holds one pocket per data set, so a kernel over
  targets needs several targets whose ligands share a frame, and that is the alignment problem
  of part C. The item is deliberately not a learning item: using the shared space as features
  for a predictor belongs with E4 and E6 and is not claimed here.
  **Done 28 October 2026**: `cmfqsar/kcca.py`, the `kcca` subcommand, the whole-molecule
  Tanimoto kernel as `cmfqsar.descriptors.fingerprint_kernel` (which `run_fusion.py` now
  uses), and `benchmarks/run_kcca.py`. The eigenproblem is solved through the spectra of the two
  centred kernels, as the singular value decomposition of
  `diag(sqrt(k/(k+c))) U^T V diag(sqrt(l/(l+c)))`; the ridge is relative to the mean eigenvalue
  of each view and chosen by the mean held-out correlation over all pairs, never by the training
  one; the shuffled pairing is the null for every component; `component_model` turns a direction
  into a model whose co-field the existing code draws. The degenerate case is a unit test: against
  a one-dimensional view the first direction gives the fitted values of kernel ridge regression at
  the matched ridge exactly, and the dual vector itself when the kernel has full rank.
  **One deviation from the text of gate (ii).** It asked for a model on the directions the other
  view does not contain against a model on the same number it does contain. Fitted on the
  canonical variates that comparison measures nothing, because the variates are whitened by
  construction and a regression on them has lost how much the molecules vary along each
  direction, which is the prior kernel ridge regression rests on (on the thrombin set a model on
  *all* the variates fell to q² 0.0 where the field model reaches 0.6). The gate is therefore
  measured on a projection: a direction counts as contained when the other view explains more
  than half of its variance on held-out molecules, the field kernel is split into its part inside
  those directions and the rest, and kernel ridge regression is fitted on each with the
  regularisation chosen inside the folds. The two parts have different dimensions; a random
  subspace of the contained part's dimension is run beside them as the control for that.
  **Measured** (`benchmarks/run_kcca.py`, the eight Sutherland sets, the five fields at the
  evidence's attenuation against ECFP4). (i) holds: the leading pairs hold out at **0.93 to
  0.99** on every set against about 0.2 for the shuffled pairing, and 83 % of all pairs clear it.
  (ii) comes out against the premise: the fingerprint contains **14 %** of the field's directions
  on average, and that part predicts the activity at q² **+0.478** against **+0.162** for the
  rest and +0.528 for the whole field; the difference is below zero with its interval on **7 of
  8** sets (−0.32 on average), and a random part of the contained part's size reaches +0.024, so
  it is the directions and not their number. (iii) holds, on two field views of the same molecules
  (the file's poses against poses moved by up to 10° and 0.5 Å, since a fingerprint has no
  co-field): the co-fields of the two sides of one component agree at **+0.83** against 0.05 for
  different components, on all eight sets. So on the Sutherland series a two-dimensional
  descriptor already holds the field directions that carry the activity; the three-dimensional
  remainder adds little, which is the fourth-dimension finding from the other side, and the whole
  field still beats either part.
  **The other two pairings, measured 28 October 2026.** *The quantum fields against the
  empirical ones* (`benchmarks/run_kcca_quantum.py`): view A the three reactivity fields (f+, f−,
  the dual descriptor, one Gaussian per atom weighted by the condensed index), view B the five
  empirical fields. On the 49 series of the GFN2-xTB stage of D3, 78 % of the pairs hold out
  above the shuffled pairing and the empirical view contains **23 %** of the quantum view's
  directions; that contained part predicts the activity at q² **+0.181** against **−0.058** for
  the quantum view's own part, with the interval below zero on **20 of 49** series and above
  zero on 3 (`hammett_sym`, the one series where the quantum field was built to matter, and the
  pfkfb3 and eg5 free-energy sets). The empirical view alone reaches +0.364 and the whole quantum
  view +0.272. (*Measured again 14 November 2026* after the SF5 record of the Hammett files was
  repaired: the interval is above zero on 2 series and no longer on `hammett_sym`, where the
  difference is now −0.018 [−0.124, +0.082]. The present program on the faulty record gives
  +0.110 [+0.033, +0.184], so that exception came from one faulty structure. The means are
  +0.184 for the contained part, −0.058 for the own part and +0.273 for the whole quantum view.) So what the reactivity fields know about the activity is the part of them that
  shape and charge already contain, which is why adding them to the five fields gained little in
  D3 and in the corrosion study; it is a statement about the condensed atom-centred form of the
  fields, not about conceptual DFT. The four ORCA corrosion series (20 to 29 molecules) say the
  same with intervals that all cover zero. *The ligand field against the pocket*
  (`benchmarks/run_kcca_pocket.py`): the chemogenomics form needs several targets whose ligands
  share a frame, which the repository does not have, so the pocket's view of a ligand is its
  interaction profile with the stored binding site, the complementarity resolved by residue and
  interaction type (`cmfqsar/complementarity.py`), as a linear kernel. On the 21 free-energy
  series with a binding site in the ligands' frame (two Schindler sets resolved to a pocket 30
  to 50 Å away and are refused by a frame check), 83 % of the pairs hold out and the profile
  contains **35 %** of the field's directions; but the contacts predict at q² −0.010, the
  field's own part at +0.018, the profile alone at −0.015 and the whole field at +0.180, with the
  interval covering zero on 16 of 21 series and the rest on both sides. Under rule 4 that is no
  result for where the activity sits, and it says two other things: the contact profile is not a
  predictor on its own on sets of 22 to 44 ligands, and the whole field predicts better than
  either of its parts, so the split costs more than it tells on sets this small.
  **Not done:** the cross-target form of the pocket pairing, which is the alignment problem of
  part C; the feature-space solver for B6's landmarks, since every set here fits the n by n form;
  and the GUI.
* **F7. The co-field of a nonlinear model.** A kernel layer (D-series, `kernel_layer`) made the
  program refuse the co-field, and the Shapley values were the only map left. But the layered
  prediction `Σ a_j g(K(X, X_j), K(X, X), K(X_j, X_j))` is a differentiable function of the field,
  and its derivative at one molecule is a field: `C_fX = Σ a_j g_s(X, X_j) x_fj` plus, without
  normalisation, a term along X's own field, with `g_s` the layer's derivative (`2γg` for the
  Gaussian layer, `(π − θ)/π` for the arc-cosine one, both closed forms). It is the co-field of
  the linear model tangent to the nonlinear one at X, and it reduces to the ordinary co-field for
  the linear layer. On top of it: the spread of the local co-fields over the training molecules
  (mean and standard deviation on a grid, read off the same per-molecule field matrix the noise
  band of F2 uses) and a non-linearity index per field, the share of the local co-fields' squared
  norm that their spread makes up, from the Gram matrix `B K_f B^T` without a grid.
  **Done 1 November 2026.** `cmfqsar/nonlinearity.py`; `CMFModel.training_field_basis` (the
  co-field basis without the linearity check); `cmf cofield --kind local|spread`;
  `tests/test_nonlinearity.py`, whose decisive test moves one atom's weight and checks the
  prediction moves by the overlap of the local co-field with the change of the normalised field,
  for all three layers and both normalisation conventions; manual section *The co-field of a
  nonlinear model: one per molecule*. Measured on the Hammett set
  (`benchmarks/run_nonlinearity.py`): the index is 0.10 for σp, 0.20 for σm, 0.32 for π and 0.41
  for σp·π, a target made non-additive on purpose; the Gaussian layer gains 0.10 to 0.16 in q² on
  the three constants, so they are not linear in the normalised field (π grows with the size of
  the substituent, which a cosine-normalised kernel does not see — a likely reason, not tested);
  the spread maps are stable under refitting on four-fifths of the set (r ≥ 0.96) except on π
  (0.87; its mean map 0.54 at λ = 10⁻⁴).
  *Measured again 14 November 2026* on the repaired Hammett files (see item EC5): the four
  indices are the same to two decimals, the Gaussian layer gains 0.10 to 0.14, and on π the
  stability is 0.85 for the spread map and 0.49 for the mean map.
  **Second derivatives, done the same day.** Taken with respect to the amplitudes of probe atoms
  (finite, and the kernel normalisation differentiated exactly; `Tangent` in the same module), as
  the pair-interaction field (`pair_interaction_field`, `cmf cofield --kind pair`), the curvature
  field, the gradient field, and the atom interaction matrix with its eigenmodes
  (`atom_interactions`, `interaction_modes`, `--kind modes`); checked against second differences
  of the prediction with probes on the atoms and in free space, both conventions, linear and
  Gaussian layers; the arc-cosine layers are refused (cusp). Validated on a set made for it
  (`benchmarks/run_interactions.py`: 105 para-disubstituted benzenes, σ(X) + σ(Y) against the
  same plus 1.5 σ(X) σ(Y)): the fitted cross derivative regressed on the designed one has slope
  1.87 (r 0.73) for the interacting activity and 0.06 (r 0.30) for the additive one, the pair
  field near Y 1.43 against 0.08, stable under refits (0.97); the layer overstates the pair term
  and is curved within a group too (2.4 times the designed cross RMS), and where the curvature
  sits does not separate the two activities — the signal is the size.
  **Not done:** the interaction modes in the span of the training fields (the n by n eigenproblem
  of the field-space Hessian), which the atom-weight modes replace; the chain rule to atom
  positions; the arc-cosine layers; and the GUI, which still shows the refusal.
## G. The application and the tool (continuous)

* **G1. Subcommands.** Alignment is spread over flags of `build` and `predict` and the `hetero`
  subcommand; give it a subcommand of its own, `align` (by confidence, by MCS, in the pocket), and
  add `diagnose` (C6), `screen` (B3), `cofield` (grids and cube export without the GUI), ~~`report`
  (F4)~~ **done** and `benchmark` (A4).
  **Done 26 October 2026.** All six exist: `diagnose` arrived with C6, `screen` with B3, `report`
  with F4, and this item added the other three.
  **`align`** takes the four criteria the program has and puts them behind one `--by`: `mcs` (the
  common substructure with a reference molecule), `field` (maximum field similarity to a
  reference, to a model's training set or to the set itself), `variance` (the confidence criterion
  of the 2019 paper, with `--flexible` for the torsions) and `pocket` (that confidence with the
  complementarity term). It prints what it did per molecule, then how far the set moved, and
  writes nothing without `--out`, because an alignment that is not kept is a measurement and a
  command that silently rewrites a file is a trap. `--max-rmsd` is the displacement guard, and
  `--judge` adds the mean field similarity within the set afterwards.
  **`cofield`** writes the co-fields as Gaussian cube files, which any viewer opens, and prints
  the peak of each field and the share of the covered grid that stands more than `--z` standard
  deviations from zero -- the quickest way to see how much of a map is worth looking at.
  `--kind molecule` and `--kind overlap` give one molecule's field in the model's frame and that
  field weighted by the co-field, which is the picture that explains a prediction.
  **`benchmark`** runs `benchmarks/run_all.py` through the tool, with `--list`, `--check`,
  `--tables`, `--manifest`, `--readme`, `--data-root` and `--orca` passed straight through. It
  needs the source checkout and says so rather than failing obscurely.
  `tests/test_cli_subcommands.py` drives all three through `cmfqsar.cli.main`, including the four
  alignment criteria and the four ways each command refuses what it cannot do.
  **Not done:** the alignment flags on `build` and `predict` still exist, because scripts and the
  benchmarks use them; `align` is the new way in, not a removal.
* **G2. Projects.** A project file that holds the data set, its poses before and after each
  alignment, the settings, the model and the results, so a session can be reopened; undo of an
  alignment step; a panel that compares two models on the same molecules.
  **Done 28 October 2026.** `cmfqsar/project.py` holds the pieces without Qt: a pose snapshot
  (every conformer of every molecule), `PoseHistory` (last in, first out, bounded at fifty),
  `Project` with `save_project` / `load_project` (a joblib dump like a model file; the molecules
  travel as RDKit binaries with their properties) and `compare_models` (per-molecule rows, RMSE
  and r² per subset, agreement of the two prediction vectors). The application keeps a snapshot
  before each of the nine steps that move molecules, *Undo last alignment step* (Ctrl+Z) restores
  it and discards the model as any alignment does, *Save project* / *Open project* carry the data
  set, the history, every panel's settings (captured by attribute name, so a new widget needs no
  change), the model with its indices, the search table, the validation report, the log and the
  protein; a `.cmfproj` on the command line reopens the session. *Compare two models on these
  molecules…* opens a sortable table with a CSV export. `tests/test_project.py` covers the round
  trip, undo order and bound, the comparison, and the application's own save, reopen and undo.
* **G3. The library as an interface.** The classes the README already presents (`CMFModel`,
  `FieldSet`, `AtomTable`, `Dataset`) become the documented stable surface, with a notebook per
  workflow (aligned series, frameless series, screening) under `examples/`.
  **Done 31 October 2026.** The surface is nine names, declared in `cmfqsar/__all__` and imported
  from the package root: the four the item lists, plus `FieldSpec`, `MoleculeFields`, `ModelStats`,
  `build_fields` and `load_dataset`, which is what the manual's own examples use. The promise is
  stated in the package docstring, in the manual (chapter *Using it as a library*, section *The
  stable surface*) and in the README: within a major version a name is not removed or renamed, and
  a recorded argument keeps its name, its position and its default, while new arguments may be
  added after it. `tests/test_stable_surface.py` is what makes that checkable rather than a
  promise in prose: it records the arguments of ten entry points, fails when one disappears or
  changes its default or its place, fits and predicts through the surface alone, and reads the
  manual chapter itself, so an example there cannot go on importing a name the package no longer
  has. Whole signatures are deliberately *not* compared -- a model gains a field almost every
  week, and a test that failed on every new field would be deleted within a month.
  **The notebooks.** Four already existed and the item's third workflow did not:
  `docs/tutorials/05_screening.ipynb` is screening, on the 88 thrombin inhibitors against the 100
  presumed inactives of `examples/decoys/THR_decoys.sdf`. It runs in 3 s and shows what the item
  is really about: the lower confidence bound ranks better than the prediction (AUC 0.92 against
  0.83, enrichment at 10 % of the list 3.42 against 2.74 of a possible 4.45), and it says why the
  number is optimistic -- two COX-2 decoys outrank every inhibitor, the background was posed by
  field similarity, and 129 molecules make the top fractions meaningless.
  **Deviation from the item's text:** the notebooks live under `docs/tutorials/` and not under
  `examples/`, with `run_tutorials.py` to execute them so that the committed outputs come from the
  current code. The manual and the README point there, and moving them now would break the Colab
  links that are already published.
  **Not done:** the notebooks are not executed in continuous integration (`run_tutorials.py
  --check` exists and the workflow does not call it, which needs the `tutorials` extra in
  `requirements-lock.txt`), and the stable surface has no deprecation mechanism -- a name that
  does have to change would have to change in a major version with nothing to warn the caller
  first.
* **G4. The manual grows with the program.** Each feature lands with its manual section and its
  benchmark script in the same commit, as the probe fields and descriptors did; `docs/make_manual.py`
  rebuilds the PDF.
  **Done 31 October 2026, as far as a program can decide it.** No check can say that a section was
  *written*; two checks catch the omissions that matter, and `benchmarks/run_all.py --check` now
  runs both. First, **every registered benchmark is named in the manual** -- by its name, its
  results folder or its script. Five of the 73 were not when the check was written, and the gap it
  found was real: the manual described the ORCA stage at length and never said what it gained.
  It now does, with the numbers (`corrosion_qm`: mean q2 +0.382 for the five ordinary fields
  against +0.348 with the quantum fields and descriptors added, and +0.218 for the descriptors
  alone; `am_eu`: +0.803 against +0.803 for the ORCA charges; against the Hammett series, where
  Hirshfeld charges take sigma-meta from 0.70 to 0.79, because a substituent constant is a
  statement about resonance). `cdft_kernels`, `cofield_error` and `designloop` were quoted without
  a reference to the file the numbers come from, and now carry one. Second, **the typeset manual is
  the manual**: `docs/make_manual.py` writes `docs/CMF_manual.sha256`, the hash of the Markdown it
  read, and both `--check` commands compare it with `docs/manual.md` as it stands. A PDF carries
  its build date, so two builds of one source are different files and the PDF itself cannot be
  compared with a rebuild; the hash of the source can be, and it answers the question that matters
  -- has the manual been edited since the PDF was made? `tests/test_documents.py` runs both checks
  in the suite, and also drives each of them into failure on a temporary copy, because a check
  that has never failed is not known to work.
  **Not done:** nothing checks that a *feature* brought a manual section, only that a benchmark
  did, so a feature with no benchmark can still arrive undocumented; and the same hash mechanism
  is not applied to `docs/figures/` (`make_figures.py --check` redraws them instead, which costs
  minutes) nor to `docs/api.md` (`make_api.py --check` regenerates it, which is cheap and exact).
* **G5. Other platforms.** The application has been run on Windows only. Linux and macOS through A2
  first, then the high-DPI and OpenGL differences the 3D view will meet there.

* **G6. One documented command per stored result (5 and 6 November 2026).** Rule 6 says that one command
  rebuilds every table. For a script that is run once this holds by construction; for a script run
  several times with different options it holds only if two things are true, and for
  `benchmarks/run_hammett.py` neither was. The fault was found while item D11 re-ran the
  benchmarks its charge repair touched.
  **Done 5 November 2026.** The two rules are now stated, implemented and tested. First, every
  option that changes a number enters the tag that names the files a run writes. The tag used to
  leave out the whole protocol -- the targets, the fold count, the α and λ grids and the
  single-field fits -- so a run over one target wrote its seven rows over the twenty-one rows of the
  full run and the table then showed less than it claimed. It also exempted
  `examples/hammett/hammett.sdf` from the tag, so naming the single-conformer set by its path wrote
  over the default run's `summary.csv`, while `--single`, which is the same data set, did not. The
  tag now covers the protocol and gives one name to the two ways of naming that set.
  Second, the registry lists one command per stored summary file. It had listed four, of which two
  were the same command (the default and `--sdf examples/hammett/hammett_sym.sdf`, which *is* the
  default), one wrote `summary_qm_q_hirshfeld.csv`, a file the repository does not keep, and four of
  the six stored summaries came from commands only the README showed, two of them from no document
  at all. So `cmf benchmark --compute hammett` rebuilt three of the six stored results, added a
  seventh the table then grew a block for, and left four untouched. The registry now lists the six.
  Each run also writes `run<tag>.json`, its own command and options, and `table.md` prints that
  command above each table; a stored file with no command says so instead of looking documented.
  `tests/test_hammett_runs.py` has 17 tests and reads the stored file names from `git ls-files`, so
  a file left behind by an exploratory run cannot pass as a stored result.
  *What re-running the six found.* Four of the six came out byte for byte identical, which is worth
  recording in itself: the two with Hirshfeld charges, which the charge repair of D11 cannot touch,
  and the default run, which D11 had already recomputed. The two Gasteiger **ensemble** variants had
  not been recomputed after D11, because D11 restricted its Hammett re-run to the one command whose
  output it could attribute, and they moved by small amounts: with the five fields, uniform weights
  give $q^2$ 0.6982 to 0.6949 for $\sigma_m$, 0.6864 to 0.6890 for $\sigma_p$ and 0.7054 to 0.7115
  for $\pi$, and Boltzmann weights 0.7000 to 0.6981, 0.6855 to 0.6884 and 0.7042 to 0.7104. No
  verdict changes: the conformer ensembles still change nothing on this series.
  *And the comparison table in the README was wrong in four cells*, which is what a table built by
  hand from six files costs. One cell was stale: D11 moved the single-conformer $\pi$ value from
  0.7091 to 0.7154 and left 0.71 in the README, where 0.72 belongs. One was a rounding mistake made
  when the table was written: 0.7567 was entered as 0.75. The other two are the ensemble numbers
  above, 0.6949 and 0.7104, which were entered as 0.70 for $\sigma_m$ and 0.70 for $\pi$. All four
  are corrected. The table itself stays hand-written, so this remains possible; `table.md` is the
  generated record and the README quotes a selection from it.
  **The same two rules on the hop benchmark, 6 November 2026.** `benchmarks/run_hops.py` had the
  fault in a different form, found while asking whether item BT7 was completely implemented. Every
  run wrote the same file names, so the quick look the script's own usage lines offer,
  `--max-structures 60`, wrote its small numbers over the stored measurement; and the registry
  listed one command where the repository keeps the results of two, so `profile_fine.json`, the
  fine co-field profile the manual draws as a figure, was rebuilt by no documented command. The
  tag now covers which prepared set is read, how much of it, the envelope widths, the radius of
  the environment, the cutoffs of the site-resolved reference, the folds, the seed and the number
  of bootstrap draws; the options that only
  choose which parts of a run are done leave the tag alone, because they change no stored number.
  Each run writes `run<tag>.json` and `table.md` prints that command. The registry lists both
  commands, and a new field of the registry names the command that prepares an input a benchmark
  only reads: `prepare_hops.py`, which `--compute` does not run, because it needs the network and
  its result is kept in the repository. `tests/test_hops_runs.py` has 23 tests.
  `benchmarks/run_litraj.py`, the external check of item BT7 added the same day, was written to
  both rules from the start: its tag covers the prepared sample, how much of it, the envelope
  widths, the radius of the environment, the cutoff of the site-resolved reference, the folds, the
  seed and the bootstrap draws, its one command is in the registry beside the command that
  prepares its input (`prepare_litraj.py --fetch`, which downloads someone else's data and is not
  run by `--compute`), and `tests/test_litraj_runs.py` has 22 tests, the last of which asks the
  prepared sample to name the source and the licence of the labels it carries.
  *What re-running the two commands found.* Nothing stale, in contrast to the Hammett set, which
  is itself worth recording: the re-run passes the stored results through every change the library
  has had since 31 October, the charge repair of item D11 included. `hosts.json` and
  `profile_fine.json` came out byte for byte identical. Every number of `public.json` is
  identical and only the recorded run time differs. The disordered conductors moved in the fourth
  decimal (the transfer correlation +0.2730 against +0.2733, the frame kernel leaving one
  structure out $q^2$ -0.0644 against -0.0643), which is the order of the kernel's own summation
  and changes no reading. What the re-run did correct is the cost the registry states: 30 minutes,
  against the 67 and 40 minutes the two commands take on this machine.

## H. Beyond medicinal chemistry (year 2)

The 2019 paper names materials design as a target; the Am/Eu result, where geometry is decisive
and counts predict nothing, is the first case.

* **Separations.** Extractant series for other ion pairs with the multi-task model; the
  selectivity co-field as the design tool.
* **Catalysis and physical organic chemistry.** The Hammett paper is the entry: ligand libraries
  with a shared frame (phosphines, N-heterocyclic carbenes) and rate or selectivity as the
  activity. Sybyl typing has to be extended for metal centres before the indicator fields apply;
  that extension is EC4 below, and electrocatalysis is where the series with a free frame are.
  Properties of an atom rather than a molecule (pKa, NMR shifts, site reactivity) are the LP
  items below: the same kernels on a sample the program does not yet have.
* **Host–guest chemistry and delivery systems.** The cyclodextrin tables are the first
  fixed-host series, and the invariant kernel is the model for them, since the guests of one
  host share no frame. Binding to an excipient, release and solubility gain are functions of
  the constant the model predicts; the items are the SC section below.
* **Peptides.** `mittal/AMPH1` is 130 decapeptides that no configuration models, and the reason is
  a 3.2 Å superposition error over a flexible chain. It is the test case for C2 and C3 together, and
  the plan expects it to stay hard. Item MC10 of part I is the route that gives up on aligning
  whole peptides.
* **Field-based similarity for reactions.** Fields of reactant and product in one frame, with the
  difference field as the description of the transformation. Exploratory; no commitment until C is
  done. Item PO3 below (24 November 2026) makes it a plan item, the continuous reaction field,
  with a gate and a data set.

### Materials science: the extensions the crystal kernel asks for (25 October 2026)

The periodic autocorrelation kernel (`cmfqsar/periodic.py`, kernel source `periodic`, command
`build-crystals`, measured in `benchmarks/results/matbench_phonons/`) is the first CMF model of a
crystal, and the block mixing coefficients of the invariant kernels came with it. What it settled:
a typed pair-distance kernel per atom of the cell is invariant to cell, origin and orientation and
reads as chemistry through its co-pattern; the inverse square root of the mass is the field that
matters for the top of a phonon spectrum; the taper is needed; the background subtraction, right
for structure comparison, costs accuracy on a property that depends on composition times density; and
fifty element-indicator fields dilute the kernel in a way the block weights halve but do not remove.
What it cannot do is the list below, ordered by the code each item needs. Rule 1 applies unchanged
with the four-field periodic model (electrostatic, steric, electronegativity, 1/√m, background
kept: MAE 92 cm⁻¹ on Matbench phonons) as the reference every item has to beat on the same folds.

**Small (days each)**

* **M1. Lower-dimensional periodicity.** Polymers as 1D-periodic repeat units and slabs as
  2D-periodic surfaces already pass through the ASE neighbour list with mixed boundary conditions,
  but the background term of `periodic_autocorrelation` divides by the cell volume. It needs the
  repeat length or the surface area, and the slab case needs the height channels of the surface
  kernel (`SurfaceSpec` in `cmfqsar/invariant.py`). Opens surface energies, work functions and
  facet-dependent adsorption. Measure on a slab set against the surface kernel alone.
  **Done 31 October 2026: the background per area or repeat length, the images that read the
  flags, and the height channels of a layer; measured on the 1,103 JARVIS-DFT 2D monolayers.**
  **What was built.** In `cmfqsar/periodic.py` the uniform background is the pair histogram of
  the same weights spread uniformly over the *periodic* directions alone, every atom keeping its
  place across the others: `(1/M) sum_lm w_lf w_mg J_d(h_lm)` with `M` the volume, area or
  repeat length (`periodic_measure`, `CrystalFields.measure`), `h_lm` the separation of the pair
  across the non-periodic directions and `J_d` the shell integral (crystal), the tail of the
  ring integral from `h` (layer: pairs at distance r between atoms a height h apart lie on a
  ring of radius sqrt(r^2 - h^2), so their count is 2 pi r dr for r >= h) or the axis integral
  (chain: 2 du in the axial coordinate), tabulated once per spec in `_background_profile` and
  read by interpolation; the l = m terms and the second moments of a disordered site (M2) are
  in it as before. For a crystal the code path and the numbers are unchanged (the existing tests
  compare against the shell integral to 1e-9). `image_translations` and `cell_images` make no
  translation along a non-periodic direction, so the periodic overlap kernel of a layer does
  not see its own copy across the vacuum. `slab_autocorrelation` is the second half: with
  `z_max > 0` in `PeriodicSpec` (`pbc_z_max`, `pbc_z_step`, `pbc_oriented` on the model;
  `--heights`, `--height-step`, `--oriented` on `build-crystals`) the descriptor of a layer is
  the in-plane distance of each pair resolved by the heights of both atoms above the mean plane
  of the layer, images and self term included, with the background removed per unit area
  exactly (the ring integral times the product of the height-weighted sums), both orders of a
  pair of different field types summed as the surface kernel sums them, the second moments of
  disordered sites kept, and the result averaged over the two faces unless `oriented`. It
  refuses a structure not periodic in exactly two directions. `centre_layer` gathers a layer
  that a file leaves split across the cell boundary; `--pbc ab` sets the flags that a POSCAR
  or CIF does not carry; `lattice_spread` reports the area of a layer. `benchmarks/run_jarvis2d.py`
  is the measurement and is registered in `run_all.py`.
  **Tests** (`tests/test_periodic_layers.py`, 17): a MoS2 layer gives the same channels with 5
  and 25 A of vacuum, under an in-plane supercell, a rotation of the whole frame, a shift along
  the normal and a leaning third lattice vector, with and without the height channels, while
  the same file flagged as a crystal changes with the vacuum; atoms spread at random over a
  plane at random heights give subtracted channels that are noise about zero and a subtracted
  term equal to the formula (the ring integral checked against a simulation), and a random tube
  around a chain axis the same; a chain does not see its box; the images stop at the vacuum and
  the periodic overlap kernel of a layer does not change with it; a split layer is gathered to
  the same descriptor; MoSSe is told from its mirror image by the oriented descriptor and not
  by the default, which is the mean of the two; the height sum recovers the in-plane distance
  distribution with images; a model with height channels fits, predicts, survives a save and a
  load and the command line takes a layer.
  **Measurement** (`benchmarks/run_jarvis2d.py`; `benchmarks/results/jarvis2d/table.md`): the
  1,103 JARVIS-DFT 2D monolayers, band gap, formation energy and exfoliation energy per atom,
  5 outer folds, width/regularisation/Gaussian scale chosen in 10 inner folds. Flagged as
  crystals the channels change by a median 50 % when the vacuum is
  doubled, flagged as layers by 1e-15; the crystal flags lose no accuracy within
  the set because JARVIS uses nearly one vacuum (median 20.6 Å, nine in ten within 15-25 Å). The
  per-area background does not improve the linear model (gap 0.82 /
  0.819 / 0.829 eV for crystal flags / layer flags kept / layer flags
  per area, mean predictor 1.05; formation 0.329 /
  0.349 / 0.37 eV/atom; exfoliation 66.4 /
  68.3 / 74.7 meV/atom): it removes the areal density of each pair of
  field types, as the phonons measurement found for the volume background. With the Gaussian
  layer: 0.68 eV, 0.283 eV/atom,
  56.1 meV/atom per area, against 0.67 /
  0.269 / 53.5 on the crystal flags and
  0.668 / 0.274 / 53.7 kept.
  Under the Gaussian layer the three are within the fold spread: the gain is the kernel's. With
  the 66 fields the per-area background still costs under it (gap
  0.719 against 0.67 eV, formation
  0.312 against 0.269 eV/atom), so
  `--no-background` is worth trying on a layer as on a crystal, and it keeps the invariance to
  the vacuum. The height channels (+/- 3 Å every 1 Å, four fields, 10290 channels)
  gain on every target with the linear kernel (0.785 eV, 0.349
  eV/atom, 63.7 meV/atom) and, with the Gaussian layer, on the exfoliation energy
  (51.2 against 56.1 meV/atom, R²
  0.30 against 0.14; the best result on that target,
  the crystal flags under the same kernel giving 53.5 and R²
  0.24) but not on the gap or the formation energy; oriented = symmetric
  within the fold spread. The
  66-field models: 0.679 eV / 0.271 eV/atom /
  67 meV/atom with the background kept, 0.732 /
  0.311 / 64.3 per area, no gain from the Gaussian layer.
  **Open:** heights with the element indicator fields (memory), nanotubes (NT4), a molecule on a
  periodic slab (EC6), a second monolayer set (C2DB) to measure the transfer across vacuum
  conventions that the crystal flags cannot make.
* **M2. Partial occupancy and configurational ensembles.** Solid solutions and disordered sites
  need the field weights multiplied by the site occupancy; `structures_from_matbench` takes the
  majority species today. Special quasirandom structures and MD snapshots are the periodic
  analogue of the conformer ensemble and reuse the mean-map averaging of `ensemble_fields`,
  generalised by D4's `combine_members` to members with their own atoms. The fourth-dimension verdict says to
  expect little; measure once, on a solid-solution set, and keep the mode only if it is exact and
  costs nothing when unused.
  **Done 31 October 2026, exact and free when unused, and it opens the conductor families to
  BT7.** The ensemble is treated by its mean field, which is what the mean-map kernel does, and
  for independently occupied sites that mean is closed form: `crystal_fields` gives every site
  the occupancy-weighted weights of the species that share it (`periodic.site_species`,
  `read_disordered` for a CIF with partial occupancies, `read_structures` hands such a CIF to
  it), the overlap kernel of two mean fields is the mean kernel of the two ensembles exactly,
  and the periodic autocorrelation keeps the second moments of each site for the three places
  where a site meets itself (the self term, its own periodic images, the background), so that
  the descriptor is the exact mean over the configurations too. Tests enumerate every
  configuration of a small disordered cell and check both to 1e-10; an ordered structure goes
  through the same code with identical results. The oxidation states of a fractional composition
  come from the combination of common states nearest to charge balance, every known state when
  those cannot (mixed valence). In `hops.py` every site the mobile ion holds at any occupancy is
  a site a hop can start from, the hop records both occupancies, the fingerprint of the symmetry
  reduction includes them, and the bond-valence landscape is built from the ordered framework
  (the sites the ion does not hold, each with its majority species), which is exact when only
  the mobile sublattice is disordered. No special quasirandom structures and no snapshots: the
  independent-site mean makes them unnecessary for the kernel, and correlated occupancy is what
  they would add, which this item did not measure.
  **Measured** on thirteen structures of the Crystallography Open Database
  (`examples/hops/disordered/`: Ta-doped cubic and tetragonal garnets, two perovskites, LGPS,
  two NASICON phases, Li2.92N, two LISICON phases, Li3PO4, beta-Li3PS4), ten with partly occupied
  or shared sites: 6408 hops, 298 distinct, 298 with a
  bond-valence barrier. The percolation thresholds of the hop network agree with those of
  `bvlain`'s own grid where the Li sublattice is the disordered part (cubic LLZO 0.40 against
  0.41 eV, LGPS 0.53 to 0.59 against 0.57 to 0.60, beta-Li3PS4 0.25 to 0.40 against 0.27 to
  0.42, Li2.92N 0.16 against 0.16, LISICON 0.45 to 0.49 against 0.47 to 0.52), which is the
  check that the hops between 1.5 and 4.5 A are the paths the landscape uses; the ordered
  NASICON has no Li pair in that window, and the tetragonal garnet and Li3PO4 differ because the
  network measures from the lowest site and the grid from its own minimum. The model is a
  different matter: the public model gives q2 -1.075 (correlation +0.273, error
  1.438 eV) on these hops, and within the set, one structure out at a time, the frame
  kernel gives -0.064 against +0.166 for the counts,
  -0.230 [-0.886, +0.143]: twelve labelled structures dominated by
  one garnet with 98 distinct hops, and barriers up to 15 eV where a straight path runs through
  an atom, are not a set a model can be measured on. The table is in
  `benchmarks/results/hops/table.md` and in the manual's section on migration paths.
  **Not done:** correlated occupancy (a pair of sites never occupied together), which the
  independent mean cannot express and a snapshot ensemble would; the shared La/Li site of the
  perovskites leaves with the migrating ion when it is a hop's end; no GUI.
* **M3. DFT arrays as fields without hand-made files.** Bader charges and magnetic moments enter
  as per-atom arrays (`prop:<name>`); a reader for VASP outputs (ACF.dat, OUTCAR magmoms,
  OSZICAR energies) feeds the kernel from the Li interface and Fe(110) runs directly. No new
  science; it removes the step every materials study has had to script by hand.
  **Done 30 October 2026.** `cmfqsar/vasp.py`: `structure_with_arrays` reads a run directory
  (`CONTCAR`, `ACF.dat`, `OUTCAR`) into an ASE structure whose arrays carry the net Bader
  charges (valence electrons of the pseudopotential, read from the OUTCAR, minus the Bader
  electrons; also set as the initial charges so that they survive extended XYZ), the raw Bader
  column, and the magnetic moments of the last magnetisation block when the run was
  spin-polarised. `crystal_charges` takes them under the charge model `"file"`, so
  `inorganic_fieldset(..., charge_model="file")` builds the electrostatic field from DFT charges
  with nothing written by hand. A count that does not match is refused rather than
  misassigned. 8 tests; the three hosts of the Li interface study are in `examples/hops/` in
  this form (mean Bader charges Li +0.89, P +3.63 to +3.68, B +2.31 to +2.35, O -1.55 to -1.60).
  **Not done:** no OSZICAR reader beyond the final energy of the OUTCAR, and no reader for
  other codes.

**Medium (one to two weeks each)**

* **M4. The periodic overlap kernel with co-fields in the cell.** For a fixed parent lattice,
  dopant and vacancy series, the real-space overlap integral with periodic images (a minimum-image
  or Ewald-like sum of the Gaussian pair overlaps of `cmfqsar/kernels.py`) gives the full CMF
  treatment, including a co-field drawn inside the cell, which the grid code of
  `cmfqsar/cofields.py` cannot do with open boundaries. This is the tool for the vacancy formation
  energies of the Li3PO4/Li3BP2O8/LiBO2 interface study, where the reciprocal form is a change of
  basis and the co-field is what the grant paragraph needs to show. Gate: the co-field of the
  vacancy energy must name the coordinating oxygens and the Li neighbours, and the model must beat
  the periodic autocorrelation on the same cells.
  **Built and measured 31 October 2026. The kernel is built and its properties are exact; the
  half of the gate that asks it to beat the autocorrelation is not met on the only public set
  large enough to try it on, and the measurement says why.**
  **What was built.** `cmfqsar/periodic.py`: `image_translations` and `cell_images` (the images
  of a cell out to a radius, measured from the box the cell spans so that one expansion serves
  every structure of a series), `expanded_cell_table` (the same for a whole table, cached on it
  because a grid search asks for it once per attenuation), `overlap_cutoff` (the radius at which
  the widest field of the set has fallen to 1e-6 of a peak overlap -- the cutoff rule of item B2,
  read from `kernels.py`), `periodic_overlap_kernels`, `periodic_self_overlaps`,
  `overlap_asymmetry` and `lattice_spread`. The kernel is the ordinary kernel evaluated against
  the image-expanded table, so the grouping by width, the cutoff and the compiled loop of item B5
  carry over untouched. In `cmfqsar/model.py` it is the `fields` kernel source with
  `pbc_overlap=True`, which routes `_pair_kernels`, `_self_overlaps`, `_training_side` and
  `cofield_basis` through the images: the normalisation, the scaling, the learners, the co-field
  and the per-site contributions are then the same code for a crystal as for a molecule, and the
  co-field drawn on a grid is periodic, which `cofields.py` could not do with open boundaries.
  22 tests, each on a property rather than a number: the open-boundary limit (with a box far
  larger than the fields reach the kernel *equals* `kernel_matrices` exactly), writing the atoms
  outside the cell instead of inside it (unchanged, while the open-boundary kernel of the same
  atoms moves by more than 1 %), the supercell (the raw integral multiplies, the cosine kernel
  does not), decomposition rule 3 (the per-site contributions plus the bias are the prediction to
  1e-6), the periodicity of the co-field, and the equivalence of the three oxygens of a cubic
  cell.
  **Two limits the tests pin down rather than hide.** The integral runs over the cell of the row
  and the images of the column, so with cells of different size the two orders are different
  integrals and the kernel is their average; `overlap_asymmetry` reports the disagreement, which
  is 7e-09 on one lattice and 17 % across a 2.5 % lattice mismatch, and is the number that says
  whether a set really is one lattice. And the image sum is truncated like the open-boundary
  kernel, so the invariances hold to that truncation and improve as the radius grows.
  **The measurement** (`benchmarks/run_periodic_overlap.py`, `results/periodic_overlap/table.md`):
  1,500 cells of `matbench_perovskites` with their formation energy -- the largest public set
  whose members share a cell topology -- five Matbench folds, the same four fields (the three of
  `INORGANIC_FIELDS` and the inverse square root of the mass, chosen by measuring the
  autocorrelation with three, four and seventeen fields: R2 +0.370, +0.495, +0.587) and the same
  ridge grid for every row. The cells are relaxed, so their lattice constants differ by up to
  82 % in volume, which is a frame error for a point-by-point comparison; the second frame gives
  every cell the mean lattice constant and keeps its fractional coordinates, which puts the set
  on one lattice exactly (spread 0, asymmetry 0).
  R2, and MAE in eV for the whole five-atom cell, which is what Matbench's target is:
  **autocorrelation as given +0.497 (0.384)**, autocorrelation on one
  lattice +0.494 (0.405), **periodic overlap on one lattice +0.479 (0.407)**, overlap with the
  images left out, as given, +0.448 (0.404), the same on one lattice +0.379 (0.435), **periodic
  overlap as given +0.350 (0.449)**.
  **What the table says.** The frame does to each kernel what it should: nothing to the
  autocorrelation (+0.497 against +0.494), which is invariant; **+0.129 to the periodic
  overlap**, the largest effect in the table and exactly what a kernel that compares fields point
  by point must show; and -0.069 to the same overlap with the images left out, which without them
  compares five atoms as a cluster that the rescaling only distorts. The overlap kernel does not
  beat the autocorrelation, and the reason is in the same column: the operation that gives it a
  frame takes the lattice constant out of it, and for a formation energy that is a strong
  predictor on its own. On a set of different compounds there is no frame to be had for free. So
  the kernel is for the series the item names -- one host lattice with a substitution, a vacancy
  or a dopant moved from site to site -- where the frame is given and nothing has to be rescaled
  to get it.
  **The co-field, which is the other half of the gate and the reason for the kernel.** Drawn
  inside the cell (`results/periodic_overlap/cofield.png`, the planes z = 0 and z = a/2 of a
  model on all 1,500 cells, R2 +0.483 on its own training set) it is periodic and its strongest
  features sit on the sites: the steric co-field has a deep negative lobe at the B site and at
  the oxygen and a positive one at the A site. The per-site form of rule 3, over a sample of 150
  cells: A +2.37 +- 0.58, B -6.16 +- 0.81, X -3.87 +- 0.55 eV, where the means carry a
  constant the bias cancels and the spread is the information -- the B site varies most. So the
  kernel does name sites, which is what the gate asks of the co-field; it names them on
  perovskites rather than on the Li vacancy cells, and the item's own gate is written for the
  latter. The asymmetry of the two orders of the integral over this set is 0.0 % on one lattice
  and 200 % in the cells as they come -- in the raw cells the two orders of one overlap can have
  opposite signs, which is the sharpest way to say that those cells are not a frame.
  **Not done:** the vacancy cells of the Li3PO4/Li3BP2O8/LiBO2 study themselves, which is where
  the item points the kernel and where the first half of the gate belongs: they live in another
  project and rule 6 wants them prepared by a script under `examples/` first, and the six sites
  computed so far carry no interval. No background subtraction of the kind the autocorrelation
  has (the overlap of two cells is dominated by the product of the mean fields, which carries
  composition and not structure; subtracting `V m_f^i m_f^j` would leave the fluctuation
  correlation and needs the same term in the per-site decomposition to keep rule 3). The training
  kernel is computed in full rather than by triangle, because the two tables differ in size, so
  it costs twice what a symmetric variant would. Probe fields are refused and the Shapley
  decomposition over sites with them. And there is no subcommand and no panel: rule 5 keeps them
  until a gate is passed.
* **M5. Site-resolved models.** The periodic channel sum is a sum over the atoms of the cell, so it
  splits exactly into one contribution per site, as the atom contributions split the overlap
  kernel. That gives a local co-pattern (which site carries the property) and a route to per-site
  targets: adsorption energies on different surface atoms, defect energies by site, NMR shifts,
  Bader charges. Needs site-centred features (the row of `T` for one atom), per-site targets in the
  data model and the decomposition in `top_channels`. Measured first on the Fe(110) adsorption
  energies resolved by site and on vacancy energies by site from M4's cells.
  **Done 1 November 2026, on two sets that were already in the repository rather than on the
  Fe(110) adsorption energies, which still need runs nobody has made. The split is exact; on the
  single-atom catalysts the site profile is level with cutting the site out of the sheet and
  level with the whole cell, which answers the question EC8 left open with "the cut is not
  needed" and not with "better"; and the local reading of a whole-cell model puts eleven times
  an even share of the weight on the metal site.**
  **What was built.** `cmfqsar/sites.py`: `site_autocorrelation` splits the periodic
  autocorrelation of a cell into one row per site by grouping the ordered pairs on the atom that
  stands first, with the self term, the second moments of a disordered site (M2) and the uniform
  background of each site in it; the mean of the rows is the descriptor of the cell to machine
  precision, for a crystal, a layer and a chain alike. The rows are not divided by the atom
  count, so a site profile does not change when the site is written in a larger supercell.
  `site_fields` makes a site a **sample**: a `CrystalFields` whose new `centre` field names the
  site, which `periodic.periodic_autocorrelation` answers with that site's row alone (the only
  change in `periodic.py`: four lines and a dataclass field), so `site_table` plus
  `CMFModel(kernel_source="periodic")` fits a set of sites with no new model code -- the
  normalisation, the block weights, the learners, the grid search and the file format are the
  ones a set of cells uses. One split per cell serves all of its sites (a one-entry cache keyed
  by the cell and the spec). `atomtargets.AtomTargets.from_arrays` is the data model of LP1 for a
  target that a structure file cannot carry: one array per cell, *not a number* where a site was
  not measured, with the folds of LP1 unchanged, which hold out whole structures.
  `shell_count_features` is the reference under rule 1 (the element at the site and the counts of
  each element in distance shells around it), and `site_contributions` reads a **whole-cell**
  model site by site: the cell's channels are the mean of its site rows and the linear layer is
  linear, so the prediction minus the bias is a sum of one number per site, exactly, which is
  rule 3 for the autocorrelation kernel; `site_top_channels` splits one site's number over the
  channels.
  **Tests** (`tests/test_sites.py`, 19): the mean of the site rows is the cell descriptor for a
  crystal, a layer, a chain, a supercell and a disordered cell, with and without the background;
  a site record's autocorrelation is its row; equivalent sites of a supercell get the same
  profile and the two kinds of site do not; a supercell, an origin shift and a rotation of the
  frame change nothing; the vacuum of a layer changes nothing; a change beyond the cutoff changes
  nothing while the same change inside it does; the folds hold out whole structures; a model on a
  site table fits, predicts and survives a file; the contributions of a whole-cell model sum to
  its prediction, for an ordered and for a disordered cell, and are equal for equivalent sites;
  the channels of one site sum to its contribution; a nonlinear layer is refused, as are the
  height channels of a layer; one cell is split once however many of its sites are asked for.
  **Measurement** (`benchmarks/run_sites.py`; `benchmarks/results/sites/table.md`), three parts.
  **The single-atom catalysts of EC8**, where one site of every cell is measured: 139 M@C(4-x)Nx
  sheets, the binding energies of H, O and OH on 133 of them and of OOH on 119 (thirty-five of
  the thirty-six bare sheets have been recomputed with plain PBE, so neither the pilot's numbers
  nor the first run of this benchmark are comparable and every reference is recomputed here),
  the pilot's three
  fold designs, every descriptor a family choosing its settings in an inner cross-validation of
  the same kind. Mean q² over the four endpoints, random / one metal held out / one motif held
  out: **the site profile +0.786 / +0.695 / +0.763**, the invariant kernel of the cut cluster
  (LP2) +0.802 / +0.738 / +0.725, its overlap kernel (EC8) +0.761 / +0.658 / +0.712, the
  autocorrelation of the whole cell +0.796 / +0.747 / +0.719, counts in shells around the site
  +0.720 / +0.144 / +0.722. In the twelve paired comparisons (four endpoints by three designs,
  the catalysts resampled) the site profile is level with every descriptor built from fields:
  four better and none worse against the cut-cluster overlap, two better and two worse against
  its invariant kernel, one better (the OH binding with a motif held out, +0.093) and two worse
  (the H and the OOH binding with a metal held out, -0.101 and -0.103) against the whole cell. It
  is clearly better than the counts in nine of the twelve. **So the site resolution of the
  periodic kernel does the work that cutting a cluster out of the sheet does -- which is what
  EC8's gate asked, and the cut is not where the pilot's accuracy came from -- and it buys no
  accuracy over the whole cell on a set whose cells differ only at one site.** The counts
  collapse to +0.144 when the metal is new, as the one-hot did in the pilot, while every
  descriptor built from fields keeps most of its accuracy. The set is small enough to move: one
  recomputed sheet, added between two runs of this benchmark, took every method's OOH q² from
  about +0.93 to about +0.77, and 29 more of them took it to about +0.70, so the differences
  between the methods are what this measurement gives and the absolute values are not. **The lithium sites**, where many sites of a cell are
  measured: the bond-valence site energy of all 104 Li sites of the three electrolytes of
  `examples/hops`, a fold being a whole compound. The model cannot place an unseen compound on
  the energy scale (offsets -0.12, +0.04 and +0.13 eV; the overall q² is negative for every
  method, the mean of the other compounds included, because with three compounds nearly all of
  the variance is between them) and inside a compound it ranks the sites (Spearman +0.78, +0.84
  and +0.55; q² about the compound's own mean +0.60 and +0.77 for the two whose sites differ by
  more than 0.01 eV). **A whole-cell model read site by site**: on the OH binding energy of the
  133 catalysts (q² +0.908 in five folds, 0.44 eV) the metal site carries 8.6 % of the weight,
  10.9 times what an even spread over the 127 sites would give, the metal with its four
  neighbours 16.4 % against 3.9 %, and everything beyond 5 Å less than an even share, 0.7 times
  it between 5 and 7 Å and 0.6 times beyond that; the
  channels at the metal name the d electron count for Pt@C4 and the electrostatic field at 2.0 Å
  for Fe@N4. The figure is `benchmarks/results/sites/contributions.png`.
  **What is open.** The height channels of a layer (M1) have no site split, so a site of a slab
  is described by distances alone and cannot tell a neighbour above the plane from one below it;
  the Fe(110) adsorption energies by site, which the item names first, still need the UMA or VASP
  runs, and so do defect energies by site; a set with many measured sites per cell **and** more
  than a handful of cells is the measurement the lithium set could not be, since three compounds
  cannot separate the offset from the ranking; and per-site targets have no subcommand and no
  panel, which rule 5 keeps until a gate is passed.
* **M6. Explicit reciprocal-space channels.** Order beyond the cutoff is invisible to a pair kernel.
  The low-|G| part of the typed structure factors, with the Gaussian form factor as the resolution
  cutoff, added as extra channels in the manner of the reciprocal half of an Ewald sum, restores
  long-range electrostatic and superstructure information; the same module gives the s-space
  co-pattern, the α-as-resolution reading and the Parseval test that the publication plan's theory
  section needs. Measure on the elastic moduli and formation-energy tasks, where long-range order
  should matter, against the real-space kernel with the same cutoff.
  **Done 1 November 2026. The channels carry what the item claimed: alone they are level with
  the best real-space cutoff on all three tasks with no neighbour list at all, added to it they
  gain clearly on one task of the three, and -- the result worth keeping -- they carry long-range
  order at a cost that does not grow with the range, where lengthening the real-space cutoff
  costs about 0.10 of R² on both elastic moduli. The width of the field behaves as the resolution
  the item said it was, and the Parseval test holds to one part in 1e13 on real structures.**
  **What was built.** `cmfqsar/reciprocal.py`: `ReciprocalSpec` lays out channels in |G| like the
  distance channels, `structure_factors` and `reciprocal_vectors` build the typed structure
  factors of one cell over the reciprocal lattice out to `q_max` (one plane of indices at a
  time, because the whole box of indices is many times the sphere it contains and a large cell at
  a high cutoff would cost gigabytes; `count_reciprocal_vectors` says what a request will cost
  and the call refuses one above a stated limit), and
  `reciprocal_autocorrelation` makes the channels -- the intensity of a pair of field types
  averaged over the directions of G, per atom of the cell. Three properties are exact rather than
  approximate: the uniform background is the G = 0 term and is left out, so no integral is
  approximated to remove it; the descriptor does not change with the choice of cell, because the
  one quantity that does not depend on G (the self scattering, and the second moments of a
  disordered site, M2) is added from its integral over the channel instead of being summed over a
  grid that a supercell makes denser; and the form factor exp(-a² q²) makes the width of the
  Gaussian field a resolution rather than a cutoff, since every atom enters every channel whatever
  the distances. `parseval_residual` is the identity the theory section needs: the real-space
  lattice sum of a Gaussian against the sum over the reciprocal lattice, computed by the
  neighbour list of `periodic.py` and by the structure factors of this module, so it tests the
  two against each other. `reciprocal_pattern` and `pattern_table` read a fitted model as weight
  times the spread of the channel, the ranking `top_channels` uses. `joint_features` puts the two
  descriptions in one matrix. The hook is `kernel_source="reciprocal"` in `model.py` (four
  options, a spec, a feature branch and the file format) and one dispatch in
  `periodic_channel_labels`; no model code is new.
  **Tests** (`tests/test_reciprocal.py`, 28): the reciprocal lattice is complete and bounded
  correctly for any shape of cell; the structure factor at G = 0 is the sum of the weights; the
  Parseval identity holds for a primitive cell and two supercells and at three widths; a
  supercell, another primitive cell of the same lattice, a shift of the origin and a rotation
  change nothing to 1e-12, while a different structure does change the channels; two cells whose
  substituted sites are 5.4 and 10.9 Å apart are identical to the real-space descriptor with a
  4 Å cutoff and different to these channels, and with 10.9 and 21.7 Å they are identical to it
  with a 10 Å cutoff as well -- which is the cutoff the benchmarks of this program use; the form
  factor falls with q and faster for a wider field; dropping the self term changes only a smooth
  curve and keeping G = 0 adds the forward scattering to the lowest channels; a disordered cell
  uses its second moments and is still independent of the choice of cell; a layer, a site record
  (M5) and a set built from two field sets are refused; the blocks and the labels line up and the
  shared helper of `periodic.py` hands a reciprocal spec to this module; a model fits, predicts,
  survives a file and reads back.
  **Measurement** (`benchmarks/run_reciprocal.py`; `benchmarks/results/reciprocal/table.md`).
  Three Matbench tasks -- the formation energy of `matbench_perovskites` and the two elastic
  moduli `matbench_log_kvrh` and `matbench_log_gvrh` -- 1,200 structures of each, the five
  published folds, the descriptor setting, the mixing weight and the ridge chosen inside every
  training fold, the two descriptions combined as `K = (1-t) K_real + t K_reciprocal`.
  *Alone:* R² +0.518 against +0.528 for the best real-space cutoff (formation energy), +0.778
  against +0.773 (bulk modulus), +0.728 against +0.735 (shear modulus); all three differences
  have an interval containing zero. *Added to the best real-space cutoff:* +0.066
  [+0.045, +0.090] on the formation energy, +0.015 [+0.002, +0.027] on the shear modulus,
  +0.008 [-0.005, +0.022] on the bulk modulus; the folds give the reciprocal kernel a weight of
  0.25 to 0.55. *The cost of range:* taking the real-space cutoff from 4 to 10 Å loses 0.102 and
  0.099 of R² on the two moduli, and adding these channels to the 10 Å descriptor gives back
  +0.102 [+0.052, +0.172] and +0.076 [+0.051, +0.103]; the number of reciprocal channels does not
  grow with the range. *Resolution:* on the bulk modulus, R² +0.785 at a = 0.15 Å falling to
  +0.587 at 0.7 Å, and at most 0.002 of change when the sum over G is taken to 12 Å⁻¹ instead of
  8 -- once the form factor has decided what is visible, summing further changes nothing.
  *The identity:* about 1e-13 over 120 crystals of the three tasks, worst case 2e-11. *Reading
  the model:* on the bulk modulus the channels that move the prediction most sit at q = 2 to
  3.5 Å⁻¹, a spacing of 1.8 to 3.1 Å. A fourth stage draws the concept on two cells built for the
  purpose (`--stage concept`): two substituted sites 5.4 and 10.9 Å apart give a real-space kernel
  of 1.000000 at a 4 Å cutoff and 0.9550 in reciprocal space.
  **What is open.** Three periodic directions only: a layer or a chain has a reciprocal lattice of
  lower dimension and the intensity then depends on the direction across the vacuum, so M1's
  structures are refused rather than approximated, and that is the first thing to add. No site
  split (M5), because a structure factor is a sum over the whole cell. The channels are blind to
  a mirror image, like every two-point descriptor, which is M10. The gain was measured against
  the autocorrelation on one field set of four property fields; indicator fields per element
  would make these channels the partial structure factors a diffraction experiment measures and
  were not affordable in the same comparison. And M12 (learning from measured G(r) and S(Q)) was
  held until this item reported: it carries signal, so M12 is now open.
* **M7. Rigid hosts as pockets.** `cmfqsar/protein.py` and `cmfqsar/complementarity.py` read a PDB
  protein; zeolite and MOF frameworks come as CIF files with periodic images and want a
  pore-centred frame. Once in, guest uptake and selectivity follow the ligand path, residue
  profiles becoming framework-atom profiles. The cyclodextrin example (`examples/cyclodextrin`)
  is the finite host that the periodic one must reproduce as a limit.
  **Built and measured 15 November 2026.** `cmfqsar/frameworks.py`: `read_framework`,
  `boxed_host`, `periodic_bonds`, `atom_types` (element and neighbour count across the boundary),
  `free_distance` (every image, radii by element, an element left out with a negative radius),
  `find_pores` (maxima of the free distance, refined, with an axis and a cage or channel label),
  `framework_pocket` (the images within a radius as a finite pocket, the home image first and in
  file order; residues are atom types or given units; `whole_molecules` for a crystal of
  molecules), `framework_pocket_fields` (charges from `crystal_charges` for an inorganic
  framework) and `type_profile`. 12 tests in `tests/test_frameworks.py`.
  `benchmarks/run_frameworks.py`. *The gate is met:* each cyclodextrin alone in a cubic box, cut
  at 12 A from the cavity centre, gives every guest's complementarity score exactly (1e-12) from a
  box of 20 A (alpha), 21 A (beta) and
  21 A (gamma), and up to 0.015 different while images are inside the
  cut; 117 docked beta guests end in the same poses in a 32 A box. On the IZA
  frameworks LTA, FAU and MFI the largest included sphere is reproduced to 0.004 A with an
  oxygen radius of 1.32 A. The cavity of a lone macrocycle is a saddle of the free distance, not a
  maximum, so its frame comes from its units; saddle finding was tried and dropped as unstable.
  *Open:* windows as a second kind of pore; field parameters for framework atoms (the steric
  field treats a zeolite's silicon as exposed); a measured property, which is NT10 and SC8.
* **M8. Molecules inside crystals.** Molecular crystals, co-crystals and MOF linkers want the five
  classical fields for the molecule and the periodic kernel for the packing. The missing piece is
  bond and charge perception for molecules extracted from a periodic cell (connectivity across the
  boundary, then RDKit sanitisation), so that `build_fields` can run on a CIF. Measure on a
  sublimation-enthalpy or melting-point set against the inorganic field set.
  **Built and measured 16 November 2026.** `cmfqsar/molcrystal.py`: `read_molecular_crystal`
  (refuses partly occupied and overlapping sites), `molecule_components` (bonds across the
  boundary, molecules made whole, a framework refused), `perceive` (RDKit `DetermineBondOrders`
  with the connectivity fixed, total charges 0, +1, -1, +2, -2 tried until no radical is left),
  `cell_molecules` (the cell's charges must add up to zero; no hydrogens refused),
  `molecule_identity`, `molecular_crystal_fields` (the five fields of each molecule on its atoms
  in the cell, as `CrystalFields`). 9 tests in `tests/test_molcrystal.py`. The data set
  `examples/melting_points` (`benchmarks/prepare_molcrystals.py`): 665 of the
  2701 ONS Open Melting Point compounds matched to COD structures by the InChI of the
  perceived molecules. *The gate is not met:* molecular minus inorganic fields, both periodic,
  +0.009 [-0.052, +0.070] (q² +0.285 against
  +0.280). A first run said met (+0.072) because the inorganic reference had
  chosen the narrowest window in every fold; the windows were extended to 0.07 A. The molecule
  alone reaches +0.654, the packing summed with it
  +0.631 (-0.022 [-0.041, -0.002]), a fingerprint
  +0.616 and eight counts +0.704. The periodic kernel is per
  unit volume and cosine-normalised, so it does not see the size of the molecule. *Open:* a
  packing description that keeps the size or reads only the contacts between molecules; a
  sublimation-enthalpy set.

**Large (a month or more each)**

* **M9. Grid fields from DFT.** Charge density, electron localisation function and electrostatic
  potential on a grid as the fields themselves rather than atom-centred Gaussians: a grid-field
  representation, CHGCAR and cube readers (the cube writer in `cmfqsar/cofields.py` is the model),
  an overlap kernel on grids for a shared frame and the radial autocorrelation for the frame-free
  case. It makes CMF an interpretable kernel directly on the DFT output. Rule 3 says grids are for
  display; this item is the one place the plan allows an exception, and only if the grid kernel
  beats the fitted atom-centred one by more than the interval, which the conceptual-DFT study
  says it may not.
  **Built and measured 15 November 2026.** `cmfqsar/gridfields.py`: `GridField`, `read_cube`,
  `read_vasp_grid` (CHGCAR, CHG, AECCAR, PARCHG, ELFCAR, LOCPOT, gzip, the second block of a
  spin-polarised run, the density divided by the volume), `write_vasp_grid`, `resample_fractional`
  (Fourier), `on_common_box`, `grid_overlap_kernel`, `radial_correlations` (FFT, per unit volume
  for a crystal, blocks of `invariant.field_pairs`) and `fit_atom_gaussians` (periodic images
  summed). 20 tests in `tests/test_gridfields.py`. `benchmarks/run_gridfields.py` with
  `benchmarks/grid_dft_wsl.py`: one static PBE calculation in VASP for each of M4's 1,500
  perovskite cells (1462 converged; the 38 others need spin polarisation), and the
  density and potential of the four corrosion series from `orca_plot`. *The gate, read as grid
  minus the same grid fitted with Gaussians on the atoms (the comparison rule 3 rests on; settled
  after a trial on 144 cells), is met on one lattice:* +0.216 [+0.182, +0.248]
  against a three-width fit and +0.069 [+0.045, +0.100] against a seven-width fit,
  with R² +0.825 for the grid, +0.424 for the four fields of
  M4 and +0.362 for the element counts. *It is not met without a frame*
  (-0.055 [-0.072, -0.037]), *nor on any of the four molecular series* (one,
  `12_c1ccoc1`, goes the other way). The grid needs one DFT calculation per structure. *Open:* a
  model hook for the grid overlap kernel (the module is not connected to `CMFModel`); a fit with
  functions between the atoms, which might close the last 0.07.

  **The energy of the same run as the reference, added 16 November 2026,** while the
  twenty-third tutorial was written. The calculation that gives a cell's grids also gives its
  total energy, and the target is a formation energy. A ridge regression on that energy and the
  element counts (`run_gridfields.py --stage energies`, then `--stage reference`) reaches R²
  +0.940 against +0.825 for the grid, better by +0.103 [+0.084, +0.127]; the grid added to it
  gains +0.014 [+0.011, +0.017]. The gate of the item (grid against its fit) is unchanged. What
  changes is the reading: the grid is not worth its cost as a predictor of a DFT energy.
* **M10. Three-body and chirality for solids.** The two-body kernel cannot separate homometric
  structures or enantiomorphs. Typed angle channels, or a periodic analogue of the signed-volume
  block of `chirality` in `cmfqsar/invariant.py`, remove the deficiency at the cost of a cubic sum per
  structure; the factorisation trick of the molecular block does not survive the lattice sum.
  Measure on structure-type classification first, where the deficiency is visible, before any
  property.
  **Done 2 November 2026. Both blind spots are real and both blocks close them, and the item is
  cheaper than this entry assumed: with the centre atom as the origin, the factorisation of the
  molecular chirality block does survive the lattice sum, because a determinant is linear in each
  of its three arguments. No cubic sum is needed; both blocks cost one pass over the pairs of
  neighbours of each atom. The result that justifies the item is on the defect series of M14.
  Trained on the cells with one or two defects and asked about the cells with three, the two-point
  description fails (R² -0.015 and 1,222 meV per site on MoS2, +0.060 and 1,096 on WSe2) and the
  three-body channels hold (+0.940 and 240 meV per site, +0.954 and 198). On ordinary property
  tasks the gain is small and depends on the task: +0.089 [+0.041, +0.140] on the perovskite
  formation energies, where the signal is a tilt angle, and nothing measurable on the two elastic
  moduli. The handedness block is tested only on constructed structures, because the repository
  holds no set of chiral crystals with a measured property; that set is what the block now needs.**
  **What was built.** `cmfqsar/threebody.py`. `threebody_autocorrelation` takes every atom of the
  cell as a centre, builds the neighbourhood from the ASE neighbour list (the centre itself at
  radius zero, so its own field types enter the channels, and every periodic image within the
  cutoff), and sums over pairs of neighbours the product of two Gaussian radial windows and one
  window on the distance between the two neighbours -- the three sides of the triangle, which fix
  it. Dividing by the atoms in the cell makes a supercell give exactly the same channels. The
  channel layout is the one of `cmfqsar/triangles.py` (item C5), so a model needs no new block
  bookkeeping and `block_group_keys` works unchanged. `periodic_chirality` is the handedness
  block: per centre and per radial window, the vector sum of the field-weighted neighbour
  directions, and then the determinant of three such vectors, one per field type. It is off by
  default. The module states when it is empty: a weight that depends only on the species makes
  every vector a combination of one vector per species, so fewer than three species give
  coplanar vectors and every channel is zero, and a rotation axis through the centre gives zero
  as well. `threebody_features` and `threebody_feature_matrix` build rows for a model,
  `threebody_channel_labels` names the channels, `channel_spread` and `pattern_table` rank them
  for interpretation, and a site record (item M5) gives the channels of one centre, whose mean
  over the centres is the whole-cell row. The model hook is `kernel_source="threebody"` with
  `tb_r_max`, `tb_step`, `tb_sigma`, `tb_chirality` and `tb_chirality_shells`.
  **Tests** (`tests/test_threebody.py`, 26): the neighbourhood holds the centre at radius zero
  and the 1 + 6 + 12 shells of rocksalt, and a layer has no neighbour across the open direction;
  a supercell, a shift of the origin and a rotation change no channel by more than 1e-12; the
  homometric pair gives a two-point kernel that differs from one by less than 1e-12 and a
  three-body kernel below 0.99; a mirror image leaves the three-body channels unchanged and
  negates every handedness channel; a centrosymmetric cell gives handedness below 1e-20 and a
  two-species cell gives handedness that is noise against the four-species value; the layout,
  the labels and the block sizes agree with each other; `include_self` moves the channels it
  should; a site record averages to the cell; a model fits, predicts and survives a file round
  trip; the pattern table ranks the channels; a disordered cell, two field sets, too many
  channels and an empty structure are refused.
  **Measurement** (`benchmarks/run_threebody.py`; `benchmarks/results/threebody/table.md`).
  *The concept stage* is the two blind spots: the homometric pair of five atoms on a ring of
  twelve sites gives a two-point kernel of 1.00000000 and a three-body kernel of 0.9372; a cell
  of four species with no symmetry and its mirror image agree in the three-body channels to
  6.9e-16 of the largest channel and have handedness channels of the same size and the opposite
  sign (kernel -1.000000); rocksalt gives 2.5e-45 in every handedness channel. *The property
  stage* is the three Matbench tasks of M6, 600 structures of each, the five published folds, the
  setting and the ridge chosen inside every training fold: R² +0.453 / +0.781 / +0.699 for the
  two-point descriptor, +0.542 / +0.789 / +0.727 for the three-body channels and +0.515 / +0.799
  / +0.721 for the two kernels mixed, so the three-body gain is +0.089 [+0.041, +0.140] on the
  formation energies and inside the noise on both moduli (+0.009 [-0.022, +0.041], +0.028
  [-0.003, +0.065]). *The defect stage* is the series of M14, 2,000 cells of MoS2 and of WSe2,
  191 atoms per cell, with the two splits of that item. On random folds the two-point description
  is better (8.3 and 15.7 meV per site against 36.0 and 38.3), because it reaches 10 Å where the
  three-body channels reach four to five; on the split from one and two defects to three the
  two-point description fails and the three-body channels hold, as the paragraph above reports.
  The overlap kernel of M14 is better than both (4 and 54 meV per site on the second split) but
  needs one shared lattice and supercell, which the three-body channels do not. *The mixed row*
  is between the two on random folds (25.6 and 23.8 meV per site) and fails with the two-point
  row on the second split (+0.021 and +0.091), although its three-body part alone succeeds there.
  The random folds all chose a quarter of the weight for the three-body kernel and the
  extrapolation split chose three quarters, so the failure is not a matter of too little weight;
  the likely reason is that the two-point kernel is close to one for every pair of cells of one
  lattice, so what it adds is nearly constant and compresses the differences the three-body part
  supplies. A second reading is a lesson about model selection and not about this descriptor --
  the weight and the layer are chosen on a random inner split, where both descriptions look
  nearly perfect, so the choice cannot see the failure that the outer split tests for. *The cost:* a cell of 191 atoms takes 0.26 s for the 14,112 channels
  of the first setting, and the two feature matrices of 2,000 cells are 0.11 and 0.23 GB; one
  host's three-body row -- the features of both settings, twelve kernels over five folds and the
  second split -- took 35 minutes, and its mixed row eleven.
  **What is open.** A set of chiral crystals with a measured property, which is the handedness
  block's own gate: today the block is tested on constructed structures only, and nothing says
  whether a measured property follows it. Inside the program, three things are left. The channel
  count grows as the square of (field types times radial windows), which is what holds the cutoff
  at four to five angstrom; a selection of channels by `channel_spread`, or a random projection,
  would let the block reach further and is not built. The mixed kernel asks for an inner split
  that matches the question the outer split asks -- an extrapolating inner split for an
  extrapolating test -- which belongs to the model-selection code and not here. And a disordered
  cell is refused, because the mean over the species sharing a site is not the mean of the
  product of three weights; the correction needs the pair and triple occupancy correlations,
  which the structure format does not carry.
* **M11. Inverse design on prototypes.** The co-pattern says which pair at which distance to add.
  Making that usable for design needs a candidate generator over prototype structures with substitutions,
  ranking by the lower confidence bound of the GP view (`benchmarks/run_bound.py` measures it), and a
  loop that proposes, computes with VASP or UMA, and refits. The GP exists; the enumerator and the
  loop do not. Gate: the loop must find, on a held-out Matbench task, a structure better than the
  training maximum within a fixed budget of calculations.
  **Done 2 November 2026. The gate is met by the two rules that act on the prediction, and the
  measurement that matters most was not the gate.** On 4,000 cells of `matbench_perovskites`, with the formation
  energy to be made small, a budget of 100 calls after the start set and ten start sets shared by
  every rule, the greedy rule reaches the best cell of the pool (median rank 1 of 4,000) and
  improves on its start set in 7 of the 10 runs; one of the ten start sets already held the best
  cell, so 9 runs could improve at all. It enters the best one per cent after a median of 8 calls.
  The lower confidence bound improves on its start set in 7 of 10 runs as well, at median rank 9,
  while random choice improves in 5 of 10 and the rules that only explore in 1 to 4 of 10.
  With 25 computed cells instead of 100 the three-body kernel of M10 still reaches median rank 1
  and the two-point kernel reaches rank 15, which is the one place in this study where those
  channels decide the outcome. Random choice gives median rank 27 and 14 for the 125 and 200 cells
  it computes, which is chance (22 and 14 expected), and the rules that explore are no better than
  chance on this pool. **The finding to carry forward is the failure.** On the 2DMD defect series
  of M14 the same loop reaches median rank 1 of 2,000 on WSe2 in 10 of 10 runs and fails on MoS2:
  median rank 10 with 100 computed cells, the best one per cent reached in 0 of 10 runs, worse than
  random choice, while the rules that explore do reach it (`ei` median rank 1, `maxmin` in the best
  one per cent in 10 of 10). A stage added for the explanation (`--stage ordering`) measures how
  well the model orders the candidates it has not computed: on MoS2 it is accurate, rank
  correlation +0.87 and R² +0.84, better than the perovskite pool at its best (+0.53 and +0.31),
  and it still puts the best candidate at place 894 of 1,900. On WSe2, at +0.93 and +0.88, the best
  candidate is at place 59. The pools differ, not the models: the best one per cent of WSe2 lies
  within 0.002 eV of the best arrangement, while on MoS2 the best arrangement lies 0.41 eV below
  the rest of the best one per cent, and (a reading corrected below) a kernel ridge model shrinks an isolated value toward the
  mean. **For a design loop the number to report is not the accuracy of the model but the place it
  gives the best candidate**, and the rule has to be chosen for the pool.
  **The closed loop.** A third stage computes every value inside the loop: 8 of the 32 sites of an
  fcc copper cell take gold (one composition, 10,518,300 arrangements; a sample of 3,000 leaves
  2,459 distinct candidates and 400 of them are the pool), an ASE EMT calculator relaxes each
  proposal at 0.22 s per call, and the whole pool is also computed exhaustively (88 s) so the rank
  is exact. Every rule that uses the model finds the best candidate of the 400 in 5 of 5 runs,
  `greedy` at its first call, against 1 of 5 and median rank 3 for random choice. The budget is a
  quarter of the pool, so the stage shows that the loop runs end to end and that the model helps,
  not by how much. The first version of this stage let three elements take four sites, and that
  search was solved by random choice in 3 of 5 runs because the composition carried almost all of
  the energy difference; fixing the composition is what made it a test of the arrangement.
  **A reference that needs no field, added 15 November 2026,** while the twenty-second tutorial
  was written.
  `run_prototypes.py --stage cheap` (about 15 minutes) reruns the loop with the same start sets,
  budgets and choice of the ridge, but its model is a linear kernel on columns that need no field:
  the names of the elements on the A, B and X sites of a perovskite (108 columns), the counts of
  each kind of defect (4 columns), the pair expansion of the defect tutorial, and the number of Au-
  Au pairs in the first three shells of neighbours for the closed loop. With the greedy rule the
  names reach the best one per cent of the perovskite pool in 10 of 10 runs, after a median of 4
  calls with 25 start cells and 2 calls with 100, against 8 of 10 runs after 16 and 8 calls for the
  three-body kernel. On MoS2 the defect counts reach it in 8 of 10 and 10 of 10 runs, and with 100
  start cells they put the best arrangement first (rank correlation +0.97, R² +0.99). On WSe2 every
  model reaches it in 9 or 10 of 10 runs, the counts after 4 calls and the three-body kernel after
  28 and 38. In the closed loop the Au-Au pair counts find the best candidate in 5 of 5 runs, as the
  fields do. This corrects the reading of the MoS2 failure. The best arrangement is one of the four
  cells with a single defect, and the number of defects decides most of the energy (a mean of +2.55,
  +3.96 and +6.47 eV for one, two and three defects). The counts model is a kernel ridge model too,
  and it finds that cell, so the cause is not that a kernel model shrinks an isolated value. The
  cause is the whole-cell kernel, in which a few defects are a small change of a large host signal.
  The difference-field kernel of the defect tutorial (alpha 1, gamma 1, fixed in advance) finds the
  best MoS2 arrangement after a median of one call. On these four pools the loop does not need the
  fields: the description has to see what changes, and the description a chemist writes down without
  computing anything is the reference to beat.
  **What was built.** `cmfqsar/prototypes.py`. A `Prototype` is a cell plus `SiteClass` groups,
  each with the elements its sites may take; a class with no count is a composition choice (every
  site takes the same element) and a class with a count is an arrangement choice (that many sites
  take a substituent), and the element name `vac` removes the atom. Nothing is built until it is
  asked for: `n_candidates` is a product of binomial coefficients, `candidate_at` decodes one index
  into one structure, and `candidates` draws a sample without replacement from an enumeration too
  large to walk. `site_permutations` turns the spglib operations of the prototype into permutations
  of the substitutable sites and `unique` keeps one candidate per orbit; `channel_keys` and
  `unique_by_channels` are the descriptor's own, weaker test. `LookupOracle` and `CalculatorOracle`
  are the two oracles, both counting calls, the second relaxing with any ASE calculator.
  `design_loop` is the loop: choose the ridge by evidence (B4), fit with the helper of the
  acquisition study (E2), score with its rules, ask the oracle, refit. `benchmarks/run_prototypes.py`
  has five stages (`space`, `loop`, `defects`, `ordering`, `closed`) and `tests/test_prototypes.py`
  has 36 tests.
  **What is open.** The pool is fixed: a space too large to enumerate must be sampled before the
  loop starts, and a generator that proposes near what the model likes is the next step. The
  generator substitutes on a fixed cell, so the candidate the model sees is not the relaxed
  structure the oracle returns, and the difference grows as the ions differ more in size. Both tests of
  which candidates are one structure disagree with each other, and the descriptor's test is the
  weaker one: of 10 symmetry-distinct arrangements on 16 fcc sites both descriptors give 8 channel
  sets at every reach tried, and the merged pairs differ by 0.6 meV per atom, which is an error no
  model on these channels can avoid. No DFT oracle was run: VASP and UMA plug into
  `CalculatorOracle` unchanged, but the cost of a real design study was not measured. And the
  perovskite composition space is 98.4 % computed already in `matbench_perovskites`, so the next
  measurement this item needs is a space whose candidates nobody has computed -- the A2BB'O6
  prototype (140,608 candidates, none computed) is the obvious one.
* **M12. Learning from scattering data.** Because the kernel is the Debye transform, a measured pair
  distribution function or structure factor is a total, untyped version of the same object. A
  reader for experimental G(r) and S(Q) and a kernel that compares measured curves with computed
  typed ones would allow models on amorphous and nanocrystalline materials where no atomic
  structure exists. Exploratory; no commitment until M6 has shown that the reciprocal channels
  carry signal.
  **Done 1 November 2026. The identity the item rests on is exact, the reader works, and the
  accuracy cost of losing the types is large: the one curve an experiment can measure reaches
  R² +0.303 where the typed descriptor reaches +0.771 (bulk modulus) and +0.192 where it reaches
  +0.684 (shear modulus), and on the formation energies the curve is no better than the mean. Two results were not expected and matter more than that number: a curve as
  computed is too sharp for a kernel to compare, so the finite range of the instrument is what
  makes the comparison work, and a model fitted on computed curves cannot predict measured ones
  at all. The route to amorphous materials is open, but only with curves computed at the
  resolution of the measurement.**
  **What was built.** `cmfqsar/scattering.py`. `pair_distribution` computes G(r) as the one-field
  periodic autocorrelation of `periodic.py`, with the uniform background kept and the self term
  dropped, divided by r, by the mean scattering length squared and by the integral of the
  channel's Gaussian; the background term of the descriptor is exactly the -4 pi r rho_0 that the
  standard definition subtracts, so no new sum is written. `structure_function` gives F(Q) =
  Q[S(Q) - 1] by two routes, the sine transform of G(r) and the one-field reciprocal channel of
  M6 divided by the mean scattering length squared, which tests them against each other. The
  Faber-Ziman convention is what the self term is for: with it left in, S approaches
  <b²>/<b>² instead of 1 and a straight line in Q is added to every curve of more than one
  element. `scattering_record` builds the one field, with the X-ray weight the atomic number and
  the neutron weight a tabulated scattering length (Sears 1992; the elements whose value depends
  strongly on the wavelength are left out and a structure containing one is refused).
  `measured_like` applies the four things that separate a computed curve from a measured one: a
  finite range in Q, counting noise on F(Q), an error in the number density and a limited range
  in r. `read_curve` reads the two-column text the common measurement programs write, with the
  header keys they use, `resample` puts a curve on the grid a model uses, and `curve_kernel`
  compares measured curves with computed ones. `pair_distribution_residual` is the test of the
  identity against a direct sum over the neighbour list.
  **Tests** (`tests/test_scattering.py`, 22): the X-ray weight is the atomic number and the
  neutron weight the tabulated value; an untabulated element, a disordered cell and an unknown
  source are refused; the descriptor route equals the definition and the difference falls as the
  channel narrows; the peaks of NaCl sit at 2.82 and 3.99 Å; a supercell gives the same curve;
  the two routes to F(Q) agree, F approaches zero at large Q and the sine transform round trip
  returns the curve (correlation above +0.99); every degradation of `measured_like` does what it
  says; a written file reads back to 1e-05 with its header, and odd files (comments, blank lines,
  three columns) read correctly; curves are usable as samples in a kernel and the cross kernel
  picks the structure a curve came from.
  **Measurement** (`benchmarks/run_scattering.py`; `benchmarks/results/scattering/table.md`).
  The three Matbench tasks of M6, 600 structures of each, the same five published folds, the
  curve range and the ridge chosen inside every training fold. *The identity:* 8.2e-05 of the
  curve at a 0.05 Å channel (median; worst 3.2e-04) and 5.5e-06 at 0.02 Å. *What the typing is
  worth:* the typed descriptor R² +0.771 on the bulk modulus, +0.684 on the shear modulus and
  +0.418 on the perovskite formation energies, against +0.303, +0.192 and +0.012 for the X-ray
  curve -- a difference of -0.469 [-0.560, -0.389], -0.492 [-0.579, -0.414] and -0.406 [-0.498,
  -0.311] from 2,000 bootstrap resamples. The neutron curve, on the 78 % and 96.5 % of structures
  its table covers and against a typed baseline on the same structures, is worse still (+0.093,
  +0.086, +0.101), and the likely reason is that the atomic number orders the elements while the
  neutron scattering lengths of neighbours are irregular and change sign. All 30 folds chose the
  10 Å curve over the 20 Å one. *What an instrument does:* the curve as computed predicts nothing
  (+0.003, -0.050, -0.001), cutting the transform at Q_max = 20 1/A raises it to +0.327, +0.235
  and +0.030 and at 10 1/A to +0.432, +0.344 and +0.050, because a kernel over curves 0.05 Å wide
  cannot see two structures as related; 10 % counting noise costs most of that gain (+0.150,
  +0.040) and a 10 % error in the number density costs nothing measurable (+0.336). *Transfer:*
  a model fitted on computed curves and asked about degraded ones never reaches +0.06 over the 36
  settings and is negative in 15, so the computed curves must be degraded to the instrument's
  resolution before fitting. *The reader:* 25 curves written, degraded and read back all match
  their own structure, kernel 0.891 against their own and 0.001 against the others. A concept
  stage (`--stage concept`) draws one cell of BaTiO3 as its 15 typed channel blocks, as the one
  curve a detector can measure, and as an instrument would report it.
  **What is open.** No experimental data, and that is the item's own gate: there is no public set
  of measured curves with measured properties to fit, so the next step is one such set, from a
  collaborator or from a repository that holds both. A partial structure factor per pair of
  elements, which a neutron experiment with isotope substitution does measure, would sit between
  the total curve and the typed descriptor and is not built. The X-ray weight is the atomic
  number rather than the form factor, which is right at low Q and too strong at high Q. A
  disordered cell is refused. And the one thing the measurement asks for is a fitting mode that
  computes the training curves at a stated resolution, so that a measured curve and the computed
  ones are the same object; `measured_like` can do it today but no subcommand does it.
* **M13. The application.** None of this is visible in the GUI: no cell viewer, no co-pattern
  plot, no site colouring. It belongs to G, and it is what makes the materials side usable by
  someone other than the author. It waits for M4 and M5, which decide what there is to draw.
  **Done 6 November 2026.** A window of its own, `cmfqsar/gui/crystal_window.py`, opened from
  *File -> Crystals and other periodic structures...* of the main window; a window and not a
  mode, because a crystal has a lattice instead of a pose, no bond table, and a kernel that sums
  over the images of the cell. (i) *The sample:* `periodic.read_crystal_set` reads one structure
  file or a folder of them (one structure per file, named after the file, which is how a database
  download arrives), with the periodic directions settable for the whole set and a layer gathered
  about its cell; the measured values come from a CSV whose first column is the names, and a
  table of several properties asks which column (`dataio.read_activities_csv(column=...)`,
  `--target-column` / `--activity-column` on the command line). `build-crystals` reads a folder
  the same way. (ii) *The cell viewer:* `Viewer3D.add_cell` draws the twelve edges of the box
  with the lattice vectors in red, green and blue; `add_atoms` draws the atoms of the cell as
  spheres coloured by element, the organic elements as the molecular view draws them and every
  other element in its Jmol colour; `add_points` draws the periodic images as dots out to the
  radius on the control strip, which is set to the fitted kernel's own cutoff
  (`periodic.cell_image_indices`, the expansion the overlap kernel itself uses, refactored out of
  `cell_images`). (iii) *The reading:* the co-field of the overlap kernel evaluated on a grid
  over the box of the selected cell, cut to the atoms along a direction with vacuum, drawn as the
  two isosurfaces of the main window; one sphere per site coloured by its contribution -- the
  atom contributions of rule 3 for the overlap kernel, `sites.site_contributions` of M5 for the
  autocorrelation -- with the scale on the control strip stating the value of the largest
  sphere, and the legend saying whether the numbers sum to the prediction; the Reading tab with
  the co-pattern over the channels and the sites of the selected cell. The autocorrelation has
  no co-field and the window says why instead of offering it. (iv) *`cmf predict` on a crystal:*
  the command decides the path from the model (`pbc_overlap` or `kernel_source="periodic"`), reads
  the structures as `build-crystals` does, refuses the alignment options for a crystal and a
  site model (M5) as a crystal model, and runs `contract.check_crystals`: no lattice is a
  refusal; an element without an indicator field is a warning where `cif:other` collects it and a
  refusal where nothing does; an element the training cells never held, electrostatic weights
  from another source, a cell off the training lattice by more than the set's own spread or
  10 % (overlap kernel), and partial occupancy on one side only are warnings. The tail of
  `predict` is one function for both paths.
  **Measured** (`benchmarks/run_cell_view.py`, `benchmarks/results/cell_view/table.md`; the window
  driven without a screen, as its tests drive it). *What a cell costs to show:* the 256-atom
  garnet cell of the COD set has 6,581 image atoms within 14.9 A, expanded in 6 ms and drawn in
  11 ms; the 112- to 128-atom electrolyte supercells draw in 10 to 13 ms; a 127-atom single-atom
  sheet, periodic in two directions, has 836 images and draws in 3 ms; the thirteen CIFs read in
  0.5 s. *Whether the reading is exact:* the site split of the autocorrelation sums to the
  prediction to 6e-14; the atom split of the overlap kernel on twenty relaxed sheets (lattice
  spread 0.4 %) misses the prediction by 7e-3 on a property of spread 0.34, because the periodic
  integral has two orders that agree only on exactly one lattice, and the window reports the
  difference beside the colouring whenever it exceeds a tenth of a per cent. The co-field inside
  a 127-atom cell takes 1.4 s on 30,744 points at 0.5 A, and the images beyond the kernel's
  10.5 A cutoff change it by 8e-15 of its peak, so the image sum is complete. On the sheets with
  the metal's height as the property, the largest per-site contribution of the first cell is the
  metal itself (-0.39 of a scale of 0.39), which is the check the colouring passes on its own.
  Tests: `tests/test_crystal_window.py` (20, offscreen Qt, `background=False` runs every step in
  the calling thread), `tests/test_crystal_predict.py` (11), `tests/test_cell_view_runs.py` (4).
  **What is open.** One cell at a time; the two whole-cell kernels only (no site-resolved model,
  no difference fields of a defect series, no three-body or reciprocal channels in the window);
  no project file for a crystal session; the images are dots, not spheres; and the main window
  and this one share nothing, so a slab behind molecules (EC10) is still its own item.

* **M14. A vacancy series on one host lattice: the data the periodic overlap kernel needs**
  (added 31 October 2026, out of what M4 measured). M4 built the kernel and measured it on
  `matbench_perovskites`, where it does not beat the periodic autocorrelation, and the
  measurement says why: that set is 18,928 *different compounds*, so it has no frame, and the
  rescaling that gives it one takes the lattice constant -- a strong predictor of a formation
  energy -- out of the kernel. The kernel is for a series where the frame is free, and the
  repository has no such series with enough members. This item is that data set, and it is the
  difference between a section of paper 14 and a paper of its own. (It became that paper on
  6 November 2026: paper 21 of `docs/publication_plan.md`, measured on the public 2DMD series.)
  **What the series is.** One host, one supercell, one lattice: the 2x2x2 cell of beta-Li3PO4
  that the Li3PO4/Li3BP2O8/LiBO2 interface study already relaxed (128 atoms, 48 lithium sites).
  A trivalent cation on a lithium site -- Al3+ or Ga3+ for 3 Li+, the substitution LISICON and
  LLZO chemistry both use -- leaves two lithium vacancies per dopant, and the configurations of
  those two vacancies around the dopant are the series: the same lattice, the same composition,
  a different arrangement. That is a congeneric series in the crystal sense, which is exactly
  what the overlap kernel asks for and what the molecular side of this program has had all
  along. The target is the total energy of the configuration, or equivalently the binding energy
  of the vacancy pair to the dopant, which is the quantity the conductivity literature argues
  about.
  **How many cells, and what they cost.** Enumerate the symmetry-distinct (dopant, vacancy,
  vacancy) configurations within about 6 A of the dopant with `pymatgen`'s enumeration, which
  gives of the order of thirty to forty after symmetry reduction -- enough for the interval of
  rule 4 and for leave-one-shell-out. The cost is measured, not estimated: that study's own
  vacancy relaxations in cells of this size took **1 h 47 to 3 h 25 each** at 8 MPI ranks on this
  desktop, about an hour each on a 32-core node, under 3 GB of memory, fixed cell, 24 to 95 ionic
  steps (`work/claude/li-graded-interface/README.md`, section 6). Thirty-five cells is therefore
  **two nights of this workstation with two concurrent 8-rank runners**, or a day of one node.
  Nothing in it needs a cluster.
  **Look for it before running it.** A public DFT-labelled defect set on one host lattice would
  cost nothing and the plan has already noted that it could not find one for the barriers (BT7's
  "no DFT-labelled public set" for the barriers). Check the Materials Project defect database and the published
  LISICON and LLZO dopant studies first; run the enumeration only if none of them gives thirty
  cells on one lattice.
  **Needed:** a script under `examples/` that builds the cells from the relaxed host, as rule 6
  requires, so that the series travels with the repository and not with another project; the
  VASP runner of `cmfqsar/vasp.py`, which the hop model already uses; and the loader that turns
  the finished cells into a `crystal_table`.
  **Gate, four parts.** (a) The periodic overlap kernel beats the periodic autocorrelation on
  these cells by more than the interval of rule 4 -- the half of M4's gate that the perovskites
  could not test, now on a set with a frame. (b) The co-field inside the cell names the oxygens
  that coordinate the vacancy and the lithium neighbours, which is M4's other half and the
  reading the grant paragraph wants. (c) The per-site contributions of rule 3 put their largest
  magnitudes on the sites that coordinate the vacancy, which is a check against the chemistry
  and not against the model. (d) Leave-one-distance-shell-out: train on the configurations with
  the vacancies near the dopant and predict the far ones, which is the extrapolation a dopant
  study actually makes.
  **Risks.** The configurations may be too similar to separate -- thirty-five cells of one
  composition differing by where two vacancies sit is a narrow series, and a narrow series is
  where a kernel method is strongest and a graph network weakest, which is the argument for the
  paper but also the way it could fail. The relaxation moves the atoms, so the frame is only as
  fixed as the relaxation leaves it; `periodic.overlap_asymmetry` and `lattice_spread` measure
  that and both must be reported. And a referee will ask for the comparison with a graph network
  on the same cells, which is a day of someone else's software and should be in the plan.
  **Done 1 November 2026, on a public set and without a VASP run.** The search the item asked
  for found one: 2DMD (Huang et al., npj 2D Mater. Appl. 2023; Kazeev et al., npj Comput.
  Mater. 2023), one to three point defects -- vacancies and substitutions -- on the 8 x 8
  supercell of a MoS2 or a WSe2 monolayer, 5,933 cells per material with the DFT formation
  energy of the cell, all on the ideal unrelaxed supercell, so every cell stands on one lattice
  exactly. The beta-Li3PO4 enumeration was not run.
  **What was built** (`cmfqsar/periodic.py`, `cmfqsar/fastkernel.py`,
  `CMFModel(pbc_symmetry=...)`). (i) Difference fields: `defect_fields` writes a cell as the
  host plus a signed change on the changed sites (a vacancy is the host row with its weights
  negated, a substitution is that row and the new species on the same site). The kernel is
  bilinear, so the kernel of the differences is exact (8.7e-11 relative on real cells), and a
  model with a bias on the differences is the model on the whole cells; `defect_table` builds
  the series and `normalize=False` is allowed for it. (ii) The host symmetry: `host_symmetry`
  takes the space-group operations of the host from spglib (768 for the 8 x 8 supercell, 64
  translations times 12 point operations) and the kernel is averaged over them. The linear
  average turns out to be a count kernel: additive over the defects and blind to their
  arrangement, because the orbit mean of a field is the same for every arrangement of the same
  defects. The arrangement survives only when the Gaussian layer is averaged over the group
  (`symmetry_averaged_kernels`), which is the orbit mean in the layer's feature space and so
  positive semidefinite. (iii) A compiled loop (`fastkernel.defect_kernels`): every atom pair at
  its nearest image in fractional coordinates, the cutoff capped at half the cell, the mean over
  the operations of the linear kernels and of the layer -- 1.4 s per 100 cells against 153 s
  for the numpy reference, agreement to 1e-6, 125 s for 2,000 cells and 768 operations. The
  per-atom contributions of the model take the same loop (`_compiled_atom_block`): 30 s for 400
  cells, where the image-expanded path took three hours. (iv) `benchmarks/run_2dmd.py`: five
  random folds with the setting and the ridge chosen inside each training part, the paired
  interval of rule 4 against the periodic autocorrelation, the extrapolation from the cells with
  one or two defects to those with three, and the per-defect reading. The arrangement classes of
  the cells under the host group are labelled, and all 5,933 cells of each material are
  distinct, so every test cell is an arrangement the model has not seen.
  **Measured** on 2,000 random cells per material (all 131 with one or two defects, the rest
  with three), `benchmarks/results/2dmd/table.md`. MAE of the formation energy per defect site
  in meV, MoS2 / WSe2: fixed frame 60 / 57, counts 41 / 42, periodic autocorrelation 8.3 / 15.7,
  symmetry-averaged arrangement kernel 1.8 / 5.2. **Gate (a) passes:** against the
  autocorrelation the arrangement kernel is better by 6.5 [5.3, 7.7] meV per site on MoS2 and
  10.5 [9.1, 12.1] on WSe2 (paired bootstrap, 95 %), while the fixed frame and the counts are
  worse by 26 to 52 meV; the R2 of both is above 0.999 and does not separate them. Published on
  this set, on the authors' own split of all 5,933 cells (not these folds): sparse graph network
  2.6 / 4.8 meV, gradient boosting on descriptors 11.8 / 14.7, whole-structure graph networks 31
  to 55. **Gate (d) passes on MoS2 and half on WSe2:** trained on the 131 cells with one or two
  defects and predicting the 1,869 with three, the arrangement kernel gives 4.3 meV per site
  (R2 1.000) on MoS2 and 54 meV (R2 0.996) on WSe2, where the additive count kernel gives 38;
  the autocorrelation does not extrapolate (R2 -0.02 and +0.06, 1.1 to 1.2 eV per site) and
  the fixed frame reaches R2 0.8.
  **A pair expansion as the reference, added 15 November 2026,** while the twenty-first tutorial was
  written. Materials science has a standard cheap model for an arrangement of defects on a lattice: one energy
  for each kind of defect and one for each pair of kinds at each neighbour distance, fitted by linear
  regression (a cluster expansion cut at pairs; `run_2dmd.py --stage pairs`, two minutes). Its columns
  are counts. Four cut-offs of the pair distance (4, 6, 8 and 12 Å) and two forms are reported: with a
  fitted constant, and with the constant at zero, which is the formation energy of a cell without
  defects. The first form was written first; the second was added after the failure of the first was
  seen, for the reason below, and both are kept. The cells and folds are those of the kernels above,
  so every difference is paired over the cells. On random folds over all 5,933 cells, with pairs up to
  12 Å (96 and 87 columns), the pair expansion reaches 2.2 meV per site on MoS2 and 4.7 on WSe2,
  against 1.9 and 4.4 for the arrangement kernel: the kernel is ahead by 0.2 to 0.3 meV per site
  (intervals [+0.2, +0.3] in both). The pair expansion is ahead of the periodic autocorrelation (3.0
  and 6.0). With pairs up to 4 Å it gives 15 and 19 meV. From one and two defects to three, the form
  decides. With a fitted constant the pair expansion fails (238 to 290 meV per site): in the cells
  with one or two defects the number of pairs is the number of defects minus one, so the pair terms
  and the constant can trade, and a cell with three defects pays for the trade. With the constant at
  zero and pairs up to 12 Å it gives 8.2 meV per site on MoS2, against 4.7 for the arrangement kernel
  (+3.5 [+3.5, +3.6]), and 14.9 on WSe2, against 37.7 (-22.8 [-23.7, -21.9]), where it is the better
  model. Shorter cut-offs extrapolate worse (25 to 144 meV), except 8 Å on WSe2 (15.9). So on random
  folds the arrangement kernel reads little more than which pairs of defects are neighbours, and which
  of the two extrapolates better depends on the material and on two free choices of the reference.
  **Gates (b) and (c), the reading:** the per-defect
  contributions of the symmetry-averaged linear model (rule 3, 400 cells) are one number per
  kind of defect to four decimals, as the symmetry requires, and they are the chemistry the data
  hold. MoS2: a sulfur vacancy 2.59 eV, a molybdenum vacancy 6.98, selenium for sulfur 0.31,
  tungsten for molybdenum 0.19, against the four single-defect cells of the set at 2.65, 7.12,
  0.28 and 0.17 eV. WSe2: a selenium vacancy 2.62, a tungsten vacancy 5.09, sulfur for selenium
  -0.41, molybdenum for tungsten -0.42, against 2.70, 5.30, -0.38 and -0.41. The co-field was
  not drawn: the orbit-averaged co-field of a host lattice is one value per site type and says
  which species, not where; the per-defect contribution is the reading this series has.
  **Measured on all 5,933 cells** (the same folds and protocol, the reduced grid of attenuation
  1 and 2, bandwidth 0.125 and 0.25, width 0.35 and 0.75 A; 10 h on this machine, 8.9 GB at the
  peak): fixed frame 42 / 42, counts 41 / 41, periodic autocorrelation 3.0 / 6.0, arrangement
  kernel 1.9 / 4.4 meV per site. With three times the training cells the autocorrelation gains
  most, and the lead of the arrangement kernel shrinks to 1.0 [0.8, 1.2] meV per site on MoS2
  and 1.5 [1.3, 1.9] on WSe2. The intervals still exclude zero, so gate (a) holds on the full
  set, but by a small margin instead of a factor of three to four. The fixed frame reaches the
  counts (42 meV) where it stood at 60 on 2,000 cells: with enough cells it learns the orbit
  from the data. Trained on the same 131 cells and predicting the 5,802 with three defects, the
  arrangement kernel gives 4.7 meV per site on MoS2 and 37.7 on WSe2 against 38.3 for the
  counts, so on WSe2 it is level with the additive model rather than behind it; the
  autocorrelation stays at R2 near zero (1.1 to 1.3 eV per site) and the fixed frame at R2 0.6.
  **Not done:** the full grid on all 5,933 cells (the full-set run searched two values of each
  setting), the comparison with a graph network under these folds, a Shapley
  reading of the arrangement model (its layer is not linear, so rule 3 does not apply), the
  correlated-occupancy case, and the beta-Li3PO4 series itself, which this set makes
  unnecessary for the gate but which remains the series the conductivity literature argues
  about.

* **M15. What the invariant kernel's treatment of the features costs: the row length it divides
  out, and the columns it weighs alike** (added 6 November 2026, out of what BT7's external check
  measured). `cmfqsar.invariant.autocorrelation_kernel` rescales the
  channels and then divides every feature row by its own length, so a kernel entry is the cosine
  of the angle between two rows and the length of a row never reaches the model. Every kernel
  built on that function inherits this: the local environment kernel, the count kernel, the site
  profiles of M5, the structure factors of M6. The external check of item BT7 measured what it
  costs on one task. Fitting a forest on exactly the rows the kernel is built from gives q2 +0.758
  on the published hop barriers; handing the same forest the raw rows, so that it can also see how
  large the features are, gives +0.844 and takes the mean absolute error from 0.488 to 0.374 eV.
  The length carried about a third of what the fitting method and the length together added. The
  same mechanism is already recorded as a caution for particles further down this plan -- the
  per-atom normalisation removes the particle size, so size must enter as a separate descriptor
  (NT3) -- which is this question in another setting.
  **What the item is.** Measure, on the benchmarks that already exist rather than on new data,
  what the row length is worth where that kernel is used: the defect series of M14, the site
  profiles of M5, the hop environments of BT7, one molecular set. The row length is one number per
  sample, so the cheapest form is the kernel as it stands plus that number as an extra channel, or
  the kernel without the division where the samples are comparable in size (`normalize=False` is
  already allowed for the defect differences of M14). Rule 1 and rule 4 decide it as usual, and
  rule 6 means the answer arrives as a table.
  **Why it is not simply switched off.** The normalisation is what makes the kernel comparable
  between samples of different sizes, which is why it is there; a molecular set whose members
  differ in atom count is the case it was written for. So the question is not whether to divide but
  **when**, and the answer has to be measured per kind of data, not decided once. Until it is
  measured, nothing changes: every stored table in this repository was produced with the division
  in place.
  **The second half of the item: which columns count** (added the same day, out of the Gaussian
  arms of BT7's check). The row length is not the whole of what the kernel gives away. On the hop
  barriers a forest beats the kernel by +0.171 in q2 on the kernel's own rows, and a Gaussian
  kernel on those rows recovers only about 30 per cent of that (+0.052 [+0.023, +0.080]), so the
  rest is not a curved response to the features. The reading, which this item has to test rather
  than assume, is that the distance itself is wrong: one Euclidean distance over 2601 columns
  dilutes the few columns that carry the barrier among the many that do not, while a tree reads
  columns one at a time. The test is a weighted distance -- per channel, or per channel and
  distance bin -- chosen inside the training part, against the same kernel with equal weights,
  with rule 4's interval deciding it.
  **What is already known about weighting, so that it is not measured twice.** The pooled mixing
  pilot of 1 November 2026 learned field weights over 38 molecular sets and did **not** improve
  prediction over equal weights; it repaired per-series fitting instead. So weight learning as a
  route to accuracy has failed once already, on molecular sets with few channels and a target the
  equal-weight kernel already fitted. This item is a different case in three ways and must say so
  when it reports: 2601 columns rather than a handful of fields, a solid-state target, and a
  measured gap to another learner on the identical rows that the earlier pilot never had. If it
  fails here too, then the answer to "why does a forest win" is neither the length, nor the
  curvature, nor the weights, and the item should say that plainly rather than look for a fourth
  repair.
  **The first half is measured, 7 November 2026: the length is worth keeping where it goes with
  the target, and nowhere else.** `cmfqsar.invariant.row_lengths` returns the number the kernel
  divides out and `length_kernel` makes a kernel of it; `cmfqsar.sites.site_kernel` now takes
  `normalize` as well. `benchmarks/run_rowlength.py` fits four arms -- the length divided out
  (the reference), the length kept (`normalize=False`, the matrix divided by its own mean
  diagonal, which takes no row's length away), the length added as one more channel with the
  mixing weight chosen inside the training part, and the length alone -- over five series, each
  on the samples, folds and ridge grid of the benchmark it comes from.
  *Where it gains.* On the hop environments of item BT7 (1,801 hops of 393 structures) the
  length correlates with the barrier at +0.601 and keeping it takes $q^2$ from **+0.572 to
  +0.716**, a gain of **+0.144 [+0.096, +0.198]**, with the mean absolute error falling from
  0.736 to 0.546 eV; the length alone reaches +0.354. So how crowded the environment is carries
  a third of the barrier, and this is where most of the gap item BT7 measured against a forest
  on the raw rows was hiding. On the defect series of item M14 (2,000 cells each of MoS2 and
  WSe2) the length correlates with the formation energy at -0.882 and -0.925, $q^2$ is already
  +0.9989 and moves by +0.0011 [+0.0009, +0.0012], and the error per defect site falls from
  **36.5 to 2.4 meV** on MoS2 and from 30.8 to 6.3 meV on WSe2.
  *Where it costs.* On the 1,162 beta-cyclodextrin guests, 2 to 42 heavy atoms, the length is 66
  per cent of its own mean and tracks the heavy-atom count at +0.750, but tracks the constant at
  only +0.112: keeping it loses **-0.043 [-0.073, -0.015]**. On the single-atom catalysts of item
  EC8, twelve combinations of four targets and three designs, keeping it is behind the reference
  beyond the interval in three and ahead in none. On the Li site energies of the three
  electrolytes the length varies by 5 to 13 per cent and keeping it loses, although with three
  compounds rule 4 can give no interval, so that series carries point differences only.
  *The rule that comes out of it, and it is cheap.* What decides is the correlation between the
  length and the target, not the spread of the length: the counts about a hop midpoint vary by 81
  per cent of their mean and keeping that length still buys nothing (+0.017 [-0.030, +0.055]).
  One correlation on the training part says which way a new series will go. Keeping the length is
  the stronger of the two ways where it works at all -- as an extra channel the hop environments
  gained +0.070 [+0.027, +0.114] of the +0.144. No default changes: every stored table was
  produced with the division in place, and the manual says so under *What the row length is
  worth, and when the division helps*.
  *Found on the way, and not part of this item.* The autocorrelation features do not depend on
  the field width alpha at all, because they are sums of products of atom weights and those
  weights do not carry alpha. `benchmarks/run_cyclodextrin.py` searches six alphas for its
  invariant kernel and therefore searches six copies of one kernel: its stored $q^2$ values are
  unaffected, but the alpha it records for that column means nothing and its sentence about the
  alpha grid does not hold for that one column.
  **The second half is measured the same day: a weight per pair of field types recovers half of
  the forest's lead, and nothing finer recovers anything.** `benchmarks/run_colweights.py` gives
  the columns weights at four levels of detail, every weight derived inside the training part of
  each outer fold, and reports a forest beside them. The first two levels are the
  `--block-weights align` and `alignf` the program already has; the other two are measured and
  deliberately not added to it.
  *The gap, reproduced.* On the hop environments (1,801 hops, 2,601 columns in 153 blocks) a
  forest on the rows the kernel is really built from reaches $q^2$ **+0.742** against the kernel's
  +0.572, a lead of **+0.171 [+0.116, +0.226]**. That is the same +0.171 item BT7 measured, from a
  different protocol, so the gap is not an artefact of either. A forest on the rows as they are,
  which also keep the row length, reaches +0.845, a lead of +0.273, and the first half above
  accounts for +0.144 of that.
  *What the weights recover.* `align`, one weight per pair of field types, gives **+0.086 [+0.042,
  +0.133]** on the hops, which is 51 per cent of the +0.171, and **+0.024 [+0.003, +0.043]** on the
  1,162 beta-cyclodextrin guests. Every finer rule is inside the interval on both: one weight per
  column +0.040 [-0.007, +0.089] on the hops, the best columns alone +0.029 [-0.031, +0.089], and
  the forest's own importances as weights +0.056 [-0.001, +0.115]. Handing the kernel the forest's
  own ranking of the columns therefore does not reproduce the forest.
  *Where it reverses.* On the site profiles of the single-atom catalysts (139 sites, 78 columns in
  6 blocks, held out by metal) every rule gains beyond the interval, the best columns alone most of
  all (**+0.044 [+0.013, +0.084]**, from 23 to 47 of the 78 columns), and the forest is 0.250
  *behind* the kernel. Few columns and few samples is where choosing among the columns is both
  possible and useful.
  *The answer to the item's question.* Weight learning does not fail here as it failed in the
  pooled mixing pilot, and the difference is the level: the pilot learned a weight per field over
  38 molecular sets and gained nothing, while a weight per *pair* of field types gains on two
  series of three here. But it recovers only half of the lead on the one series where a forest is
  clearly ahead, so the honest statement the item asked for stands for the remainder: it is
  neither the row length, nor a curvature a Gaussian layer can hold, nor the weighting of the
  columns, and what is left is still unexplained.
  *What this changes.* Nothing by default, and one recommendation: the manual now tells a reader
  to set `--block-weights align` on a long description, under *Which columns count, and how far a
  weighted distance goes*. `tests/test_colweights.py` has 8 tests, including that the column rule
  agrees with the library's block rule when a block is one column, that a weight of zero removes a
  column exactly, and that no weight is ever computed from a row outside the training part.

* **M16. An interface between two phases: is it an object of its own, or a cell with a frame and
  a difference?** (added 13 November 2026, from a design question). Every interface this program
  has met so far was handled by one of two existing objects. A fixed partner stood for one side
  of it: the slab of EC6, the protein site of PP1. Or a periodic cell contained the junction
  and the kernel never knew where it was: the three-phase Li₃PO₄/Li₃BP₂O₈/LiBO₂ cells of the
  hop model. The question is whether a third object is needed, and the plan's own results say
  what such an object would have to contain and what it would have to beat.
  **What an interface is, in the terms of this program.** Three things, and each maps onto code
  that exists. *A frame:* the normal to the dividing plane and the position of the plane are
  physically defined, which breaks the isotropy the invariant kernel assumes. Where a frame
  exists the program has mostly found it worth something (PO1: +0.13 in q2 over the invariant
  kernel; EC4: +0.20 V), but not always (PO2: -0.13 in R2 on new additives), and
  `cmfqsar/anisotropic.py` already weights a direction separately. *Two
  sides:* the property of an interface usually depends on the mismatch across the plane (lattice
  strain, work-function or band offset, the charge transfer and the dipole it leaves), which is a
  difference field (`cmfqsar/celldiff.py`, `cmfqsar/fielddiff.py`) or a profile of the field along
  the normal, a one-dimensional field as SP1 treats a spectrum. *Per-area normalisation:* an
  interfacial energy is per unit of area, and M15 measured what the kernel's division by the row
  length removes, so the row length is set deliberately here and both choices are reported.
  **The two cautions the plan already carries.** EC3 showed that fields read at a few chosen
  places lose to fields read everywhere, so the field sampled on the dividing surface alone is
  the description most likely to fail, and it is tried last. BT1 to BT3 and PP1 showed that a
  composition or a count often matches a field. The reference of rule 1 is therefore the two bulk
  phases plus the geometry, which is a strong reference: for a grain boundary the misorientation
  angle and the element's surface or cohesive energy; for a band offset between two monolayers,
  the difference of the two electron affinities (Anderson's rule); for a work of separation, the
  two surface energies.
  **The data.** No new electronic-structure calculation: the item is judged on published sets
  whose structures are known, and the first step is to confirm each set and its licence before
  anything is built (the duplication of M15 is the reason for the order). Candidates, in the
  order of trying: (a) the DFT grain-boundary energies of elemental metals (Zheng et al., Acta
  Materialia 2020: 327 boundaries of 58 metals, with relaxed cells), where a cell holds two
  grains of one element and the only difference across the plane is orientation; (b) the C2DB
  bilayers, named under M1 already, where the band alignment across the vacuum gap is the target
  and Anderson's rule is the reference; (c) a published table of the work of separation at a
  solid-electrolyte/lithium-metal contact, if one with structures is found; if none is, (c) is
  dropped and said to be dropped. The 128-atom three-phase cells of the hop model are already in
  hand and give a fourth, free test: the vacancy energy against the distance of the site from the
  nearest dividing plane, which is the profile of (ii) below with a label the repository holds.
  **What is compared, on the same folds.** (i) The cell as it stands: the periodic
  autocorrelation kernel on the whole cell, with no knowledge of the plane. (ii) The cell with
  the declared normal: the same channels with the along-normal direction weighted separately, and
  the profile of each field along the normal. (iii) The difference field: the interface cell minus
  the two bulk phases that make it, in the cell. (iv) The field on the dividing surface only. Each
  against the reference of rule 1 and against (i). Before any fitting, the kernel correlation of
  (ii), (iii) and (iv) with (i) is reported, since that number predicts whether the new
  description can gain anything (EC5 against EC3). The folds hold out whole materials: an element
  with all its boundaries, a monolayer with every bilayer it enters.
  **Gate, three parts.** (a) One of (ii) or (iii) beats the two-bulk-phase reference of rule 1 by
  more than the bootstrap interval of rule 4 on at least one of the sets. (b) The same
  description beats (i), the plain cell, by more than that interval on the same set: a gain that
  (i) already has is a gain of the periodic kernel and not of an interface object. (c) The gain
  holds on a second set of folds, as the SP2 margin did not until the folds were repeated. If all
  three hold, the interface earns a class: a cell with a declared normal and plane, its two bulk
  phases, and the derived difference and profile fields, written under rule 5 with its benchmark
  script. If (a) holds and (b) does not, the finding is that an interface is a periodic cell and
  the kernel already sees it. If (a) fails, the finding is that an interface is a frame plus a
  difference, the reference already says so, and nothing is added to the code. Either negative is
  written into the plan with its table. What this item does not claim: the charge-transfer
  activation energy of BT12 and the exchange-current density stay out of reach for the reason
  BT12 states, that the atomic structure of that interface is not known; this item is about
  interfaces whose structure is.
  **Cost.** Data fetching and the benchmark script only; the largest grain-boundary cells are a
  few hundred atoms, which the neighbour-list path of the periodic kernel handles. About a week
  if the first set confirms, and it waits for no other item.

**Order.** M4, M5 and M6 first: together they give the most results per line of code and supply the theory
section and two of the case studies of the publication plan. M1 and M3 are done as they are needed
by those three. M9 after M6 has reported; ~~M10~~ and ~~M11~~ **done 2 November 2026**, and what they now need is data and not more code -- a set of chiral crystals with a measured property for M10, and a design space whose candidates are not already computed for M11; ~~M12~~ **done 1 November 2026**, and what it now needs is a measured data set and not more code. M14 is the data M4 turned out to need, and
nothing else in this part waits for it. M15 came out of item BT7's external check on 6 November
2026 and needs no new data: it is a measurement on the benchmarks that already exist, and it
touches every kernel this part builds, so it comes before any further channel is added. M16 was added on 13 November 2026 out of a design question and waits for no other item; its first step is to confirm a public data set, and until one is confirmed nothing of it is built.

### Nanotechnology: the extensions a particle, a tube, a sheet and a coated surface ask for (26 October 2026)

The application is built around one object: an RDKit molecule with one conformation, loaded by
`load_dataset` in `cmfqsar/dataio.py`, given fields by `build_fields`, drawn by `Viewer3D`. Every
nanotechnology use breaks one of those three assumptions. A metal cluster or a quantum dot has no
lattice and no shared frame between particles of different sizes; a nanotube is periodic in one
direction and a sheet in two; a coated particle is an adsorbate problem on a curved surface; a
porous framework is a host. The periodic kernel (M-items above) supplies the kernel for all of
them. What is missing is listed here, grouped by the layer of the program each item touches, with
the module it starts from. The same rule 1 applies: every item is measured against the four-field
periodic model on the same folds before it becomes a default.

Two cautions are recorded before the items. First, the per-atom normalisation of the periodic
kernel removes the particle size, which is often the main variable in nanoscience; size must enter
as a separate descriptor (NT3). Second, the published nano-QSAR sets describe particles by size,
coating, zeta potential and composition rather than by atomic structure, and they come from
different laboratories. The corrosion study showed what that costs. The first study on such a set
tests whether the target is reproducible between sources before any kernel is compared.

**Data model and input**

* **NT1. A structure type that is not a molecule.** `CrystalFields` in `cmfqsar/periodic.py` stands in
  for a molecule inside the model, but `Dataset` in `cmfqsar/dataio.py` holds RDKit molecules only,
  and the Dataset panel reads SDF, MOL2 and SMILES. Needed: a `Dataset` that can hold ASE structures
  with a cell and boundary conditions, readers for CIF, POSCAR, extended XYZ and ASE databases, and
  the name and the target taken from the structure's info fields. Every other NT item depends on
  this one. About a week.
  **Built and measured 16 November 2026.** `cmfqsar/structures.py` reads crystals, layers, chains
  and particles into the same `Dataset` as molecules (a new `structures` list beside `mols`; a
  set holds one or the other), with the periodic directions checked against the cell, the name
  from the first of seven info fields, the target from a numeric info field (never an
  identifier, and nothing guessed when two fields could be it) or a CSV column, and the
  published split from a `subset` info field. `load_dataset` reads such files only when the
  caller says it takes structures; the 37 commands that expect molecules refuse them with a
  message that names `build-crystals` and the crystal window. The main window hands a structure
  file to the crystal window, the crystal window uses the published split, and `build-crystals`
  takes the one numeric info field as its target and refuses a CSV whose target column is not
  clear.
  **Measured** (`benchmarks/run_structures.py`): 60 crystals, 139 sheets, 39 nanotubes and 30
  metal clusters written in six formats and read back. Extended XYZ, the two ASE databases and
  ASE trajectories keep every name, target and periodic direction of all four kinds; the
  periodic channels agree to 1e-14 of their largest entry (9e-9 for extended XYZ, which writes
  eight decimals). CIF and POSCAR files state three periodic directions, so every sheet comes
  back as a crystal with channels 4.6 times their largest entry away, and exact once the
  directions are given; ASE cannot write a tube to either, nor a cluster to POSCAR. Reading the
  665 melting-point cells takes 0.07 to 0.22 s from every format except CIF (39 s).
  Three faults were found and repaired: ASE's reader drops the key-value pairs of a database
  row (the names and targets); it reads an `@` in a file name as an index marker, so
  `Ag@C4.cif` failed; and a structure with no cell had its coordinates replaced by fractions of
  a zero cell. The crystal window could not draw a tube or a cluster, because the periodic
  images needed three lattice vectors; it now draws and fits both.
  **Found on the way:** with no periodic direction the periodic autocorrelation already has no
  background term, and a cluster with no cell gives the channels of the same cluster alone in a
  60 Å box with the background off, to 1e-15. The first half of NT2 (open boundaries) therefore
  exists; the guard on the overlap kernel is what is left of it. And the electrostatic field of
  `inorganic_fieldset` guesses oxidation states by a combinatorial search that did not finish in
  ten minutes on five single-atom-catalyst sheets of 127 atoms (C, N and a metal), where the
  other fields of the same sheets take 0.05 s each; the crystal window's default fields include
  it. Not repaired here.
* **NT2. Particles of thousands of atoms.** The overlap kernel is quadratic in the number of atoms,
  and `AtomTable` concatenates every structure's atoms. For a particle the neighbour-list path of
  `periodic_autocorrelation` is the only one that scales. Needed: open boundaries in that function
  (no background term, no cell volume) and a guard in the model that refuses the overlap kernel
  above an atom count. Two days.
  **Built and measured 16 November 2026.** The open boundaries existed (NT1). What did not scale
  was the neighbour list itself: ASE bins the atoms by the cell, and a structure with no cell, or
  with no lattice vector across an open direction (a cluster, a tube as `ase.build.nanotube`
  writes it), puts every atom into one bin. Such structures now take a k-d tree from SciPy
  (`periodic._tree_pairs`), which gives the same pairs; crystals and layers with a full cell keep
  ASE's list and their numbers bit for bit. The three-body channels use the same list. The
  background term of a chain or a layer above 2,000 atoms is summed in blocks of 512 rows. The
  model refuses the overlap kernel for a structure of more than 2,000 atoms
  (`CMFModel.max_overlap_atoms`, saved with the model; None turns it off; molecules are never
  refused), and the crystal window refuses before it computes the fields.
  **Measured** (`benchmarks/run_particles.py`, about 4 minutes): copper icosahedra of 55 to 8,217
  atoms and carbon nanotubes of 96 to 6,000 atoms. The old list grew with the square of the atom
  count in time and memory (exponents 2.01 and 2.00): 11.6 s and 5.4 GB for 5,083 atoms. The
  tree grows with exponent 1.31 and takes 0.11 s there; the whole autocorrelation of 8,217 atoms
  takes 0.84 s and 330 MB. The overlap kernel of two structures grows with exponent 2.38: for
  100 particles of 2,869 atoms the training kernel would take 28 minutes for each field width,
  against 26 s for the autocorrelation. On 150 unrelaxed particles of six metals (13 to 3,564
  atoms, EMT energy per atom) kernel ridge regression on the autocorrelation reaches 26 meV per
  atom (q2 0.986) in 5-fold cross-validation repeated with five seeds, against 45 meV for a
  linear regression on n^(-1/3) for each metal and 70 meV for one on the mean coordination
  number; trained on the particles of at most 1,000 atoms it predicts the 54 larger ones to
  26 meV (size law 36 meV).
  **Corrected by NT3 (16 November 2026):** the random folds overstate this margin, because every
  geometry is built in all six metals. Holding each geometry out in all six metals at once, the
  kernel has the smaller error in 20 of 25 folds (median 31 against 43 meV), but it misses the
  13-atom particles by 587 meV when both 13-atom geometries are held out (size law 53 meV): it
  does not extrapolate to particles smaller than every training particle.
  **Found on the way:** a tube that grows in length is cheap for ASE's list (one bin across a
  thin tube), but its autocorrelation still grew with the square (exponent 1.93), because the
  background term of a chain pairs every atom with every other; a tube of 3,600 atoms needed
  960 MB. Summing in blocks makes the memory linear (228 MB there, 380 MB at 6,000 atoms); the
  time is still quadratic, 13.5 s at 6,000 atoms. An exact linear-time background would bin the
  separations across the axis; not done here. The mean coordination number, the count an EMT
  energy should follow, predicts it worse than the size law, because the energy is not linear
  in it.
  **Neighbour counts as the reference, added 16 November 2026,** while the twenty-fourth
  tutorial was written. `run_particles.py --stage counts`: a linear regression on the number of
  neighbour pairs per atom in each of the first four lattice shells, with its own coefficients
  for each metal, reaches 29 meV in cross-validation, level with the autocorrelation (+2.4
  [-8.3, +13.0] meV), and 15 meV on the larger particles, better by 11.1 [4.8, 17.4] meV. The
  fields are not needed for this target.
* **NT3. Size and shape as descriptors.** `cmfqsar/descriptors.py` computes RDKit descriptors for
  molecules. Structures need their own: atom count, diameter, surface fraction, aspect ratio; and
  the measured values of a nano-QSAR set (hydrodynamic size, zeta potential) read from a table and
  added through the descriptor block that the model already has. Two days.
  **Built and measured 16 November 2026.** Six descriptors under the `calc:` prefix
  (`cmfqsar/descriptors.py`, `SHAPE`): `atoms`, `diameter` and `gyration_radius` across the open
  directions (the size of a particle, the diameter of a tube, the thickness of a layer),
  `aspect_ratio` of the gyration tensor (particles), `surface_fraction` and `surface_area` from
  the Shrake-Rupley method (covalent radii, a 1.4 Å probe, 200 points per atom, periodic images
  included). `structures.attach_values` copies the numeric columns of a table into the
  structures' info fields, where the descriptor reader finds them; `build-crystals` takes
  `--descriptors`, `--descriptor-file` and `--descriptor-h`, and the crystal window a
  *Descriptors* box and *File → Read descriptor values from a CSV…*.
  **Found on the way:** the descriptor block was added beside the overlap kernel only; the
  invariant kernels (the periodic autocorrelation among them) ignored it without a word, so a
  structure's descriptors never reached the kernel a particle needs. It is now added beside
  them too (training and test kernels, the diagonal, and the per-fold kernels of aligned block
  weights); no stored benchmark combined the two, so no stored number changes.
  **Measured** (`benchmarks/run_shape.py`, about 4 minutes). The descriptors against answers
  known without them: the surface atoms of 11 copper icosahedra (13 to 5,083 atoms) are exactly
  the outer shell, 10 (k - 1)^2 + 2, and those of 7 truncated octahedra and decahedra exactly the
  atoms with fewer than twelve neighbours; 39 nanotube diameters agree with
  a sqrt(n^2 + nm + m^2) / pi to 2e-15 Å; blocks 2 to 6 times longer than wide have aspect ratios
  within 0.4 % of that. On the 150 EMT particles of NT2, the five descriptors beside the
  autocorrelation take the energy per atom from 28.8 to 16.2 meV in random folds, and from a
  median 30.9 to 16.0 meV in folds that hold out each geometry in all six metals (24 of 25 folds
  better than the size law, against 20 of 25 without them). The energy of the whole particle,
  which the per-atom channels cannot follow (q2 0.455), reaches q2 0.910 with them (liquid-drop
  regression on n and n^(2/3) for each metal: 0.825). On particles larger than every training
  particle the descriptors do worse than the autocorrelation alone (48.2 against 33.7 meV per
  atom). After the merge with tutorial 24, its count reference (a linear regression on the
  neighbour pairs in four lattice shells, for each metal) was added to the same folds: it is the
  best model of the whole particle's energy (q2 0.994 in random folds, all 25 geometry folds
  won, 0.991 on the larger particles) and of the larger particles' energy per atom (13.8 meV);
  on the energy per atom with geometries held out the descriptor model has the smaller error in
  18 of 25 folds (median 16.0 against 14.8 meV), but its worst fold is 462 meV against 73.
  **Found on the way:** holding out geometries corrects NT2's comparison (see there): the kernel,
  with or without the descriptors, misses the 13-atom particles by 460 to 590 meV per atom when
  it has seen none of them, where the size law misses by 53 meV. Not done here: a public
  nano-QSAR set with measured sizes and zeta potentials, whose first study is whether the target
  is reproducible between sources (the caution above).

**Fields and kernels**

* **NT4. Tubes and sheets.** Nanotubes and nanowires are periodic in one direction, sheets in two.
  M1 covers this (the background term with the repeat length or the area, and `PeriodicSpec` told
  which directions repeat). Nanotube handedness is invisible to a pair kernel (M10); the diameter
  and the metallic or semiconducting character are visible in the distances. No new item; NT4 is
  M1 measured on a nanotube set.
  **Measured 16 November 2026** (`benchmarks/run_nanotubes.py`, no change to the program). 147
  carbon nanotubes (n, m), 3 <= n <= 20, diameter 0.41 to 2.71 nm, at most 1,000 atoms in the
  cell, built by ASE with no lattice vector across the axis. The target is a band gap from a
  pi-orbital tight-binding model (hopping -2.7 eV exp(-(d - 1.42) / 0.184), so that curvature
  counts), computed exactly from the singular values of the block that joins the two
  sublattices; armchair tubes come out at zero and zigzag tubes with n divisible by 3 at a small
  curvature gap that falls as 1/d^2. The chain kernel: one cell and three cells agree to 1e-14,
  and a tube in a 20 A box given as a crystal differs by 6.1 times the largest entry. A chiral
  tube and its mirror image have the same channels exactly. The claims: the diameter is visible
  (gap of the 72 semiconducting tubes, periodic autocorrelation q2 0.885, three-body channels
  0.924, a Gaussian kernel on the diameter 0.940, linear regression on 1/d 0.953); the metallic
  character is not (n - m divisible by 3: balanced accuracy 0.660 for the autocorrelation, 0.634
  for the diameter alone, 0.590 for the three-body channels; chance is 0.5).
  **Found on the way:** the handedness block of M10 is a triple product of three different
  fields, so a structure of one element has none, and a chiral carbon tube and its mirror image
  are the same to every kernel of the program. A prototype in the benchmark
  (`shell_handedness`) takes the three vectors from three radial shells of one field instead:
  its channels change sign exactly in a mirror and vanish (1e-17) for achiral tubes. No target
  here needs it (a tube and its mirror image have the same gap), so it is not built into M10.
  The 1,000-atom limit keeps more tubes with n - m divisible by 3 (75 of 147), because their
  translational cell is three times shorter.
* **NT5. Curved surfaces for ligand shells.** The surface kernel (`SurfaceSpec` in
  `cmfqsar/invariant.py`) resolves the in-plane distance by the height above z = 0. For a coated
  particle the height becomes the distance from the particle surface, and the in-plane distance
  becomes the distance between anchor points along the surface. A `ParticleSurfaceSpec` beside
  `SurfaceSpec`, with the core given as a set of atoms, and a test that a flat core reproduces the
  surface kernel exactly. One week.
  **Built and measured 16 November 2026.** `ParticleSurfaceSpec` (a `SurfaceSpec` with a
  `shape`), `CoreSurface` and `fit_core_surface` in `cmfqsar/invariant.py`: a plane, a sphere or
  a cylinder through the outermost core atoms, the height an atom's distance from it and the
  in-plane distance the distance along it between the two anchor points (projection, great-circle
  arc, unrolled cylinder). The surface kernel's channels were split out into one function that
  both use, with unchanged arithmetic. `with_core` attaches a sample's core, and
  `CMFModel(kernel_source="particle", particle_shape=...)` reads it (saved with the model).
  **Found on the way:** the thinnest direction of a finite fcc(111) slab is tilted by about two
  degrees, because the ABC stacking shifts the layers against each other, so the plane is fitted
  to the outermost layer alone; and arccos of a dot product loses half the digits at small
  angles, so the arc uses 2 arcsin of half the chord.
  **Measured** (`benchmarks/run_ligand_shells.py`, about 10 minutes): a flat core reproduces the
  surface kernel exactly (difference 0) for three molecules on Au(111) and Au(100); a sphere and
  a cylinder are invariant to turning and moving to 6e-16 and 8e-16; a flat patch wrapped onto
  spheres of 10 to 500 A tends to the flat kernel as 1/R^2 (1.2e-2 to 4.9e-6). On 216 generated
  thiolate shells on gold icosahedra (target: the accessibility of the end groups to a 1.4 A
  probe) the particle kernel reaches q2 0.706 (0.738 on a finer grid), below the autocorrelation
  of the shell alone (0.810), of the core and shell together (0.862) and a Gaussian kernel on the
  recipe the shells were built from (0.836). The distance along the surface and the two heights
  leave out the radius of the core, which the spatial distances between neighbouring chains
  depend on. What the item still needs is a measured property of coated particles.
* **NT6. Fields for the core.** `inorganic_fieldset` gives oxidation states, atomic volume,
  electronegativity, mass and element indicators. A particle core adds the coordination number and
  the surface exposure of each atom, which `cmfqsar/exposure.py` computes for molecules and can be
  reused. Two days.
  **Built and measured 16 November 2026.** Three per-atom fields in `cmfqsar/periodic.py`,
  computed from the positions with the periodic images included (`CORE_FIELDS`,
  `core_columns`): `prop:coordination` (neighbours closer than 1.2 times the sum of the covalent
  radii, `coordination_numbers`), `prop:generalized_coordination` (the neighbours' coordination
  numbers summed and divided by 12, Calle-Vallejo et al. 2014, `generalized_coordination`) and
  `prop:exposure` (the Shrake-Rupley fraction of NT3's `surface_access`; `exposure.py` works
  through RDKit and needs a molecule). `inorganic_fieldset(core=True)` adds them; a shared site
  gets the value of its position times its occupancy; the command line takes them in `--fields`
  and the crystal window offers them as check boxes.
  **Found on the way:** the covalent-radius rule counts cation pairs in an ionic crystal (Mg in
  MgO gets 18 neighbours, Na in NaCl 6), so it suits metals and covalent solids; and the exposure
  moves by up to 0.03 when a particle is turned, because the probe points do not turn with it.
  **Measured** (`benchmarks/run_core_fields.py`, about 7 minutes): coordination numbers equal
  ASE's half-shell neighbour list on all 141,618 atoms of NT2's particles, exposed atoms are
  exactly those with fewer than twelve neighbours, Pt(111) and Pt(100) terraces give 7.5 and
  6.67 (published) and the bulk 12; 2.1 s for 3,564 atoms. On NT2's 150 particles (energy per
  atom) the core fields take random folds from 28.7 to 17.2 meV, the median geometry-held-out
  fold from 30.9 to 8.3 meV (shell counts 14.8, beaten in 21 of 25 folds; worst fold 207 against
  73, both 13-atom geometries held out), and the larger particles from 33.7 to 4.4 meV (counts
  13.8); the whole-particle energy only from q2 0.455 to 0.811. On 360 generated particles of two
  metals (EMT mixing energy, -54 to 176 meV per atom) they take random folds from 11.2 to 4.6 meV
  (exposure alone 5.7) and one-geometry-held-out folds from 16.2 to 13.2 (7 of 10 geometries
  better); a Gaussian kernel on neighbour counts by kind and coordination number reaches 6.8 and
  12.2, better than the fields in 9 of 10 held-out geometries, while a linear regression on the
  same counts reaches 22.4 and 22.5. Not done here: an oxide core, which needs a neighbour rule
  between cations and anions, and a measured property of particles.
* **NT7. Site-resolved models on particles.** Catalytic activity and binding belong to sites, not to
  the whole particle. This is M5 applied to particles: per-site rows of the channel tensor,
  per-site targets, and the decomposition that names which site carries the property. Measured
  first on adsorption energies by site on a cluster set. One to two weeks beyond M5.
  **Built and measured 16-17 November 2026.** The site profile of M5 needed no change for a
  particle (no background term, the k-d tree neighbours of NT2). What was missing:
  `sites.read_site_values` (a CSV table of structure, site and value) and `sites.fit_site_model`
  (the ridge parameter chosen on folds that hold out whole structures, since the grid search
  draws its folds over the samples), with `build-crystals --site-file`; `cmf sites` already
  predicted every site of a new structure. **Found on the way:** `contract.check_crystals`
  refused every structure without a full cell, so no model could predict a particle or a
  nanotube; it now refuses only a periodic direction with no lattice vector and warns of a
  periodicity no training structure has.
  **The data** (`examples/particle_sites`, made with UMA, oc20 head, about five GPU hours): OH
  atop every surface site of 48 Pt and Au particles of 38 to 147 atoms, eight shapes, each
  perfect and with 3 or 8 surface atoms removed; metal fixed, O held on the normal of its site
  (left free, it slid off a quarter of the sites to a bridge); relative to OH atop (111). 1,851
  of 2,090 distinct sites bind atop; the other 239 are atoms beside a vacancy. Slope on the
  generalized coordination number +0.22 eV (Pt, r 0.84) and +0.15 eV (Au, r 0.91).
  **Measured** (`benchmarks/run_particle_sites.py`, about 80 minutes without the stage of the
  references): q2 with particles held out
  / with each shape held out: site profile with NT6's core fields 0.929 / 0.920; Gaussian kernel
  on shell counts and both coordination numbers 0.902 / 0.855; linear regression on shell
  counts 0.830 / 0.802, on the coordination number 0.800 / 0.781, on the generalized
  coordination number 0.736 / 0.711; site profile without the core fields 0.744 / 0.754. The
  strongest site of an unseen particle is found (within 0.05 eV) by every model in 31 to 39 of
  48. The inner folds must hold out what the outer folds hold out: with particles inside and
  shapes outside, the core-field model fell to 0.843. A whole-particle model of the mean binding
  (q2 0.921), read site by site, follows the coordination number (rank correlation -0.72) and so
  runs against the binding (-0.76): the split names where the channels come from, not which site
  carries an average over sites. Not done here: a measured site property, and Pt-Au alloys.
  *Numbers of the site, 18 November 2026* (`run_particle_sites.py --stage references`), while the
  thirty-second tutorial was written. A Gaussian kernel on the counts, both coordination numbers
  and the exposure of the site reaches 0.927 / 0.904; with the core values summed over each
  distance shell, 0.933 / 0.900. The profile with the core fields leads by +0.004 [-0.021, +0.021]
  and +0.016 [-0.002, +0.033] over the first, -0.005 [-0.025, +0.009] and +0.020 [+0.007, +0.037]
  over the second: most of what the core fields add is the exposure of the site, and the profile
  over the distances adds about 0.02, on a new shape only. The stage takes about 70 minutes.

**Interpretation and display**

* **NT8. A viewer for large structures and cells.** `Viewer3D` in `cmfqsar/gui/viewer3d.py` draws a
  molecule as spheres and bonds with a co-field as isosurfaces. It needs instanced drawing for ten
  thousand atoms, a unit cell outline with periodic images, and no bond perception for metals.
  One to two weeks of Qt and OpenGL work. M13 is the same item seen from the crystal side.
  **Two of the three are done.** The cell outline with its periodic images came with M13
  (6 November 2026). The bonds came on **7 November 2026**, asked for by the author, because a
  crystal view that draws spheres alone cannot show an adsorbed organic molecule, which is the
  case items EC2 and EC6 are about: `cmfqsar/bonds.py` perceives a bond list from the distances
  over the cell *and* its periodic images (so a bond that crosses the cell boundary is drawn
  rather than lost), the crystal window offers *ball and stick* and *sticks* beside *balls* and
  *dots*, and **a metal atom gets no bonds**, which is this item's own rule: a distance rule
  gives every atom of a close-packed metal about twelve neighbours, so a slab stays spheres while
  the molecule on it gets its bonds. What a metal gets instead is
  `bonds.coordination_polyhedra`, the first coordination shell as a polyhedron, which is how an
  inorganic structure is read. The perception is display-only: no bond order, no sanitisation and
  no charge, which is M8's work and not this.
  **Measured** (`benchmarks/run_surface_view.py`, the `bonds` stage): the molecules of the two
  Fe(110) sets came from SDF files, which carry a bond table, so the rule has a ground truth on
  138 real molecules with their hydrogens. In the open it returns the molecule's own bonds for 72
  of 73 and 63 of 65; placed on the Fe(110) slab in its 16.68 x 11.79 A cell and wrapped so the
  box cuts the molecule in two, for **65 of the 65 and 57 of the 58 molecules that fit inside
  that cell**. The ones it gets wrong are almost exactly the molecules longer than a cell edge,
  which touch their own periodic image, so two atoms far apart in the molecule become neighbours
  across the boundary -- a property of the cell and not of the rule, and the one caution to carry
  into a picture. No bond ever reaches the slab, which the stage asserts. One molecule costs
  0.1 ms in the open and about 1 ms in a cell; the polyhedra of a 48-atom COD cell take 19 ms,
  and rock salt comes out 6-coordinate as it must.
  **What is left of the item** is the first clause: instanced drawing for ten thousand atoms. The
  images are still drawn as points and the spheres are still one mesh per call, so a particle of
  that size is the open part.
  **Done 17 November 2026.** `cmfqsar/gui/instanced.py`: one sphere or one cylinder on the
  graphics card and 16 numbers per atom or half bond, drawn with `glDrawElementsInstanced`; a
  card without OpenGL 3.3 gets the merged mesh built by the item itself. Measured first
  (`benchmarks/run_large_view.py`): the cost of the old drawing was not the drawing but
  pyqtgraph's Python loop over the vertex normals before the first frame, 4.69 s for 4,000
  spheres, which `instanced.vertex_normals` does in 312 ms and which every other mesh of the
  view now skips. On Intel(R) RaptorLake-S Mobile Graphics Controller: first frame of a 10,179-atom particle 67.37 s before (9 s
  to 124 s over seven runs, as other jobs shared the machine),
  11 ms now, 106 MB against 0.7 MB sent to the card; 49,049 atoms turn at
  16.8 ms a frame; graphene with 14,491 bonds as sticks 31.62 s before (after
  11.86 s to build), 5 ms now. The pictures cover the same pixels, and at most
  3 of 269,498 pixels differ by more than 8 levels. The crystal window draws the images as
  balls if asked, keeps sticks up to 50,000 bonds (was 4,000) and centres a particle on its
  atoms. **Found on the way:** a second 3D view drew none of its meshes, because pyqtgraph's
  shader programs were compiled in the first view's OpenGL context; `app.py` now shares the
  contexts, and the benchmark shows 0 pixels without and the full picture with. The `cell_view`
  table's drawing times were taken without a screen and so never contained the first frame; the
  manual says so now.
* **NT9. The co-pattern as a plot.** The invariant kernels have no co-field. `top_channels` returns
  the ranked channels; the Results panel needs a chart of weight against distance for the chosen
  pair of field types, and the viewer needs site colouring by contribution (NT7). Three days.
  **Done 6 November 2026.** `cmfqsar/copattern.py` turns a fitted model into one curve per pair
  of field types: `copattern` returns the distance grid with the weight and the weight times the
  spread, `copattern_rows` the same numbers as a table, `has_copattern` whether a model has one.
  `cmfqsar/gui/copattern_panel.py` draws it, with boxes for the pair and for which of the two
  quantities is on the y axis, in the new *Co-pattern* tab of the main window's Results panel and
  beside the ranked table in the crystal window's *Reading* tab. The axis is whatever the kernel's
  channels are indexed by and the label says which: the distance between two atoms
  (molecular and periodic autocorrelation), the in-plane distance (surface kernel), the reciprocal
  length q (M6). A kernel that resolves a distance **further** -- the surface kernel resolves it by
  the heights of both atoms -- has a point that is the sum of the weights of the channels at that
  distance, and the note under the chart says how many were summed; the sum is the right summary
  because a prediction is a sum over channels, and the table beside it still names the individual
  channels. Two kernels are refused with a reason instead of being drawn wrongly: the three-body
  channels of M10 (two radii and a separation, not one distance) and the overlap kernel of the
  fields, which has a co-field. The site colouring the entry also asks for was built by M13
  (`crystal_window._draw_sites` for a cell, the atom contributions of rule 3 for a molecule), so
  nothing of NT7 was needed.
  **Measured** (`benchmarks/run_surface_view.py`, the `copattern` stage): on two kernels that have
  no co-field, the identity that makes the weights a reading -- the bias plus the sum over every
  channel of weight times channel is the prediction -- holds to 8e-14 on the periodic
  autocorrelation of the thirteen COD electrolytes (target spread 16.3) and to 2e-12 on the
  surface autocorrelation of the 73 Fe(110) adsorbates (spread 63.8 kJ/mol); both are rounding.
  The leading pair is the electrostatic field with itself, 26 % of the reading, peaking at 8.0 A
  on the conductors, and the electrostatic with the hydrophobic field, 28 %, peaking at 2.25 A in
  the plane on the adsorbates. One curve costs 0.1 to 1.1 ms, so the chart follows the box with no
  wait, even where a pair block is 612 channels.
  **Not done:** one pair at a time and no overlay of two pairs; a chirality block is left out of
  the curve rather than given an axis of its own.
* **NT10. Complementarity with a porous host.** `cmfqsar/protein.py` and
  `cmfqsar/complementarity.py` read a PDB protein and resolve scores by residue. A framework read
  from CIF with periodic images, and scores resolved by framework atom type, extend the same dialog
  to MOFs and zeolites. This is M7; NT10 is its measurement on a gas-uptake set.

**Application panels, command line and proof**

* **NT11. Model panel and command line.** A kernel source entry for "periodic" and "particle
  surface" in the Model panel, with the cutoff, width, taper and background controls that
  `build-crystals` exposes, and the descriptor block shown next to the fields. On the command line,
  `build-crystals` needs the open-boundary and lower-dimensional options and the descriptor table,
  and `predict` needs a path that accepts structure files, since `cmd_predict` reads molecules
  only. Four days.
  **Done 17 November 2026.** Most of the item had arrived with other items: the crystal window
  of M13 is the Model panel of structures, with the periodic kernel and its cutoff, width, taper
  and background; `--pbc` and the window's *Periodic in* (layers, chains) came with M13 and M4,
  the descriptor block and table (`--descriptors`, `--descriptor-file`, the *Descriptors* box)
  with NT3, and `cmf predict` on structure files with M13. What was left: the particle surface
  kernel of NT5, which only Python could use. `periodic.core_mask`, `split_core`,
  `particle_table` and `structure_table` split a structure into its core and ligand shell by a
  rule (metals, a list of elements, or a per-atom array) that is saved with the model
  (`CMFModel.particle_core`); `build-crystals --kernel particle-surface` with `--core`,
  `--core-shape` and `--shell-heights`, refusing the options of the periodic kernel; `predict`
  applies the saved split; `cmf sites` refuses the model. The window offers the kernel with its
  controls, open boundaries (*none: a particle or a molecule*, `--pbc none` named in the help),
  and a *Descriptor weight* box (`--descriptor-h`). The indicator fields of a particle model are
  taken from the shells, so the core metal gets none. `examples/coated_particles` holds 72
  shells of the NT5 generator with their cores: the particle kernel gives q2 0.402 and the
  autocorrelation of the whole particle 0.569 (5 folds), the order NT5 found. Tests:
  `tests/test_particle_kernel_cli.py`; the table built by the rule gives exactly the kernel NT5
  built by hand, and the window fits the model of the command line to the same q2. No
  measurement was needed.
* **NT12. Benchmarks and tests.** Rule 5 requires a benchmark per module. Candidate sets with public
  atomic structures: metal clusters from the Cambridge Cluster Database for energies, a nanotube
  set for band gaps, and a MOF uptake set such as CoRE MOF with simulated loadings. Each needs a
  script under `benchmarks/`, a results folder, and tests of the invariances (a rotated or
  re-centred particle gives the same channels; a supercell of a tube gives the same channels per
  atom). One week per set.

**What this does not cover.** Properties that depend on long-range shape, such as the plasmon
resonance of a particle above a few nanometres, are set by continuum electrodynamics and not by pair
distances. Self-assembly of DNA structures and of block copolymers is a mesoscale problem where the
atomistic field is the wrong level of description. Neither is planned.

**Order.** NT1, NT2 and NT4 (that is, M1) first, then NT8: nothing can be shown or checked in the
application before structures load and draw. NT5 and NT7 are the two items that carry new
results; the rest is the plumbing the molecular side already had. NT12 runs alongside each item it
measures.

### Electrochemistry: the extensions the surface frame and the metal centre ask for (25 October 2026)

Electrochemistry is already in the repository under other names. The corrosion-inhibitor series
(`examples/corrosion`, `examples/corrosion_hcl`; `benchmarks/results/corrosion/`, `corrosion_hcl/`,
`corrosion_qm/`, `multitask/`) are adsorption potencies on a metal in acid; the Fe(110) set
(`examples/corrosion_fe110`) holds UMA adsorption energies and relaxed poses in the surface frame,
normal along z, top layer at z = 0; the surface autocorrelation kernel (`SurfaceSpec` in
`cmfqsar/invariant.py`, `--kernel surface`) models molecules on a plane without alignment and
without co-fields; and the quantum stage (`cmfqsar/orca.py`, `cmfqsar/cdft.py`) brings Hirshfeld
and CHELPG charges, Fukui indices and Fukui grids into the kernel. What that work settled: on the
HCl series the quantum fields and descriptors do not beat the five fields (mean q² 0.38 against
0.38, `corrosion_qm/table.md`), the aligned overlap kernel and the frameless kernels alternate in rank
from series to series, and two endpoints on one kernel give a selectivity co-field.

What electrochemistry asks for next is decided by who the partner is. A redox potential of an
isolated molecule is an electronic-structure quantity, and the program already carries what a
congeneric series needs for it: Fukui and charge fields, the ionisation potential and electron
affinity as descriptors, the applied potential and the pH as descriptors, the GP variance for a
series of twenty. Nothing below is required for that; it is a benchmark to run, not code to write.
Three partners the program cannot describe yet are an electrode surface approached face-on, a metal centre
with its ligand periphery, and a cation as the receptor. The items are ordered by the code each
needs. Rule 1 holds with two references: the surface autocorrelation kernel on the Fe(110)
adsorption energies for anything on a surface, and the five-field model plus the ORCA descriptors
for anything molecular.

**Small (days each)**

* **EC1. Oxidation state, spin state and solvent in the quantum stage.** `make_input` in
  `cmfqsar/orca.py` takes the charge from RDKit's formal charges and the lowest multiplicity, in
  the gas phase. A catalyst is Fe(II) or Fe(I), triplet or quintet, in acetonitrile or water; a
  radical electrolyte is a doublet. Read `charge` and `multiplicity` from SD properties when they
  are given, add a continuum-solvent keyword and a def2 basis with effective core potentials for
  the heavy elements, parse the Mulliken spin populations that stand next to the charges into
  `prop:spin`, and let `cdft.py` read the potential cube as it reads the density and spin cubes.
  The module's own measurement says Gaussian fits represent long-range tails badly, so the CHELPG
  field, already there, stays the first choice for the potential. Measure on a quinone or
  phenazine redox-potential series with Hirshfeld, Fukui and spin fields against the five fields
  and against the IP/EA descriptors alone; the conceptual-DFT result on corrosion says where not
  to expect a gain, and the Hammett result where to.
  **Done 5 November 2026. The machinery works and the gate is not passed: no quantum field
  improves on the five ordinary fields on this series, and the measurement says why.**
  **What was built.** All five pieces the item lists. `state_from_properties` reads `charge` and
  `multiplicity` from the SD properties (also capitalised, also `total_charge` /
  `spin_multiplicity`), refusing a multiplicity below 1 or of the wrong parity for the electron
  count rather than adjusting it, because the likely cause is a mistake in the file;
  `ion_multiplicity` gives the two ionic states their own spin states, which is what makes a
  Fukui index of an open-shell parent possible at all. `solvent_lines` takes either a name ORCA
  knows (`CPCM(water)`) or one of `SOLVENT_CONSTANTS` or an (ε, n) pair, which becomes a `%cpcm`
  block; `Config.solvent` passes it to every input of a molecule, and `qm_solvent` records it in
  the file so a cached result cannot be mistaken for a gas-phase one. `HEAVY_LEVEL` names
  `def2-ECP` explicitly (the threshold is rubidium, Z = 37, which `needs_ecp` reports). The
  Mulliken spin populations are parsed from the fourth column of the open-shell charge block into
  `prop:spin`, `prop:spin_anion` and `prop:spin_cation`, with `spin_total*` beside them. And
  `cdft.py` reads the potential cube: `orca_plot` type 43, which unlike the density and spin plots
  asks for the saved density **by name** rather than offering one, and writes
  `<job>.scfp.esp.cube`, whose header is identical to the density cube's, so `read_cube` and
  `same_grid_as` needed no change. Established by experiment on the running program, not from the
  manual.
  **The cache was protected.** `cache_key` folds the solvent and the multiplicity in only when
  they are given, so a gas-phase lowest-spin key is byte-identical to the one it had, and the ORCA
  results the other benchmarks have already paid for are not thrown away. A test asserts it.
  **The data set.** 69 substituted phenazines with a computed one-electron reduction potential
  (`examples/phenazine/`, `examples/make_phenazine_examples.py`), −2.092 to −0.160 V against a
  training mean error of 0.285 V, superimposed on the core to 0.08 ± 0.07 Å. Three faults in the
  source geometries were repaired and are reported by the recipe; one molecule was dropped by name
  and reason. The quantum stage cost **10.73 hours** for 69 × 3 single points at
  `B3LYP D3BJ def2-SVP` with CPCM at the constants of dimethoxyethane, 0 failures.
  **The spin populations are correct**, which is a check and not a result: they sum to
  1.0000 ± 0.0000 as a doublet must, 34.5 ± 5.9 % of the unpaired electron sits on the two core
  nitrogens, and on average 4 % of it leaves the core.
  **What was measured** (`benchmarks/run_phenazine.py`,
  `benchmarks/results/phenazine/table.md`): eight descriptions under five random folds and under
  the three source tables held out one at a time, each choosing its ridge and field width inside
  each fold, compared by paired bootstrap intervals over the per-molecule absolute errors. Mean
  absolute error in volts on random folds: the electron affinity alone 0.194, nine global quantum
  numbers 0.181, the five ordinary fields 0.158, with the Hirshfeld charge field 0.153, with the
  Fukui fields 0.151, with the spin field 0.161, with all of them 0.151, the spin field alone
  0.290. **Every quantum-against-ordinary interval holds zero**: Hirshfeld +0.006
  [−0.016, +0.028], Fukui +0.007 [−0.012, +0.029], all together +0.007 [−0.015, +0.031], spin
  −0.003 [−0.008, +0.002]. With a source table held out, nothing separates at all and every model
  sits near 0.23 V against a mean of 0.285.
  **Why, measured rather than argued.** The kernel is a normalised overlap, so what matters is how
  much a field varies across the series. Through the spin field alone two molecules of this series
  are **0.910 ± 0.127** alike, and through f⁺ **0.953 ± 0.032**, against 0.315 for the
  electrostatic field, 0.344 for the Hirshfeld charge field and 0.308 for the dual descriptor. The
  added electron always goes to the same place, so the field that says where it went is nearly a
  constant and cannot separate two molecules by what they share. The co-field says the same from
  the other side: the Hirshfeld charge field carries twice the weight of anything else (+0.201
  against +0.122) and its strongest point sits 2.87 Å from the nearest core nitrogen, among the
  substituents.
  **The circularity, and the control that handles it.** The target is computed and comes from the
  same kind of calculation as the spin field, so a good score would not have been evidence about
  an experiment. The electron affinity alone — one number, no geometry, correlated +0.77 with the
  target — is what separates "the field predicts the potential" from "the field recovers the
  global number". It is a strict control and no field beats it with an interval excluding zero
  (the best, all the quantum fields together, gains +0.043 [−0.003, +0.090]).
  **What this result is worth.** It names the series the spin field is *for*: one whose members
  reduce at **different places** — competing redox centres, or an electron that moves between the
  ring and a substituent — rather than one fixed core decorated differently. A phenazine series is
  the opposite case. The field was cheap once the quantum stage could produce it, and a negative
  result with a measured explanation tells the next person which series not to try.
  **Not done:** the potential cube is read but not measured against the CHELPG field, which the
  item's own text says should stay the first choice; no dialog in the application for the solvent
  or the spin state (the ORCA dialog has neither); the `prop:spin` field of an open-shell *parent*
  is implemented and tested but never exercised on a real radical series; and no quinone series,
  which is the other data set the item names and the one where the two redox centres differ.
* **EC2. Planar alignment.** Built 27 October 2026: `cmfqsar/planealign.py` (flat, flat-up,
  upright and auto poses, the refinement in the plane or with tilt, the in-plane and height
  RMSDs), `cmf align --by plane`, `tests/test_planealign.py`, `benchmarks/run_fe110.py` with
  `benchmarks/results/fe110/table.md`, the README section *Posed by rule: the surface frame
  without the slab* and its manual section. The ask was a principal-axes aligner that lays a
  molecule on z = 0 with a chosen face down, refined by `field_align` restricted to the plane,
  the normal and the tilt, so that the overlap kernel gets a surface frame and a surface
  co-field. **Gates not passed, and the item stays as a display tool, as the ask said it then
  would.** Pose recovery: the chemisorbed benzimidazoles UMA left flat are reproduced to 0.36 Å
  from the relaxed geometry *given the face*, but the face of a planar molecule is a mirror in
  the plane that neither the "flattest face down" rule (which reads chemisorption bending
  backwards, 2.2 Å) nor the field similarity to one reference decides; the upright and oblique
  third are 3 Å from any rule pose, and refining the tilt hurts everywhere. Models: the overlap
  kernel in the rule frame from MMFF conformers gives q² 0.27 on the benzimidazoles, exactly the
  relaxed frame with its heights levelled (0.27), and nothing on the quinolines; the surface
  kernel on the same rule poses gives 0.31 and 0.00, so the rule frame does not beat it. What the
  measurement found instead is that the relaxed frame carries the outcome of the relaxation: a
  line on the lowest heavy-atom height alone predicts E_ads with q² 0.47 and 0.42, so the
  0.5–0.66 quoted for the Fe(110) sets was mostly the relaxation's verdict, and the number for
  E_ads from structure alone is about 0.3 and about 0. The co-field in the rule frame agrees with the
  relaxed-frame one only at the height of the ring and only for some fields (r 0.6 for the
  hydrophobic field on the benzimidazoles, for the steric and donor fields on the quinolines,
  below 0.3 for the rest and for everything 1.5 Å higher).
* **EC3. Fields at anchored points.** The potential and its gradient at fixed points of the
  shared frame as descriptors: the positions of the atoms of a bound intermediate, the metal
  site, the reaction centre of a Hammett series. `_gauss_field_at` and `coulomb_potential` in
  `cmfqsar/complementarity.py` already evaluate fields at points; a descriptor source in
  `cmfqsar/descriptors.py` that takes a list of points in the frame and reports value and
  gradient per field makes them inputs. The gradient at the reaction centre is the oriented
  electric field of the electrostatic-catalysis literature, so it arrives with a physical unit.
  Measure first on the Hammett sets, where the through-space component of σ has a literature,
  against the field model alone; the catalyst use waits for EC4.
  **Done 5 November 2026. The machinery works and the gate is not passed, and not narrowly:
  reading a few places loses to reading everywhere on every target measured.**
  *Built:* `field_at_points`, `field_gradient_at_points`, `coulomb_at_points`, `anchor_names`,
  `anchored_row` and `anchored_matrix` in `cmfqsar/descriptors.py`, `tests/test_anchors.py`
  (17 tests), `benchmarks/run_anchors.py` with `benchmarks/results/anchors/table.md`, and the
  manual section *Reading a few places instead of all of them*. The reading is exact — every atom
  contributes, unlike `evaluate_gaussians`, which drops Gaussians below 1e-5 of their peak and is
  the routine that draws a field on a grid. The gradient is checked against a finite difference of
  the value at every anchored point of every field, on real molecules, inside the benchmark as
  well as in the tests: it agrees to 1e-11.
  *Two sources, because the item's "physical unit" claim needs one.* The Gaussian field of a field
  set is not a Coulomb potential, so the gradient of the Gaussian electrostatic field is
  proportional to an electric field near the atoms and is not one in volts per angstrom.
  `source="coulomb"` reads the true point-charge potential and its gradient from the same charges,
  in e/angstrom and e/angstrom^2. The distance-dependent dielectric of
  `cmfqsar.complementarity.coulomb_potential` is deliberately not offered, because its gradient is
  not the physical field.
  *The places are given and not chosen.* For the Hammett series the frame is a rule, so the ring
  positions are exact: the ipso carbon, the centroid, 1.7 angstrom above the face, and 1.5 angstrom
  beyond the meta and para carbons, which is where the reacting group of the sigma definition sits.
  For the nickel complexes of EC4 the metal is at the origin by the alignment, and the two
  substituent points are where EC5's vector co-field put its strongest arrows.
  *The gate.* Mean absolute error against the five-field model: sigma_m 0.132 against 0.097,
  a difference of -0.035 [-0.066, -0.008]; sigma_p 0.214 against 0.154, -0.060 [-0.119, -0.015];
  pi 0.784 against 0.313, -0.473 [-0.637, -0.327]; nickel E_red 0.044 V against 0.029 V,
  -0.015 V [-0.023, -0.006]; nickel E_ox 0.280 V against 0.150 V, -0.130 V [-0.418, +0.034].
  Every interval but the last excludes zero, and the last excludes it under neither design. Added
  to the five fields the block ties on sigma_m (-0.0029 [-0.0190, +0.0127]) and loses elsewhere.
  The reaction-centre points on their own are the worst model in the table, with a negative R2 on
  four targets of five: at 2.9 angstrom from the ring centre the Gaussian field is small, and eight
  columns of small numbers overfit.
  *What survives.* The true Coulomb potential is the better anchored descriptor, by
  +0.0235 units on sigma_m [+0.0031, +0.0478], which is the item's physical argument confirmed in
  the one place it could show. And the field model's advantage is not that it has more numbers: the
  anchored block has 100 columns on 95 substituents and still loses.
  *The methodological result, which is the most useful part.* Item EC5's diagnostic -- ask, before
  fitting, whether a new description can differ from the one the model has -- **misled here**. The
  best single anchored column reaches |r| 0.85 with the nickel oxidation potential and 0.83 with
  sigma_p; the block then gives R2 -0.88 and +0.12 under nested cross-validation. The difference is
  selection: a correlation between two whole kernels is one number computed once, while the best of
  60 columns on 25 molecules is a maximum over 60 tries. A whole-kernel correlation is a fair
  diagnostic and a best-of-N column correlation is not, and this item is the measurement that says
  so.
  **Not done:** the catalyst use waits on data and not on code, since no series with a measured
  catalytic property was found in machine-readable form (EC4 records that search); the application
  has no way to place points in a frame, so the block is available to a script and not to the
  window; and the block cannot be named like the other computed descriptors, because it needs the
  field set and the points as well as the molecule.
  **Measured again 14 November 2026**, for the reason given in the entry of item EC5. The numbers
  above are those of the first measurement. Mean absolute error against the five-field model now:
  sigma_m 0.136 against 0.102, -0.034 [-0.067, -0.004]; sigma_p 0.187 against 0.150,
  -0.037 [-0.073, -0.006]; pi 0.796 against 0.293, -0.506 [-0.672, -0.347]. The nickel numbers do
  not depend on the Hammett files. The verdict of the gate is unchanged. Two readings changed.
  The Coulomb source against the Gaussian one on sigma_m is +0.0253 [+0.0017, +0.0522], but with
  the charge repair of item D11 alone, on the faulty SF5 structure, it was
  +0.0079 [-0.0337, +0.0427]; on sigma_p it is +0.0007 [-0.0512, +0.0461]. So that secondary
  result is not firm. And the anchored block on sigma_p now gives R2 +0.51 instead of +0.12, where
  the five fields give +0.71; the nickel example of the methodological result (R2 -0.88) is
  unchanged.

**Medium (one to two weeks each)**

* **EC4. Transition-metal complexes.** The steric table in `cmfqsar/atomtypes.py` stops at the
  main group, the Sybyl typing knows no metal, and RDKit will not sanitise most coordination
  complexes without dative bonds. Every molecular-electrocatalyst study rests on this, and the
  catalysis bullet of H already names it. Needed: van der Waals parameters and types for Fe, Co,
  Ni, Cu, Mn, Zn, Ru, Rh, Pd, Pt and Ir, zero hydrophobic and hydrogen-bond increments for them,
  a loader that reads complexes from XYZ or MOL files with dative bonds and the charge and spin
  of EC1, and the metal identity as a descriptor or a task. The frame is free: the metal and its
  first coordination sphere align every member of a series. Gate: a five-field model on a
  tabulated series with a shared frame (iron porphyrins for CO₂ reduction with the turnover
  frequency and overpotential of the catalytic Tafel-plot benchmarking; nickel diphosphines with
  their hydricities) measured against the ORCA descriptors alone, with the co-field read for the
  known second-sphere effects: the pendant proton relay, the through-space cation, the steric
  shield. The data are dozens of compounds per reaction, so this is work for a Gaussian process with intervals,
  never SVR, and leave-one-chemotype-out applies.
  **Done 5 November 2026. The machinery works and the gate is passed, on a different pair of
  series from the two the item named, because no machine-readable table of either was found.**
  *Built:* `cmfqsar/complexes.py` (reading a complex from coordinates with dative metal–ligand
  bonds, the ligand charge assignment, the metal site as numbers, and two frames), van der Waals
  parameters for all 29 d-block metals in `cmfqsar/atomtypes.py`, a charge model that survives a
  metal and zero hydrophobic weight on it in `cmfqsar/fields.py`, `.xyz` support in
  `read_molecules` and in the application's file dialog, `tests/test_complexes.py` (36 tests),
  `examples/make_metal_examples.py`, `benchmarks/run_metal.py` with
  `benchmarks/results/metal/table.md`, and the manual section *A metal in the middle:
  coordination complexes*.
  *Three faults found, each silent.* The Gasteiger scheme has no parameters for a d-block metal
  and one metal atom makes RDKit return "not a number" for *every* atom, so the electrostatic
  field of a complex was identically zero: 197 of 200 iron complexes checked. A one-atom ligand —
  a chloride, bromide or iodide — is left neutral by bond perception whatever charge it is asked
  for, so the charge that belonged to the halide went to the metal and a quarter of the iron
  series had the right total charge and the wrong charge inside it. And the steric table stopped
  at the main group, so every metal had the default radius; the parameters now come from the
  universal force field, with its van der Waals distance halved and put on the scale of the
  Tripos radii by the ratio of the two carbon values (iron 1.285 Å against carbon 1.70 Å).
  *The data.* The item's own two series could not be used. The iron-porphyrin turnover
  frequencies are spread over separate papers with different conditions and analysis methods,
  which those papers themselves warn against pooling, and the complete hydricity table of the
  nickel diphosphines sits in a publisher's supporting-information file rather than in a data
  repository, and was not retrieved. Two public series
  with clear licences were used instead: 2216 iron(II) complexes from the structural database
  with a computed Fe(III)/Fe(II) reduction potential (MIT licence), which share the metal and
  nothing else — 377 different first coordination spheres — and 25 substituted triaqua
  nickel–bis(pyrazolyl)pyridine complexes with the computed potentials of two couples (CC BY 4.0),
  which share one ligand skeleton and one N3O3 sphere and carry the natural population analysis
  of the same calculation as their own control. Both targets are computed, not measured.
  *The gate.* On the nickel series the five ordinary fields in the shared frame reach a mean
  absolute error of 0.150 V on the Ni(III)/Ni(II) potential against 0.345 V for the population
  analysis of the calculation that produced the target and 0.370 V for the coordination geometry
  alone, with a training-mean error of 0.488 V; the paired differences are +0.195 V
  [+0.068, +0.321] and +0.220 V [+0.085, +0.355], and leave-one-out agrees. The co-field reads
  the second coordination sphere, as the item asked: its largest weights sit 4.5 to 7.3 Å from
  the nickel atom, among the substituents rather than at the metal or its donors. The other
  couple, Ni(II)/Ni(I), has a standard deviation of 0.06 V and little to predict: the fields
  reach 0.029 V against 0.043 V, which the random folds call a difference and leave-one-out does
  not.
  *The iron series adds two results of its own.* The frameless field autocorrelation reaches
  0.253 V against 0.313 V for the element counts with the metal site and a training-mean error of
  0.523 V, a difference of +0.060 V [+0.049, +0.071] that survives holding whole coordination
  spheres out. This is the first inorganic target in this repository where a field beats a
  composition; items BT1 to BT3 found the opposite on an average cell voltage, and the difference
  is what the target is. And the frame decides whether the overlap kernel works at all: in the
  frame each file happens to carry it scores 0.490 V, barely better than the training mean
  (R² = +0.083), and in the metal-and-principal-axes rule frame it scores 0.302 V (R² = +0.588),
  so the frame is worth +0.188 V [+0.173, +0.202]. That lifts the overlap kernel just past the
  composition (+0.012 V [+0.001, +0.022], and +0.022 V [+0.009, +0.033] with the coordination
  spheres held out) and leaves it behind the kernel that needs no frame
  (+0.049 V [+0.039, +0.058]). Measuring this on a random 800 of the complexes instead, which was
  tried first because the overlap kernel costs most of the stage's hour, made the rule frame tie
  the composition rather than pass it, so the subset answered a different question and every
  model is measured on all 2216.
  *What the two frames are worth.* Matching the first coordination spheres onto a reference
  complex, over every assignment that pairs donors of the same element, puts the nickel donors
  0.03 ± 0.04 Å apart. The principal-axes rule puts the same donors 1.82 Å from where the match
  puts them (worst 3.45 Å), so the rule is not a substitute for the match on a congeneric series;
  on the iron series it is nearly degenerate for 11 % of the complexes. The matched frame is also
  the one place the phenazine symmetry trap of EC1 reappears, and the search over assignments is
  there for it.
  *The composition on the nickel series, added 14 November 2026,* while the twelfth tutorial was
  written. The gate compared the fields with the numbers of the calculation and with the metal
  site, and the composition, the reference of the iron series, had not been run on the nickel
  series. It gives 0.195 V with leave-one-out (R² +0.779) and 0.245 V with five folds against
  0.157 V and 0.150 V for the fields in the matched frame: +0.038 V [−0.025, +0.097] and
  +0.095 V [+0.014, +0.180], so two designs disagree and 25 complexes do not show what the fields
  add to it. The number of nitrogen atoms alone has a leave-one-out q² of 0.76. The gate against
  the quantum numbers stands. Also found: the four invariant kernels that the benchmark builds
  for four attenuations are equal, so the search inside the folds chooses between copies; the
  scores are right. A new run of the iron invariant model gives 0.254 V and 0.285 V against the
  stored 0.253 V and 0.284 V, and the code of the commit that stored them reproduces the stored
  numbers, so later changes of the program moved them by less than 0.001 V.
  **Not done:** the metal identity is a descriptor the reader provides and neither series
  exercises it, since one is all iron and the other all nickel; no series with a measured
  electrocatalytic property was found in machine-readable form, so the catalysis claim the item
  wanted is not made; the electrostatic field of a complex still uses the charges of the free
  ligands, which understates the donor atoms, and a calculated charge per atom is the first
  extension; and the spin state of EC1 is stored on a complex and never used, because both series
  are measured at one state each.
* **EC5. The electric-field kernel.** Every field in the program is a scalar; the quantity a
  reaction centre feels is the vector ∇φ. The integral of ∇φ_A·∇φ_B over space, for φ the sum of
  atom-centred Gaussians, is the second derivative of the overlap of `cmfqsar/kernels.py` with
  respect to the pair distance and stays in closed form, so rule 3 is kept. A field type `efield`
  with that kernel, a vector co-field (coefficients on the same atoms, drawn as arrows), and the
  Shapley decomposition unchanged. Measure on the Hammett sets and on the EC4 series against the
  scalar electrostatic kernel; the item is justified only where the vector kernel beats the
  scalar one by more than the interval, which the through-space catalysis literature says it
  should on the cationic porphyrins.
  **Done 5 November 2026. The machinery works, it is exact, and the gate is not passed: the
  vector kernel is a near-copy of the scalar one, and added to the five fields it costs accuracy
  rather than adding any.**
  *Built:* the field kind `efield` in `cmfqsar/fields.py` (same charges, different kernel, not one
  of the five defaults and asked for by name), `efield_pair_factor` and the kernel, gradient and
  self-kernel paths in `cmfqsar/kernels.py`, `evaluate_gaussian_gradients`, `cofield_gradient` and
  `cofield_arrows` in `cmfqsar/cofields.py`, `tests/test_efield.py` (26 tests),
  `benchmarks/run_efield.py` with `benchmarks/results/efield/table.md`, and the manual section
  *The field a reaction centre feels*.
  *The closed form.* The pair integral of two Gaussians of the shared width is the ordinary
  overlap times `3 alpha / 2 - alpha^2 d^2 / 4`. The item's own text calls this the second
  derivative of the overlap with respect to the pair distance; it is the negative *Laplacian* with
  respect to the separation of the two centres, which is not the same thing, and the formula here
  is the one that matches a grid integral — to 0.000 % on two real molecules with 2.7 million
  points, and exactly on single pairs in the unit tests. It is the only pair integral in the
  program that changes sign: zero at `d = sqrt(6/alpha)`, 2.45 angstrom at alpha = 1, and 72 % of
  the atom pairs of the Hammett series lie beyond it. The kernel matrix is still positive
  semidefinite, since it is an inner product of two vector fields, and that is tested rather than
  asserted.
  *The reading that predicted the result, used in advance this time.* The cosine-normalised vector
  and scalar kernels correlate **+0.980** over the 4371 pairs of the Hammett series. A description
  that orders a series almost exactly as one already in the model cannot change it much, which is
  the lesson item EC1 learned after the fact.
  *The gate.* Added to the five fields: sigma_m +0.0005 [-0.0037, +0.0051], sigma_p
  +0.0068 [-0.0045, +0.0190], nickel E_ox **-0.0138 V [-0.0342, -0.0005]** and
  -0.0136 V [-0.0307, -0.0017] under leave-one-out, so on the one series where it does anything
  measurable it makes the model worse, which is what a sixth nearly collinear field should do.
  Used *in place of* the electrostatic field it ties the five-field model everywhere (nickel E_ox
  +0.0019 V [-0.0031, +0.0077]), so it is a substitute at the same price. Alone against the scalar
  field alone it wins on the nickel oxidation potential under leave-one-out
  (+0.0299 V [+0.0144, +0.0459]) and not under random folds (+0.0057 V [-0.0072, +0.0194]); that
  is the only measurement consistent with the through-space argument, on the only cationic series
  available, and it is too design-dependent to carry the item. The apparent win on pi
  (+0.0620 [+0.0238, +0.1084], vector alone against scalar alone) is a difference between two bad
  models of a target that is not electrostatic: both score R2 below 0.2 where the five fields
  reach 0.86.
  *The arrows.* `cofield_arrows` returns the strongest arrows of the co-field gradient with a
  minimum separation. On the nickel oxidation potential they sit 5.6 to 6.6 angstrom from the
  metal, among the substituents where item EC4's scalar co-field also put its weight, and point
  inward towards the metal.
  **Kept and labelled under rule 5**, because it is exact, cheap, a working substitute for the
  electrostatic field, and the only field whose co-field is a direction.
  **Not done:** the compiled kernel loop (`cmfqsar/fastkernel.py`) does not implement the kind, so
  a field set containing it falls back to NumPy and the iron series of EC4 was not measured; the
  cationic porphyrins the item names were not available in machine-readable form (see EC4), so the
  through-space prediction is tested only on 25 nickel complexes; the arrows are returned as
  numbers and the viewer does not draw them; and the measurement uncovered a fault it did not fix
  — one of the 95 Hammett molecules (the selenomethyl substituent) has an electrostatic field that
  is identically zero, because the Gasteiger scheme has no parameters for selenium and EC4's
  repair covers the d-block metals only. A general repair would move the published Hammett tables
  and belongs to its own item.
  **Measured again 14 November 2026.** Item D11 repaired the selenium fault on 5 November, and its
  list of reruns did not include this benchmark, item EC3 or the nonlinearity index, so their
  stored results were still those of the fault. They were rerun together with the repair of the
  SF5 record of the Hammett files. The numbers above are those of the first measurement. The
  program just before item D11 reproduces them exactly and the program at item D11 does not, so
  the cause is certain. The kernel correlation is unchanged, +0.980, now over the 4465 pairs of
  all 95 molecules. Added to the five fields: sigma_m +0.0034 [-0.0048, +0.0137], sigma_p
  +0.0053 [-0.0061, +0.0186]. The verdict of the gate is unchanged. In place of the electrostatic
  field the kernel still ties on both sigma constants and is now behind on pi
  (-0.0167 [-0.0300, -0.0033]). The comparison of the two single-field models on pi has given
  three answers: +0.0620 [+0.0238, +0.1084] with the selenium fault, -0.0086 [-0.0379, +0.0200]
  after item D11, and -0.0545 [-0.1113, -0.0051] after the SF5 repair. Two intervals exclude zero
  with opposite signs, on two models that both fail, which is one more reason not to read that
  comparison. The mean absolute error of the electrostatic field alone on sigma_m went from 0.0977
  to 0.1102 and then to 0.1117.
* **EC6. A slab as the receptor.** `cmfqsar/protein.py` reads a PDB or mmCIF protein by residue;
  an electrode is a POSCAR or CIF slab with periodic images. A reader that builds the fields of
  the top layers as a `MoleculeFields` with the images inside the cutoff (the inorganic field set
  of `cmfqsar/periodic.py` supplies the parameters), the docking of `cmfqsar/docking.py`
  constrained to the surface (height, tilt, rotation about the normal, in-plane translation),
  and the complementarity scores with the surface in place of the pocket, residue profiles
  becoming surface-site profiles. The Fe(110) poses are the reference poses no protein set has:
  gate, the constrained docking recovers the UMA-relaxed poses and the complementarity score
  tracks `E_ads_kJmol` across the set. Shares the slab reader with M1 and the site resolution
  with M5; M7 is the same item for a pore.
  **Done 5 November 2026. The machinery works and the gate is not passed on either half: docking
  against the slab does not place the molecules, and the score that tracks the energy needs the
  pose it was supposed to find.**
  *Built:* `cmfqsar/slab.py` -- `bcc110_slab` and `read_slab`, `slab_receptor` (the top layers
  with their periodic images as a `MoleculeFields`, so the pocket machinery applies unchanged),
  `image_charge_energy`, `surface_transform` and `dock_on_surface` (height, tilt, rotation about
  the normal, translation in the plane, with the tilt bounded and the face a choice),
  `surface_sites` and `site_profile` (top, bridge and hollow sites from a Delaunay triangulation
  of the top layer, so any surface is covered), `surface_score`; `tests/test_slab.py` (18 tests),
  `benchmarks/run_slab.py` with `benchmarks/results/slab/table.md`, and the manual section *A
  metal surface as the receptor*.
  *What a clean metal offers, measured.* Four of the five physicochemical fields are identically
  zero on a one-element slab and not for want of parameters: no electronegativity differences, so
  every charge model gives zero, and the hydrophobic and hydrogen-bond increments are fitted to
  organic fragments (item EC4 made that explicit). All four complementary pairs therefore vanish
  and a complementarity score against a clean metal is a shape score. The image charge is what a
  metal has instead, in closed form, and two measured facts bound its use: it is invariant to
  translation in the plane and to rotation about the normal (4e-17 and 1e-17 eV on a real
  molecule), so it can set a height and a tilt and never a position; and it is -0.033 eV for
  benzimidazole at its relaxed pose against adsorption energies spanning 200 kJ/mol, so it is the
  right physics for physisorption of a polar molecule and two orders of magnitude too small for
  chemisorption on iron.
  *The pose half fails.* Median in-plane error against the relaxed pose, benzimidazole and
  quinoline: EC2's flat rule pose 2.46 and 3.45 angstrom; that pose docked against the slab 2.50
  and 3.66; docked with both faces tried 2.37 and 3.23 (the share within 1 angstrom goes from 0 %
  to 7 % and from 3 % to 5 %); docked with the image term on 2.45 and 3.78; from a conformer of
  the SMILES, docked, 2.74 and 3.73. Shape complementarity with the slab decides neither the face
  nor the in-plane placement, which is EC2's finding reached from the other side.
  *The energy half passes only when it is given the answer.* Leave-one-out q2 of a linear regression on
  the burial at the relaxed pose: +0.638 and +0.624, against EC2's controls of +0.472 and +0.423 (the
  relaxed pose's height) and +0.345 and +0.328 (the chemisorbed flag), with the right sign
  (r = -0.81). Adding the image term gives +0.661 and +0.647. At a pose the program produces
  itself the same score is +0.115 and +0.049. So the burial in the relaxed frame is a *better*
  readout of the relaxation than the height is, which makes EC2's warning worse rather than
  better: a q2 of 0.64 looks like a model and is a measurement of the input.
  *A fourth stage settles it on measured targets.* The Fe(110) target came from the same
  relaxation as the pose, so that half could not separate a score from a readout of its input. The
  corrosion sets have no such circularity: 23 congeneric series, 997 molecules, with a measured
  potency in acid and 830 measured Langmuir adsorption free energies. Six slab terms go in as a
  descriptor block -- burial, the image energy, the height, and the share of the molecule over the
  top, bridge and hollow sites -- read at a pose the program produces itself (embedded from SMILES,
  laid flat by EC2's rule, refined against the slab), with the grids, folds and selection
  convention of `run_corrosion.py`. The agreement of the control is exact: atom-type counts come
  out at +0.189, the value already published for them in
  `benchmarks/results/corrosion/table.md`. Mean q2 over the series, measured potency then
  measured dG_ads: counts +0.189 and +0.126, the five fields in the rule frame +0.279 and +0.201,
  the six slab terms +0.032 and -0.057, the two together +0.190 and +0.080. The slab terms beat
  the no-geometry control in 7 of 23 series and 3 of 18, and add to the five fields in 5 and 1, so
  adding them *lowers* the field model. One 16-molecule series looks like an exception (the slab
  terms alone +0.544, `over_top` at |r| 0.74) and with 23 series tried that is what selection
  produces -- item EC3's lesson applies. Two smaller findings: the measured dG_ads is harder than
  the measured potency for every model including counts, although it is nominally the adsorption
  quantity; and the site profile, which this item had computed and not used, is the term that most
  often carries what little signal there is.
  **Not done:** no surface that offers more than shape was measured -- an oxide or a passivated
  metal, where the electrostatic and hydrogen-bond fields are not zero, and physisorption rather
  than chemisorption, where the image term is the right size, are where this machinery should
  earn its place and neither has a measured series here. That is now the only open question in
  the item: the machinery has been measured against everything the repository holds, computed and
  measured. The slab is also rigid and its own relaxation is not modelled, and M7, the same item
  for a pore, is untouched.
* **EC7. A cation probe.** The probe module (`cmfqsar/probes.py`) carries water, methyl and
  carbonyl probes fitted as Gaussians. A Li⁺, Na⁺ or K⁺ probe, Coulomb plus repulsion with the
  module's own caveat about the wall, makes the field of an ionophore or an electrolyte solvent
  the energy a cation would feel. Measure on a crown-ether or calixarene binding-constant series
  and on Li⁺ solvation energies of carbonate and ether solvents (computable here with ORCA, so
  the set can be made rather than found), against the electrostatic field; selectivity between
  cations is a multi-task problem and the first electrochemical application of E1's task
  descriptors.
  **Done 4 November 2026**, and no set had to be computed: the ether series of Wang, Yang, Harris
  and Gomez-Bombarelli (Chem. Commun. 56 (2020) 8920) is public, holds 1,085 saturated acyclic
  ethers with the binding energy of Li(+), Na(+) and Mg(2+) at wB97X-D3/def2-TZVP, and carries the
  relaxed geometry of 1,050 lithium complexes, which a flexible glyme needs, since a conformer
  from a generator is not the conformer the number belongs to. `examples/make_ether_examples.py
  --fetch` prepares it (`examples/ether/`, status *unclear*: the distributor states no licence, so
  the hashes are checked and `upstream/` is not redistributed) and `benchmarks/run_ether.py`
  measures it in three stages.

  Four probes were added to `cmfqsar/probes.py`: `lithium`, `sodium`, `potassium`, `magnesium`.
  The lithium radius, 0.49 angstrom, is measured rather than assumed: it is the one that puts the
  probe's contact with an oxygen at 2.01 angstrom, which is where the oxygens of those 1,050
  complexes sit (2.007 +/- 0.113 angstrom, 4.16 +/- 0.97 of them within 2.6 angstrom). The others
  follow Shannon's six-coordinate radii. **What separates them is one quantity.** An ion carries
  no hydrogen bond and its dispersion well is two per cent of its electrostatic term, so a +1 ion
  probe is the molecule's electrostatic potential sampled at that ion's contact distance, and the
  three +1 probes differ in the distance alone; the +2 probe multiplies the field by two, which a
  self-overlap-normalised kernel cannot see, so the magnesium probe is the lithium probe at a
  shorter distance. A test holds each of these statements.

  **A fault found and repaired on the way.** A probe field keeps its weights per Gaussian term and
  not per atom, so its atom weight column is zero; the alignment-free kernel of
  `cmfqsar/invariant.py` read that column and returned a kernel of zeros, which states that every
  molecule is alike, and nothing refused it. `expanded_weights` now spreads a probe field over its
  terms as one channel each, which is exact, `feature_matrix` needs the field set whenever a probe
  field is present and refuses without it, and `CMFModel` passes it, so `--kernel autocorrelation
  --probes lithium` works from the command line and the GUI.

  **Where the ion sits: the gate no regression is needed for.** A probe field is a map of an
  energy, so its deepest point is a prediction of the ion's position. Over the 1,050 complexes it
  lies 0.36 +/- 0.55 angstrom from the lithium the relaxation placed and within 1.0 angstrom in
  97 per cent of them, against 0.65 +/- 0.74 angstrom (86 per cent) for the centroid of the
  oxygens and 0.67 +/- 0.80 (82 per cent) for the centroid of the heavy atoms.

  **The binding energy: the gate is passed.** Nested cross-validation, five outer folds, the ridge
  and the field width chosen inside each fold, no frame anywhere. Mean absolute error in eV for
  Li(+), Na(+) and Mg(2+): predicting the mean of the set 0.454, 0.449, 1.235; the oxygen count
  with the carbon-to-oxygen ratio and the heavy-atom count 0.296, 0.279, 0.505; the same with the
  molecule's HOMO energy 0.254, 0.246, 0.444; the electrostatic field alone 0.209, 0.248, 0.557;
  the five fields 0.124, 0.181, 0.266; the matching ion probe alone 0.140, 0.193, 0.321; the five
  fields and the probe 0.117, 0.171, 0.254 (R2 +0.910, +0.706, +0.856). Paired over the same
  molecules, the ion probe beats the electrostatic field alone -- the comparison this item names --
  by 0.069 eV [0.060, 0.078] on lithium, 0.055 [0.046, 0.063] on sodium and 0.236 [0.210, 0.263]
  on magnesium, and the five fields beat the counts by 0.172 eV [0.152, 0.191] on lithium. The
  probe alone is a little behind the five fields (+0.015 eV [+0.009, +0.022]). With one oxygen
  count held out at a time the fields and the probe give 0.129, 0.204, 0.279 against 0.284, 0.291,
  0.571 for the counts. This is the first measurement of the battery and electrochemistry series
  in which the arrangement of the atoms beats what the composition already says.

  **The selectivity: measured, small, and explained.** The lithium-minus-sodium difference over
  the 980 molecules that carry both has a spread of 0.364 eV and a correlation of -0.049 with the
  oxygen count, so the formula says nothing about it (q2 +0.006). Predicting its mean costs
  0.190 eV; the five fields and the probe reach 0.171 (q2 +0.218) and the two ion probes 0.176.
  The field models are ahead of the counts by 0.012 eV [0.003, 0.022], a real and small
  difference. Adding the sodium probe to the lithium probe changes nothing (+0.001 eV
  [-0.000, +0.003]), which is what the probe definitions above predict, and is the measured form
  of the statement that selectivity needs polarisation.

  **The three ions as three endpoints (item E1 applied to ions).** 3,010 measurements over 1,048
  molecules on one kernel: independent endpoints cost 0.204 eV, one shared correlation of 0.5
  gives 0.198, and a covariance taken from the ion's radius, charge and polarisability 0.188, with
  q2 +0.893, +0.698, +0.852. The covariance relates lithium to magnesium (0.46) more closely than
  to sodium (0.27), so what decides which endpoint helps another is the size of the ion (Li+ 0.76,
  Mg2+ 0.72, Na+ 1.02 angstrom) and not its charge. **An ion that was never measured cannot be
  predicted on this set**: magnesium is refused by construction, because the mean of an endpoint
  is a linear function of the charge and two monovalent ions do not determine it at +2, and
  lithium and sodium give 1.484 and 0.539 eV against their own means of 0.454 and 0.449. They beat
  every reference available without the ion (the mean of the measured ions is 3.5 and 4.7 eV away)
  and the part that fails is the mean: lithium's is -3.84 eV and the model places it at -2.36.
  Three endpoints carry one descriptor column, which is a limit of the set.

  **Not done:** the potassium probe has no data here, so it is defined and unmeasured; the
  crown-ether and calixarene log K series this item also names needs the Izatt tabulations, for
  which no machine-readable open copy was found on 4 November 2026 (the NIST stability-constant
  database is licensed), so that half of the item stays with SC5 (which entered the crown ether
  and cryptand constants by hand and measured the probe there), which needs the same data and
  the cavity frame; and the targets here are gas-phase one-to-one complexes, not solvation free
  energies.
  **The oxygens at the ion as a reference, added 15 November 2026,** while the fifteenth tutorial was written.
  The counts above are read off the formula. A stronger reference reads the complex: the number of
  oxygens within 2.5 Å of the ion (the gap between the first shell, at 1.8 to 2.4 Å, and the rest),
  their mean distance, and the sum of 1/d over the oxygens within 3.5 Å, beside the three counts
  (`run_ether.py --stage contacts`, 14 minutes). They are read at the relaxed ion, which no field
  model sees, and at the deepest point of the lithium probe field, which uses the molecule alone; the
  number of contacts agrees at the two places for 89 % of the molecules. Each is fitted with a linear
  kernel and with a Gaussian kernel whose width is chosen inside each fold. The contacts beat the
  counts: on lithium with random folds the Gaussian contact model gives 0.177 eV against 0.296 for the
  counts (0.240 for the counts with a Gaussian kernel). They do not reach the fields. The closest
  contact model is behind the fields by 0.043 to 0.126 eV over the three ions and both fold designs,
  and every interval excludes zero (lithium, random folds: +0.052 [+0.042, +0.062]). So the fields
  read more than how many oxygens touch the ion and how far they are. With one oxygen count held out,
  a Gaussian kernel on these few columns extrapolates badly (the counts give 0.433 eV with it against
  0.284 with the linear kernel), so there the linear contact model is the fair reference: 0.206 eV
  against 0.186 for the fields on lithium, +0.076 [+0.063, +0.087] paired.

**Large (a month or more each)**

* **EC8. Clusters cut from periodic sites.** A single-atom or metal–nitrogen–carbon site is a
  molecular active site inside a solid. A cut-and-terminate step from a periodic cell to a finite
  cluster with atom types the field builder accepts, then the EC4 path, gives adsorbate binding
  free energies (H, OH, CO: the volcano-plot descriptors) as a cheap surrogate inside a family of
  sites, with the GP variance to choose the next DFT calculation as E2 does for molecules. Gate:
  on a public single-atom-catalyst set, beat the periodic autocorrelation kernel and M5's
  site-resolved model on the same cells. Waits for M5, which decides whether the site resolution
  of the periodic kernel already does the job.
  **Pilot measured 1 November 2026, without the cut-and-terminate step and without M5**
  (`benchmarks/run_sac.py`, `benchmarks/results/sac/table.md`, `examples/sac/README.md`): the
  environment of the metal cut from the periodic sheet by the hop machinery of BT7, in the frame
  the shared 8x8 template gives for free, on the 140 M@C(4-x)Nx catalysts of He, Wang and Ouyang
  (Chem. Mater. 2023) with their H, O, OH and OOH binding energies. The source data have a fault
  the pilot found and works around: the bare sheets of eight metals were relaxed with DFT+U while
  every adsorbed state was relaxed without it, so 40 catalysts carried no binding energy until
  their sheets were recomputed with plain PBE (a VASP queue in WSL, about 45 minutes per sheet;
  finished 5 November for 35 of the 40, tungsten's five excluded because its pseudopotential is
  not on this machine); 15 OOH states dissociated and Os@C4's sheet is 7 eV off. On the 98
  catalysts the pilot had, with
  gas references computed at the set's settings and three fold designs (random, one metal held
  out, one motif held out), the overlap kernel of the site with electrostatic, steric,
  electronegativity, d-count, valence, ionisation and radius fields gives mean q² +0.84, +0.74
  and +0.82 over the four endpoints; OH and OOH are predicted to 0.4 eV (q² 0.93), O to 0.7 eV,
  H to 0.7 eV (q² 0.58, the hard endpoint). **The gate is not passed**: the periodic
  autocorrelation of the whole cell gives +0.84, +0.78, +0.83 and the tabulated metal properties
  with the nitrogen count +0.82, +0.81, +0.82, every difference inside the bootstrap interval
  except for O on unseen metals, where the site kernel is worse by 0.17 to 0.19; the invariant
  local kernel of the same environment matches the frame kernel everywhere, so the frame adds
  nothing to the prediction. The indicator fields of the metal collapse on unseen metals (q²
  +0.26), as a one-hot does. Sharing the four endpoints in one multi-task fit gains nothing
  (the chosen task correlation is zero). What the pilot delivers is what the references cannot:
  the bifunctional difference dE_H - dE_OH is predicted with q² +0.82 (0.55 eV on an sd of
  1.30), the ORR overpotential derived from the out-of-fold energies ranks the sites with a
  rank correlation of +0.90 (+0.79 on unseen metals) and recovers 7 of the 10 best bifunctional
  sites, and the difference co-field says where the two reactions part: the charge at the metal
  (+0.39 eV per unit of the electrostatic field there: an electropositive metal binds OH and OOH
  more and H about the same) and at its four neighbours (+0.11: nitrogen in the first shell
  weakens OH binding more than H binding), while the size of the metal weakens all three alike.
  The GP interval covers 84 to 93 % at the nominal 95 % and its width ranks the errors weakly
  (rank correlation +0.06 to +0.34 on unseen metals), so the variance is not yet the acquisition
  rule E2 would need.
  **Rerun on the full set, 5 November 2026** (133 catalysts with targets, the same command):
  the site overlap kernel gives mean q² +0.76 / +0.68 / +0.71 over the four endpoints on the
  random / metal-out / motif-out designs, against +0.80 / +0.74 / +0.74 for the periodic
  autocorrelation, +0.75 / +0.74 / +0.76 for the metal properties with the nitrogen count and
  +0.79 / +0.74 / +0.74 for the invariant kernel of the same environment; on O in every design
  and on OH with a motif held out the site kernel is worse by 0.04 to 0.17 with the interval
  clear of zero, every other difference is inside its interval. The gate stays failed. Two
  things the full set changed. (1) The random folds alone now choose the indicator field set by
  a margin inside the interval (+0.79 against +0.76), and that set collapses on an unseen metal
  (q² +0.30), so the field set the deliverables read from is chosen by the mean over the three
  designs (`run_sac.py`, the extended set wins at +0.72 against +0.64 and +0.61); choosing on
  one design and reporting on another is the selection trap of M10 in a new form. (2) The
  co-field reading is a property of the kernel's smoothness: at the pilot's kernel (envelope
  0.2, attenuation 0.5, raw, ridge 0.1) the difference co-field of the electrostatic field at
  the metal is +0.23 eV per unit on the 133 and +0.16 on the pilot's 98, the same reading; at
  the sharper kernel the full set chooses by accuracy (attenuation 2, cosine, ridge 0.001) the
  weights are ten times larger and change sign between the two subsets. The two-reaction
  reading holds: dE_H - dE_OH at q² +0.81 (0.53 eV on an sd of 1.22), the ORR overpotential
  ranked at +0.88 (+0.79 on unseen metals), 4 to 6 of the ten best bifunctional sites recovered
  (the DFT top ten is now led by Co@N4, Co@CN3 and Co@C2N2, which the recompute brought in). The
  GP interval covers 86 to 96 % and its width does not rank the errors. Next, in order: the
  co-field drawn at a kernel whose smoothness is fixed rather than chosen by accuracy; a frame
  averaged over the point symmetry of the site (the D2h of the divacancy), which is the M14
  device and is what the frame kernel lacks against the invariant one; the EC4 metal types so
  that the same measurement runs on the molecular macrocycles.
  **Done 17 November 2026, gate not passed.** The three steps above and the item's own
  cut-and-terminate route, measured by `benchmarks/run_sac_clusters.py` on the same 133
  catalysts and fold designs. *The capped cluster:* `cmfqsar/clusters.py` cuts the atoms within
  3, 4 or 5 bonds of the metal (25, 45, 57 atoms), prunes atoms hanging by one bond, caps every
  cut bond with hydrogen along it, bonds the metal to its first shell only (a covalent radius
  rule let La reach the second shell and grow its cluster), and builds the complex by EC4's
  `build_complex`. The ligand closes its shell only at minus its number of carbon donors, so
  the metal's formal charge is +4 on M@C4 and 0 on M@N4 whatever the metal; asking for -2 was
  silently replaced by that charge, which is why the module now reports the charge used rather
  than fixing one. Mean q2 random / metal-out / motif-out: capped cluster overlap +0.59 / +0.57
  / -1.62, invariant +0.55 / +0.47 / +0.17, overlap with the metal properties +0.78 / +0.74 /
  +0.69, against the whole cell +0.80 / +0.74 / +0.74, M5's site profile +0.80 / +0.71 / +0.76
  and the metal properties +0.75 / +0.74 / +0.76; the combination is worse than every reference
  by 0.04 to 0.09 on O and OH with a motif held out. *The co-field at a fixed smoothness:* the
  electrostatic co-field of dE_H - dE_OH at the metal keeps its sign in 100 of 100 random halves
  at the pilot's smooth kernel (+0.226 on all, 5 to 95 % +0.071 to +0.238) and in 50 of 100 at
  the kernel accuracy chose. *The frame averaged over D2h:* no change on random folds or new
  metals; with a motif held out the site overlap kernel goes from +0.68 to +0.76 (O +0.25,
  OH +0.08, intervals clear of zero), level with the site profile. *The molecular macrocycles:*
  measured by EC11 on cobalt and iron porphyrins, where no field kernel beat a Hammett
  regression. What EC8 leaves: the site is too symmetric and too metal-dominated for a frame or
  a cluster to add to the metal's own properties; a co-field of it is read at a smooth kernel.
* **EC9. Potential-dependent targets.** A catalyst is a curve, turnover frequency against
  overpotential, not a number. The descriptor block already admits the applied potential as a
  condition, which covers a fixed set of overpotentials; a product kernel over catalysts and
  over potential, fitted on the whole catalytic Tafel plot, is the model of the curve. Exploratory
  in the sense of the reactions bullet of H: no commitment until EC4 has shown that the catalyst
  kernel carries signal at one potential.
* **EC10. The application.** None of this is visible in the GUI: no slab behind the molecules
  (the protein viewer is the model), no vector co-field, no surface frame. It belongs to G and
  waits for EC2, EC5 and EC6, which decide what there is to draw.
  **Done 6 November 2026**, on the window and the viewer item M13 built. Three pieces, each in
  the main window rather than in a window of its own, because an adsorbate *is* a molecule and
  the molecular view is the right place for it.
  (i) *The slab behind the molecules.* `cmfqsar/gui/surface_view.py` reads a slab from a file or
  builds a bcc(110) one with the defaults of the Fe(110) reference poses (*File -> Load a surface
  slab* and *Build a bcc(110) surface slab*), and draws the top layers repeated over the surface
  lattice and cut to the molecules **in the plane** -- not in space, so the surface stays a
  surface under a molecule that sits high above it. The expansion is
  `slab.slab_images`, factored out of `slab_receptor`, so the picture is the atoms the
  complementarity receptor is made of and not a lookalike: 100 % of the drawn atoms are its own.
  The top, bridge and hollow sites of `slab.surface_sites` are drawn too, translated to the
  molecules over the surface lattice.
  (ii) *The surface frame.* `Viewer3D.add_frame` draws the three axes at the origin in the
  colours a cell's lattice vectors carry, and `planealign.pose_geometry` gives the two numbers
  the surface kernel sees -- the height of the lowest heavy atom and the tilt of the molecule's
  own plane -- for the legend under the view and for the *Surface poses* tab, which
  *Tools -> Pose the molecules in the surface frame* fills by running `plane_align_dataset`. A
  molecule with no plane is told apart rather than given a meaningless angle.
  (iii) *The vector co-field.* The electric-field kind of EC5 is now a field in the Model panel
  (unticked by default, because its value is a question per series), and `Viewer3D.add_arrows`
  draws its co-field as arrows from `cofields.cofield_arrows`, scaled so the longest is 2.5 A on
  screen with the legend stating what that length is in activity units per unit of the field per
  angstrom. Ticking the box on a scalar field draws nothing and says why.
  **Measured** (`benchmarks/run_surface_view.py`,
  `benchmarks/results/surface_view/table.md`; the window is driven without a screen):
  a 6 A patch of the Fe(110) slab is 93 surface atoms and a 24 A patch 845, chosen in 1 ms
  either way, the whole view drawn in 3 to 14 ms. The height the panel states agrees with the
  `height_A` column the relaxation wrote -- which the window never reads -- to **0.005 A** on all
  138 molecules of the two nodes, which is the one check of the frame that does not rest on the
  program's own arithmetic. The same stage measured what the relaxed poses are: heights 1.23 to
  4.83 A, median tilt 18 and 27 degrees on the two nodes, and only 29 % and 14 % of the molecules
  flat at all, so a molecule relaxed on iron is **not** lying flat and the flat rule pose differs
  from the relaxed tilt by that median. Sixteen arrows on a 0.5 A grid of 21,600 points take
  0.7 s; the longest arrow is the largest gradient the grid holds at every spacing tried, and the
  weakest drawn is 40 to 50 % of the longest, which the gradient exceeds in 1.5 to 2.2 % of the
  volume. One finding worth recording: refining the grid from 0.7 to 0.35 A turns the arrows by
  **about 16 degrees** on average, because an arrow is taken at the grid point nearest a peak and
  a finer grid has a nearer one, so an arrow states a direction to roughly fifteen degrees and not
  better -- enough for which way the field should point, not enough to measure an angle off the
  picture. (*Measured again 14 November 2026* on the repaired Hammett files: the weakest arrow
  drawn is 42 to 43 % of the longest, the gradient exceeds it in 1.9 to 2.0 % of the volume, and
  the refinement turns the arrows by about 13 degrees.)
  **Not done:** no docking from the window (the constrained pose search stays in `slab.py` and its
  benchmark), one slab at a time, and the slab is not part of a project file.

**Order.** EC2 was first and is done: it gives the surface frame and the co-field in it, and
it found that the relaxed frames carry the relaxation's outcome, which changes what the Fe(110)
numbers mean. ~~EC1~~ **done 5 November 2026: the quantum stage now has the oxidation state, the
spin state and the solvent, and the spin field it was built for gains nothing on a phenazine
series, because the added electron goes to the same place in every member.** ~~EC4~~ **done
5 November 2026: coordination complexes load with dative metal–ligand bonds, the metals have
parameters, the electrostatic field of a complex is no longer identically zero, and the gate is
passed — on 25 congeneric nickel complexes the five fields beat the population analysis of the
calculation that produced the target. The catalyst series the item named are not in
machine-readable form, so EC8 and EC9 still have no measured catalytic property to aim
at, even though a complex now loads.** ~~EC3~~ **done 5 November 2026: the field and its gradient
at anchored points of a shared frame are readable, exactly, from the Gaussian field or as a true
point-charge potential, and reading a few places loses to reading everywhere on every target
measured; its lasting result is that a best-of-N column correlation is not the fair diagnostic
that a whole-kernel correlation is.** ~~EC5~~ **done 5 November 2026: the vector kernel is exact
and is a near-copy of the scalar one (the two cosine kernels correlate +0.980), so it changes
nothing where it is added and costs accuracy on the one series where it does anything; kept under
rule 5 as a substitute for the electrostatic field and for its arrow co-field.** ~~EC6~~ **done
5 November 2026 after M1: a slab is a receptor the pocket machinery takes unchanged, and on the
Fe(110) sets the gate fails on both halves -- docking against the slab does not place the
molecules, and the burial score that beats EC2's height control does so only at the relaxed pose
it was supposed to find.** ~~EC7~~ **done
4 November 2026, and its gate is passed**, EC8 after M5, EC9 and EC10 last. The EC2 result said
what EC6 had to do differently: a slab as the receptor has to decide the face and the tilt by
complementarity, since no rule and no reference does. EC6 measured that complementarity does not
decide them either.

### Battery science: the extensions the cell and the solvation shell ask for (25 October 2026)

Battery science is the one application area where the repository already holds a piece of the
work rather than a plan: the periodic autocorrelation kernel (`cmfqsar/periodic.py`, measured on
Matbench phonons) is a model of a crystal, and the vacancy energies of the
Li₃PO₄/Li₃BP₂O₈/LiBO₂ interface are the stated target of M4. A cell has three phases and CMF
meets each differently. In the liquid electrolyte the partner is Li⁺ and the electrode, and the
right molecule is the cation with its first solvation shell. In organic electrodes and redox-flow
actives the molecule is a congeneric series with a shared frame, and the program already models
its redox potential with Fukui and charge fields and its trade-offs with the two-task kernel. In
the solid, the cell is the molecule, and transport is a property of the path between two sites
rather than of either site. Most of what batteries ask for falls under items that exist: EC7 (Li⁺ as a
probe), EC1 (charge and spin state), E1 (potential, solubility and stability on one kernel), M4
and M5 (the co-field in the cell and the site resolution), M3 (Bader charges as fields), M1
(polymer electrolytes as 1D-periodic chains), EC2 and EC6 (electrolyte molecules on lithium and
on cathode surfaces), and D4 (ensembles whose members have their own atoms), on which every
solvation-shell idea below depends. The items here are what none of those covers, ordered by the
code each needs. Rule 1 holds with the periodic autocorrelation kernel as the reference for every
property of a cell and the five-field model on the complex as the reference for every property of a
shell. Two limits stand over the whole section and cannot be removed by a good q²: transport
properties (conductivity, transference, diffusion) are collective, so CMF models them only as a
surrogate on bulk values that a simulation or a measurement supplies; and the electrochemical
window as measured is kinetic, set by passivation, so models of stability are trained on measured
values and a computed oxidation potential is a descriptor, not a target.

**Small (days each)**

* **BT1. Fractional compositions in the crystal charge model.** `crystal_charges` in
  `cmfqsar/periodic.py` takes pymatgen's first oxidation-state guess on the reduced composition,
  which fails for a partially delithiated cathode (Li₀.₅CoO₂ has no integer assignment). A
  fallback that spreads the charge over the mixed-valence species, and Bader charges taken in
  preference once M3 is done, are needed before any cathode series builds. Test: the charges of
  Li_xCoO₂ for x in {1, 0.75, 0.5} sum to zero and vary monotonically on Co.
  **Done 3 November 2026.** Two faults, one of them silent. `oxidation_states` now checks that
  pymatgen's guess leaves the cell neutral and drops it when it does not: for Li(0.5)FePO4 the
  guess was Fe(II), which leaves half a charge over, and the field was built from it without a
  word. And when no assignment in whole oxidation states exists, the remainder is spread over the
  redox-active metal: `_mixed_valence_balance` holds every other element at one of its common
  states and divides what is left by the amount of the last one, so Li(0.5)CoO2 is Co(+3.5) and
  Li(0.5)FePO4 is Fe(+2.5), where before the first gave nothing and the electronegativity proxy
  took over. Only a transition metal, a post-transition metal, a lanthanide or an actinide may
  carry the mixed valence; otherwise the arithmetic is happy to make the oxygen of Li(0.5)CoO2
  O(-1.75) or the chlorine of a half-occupied LiCl2 rock salt Cl(-0.5), both of which balance and
  neither of which is chemistry. A cell with no such element is refused as before. The charge
  model `"dft"` is new beside `"oxidation"`, `"electronegativity"` and `"file"`: it reads
  `bader_charges` first, then the other per-atom arrays, and falls back to the formal states, so a
  series of computed cells uses what the calculation gave (item M3) without naming a file, and no
  existing benchmark changes because the default is untouched. The test the item asked for is in
  `tests/test_battery.py`: Li_xCoO2 for x = 1, 0.75 and 0.5 is neutral to a millionth of a charge
  and its cobalt goes +3.0, +3.25, +3.5.
* **BT2. Battery descriptors.** The descriptor block has no computed sources for crystals. The
  theoretical capacity from the formula, the Li content, the volume per formula unit and the
  density as per-structure descriptors; the coordination number and the mean Li–O distance as
  per-complex descriptors for the shells of BT4. Simple once the computed-descriptor registry of
  `cmfqsar/descriptors.py` accepts an ASE `Atoms` as well as an RDKit molecule.
  **Done 3 November 2026.** `descriptors.CRYSTAL` holds eight names under the same `calc:` prefix
  -- `capacity`, `ion_count`, `ion_fraction`, `volume_per_formula`, `volume_per_atom`, `density`,
  `ion_coordination` and `ion_oxygen_distance` -- and `compute` sends an ASE `Atoms` to them
  instead of to RDKit, so one registry serves a molecule and a cell. The working ion is lithium
  unless the name says otherwise: `calc:capacity@Na`. `ion_count` is per *host* formula unit,
  which is the x of Li_xHost and not the formula unit of the cell, so Li2Co4O8 reads 0.5. The two
  shell descriptors use the periodic neighbour list with a cutoff of one and a half times the sum
  of the covalent radii, so a shell across the cell boundary counts and nothing of the second
  shell comes in. `read_values` reads any name that is not a `calc:` one from `atoms.info`, where
  a loader leaves the numbers that came with the structure, and `crystal_fields` fills the
  descriptor row of a cell, so the descriptor block of the kernel works for a crystal as it does
  for a molecule. Checked against the textbook capacities: lithium metal 3862 mAh/g, LiCoO2
  274 mAh/g.
* **BT3. A battery data loader.** `read_structures` reads files through ASE and
  `structures_from_matbench` reads one table. Electrode data from the Materials Project battery
  explorer come as charged and discharged structure pairs with the average voltage, the volume
  change and the stability per pair, and the OPTIMADE route works from this machine without a key. A loader that fetches the pairs,
  keeps both frames and writes them in the form `crystal_table` takes gives the periodic kernel a
  battery benchmark of thousands of entries, which no molecular series has. Measure the
  autocorrelation kernel on the average voltage against a composition baseline, by chemistry
  (oxides, phosphates, sulfides) as the Sutherland sets are measured by size.
  **Done 3 November 2026, and the gate it sets itself is not met: the composition decides the
  voltage.** `cmfqsar/battery.py` and `benchmarks/run_battery.py` (three stages: `fetch`, `check`,
  `voltage`), with 303 pairs measured and 34 tests in
  `tests/test_battery.py`.

  **The data, without an account.** The item assumed the OPTIMADE route would serve the battery
  explorer's pairs. It does not: OPTIMADE serves structures, and the insertion-electrode documents
  need a free API key, which this machine has none of. The way round it is better than the
  original plan. OPTIMADE does serve the **formation energy** of every structure, and a formation
  energy carries the elemental reference, so elemental lithium cancels in the voltage and
  V = -[E_f(Li_yHost) - E_f(Li_xHost)] / (y - x) per host formula unit. One query per chemical
  system (the ternary lithium-metal-oxygen systems, and the phosphates, sulfides, fluorides and
  silicates of the eleven redox metals: 73 systems, 19,412 structures, 58 MB of cache, four
  minutes), the phases within 0.03 eV per atom of the hull kept, every cell reduced to
  its host framework and its lithium content per host formula unit, neighbouring steps paired.
  `insertion_electrodes` fetches the official documents when a key is given, so the official pairs
  are one environment variable away.

  **Checked before it was used.** Over the first insertion the four textbook cathodes come out
  0.39 V low on average and low every time: LiCoO2
  3.77 against 4.10, LiFePO4
  3.33 against 3.45, LiMn2O4
  3.23 against 4.00, LiNiO2
  3.47 against 3.80. The energies carry none of
  the corrections a battery database applies, and the average here runs over the intermediate
  phases of the ladder. The hull window was chosen on that table: the agreement is
  0.39 V at 0.01, 0.02 and 0.03 eV per atom while the set grows
  from 83 to 303 pairs, and 0.57 V
  at 0.08.

  **The measurement.** 303 pairs over 157 frameworks, five folds that keep a framework
  together (two steps of one ladder share most of their structure), the ridge and the width chosen
  inside the training part. Mean absolute error over the folds: the mean of the set
  1.203 V, composition 0.569 +/- 0.115 V,
  fields 0.650 +/- 0.146 V, the two together
0.582 +/- 0.117 V. **The composition decides this property and the arrangement adds nothing.** The
  field kernel is 0.081 V worse than the composition baseline and the two together 0.013 V worse,
  both inside the fold-to-fold spread of 0.146 V, which under rule 4 is not a result. That is the
  answer the data support for an average voltage: it is a thermodynamic quantity of a composition,
  and the geometry enters only through which phase that composition takes. The item is kept under
  rule 5 because it is the loader and the baseline every other battery item needs, and because a
  negative result measured against a baseline is worth more than an unmeasured kernel.

  **Not done:** no topotactic test of a pair (the frameworks are matched by composition, not by
  structure), no official insertion-electrode documents (they need the key), no volume change or
  stability as a second target although the loader carries both, and no cathode series of its own
  -- the set is public phases, not the materials a group is working on.

**Medium (one to two weeks each)**

* **BT4. A solvation-complex builder.** Li⁺ with its first shell is the molecule for every
  electrolyte property, and nothing builds one. A module that places one to four solvent
  molecules, optionally an anion for a contact ion pair, around a cation, optimises the complex
  (GFN2-xTB through `tblite` once D3 is done, ORCA otherwise, cached as the quantum stage caches),
  and aligns every complex on the cation with the coordination polyhedron fixing the orientation,
  so that the frame needs no extra work, as with the metal centre in EC4. RDKit holds disconnected
  fragments and the field builder needs no change. Targets: Li⁺ binding energy, desolvation energy
  and coordination number on a carbonate, ether and fluorinated-ether series computed here, and
  measured low-temperature or rate data where a series has them. Gate: the model on the complex
  beats the five-field model on the free solvent, which is the test of whether the shell carries
  what the solvent alone does not; the co-field names the donor oxygens.
  **Done 4 November 2026. The gate is met by a small margin, the co-field reading passes, and the
  frame the item expected to pay does not.** `cmfqsar/solvation.py` with 27 tests in
  `tests/test_solvation.py`, measured by `benchmarks/run_solvation.py` in three stages.

  **What was built.** `place_shell` puts one to six molecules, and optionally an anion for a
  contact ion pair, on the polyhedron of that coordination number: each molecule turned so that
  its donor's lone pair points at the ion, the donor set at the coordination distance (2.01 A for
  Li and oxygen, the distance measured on the complexes of item EC7), each molecule spun about its
  own ion-donor axis to the angle that leaves the most room. `wrap_ion` is the intramolecular case
  of a glyme. The optimiser is GFN2-xTB through `cmfqsar.xtb`, which already cached by molecule,
  charge, method and starting geometry, so nothing new was needed there and a complex of fifty
  atoms takes under a second. `cation_frame` is the frame the item promised: the origin on the
  ion, the axes along the principal axes of the donor set, the four proper sign choices decided by
  the donors' third moments, and the rotation that a regular polyhedron leaves free settled by the
  heavy atoms of the whole complex; `frame_quality` reports the moment ratios, so a caller can see
  when the frame is not fixed (0.3 per cent of the reference complexes).

  **The builder against a published relaxation**, on 150 of the 1,050 DFT-relaxed Li(+)-ether
  complexes of `examples/ether/`, three xTB runs per molecule and five starting conformers for the
  builder's own complex: oxygens reaching the ion 4.24 +/- 0.87 in the published relaxation,
  4.38 when xTB re-optimises that geometry, 3.81 +/- 0.84 for the builder; mean Li-O distance
  1.995 +/- 0.068 A against 1.926 +/- 0.088; binding energy correlation with the published values
  +0.907 for xTB on the published geometry (mean error -1.323 eV) and +0.555 for the builder's own
  complex (-0.919 eV). Two separate statements: **GFN2-xTB overbinds a lithium ion to an ether by
  about 1.3 eV and still ranks the complexes well**, so it is a ranking method here and not an
  absolute one; and **the builder loses the longer chains**, for a measured reason -- the five
  starting conformers of one molecule spread 1.52 +/- 0.71 eV, so the start decides the answer and
  five are not enough for a chain with five oxygens. What is missing is a conformational search,
  not a better placing rule.

  **The gate.** 1,048 complexes with a published binding energy, five outer folds, the ridge and
  the field width chosen inside each fold; predicting the mean costs 0.454 eV. Mean absolute error
  in eV: the solvent alone through the alignment-free kernel (the model of item EC7) 0.124
  +/- 0.016, the complex through the same kernel 0.114 +/- 0.013, the complex through the overlap
  kernel in the cation frame 0.145 +/- 0.018, and the solvent again in that same frame
  0.143 +/- 0.009. Paired over the same molecules, **putting the ion back gains 0.010 eV
  [0.004, 0.016]**, an interval clear of zero and eight per cent of the error: the gate is met,
  and the margin says that the solvent in the geometry it holds inside the complex already carries
  most of what there is to carry. The fourth model exists to separate the ion from the frame, and
  the separation is clear: **the frame costs 0.018 eV [0.010, 0.027]** against the alignment-free
  kernel, and inside the frame the ion adds nothing (+0.002 eV [-0.003, +0.008]).

  **The co-field reading passes.** A frame is what a co-field needs, and this is what the frame is
  for, since it does not buy accuracy. Fitted on every complex and evaluated on a grid, the
  largest magnitude of the electrostatic co-field lies 1.37 A from the ion and 1.37 A from the
  nearest donor oxygen, and that of the hydrogen-bond acceptor field 1.03 A from the ion: both
  inside the first shell. The hydrogen-bond donor field is the control that costs nothing, since
  an ether cannot fill it, and its largest magnitude lands 12.5 A away in the corner of the box.

  **The series the item names, computed here.** 19 carbonates, ethers and fluorinated ethers with
  one to four molecules around Li(+), 75 complexes, one failure. At one molecule the carbonates
  bind -2.49 +/- 0.12 eV, the ethers -3.01 +/- 1.08 and the fluorinated ethers -2.91 +/- 0.61; the
  ethers' spread is chemistry and not noise, because 12 of the 19 solvents give a complex in which
  the ion touches one oxygen (those 12 agree at -2.36 +/- 0.18 eV) while the other 7 fold and
  donate two or three at once. Two readings worth keeping: fluorination weakens the donor, FEC
  binding 0.29 eV less than EC, and the fluorinated ethers hold the fourth molecule weakly, with a
  desolvation energy of 0.02 to 0.33 eV against 0.92 to 1.35 eV for the carbonates, which is what
  a diluent is chosen to do. Two of the 56 desolvation energies are negative, which means the
  optimiser found no bound complex at that size, and `series.json` names them.

  **Not done:** the conformational search the builder needs; the measured low-temperature or rate
  data the item also names, for which no machine-readable series was looked for here; ORCA as the
  engine (the function refuses any program but xTB with a message that says so); and a target
  other than the binding energy, since the desolvation energies and coordination numbers computed
  here are data and not yet a measurement. Item BT5 is the next one: it asks whether shells sampled
  from a trajectory beat this single optimised complex, and this item is the baseline it needs.
* **BT5. Solvation shells from a bulk trajectory.** D7 reads a ligand trajectory in a pocket. An
  electrolyte simulation is a periodic box with many cations, so a shell extractor that cuts the
  molecules within a cutoff of each Li⁺, unwraps the periodic boundary, and hands the shells to
  the ensemble builder as members with their own atoms (D4) is new code on top of both. The
  ensemble of shells is the only route from a field model to conductivity, transference and
  diffusion, and the fourth-dimension verdict applies: measure once, on a series with simulated
  or measured transport data, against BT4's single optimised complex, and keep the route only if
  the sampled shells beat the optimised one by more than the interval. The block-averaged error of
  the mean field is reported next to the q², as D8 requires.
  **Done 4 November 2026. The gate is met on the activation energy and not on the conductivity,
  and only in the alignment-free kernel.** `cmfqsar/electrolyte.py` and `cmfqsar/shells.py` with
  59 tests in `tests/test_electrolyte.py` and `tests/test_shells.py`, the data recipe in
  `examples/make_electrolyte_shells.py`, measured by `benchmarks/run_shells.py` in four stages.

  **What was built.** Two modules. `cmfqsar/electrolyte.py` builds and runs one bulk box per
  formulation: a `Formulation` is a salt, a set of solvent weight fractions and a molality, and
  from those three `counts` fixes the exact number of molecules, 250 solvents in the proportions
  asked for plus the ion pairs that reproduce the molality, with no density assumed. packmol packs
  the box, the OpenMM topology is then assembled from the same RDKit templates in a fixed species
  order (packmol writes no bond records, so the packed file supplies coordinates only), the
  solvents and the anion are typed with GAFF-2.11 and charged with the OpenFF NAGL graph network,
  the cation takes the Amber ion parameters because GAFF has no lithium, and the run is 150 ps of
  equilibration and 1,000 ps of production under a Monte Carlo barostat with particle-mesh Ewald.
  The net charge is checked against zero before the run starts. `cmfqsar/shells.py` cuts the
  shells: every molecule with a donor atom within 1.3 times the ion-donor coordination distance of
  item BT4 (2.613 A for Li and oxygen), the counter-ion included, since a shell holding the anion
  is a contact ion pair. Both periodic-boundary faults of item D7 are repaired, a molecule split
  across a face by `make_whole` and a shell a box length from its ion by `reimage`, and the
  selection is written to screen every donor atom of the frame at once under the minimum-image
  convention and repair only the residues that pass, because a single electrolyte needs 3,500 to
  31,000 shells and the first version, which repaired every residue first, was too slow to use.
  `cluster_shells` thins the shells to 16 representatives by a fingerprint that does not depend on
  the order the molecules were found in, weighted by the share of sampled shells each represents.

  **Why this needed no new kernel.** A field is a sum of Gaussian functions on atoms and the
  kernel is bilinear, so the weighted mean field of a set of shells is itself a field: its atoms
  are all the shells' atoms, each weight multiplied by its shell's weight. `combine_members` in
  `cmfqsar/fields.py`, written for item D4, already accepted members carrying their own atoms,
  which is what shells are, since two shells need not hold the same molecules. Three things
  follow: the kernel of two mean fields is exactly the weighted mean of the shell-to-shell
  kernels, so a 16-member ensemble costs one kernel evaluation and not 256; the matrix stays
  positive definite; and the model stays linear in the mean field, so the co-field and the Shapley
  decomposition keep their meaning. The weights are populations and never Boltzmann factors, which
  is item D7's rule: an equilibrated trajectory has already sampled the distribution, so weighting
  it again would count the energy twice.

  **The two convergence numbers item D8 asks for.** `convergence` reports them separately, both
  computed exactly from one shell-to-shell overlap matrix with no model fitted: the **block error
  of the mean field**, how far the mean field of a block of frames lies from that of the whole run,
  which falls as the trajectory grows, and the **cost of keeping 16 members**, how far the thinned
  ensemble lies from all the shells, which does not. The first version measured the block error on
  the thinned ensemble and so mixed the two: it rose with more sampling, 0.055 at 40 frames to
  0.145 at 500, because thinning noise is larger than sampling noise and more frames give more
  distinct shapes to discard. A diagnostic that gets worse as the data get better is reporting the
  wrong quantity.

  **What was measured.** `benchmarks/run_shells.py` in four stages (`data`, `gate`, `cofield`,
  `report`) on 62 LiPF6 formulations over 22 solvent compositions, from 0.245 to 2.373 mol/kg,
  with measured conductivities from CALiSol-23 (CC BY 4.0), so that the target is measured and
  only the descriptor is computed. Two targets per formulation, read off a fit of
  log10 k = a + b/T + c/T^2 to that formulation's own measurements: log10 of the conductivity at
  298.15 K and the activation energy there. Every selection rule is in
  `examples/make_electrolyte_shells.py`, the sharpest being that LiBF4 and LiBOB, the larger part
  of that collection, are refused by name because GAFF has no boron. Seven models, two fold
  schemes (random, and grouped so that no solvent composition is in both the training and the test
  set), the ridge and the field width chosen inside each fold, each field kernel mixed in equal
  parts with the kernel on the molality at a fixed weight, with a separate reading at a weight
  chosen inside the fold. The complex and the shells each appear twice, in the overlap kernel in
  the cation frame and in the alignment-free kernel, because the kernel is not part of the item's
  question and item BT4 measured the alignment-free one as the better of the two for its own
  descriptor.

  **The gate is met on the activation energy, in three readings of four, and not on the
  conductivity.** On the activation energy, where predicting the mean costs 3.535 kJ/mol, the
  sampled shells reach 1.612 kJ/mol against the single optimised complex's 1.934 on random folds
  and 1.685 against 2.232 on the grouped folds, both in the alignment-free kernel. Paired, that is
  a gain of 0.323 kJ/mol [-0.082, +0.786] and 0.546 kJ/mol [+0.137, +1.038]: the grouped-fold
  interval is clear of zero and the random-fold one is not, while both variants with the kernel
  weight chosen inside the fold stay clear of it (0.436 [0.057, 0.889] and 0.586 [0.133, 1.163]).
  On the conductivity, where predicting the mean costs 0.146 in log10 mS/cm, there is no gain:
  -0.016 [-0.036, +0.004] and +0.000 [-0.018, +0.019].
  **Revised 5 November 2026 by item D11, which corrected the charges these numbers rest on.**
  Until then 72 % of these shells carried a net charge of +1 in the electrostatic field: the
  phosphorus of the hexafluorophosphate anion is a valence state the Gasteiger scheme has no
  parameters for, so it was set to zero while the lithium kept its +1. Correcting it makes the
  shell model slightly worse on the activation energy (1.456 to 1.612 kJ/mol on random folds) and
  takes the random-fold gain from 0.480 [0.096, 0.960], clear of zero, to 0.323 [-0.082, +0.786],
  which is not; the two fold-chosen-weight variants did not move at all, which says the weight
  search had been absorbing part of the fault. Two further verdicts changed, both against the
  shells: against the free-solvent model on grouped conductivity folds they are now worse by
  0.021 [0.002, 0.039], and against the framed complex on grouped activation-energy folds by
  0.493 [0.099, 0.903]. The co-field reading changed with them, and for the better: the
  electrostatic peak was +3.62 at 0.69 angstrom from the ion, which is on the cation itself, and
  is now -3.51 at 3.03 angstrom from the ion and 0.81 from a donor atom, which is where the
  coordinating atoms are. The difference between the two targets is
  the one `examples/make_electrolyte_shells.py` predicted before the measurement: an ion moves by
  leaving one shell and entering the next, so the barrier is the quantity a distribution of shells
  has a claim on, while a conductivity at one temperature is set largely by how much salt is
  dissolved and how viscous the mixture is.

  **Three readings beside the gate.** *The frame costs an ensemble far more than it costs one
  complex*: in the cation frame the shells are 0.621 kJ/mol [0.223, 1.003] and 1.230
  [0.536, 1.492] worse than their own alignment-free version, while for the single complex the
  same frame costs 0.068 kJ/mol with an interval containing zero. Sixteen shells have sixteen
  coordination polyhedra and one frame cannot hold them all, so the accuracy and the co-field,
  which needs the frame, pull against each other in this item. *The composition is still not
  beaten*: the shell field draws level with the molality and the solvent weight fractions on the
  activation energy (-0.081 [-0.397, +0.256] and -0.159 [-0.502, +0.221]) and is behind them on
  the conductivity, which makes this the fourth battery item in a row where a composition
  descriptor is at least as good as a field. *Against free solvent molecules the gain is not
  established*: +0.276 [-0.110, +0.765] and +0.439 [-0.006, +0.970], and free solvents need no
  simulation at all.

  **The co-field is readable.** The donor atoms of these shells sit 2.14 +/- 0.17 A from the ion,
  and three of the four fields that carry any weight have their largest magnitude within 1.3 A of
  a coordinating atom: the hydrophobic field 0.41 A from one, the hydrogen-bond acceptor field
  1.12 A, the electrostatic field 1.22 A (and 0.69 A from the ion, so between the ion and its
  donors). The steric field is the exception at 4.91 A from the ion, which is the molecule tails
  and the second shell. The hydrogen-bond donor field is the control that costs nothing: a
  carbonate and an ester have no donor, that field carries exactly zero weight, and the point it
  is reported at is a corner of the box 16 A away. The distance to the nearest donor atom was
  added to this reading because the distance from the ion cannot be interpreted without it: 0.69 A
  from the ion is inside the first shell but is not where any atom is.

  **What item D8 asks for, reported next to the accuracy.** Over the 62 electrolytes the block
  error of the mean field is 0.00019 +/- 0.00037 and the cost of keeping 16 members
  0.00652 +/- 0.00702. The two are reported separately on purpose, because the first falls as the
  trajectory grows and the second does not.

  **How this reading was reached, which belongs in the record.** The alignment-free complex model
  was added after the first run showed the framed comparison failing, and it is the model that
  turns the gate from unmet into met. The reason for adding it does not depend on the result --
  comparing a framed ensemble only against a framed complex leaves out the better of item BT4's
  two models -- but the decision came after the first numbers were seen. What argues against it
  being a lucky choice is that the gain holds in both fold schemes, holds with the kernel weight
  chosen inside the fold, and runs in the direction the item predicted in advance.

  **The cost.** 62 bulk boxes of 3,500 +/- 398 atoms, 150 ps of equilibration and 1,000 ps of
  production each, at 456 +/- 49 ns per day, 191 +/- 17 s per box including the shell extraction,
  no failures: about three and a half hours in all on one CUDA device. The trajectories are 1.2 GB
  and are not kept; the 16 representative shells per electrolyte are, at 4.4 MB in all.

  **Not done:** a polarisable force field, so the 6.95 +/- 0.40 donor atoms at the ion are above
  the 4.24 oxygens item BT4 measured on complexes relaxed with density functional theory, and the
  number is recorded rather than corrected; transference numbers and diffusion coefficients, which
  the item also names and for which the trajectories here are too short; a frame that an ensemble
  of different shapes can actually use, which is what would make the co-field cheap instead of
  expensive; and the salts GAFF cannot parameterise, which is the larger part of CALiSol-23.
* **BT6. Difference kernels on the cell.** The intercalation voltage is the energy difference
  between the lithiated and delithiated cells, and the field-difference module
  (`cmfqsar/fielddiff.py`) has no periodic counterpart. Once M4 gives the periodic overlap kernel
  in a fixed frame, the difference of the two cells' fields is a field in the cell like any
  other, its kernel is the same closed form, and its co-field shows the coordination environment
  the inserted lithium wants. Small once M4 exists; listed here because BT3 supplies the pairs it
  runs on. Measure on the BT3 voltages against the autocorrelation kernel on the discharged cell
  alone.
  **Done 3 November 2026, and the gate is not met.** `cmfqsar/celldiff.py` with 18 tests in
  `tests/test_celldiff.py`, measured by `benchmarks/run_battery.py --stage difference`.

  **The construction.** `difference_fields` returns the field difference of a pair as an ordinary
  `CrystalFields`: the discharged cell's atoms with their weights, the charged cell's atoms moved
  into the discharged cell's lattice with their weights negated. The host cancels where the two
  cells agree, and what is left is the inserted ions and the relaxation. Two things do not cancel
  and should not: the formal charge of the metal, which item BT1 makes Co(+3.5) at half lithiation
  against Co(+3) at full, and the electronegativity proxy, which is a deviation from the mean over
  the cell. Every kernel takes the result unchanged, since each is bilinear in the weights.
  `can_difference` is the gate on a pair (one lattice within a tolerance, the same host atoms,
  more of the working ion in the discharged cell) and `usable_pairs` returns both the pairs that
  pass and a record for every refusal, so a benchmark reports what the frame costs.
  `inserted_positions` matches the ions of the two cells and returns the sites with no partner,
  and `shell_of_the_inserted_ion` measures what surrounds them.

  **What the frame costs.** 42 of the 303 pairs of item BT3 have their two cells
  within 5% in cell length with the same host atoms, over 33
  frameworks; 261 are refused, almost every one because the two cells relaxed to
  lattices too far apart -- which is the volume change of the insertion, a quantity a battery
  paper reports rather than an error.

  **The measurement**, five folds grouped by framework, mean absolute error in volts: the mean
  voltage of these pairs 0.791, composition
  0.656 +/- 0.100, the discharged cell alone
  0.699 +/- 0.143, the difference field
  0.797 +/- 0.083, the difference field with the composition
  0.680 +/- 0.118. Paired over the same samples the difference
  field is +0.090 V against the discharged cell
  [-0.034, +0.216], an interval that contains zero, and
  +0.134 V against the composition
  [+0.004, +0.273], which does not. **The item asked the difference
  kernel to beat the autocorrelation on the discharged cell alone; it does not, and it loses to
  the element fractions.** With 42 pairs over 33 frameworks the set resolves
  only large differences, and it agrees with item BT3: a voltage follows the composition.

  **What it gives instead.** The geometric reading, measured on the pairs rather than read off a
  model: the inserted ion sits in 5.0 +/- 1.1
  oxygens at 2.22 +/- 0.13 angstrom, the first shell of
  a lithium in an oxide, over 33 hosts.

  **Not done:** the co-field in the cell, which is the reading the item promised. It needs one
  parent lattice for the whole set, and 33 hosts have none, so the kernel here is
  the autocorrelation and its co-pattern has nothing to read at R² +0.014. The
  map needs a ladder of one host on one lattice, which is the beta-Li3PO4 vacancy series this
  program still has to compute for itself; the overlap kernel of item M4 is ready for it and
  `difference_fields` feeds it unchanged.

**Large (a month or more)**

* **BT7. Migration paths as objects.** Ionic conductivity in a solid electrolyte is set by the
  bottleneck between two Li sites, not by either site, and M5 resolves single sites. A path module
  that enumerates neighbouring Li-site pairs, finds the bottleneck on the way between them (the
  `free_space` test of `cmfqsar/complementarity.py` is the starting point: the point of least free space on
  the straight or relaxed path), evaluates the fields along the path as a one-dimensional profile,
  and builds a kernel over site pairs from those profiles. Per-pair targets are the migration
  barriers from nudged-elastic-band or bond-valence calculations, and the LLZO, NASICON and
  argyrodite families have public sets. Gate: beat M5's site-resolved model on the same cells, and
  read the co-profile as the bottleneck chemistry (which anions, at what distance) the path
  requires. Waits for M5, which decides whether the site resolution alone already carries the
  barrier.
  **Done 30 October 2026, by the local route rather than through M4 and M5.** The item was
  written for the whole-cell route; what it needed was already in the per-atom items. LP2's
  environment becomes `hops.point_environment`, the same envelope cut from a periodic cell with
  its images, about a *point* (the midpoint of the hop) and without the migrating ion; LP3's
  frame becomes the hop itself, z from the first site to the second, with the rotation about the
  axis **averaged in closed form** rather than chosen: the mean of the overlap kernel over the
  rotation group about the hop is the plain kernel with the cosine term replaced by a modified
  Bessel function (`cylindrical_blocks`, one evaluation per atom pair, equal to 96 finite poses
  to 1e-14 and a thousand times faster); LP1's index becomes (structure, site a, site b, lattice
  offset), with folds that hold out whole structures. The enumeration, the symmetry reduction by
  a fingerprint, the bottleneck (least free space on the straight path, with the atoms that form
  it), the bond-valence labels (the minimax level connecting the two sites through a box around
  the path on the softBV landscape of `bvlain`), a table reader for DFT or measured barriers,
  the co-field as a (z, r) profile with its error, exact atom contributions, and the percolation
  step (union-find with lattice offsets: the level at which the hop network wraps the cell in 1,
  2 and 3 directions) are `cmfqsar/hops.py`; `cmf hops` runs it. 23 tests.
  **Measured** (`benchmarks/run_hops.py`, `benchmarks/results/hops/`): 472
  ternary compounds of lithium and oxygen (Li, O and one more element) of the Materials Project within 0.05 eV/atom of the hull
  (`prepare_hops.py`, through OPTIMADE), 24004 Li hops, 1732 distinct
  and labelled, 10 folds holding out whole structures, environments within
  6 A of the midpoint. The count of atoms in shells about the midpoint (rule 1)
  gives q2 +0.491, the hop length with the bottleneck distance +0.103; the
  rotation-invariant local kernel +0.657 at rho 0.25; the overlap
  kernel in the hop frame +0.662 at rho 0.25 (error 0.469 eV),
  +0.170 [+0.112, +0.265] against the counts and
  +0.005 [-0.060, +0.071] against the invariant kernel at the same
  width. Learning curve of the frame model: 25 structures +0.078; 50 structures +0.153; 100 structures +0.441; 200 structures +0.498; 400 structures +0.660; 459 structures +0.662. The predicted barriers run through the
  percolation step reproduce the thresholds of the labelled network with correlation
  +0.808 (1D, 164 structures), +0.857 (2D) and
  +0.754 (3D), mean absolute difference 0.38, 0.35
  and 0.34 eV. Applied unchanged to the 48 distinct hops of
  the three hosts of the Li interface study the public model gives q2 -1.415 (correlation
  +0.683, error 0.279 eV); within the hosts, leave one host out, the frame
  kernel gives -0.120 against -0.115 for the counts, which three structures
  cannot turn into an interval. The two DFT elastic-band hops (Li3PO4 0.29 eV,
  Li3BP2O8 0.00 eV) sit next to bond-valence values of 0.73 and
  0.39 eV and predictions of 0.80 and 0.56 eV:
  vacancy hops with full relaxation against a rigid landscape, listed and not compared.
  **Since M2** (31 October 2026, the day after this item) the benchmark has a third part: partly
  occupied sites are read as they are refined, and thirteen disordered conductors of the
  Crystallography Open Database are measured -- garnets, perovskites, LGPS, NASICON, LISICON, a
  thio-phosphate and Li3N. What that measurement says, including that the public model does not
  transfer to them, is in M2's entry, which added it.
  **The gate as written could not be applied when the item was done**: there was no M5 model to
  beat, so the reference is the count and the two chemist's numbers, and the co-profile is read
  as the gate asks. What it says is in the manual's section *A migration path as the sample*.
  M5 was done two days later, on 1 November 2026, but not on these cells with these labels: it
  resolves the bond-valence site **energy** of the 104 Li sites of the three hosts, not the
  **barrier** of a hop between two of them on the public set.
  **Gate passed, 6 November 2026**, by a model of the same hops built from the site features of
  M5. `site_pair_features` of `benchmarks/run_hops.py` describes each of the two end sites of a
  hop by the row of the periodic autocorrelation of its cell that belongs to that site, which is
  what M5 calls a site profile (`cmfqsar.sites.site_autocorrelation`), and combines the two rows
  as their sum and the absolute value of their difference, so that the descriptor does not change
  when the hop is reversed. The kernel is `sites.site_kernel`, the one M5 measured with, on the
  same 1732 labelled hops, the same 10 folds holding out whole structures and the same ridge
  grid; the three cutoffs of the site profile are the three M5 chose between. It gives q2
  +0.439 (4 A), +0.446 (6 A) and +0.462 (8 A), against +0.662 for the rotation-averaged overlap
  kernel in the hop frame. The frame kernel is ahead by +0.216 [+0.109, +0.334] against the 6 A
  site model (6 A is the radius the hop environments themselves use), +0.222 [+0.134, +0.310]
  against the 4 A one and +0.200 [+0.104, +0.322] against the 8 A one, clear of zero in all
  three, so the gate is passed; the rotation-invariant kernel on the same environments passes it
  too, by +0.211 [+0.117, +0.329]. Two readings come with the result. The site-resolved model is
  **not** better than the count of atoms in shells about the midpoint (-0.045 [-0.142, +0.065] at
  6 A, -0.030 [-0.122, +0.068] at 8 A), so describing the two sites well is worth about what
  counting the neighbours of the midpoint is worth, and the path kernel is ahead of both. And the
  shortfall is not the descriptor losing hops to each other: the two end sites name 1195 distinct
  pairs for the 1732 hops and 923 hops share their pair with another hop (a hop and its reverse,
  and two hops through different images of the cell, get one row), but predicting the mean
  barrier of every such group would still reach q2 +0.950 at an error of 0.181 eV, far above what
  any model here reaches. The site description therefore loses the barrier for want of the path
  between the sites, not for want of a way to tell two paths apart, which is the answer the item
  was written to get: the site resolution alone does not carry the barrier.
  **Measured against published numbers, 6 November 2026** (`benchmarks/prepare_litraj.py`,
  `benchmarks/run_litraj.py`, `benchmarks/results/litraj/`). The nebBVSE122k part of the LiTraj
  collection (Dembitskiy et al., npj Comput. Mater. 11, 131 (2025), MIT licence) predicts the
  same quantity this item predicts: 122,421 bond-valence barriers of single Li hops in 11,290
  structures of the Materials Project over 1,644 chemical systems, relaxed with the nudged
  elastic band method instead of taken as the minimax path on a grid. **Its split holds out whole
  structures**, which was read from its index rather than from the paper: none of its 1,172 test
  structures appears in its training part. A kernel holds one number per pair of samples, so the
  run reads a sample of 400 structures with at most 6 hops each, 1801 hops of 393 structures, and
  fits the same models with the same protocol as the public set above. The counts about the
  midpoint give q2 +0.468 (error 1.389 eV), the hop length with the bottleneck +0.179, the two
  end sites of M5 +0.114, the rotation-invariant local kernel +0.600 (1.204 eV, mean absolute
  error 0.726 eV) and the overlap kernel in the hop frame +0.580 (1.234 eV). The published models
  on the same labels reach q2 +0.95 at a mean absolute error of 0.21 eV (M3GNet, a graph network
  that marks the hop midpoint with a dummy atom) and +0.94 at 0.26 eV (a gradient-boosted forest
  on Voronoi features of the hop). Three readings. **The ordering inside this program holds**:
  the field kernels are ahead of the count reference by +0.132 [+0.056, +0.209], so rule 1 is met
  on a chemistry the program was not built on. **The distance to the published models is not the
  size of the training set**: between 200 and 393 training structures the model gains +0.028 in q2
  for every doubling, and the 4.5 doublings up to the 8,945 training structures of the collection
  carry it to about +0.71 at that rate, short of +0.95. **And the two findings of this item hold
  on the new set as well**: the hop frame is again worth nothing in accuracy over the
  rotation-invariant kernel (-0.020 [-0.073, +0.039], as it was +0.005 [-0.060, +0.071] on the
  public set), and the site-resolved descriptor falls from +0.446 on ternary lithium oxides to
  +0.114 here, so describing two end sites carries a barrier only inside one chemistry.

  **What the distance is made of, same day.** The two published models closest to the graph
  network are a random forest and a gradient-boosted forest on hand-made features, not kernel
  models, so the comparison above mixes two questions: is the **description** of a hop behind, or
  is fitting it with a **kernel**? `run_litraj.py` now answers them separately by fitting both
  forests on this program's own descriptions, over the same hops and the same folds, and the
  answer revises the reading above. Both kernels of this program divide every feature row by its
  own length, so a forest given the raw rows would be given more than the kernel ever had; the
  arms are therefore measured twice, on the kernel's own rows and on the raw rows. **On exactly
  the kernel's rows the fitting method is worth a large part of the distance**: the boosted forest
  reaches q2 +0.758 against the kernel's +0.600 on the identical description, and the mean
  absolute error falls from 0.726 to 0.488 eV (+0.158 [+0.110, +0.212]; the random forest +0.742,
  +0.142 [+0.091, +0.198]). The comparison favours the kernel, which is given the ridge that
  maximises the same out-of-fold q2 it reports while the forests search for nothing. So **the
  description of a hop was not what was behind the published models; fitting it with a kernel
  was.** **And the cosine normalisation throws away something that carries the barrier**: adding
  the raw row lengths back gains a further +0.086 and takes the mean absolute error to 0.374 eV
  (q2 +0.844, the random forest), which the kernel cannot use by construction. That is a property
  of `cmfqsar.invariant.autocorrelation_kernel`, not of the hop models, so it is worth testing
  wherever that kernel is used; it is now open as item M15.

  **Can a kernel hold what the forests found, same day.** The kernels of this program are linear
  -- `autocorrelation_kernel` rescales the channels, divides every row by its own length and takes
  the inner product -- so ridge regression on one is a linear model in the feature space while a
  forest is not, and the first guess was that the barrier is not a linear function of these
  features. A Gaussian kernel on the same rows tests that guess without leaving the kernel
  framework, because the rows are unit vectors and the squared distance between two of them is
  `2 - 2K`. These arms are fitted more honestly than the rows above: the width and the ridge are
  chosen inside each training part on an inner split that holds out whole structures, as item
  M14's benchmark does, and the linear kernel is given the same treatment. **The guess is the
  smaller part of the answer.** The width is worth +0.052 [+0.023, +0.080] on the local
  description (nested linear +0.572, nested Gaussian +0.623, mean absolute error 0.736 to
  0.653 eV), which is clear of zero but covers about 30 per cent of the +0.171 between that
  kernel and the random forest on the very same rows; the Gaussian kernel is still
  -0.119 [-0.170, -0.071] behind the forest. On the counts the width is worth nothing
  (-0.015 [-0.060, +0.032]), so this is not a general gain from curving a kernel but something
  the description with many columns has. **The reading for the rest is the metric, and it is a
  reading and not a measurement**: a Gaussian kernel measures one distance over all 2601 columns
  at once, so the few that carry the barrier are diluted by the many that do not and no single
  width repairs it, while a tree picks columns one at a time. That makes M15 a question about
  which columns count and how they are weighted, not about linear against nonlinear. One number
  came out in passing: the nested linear kernel scores -0.029 [-0.048, -0.006] against the same
  kernel in the first table, which is what choosing the ridge on the folds it reports is worth, so
  every kernel row of that table is overstated by about that much and the forest rows by nothing.

  **The window the ion passes through, same day, and it is the repair that works.** A barrier is
  set by the narrowest place along the path: a window of three or four framework atoms. The
  two-point description carries the distance between two neighbours but not the two sides that
  meet at the centre, so it does not resolve the angle there and two different windows can leave
  the same distance histogram -- which is what `benchmarks/run_soap_gate.py` already measured on a
  carbon-shift model. `cmfqsar.triangles` (item C5) resolves it for an environment whose first
  atom is the centre, and the first atom of a hop environment is a marker at the midpoint, so its
  triangles are the midpoint with two framework atoms. The reach, the grid spacing, the exponent
  and whether the row length is kept are chosen inside each training part. **The three-distance
  kernel reaches q2 +0.789 at a mean absolute error of 0.421 eV**, against +0.572 and 0.736 eV for
  the two-point description fitted the same way: **+0.217 [+0.159, +0.286]**, four times what a
  Gaussian width was worth, and +0.209 [+0.145, +0.274] over the overlap kernel in the hop frame,
  which was the best model of this item. It passes the random forest on the two-point rows
  (+0.047 [-0.004, +0.096], and +0.031 [-0.022, +0.083] against the boosted one), so a kernel is
  no longer behind a forest on the description it is given; and **it stays a linear kernel on
  fields, so the co-field survives**, which neither a forest nor a Gaussian width offers. The
  nested arm chose the setting that keeps the row length in every fold, so the two findings of the
  day add together: resolving the angle and keeping the length are different pieces of
  information. The gain does not rest on the grid -- reaches of 3, 4 and 5 angstrom and spacings
  of 0.5 and 0.75 land within 0.003 of each other at power 1, and only the exponent moves the
  figure. Mixing the two-point kernel back in is worth -0.004 [-0.032, +0.028] and the arm chose
  pure three-distance in every fold, so the two-point description adds nothing once the
  three-distance one is there.
  **What is still ahead of it, and the caution.** A random forest on the raw two-point rows is
  still ahead by -0.055 [-0.090, -0.023], so a flexible learner is finding something a linear
  kernel on triangles does not; the arm after the free volume below says what that is, and it is
  the fitting method. The range of the three-distance grid was placed after a first look at this
  same
  sample: nothing was chosen on a test fold, but the grid is not independent of the data, and a
  fresh set would settle it. The published models remain ahead at 0.21 eV (graph network) and
  0.26 eV (forest) on 96,849 hops against these 1801 -- but the distance in mean absolute error
  has gone from 0.726 to 0.421 eV with one description already in the program, and M3GNet's own
  three-body terms are the same ingredient.

  **The published models' strongest feature, as a cell and as a field, same day.** Their feature
  ranking puts the **smallest volume of the Voronoi polyhedra** around the three sites of a hop
  first, and the largest of the three fourth. That is a minimum over atoms, which looks unlike a
  field, but it is the narrow-width limit of a ratio of fields: with `d(i)` the squared distance
  to atom *i* less its squared radius, the radical Voronoi cell of a centre is where `d(centre)`
  is smallest, and `exp(-beta d(centre)) / sum_i exp(-beta d(i))` tends to that cell's indicator
  as beta grows, with the denominator a steric field of unit weights and width `1/sqrt(2 beta)`.
  `free_volume` in the benchmark integrates both over a ball of 3.5 angstrom on a 0.25 angstrom
  grid, which reproduces an exactly known cell to under one per cent; four tests pin it to cases
  with a known answer (no neighbour gives the ball, six neighbours on the axes give the cube of
  their separation, the radii move the boundary, and the narrow width converges to the cell).
  **A field carries the quantity with nothing to spare**: the cell scores q2 +0.465 and the field
  version +0.468 at beta 8, +0.465 at beta 32, and the nested arm chose a field over the cell in
  every fold. Only the widest setting fails (+0.376 at beta 0.5), where one point is shared
  between neighbours. **And the feature is strong in few terms**: four numbers -- the smallest,
  largest and mean volume of the three sites and the midpoint alone -- are level with the whole
  count reference (-0.000 [-0.074, +0.092]) and ahead of the hop length with the bottleneck by
  +0.289 [+0.238, +0.338], though behind the whole two-point description
  (-0.103 [-0.168, -0.039]). **But it adds nothing to the three-distance kernel**:
  +0.010 [-0.005, +0.023], which does not clear zero, so the triangles around the midpoint
  already carry what the free volume says -- as a description of those triangles should. The
  mixture is this item's best kernel model at q2 +0.799 and a mean absolute error of 0.418 eV,
  and it is still -0.045 [-0.080, -0.013] behind the random forest on the raw two-point rows. So
  the published feature is not what this program was missing; what the forest has is accounted for
  by the arm below.

  **And what the forest has is the fitting method, not the description (6 November 2026).** The
  last arm of this item gives a forest the three-distance rows: the same hops, the same folds and
  the same forest settings as every other forest arm here. The random forest reaches q2 +0.842 at
  a mean absolute error of 0.356 eV and the boosted one +0.846 at 0.354 eV, which is this item's
  best model of any kind. **The reading is in two comparisons.** Against the kernel on the same
  rows the two forests are +0.053 [+0.015, +0.091] and +0.058 [+0.029, +0.089], both clear of
  zero, so a flexible learner still finds something a linear kernel on the same description does
  not. But against the random forest on the raw two-point rows the best of them is
  +0.003 [-0.026, +0.028], which does not clear zero: **the better description is worth nothing to
  a forest, while it was worth +0.217 to the kernel.** So the description side of the distance is
  closed. What a forest has over this program on this task is not a description of the hop that
  the fields cannot express; it is the fitting method, and the remainder is about +0.05 in q2 or
  0.06 eV, of which the Gaussian width above had already recovered 30 per cent. For the program
  that is a trade and not a loss, because the field kernel keeps the co-field and a forest does
  not, and it says that the place to look next for accuracy on this task is the fitting method and
  no longer the description. **One row form was measured, not two**: the raw rows, because the
  nested kernel chose the setting that keeps the row length in every fold, so those are the rows
  of the model the forests are compared with, and the normalised form would pair with a setting
  that was never chosen and would repeat the row-length question the two-point arms answered. The
  two arms cost 39 and 27 minutes on 63,036 columns, which is why the set is two and not four.

  Set beside the published numbers,
  this program's description of a hop fitted with a forest reaches 0.354 eV on 1801 hops against
  0.21 eV (graph network) and 0.26 eV (published forest) on 96,849 hops. The
  forest also learns faster: +0.053 in q2 per doubling over the last step of its curve against
  +0.028 for the overlap kernel. The whole run costs 124.7 minutes, of which the two forest arms
  on the three-distance rows are 66 and the overlap kernel 30.
  Nothing here changes a default: the field kernels are what the co-field is read from, and the
  co-field is the reason the frame model exists.
  **Fitted on DFT barriers, 12 November 2026** (`benchmarks/prepare_nebdft.py`,
  `benchmarks/run_nebdft.py`, `benchmarks/results/nebdft/`). The `nebDFT2k` part of the
  collection holds 1,681 hops with a barrier from a path relaxed with DFT, and the
  bond-valence barrier of each; 1,652 hops in 852 structures pass a check of the index
  against the trajectory files. On the test part of the published split (216 hops) the
  invariant field about the midpoint, fitted with a random forest, has a mean absolute error
  of 0.212 eV (95 % interval 0.175 to 0.259; RMSE 0.310 eV, R2 0.86) without the bond-valence
  barrier, where the best models of the paper have 0.27 eV without it and 0.25 eV with it;
  on ten folds that hold out whole structures it has 0.228 eV. The kernel model of this item
  has 0.294 eV, and 0.225 eV with the bond-valence barrier as a second kernel (on the folds
  -0.052 eV, interval -0.066 to -0.039). *Three findings carry over from the bond-valence
  barriers:* the forest is 0.061 eV below the kernel on the same rows (0.047 to 0.075), so
  the gap is in the fitting method; one number, the bond-valence barrier, matches the field
  kernel (0.302 against 0.288 eV, difference within the interval), while the forest on the
  fields is 0.074 eV below it; and the frame of the hop adds nothing over the invariant
  description (-0.001 eV, -0.016 to +0.013). Machine-learned potentials that run the elastic
  band themselves remain at 0.07 to 0.11 eV. At room temperature an error of 0.23 eV in a
  barrier is a factor of about 7,000 in a hop rate, which is what MS8 has to carry through.
  *The rule of MS1 on these barriers, 12 November 2026* (`benchmarks/run_nebdft_rule.py`,
  `benchmarks/results/nebdft/rule.md`): every prediction with a standard deviation in eV,
  the bond-valence barrier as the coarse level, the DFT barrier as the fine level. All
  standard deviations are calibrated (root mean square of error over deviation 0.99 to
  1.01, 94 to 97 % inside two deviations). Only the spread of the trees of the forest
  orders the hops (rank correlation with the absolute error +0.45, against +0.03 to +0.16
  for the kernel models): one hop in five sent to the calculation lowers the error of the
  others from 0.222 to 0.168 eV, one in two to 0.138 eV; at the tolerance of the forest's
  own error it answers 68 % of the hops at 0.157 eV. The Gaussian-process deviation of the
  kernel models orders the hops worse than the predicted barrier itself (0.213 against
  0.192 eV), because the errors grow with the barrier and that deviation does not. To halve
  the error, 76 % of the hops have to go to the calculation.
  **Not done:** a description from the relaxed path or with the vacancy.
  Also no polarisability field, no argyrodite among the thirteen disordered conductors, no
  relaxed path (the bottleneck is on the straight line), and no panel in the application.

**Outside the library**

* **BT8. A slab generator for the adsorption benchmarks.** `examples/uma_fe110_adsorption.py` is
  written for one slab. A version under `benchmarks/` that takes any slab (Li(100), a layered
  oxide facet, graphite) and the pose rules of the Fe(110) script is the generator for the EC6
  benchmark on battery surfaces and for the SEI question (which solvent reduces first on lithium,
  part (a) of BT13 without a surface).
  Script code under rule 6, not a module.
  **Done 17 November 2026.** `benchmarks/run_slab_adsorption.py` imports the Fe(110) script and
  replaces its three slab functions (top layer, cell size for a molecule, clean slab and its
  energy), so the pose rules exist once. Recipes `fe110`, `li100` (lattice from the model's bulk
  minimum, 3.441 A) and `graphite0001` (measured lattice, rigid), or any slab file; layers found
  from the heights; rigid by default. *Checked:* three benzimidazoles on Fe(110) reproduce the
  stored energies within 0.6 meV and the same poses. *Found:* UMA's oc20 head does not add over
  parts that do not interact; the slab with the molecule 20 A above differs from slab plus
  molecule alone by -0.10 to -0.33 eV (solvents on Li and graphite) and +0.03 to +0.15 eV
  (benzimidazoles on Fe), so the script also reports E_ads against the molecule far above, the
  same atoms in the same cell. *Measured:* eleven electrolyte solvents: on Li(100) EC -0.50, AN
  -0.41, PC -0.36, MA -0.17, DOL -0.16 eV, the open-chain carbonates and ethers -0.02 to -0.08;
  on graphite nothing binds (-0.00 to -0.05, no dispersion in the model). Registered with a new
  requirement `needs="uma"`. *Not done:* a layered-oxide facet (no oxide structure in the
  repository; it goes in as a slab file); and the Fe(110) corrosion series of
  `examples/corrosion_fe110` still uses the molecule-alone reference, whose offset differs by
  molecule (+0.03 to +0.15 eV on the three checked).

**Medium and large: the three electrolyte parameters a cell model reads and this program does not predict (opened 13 November 2026)**

MS9 left this open. A cell model of the Doyle–Fuller–Newman type reads four properties of the
electrolyte, each as a function of the salt concentration and the temperature: the ionic
conductivity; the salt diffusion coefficient; the cation transference number, which is the share
of the current the lithium ion carries, counted against the motion of the solvent; and the
thermodynamic factor, which is one plus the derivative of the logarithm of the mean activity
coefficient with respect to the logarithm of the concentration. BT5 predicts the first, with its
activation energy. The other three have a measured reference for one solvent mixture and no
prediction. The reference is the set of functions of Landesfeind and Gasteiger (2019) for LiPF₆
in EC:EMC 3:7, which PyBaMM ships in its `ORegan2022` parameter set. The study reports further
solvent mixtures whose functions PyBaMM does not ship; they have to be read from the paper, and
whether they are usable is to be confirmed at the source. The published cell (`Chen2020`) holds
the transference number at 0.2594 and the thermodynamic factor at 1. MS9's second reference
showed that the three are not small: at 2.5 times the one-hour rate the cell gives 4.609 A.h
with all four parameters as measured, against 3.675 A.h with the published set, and in the cold
they decide the capacity.

Four rules hold for all three items. Each comes from a result already recorded in this plan.
They are numbered on their own here; "plan rule 4" below is the rule on intervals at the head
of this plan.

1. *The tolerance first.* Before anything is simulated, the stress stage of MS9 is run with the
   parameter changed over a fixed set of points around its measured function (`response` and
   `tolerated_range` in `cmfqsar/cellmodel.py`). The result is the deviation of that parameter
   which the capacity tolerates at each rate and temperature. If the cheapest reference of an
   item is already inside that tolerance, the item ends there and its entry says so. This rule
   first said that the parameter is drawn at several spreads. A curve of fixed points answers
   the same question for every spread at once, so the stage was built that way, and a drawn
   check confirms the reading of the curve.
2. *A simulated label is checked against a measurement before a model is fitted on it.* Measured
   values of these three properties exist for a few solvent mixtures only. That is too few to
   train on, so the labels for the 62 formulations of BT5 have to come from simulation. MS9 found
   that a bias is not repaired by a narrower deviation, so the simulation is tested first, on
   data already in the repository: the same trajectories must reproduce the measured
   conductivities of CALiSol-23 for the 62 formulations, in rank and in level, and the measured
   functions for EC:EMC 3:7. The known weakness is recorded in BT5: the force field puts 6.95
   donor atoms at the ion against 4.24 on DFT geometries, and an ion that binds too strongly
   moves too slowly. Scaling the charges of the ions is the usual repair in the literature. Here
   it is a setting to be tested against the conductivities, not an assumption.
3. *The box is sized for the property.* The boxes of BT5 hold 250 solvent molecules and as few
   as four ion pairs, and run for one nanosecond. That is enough for the shape of a solvation
   shell and not enough for a transport coefficient. Each item first determines, on one
   formulation, how the block error of its label falls with the number of ion pairs and with the
   length of the run, and states the cost of all 62 formulations before running them.
4. *The references include the one-number versions.* Every model is compared with the constant
   of the published parameter set, with a linear regression on the salt concentration, with the
   composition model of BT5 (a Gaussian kernel on the solvent fractions and the concentration),
   and with the reference named in the item. The folds hold out solvent compositions, as in BT5,
   and are repeated. A second reading holds out every formulation that contains one solvent.
   The second reading is where the fields have a reason to add something: a composition
   descriptor has no column for a solvent it has not seen, and the field of a molecule does not
   need one. Four battery items in a row did not beat the composition on an average over a
   liquid, so on the first reading the expected result is that the composition model is enough.

All three items write their result through the writer of MS9, as a function of concentration
and temperature in the form PyBaMM reads, in moles per litre. The density of the simulated box
gives the conversion from the molality that CALiSol-23 uses. The same density closes the open
point of MS9 that its conductivity was a molality compared with a molarity.

**The tolerance stage of rule 1, built and measured 13 November 2026**
(`benchmarks/run_cellmodel.py --stage tolerance`; `response`, `tolerated_range` and
`nernst_einstein_diffusivity` in `cmfqsar/cellmodel.py`; `benchmarks/results/cellmodel/`,
files `tolerance_*.json` and two sections of `table.md`; 19 tests in
`tests/test_cellmodel.py`; nine minutes). The cell holds the electrolyte with all four
parameters as measured. One parameter at a time is multiplied by a factor (the diffusion
coefficient over 19 points from 0.05 to 20, the thermodynamic factor over 15 points from 0.2 to
5) or shifted by a constant (the transference number over 15 points from -0.4 to +0.4), and the
full Doyle–Fuller–Newman model is run once per point under the eight conditions of the stress
stage. The *tolerated range* is the connected range around the measured function inside which
the capacity stays within 5 % of the capacity with the measured function. The *tolerated
deviation* is the largest standard deviation of an error whose 95 % interval stays inside that
range: of the natural logarithm for a factor, of the number itself for a shift. An end written
with < or > is the outermost point that was run. The table for 1 % is in `table.md`.

| Temperature, K | Rate | Capacity with the measured electrolyte, A.h | Diffusion coefficient: tolerated factor | Deviation of its logarithm | Transference number: tolerated shift | Deviation | Thermodynamic factor: tolerated factor | Deviation of its logarithm |
| ---: | ---: | ---: | --- | ---: | --- | ---: | --- | ---: |
| 298 | 1C | 4.987 | 0.32 to > 20.00 | 0.585 | < -0.40 to > +0.40 | >= 0.204 | < 0.20 to > 5.00 | >= 0.821 |
| 298 | 1.5C | 4.899 | 0.49 to > 20.00 | 0.367 | < -0.40 to > +0.40 | >= 0.204 | < 0.20 to 3.34 | 0.616 |
| 298 | 2C | 4.789 | 0.67 to > 20.00 | 0.206 | -0.28 to > +0.40 | 0.143 | < 0.20 to 2.20 | 0.403 |
| 298 | 2.5C | 4.609 | 0.83 to > 20.00 | 0.098 | -0.13 to > +0.40 | 0.064 | < 0.20 to 1.58 | 0.233 |
| 263 | 1C | 4.755 | 0.85 to > 20.00 | 0.086 | -0.10 to > +0.40 | 0.053 | < 0.20 to 1.41 | 0.174 |
| 263 | 1.5C | 3.512 | 0.96 to 1.05 | 0.023 | -0.03 to +0.03 | 0.017 | 0.48 to 1.37 | 0.160 |
| 253 | 1C | 3.788 | 0.93 to 1.10 | 0.040 | -0.05 to +0.06 | 0.027 | 0.67 to 1.35 | 0.154 |
| 253 | 1.5C | 2.409 | 0.96 to 1.04 | 0.020 | -0.03 to +0.03 | 0.014 | < 0.20 to 1.55 | 0.224 |

The cheapest reference of each item was run under the same conditions, in place of the measured
function and with the other three parameters as measured. The numbers are the difference of the
capacity as a share of the capacity with the measured electrolyte.

| Temperature, K | Rate | Diffusion coefficient: Nernst-Einstein value | Diffusion coefficient: Nernst-Einstein value times the measured thermodynamic factor | Diffusion coefficient: function of the published set | Transference number: the constant 0.2594 | Thermodynamic factor: the constant 1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 298 | 1C | no usable discharge | -0.2 % | -0.4 % | +0.0 % | +0.2 % |
| 298 | 1.5C | -36.0 % | -0.6 % | -1.1 % | +0.1 % | +0.4 % |
| 298 | 2C | -56.9 % | -15.8 % | -3.1 % | +0.3 % | +0.8 % |
| 298 | 2.5C | -71.3 % | -40.4 % | -19.6 % | +0.8 % | +2.2 % |
| 263 | 1C | -68.9 % | -48.8 % | +3.1 % | +2.4 % | +3.3 % |
| 263 | 1.5C | -83.8 % | -70.0 % | +27.5 % | +9.5 % | +4.5 % |
| 253 | 1C | -81.7 % | -70.3 % | +26.9 % | +8.0 % | +10.3 % |
| 253 | 1.5C | -91.0 % | -82.6 % | +61.8 % | +9.1 % | +0.3 % |

What the stage found, in the order of its weight:

* *The diffusion coefficient needs a prediction under every condition.* The Nernst–Einstein
  value is 3.1 times below the measured coefficient at 1 mol/L and 298 K, and fails everywhere;
  at 1C the discharge with it does not end at the voltage limit, so there is no capacity to
  compare.
* *At room temperature only a coefficient that is too small is punished.* The lower end of the
  tolerated factor is 0.32 at 1C, 0.49 at 1.5C, 0.67 at 2C and 0.83 at 2.5C, and every larger
  value that was tried, up to 20 times, costs less than 5 %.
* *In a cold cell the tolerance is narrower than the agreement of two measurements.* At 263 K
  and 1.5C and at 253 K the coefficient has to be within 4 to 10 %. The function of the
  published set and the function of the second reference, two studies of the same electrolyte,
  differ by a factor of 1.6 at 1 mol/L and 298 K.
* *The two constants are enough at room temperature.* The published transference number costs
  at most 0.8 % of the capacity at 298 K, and the thermodynamic factor 1 at most 2.2 %.
* *The thermodynamic factor matters more as an input of the diffusion coefficient than for its
  own term.* With the measured factor the Nernst–Einstein value is 1.4 times below the measured
  coefficient instead of 3.1 times.

Two limits belong to every one of these statements. With the measured electrolyte in place, the
concentration somewhere in the cell leaves the 100 to 3000 mol/m3 the study covers under 5 of
the 8 conditions (up to 4673 mol/m3 at 263 K and 1C), and the electrolyte is exhausted
somewhere in the cell under the three coldest and fastest. There the capacity called measured
is the capacity of an extrapolated fit. And in the colder cells the transference number and the
thermodynamic factor called measured are the values at 293 K, so a verdict on these two in the
cold compares two assumed values. The reading of the curve was checked by drawing each
parameter 100 times at 298 K and 2.5C: the curve differs from the run at the same drawn value
by at most 0.019 A.h, 8 % of the 5 % limit, and the runs left the limit in 2 %, 2 % and 0 % of
the draws, where about 2.5 % is expected. *What writing it found:* a run can end for a reason
other than the voltage limit and still return a number, as the Nernst–Einstein run at 1C did,
so `run_cell(..., details=True)` now records why a discharge ended and how far the
concentration was driven, and the stage counts only discharges that ended at the limit.

* **BT9. The salt diffusion coefficient of the electrolyte.** This is the parameter the cell
  responds to most among the three: MS9's second reference attributes most of the difference
  between the two capacities at fast discharge to it. *Reference of its own:* the diffusion
  coefficient that the predicted conductivity implies, D = 2 t (1 − t) κRT / (F²c), where κ is
  the conductivity, c the concentration and t the transference number of the published set. It
  follows from the Nernst–Einstein relation for an ideal solution of fully dissociated ions. It
  needs no new data, so it is compared with the measured function before anything else. If it
  is inside the tolerance of rule 1, the conductivity model of BT5 already gives this parameter
  and the item ends. *Labels:* the self-diffusion coefficients of the cation and the anion from
  their mean squared displacements, with the correction of Yeh and Hummer for the finite box,
  which needs the viscosity of the same box. The salt diffusion coefficient is 2D₊D₋ / (D₊ + D₋)
  multiplied by the thermodynamic factor: the factor of BT11 once that exists, the one of the
  measured reference until then. The activation energy comes from runs at three temperatures.
  MS9 found that one activation energy does not describe the conductivity below about 263 K, so
  the coldest of the three is placed there. *Models:* the references of rule 4, and the ensemble
  of sampled shells of BT5 as the field description. A static shell holds no dynamics, so the
  fields are not expected to beat the composition on the first reading of rule 4. *Gate:* (a) the
  simulated coefficient agrees with the measured function for EC:EMC 3:7 at 298 K, over the
  concentration range of the study and inside the uncertainty the study states; (b) a model
  predicts the held-out compositions with a calibrated deviation (z rms near 1) and is ahead of
  the Nernst–Einstein reference by more than the interval of plan rule 4; (c) in the stress stage
  of MS9 the predicted interval holds the capacity of the measured electrolyte under the eight
  conditions. Size: medium, and most of it is simulation time.
  *What the tolerance stage says (rule 1).* The item does not end there: its cheapest reference
  is outside the tolerance under every condition. With the Nernst–Einstein value the cell loses
  36 % of its capacity at 1.5C and 57 to 91 % under the faster and the colder conditions.
  Multiplied by the thermodynamic factor of the reference, the value costs 0.2 % at 1C and 0.6 %
  at 1.5C, but 16 % at 2C and 40 % at 2.5C. The accuracy the item has to reach is one-sided at
  room temperature, so a label from simulation should err on the high side, and a model whose
  logarithm has a deviation of 0.37 serves cells up to 1.5C. Under the three conditions where
  the electrolyte is exhausted (263 K at 1.5C, 253 K at both rates) the coefficient has to be
  within 4 to 10 %, which no simulation reaches and two studies of this electrolyte do not
  reach between them. Gate (c) is therefore not expected to give a useful interval there, and
  that would be a property of the cell and not a failure of the model.
  **The label and its two tests on one electrolyte, built and measured 14 November 2026**
  (`cmfqsar/transport.py`, `benchmarks/run_diffusion.py`, `benchmarks/results/diffusion/`, 43
  tests in `tests/test_transport.py` and `tests/test_diffusion_runs.py`, the manual under *A
  transport coefficient from a simulated electrolyte*). The electrolyte is that of the
  reference cell at 1.11 mol/kg and 298 K, the only one whose label can be checked. A run for
  transport differs from the run of BT5 in three things: the volume is fixed during
  production, the thermostat conserves momentum, and the unwrapped centre of every molecule is
  stored once per picosecond. Eight boxes were run for 4 ns each: three factors on the charges
  of the ions, four sizes at one factor, and three repeats of one box.

  | Factor on the charges of the ions | Runs | Cation, m2/s | Anion, m2/s | Salt coefficient with the measured thermodynamic factor, ratio to the measured | Conductivity, S/m | Ratio to the measured | Share of the conductivity left when ions that move together are counted |
  | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
  | 1 | 1 | 3.46e-11 | 4.60e-11 | 0.35 | 0.093 +/- 0.028 | 0.10 | 0.27 |
  | 0.8 | 3 | 6.53e-11 | 8.93e-11 | 0.66 +/- 0.04 | 0.253 +/- 0.051 | 0.28 | 0.38 |
  | 0.7 | 1 | 9.67e-11 | 1.35e-10 | 0.98 | 0.610 +/- 0.149 | 0.67 | 0.63 |

  *Rule 2, is a simulated label right.* With whole charges, no: the conductivity is a tenth of
  the measured one and the ions are not yet diffusive after 4 ns. With the charges of the ions
  multiplied by 0.8 the salt diffusion coefficient is 0.66 to 0.96 of the measured one,
  depending on the correction for the box, and the conductivity of the same runs is 0.28 of
  the measured one, so the agreement of the diffusion coefficient is not evidence that the
  ions move correctly. At 0.7 the coefficient is 0.98 before the correction, which puts it on
  the high side after it, the side the cell tolerates, and the conductivity is 0.67 of the
  measured one with an error of a quarter of its value. That is one run of one electrolyte.
  The factor is a calibration of one parameter on one number. The rank and the level of the
  conductivity over the 62 formulations, which rule 2 asks for, have not been run.
  *Rule 3, the box and the run.* A box of 125 solvent molecules is too small: it differs from
  the larger ones in every quantity. From 250 to 1,000 molecules the coefficients change by
  -10 % to +10 % with no common trend, and two fits of the correction of Yeh and Hummer
  disagree by a factor of 3.6 in the
  slope, so the correction is recorded as a range: it adds 17 % to 61 % to the coefficient of
  the cation in the box of 250. One 4 ns run of that box gives the coefficient of the cation
  to about 8 % (the block errors are too small by a factor of
  1.4, from three repeats) and does not determine a conductivity:
  the repeats give 0.17, 0.25 and 0.34 S/m. The exponent of the mean squared displacement of
  the ions is about 0.8 in the window of the fit, so 4 ns is short of the diffusive regime
  and the coefficients overstate the long-time values. *The cost:* one box of 250 for 4 ns
  took 45 to 66 minutes with its equilibration on a graphics card shared with another job,
  against the 400 ns/day that BT5 recorded for the same size on the card alone; the eight
  runs took 5.8 hours of production. The box of 1,000 solvent molecules ran as fast
  as the box of 250 (116 ns/day), so the labels should come from the larger box: it costs no
  more time on this card, has four times as many ions and needs a smaller correction. The 62
  formulations at one temperature are then about 17 hours on the card alone, and three
  temperatures three times that.
  *Gate (a) is not decided.* It asks for the range of concentrations of the study and for the
  uncertainty the study states, and one concentration was run and the paper has not been read
  for its uncertainty. Gates (b) and (c) have not been started.
  *What writing it found.* The first error estimate fitted each block of a run in a shorter
  window of its own, which is a more precise estimator than the one reported, and on random
  walks it understated the true scatter by a factor of three; the error now uses the lags and
  the window of the estimate. A size fit whose slope has the wrong sign had been extrapolated
  to an infinite box slower than every real one; it is now refused, and the largest box is
  given as it is. And the size puzzle was first blamed on a difference between runs that the
  blocks could not see; the repeats measured that difference and it is a factor of 1.4, so
  the explanation was wrong and the puzzle is real.
  **The range of concentrations, measured 14 November 2026: gate (a) is not met**
  (`CONCENTRATION_RUNS`, `LONG_RUNS` and the stage `cell` of `benchmarks/run_diffusion.py`;
  26 tests in `tests/test_diffusion_runs.py`; the manual under *The range of
  concentrations*). The six base concentrations of the measured study, 0.1 to 3.0 mol/L,
  were simulated at 298 K with a factor of 0.7 on the charges of the ions, in a box of 1,000
  solvent molecules, for 4 ns and from two starts each. Two of the boxes were also run for
  20 ns.
  *The uncertainty the study states.* Landesfeind and Gasteiger give no single number. Their
  error bars are the scatter of two cells with two pulses each and leave out the systematic
  error of building a cell. A repeat was up to 10 % lower, which they call inside the
  uncertainty of the measurement, and their fitted function has a coefficient of
  determination of 0.978. The gate was read with 10 %, fixed before the series was analysed.

  | Concentration, mol/L | Ratio to the measured coefficient, runs of 4 ns | Corrected for the length of the run | With the correction for the size of the box as well | Conductivity, ratio to the measured |
  | ---: | --- | ---: | --- | ---: |
  | 0.10 | 0.35 +/- 0.03 | 0.35 | 0.38 to 0.47 | 0.84 |
  | 0.49 | 0.75 +/- 0.02 | 0.72 | 0.78 to 0.97 | 0.99 |
  | 1.13 | 1.14 +/- 0.01 | 1.07 | 1.16 to 1.45 | 0.74 |
  | 1.49 | 1.15 +/- 0.04 | 0.98 | 1.07 to 1.33 | 0.59 |
  | 1.98 | 1.24 +/- 0.02 | 0.99 | 1.07 to 1.33 | 1.02 |
  | 2.97 | 1.61 +/- 0.12 | 1.06 | 1.14 to 1.42 | 0.79 |

  *The reading.* As run, the ratio is within 10 % at none of the six concentrations and
  rises from 0.35 to 1.61. The rise above 1 mol/L is an effect of the short runs. The runs
  of 20 ns give a coefficient that is 1.06 times lower at 1.13 mol/L and 1.53 times lower at
  2.97 mol/L, where the exponent of the cation is 0.56 in the window of a 4 ns run and still
  0.71 in that of the 20 ns run. With that correction, estimated from the exponent for the
  other four concentrations, the ratio is within 10 % at four of six. The correction for the
  size of the box acts in the other direction, and with both the ratio is within 10 % at
  one or two of six. So gate (a) is not met under any reading.
  *The lowest concentration.* At 0.1 mol/L the ratio is 0.35 to 0.47 under every reading.
  Faster ions cannot close this difference: the measured coefficient divided by the measured
  thermodynamic factor is 9.4e-10 m2/s there, and the solvent of the same box diffuses at
  5.1e-10 to 5.6e-10 m2/s. The difference lies in the ideal-solution formula or in the two
  measured functions at the lower end of their range, and this program cannot say in which.
  *The box at a factor of 0.7.* All four species are faster in the box of 1,000 solvent
  molecules than in the box of 250, by 7 to 18 %. This is what the correction of Yeh and
  Hummer predicts and what the size runs at 0.8 did not show. The difference corresponds to
  a viscosity of 3.4 mPa s and leaves a correction of +26 % for the box of the series,
  inside the range of +8 % to +35 %. The smaller box was run once.
  *The conductivity* is 0.59 to 1.02 of the measured one, 0.83 on average, with no trend, so
  one factor on the charges gives its level over a 30-fold range of concentration. Two
  starts of 4 ns do not determine it: 0.746 and 0.479 S/m at 1.98 mol/L. The 20 ns run at
  2.97 mol/L gives 0.58 of the measured one where the short runs gave 0.79. Above 1 mol/L
  the diffusion coefficient with both corrections is on the high side and the conductivity
  on the low side, so no factor on the charges repairs both.
  *What the difference costs in the cell* (stage `cell`). The reference cell was discharged
  at 298 K with the measured coefficient multiplied by the ratio of the series, in six
  versions: as run and corrected for the length, each without the size correction and with
  both ends of its range. Up to 2C the capacity changes by 0.6 % or less in every version.
  At 2.5C it changes by -1.3 % as run, by -9.4 % with the length correction alone, and by
  -2.3 % to +1.4 % with both corrections. The tolerance is 5 %. So a coefficient that fails
  gate (a) is good enough for this cell at room temperature up to 2C, and at 2.5C once the
  size correction is applied. The reason is the one-sided tolerance of rule 1. Nothing was
  run in the cold, where the cell needs 4 to 10 %.
  *The gate is not changed.* It is recorded as not met. The cell reading says that it asks
  for more than a cell at room temperature needs, and for less than a cold cell needs.
  *A second measurement.* PyBaMM also ships the functions of Nyman and others (2008) for
  this electrolyte. They are 0.56 of those of Landesfeind and Gasteiger at 1.13 mol/L and
  0.28 at 1.98 mol/L, although the later paper calls the earlier values slightly higher. The
  paper of Nyman was not read, and the difference is recorded and not used.
  *The cost.* The twelve boxes of 4 ns took 3.2 hours of production and 3.7 hours with
  packing and equilibration, about 17 minutes each on the card alone (364 to 406 ns/day for
  13,400 to 15,900 atoms). The two runs of 20 ns took 3.0 hours in all. A run of 4 ns is too
  short above about 1.5 mol/L.
  *What writing it found.* The first run of the cell stage used the 4 ns ratios only and
  said that the cell tolerates the coefficient at all four rates. The long runs lowered the
  ratios at the high concentrations, and without the size correction the cell then loses
  9.4 % at 2.5C. The length of the run and the size of the box change a coefficient in
  opposite directions, so a reading that applies one of them alone is not a result.
  *Other solvents: rule 2 (20 November 2026).* The factor of 0.7 was chosen on EC:EMC 3:7.
  One formulation of each of the 22 solvent compositions of CALiSol-23 was simulated with the
  same settings: the one whose molality is nearest to 1.11 mol/kg. That is 21 new boxes of 4 ns
  (11,700 to 17,100 atoms, 230 to 435 ns/day, 15 to 29 minutes each with equilibration, 6.3
  hours in all). EC:EMC 3:7 is the mean of the two starts of the series. The reading rule was
  fixed before the boxes were run. *The rank part holds:* the rank correlation of Spearman
  between the simulated and the measured conductivity is 0.83 over the 22 formulations, with
  a 95 % interval of 0.54 to 0.95. One start scatters by 24 % in the logarithm of the
  conductivity, and with that scatter alone a simulation without any bias would reach about
  0.75. *The level part holds:* the geometric mean of the ratios of the 21 other compositions
  is 0.72, inside the range 0.59 to 1.02 that the series found. The ratios of single
  formulations run from 0.38 (DEC:PC 1:1) to 1.80 (DMC:EC 7:3). By solvent, the geometric
  mean of the ratio is lowest for DEC (0.54, five formulations) and PC (0.60, seven) and
  highest for DMC (0.87, seven). The difference between DEC and DMC is about three times the
  error that the scatter of the starts explains, if the formulations were independent. They
  share solvents, so the reading by solvent is a lead and not a result.
  *What this does not say.* The label is not accurate formulation by formulation: one start
  scatters by 24 %, and the ratio spreads over a factor of five. The molalities of the 22
  formulations run from 0.45 to 1.6 mol/kg, because the nearest molality to 1.11 differs
  among compositions, so part of the rank correlation is the effect of the concentration.
  The test was made at one concentration per composition. And four boxes have an exponent of
  the cation below 0.8 (EMC 100 %, DEC:PC 7:3, EC:EMC 1:9, and EC:EMC:MA 30:60:10), which the
  series showed to be too short at 4 ns. Their 20 ns runs, about 1.5 hours each, were not
  made. If all four conductivities changed by a factor of 0.6 or of 1.5, the geometric mean
  would be 0.66 or 0.78, still inside the range, so the level verdict does not depend on
  them; the rank verdict was not tested in the same way.
  *The cost.* The 21 boxes ran on this desktop in one night. A runner for another machine,
  `benchmarks/colab/colab_transport.py`, with a notebook for Google Colab, copies each
  finished box to a store folder and skips boxes that are there. One box ran on a Colab T4 on
  20 November 2026 (Colab Pro): 13,218 atoms, 19.1 minutes at 354 ns/day, about 0.4 compute
  units. The desktop needed about 16 minutes for the same box. Two faults of the notebook had
  to be repaired first: OpenMM 8.3.1 needs CUDA 12.6 or higher, and Colab sets a matplotlib
  backend that the separate environment does not have.
  *All 62 formulations (21 November 2026).* The 40 other formulations (`REST_NAMES` of
  `run_diffusion.py`) were simulated at their own molalities, 0.24 to 2.4 mol/kg, with the same
  settings. They ran on Google Colab (a T4 card, 41 boxes in 13.6 hours of run time, about 16
  compute units, 280 to 420 ns/day) and were analysed on this desktop. The reading rule of the
  transfer test was kept. *The rank part holds:* the rank correlation of Spearman is 0.83 over
  the 62 formulations (95 % interval 0.72 to 0.90). A simulation without any bias but with the
  scatter of one start of 24 % would reach 0.83, so the rank is at that limit. *The level part
  holds:* the geometric mean of the ratio of the 61 formulations other than the reference is
  0.78, inside the range 0.59 to 1.02 of the series. The ratios of single formulations run from
  0.38 to 1.88. In three bands of molality the rank correlation is 0.76 (25 formulations below
  0.7 mol/kg), 0.68 (11 formulations from 0.7 to 1.4) and 0.84 (26 formulations of 1.4 or
  more), and the geometric mean of the ratio is 0.76, 0.76 and 0.80. The rank correlation of the
  ratio with the molality is 0.14, so the factor of 0.7 does not depend much on the
  concentration. Within one composition (20 compositions have two or more molalities) the
  simulation moves the conductivity in the direction of the measurement in 14 of 20: this
  reading is weak. By solvent the geometric mean of the ratio is lowest for DEC (0.61, 15
  formulations) and PC (0.68, 19) and highest for DMC (0.89, 19) and EC (0.86, 34).
  *What this does not say.* The exponent of the cation is below 0.8 for 18 of the 62 boxes, 17
  of them at 1.4 mol/kg or more, so the boxes of high concentration are too short at 4 ns.
  If all 18 conductivities changed by a factor of 0.6 or 1.5, the geometric mean would be 0.67
  or 0.88, still inside the range. Their runs of 20 ns, about 1.5 hours each on this desktop,
  were not made. *A noisy start.* The first Colab box repeats a desktop box (EC:EMC 5:5 at 1.21
  mol/kg). The two cards give different trajectories from the same input. D+ differs by 4 % and
  D- by 7 %, but the conductivity is 0.445 +/- 0.083 S/m on the desktop and 1.136 +/- 0.293 S/m on
  Colab: a factor of 2.6, with the largest difference of any pair so far. With that pair among
  the seven pairs of two starts, the scatter of one start in the logarithm of the conductivity
  is 33 % and not 24 %, and the rank correlation that a simulation without any bias would reach
  is 0.74. Replacing the desktop value by the Colab value, or by the mean of the two, changes the
  rank correlation and the geometric mean by about 0.01, and both verdicts
  stay. The label of one formulation is therefore uncertain by a factor of about 1.4 (one
  standard deviation), and a model fitted on 62 of them has to be fitted with that noise.
  *Gate (b) (21 November 2026)* (`benchmarks/run_labelmodel.py`, 8 tests in
  `tests/test_labelmodel.py`, the manual under *Gate (b): a model of the simulated label*). The
  question: can a model give the label of a solvent mixture that it has not seen? The data are
  the 62 labels. The description is the ensemble of shells of BT5. The folds hold out whole
  solvent mixtures and are repeated with five seeds. The models are Gaussian processes with the
  kernel and the ridge chosen inside each fold. The reading of the gate was fixed before the
  runs: for the model `shells-free`, the standardised error between 0.8 and 1.25, and a
  paired interval above zero against the Nernst-Einstein reference. *On the diffusion
  coefficient the gate holds as read:* the standardised error is 1.19 and the model is ahead of
  the reference by 0.136 in the natural logarithm (95 % interval 0.087 to 0.191). *On the
  conductivity it does not:* the difference is -0.028 (-0.085 to +0.025). *But the gate is
  a low bar, and the shells add nothing.* The reference is a straight line on the measured
  conductivity, and it is poor for the diffusion coefficient (mean absolute error 0.246). The
  composition alone (the molality and the solvent fractions) predicts the diffusion
  coefficient of a new mixture to 0.045 in the logarithm, which is about 5 %, against 0.110
  for the shells and 0.154 for the framed shells. The composition is better than the shells by
  0.066 (0.049 to 0.084). The error of 0.045 is as small as the scatter of one start
  (7 %, from six pairs of starts), so the diffusion coefficient of these 62 labels is a smooth
  function of the composition and the molality. For the conductivity no model beats the others
  clearly (composition 0.298, reference 0.284, shells 0.312), because its label scatters by 24 %.
  *What the simulation adds.* For the measured conductivity of a new mixture the composition
  alone has an error of 0.148, the simulated conductivity alone 0.215, and both together 0.137.
  The gain of the simulation over the composition is +0.011 (-0.008 to +0.031), which includes
  zero. *What this means.* Within the 22 mixtures of CALiSol-23, the simulated diffusion
  coefficient is predicted from the composition without more simulation, and the shells are not
  needed. A new mixture far from those, another salt, or a property that the composition does
  not determine would need the simulation again. The label still carries the error of gate (a),
  which is not met, and it has the ideal-solution form without the thermodynamic factor.
  *Gate (c) (21 November 2026)* (`benchmarks/run_cellgate.py`, 9 tests in
  `tests/test_cellgate.py`, the manual under *Gate (c): the capacity of the cell*). The
  composition model of gate (b) was fitted to the 59 formulations of the other 21 mixtures,
  with every formulation of EC:EMC 3:7 held out. It predicted the diffusion coefficient of the
  cell's electrolyte at 10 concentrations from 0.1 to 3.0 mol/L, with the measured
  thermodynamic factor. The cell of MS9 (the full model) was run with the measured function
  multiplied by the ratio of the predicted to the measured value. The label is made at 298 K, so
  the temperature dependence is that of the measured function, and the cold cells test the
  level only. The reading was fixed before the cell was run: one standard normal number z drives
  the draws, the 95 % interval is the capacity at z = -1.96 and +1.96, the truth is the cell
  with all four transport parameters as measured, and the gate holds if the interval holds the
  truth under all eight conditions. The ratio of the predicted to the measured coefficient is
  0.32 at 0.1 mol/L, 0.76 at 0.5, 1.05 at 1.0, 1.26 at 2.0 and 1.58 at 3.0, the pattern of gate
  (a). *The gate does not hold.* The interval holds the truth under 6 of 8 conditions: all four
  at 298 K, and 263 K and 253 K at 1C. It misses at 263 K and 1.5C (truth 3.51 A.h, interval
  2.06 to 3.36) and at 253 K and 1.5C (truth 2.41, interval 1.22 to 2.14), the two cold
  conditions at the faster rate, where the plan expected the electrolyte to be exhausted. The
  interval is useful (narrower than 5 % of the published capacity) under 3 of 8: 298 K at 1, 1.5
  and 2C. At 298 K and 2.5C the interval, 3.85 to 4.66 A.h, holds the truth of 4.61, while the
  published cell with its constant coefficient gives 3.68 and misses by 0.93 A.h. So at room
  temperature the prediction is better than the published constant, and in the cold at the
  faster rate it is not good enough. *The label's own error.* The model predicts the simulation
  and not the measurement, and the simulation is 0.3 to 1.6 times the measured coefficient. The
  deviation of that ratio over the six concentrations is 0.54 in the logarithm. With it added,
  the interval holds the truth under all 8 conditions, but it is as wide as 0.2 to 4.6 A.h and
  of no use. *What this says.* The chain from the composition to the capacity works at room
  temperature up to 2C, and it is limited by the label (gate (a)), not by the model. In the cold
  at the faster rate no label of this kind can serve, as the tolerance stage said.
  *Next, in this order:* BT11, the thermodynamic factor, because the label is needed in the form
  that the cell reads, and the pilot says that the large boxes are not worth starting before the
  correction for the closed box is read; the 20 ns runs of the 17 boxes of high concentration
  only if a later step needs them (about 25 hours on this desktop, or about 30 compute units on
  Colab).

* **BT10. The cation transference number.** Two different quantities carry this name. The cell
  model reads the one counted against the motion of the solvent, which includes the correlated
  motion of the ions: a cation and an anion that move together carry no current. The ratio of
  the self-diffusion coefficients, D₊ / (D₊ + D₋), ignores that correlation. It comes from the
  trajectories of BT9 at no further cost and is the first *reference of its own*. The second is
  the fraction of the sampled shells that hold the anion, which `composition_table` in
  `cmfqsar/shells.py` already counts. That fraction is the one-number version of what a field of
  the shell could be measuring. It is also the reason to expect that the shell ensemble holds
  information on this property: pairing of the ions lowers the transference number, and pairing
  is visible in a static shell. *Labels:* the Onsager transport coefficients, from the
  correlations of the collective displacements of the cations and the anions. They give the
  conductivity and the transference number together, so the conductivity from the same
  calculation is tested against CALiSol-23 under rule 2. These correlations converge much more
  slowly than a self-diffusion coefficient, because a box gives one sample of a collective
  displacement and one sample per ion of a single-ion displacement. Rule 3 therefore decides
  whether the item can be afforded on this machine. The measured reference is itself uncertain:
  the study calls its values less precise below 20 degrees Celsius, and its fitted function is
  negative from 0 degrees down. *Gate:* (a) the tolerance of rule 1 is narrower than the
  difference between the published constant and the measured function; if it is not, the
  constant is enough and the item ends; (b) the simulated number agrees with the measured
  function at 298 K inside the uncertainty the study states; (c) a model is ahead of the
  constant, of the self-diffusion ratio and of the ion-pair fraction on held-out compositions,
  by more than the interval of plan rule 4. Size: large.
  *What the tolerance stage says (rule 1).* The item ends for a cell at room temperature and
  stays open for a cold one. At 298 K the published constant costs at most 0.8 % of the
  capacity, and the tolerated shift at 5 % is -0.13 or wider. In the colder cells the constant
  costs 2.4 % at 263 K and 1C and 8.0 to 9.5 % under the other three conditions, where the
  tolerated shift is 0.03 to 0.06 either way. The reference in the cold is the value at 293 K,
  so that verdict compares two assumed values. What a cold cell needs first is therefore a
  value at its own temperature and not a model. The ratio of the self-diffusion coefficients
  from the trajectories of BT9 gives one at no further cost.
  *A free pilot (21 November 2026), the transference number from the stored boxes*
  (`benchmarks/run_onsager.py`, 7 tests in `tests/test_onsager.py`, the manual under *A pilot
  for the transference number*). The Onsager coefficients in the frame of the solvent were read
  from the stored centres of the boxes of BT9, with the slopes in the window of the conductivity
  of BT9. The share of the current that the cations carry is (L++ - L+-) / (L++ + L-- - 2 L+-).
  The tests check three exact cases: independent ions give the ratio of the self-diffusion
  coefficients (averaged over 24 boxes), ions that move as pairs carry no current, and a motion
  common to all molecules changes nothing. The conductivity from the same charge displacement
  equals that of BT9 to six digits. The reading was fixed before the boxes were read: the number
  is usable at room temperature if one start of 4 ns scatters by at most 0.05 in t+. *It does
  not.* The scatter of one start, from the two starts of the six concentrations, is 0.136, and
  the block errors are 0.07 to 0.24. The values of the 62 boxes run from 0.04 to 0.69, a spread
  that is the size of their error, and their rank correlation with the self ratio is -0.18. The
  two boxes of 20 ns are better: 0.372 +/- 0.032 at 1.13 mol/L and 0.309 +/- 0.079 at 3.0
  mol/L. With an error that falls as the square root of the time, a scatter of 0.05 needs about
  7 times the 4 ns, so about 30 ns per box, 2 hours of this graphics card. *The level.* The self
  ratio is 0.36 to 0.48 in all boxes (standard deviation 0.02) and does not fall with the
  concentration, while the measured number falls from 0.37 at 0.1 mol/L to 0.11 to 0.15 above 1.5
  mol/L. At 1.13 mol/L the long run gives 0.37 and the measured number is 0.20. So the
  simulation, with the charges of the ions multiplied by 0.7, does not reproduce the measured
  fall, and the pilot cannot say whether the correlations of the ions matter, because the
  difference of the Onsager number from the self ratio (-0.16 on average, standard deviation
  0.12) is the size of the scatter. *Verdict.* A label for the transference number is possible
  with about 30 ns per box (about 12 to 15 hours for EC:EMC 3:7 at six concentrations, about 50
  hours for 22 mixtures), and nothing in the pilot says that it would agree with the
  measurement. At 298 K the tolerance stage says that the published constant is enough, so the
  item needs this only for the cold cells, where it needs a value at their own temperature and
  runs that are several times longer. It is not started.

* **BT11. The thermodynamic factor.** This is an equilibrium property and not a transport
  coefficient: it says how far the salt is from an ideal solution at each concentration. It
  enters the cell model twice, in the diffusion coefficient of BT9 and in the potential of the
  electrolyte. *Reference of its own:* the constant 1 of an ideal solution, which is what the
  published cell uses, and the limiting law of Debye and Hückel, which needs only the
  permittivity of the solvent mixture and holds at low concentration. *Labels:* the
  Kirkwood–Buff integrals of the radial distribution functions of the simulated boxes, with the
  correction for the finite box. These integrals are known to converge slowly and need boxes
  several times the size of those of BT5, so rule 3 applies here most of all. What the program
  already has on the same physics is the binding and desolvation energies of BT4 and the
  ion-pair fraction of BT10: they describe the ion–solvent and ion–ion interactions that set
  the activity coefficient. Whether they predict it is the question of this item and not an
  assumption, and both enter as descriptors beside the fields. *Gate:* (a) the tolerance of
  rule 1 is narrower than the difference between the constant 1 and the measured function; if
  it is not, the constant is enough and the item ends; (b) the simulated factor agrees with the
  measured function at 298 K inside the uncertainty the study states; (c) a model is ahead of
  the constant, of the limiting law and of the linear regression on the concentration on
  held-out compositions, by more than the interval of plan rule 4. Size: large.
  *What the tolerance stage says (rule 1).* For its own term in the cell model the constant 1
  is enough at room temperature, where it costs at most 2.2 % of the capacity. It costs 3.3 to
  4.5 % at 263 K and 10.3 % at 253 K and 1C. The larger use of this item is as an input of BT9:
  the Nernst–Einstein value is 3.1 times below the diffusion coefficient of the reference
  without the thermodynamic factor and 1.4 times below with it. The item is therefore judged
  first by what its factor does to the diffusion coefficient of BT9.
  *A free pilot (21 November 2026)* (`benchmarks/run_kbpilot.py`, 5 tests in
  `tests/test_kbpilot.py`, the manual under *A pilot for the thermodynamic factor*). The boxes
  of BT9 store the centre of every molecule once per picosecond for 4 ns. The pilot counts the
  molecules in cubes of 1/4, 1/3 and 1/2 of the side and takes the factor from the covariance
  of the counts, with no radial distribution function. The definition has two exact limits that
  the tests check: independent ions give 1, and ions in pairs give 1/2. *A signal exists.* One
  start scatters by 4 % in the logarithm of the factor with the cube of 1/4 (6 pairs of
  starts), and by 21 % with the cube of 1/2. Over the 63 boxes of the 62 formulations (the
  reference electrolyte has two starts) the factor runs from 0.68 to 1.83 with a standard
  deviation of 0.24, and its rank correlation with the molality is +0.82. *The level is
  wrong.* In the six concentrations of the series the mean of two starts is 0.95, 1.03, 1.40, 1.51, 1.53 and 1.41 from 0.1 to 3.0 mol/L, and the measured function is
  0.54, 1.35, 2.37, 2.92, 3.81 and 6.74. The simulated factor stops rising above 1.1 mol/L
  while the measured one keeps rising. *The factor on the charges moves it the wrong way for
  a simple explanation:* at the reference electrolyte the factor is 0.92 with whole charges,
  0.91 to 1.07 with 0.8 (six boxes) and 1.21 with 0.7 in the box of 250 molecules. Whole
  charges bind the ions together more and give a factor below 1, while the measured one is
  2.37. The cube changes the value by up to 0.4 in some boxes, and the closed box is not
  corrected, so the level is indicative only. *The definition of the measured factor, read in
  the paper.* Equation 5 of the paper of Landesfeind and Gasteiger (the PDF was read on 21
  November 2026) defines the factor as 1 + d ln f / d ln c, where f is the mean molar activity
  coefficient. There is no term for the motion of the solvent, so the pilot and the measured
  function are the same quantity. The authors also say that the factor is 1 at infinite
  dilution and falls at first (Debye-Hueckel), and that their values for LiPF6 in EC:EMC 3:7
  at 0.1 mol/L (1 to 2.2 in their figure) are erroneous, which they put down to a poor
  passivation of the lithium electrodes. The authors thus consider the data at this
  concentration unreliable, so the value of 0.54 at 0.1 mol/L in the function that the program
  reads is not a reference, and the pilot value of 0.95 there agrees with the limit of 1. From 1.1 mol/L the measured values are 2.4 to 6.7 and the
  pilot values 1.4 to 1.5. *Weaker charges (21 November 2026).* Two more boxes of 1,000
  molecules at the reference concentration were simulated with the charges of the ions
  multiplied by 0.6 and by 0.5 (`charge_0p6` and `charge_0p5` of `run_diffusion.py`, 18
  minutes each, 4 ns). With the cube of 1/4 the factor is 1.51 and 1.48, against 1.41 at 0.7
  (the box of the series) and 0.92 to 1.07 at 0.8 and above. So it rises from whole charges to
  0.7 and then stays near 1.5, and the measured 2.37 is not reached. With the cube of 1/2 the
  values are 1.74 and 2.03, but that cube is the one where the closed box matters most, and it
  is not corrected. *Verdict.* The boxes of 4 ns and 1,000 molecules show a reproducible trend
  with the concentration and not the level, and weaker charges do not close the gap. On this
  evidence the large boxes of the plan are not worth starting. If the item is resumed, the
  correction for the closed box comes first, and it needs the paper that gives it.

* **BT12. The activation energy of charge transfer at an electrode.** The exchange-current
  density is the rate of the charge-transfer reaction at the surface of an electrode particle at
  equilibrium, per unit of area. The Butler–Volmer equation of the cell model takes it as an
  input and does not give it. MS9 does not predict it: it enters as a factor with a 95 %
  interval of a factor of 10. Its absolute value is not a target this program can have, for
  three reasons. It is a property of an interface whose atomic structure is not known, because
  a surface film covers the electrode. A measurement gives a current for a whole electrode, and
  the active area of a porous electrode is not known, so published values for one material
  differ by about a factor of 10. And an error of 0.06 eV in a barrier is a factor of 10 in a
  rate at room temperature. The *activation energy* of the same reaction does not have the
  second fault. It is the slope of the logarithm of the charge-transfer resistance against the
  inverse temperature (an Arrhenius plot), and the resistance is read from an impedance
  spectrum. The unknown area multiplies the resistance at every temperature alike, so it does
  not enter the slope. The cell model has a place for the number. In the published set each
  exchange-current density carries an activation energy, 35 kJ/mol for the negative electrode
  and 17.8 kJ/mol for the positive one, and these two are the only parameters of the set that
  depend on temperature. The literature on charge transfer attributes a large part of this
  barrier to the removal of the solvent shell from Li⁺ at the surface (desolvation), and the
  solvation shell is the object that items BT4, BT5 and EC7 already build. That is the reason
  to expect a dependence on the electrolyte that a field of the shell can describe. It is a
  hypothesis of the literature and not a result of this program.
  Of the four rules above, rules 1 and 4 hold here as written. Rules 2 and 3 do not apply,
  because no label is simulated: an electrode surface with its film cannot be simulated on this
  machine, so every label is a measurement.
  *The tolerance first (rule 1).* The response stage is run with the activation energy of each
  electrode changed over a fixed set of points around the published value, under the same
  eight conditions. The Arrhenius law of the set has its reference at 298.15 K, so at 298 K the
  activation energy changes almost nothing. In MS9's own run a factor of 10 on the
  exchange-current density itself moves the capacity only between 4.958 and 4.998 A.h. The
  question is therefore the four cold conditions. If the tolerated range at 263 K and 253 K is
  wider than the range of the measured values, the published constants are enough and the item
  ends there.
  *Reference of its own:* the constant of the published set; the mean of the collected values
  for the same electrode; a linear regression on the binding energy of Li⁺ with its first shell
  from BT4, which is the one-number version of the desolvation hypothesis; and the activation
  energy of the conductivity of the same electrolyte from BT5, which tests whether the two
  barriers are one property of the liquid.
  *Labels:* activation energies of the charge-transfer resistance, collected by hand from
  published impedance studies in which one electrode is measured in several electrolytes, or
  one electrolyte on several electrodes. The studies of the groups of Ogumi and Abe on graphite
  and of Xu on graphite and lithium titanate are the known starting points. Reviews quote 50 to
  70 kJ/mol for graphite with a film and about half of that where the ion enters together with
  its shell. These numbers are to be read from the papers themselves before any of them is
  used. The expected size is tens of values, not hundreds. Three properties of these labels
  decide the design. First, the film contributes to the measured barrier, and the composition
  of the film follows from the electrolyte, so a dependence on the solvent can be a dependence
  on the film. Second, laboratories differ in the cell, in the fit of the spectrum and in the
  temperature range, so values are compared inside one study first, as the corrosion series
  were compared inside one paper. Third, one system measured by two laboratories gives the
  repeatability. It is measured before any model, and no model can have an error below it.
  *Models:* the five fields of the optimised complex of BT4 in the frame of the cation; the
  ensemble of sampled shells of BT5 where the electrolyte is one of the 62 formulations or can
  be sampled in the same way; and the cation-probe field of the solvent molecule from EC7. The
  electrode enters as a task of the multi-task kernel of E1. The activation energy of the
  conductivity is one more task, with 62 labels where this target has tens. With so few labels
  the only model considered is Gaussian-process regression, which returns a standard deviation
  with every value.
  *Gate:* (a) rule 1 says that a cold cell needs a value better than the published constant;
  (b) the collected values for one electrode differ between electrolytes by more than the
  repeatability, because otherwise there is nothing to model and the mean is the answer;
  (c) with each study centred on its own mean, and with every electrolyte that contains one
  solvent held out together, a field model is ahead of the regression on the binding energy
  and of the composition model by more than the interval of plan rule 4, on repeated folds;
  (d) the deviation is calibrated (z rms near 1), and in the stress stage of MS9 the predicted
  interval for 1 mol/L LiPF₆ in EC:EMC 3:7 holds the capacity that a measured activation energy
  for that electrolyte gives, if one is found.
  *What to expect, and what the item is not.* Four battery items in a row did not beat a
  composition descriptor on a property of the liquid, and on tens of labels the interval of
  plan rule 4 is wide. The likely result is that part (c) is not met, and that the regression
  on the binding energy or the mean is the model. The item then still gives what MS9 lacks: a
  value of the activation energy with a deviation that comes from data, in place of a spread
  that is stated. The item does not predict the exchange-current density itself. Its prefactor
  holds the active area and the film, and stays a stated spread. The item also does not test
  the Butler–Volmer form: the cell model fixes the transfer coefficient and the dependence on
  the state of charge. Size: medium, and most of it is reading papers. A paper that is not
  open is asked for and is not summarised from memory.
  *What the tolerance stage says (rule 1), run 13 November 2026*
  (`benchmarks/run_cellmodel.py --stage exchange`, 3.5 minutes; `arrhenius_factor`,
  `activation_shift` and `ActivationEnergy` in `cmfqsar/cellmodel.py`; files
  `tolerance_exchange_*.json` and a section of `table.md` in
  `benchmarks/results/cellmodel/`; 11 tests in `tests/test_cellmodel.py`). The item ends for a
  cell at room temperature. For a cold cell it stays open, with a requirement that is not
  strict. The cell holds the measured electrolyte. The exchange-current density of one
  electrode at a time was multiplied by 17 factors from 0.001 to 100, and the full model was
  run once per factor under the eight conditions. The cell is run at one temperature, so a
  factor on the exchange-current density is also a shift of its activation energy, and a test
  checks that the two give the same run.
  *The exchange-current density itself is not a sensitive parameter of the discharge
  capacity.* For a capacity that may move by 5 %, either electrode tolerates every factor that
  was run from 100 down to 0.05 under every condition, except the negative electrode at
  253 K, where the model does not start the discharge below a factor of 0.10. An end of that
  kind is a limit of the solver and not of the cell. The stated spread of MS9, a
  factor of 10 either way, changes the capacity by -3.6 to -0.7 % on the low side and by +0.1
  to +2.8 % on the high side, so it is inside 5 % under every condition. For 1 % the tolerated
  factor is about one half to two in the cold cells and at 2.5C. For comparison, the same cold
  cells need the salt diffusion coefficient of BT9 within 4 to 10 %.
  *The activation energy: what a cold cell tolerates.* For 5 % the activation energy of one
  electrode may be higher than the published one by 32 kJ/mol or more (negative electrode at
  253 K, the solver limit) up to 65 kJ/mol (positive electrode at 263 K), and lower by every
  value that was run. The tolerated deviation is 16 to 33 kJ/mol. For 1 % the tolerated shift
  is 9 to 15 kJ/mol upwards and the tolerated deviation 5 to 8 kJ/mol.
  *Stated activation energies in place of the published ones.* With 60 kJ/mol on the negative
  electrode in place of 35, the cold cell loses 1.8 to 2.6 % of its capacity. With 50 kJ/mol on
  the positive electrode in place of 17.8, it loses 2.2 to 3.4 %. With the same value on both
  electrodes it loses 3.4 to 5.1 % at 50 kJ/mol, 5.2 to 7.8 % at 60 kJ/mol and 7.1 to 10.4 % at
  70 kJ/mol, and at 253 K and 1.5C the discharge with 70 kJ/mol is not usable.
  *The verdict on gate (a).* It depends on the values that the papers give, which have not
  been read yet. If the range that reviews quote is right, 50 to 70 kJ/mol, the published
  constants are inside the 5 % tolerance for each electrode alone and outside it for the two
  together. A cold cell then needs a measured activation energy for each electrode, to within
  about 15 kJ/mol. The mean of the collected values for an electrode gives that, if the
  repeatability between laboratories is better than 15 kJ/mol. A model of the dependence on
  the electrolyte is needed only if the electrolytes differ by more than that. So the next
  step is the collection of the labels and the repeatability, parts (a) and (b) of the gate,
  and no model before both are known.
  *Two limits.* The stage reads the discharge capacity down to 2.5 V and nothing else. Charge
  transfer lowers the voltage of the cell, so it changes the energy and the power more than
  the capacity, and it is one of the things that decide whether lithium is plated when a cold
  cell is charged. None of these was run. And in three of the four cold conditions a factor of
  100 on the negative electrode lowers the capacity by 0.9 to 3.2 %, where a faster reaction
  was expected to raise it. This was not examined.
  *The labels, first collection, 13 November 2026* (`examples/charge_transfer/` with its
  README, `benchmarks/run_charge_transfer.py`, `benchmarks/results/charge_transfer/table.md`,
  10 tests in `tests/test_charge_transfer.py`). The table holds 57 values from 12 studies. A
  value is *primary* when it was read in the paper that measured it: 37 values, from three
  open-access papers (Jow 2018, Keefe 2019, Keefe 2020, all CC BY 4.0) and one open proceedings
  paper (Doi 2004). It is *secondary* when it was read in a paper that cites it: 20 values,
  from the review of Jow 2018 and from a table of Keefe 2019. Nothing was written from memory.
  The eight papers behind the secondary values are behind a paywall and have not been read.
  *Part (a) of the gate is met.* In carbonate electrolytes with a formed film, the mean is
  60.0 kJ/mol for graphite (16 values, standard deviation 5.6) and 69.4 kJ/mol for layered
  oxides (11 values, standard deviation 12.6). The cell set holds 35 and 17.8 kJ/mol, which is
  25 and 52 kJ/mol lower. With 60 kJ/mol on both electrodes the tolerance stage gives a loss of
  5.2 to 7.8 % of the capacity in the four cold conditions, so the published constants are
  outside the 5 % tolerance. The value of 50 to 70 kJ/mol that this entry quoted from memory
  is confirmed for graphite by the papers that were read.
  *Part (b) of the gate depends on what is varied.* Five studies measured the reference
  system, graphite with a formed film in a carbonate electrolyte with ethylene carbonate and
  no additive. Their values are 55 to 68 kJ/mol, with a standard deviation of 5.2 kJ/mol. That
  is the repeatability, as an upper estimate, because the studies differ in the salt and in
  the second solvent. Against it: a change of solvent where there is no film changes the value
  by 27 kJ/mol on lithium titanate (propylene carbonate 64, EC:DMC 54, dimethyl carbonate 37)
  and by 38 kJ/mol at a solid electrolyte (DMSO 69.9, propylene carbonate 57.3,
  fluoroethylene carbonate 31.5). Both are secondary values. An additive changes it by 11
  kJ/mol on graphite and by 39 kJ/mol on the NCA cathode in one study, where the two highest
  cathode values are called inaccurate by the paper itself. Cycling lowers the value on
  graphite by about 10 kJ/mol (0.59 to 0.48 eV in one study). So the solvent is a signal
  several times larger than the repeatability, and an additive on graphite is not.
  *What this decides.* For a cell with a carbonate electrolyte the model is not needed: the
  mean of the collected values for each electrode is known to 6 to 13 kJ/mol, which is inside
  the 15 kJ/mol the cold cell needs, and it should replace the constants of the cell set. A
  model of the dependence on the electrolyte has a purpose only across classes of solvent
  (carbonates, ethers, DMSO, fluorinated solvents, concentrated electrolytes), and for that
  the table holds seven values measured where there is no film, all of them secondary. Part
  (c) of the gate cannot be tested on that. *Next:* read the eight cited papers and the two
  that hold more solvents (Xu 2010; Sawayama 2025, which is open but whose values are in a
  figure and in its supporting information), then decide whether the number of solvents is
  enough for part (c). One finding of the literature works against the hypothesis of this
  item and is recorded as such: in a cell, the two electrodes share one electrolyte and still
  have different activation energies (graphite about 67 against LiFePO4 33 kJ/mol in one
  cited study), so the film and the electrode, and not only desolvation, set the barrier.
  *The labels, second reading, 14 November 2026* (14 tests). The eleven papers that the first
  collection could not read were supplied as files, and all were read. The table now holds 90
  values from 16 studies. 88 are primary and 2 are secondary: two values of Yamada, Sagane
  2009 that a table of Ishihara 2014 cites. Every secondary value of the first collection was
  checked against its own paper, and two differ from it. For graphite in 1 M LiClO₄ in EC:DMC
  1:1 the paper of Yamada 2009 gives 58 kJ/mol; the 55 kJ/mol of the review belongs to EC:DMC
  1:9. For the film formed with vinylene carbonate the paper gives 56 kJ/mol and not 0.60 eV.
  Four papers print most of their values only inside a figure (Xu 2007, Xu 2010, Abraham 2006,
  Abraham 2008). One paper does not print them in the article: the five values of Sawayama
  2025 were read from the image of its figure, to about 1 kJ/mol.
  *Parts (a) and (b) with the values that were read.* Five studies of the reference system
  give 56.0 to 68.5 kJ/mol, with a mean of 59.7 and a standard deviation of 5.0 kJ/mol. With a
  formed film in a carbonate electrolyte the mean is 61.7 kJ/mol for graphite (18 values,
  standard deviation 6.1) and 68.0 kJ/mol for layered oxides (12 values, standard deviation
  13.0). That is 26.7 and 50.2 kJ/mol above the constants of the cell set. Part (a) stays met,
  and the conclusion for a carbonate electrolyte stays: the mean per electrode is inside the
  15 kJ/mol that a cold cell needs. Part (b) is met for a change of the class of solvent, and
  now on primary values. A *series* is a set of values of one study that share the electrode
  and the film and differ in the solvent. Inside a series the solvent changes the value by
  27 kJ/mol on lithium titanate (Ishihara 2014), by 38 kJ/mol at a solid electrolyte (Abe
  2005), by 29 kJ/mol on graphite in concentrated electrolytes (Sawayama 2025) and by 15 to
  18 kJ/mol in four more series. The repeatability is 5 kJ/mol.
  *Part (c): whether the solvents are enough.* The table holds 10 series with 36 values. They
  hold 13 single solvents, and 5 of these were measured in two or more series: DMC, propylene
  carbonate, THF, acetonitrile and water. That is enough to run the test of part (c) once.
  With each series centred on its own mean, 26 independent differences remain, and holding
  out one solvent at a time gives 13 groups. It is not enough to separate a field model from
  the regression on the binding energy, for three reasons that the papers themselves give.
  First, only one pair of solvents was measured in more than one series, DMC against EC:DMC
  1:1, and the series do not agree on it. DMC is lower by 17 kJ/mol on a thin film of lithium
  titanate (Ishihara 2014) and by 18 kJ/mol on graphite with a film formed in EC:DMC (Yamada
  2009). It is lower by 1.4 kJ/mol on a composite electrode of lithium titanate (Xu 2010) and
  by 4 kJ/mol on graphite with another film. So two laboratories measured the same pair on
  the same electrode material with no film, and their results differ by 16 kJ/mol. That is
  three times the repeatability of the reference system and as large as the effect.
  Second, the value of one solvent moves between the series as much as the solvents differ
  inside a series: propylene carbonate gives 46 to 64 kJ/mol in four series, acetonitrile 26
  and 44 kJ/mol, and DMC 32 to 52 kJ/mol. The electrode, the film and the concentration of
  the salt set the level, so only differences inside a series can be modelled.
  Third, the largest series of single solvents (Sawayama 2025, five solvents) is described
  by its authors with a linear regression on the calculated binding energy of Li⁺ with one
  solvent molecule. That is the one-number reference of this item. And in the series of
  Chekushkin 2021 on LiMn₂O₄ the order of the solvents does not follow their solvating
  strength, as that paper states: water gives the lowest value.
  *What this decides.* The expectation of this entry stands: part (c) is not likely to be
  met. If the item is continued, the next step is the reference alone: the regression of the
  centred values on the binding energy from BT4 for the 13 solvents, with one solvent held
  out at a time. A field model is worth building only if that regression leaves an error
  inside the series that is clearly above the repeatability of 5 kJ/mol. Still to be read:
  Yamada, Sagane 2009, and the supporting information of Sawayama 2025.
  *The reference regression, 14 November 2026* (`--stage binding` and `--stage regression` of
  `benchmarks/run_charge_transfer.py`; `binding.json`, `regression.json` and sections of
  `table.md` in `benchmarks/results/charge_transfer/`; 28 tests). The regression on the
  binding energy was run. It describes the solvents that hold the ion with one atom. It fails
  for the two solvents that wrap the ion. And it leaves almost nothing that a field model of
  the solvent could be shown to add.
  *The binding energy.* The binding energy of Li⁺ with one molecule was computed for the 13
  single solvents, from the complexes that the builder of BT4 makes. GFN2-xTB, the method of
  BT4, is not accurate enough across classes of solvent: against the 11 values that the papers
  of the table give, its correlation is 0.80 and the standard deviation of the difference is
  22 kJ/mol. So ORCA gave the values: the energy with B3LYP-D3 and the def2-TZVPP basis set,
  at a geometry optimised with B97-3c from the GFN2-xTB complex of lowest energy. Against the
  same 11 values the correlation is 0.94. It is 0.99, with a standard deviation of the
  difference of 6.4 kJ/mol, when the one solvent with two ways of binding is left out. That
  solvent is 2,2,2-trifluoroethyl acetate. Its complex of lowest energy has a contact of the
  ion with a fluorine atom and binds with 207.5 kJ/mol; the complex with one oxygen atom
  alone binds with 177.3 kJ/mol, and the value of its paper agrees with the second one. The
  ORCA build of this machine runs on one core, so the three species of more than 20 atoms
  keep the GFN2-xTB geometry. On the 11 smaller solvents that changes the binding energy by
  -1.9 kJ/mol on average and by 5.8 kJ/mol at most. The polyether of Xu 2010 is given with a
  molar mass of 222 and no formula; it was computed as tetraethylene glycol dimethyl ether.
  The stage took 31 minutes with eight ORCA processes side by side.
  *The regression* has one slope for all series and one intercept for each series, so it
  describes only differences inside a series. Every solvent is held out once, with every
  mixture that holds it. The reference is the mean of the other values of the series. The
  error is the mean absolute error of the held-out values. The gain has a 95 % interval from
  a bootstrap over the held-out solvents (rule 4). The last column exchanges the binding
  energies at random between the solvents, 2,000 times.

  | Points of the regression | Values | Solvents | Error of the series mean, kJ/mol | Error of the regression, kJ/mol | Gain, 95 % interval | Exchanges that do as well |
  |---|---:|---:|---:|---:|---|---:|
  | single solvents | 20 | 13 | 16.6 | 17.1 | -0.5 [-6.8, +3.3] | 34.1 % |
  | single solvents, without the two that wrap the ion | 18 | 11 | 17.9 | 10.3 | +7.6 [+0.2, +13.2] | 0.0 % |
  | single solvents and mixtures | 38 | 13 | 12.0 | 14.3 | -2.3 [-6.6, +1.5] | 80.3 % |
  | the same, without the two that wrap the ion | 36 | 11 | 13.4 | 7.0 | +6.4 [+4.2, +9.2] | 0.1 % |
  | single solvents, binding energies of the papers | 12 | 8 | 15.0 | 10.3 | +4.7 [+0.7, +9.5] | 0.9 % |

  With all 13 single solvents the regression is no better than the mean of the series. The
  reason is the two solvents that wrap the ion with several oxygen atoms, diglyme and the
  polyether. Their binding energies are 363 and 488 kJ/mol, against 155 to 250 kJ/mol for the
  others, and their activation energies are inside the range of the others. For the polyether
  the regression predicts 97.5 kJ/mol, and the measured value is 50.2. Without these two the
  regression is better than the mean. The slope is 0.56 kJ/mol of activation energy per
  kJ/mol of binding energy, and the correlation inside the series is 0.87. A mixture takes
  the binding energy of its most strongly binding solvent. The binding energies that the
  papers give lead to the same result on the 8 solvents that they cover.
  *What is left for a field model.* The error of the regression, 7 to 10 kJ/mol, is above the
  repeatability of 5 kJ/mol. But five solvents were held out in two or more series, and the
  errors for one solvent differ between its series: for DMC the regression is 10 kJ/mol too
  low in one series and 11 kJ/mol too high in another. A better model of the solvent moves
  both errors by the same amount. On these 12 values the regression has an error of
  11.3 kJ/mol, and no model of the solvent alone can have less than 10.4 kJ/mol. With the
  mixtures the two numbers are 7.5 and 6.6 kJ/mol on 21 values. So a better description of
  the solvent can gain about 1 kJ/mol where it can be checked, and the interval of rule 4 on
  a gain is several kJ/mol wide on these labels.
  *The verdict.* Part (c) of the gate is closed without a field model, because it cannot be
  met on these labels. Part (d) is not run, because no Gaussian process is fitted. The item
  gives MS9 two things. For a carbonate electrolyte it gives the mean per electrode with its
  deviation: 61.7 ± 6.1 kJ/mol for graphite and 68.0 ± 13.0 kJ/mol for layered oxides, in
  place of 35 and 17.8 kJ/mol. For another solvent that holds the ion with one atom it gives
  the regression, with a held-out error of 7 to 10 kJ/mol. That is inside the 15 kJ/mol that
  a cold cell needs; the mean of the series alone has 13 to 18 kJ/mol. The regression must
  not be used for a solvent that wraps the ion.
  *A hypothesis that the result suggests, and that is not tested.* The two solvents that wrap
  the ion and the ester with a fluorine contact are all predicted too high. That is what one
  expects if the barrier follows the binding of the last atom that leaves the ion, and not
  the binding energy of the whole molecule. The same values suggested this, so they cannot
  test it.
  *Limits.* The binding energy is an electronic energy of one molecule in the gas phase, with
  no thermal correction and no second solvent molecule. The 13 solvents come from 7 series
  of 2 to 5 single solvents, on different electrodes and with different salts. The exclusion
  of the two wrapping solvents was fixed before the regression was run, but for a reason
  that the regression then confirmed, so the gain of 6 to 8 kJ/mol holds for solvents with
  one donor atom only.
  *The labels, third reading, 14 November 2026.* The two documents that were still unread
  were supplied as files and were read. The supporting information of Sawayama 2025 does not
  print the five activation energies either, so they stay values read from the figure. It
  gives the temperatures (278 to 338 K), the electrode, the method and the composition of
  each electrolyte, and these are now in the rows. The paper of Yamada, Sagane 2009 gives the
  two values that Ishihara 2014 cites, 51 kJ/mol for EC:DMC 1:1 and 32 kJ/mol for DMC, and
  two more: 53 kJ/mol for EC:DMC 1:9 and 48 kJ/mol for EC:DMC 1:14. The table now holds 92
  values from 16 studies, and every value was read in the paper that measured it. The 10
  series hold 38 values. One file of the Kyoto University repository is still unread.
  *What the new rows change.* The second reading found one pair of solvents in more than one
  series. There are now three. For DMC against EC:DMC 1:1 a fifth series is there: at the
  solid electrolyte DMC is lower by 19 kJ/mol. The lithium titanate thin film gives 17 and
  graphite gives 18 kJ/mol, so three series on three different solids agree to 2 kJ/mol. All
  three come from one group of authors. The composite electrode of Xu 2010 gives 1.4 kJ/mol
  and graphite with another film gives 4 kJ/mol, so the disagreement of the second reading
  stays. DMC against EC:DMC 1:9 gives -15 and -21 kJ/mol in two series, and EC:DMC 1:1
  against 1:9 gives +3 and -2 kJ/mol. The amount of EC changes little: 51, 53 and 48 kJ/mol
  for 1:1, 1:9 and 1:14. The authors conclude from this that the removal of the last solvent
  molecule sets the barrier. The regression makes the same assumption for a mixture, which
  takes the binding energy of its most strongly binding solvent. The regression was run
  again. Its two rows for single solvents do not change, because no row with a single
  solvent changed. Its two rows with mixtures change by 0.3 kJ/mol or less, and the table
  above gives them as they are now. The verdict does not change.
  *The labels, fourth reading, and what is published already, 14 November 2026.* The
  literature was searched for the three results of this item (2,595 papers that cite the 16
  studies, from OpenAlex, and the reviews they led to). None of the three is published in
  this form, and none is new as an idea. A review of the Kyoto group (Kondo, Abe, Yamada,
  ACS Appl. Mater. Interfaces 14 (2022) 22706) has three tables with 57 activation energies
  from 18 studies of that group, with no statistics; 5 of the 16 studies of this table are
  in it and 13 of its studies are not here. A fit of measured activation energies on
  computed de-solvation energies is published for four values of the same group (Okoshi and
  others, J. Electrochem. Soc. 160 (2013) A2160: slope 1.15, R² = 0.97, no validation). No
  paper says that the correlation fails for solvents that wrap the ion; single studies
  report the parts (Xu 2010, Yoshida 2011, Browning 2017 for Na⁺, Zhou 2025). About 40
  studies with measured values are not in the table yet. Seven papers were then supplied
  as files and read. Two of them gave rows. Fukutsuka 2010 (TANSO 245, 188) measured a
  carbon thin film with one surface film formed in EC:DEC in three electrolytes: EC:DEC
  60.2, propylene carbonate 71.2 and dimethyl sulfoxide 82.3 kJ/mol. Doi 2005
  (J. Electrochem. Soc. 152, A1521) measured three glassy carbon electrodes in EC:DEC and in
  propylene carbonate, and two of them with the crown ether 12-crown-4 added. The crown
  ether is an additive at half of the concentration of the salt, so those two rows are in
  no series. The other five papers gave no row: four measured no activation energy, and
  one prints one value and shows the rest in a figure. The table now holds 103 values from
  18 studies, in 14 series with 47 values. The file of the Kyoto repository is Yamada and
  others 2010 on SiO, and it is still unread.
  *What the fourth reading changes.* The repeatability and the means of the two electrodes
  do not change, because no new row is graphite or an oxide. Five pairs of solvents are now
  in more than one series. On one of them two series on different solids agree: dimethyl
  sulfoxide is above propylene carbonate by 12.6 kJ/mol at a solid electrolyte and by
  11.1 kJ/mol at the carbon film. The mixture EC:DEC needed the binding energy of diethyl
  carbonate, which ORCA gives as 207.8 kJ/mol, below the 220.4 kJ/mol of EC; the stage
  `binding` now has 15 solvents and 32 species (238 minutes of processor time). The
  regression was run again, and the new rows are a test of it, because they were read
  after its first run. The slope did not move: 0.559 became 0.556 for single solvents and
  0.491 became 0.498 with mixtures. Without the two solvents that wrap the ion, the
  held-out error is 17.2 kJ/mol for the mean of the series and 9.3 for the regression on
  20 values of single solvents (gain +7.9 [+0.9, +12.8]), and 11.5 and 6.0 on 45 values
  with mixtures (gain +5.5 [+3.9, +7.7]). With the two it gains nothing, as before
  (-0.4 [-6.3, +3.2] and -1.7 [-5.5, +1.3]). On the electrolytes held out in two or more
  series the regression has 9.5 kJ/mol and a model of the solvent alone at least 9.1
  (5.7 and 5.2 with mixtures). The verdict does not change, and the table above keeps the
  numbers of the run on 92 values.
  *A fifth reading, 16 November 2026.* Zabara 2024 (Electrochim. Acta 485, 144080) was read
  in the open copy of its university repository. It measured lithium metal in symmetric
  cells, in EC:DEC 1:1, EC:DMC 1:1 and EC:EMC 7:3, as assembled and after ten cycles, and
  prints the activation energy of the charge-transfer resistance in the legends of its
  Figures 4 and 6: 68.7, 67.6 and 69.5 kJ/mol as assembled, and 47.9, 47.7 and 64.4 kJ/mol
  after ten cycles. These six values are rows (class `lithium metal`, two series). Its
  Li/LiMn2O4 values (34 to 58 kJ/mol as assembled) are not rows, because the authors say
  that a full cell cannot be assigned, and its LiMn2O4/LiMn2O4 values (0.3 to 6.0 kJ/mol)
  are not rows, because the authors assign them to electron transfer in the cathode. The
  table holds 109 values from 19 studies, in 16 series with 53 values. The six values are
  a second test of the regression, because they were read after its runs. The three
  electrolytes of a series all hold EC, so the regression predicts the mean of the other
  two: the errors are 0.2, 1.5 and 1.4 kJ/mol as assembled and 8.2, 8.4 and 16.6 kJ/mol
  after ten cycles. The slope does not move (0.498 with mixtures). With mixtures and
  without the two solvents that wrap the ion the error is 11.0 kJ/mol for the mean of the
  series and 6.0 for the regression, on 51 values (gain +5.0 [+3.3, +7.1]); with the two it
  gains nothing (-1.5 [-4.8, +1.2]). The single solvents do not change. The verdict does
  not change. The other Elsevier papers could not be opened at that time; they were read in
  the sixth reading.
  *A sixth reading, 16 November 2026.* Nine Elsevier papers were supplied as files and
  read: Yamada 2003 and 2007, Iriyama 2004, Nakayama 2007, Doi 2004 (Carbon), Sagane 2005,
  Uhlmann 2016, Uchida 2020 and Fukuma 2024. Seven of them gave 18 rows. Two of the rows
  are the two values of untreated GC-20 that Doi 2005 shows for comparison: they were
  measured in Doi 2004 (Carbon), so that paper is now their source and the table has them
  once. The table holds 125 values from 26 studies, in 18 series with 60 values. Nakayama
  2007 measured LiMn2O4 in water (23 to 25 kJ/mol) and in propylene carbonate (50 kJ/mol);
  the slope turns the difference of the binding energies into 35 kJ/mol and 26 kJ/mol was
  measured. Chekushkin 2021 measured 46.3 kJ/mol for the same pair on LiCoO2, so the pair is
  the ninth that more than one series measured. Doi 2004 measured glassy carbon and carbon
  treated by hot isostatic pressing: on the second one propylene carbonate is below EC:DEC
  by 5.7 kJ/mol, where the regression gives +3.0. Five papers gave rows that are in no
  series: Yamada 2003 (50 kJ/mol; the paper does not say which of its two electrolytes),
  Yamada 2007 (46 and 48), Iriyama 2004 (0.64 and 0.49 eV), Sagane 2005 (56.2 and 97.4;
  its two values for Na+ are left out) and Fukuma 2024 (18.1 without and 12.5 with a film
  on lithium titanate; the same cell gives 49.6 kJ/mol for the film resistance, which its
  authors read as the desolvation step, so the assignment of the semicircle decides the
  label). Uhlmann 2016 gave no row, because its interface resistance is assigned to an
  exchange of H+ and Li+. Uchida 2020 prints only approximate values in its text; the
  exact values are in its supporting information, which was not read. The regression was
  run again. Without the two solvents that wrap the ion the held-out error is 19.0 kJ/mol
  for the mean of the series and 10.1 for the regression on 25 values of single solvents
  (gain +8.8 [+2.6, +12.4]), and 11.8 and 6.5 on 58 values with mixtures (gain +5.3 [+3.4,
  +7.9]); with the two it gains nothing (-0.1 [-6.5, +3.1] and -1.4 [-4.8, +1.3]). The slope
  moved from 0.556 to 0.487 and from 0.498 to 0.459. On the electrolytes held out in two or
  more series the regression has 10.3 kJ/mol and a model of the solvent alone at least 7.3
  (6.6 and 5.1 with mixtures). The room for a field model of the solvent was 0.4 and 0.5
  kJ/mol and is now 3.0 and 1.5 kJ/mol, which is below the repeatability of 5.0 kJ/mol. The
  verdict does not change, but the number it rests on does.
  *A seventh reading, 16 November 2026.* The supporting information of Uchida 2020 (a Word
  file; its tables are images) was read. Table S2 gives the activation energy of the
  desolvation resistance of graphite symmetric cells: 53.0 kJ/mol in LiPF6 with EC:DMC
  50:50, 71.2 with EC:DMC 10:90, 50.0 in LiFSA with EC:DMC 50:50 and 36.6 with EC:DMC
  10:90. These are four rows in two series, one for each salt. With the same solvent, the
  salt changes the value by 35 kJ/mol. Table S3 gives the activation energy of the film
  resistance for the same cells (31.7, 17.8, 52.5 and 74.5 kJ/mol), which is in the notes of
  the rows. The two rows with LiFSA are not counted in the reference system or in the
  means of the electrodes, whose salts are LiPF6 and LiClO4; this rule was added to the
  benchmark. The two rows with LiPF6 join the reference: six studies, 56.0 to 68.5 kJ/mol,
  mean 60.1 and standard deviation 4.6 kJ/mol, so the repeatability is now 4.6 kJ/mol
  (it was 5.0). The mean for graphite is 61.8 kJ/mol over 20 values. The table holds 129
  values from 27 studies, in 20 series with 64 values. The regression does not change: the
  two mixtures of a series hold the same two solvents, so holding one solvent out removes
  both and the series gives no held-out value. The room for a field model, 3.0 and 1.5
  kJ/mol, is below the repeatability of 4.6 kJ/mol.
  *An eighth reading, 16 November 2026.* Nine more papers were supplied as files and read:
  Nasara 2020, Ishihara 2014 (J. Electrochem. Soc.), Yamada 2010, Sagane 2012, Xu 2007
  (J. Electrochem. Soc.), Mehrotra 2014, Son 2025, Doi 2022 and Busche 2016. Seven gave 33
  rows. Xu 2007 gave none, because its values are only points of a figure and the plot of its
  Figure 5 is missing in the file; Mehrotra 2014 gives no activation energy. The table holds
  162 values from 34 studies, in 23 series with 74 values; the file of the Kyoto repository
  is Yamada 2010 and is read. Nasara 2020 measured lithium titanate in EC:DEC, FEC:DMC and
  PC: 56, 36 and 66 kJ/mol without a film and 67, 44 and 67 with a film formed at 0.5 V.
  The film raises EC:DEC by 11 and FEC:DMC by 8 kJ/mol and does not change PC. Yamada 2010
  measured SiO in four solvents and found 29 to 32 kJ/mol whatever the solvent, where the
  regression predicts 23 kJ/mol between DMSO and DMC. Son 2025 (graphite, EC:EMC, LiPF6 from
  0.12 to 4.8 mol/L: 58.9, 53.6, 45.1, 44.2) and Doi 2022 (a solid electrolyte, LiBF4 in PC:
  70.4 to 34) show that the concentration of the salt matters as much as the solvent. Such
  concentration series would have changed the reference system, so the reference and the
  electrode means now take the salt concentrations 0.8 to 1.5 mol/L (or none given in mol/L);
  this rule was added to the benchmark. The reference system now has 7 studies (53.6 to
  68.5 kJ/mol, mean 59.2, standard deviation 4.8), and the mean for graphite is 61.4 kJ/mol
  over 21 values. The repeatability is 4.8 kJ/mol. The regression was run again. Without
  the two solvents that wrap the ion the held-out error is 17.0 kJ/mol for the mean of the
  series and 9.4 for the regression on 28 values of single solvents (gain +7.7 [+0.8,
  +12.8]), and 11.7 and 6.9 on 72 values with mixtures (gain +4.8 [+3.1, +7.3]); with the
  two it gains nothing (-0.2 [-5.9, +2.8] and -1.1 [-3.9, +1.2]). The slope moved from
  0.487 to 0.430 and from 0.459 to 0.443. On the electrolytes held out in two or more series
  the regression has 9.1 kJ/mol and a model of the solvent alone at least 8.0 (7.1 and 5.3
  with mixtures). The room for a field model was 0.4 and 0.5 kJ/mol at the first run, 3.0 and
  1.5 kJ/mol after the sixth reading, and is now 1.1 and 1.8 kJ/mol, which is below the
  repeatability of 4.8 kJ/mol. The verdict does not change.
  *The binding energy of one donor group, 16 November 2026.* The two solvents that wrap
  the ion break the regression with their total binding energy (363 and 488 kJ/mol). They
  were given the binding energy of one dimethyl ether instead (173.4 kJ/mol, ORCA, the
  pipeline of the other solvents; THF 196.7, water 155.5). The regression on all 30
  single-solvent values then gains +6.7 [-0.8, +12.9] kJ/mol (slope 0.41, error 16.2 to
  9.5, 0.2 % of the random exchanges do as well), against -0.2 with the total. With the
  mixtures the gain is +3.4 [+0.7, +7.5]. The total divided by the donors at the ion (121
  and 98) gives -0.2 [-5.7, +3.2] and puts both solvents below water. The two solvents are
  still above the prediction of one donor group, by 13 (diglyme, measured 34.7) and 15
  kJ/mol (the polyether, 50.2), so the binding energy that fits them is about 206 and
  210 kJ/mol. Only two measured values stand behind this. The failure for solvents that
  wrap the ion is therefore a failure of the descriptor and not of the rule; both
  variants are in the benchmark (`single_one_donor` and `mixtures_one_donor`).
  **Done 19 November 2026** (the readings ended on 16 November). The item ends without a
  field model. Gate (a): the constants of the cell set are 27 and 50 kJ/mol too low, and the
  mean per electrode is accurate enough for a carbonate electrolyte. Gate (b): the values for
  one electrode differ between electrolytes by more than the repeatability of 4.8 kJ/mol.
  Gate (c): closed without a field model, because the room that is left for one, 1.1 and
  1.8 kJ/mol, is below the repeatability. Gate (d): not run, because no Gaussian process was
  fitted, and because no measured activation energy for 1 mol/L LiPF6 in EC:EMC 3:7 was
  found. The item gives three things: the table of 162 measured values from 34 studies
  (`examples/charge_transfer/activation_energies.csv`, with its sources); the mean per
  electrode with its deviation (graphite 61.4 kJ/mol from 21 values, layered oxide 68.0
  kJ/mol from 12); and the regression on the binding energy of Li⁺ with one solvent
  molecule, with the binding energy of one donor group for the solvents that wrap the ion.
  Three things are left, and none changes the verdict: a series of diglyme, triglyme and
  tetraglyme on one electrode, which would settle the shift of 13 to 15 kJ/mol of the two
  solvents that wrap the ion; a copy of Xu 2007 with its Figure 5 intact, which would add
  seven compositions; and the use of the measured means in the constants of the cell model,
  which this item has not done.

* **BT13. The interphase films: the molecule that reacts first, and the barrier through the
  film (opened 14 November 2026).** The solid electrolyte interphase (SEI) is the film that the
  reduction products of the electrolyte form on the negative electrode. The cathode electrolyte
  interphase (CEI) is the film of oxidation products on the positive electrode. A cell model
  reads each film as a few parameters and does not give them: in PyBaMM's SEI submodels
  (`reaction limited`, `solvent-diffusion limited`, `electron-migration limited`,
  `interstitial-diffusion limited`, `ec reaction limited`) the parameters are a kinetic rate
  constant of the film-forming reaction, the diffusivity of the solvent through the film, the
  electron conductivity and the resistivity of the film, its partial molar volume and the
  activation energy of its growth; the `OKane2022` set holds one value of each, and none has a
  source in a structure. The literature models a film at three scales: the first electron
  transfers (quantum chemistry on the solvated molecule), the growth of the film (reactive
  dynamics, kinetic Monte Carlo and continuum growth laws), and the transport of Li⁺ through
  the phases it is made of (barriers in Li₂CO₃, LiF, Li₂O and lithium ethylene dicarbonate).
  CMF is a surrogate for a property of a given structure. It has a place at the first scale and
  at the third, and none at the second: it cannot build a reaction network, grow a film or
  predict a thickness. The item has two parts that share nothing but the question, and a
  tolerance stage that says whether either is needed.
  *The tolerance first (rule 1 of the electrolyte section, applied to the film).* The stress
  stage of MS9 runs one discharge, and a film shows in the capacity lost over cycles. The stage
  is therefore extended by an ageing run: the published cell with the `OKane2022` degradation
  parameters, cycled under the eight conditions of MS9, with each SEI parameter changed over a
  fixed set of points around its published value. The result is the deviation of each
  parameter the capacity fade tolerates. If the film's resistivity and the barrier behind it
  are tolerated loosely, part (b) ends at its check; if the rate constant of the film-forming
  reaction is tolerated loosely, part (a) answers a question of chemistry and not of the cell
  model, and its entry says so.
  *Part (a), the molecule that reacts first.* The first step of the SEI is the reduction of a
  solvent, an anion or an additive coordinated to Li⁺; the first step of the CEI is the
  oxidation of the same species. The label is the computed reduction potential (a1) or
  oxidation potential (a2) of the species, which is the quantity EC1 and EC4 already model on
  phenazines and nickel complexes, with the complex built by BT4 in the cation frame. This is
  the thermodynamic order of the reactions, which is what the screening literature computes.
  It is not the measured window: the limit at the head of this section stands, a measured
  onset is kinetic and set by passivation, so measured onsets check the computed order and are
  not trained on.
  *Data:* the Lithium-Ion Battery Electrolyte set (LIBE; Spotte-Smith and co-workers,
  Scientific Data 2021; figshare 10.6084/m9.figshare.14226464, CC BY 4.0, one JSON file of
  272 MB, licence and size confirmed at the record on 14 November 2026). It holds 17,190 species
  at the ωB97X-V/def2-TZVPPD level in an SMD solvent with ε = 18.5, the value for EC:EMC 3:7.
  The principal molecules are LiPF₆, LiTFSI, LiFSI, EC, FEC, DMC, DEC and EMC; the rest are
  their fragments and recombination products, which include the SEI products. Many species
  carry a free energy at charges −1, 0 and +1, so an adiabatic reduction or oxidation
  potential follows as a free-energy difference against a reference that the item has to fix
  and state (the set does not publish the potentials). The set has no vinylene carbonate and
  no ethers, and most of its members are fragments and radicals. The series for this item is
  therefore the subset of closed-shell species with a free energy at two charges, read from the
  file and not recomputed, and the lithium-coordinated species of that subset are the
  sub-series with a frame. *Measured values*, as in BT12, are collected by hand: reduction
  onsets of solvents and additives on graphite or lithium, oxidation onsets on platinum or a
  cathode, each read in the paper that measured it, with one system measured by two
  laboratories giving the repeatability. Tens of values are expected. They test the computed
  order of the species they cover and are not the training label.
  *Reference of its own:* a linear regression on the LUMO energy (a1) or the HOMO energy (a2)
  of the same species, which is the one-number version of the question and the descriptor the
  screening literature uses; the Li⁺ binding energy of BT4 for the coordinated species; the
  counts of fluorine and oxygen atoms; the composition model; and, for the coordinated
  species, the same model on the free molecule, which is BT4's gate restated.
  *Models:* the five fields with the Fukui and charge fields of EC1 (the electron-accepting
  Fukui function for a1 and the electron-donating one for a2), in the cation frame of BT4
  where Li⁺ is bound and in the planar frame of EC2 otherwise; the kernel-correlation test of
  EC5 before any field is added; Gaussian-process regression for the deviation.
  *Gate (a):* with whole chemical families held out together (the carbonates, the fluorinated
  species, the phosphorus species from PF₆⁻, the sulfonimide fragments), on repeated folds, the
  field model is ahead of the regression on the frontier-orbital energy by more than the
  interval of plan rule 4, and the co-field names the atom that takes or gives the electron.
  On the measured onsets the computed order and the measured order agree in rank within what
  the repeatability allows.
  *Part (a) measured (22 November 2026)* (`benchmarks/run_interphase.py`, 11 tests in
  `tests/test_interphase.py`, the manual under *The molecule that reacts first at an
  electrode*). *Gate (a) is not met.* *Series.* The LIBE file (figshare 14226464, 285,045,473
  bytes, CC BY 4.0, md5 checked) was read as it is. A reactant is a closed-shell species. It is
  paired with the radical ion of the same bond graph (a Weisfeiler-Lehman hash of the elements
  and bonds, 4 rounds), one electron more for a reduction and one electron less for an
  oxidation. A reduction that breaks a bond is a decomposition product and is not a pair. The
  potential is E = -(G(q-1) - G(q)) - 1.4 V for a reduction and E = (G(q+1) - G(q)) - 1.4 V for
  an oxidation, with the free energy `quasi_rrho_eV` and the constant 1.4 V = 4.44 V - 3.04 V.
  The constant changes no rank and no slope. The other two free-energy columns were not tried.
  The series has 2,111 reduction pairs and 2,505 oxidation pairs. xtb failed on 22 reactants,
  all of them with lithium, so the models use 2,106 and 2,486 species. The reduction series has
  427 fluorinated, 738 other, 393 carbonate, 480 phosphorus and 73 sulfur pairs. The oxidation
  series has 584, 885, 413, 552 and 71. The potentials of ethylene carbonate, dimethyl
  carbonate, fluoroethylene carbonate, vinylene carbonate and PF6- came out in the order that
  chemistry expects. *Models.* All models are tested on species that they have not seen, with
  the kernel and the ridge constant chosen on inner folds. Two designs: each chemical family
  left out in turn (phosphorus, sulfur, fluorinated, carbonate, other), and whole formulae left
  out (five folds, three repeats). The orbital energy is the xtb LUMO for a reduction and the
  xtb HOMO for an oxidation, and the reference is that energy with the charge state. The
  fields are the rotation-invariant autocorrelation of the RESP charge, the steric field and
  the element indicators on the reactant geometry, with the xtb Fukui function of the right
  kind, and the spin population of the radical ion. *The reading of the gate was fixed after
  the reduction numbers were seen and before the oxidation numbers were run*: the model
  "fields + Fukui + spin" alone against "orbital energy + charge state", and the gate holds if
  the lower end of the interval is above zero with whole families held out. The reduction
  numbers were therefore not blind to the reading, and the oxidation numbers were. *Result,
  whole families held out (error in V; positive difference = the fields are better).*
  Reduction: reference 0.538, fields 0.570, difference -0.032 (-0.058 to -0.003). Oxidation:
  reference 0.524, fields 0.591, difference -0.066 (-0.103 to -0.035). The gate is not met in
  either direction. The family that decides is sulfur (71 to 73 species): the oxidation error
  is 1.372 V for the fields against 0.580 V for the reference when sulfur is held out. *Whole
  formulae held out.* Reduction: reference 0.512, fields 0.438, difference +0.074 (0.044 to
  0.100), so the fields are ahead. Oxidation: reference 0.478, fields 0.474, difference +0.004
  (-0.022 to 0.029), a tie. The fields beat the global quantum numbers (HOMO, LUMO,
  gap, dipole) only for reduction with whole formulae held out (+0.032, 0.004 to 0.060). *What the fields
  add.* Joined to the orbital energy and the charge state, the fields lower the error in every
  reading: +0.049 and +0.122 V for reduction (families, formulae) and +0.122 and +0.194 V for
  oxidation, all with intervals clear of zero. The spin population of the radical ion and the
  Fukui function each lower the error of the plain fields clearly (reduction: +0.401 and
  +0.219 with families held out; oxidation +0.292 and +0.123). *The spin field is circular.*
  It needs the calculation of the radical ion, which is the calculation that gives the label,
  as the spin field of EC1 did. The model that needs only the reactant is "fields + Fukui".
  Against the reference it loses clearly with whole families held out (-0.262 V and -0.268 V),
  ties for reduction with whole formulae held out (+0.008, -0.018 to 0.032) and loses for
  oxidation (-0.069, -0.094 to -0.044). *Verdict.* The orbital energy of the reactant is the
  better single description of the first electron transfer when a new family is the question,
  as the item expected. The fields are worth adding to it, and the gain is the largest where
  the electron is removed. A model of the reactant alone does not replace the orbital energy.
  *The co-field that names the atom (22 November 2026, the second clause of gate (a)).* The
  invariant kernel has no co-field in space, so the model of the reactant alone ("fields +
  Fukui") is split over the atoms as SC6 does it: the prediction minus the mean of the training
  labels is the sum of the atom shares, and the test checks this to 3e-12 V on every species.
  The shares are taken out of fold, hydrogen atoms are added to their heavy neighbour, and the
  named atom is the one with the largest absolute share. This reading was fixed before the
  numbers were seen. The atom of reference is the heavy atom on which the radical ion carries
  most of its spin (Mulliken, from the file). The gate clause holds if the named atom carries
  more spin than a random heavy atom, with an interval from resampling whole formulae that
  excludes zero, for both kinds. *It holds.* Whole formulae held out, three repeats. Reduction:
  spin on the named atom 0.306 against 0.159 for a random atom (+0.147, 0.123 to 0.171) and
  0.741 at best, and the named atom has the most spin in 35.6 % of 2,106 species against 16.8 %
  (+0.188, 0.157 to 0.221). Oxidation: 0.436 against 0.157 (+0.279, 0.251 to 0.308) and 0.703
  at best, and 51.3 % against 16.8 % (+0.346, 0.311 to 0.382) of 2,486 species. With whole
  families held out the numbers are 0.333 and 0.464, and the clause holds in both kinds. *The
  co-field adds nothing to the Fukui function that it contains.* The heavy atom with the
  largest Fukui function of the reactant carries 0.366 (reduction) and 0.452 (oxidation) of
  the spin. The co-field is behind it for reduction (-0.060, -0.088 to -0.033, whole formulae
  held out) and ties for oxidation (-0.016, -0.039 to 0.007). *An exploratory reading, made
  after the numbers were seen and not part of the gate:* the atom with the largest share in the
  direction that makes the step easier (positive for a reduction, negative for an oxidation)
  carries 0.554 of the spin in oxidation, with the most spin in 68 % of the species, ahead of
  the Fukui function by +0.102 (0.083 to 0.120) and +0.166 (0.138 to 0.194). For reduction it
  ties with the Fukui function (+0.005, -0.020 to 0.030). This pick is to be checked on
  another data set before it is relied on. The most common error: the atom with the most spin
  is carbon and the model names oxygen (392 reductions, 157 oxidations), or the reverse for
  oxidation (177). *Verdict on the clause.* The model does point at the atom where the electron
  goes or leaves, far above chance, and it does so because the Fukui function is one of its
  fields. The co-field is not a better way to find the atom than the Fukui function itself.
  *What is not done.* The check against measured onsets (they are read by hand from papers),
  the sub-series of lithium-coordinated species against the free molecule, the sensitivity to
  the two other free-energy columns, the tolerance stage with the ageing run, and part (b).
  The run costs about 2.5 hours on this machine, most of it the model selection for oxidation.
  *Part (b), the barrier through the film.* After the film has formed, the SEI matters through
  the Li⁺ barrier of its phases. Li₂CO₃, LiF, Li₂O and lithium ethylene dicarbonate are
  crystals, and BT7's hop model predicts barriers in crystals at 0.21 to 0.29 eV on the public
  sets. An error of 0.23 eV is a factor of about 7,000 in a hop rate at room temperature, so
  the model ranks the phases and does not give a film resistivity. The part is only the check
  of the domain: the hops of the four phases (vacancy and interstitial mechanisms, the
  published elastic-band barriers read from the papers that computed them) are computed
  through the VASP route of BT7 on this machine, and the hop model trained on the public
  conductors predicts them. *Gate (b):* the predicted barriers of the four phases lie within
  the model's own calibrated deviation (the z of MS1 near 1 on these cells). If they do not,
  the phases are outside the model's domain and the entry says so. Grain boundaries and the
  amorphous outer layer of the film are not describable by the hop model and are not
  attempted.
  *What to expect, and what the item is not.* Part (a) is a place where fields have a reason
  over a composition descriptor: the electron goes to one place on the molecule, the Fukui
  field shows that place, and the co-field names the atom where the decomposition starts. The
  likely result is still that the frontier-orbital energy of the solvated species is the model
  within the interval, as the Hammett constant was on the carbonyl band (SP2) and one ring
  charge was on the Hammett sets (tutorial 7). Four battery items in a row did not beat a
  one-number reference on a property of the liquid. The item does not predict the composition,
  thickness, porosity or growth rate of a film, nor the capacity fade of a cell; the film's
  parameters stay stated spreads in the cell model unless the tolerance stage says a part
  matters and that part passes its gate. It does not use a slab: EC6 found that a clean surface
  offers shape only, and the generator BT8 is not written, so the electrode enters as a task of
  the multi-task kernel of E1, as in BT12. Size: medium for part (a), most of it the parse of
  the LIBE file, the choice of the sub-series and the reading of the measured onsets; small for
  part (b), four cells through the VASP route and one prediction; the ageing run of the
  tolerance stage is to be timed on one condition before all eight are run.

**Order.** ~~BT1 and BT3 first, with BT2 as they need it~~: **all three done 3 November 2026**, and
the benchmark they give says the composition decides an average voltage. ~~BT6 with M4~~ **done the
same day**, and it does not pay: the difference of the two cells is
indistinguishable from the lithiated cell alone and behind the element fractions. ~~BT4~~ **done
4 November 2026** (the builder works, the gate is met by 0.010 eV, and the cation frame buys the
co-field rather than accuracy). BT4 was next, since
BT5 is empty without a complex that builds and aligns. BT6 with M4, ~~BT7 after M5~~ (BT7 is done
by the
local route, 30 October 2026, and did not
need M5; its gate was applied against an M5-style model of the same hops on 6 November 2026 and
is passed, and the same day the models were measured against published numbers on a public
benchmark of the same labels, which found that the kernel and not the description is what the
distance to those numbers is mostly made of and opened item M15), ~~BT5~~ **done 4 November 2026** (shells sampled from a bulk electrolyte do beat BT4's
single optimised complex on the activation energy, by 0.32 to 0.55 kJ/mol after item D11's charge
correction, clear of zero in three readings of four, and do not beat it on
the conductivity; the cation frame costs an ensemble 0.7 to 1.0 kJ/mol, far more than it costs one
complex, so the co-field and the accuracy pull against each other), BT8
whenever EC6 is ready for it. BT9 to BT11 were opened on 13 November 2026 from the open
point of MS9. The tolerance stage of their rule 1 was run the same day and decides the order.
BT9 is first and is needed under every condition: its cheapest reference is outside the
tolerance everywhere. BT11 is second, because its factor is an input of BT9; for its own term
the constant 1 is enough at room temperature. BT10 is last and for cold cells only: at room
temperature the published constant costs at most 0.8 % of the capacity.
BT12 was opened on 13 November 2026 from the fifth parameter of MS9, the exchange-current
density, which is not predicted. Its tolerance stage was run the same day. The discharge
capacity tolerates a factor of 10 on the exchange-current density under every condition, so
the item is not needed at room temperature. In a cold cell the activation energy has to be
known to about 15 kJ/mol for each electrode, which is a far looser requirement than the 4 to
10 % of BT9. BT12 therefore comes after BT9 and BT11. Its labels were collected on 13 and 14
November: 162 measured values from 34 studies, all of them read in the paper that measured
them. Part (a) of its gate is met, because the measured means, 62 kJ/mol for graphite and
68 kJ/mol for layered oxides, are 27 and 50 kJ/mol above the constants of the cell set. For a
carbonate electrolyte the mean is accurate enough and no model is needed. For a model across
classes of solvent the table holds 23 series with 13 single solvents. That is enough to test
the regression on the binding energy, and not enough to separate a field model from it: the
one pair of solvents that two laboratories measured on the same electrode material differs
by 16 kJ/mol between them. The regression was run the same day, with binding energies from
ORCA. For solvents that hold the ion with one atom it lowers the held-out error from 12 to
17 kJ/mol to 7 to 9 kJ/mol, which a cold cell accepts. It fails for solvents that wrap the
ion. A model of the solvent alone can gain 1 to 2 kJ/mol more, which is below the
repeatability of 4.8 kJ/mol, so no field model is built and part (c) of the gate is closed.
BT13 was opened on 14 November 2026 from the question whether CMF has a place in models of the
interphase films. Its tolerance stage needs an ageing run that the stress stage of MS9 does
not have, so it comes after BT9 and BT11 and beside BT12; its part (a) can start on the
existing routes as soon as the LIBE file is parsed.

### Local atomic properties: the extensions a per-atom target asks for (25 October 2026)

The Hammett study (`examples/hammett`, `benchmarks/results/hammett/`) needed no new code because
its sample was still a molecule: a substituent constant is a molecular label in a frame the ring
fixes, and the co-field came out of the ordinary machinery. A pKa, an NMR shift, an atomic charge
or a site reactivity is a label on an atom in its environment, and that changes the sample. The
program has no object for an atom-in-molecule, no loader for a target with one value per atom, no
fold rule that keeps the atoms of one molecule together, and no co-field drawn around an atom.
Everything else carries over: the kernels in `cmfqsar/kernels.py` are bilinear sums over Gaussians
and do not ask what the Gaussians belong to; the regression, the GP variance, the `prop:` fields
for quantum inputs, the conformer averaging, the Shapley and difference-field tools all apply to
an environment as they apply to a molecule. M5 (site-resolved models) asks for the same three
missing pieces on the periodic side, site-centred features, per-site targets and a per-site
decomposition; the data model and the fold rule are to be designed once and shared. The reference
under rule 1 is an atom-centred count kernel (counts of atom types in distance shells about the
centre), which is what a per-atom increment scheme is, and every item below is measured against it
on the same folds.

**Small (days)**

* **LP1. Per-atom targets in the data model.** A target that is an atom property (one number per
  atom, blank where the atom has none), a sample index (molecule, atom) carried through loading,
  fitting and prediction, and cross-validation folds grouped by molecule, since atoms of one
  molecule are not independent samples; the grouped folds of `cmfqsar/chemotypes.py` are the
  pattern. Output as atom properties on the written SDF, so that a predicted shift or pKa sits
  on the atom it belongs to. No model yet; LP2 and M5 both need it first.
  **Done 27 October 2026, as the data model it was asked to be.** `cmfqsar/atomtargets.py`:
  `read_atom_target` reads one number per atom and *not a number* where the atom has none, in
  both conventions, with a blank field between two commas meaning an unmeasured atom and a list
  as long as the heavy atoms spread over them; a length that is neither is an error naming the
  molecule and both counts. `AtomTargets` is the index of the measured (molecule, atom) pairs and
  keeps the molecule of every sample; `AtomTargets.folds` holds out whole molecules, which is the
  grouped-fold rule of `cmfqsar/chemotypes.py` with the molecule as the group, so a shift of a
  molecule in the training set can never be tested against another shift of the same molecule.
  `scatter` spreads a prediction back over the molecules and `write_atom_predictions` writes an
  SDF carrying the measured and the predicted value on the atoms themselves, in RDKit's
  `atom.dprop.<name>` spelling, which is the only one that survives the writer.
  `Dataset.set_atom_activity` and `load_dataset(..., atom_activity=...)` carry it beside whatever
  molecule-level activity the file has, and `cmf atoms` reports what a file holds, what the folds
  would look like and writes it back. `candidate_targets` lists what *could* be a target, which
  is deliberately a looser rule than the one for a per-atom field: a property with gaps cannot be
  a field and is exactly what a target looks like.
  **No measurement, because there is nothing yet to measure**, which is what the item says: there
  is no model over atoms until the local kernel exists. What stands in its place is 20 tests of
  the properties the later items will rely on -- that a blank is not a zero, that a molecule is
  never split between two folds, and that a value written out comes back on the same atom.
  **Not done:** no model, no per-atom q2, and no GUI; the file for LP2's measurement
  (nmrshiftdb2) is not in the repository and has to be fetched when that item is taken.

**Medium (one to two weeks each)**

* **LP2. Atom-centred environments and the invariant local kernel.** A builder that turns one
  molecule into N samples: the molecule's fields in a frame with the origin on atom a, multiplied
  by a Gaussian envelope of width ρ about a. The product of two Gaussians is a Gaussian, so the
  envelope keeps the closed-form overlap and the atom decomposition; ρ is a hyper-parameter like
  α, short for a shielding (a few Å), longer for an acidity. The frame-free kernel is the
  autocorrelation of `cmfqsar/invariant.py` taken from the centre instead of over all pairs,
  which is the site-centred feature row that M5 names, and it is the first thing to measure
  because it needs no alignment: carbon shifts on a subset of nmrshiftdb2 of a few thousand
  atoms, and carboxylic acid pKa with the difference field of acid and anion (`cmfqsar/fielddiff.py`)
  as the sample, since the free energy of deprotonation is a response to that change. Gate: beats
  the count kernel by more than the interval of rule 4 on both.
  **Done 27 October 2026, and the gate splits: it passes on the shifts and fails on the
  acidity, for a reason the measurement names.** `cmfqsar/localenv.py`: `environment` multiplies
  a molecule's fields by `exp(-rho d^2)` about one atom and returns an ordinary `MoleculeFields`
  with the centre at the origin and the envelope folded into the weights, so an environment is a
  field of the same class as a molecule's and every kernel, learner and decomposition applies to
  it unchanged; `member_atom_map` keeps which atom of the molecule each atom of the environment
  came from, and `kept_share` reports what the 1e-4 floor dropped. `difference_field` is the
  signed counterpart of `combine_members`, which is what the acid-minus-anion sample needs, since
  averaging members requires non-negative weights. `local_features`/`local_kernel` take the
  rotation-invariant autocorrelation of `cmfqsar/invariant.py` on an environment, over a shorter
  distance axis (8 A in steps of 0.5 A). The reference of rule 1 is `shell_counts`: the one-hot
  type of the centre plus the counts of atom types in six distance shells about it, which is a
  per-atom increment scheme written as counts. `cross_validate` and `cross_validate_lams` run the
  folds of `AtomTargets.folds`, which hold out whole molecules, and get every ridge value from one
  eigendecomposition per fold (`_ridge_path`, verified against `krr_fit`); `paired_interval`
  bootstraps over **molecules**, not atoms, because the atoms of one molecule are not independent.
  `cmf local` fits either set from the command line, with `--reference` for the comparison and
  `--out` to write the out-of-fold predictions back onto the atoms. 23 tests.
  Both data sets are new and prepared by `examples/make_local_examples.py` from free downloads,
  with origin, licence and every filter in `examples/local/README.md` and in
  `docs/public_3dqsar_datasets.md`: 400 molecules with 5096 assigned 13C shifts from nmrshiftdb2
  (the chloroform spectra only, because a shift depends on the solvent), and 912 carboxylic acids
  with the acidity of the carboxyl group from the collection of Baltruschat and Czodrowski (2020).
  **Shifts: the gate passes, and by a wide margin.** The local field gives q2 +0.973 and an error
  of 8.8 ppm at an envelope width of 1.0 A, against +0.853 and 20.5 ppm for the atom-centred
  count; the difference in q2 is +0.120 [+0.107, +0.133], and at the module's default width
  (1.4 A, fixed before either set here was measured) +0.109 [+0.097, +0.123]. The width decides the result: +0.902 at 2.0 A width, +0.973 at
  1.0 A, +0.969 at 0.7 A, which is the behaviour a short-range property should show.
  **Acidity: the gate fails, and the reason is worth more than the number.** The best plain
  environment is at a width of 3.2 A -- the plan's expectation that an acidity is felt further away
  than a shift is confirmed in direction -- but it gives +0.582 against +0.541 for the count, a
  difference of +0.041 [-0.013, +0.094], inside the interval, so under rule 4 it is not a result.
  The **difference field**, which the item proposed as the sample, is far worse: +0.028 at that
  width, -0.512 [-0.570, -0.451] against the count. The diagnostic added for this says why: the
  mean kernel between two difference-field samples is 0.998 or more at every width, and 0.9999 at
  the three widest, because every carboxylic acid loses its proton in nearly the same way, so the
  difference of the two fields is
  nearly the same pattern for all 912 of them and the samples are indistinguishable after
  normalisation. The free energy of deprotonation is a response to that change, but what tells two
  acids apart is not the change itself -- it is what surrounds it, which is exactly what the
  difference removes. The same column explains the plain environments: a mean kernel of 0.957 at a
  width of 1.4 A, because the first shell of a carboxyl group is the same group in every molecule.
  **What this says for the items below.** LP3 should take the shifts, where there is signal to
  interpret, and should not expect its co-field from the difference field; its stated gate -- the
  meta/para picture of `benchmarks/results/hammett/` out of per-atom pKa data -- now looks out of
  reach on this set, because the local kernel does not beat a count on it at all. LP4's protonation
  ensembles and LP5's scale both wait on LP3.
  **Not done:** no local alignment and no co-field around an atom (LP3), no panel in the
  application, and no attempt at the shift sets that would make this a shift predictor: 400
  molecules with one force-field conformation each is far from the one to three ppm that programs
  built for the task reach with tens of thousands of spectra and calculated geometries.
  **A HOSE-code reference, added 16 November 2026,** while the twenty-ninth tutorial was written.
  A lookup of the mean shift of the training carbons that share the deepest sphere of bonds (RDKit
  Morgan environments up to four bonds; no geometry, no fit) reaches q2 +0.976 and 8.34 ppm on the
  same folds. The count of this item is 0.123 behind it, and the local field only ties it: -0.003
  [-0.008, +0.001] at its best width. So the gate passed against a weak reference. The three-
  distance kernel of LP5 does beat the lookup, by +0.014 [+0.011, +0.017], and so does LP3's posed
  overlap on the ring carbons, by +0.119 [+0.088, +0.153]; in both, five element channels in place
  of the five fields do as well (+0.000 [-0.002, +0.002] and -0.004 [-0.018, +0.011]).
  `run_local.py --only hose`; the rows measured before are unchanged.
* **LP3. Local alignment and the co-field around an atom.** For a congeneric site (the carboxyl
  group, an aromatic carbon with its two neighbours) a superposition on the centre and its first
  shell is well posed, and the overlap kernel in that frame gives what the invariant kernel
  cannot: a co-field around the atom that says where in its surroundings, and in which field, a
  feature raises or lowers the property, the local analogue of the Hammett co-fields. Needs the
  local superposition, `cofields.py` on an environment, and a panel in the application that shows
  the environment with its co-field instead of the molecule. Gate: the pKa co-field of the
  substituted benzoic acids reproduces the meta/para picture of `benchmarks/results/hammett/`
  from per-atom data alone.
  **Done 27 October 2026, and it splits the other way from LP2: the frame gains on the model,
  and the co-field reproduces the substituent table once it is read by atom type instead of by
  charge.** `cmfqsar/localalign.py`:
  `local_frames` fixes the rotation of an environment from two of the centre's bonded neighbours,
  grouped by **atom type and nothing else** -- a frame that depended on which of two ring bonds is
  a hundredth of an angstrom longer would not be a rule -- and every choice the type leaves open
  becomes a pose, which `posed` averages into one mean field over the frames the site allows
  (`combine_members`), the device the symmetrised Hammett set uses for a whole molecule applied to
  one atom. `ring_frames` is the site the item names: an aromatic carbon of a six-membered ring,
  the bond leaving the ring on +x, the ring in the xy plane, the two mirror images kept;
  `RING_POSITIONS` holds the four substituent positions that frame fixes, and a carbon where two
  rings meet is refused rather than posed anyway. `overlap_kernel` builds the `AtomTable` and the
  ordinary CMF overlap kernel on the posed environments, so the co-field machinery applies
  unchanged. `cmfqsar/cofields.py` gains `cofield_at_points`, `cofield_covariance_at` and
  `contrast_at`: the co-field at places a chemist can name, with the error the noise in the
  measured values allows and with the covariance between places included, which a comparison of
  two positions needs and which two separate error bars get wrong. `cmf local --align --site ring
  --cofield FILE.cube` writes the co-field in the frame of the pose. 20 tests, and
  `benchmarks/run_local_cofield.py` on 1225 aromatic carbons of 170 molecules of
  the shift set, folds holding out whole molecules.
  **The frame gains where the envelope is wide and nothing where it is narrow.** Posed overlap
  against the rotation-invariant local kernel at the same width: +0.756 [+0.718, +0.791] at a width of 4.5 A; +0.522 [+0.477, +0.572] at a width of 3.2 A; +0.096 [+0.069, +0.124] at a width of 2.0 A; +0.042 [+0.022, +0.061] at a width of 1.4 A; +0.025 [-0.015, +0.060] at a width of 1.0 A. The last is inside its
  interval. Each at its own best width, posed at rho 0.25 (+0.899) against invariant at rho 0.5 (+0.847), +0.052 [+0.033, +0.071]. Against the atom-centred count the posed
  kernel is +0.131 [+0.098, +0.170] at its best, q2 +0.899 and 4.22 ppm against +0.768 and
  6.38 ppm. The reading is that an invariant descriptor of a **wide** environment has only
  distances, and at a width of 4.5 A the surroundings of an aromatic carbon are nearly the same
  distances in every molecule, while the pose keeps the directions that separate an ortho position
  from a meta one; squeezed to 1 A there is little left but the first shell, which distances
  describe perfectly well.
  **The co-field says the large thing and not the subtle one.** Read at the four ring positions
  with the noise in the shifts propagated, one feature stands far above the rest: the steric field
  at the **ipso** position, +15.5 +- 1.3, twelve standard deviations from zero, where nothing
  else reaches four. It
  says that putting anything bulkier than hydrogen on the measured carbon raises its shift, which
  is the dominant term of the 13C substituent effect and true of nearly every group (methyl +9
  ppm, chlorine +6, nitro +20, methoxy +31). **The alternation around the ring is not
  reproduced**: the electrostatic co-field differs between para and meta by -18.5 +- 24.7, the wrong
  sign and inside the error, and no other field reaches two standard deviations either way. Its
  signs agree with the measured methoxy shifts at 3 of the four positions (r +0.55), but
  the y-scramble null for a correlation over four points is far too wide to call that a result.
  **Why no better was to be expected from these fields:** a nitro group, whose nitrogen is
  *positively* charged, also raises the ipso carbon and raises the para carbon where methoxy
  lowers it, so no model linear in fragment charges can follow both groups -- what separates them
  is resonance, which fragment charges do not carry. That is the same wall `run_hammett.py` met
  for sigma_p, where quantum charges on the whole molecule were the remedy.
  **The gate as written could not be measured, so the item was taken on the shifts, where LP2
  found signal.** Its gate is the pKa co-field of the substituted benzoic acids reproducing
  the meta/para picture of `benchmarks/results/hammett/`. LP2 had already found no signal to interpret on that set, and
  the carboxyl half of this benchmark confirms that the missing frame was not the reason: the
  carboxyl carbon poses uniquely -- two oxygens and one carbon, which the atom types separate, so
  nothing is averaged -- and the posed kernel loses to the count, -0.101 [-0.164, -0.037], and differs
  from the invariant kernel by -0.142 [-0.198, -0.088]. A co-field read off a model that does not predict
  would be an interpretation of noise, so none is drawn.
  **The indicator fields do reproduce the table, which the electrostatic field could not.** A
  partial charge cannot tell a pi-donor from a pi-acceptor; an atom type can. With one continuous
  indicator field per Sybyl type (17 of them, 22 fields in all, envelope width
  4.5 A, q2 +0.882 and 4.55 ppm out of fold, against +0.872 and 4.75 for the five fields alone
  at that width) the
  same machinery reports, for each type and each ring position, **what one atom of that type
  there adds to the predicted shift in ppm**: `cofields.atom_effect`, the closed-form overlap of
  the co-field with that atom's own Gaussian, with the weight the envelope gives it at that
  distance, checked in the tests against what the model's own prediction does when the atom is
  added. Over the 15 (type, ring position) pairs with a measured value -- the ipso position left out, since it is the largest effect in every row -- the correlation is +0.89 at a slope of 0.46, and +0.72 with ipso included. The comparison the electrostatic field could not make comes out: the amino nitrogen lowers the para carbon (-5.9 +- 1.4 ppm against -9.8 measured, four standard deviations from zero) while the sp2 carbon raises it (+0.7 +- 0.7 against +4.2), and the ether oxygen sits with the donor (-1.5 +- 0.9). So the local co-field does carry the substituent table; it was the field it was read from that could not. The sizes are compressed -- root mean square difference per type Cl 0.7, C.2 1.8, C.3 2.5, N.pl3 8.1, O.3 14.0 ppm -- by the ridge, by the envelope (a para atom enters at 0.41 of itself) and by a set whose rings mostly carry several substituents at once.
  **Not done:** no panel in the application (the co-field leaves as a cube file), and no quantum
  charges for the shift set, which is what the *electrostatic* co-field would need to carry the
  resonance that the indicator fields carry by type.
  **Element channels in place of the fields, measured 16 November 2026.** The posed overlap at rho
  0.25 with five element channels (H, C, N, O and the rest, each with the envelope) instead of the
  five fields gives q2 +0.903 against +0.899, -0.004 [-0.018, +0.011]; both beat a HOSE-code
  lookup (+0.780) by about +0.12. A learning curve over 38, 76 and 153 training molecules per fold
  finds no size at which the fields lead (+0.011, +0.003, -0.004, with one draw of five clear of
  zero at 38). What the pose carries is where the substituents sit; the five fields add nothing to
  that over their elements, which agrees with the reading above, where the Sybyl indicator fields,
  not the electrostatic one, carried the substituent table. `run_local.py --only hose-curve`.
* **LP4. Conformers, tautomers and states for a local target.** A shift is a conformer average
  and a pKa is a property of a site in one protonation state. The ensemble builder gives the
  first with no extra work once an environment is a field; the second needs members with their
  own atoms, since acid and anion differ by an atom, which D4 has built. The site assignment (which atom carries the
  macroscopic pKa, which tautomer is in solution) is data preparation under rule 6, scripted per
  set, not a module.
  **Done 27 October 2026: averaging over conformations costs accuracy on the shifts and
  does not pay on the acidities.**
  `cmfqsar/localenv.ensemble_environment` averages an atom's environment over the conformations of
  its molecule. The averaging needs no new kernel -- an environment is a field, so the mean of the
  per-conformation environments is a field and the kernel on it is the mean-map kernel of
  `combine_members`, which is the item's "no extra work once an environment is a field". What it
  cannot be is the environment of the mean field: the atom is in a different place in every
  conformation, so each conformation has its own environment centred on its own copy of the atom.
  With a frame the order is pose first and average second (`cmfqsar/localalign.posed_ensemble`),
  because the site moves with the conformation; posing a mean field would put one rotation on
  geometries that do not share it. The conformations keep a common atom list, the union of what
  the envelope floor keeps in any of them, so the mean is over the same atoms. `cmf local
  --conformers N --conformer-weighting uniform|boltzmann`, 11 tests.
  **Measured** with 5 conformations per molecule from distance geometry refined by the
  force field, the prepared geometry kept as the first of them, on the same folds as LP2:
  on the shifts, the prepared geometry gives 8.82 ppm and the ensemble 11.63 ppm weighed equally, -0.020 [-0.024, -0.017] in q2, or -0.016 [-0.019, -0.014] weighed by the force field's energies; on the acidities, -0.020 [-0.061, +0.025] and -0.032 [-0.070, +0.013]. Both shift rows are outside their intervals and both acidity rows include zero, so the loss is measurable on the shifts and only a direction on the acidities; none of the four is positive.
  **The control is the second row and it is what makes the result readable.** Using a different
  single conformation -- the lowest in energy of the same pool, which differs from the prepared one
  for 285 of the 400 molecules on the shift set -- costs -0.000 [-0.001, +0.000], nothing.
  So the loss is
  not that the generated geometries are worse than the prepared one; it is the averaging itself.
  The reading is that the mean field smears every atom over the positions it takes in the
  conformations, and at an envelope width of 1.0 Å what is left inside the envelope is the
  first
  shells, which every conformation shares. The averaging therefore adds blur and no information.
  On the acidities the envelope is wide enough (3.2 Å) to reach the parts that move, which is
  where averaging had its best chance; the point estimates go the same way and the intervals
  include zero, so there the honest statement is that it does not pay rather than that it costs.
  **What this says about the earlier items.** LP2 and LP3 both named the single force-field
  conformation as their weakest part. On this evidence it is not: the model is insensitive to
  which conformation it is given and worse when given several. What a shift averages over is the
  thermally populated set in solution, and five conformations ranked by a force field are not
  that; the way to test the premise properly is a populated ensemble from molecular dynamics or
  from a quantum ranking, which is D7's trajectory reader rather than this item.
  **Not done:** no tautomers and no protonation states. The item asks for them, and the site
  assignment they need is data preparation under rule 6, scripted per set. Neither set here
  offers it: the nmrshiftdb2 records are deposited in one tautomer with no evidence that the
  measured compound was a mixture, and for the acidities the protonation state is the acid by
  definition, so weighing acid against anion at a pH would use the answer to build the sample.

**Large (a month or more)**

* **LP5. Scale.** nmrshiftdb2 and the DFT shift sets hold hundreds of thousands of carbons, past
  what an exact kernel handles; a Nyström or inducing-point GP over environments (part B's scale
  work applied to the local kernel) is the route, and it waits until LP2 and LP3 have shown on the
  small sets that the co-field says something a chemist recognises. The ShiftML precedent (SOAP
  with Gaussian-process regression, about 0.5 ppm on protons in molecular crystals) is the number
  to reach, and the co-field is what CMF would add to it.
  **Done 27 October 2026, and it answers the item's premise rather than carrying it out:
  the scale is free and the data is not what is missing.** `cmfqsar/locallarge.py`. The
  rotation-invariant local kernel is a linear kernel on a finite feature map -- the
  autocorrelation of an environment is 255 channels for the five fields, scaled per block
  and cosine-normalised -- so the ridge can be solved in the space of those coefficients rather
  than the space of the samples. `normalised_rows` stops `autocorrelation_kernel` one step early
  and returns the rows whose inner products are the kernel; `primal_fit`, `cross_validate_primal`
  and `choose_lam_primal` are the dual routines of `cmfqsar/localenv.py` computed the other way
  round. It is the same model, not an approximation: on the 5096 carbons of the repository set
  the two sets of out-of-fold predictions differ by 2e-06 ppm, with the folds taking
  13 s and 0.1 s and the memory 0.19 GB against 10 MB. 11 tests,
  and `benchmarks/run_local_scale.py` with `--data-root`, since the set it needs is too large for
  the repository (`docs/public_3dqsar_datasets.md` says how to build it).
  **The learning curve is flat.** On 58705 carbons in 6000 molecules built
  from the whole nmrshiftdb2 dump, cross-validated in 7 s where an exact kernel would
  have been 26 GB: 100 molecules 10.84 ppm; 200 molecules 10.13 ppm; 400 molecules 9.73 ppm; 800 molecules 9.61 ppm; 1600 molecules 9.70 ppm; 3200 molecules 9.83 ppm; 6000 molecules 9.75 ppm. Sixty times the data buys 1.23 ppm and stops paying
  after about eight hundred molecules.
  **What the data could not give, resolution gives.** At the full size, halving the width of the
  distance bins (255 channels to 495) takes the error from 9.75 to
  8.35 ppm, and halving again (975 channels) to 7.76 ppm -- 1.99 ppm
  against the 1.23 ppm that sixty times the data gave. **The model is
  representation-limited, not data-limited**, so the route to the ShiftML number this item names
  is a richer descriptor, which is C5, and not a larger training set, which is this item. The
  scale work is still worth having, because it is what made the question answerable in seconds,
  but it is not the bottleneck it was expected to be.
  **The overlap kernel is the one that needs landmarks, and they work.** Its feature map is a
  function on space, so the dual form is the only exact one; `nystrom_kernel` approximates it from
  landmark environments. On the 1225 aromatic carbons of LP3, 200 landmarks
  (16 per cent of the rank) reproduce the exact q2 of +0.899 and
  100 already give a relative kernel error of 0.001. The environments
  of one site are alike, which is why so few span them. That matters because the exact overlap
  kernel took 71 s on those 1225 samples and grows with the square: the
  58 705 carbons above would be about 45 hours and 26 GB without it.
  **Not done:** no inducing-point Gaussian process, which is what the item asks for by name; the
  landmarks here approximate the kernel and are then used in the ordinary ridge, which is enough
  to measure what the approximation costs but is not a sparse GP with its own variance. No proton
  shifts and no DFT shift sets, and so no comparison with ShiftML on its own ground.
  **The gate for the richer descriptor, run 31 October 2026, and it passes.**
  `benchmarks/run_soap_gate.py` computes the SOAP power spectrum (Smooth Overlap of Atomic
  Positions; one Gaussian density per element around the atom, from the dscribe package) on
  the same carbons and puts it through the same ridge on the same folds. SOAP resolves the
  triangle of the centre and two neighbours; the two-point kernel here resolves only its
  third side. On the 5096 carbons, SOAP at angular order 0, which is two-body like ours,
  matches the two-point kernel (+0.004 [-0.001, +0.008] in q2); the angular orders then take
  the error from 8.15 to 6.62 ppm at the same density width and kernel exponent (+0.008
  [+0.006, +0.011]), and a narrower density with a higher exponent to 5.72 ppm, against 8.82
  for the two-point kernel. That is a larger gain than the 1.99 ppm two halvings of the
  distance bins gave at 6000 molecules, on one fifteenth of the data. On the 1225 aromatic
  carbons of LP3 the sequence over angular order is the same (4.94 to 3.81 ppm; +0.057
  [+0.045, +0.070]) and the best SOAP, 3.50 ppm, is better than the posed overlap kernel in
  its frame, 4.22 ppm (+0.031 [+0.015, +0.052]). **The angular term is the missing piece.**
  The next step is a CMF form of it: the pair sum of the environment resolved over the two
  distances from the centre as well as the distance between the pair, with the field weights
  as the channels in place of the elements. That is what this program would add to SOAP, and
  the gate did not measure it. Results in `benchmarks/results/soap_gate/`.
  **The CMF form of the angular term, built and measured 31 October 2026.**
  `cmfqsar/triangles.py` is the three-distance autocorrelation: the pair sum of the environment
  resolved over the two distances of a neighbour pair from the centre and the distance between
  them, with one weight per field as the channels (`cmf local --triangles`; `--r-max`,
  `--grid-step`, `--grid-sigma`, `--scaling`, `--power`). Three sides fix a triangle, so it
  carries what the SOAP power spectrum carries, in a different basis. `benchmarks/run_triangles.py`
  measures it on the carbons and folds of the gate, with the element indicators of SOAP as an
  alternative set of channels through the same code. Settings chosen on the sets: cutoff 5 A,
  grid step 0.5 A, window 0.35 A, kernel power 1. On the 5096 carbons the five fields reach
  **5.45 ppm against 5.72 for the best SOAP** (+0.001 [-0.001, +0.003] in q2, the same model)
  and 8.82 for the two-point kernel (+0.017 [+0.014, +0.020]); the element channels give 5.47
  ppm (-0.000 [-0.002, +0.002] against the fields), so the basis reproduces SOAP, and fields
  with elements together reach **4.83 ppm**, better than SOAP (+0.003 [+0.002, +0.005]) and than
  either set of channels alone. On the 1225 aromatic carbons the fields reach 4.13 ppm against
  5.19 for the two-point kernel (+0.056 [+0.033, +0.079]) but stay behind SOAP, 3.50 ppm (-0.027
  [-0.050, -0.010]); the element channels in this basis give 3.67 ppm, inside SOAP's interval
  (-0.007 [-0.015, +0.001]), and adding the fields to them gains nothing (3.81 ppm; -0.006
  [-0.035, +0.011]). So the form is right and the fields are a good set of channels on the
  broad set, where they add to the elements, and a weaker set on the aromatic carbons, where
  the shift follows the substitution pattern more closely than the field weights express it.
  A window of 0.35 A is better than 0.5 or 0.7 A on both sets; raising the kernel to a power,
  which SOAP needs, gains nothing here; scaling the channel blocks per field is best for the
  field channels and no scaling for the element channels. The 5 A cutoff costs 32 340 channels
  for five fields and 128 205 for ten, and ten to twenty-five minutes per cross-validation on
  the 5096 carbons where the two-point kernel takes one; 4 A, the default, loses 0.02 ppm on the
  shift set and nothing on the aromatic carbons. What is still open is the ShiftML comparison
  the item started from, which needs its DFT shift sets. Results in
  `benchmarks/results/triangles/`.

* **LP6. Core-electron binding energies: the lines of an X-ray photoelectron spectrum.** X-ray
  photoelectron spectroscopy (XPS) measures the energy needed to remove a core electron. Each atom
  gives one line, so a spectrum is a sum of per-atom lines and the target is a per-atom property,
  as a shift is. The first level to try is C 1s (near 290 eV, a range of about 10 eV). The
  classical model of the shift is a linear regression on the charge of the atom and the
  electrostatic potential at its nucleus, so that regression is a reference beside the counts.
  **Gate:** the local field of LP2 beats the count references and the charge-and-potential
  regression on measured values of molecules larger than the training molecules.
  **Measured 26 November 2026 on C 1s; the gate is not met, and the accuracy of the published
  network is reached without the fields.** `benchmarks/run_xps.py`. Data: the AugerNet release
  (Fouda, Zenodo 10.5281/zenodo.19688196, CC BY 4.0; fetched by `--fetch`, not copied): 2,116
  molecules from QM9 with a computed energy on each of 8,637 carbon atoms, and 113 molecules with
  570 measured gas-phase values, split by the release into 63 validation and 50 evaluation
  molecules. The measured molecules have up to 23 heavy atoms and the computed ones up to 9, so
  the test asks for extrapolation in size. The stored run trains on 1,000 computed molecules
  (4,074 atoms), because the machine had 4.5 GB of free memory; five folds with whole molecules
  held out, one set of folds. A setting is chosen on the validation molecules and scored on the
  evaluation molecules. Mean absolute error in eV, computed set by cross-validation / validation /
  evaluation:

  | Model | Computed | Validation | Evaluation |
  |---|---|---|---|
  | mean of the training set | 1.33 | 2.29 | 2.24 |
  | lookup by bonded environment | 0.55 | 0.88 | 1.07 |
  | linear regression on Gasteiger charge and potential | 0.63 | 0.80 | 0.74 |
  | linear regression on xtb charge and potential | 0.33 | 0.47 | 0.45 |
  | counts to 8.5 A, linear | 0.35 | 0.51 | 0.50 |
  | local field alone, rho 1 (envelope 1.0 A), Gaussian kernel | 0.32 | 0.42 | 0.47 |
  | counts to 8.5 A with the two xtb numbers, Gaussian kernel | 0.12 | 0.40 | 0.71 |
  | counts to 1.8 A with the two xtb numbers, Gaussian kernel | 0.18 | 0.32 | 0.30 |
  | local field, rho 1, with the two xtb numbers, Gaussian kernel | 0.16 | 0.28 | 0.30 |
  | published network, all 2,116 molecules (arXiv 2604.27070) | -- | 0.27 | 0.33 |

  **What holds.** (1) The field alone is level with the references: 0.47 eV on the evaluation
  molecules against 0.45 for the regression on two xtb numbers and 0.50 for the linear counts.
  (2) The charges decide the potential model. With GFN2-xTB Mulliken charges at the given geometry
  (one call of about 0.1 s per molecule) the two-number regression reaches 0.45 eV; with Gasteiger
  charges it reaches 0.74 eV and the coefficient of the potential is near zero. (3) A short-range
  description with the two xtb numbers reaches 0.30 eV on the evaluation molecules, level with the
  published network (0.33 eV) from half of its training molecules. The label calculation itself
  is 0.27 eV from experiment (same preprint), so little is left to gain. (4) **The fields are
  worth a count of bonded neighbours here.** The field model minus the counts to 1.8 A, both with
  the xtb numbers: +0.001 [-0.047, +0.058] eV on the evaluation molecules and -0.019
  [-0.058, +0.023] on all measured atoms (95 % intervals over molecules). (5) **The description
  has to be short-range to transfer in size.** The counts to 8.5 A with the xtb numbers are the
  best model inside the computed set (0.12 eV) and reach 0.71 eV on the evaluation molecules; the
  field at rho 0.25 does the same (0.16 and 0.58). A model chosen by the cross-validation inside
  the computed set is therefore the wrong one for larger molecules: the choice needs measured
  molecules or folds that hold out the largest molecules. Envelopes narrower than 1.0 A (rho 2
  and 4) are not better.
  **Not done:** all 2,116 molecules (about 3 GB for the kernel work); repeated sets of folds;
  the xtb charges as the electrostatic field itself instead of two added numbers; the residual
  of the two-number regression as the target; N 1s, O 1s and F 1s, for which the only open
  measured values found are the 2,800 digitised values of the gas-phase database of the
  University of Tartu (the ionised atom is marked in a formula, not by an atom index); a spectrum
  built from the predicted lines. Results in `benchmarks/results/xps/`. The benchmark is not
  registered in `run_all.py`, because it needs a download and the xtb program.

**Order.** LP1 first and shared with M5. LP2 next, invariant kernel and pKa by difference field,
because it needs no alignment and settles whether the environment field carries the property.
LP3 after LP2 has reported, since its co-field is the point of the exercise but costs the alignment
step. LP4 as D4 arrives, LP5 only if LP3 passes its gate.

### Supramolecular chemistry and host–guest delivery systems: the extensions the fixed host asks for (26 October 2026)

A host–guest complex is the receptor–ligand problem with the receptor known to the atom, and most
of the program applies to it as it stands. What exists: `examples/cyclodextrin/` holds 2671 guests
of seven cyclodextrin hosts with log K as the activity, and two of the hosts (HP-β-CD and
SBE-β-CD) are the excipients of marketed formulations. `benchmarks/run_cyclodextrin.py` measures
the three kernels on every host. The rotation-invariant autocorrelation kernel is ahead of the
aligned kernel on six hosts of seven (mean q² +0.446 against +0.341, atom-type counts +0.323),
because the guests of one host share no scaffold, so no superposition exists to curate. The probe
module (`cmfqsar/probes.py`) already carries a +1 cation probe, so the field an ionophore presents
to a cation is one option of the field set. The two-endpoint model of `cmfqsar/multitask.py` was
written for the Am/Eu extractants, which is itself a host–guest problem; it gives the selectivity
of a host between two guests, or of a guest between a carrier and its biological target, as a
co-field. The `complement` command reads a structure in PDB or mmCIF format and scores guests
against it by field overlap, and a macrocyclic host written as PDB goes through the same path.
The conformal option of `build` gives every predicted constant an interval.

Most questions a delivery formulation asks are functions of the binding constant K, so a model of
K answers them. The solubility gain is the intrinsic solubility times (1 + K·[host]) by the
phase-solubility equation. The release half-life follows from K when association is
diffusion-limited, which it is for small guests. The fraction of the complex that survives
dilution in blood, or displacement by cholesterol and serum proteins, is a mass-action
calculation from K and the concentrations. What the method does not reach is listed at the end.
The items below are what the fixed host asks for beyond a drug series, ordered by the code each
needs. Rule 1 applies with two references: on a guest table of one host, the invariant kernel at
the numbers above; on a series of hosts, the five-field aligned model.

**Small (days each)**

* **SC1. The two-endpoint model on the command line.** `cmfqsar/multitask.py` is reached only
  from `benchmarks/run_multitask.py` or from a Python script. Needed: a `--second-endpoint
  <column>` option of `build`, the task correlation chosen by the evidence or given, both
  endpoints reported by `predict`, and the selectivity written beside the model as a co-field
  when the kernel has one (aligned) and as channel weights otherwise (invariant). The measurement
  needs no new data: 496 guests appear in both the α-CD and the β-CD tables, and the selectivity
  between the two cavities is the first supramolecular two-task problem. Gate: on the shared
  guests the two-task fit is not worse than the two single fits by more than the interval of
  rule 4, and the selectivity channels name the size of the guest, which is the known difference
  between the two cavities.
  **Done 26 October 2026. The gate passes on both halves, and sharing gains nothing.**
  `build --second-endpoint COLUMN` reads the second endpoint from a property of the same file,
  chooses the correlation by the marginal likelihood (or takes `--task-rho`), reports the
  ten-fold cross-validation of both endpoints and of their difference with whole molecules held
  out, and installs the two-task coefficients in the model it saves. `predict` prints both
  endpoints and their difference and writes them as two more columns; `cofield --endpoint
  second|selectivity` draws the other endpoint's maps or the selectivity ones, which for the
  aligned kernel is the selectivity co-field and for the invariant one the channel weights.
  `examples/make_two_endpoint_example.py` joins two shipped tables into such a file
  (`beta_with_alpha.csv`, 1162 guests of the beta table, 496 of them also measured
  against alpha).
  **Measured by `benchmarks/run_two_endpoints.py`** on three pairs of cavities, one invariant
  kernel, the correlation by the evidence, the intervals bootstrapped over the molecules.
  Sharing: beta -0.004 [-0.011, +0.004], alpha +0.005 [-0.008, +0.019] for that pair; beta -0.001 [-0.006, +0.004], gamma +0.032 [-0.011, +0.082]; alpha -0.002 [-0.009, +0.004], gamma
  -0.008 [-0.029, +0.016]. Every interval contains zero, so the first half of the gate passes in the form it was
  written -- not worse -- and the fair reading is that an endpoint with a few hundred molecules
  of its own gains nothing from another.
  **The selectivity is predictable and it names the size of the guest**, which is the second half
  of the gate: q2 +0.273 (beta - alpha, 496 guests), +0.223 (beta - gamma) and
  +0.389 (alpha - gamma); the correlation of the predicted selectivity with the heavy-atom
  count is +0.468, -0.739 and -0.676, against +0.382,
  -0.480 and -0.613 for the measured values. The sign follows the ordering of the
  three cavities exactly: a big guest prefers the wider cavity, and nothing told the model that a
  cavity has a size.
  **Not done:** the primary endpoint must be present on every row, since a molecule without it is
  dropped before any model is built, so a guest measured against the second cavity only is not a
  training molecule on the command line (the benchmark, which works at library level, does use
  them); more than two endpoints are still reached from the application or from Python; and the
  channel reading of the selectivity is printed as numbers, not drawn.
* **SC2. Delivery quantities from the constant.** The three formulas above are not printed by the
  program. Needed: a post-processing option of `predict` that takes the host concentration and,
  where given, the intrinsic solubility, and reports the solubility gain, the fraction bound at a
  given dilution and the release half-life under the diffusion-limited assumption, each with the
  conformal interval of K carried through. Under rule 5 this is a display tool unless a
  phase-solubility set is found to test it. The formulas are standard and a spreadsheet does the
  same, so the item is convenience and is kept small.
  **Done 17 November 2026.** `cmfqsar/delivery.py`: the solubility gain of an A_L
  phase-solubility diagram, 1 + K H_t / (1 + K S0), or its upper bound 1 + K H_t without S0; the
  fraction of the guest bound after diluting D times, the smaller root of the mass balance; the
  release half-life ln 2 K / k_on with k_on at the diffusion limit 8RT/(3 eta) (7.4e9 L/(mol s)
  in water at 25 C) unless given, which makes it a lower bound. `predict --host-conc` with
  `--intrinsic-solubility`, `--guest-conc`, `--dilution`, `--kon`, `--temperature`,
  `--viscosity` and `--activity-scale` (log10 K, ln K, K or dG in kJ/mol) prints them and writes
  them to `--out`, each with the ends of the conformal interval of K when the model has one.
  `write_predictions_csv` takes a format per extra column, because a half-life of nanoseconds in
  seconds printed as 0.0000. Tests (`tests/test_delivery.py`): the gain and the fraction bound
  equal the mass balance solved by bisection; the gain without S0 bounds the gain with any; the
  interval ends are ordered on every scale, the free-energy scale turned round. On
  hydroxypropyl-beta-cyclodextrin (q2 0.571, 90 % interval +/-0.883) the solubility gain of a
  guest at 0.05 mol/L host spans a factor of about 20 across the interval. Still a display
  tool: no phase-solubility set has been found.
* **SC3. A macrocyclic host as a pocket.** `complement` reads proteins. A cyclodextrin,
  cucurbituril or calixarene comes as an SDF file or as a CIF file from the Cambridge Structural
  Database, with no residues. Needed: a reader in `cmfqsar/protein.py` for a host given as a
  molecule file, and a split of the host into its monomer units (one glucose, one glycoluril) by
  ring system, so that the residue profiles of the dialog become monomer-unit profiles. Guests
  are posed into the cavity by the pocket placement of `cmfqsar/docking.py`. The measurement is
  the largest a complementarity score has had: 1162 β-CD guests with a measured constant in one
  pocket, where no protein set in the repository offers more than a few dozen ligands per pocket.
  Gate: the complementarity score correlates with log K. If it does not, the result stands as the
  limit of a one-body score on an endpoint that the solvent drives.
  **Done 27 October 2026, and the answer is the one the item allowed for: it does not
  correlate.** `cmfqsar/protein.py` gained `read_molecule_host`, `host_from_molecule`,
  `monomer_units` and `cavity_frame`: a host given as an SDF, MOL, MOL2 or PDB file is read with
  its repeating units as the residues, the units being its small ring systems with every atom
  outside a ring given to the unit it hangs on and the macrocycle that joins them left out, so
  every per-residue tool of the pocket machinery becomes a per-unit tool. `read_structure`
  dispatches on the extension, so `complement --structure host.sdf` works; `--place-in-cavity`
  threads each guest into the channel -- centroid on the centre of the ring of units, longest
  axis along it -- and refines it there with `cmfqsar/docking.py`, which takes the clashes of a
  guest from dozens to about one. `examples/make_host_structures.py` builds the hosts from the
  SMILES in `hosts.csv`, keeping the most symmetric of forty conformations, a rule that uses the
  symmetry of the molecule and nothing about the guests; the three cyclodextrins come out with
  cavity radii of 2.6, 3.0 and 3.9 A for six, seven and eight sugars, against published values
  near 2.4, 3.1 and 4.0.
  **Measured by `benchmarks/run_host_pocket.py`**, the largest set a complementarity score has
  had: 1162 beta-cyclodextrin guests in one cavity, where no protein set here offers more
  than a few dozen ligands per pocket. The score against log K is -0.348 on beta,
  -0.206 on alpha and
  +0.025 on gamma; the burial gives
  -0.077 on beta. The guest's heavy-atom count alone gives
  +0.348, and with the size held constant the score adds -0.285.
  On beta the hydrophobic term, which a hydrophobic cavity should reward, is the most
  negative of the four (-0.405); on gamma, whose cavity is too wide for these guests to
  touch its walls, every correlation is near zero.
  **The result stands as the limit of a one-body score**, which is what the item said it would
  if it came out this way. Binding to a cyclodextrin is driven by the water that leaves the
  cavity, and an overlap between the guest's fields and the host's has no term for the solvent it
  displaces. The score is a check on a pose, not an affinity, and this is the clearest statement
  of that the repository has, because nothing else here has a thousand ligands in one pocket.
  **Not done:** the host structures are embedded conformations, not crystal ones, so a reader
  with a CSD entry should use it instead; the guest gets one conformation and one pose; and the
  monomer split is by ring system, which is right for the hosts tried and would need a rule of
  its own for a host whose unit is not a ring.
* **SC4. Host–guest sets curated by conditions.** `make_cyclodextrin_examples.py` keeps one window
  of temperature and pH and the median of repeated measurements, and the spread between
  laboratories reaches 3.2 log units for one guest. A second host family should be prepared by
  the same script pattern, with the medium, the counter-ion and the stoichiometry as columns:
  cucurbit[7]uril and cucurbit[8]uril from the published tabulations, and the SAMPL host–guest
  challenge sets (CB7, octa-acid, TEMOA), which are small but measured to a tenth of a
  kilocalorie per mole and are the reference sets of the binding free-energy community. Data
  preparation under rule 6, scripted per set. The first run on each set includes the water probe
  field, which is the closest the field set comes to the hydrophobic effect, so that its value is
  settled by measurement and not by argument.
  **Done 5 December 2026 for the SAMPL sets; the water probe is settled, cucurbit[7]uril is
  open.** `examples/make_hostguest_examples.py` downloads four answer sheets of the SAMPL6 to
  SAMPL9 challenges (repositories `samplchallenges/SAMPL6` to `SAMPL9`, MIT licence; fixed commits,
  SHA-256 checked) and writes eight tables to `examples/hostguest/`: the octa acids OA, TEMOA,
  exo-OA and TEETOA, cucurbit[8]uril twice (SAMPL6, and the drugs of abuse of SAMPL8), the clip
  TrimerTrip and WP6; 87 guests, log10 K as the activity, the median of repeated guests with the
  spread, and the medium, pH, temperature and ITC stoichiometry as columns (left empty where the
  sheet gives none). The structures are written in the charge state of the medium with
  Dimorphite-DL (pH 11.5 to 11.7 for the octa acids, 7.4 for CB8 and WP6). Two kinds of structure
  in the sheets are repaired by rule, with tests: counter-ions written on the nitrogen (WP6) and
  one cation drawn with a carbocation arm (SAMPL7). The non-binders (two) and the SAMPL7
  cyclodextrin derivatives (two guests on nine hosts) are left out. `benchmarks/run_hostguest.py`
  (1 minute): all hosts in one model, the level of each host removed, each guest held out once,
  ridge 0.1 fixed; the five fields, the five fields with the water probe, the water probe alone,
  atom-type counts, a line in the heavy-atom count and the host mean. **Pre-registered gate
  (in the runner):** the water probe helps if the 95 % interval of the paired difference in the
  mean squared error is below zero, does not help if it is inside ±10 % of the error of the five
  fields, and is otherwise not resolved. **Result.** Five fields 1.580, with the water probe
  1.572, host mean 1.788, heavy-atom count 1.815, counts 1.956. The water probe: −0.008
  (−0.089 to +0.065), **does not help**; within host −0.008 (−0.109 to +0.092). The five fields
  against the heavy-atom count: −0.235 (−0.654 to +0.235), not shown better. They remove 12 % of the
  error of the host mean (21 % within a host) and are better than it on five hosts, level on one
  and worse on two (CB8 drugs, WP6). The set resolves a difference of about 0.08 between the two
  field models. The probe stays an option under rule 5. A rank correlation planned as a second
  reported figure was dropped after the first run, since the host mean has -1.00 by construction
  when a guest is held out. **Open:** cucurbit[7]uril (the tabulation of Barrow et al., Chem. Rev.
  115 (2015) 12320, is not open and needs the PDF; Moghaddam et al., J. Am. Chem. Soc. 133 (2011)
  3570, and the reference scale of Org. Biomol. Chem. 19 (2021) 8521 are readable and were not
  entered); SAMPL4 and SAMPL5 (the octa acid and CB7 sheets are not in the public repositories);
  a model with the host in it; a conformer ensemble for the guests.

**Medium (one to two weeks each)**

* **SC5. Host series with a frame given by the cavity.** This is the measurement EC7 names, and
  most of its code exists: the +1 probe, the aligned kernel and the two-task model. What is
  missing is a frame convention. For a crown ether, a cryptand or a calixarene the natural frame
  has its origin at the centroid of the donor atoms and its z axis along the principal axis of
  the donor ring. `cmfqsar/align.py` should offer it as a `cavity` frame beside the substructure
  and field superpositions, so that a host series is aligned by its cavity and not by a scaffold
  that differs between hosts. **The cation-specific radii of EC7 are done (4 November 2026)**, so
  what is left here is the frame convention and the data.
  Measure on log K of Na⁺ and K⁺ for crown ethers and cryptands in methanol from the Izatt
  tabulations, the electrostatic field against the probe field, and the Na⁺/K⁺ selectivity with
  SC1. No machine-readable open copy of those tabulations was found on 4 November 2026 (the NIST
  stability-constant database is licensed), so this item begins with entering log K from the
  papers by hand. EC7 also measured what to expect of the selectivity half: on an ether series the
  difference between two monovalent ions was barely predictable, and a second +1 probe beside the
  first carried no information the first did not. A host series has a physical frame, which few drug series have, so the co-field is
  expected to be readable. Gate: the co-field of the K⁺ constant names the cavity size and the
  donor positions.
  **Done 19 November 2026; the gate is met in part.** `cmfqsar/cavity.py` holds the frame
  (`cavity_frame`, `cmf align --by cavity`, `cmfqsar.align.cavity_align`) and a builder of
  host-ion complexes (`host_complex`). `examples/crowns/` holds 79 crown ethers and cryptands
  with log K of Na⁺ and K⁺ in methanol at 25 °C, entered by hand from Table I of Izatt et al.,
  Chem. Rev. 85 (1985) 271; 215 of the 220 values were found again by a program in the text
  layer of the scan. `benchmarks/run_crowns.py` measures it in 3 minutes.
  **The geometries are not energy minima.** GFN1-xTB, GFN2-xTB and GFN-FF draw the K⁺-O contact
  too short (2.50 A with GFN1 against 2.78 A from the ionic radii) and leave the ion of
  15-crown-5 on three or four of its five oxygens, so each host is optimised with every ring
  donor held at the sum of the ionic radii from the ion.
  **Prediction.** The five fields in the cavity frame lose to counts read from the formula on
  both constants (q2 +0.423 against +0.718 for K⁺ and +0.256 against +0.483 for Na⁺, random
  folds; the paired intervals exclude zero), and adding them to the counts gains nothing. The
  frame is worth little against the alignment-free kernel. The electrostatic field beats the
  potassium and sodium probe fields, which is the comparison EC7 left open. With whole families
  held out the fields beat the counts on the selectivity only (+0.320 against -0.111). The
  two-task model of SC1 equals a model of the difference, and two separate models are much worse.
  **The gate.** The co-field of the K⁺ constant is reproducible (two halves of the hosts
  correlate +0.49, shuffled constants -0.02). Read as the effect of one acceptor atom, it marks
  with all hosts the donor on the axis above the ring, which 7 of 9 cryptands have and 4 of 70
  other hosts; on the 70 monocyclic hosts its largest loss is at the donor ring of 12-crown-4
  (2.00 A), it turns to a gain at 2.60 A (2.48 to 2.71) and the gain is largest at 2.75 to
  3.00 A, where the donor ring of 18-crown-6 is (2.70 A). It names the ring that binds best and
  not the size of the ion: the map of Na⁺ has its gain at the same radius. It does not name
  positions around the ring, because the frame leaves the turn about z free.
  **Left:** the 1991 and 1995 reviews, whose structures are numbered on drawn charts; calixarenes;
  and a geometry method that gives the complex as a minimum, without which the cost of wrapping
  the ion does not enter any field.
* **SC6. What an invariant model says about a guest.** The invariant kernel has no co-field, so a
  model of a guest table cannot show where on the guest binding is gained or lost, which is the
  question a formulation chemist asks. The channel sum is a sum over the atoms of the molecule,
  so it splits into one contribution per atom, as the overlap kernel does; this is the
  decomposition M5 asks for, on a molecule rather than a cell. Needed: the per-atom contribution
  in `cmfqsar/invariant.py`, atoms coloured by it in the viewer, and the chart of weight against
  distance per pair of field types that NT9 asks for. Gate: on β-CD the contributions name the
  group that enters the cavity (adamantyl, phenyl, cyclohexyl), which is known chemistry.
  **Done 26 October 2026, and the gate passes on beta-cyclodextrin.**
  `cmfqsar/invariant.py` carries `channel_coefficients`, `atom_contributions` and
  `pair_contributions`: a channel is a double sum over atom pairs and the prediction is a fixed
  linear functional of the channels, so a pair is one term of the prediction, divided equally
  between its two atoms. The numbers add up to the prediction minus the bias exactly, for kernel
  ridge and for a support-vector model alike, and the tests assert that to the last digit.
  `CMFModel.atom_contributions` now answers for this kernel as it does for the aligned one, so
  the report lists the largest contributions and the viewer colours the atoms by them with no
  further work; `--ac-chirality` is refused by name, since a triple has no place in a split over
  two atoms.
  **Measured by `benchmarks/run_guest_atoms.py`** on three cyclodextrin tables, with the
  contributions taken out of fold so that a guest's own constant never enters its own
  explanation, hydrogens reported on their heavy neighbour, and the statistic the mean share per
  heavy atom inside a group minus the mean outside it. On beta-cyclodextrin (1162 guests,
  invariant q2 +0.447) the three groups that enter the cavity are all positive --
  adamantyl +0.0646 (6 guests), cyclohexyl +0.0378 (122), phenyl +0.0158 +-
  0.0041 (817) -- and the three polar groups all negative: carboxyl -0.0366,
  hydroxyl -0.0916, amine -0.0886. The order among the three is the order of the affinity
  they are known to give.
  **On the other two hosts the reading does not hold**: alpha-cyclodextrin, whose cavity is too
  narrow for a benzene ring, gives phenyl -0.0158 and carboxyl +0.0703; gamma, whose
  cavity none of these groups fills, gives all three below zero (-0.0333 phenyl,
  -0.0558 cyclohexyl). The arithmetic is exact on all three, so what differs is whether the
  group a chemist would name is the one that host's data makes the model lean on.
  **It is a statement about a series, not about one molecule.** Against a null that shuffles the
  numbers among the atoms of the same molecule, the group's z is +0.35 for phenyl and
  +1.38 for adamantyl: within one guest the group does not stand out far above the spread
  of its own atoms, and what is solid is the mean over hundreds of guests.
  **Not done:** the chart of weight against distance per pair of field types (NT9) is not drawn;
  the split over field *pairs* is reported as numbers only; and the surface and periodic
  invariant kernels keep their own feature builders, so neither has the split yet.
* **SC7. Design on a guest table.** `cmf design` runs on a topomer model only, because the
  candidate substituents need a pose. On an invariant model no pose is needed: a candidate built
  by substituent replacement is embedded once and its autocorrelation computed, and the ranking by
  prediction, posterior standard deviation and acquisition score runs unchanged. Needed: the
  design module accepting an invariant model, with the topomer step skipped. The field-difference
  annotation needs a frame and is replaced by the contributions of SC6. Gate: leave-one-fragment-
  out on β-CD, with the known strong binders recovered at the top of the list.
  **Done 26 October 2026, and the gate passes at the top of the list.**
  `design(pose="molecule")` builds a candidate as a whole molecule -- `whole_molecule` puts the
  core and its groups back together, which is the inverse of the cut, and `embed` gives it one
  conformation -- and the rotation-invariant kernel scores it without a frame.
  `cmf design --kernel autocorrelation` fits that model on the table and takes this route; the
  field-difference annotation, which needs a frame, is replaced by the atom contributions of
  SC6, reported as how much of the prediction comes from the group that was put in. The route is
  refused for an overlap kernel, where a candidate with no frame cannot be scored, and a flat
  acquisition score -- expected improvement when the best molecule of the table is out of reach,
  which is the normal case here -- is reported as not being a ranking.
  **Measured by `benchmarks/run_guest_design.py`** on the 1162 guests of the beta-cyclodextrin
  table, leave one group out: for each group of an eleven-group library of R-COOH, every guest
  carrying that group is removed and the library is ranked by a model fitted on the rest.
  Spearman +0.709 over the 10 groups whose acid is a measured guest.
  **The two kinds of row are not equally hard**: removing the molecule alone leaves the model its
  relatives (mean absolute error 0.26 over 6), removing every guest
  that carries the group does not (0.95 over 4, bias
  -0.73), and a group the table no longer holds is pulled towards the mean.
  **The gate is about the top of the list and it passes**: adamantyl, whose six guests measure
  2.9 to 4.3 against a median near 2 and whose own acid is not in the table, comes first of
  11 with all six removed; cyclohexylmethyl, the strongest measured group that was fully
  held out, comes second. Over every row the 4 groups measuring 3.0 or more have
  mean rank 5.0, so the list is useful at the top and not in the
  middle.
  **Not done:** the candidate gets one embedded conformation, not an ensemble, so a flexible
  group is represented by one shape; the library is a hand-made list of R groups and nothing
  enumerates it from the table; and the loop still varies one position of one parent.

**Large (a month or more)**

* **SC8. Porous carriers.** Drug loading in a MOF or in mesoporous silica is M7, the periodic pore
  frame, and nothing substitutes for it; SC8 is M7 measured on a drug-loading set. The data are
  the difficulty: published loadings are per formulation, with the solvent and the activation
  differing between studies, and the first task is the reproducibility check that the
  nanotechnology section prescribes.

**What this does not cover.** Carriers without a defined atomic structure: liposomes, micelles,
polymer nanoparticles and dendrimers have no host geometry. Partition into such a carrier can be
modelled from the guest side, but that endpoint is largely lipophilicity, and `cmf diagnose` is
expected to report that a one-dimensional descriptor does as well as a field. Ternary and 1:2
complexes (drug, cyclodextrin and polymer) break the one-guest-one-host sample of the data format
and wait until SC1 to SC7 have reported. The hydrophobic contribution to binding in water is a
property of the medium, not of the guest; the water probe is the closest the fields come, and SC4
measures it. Permeability, uptake and pharmacokinetics are not functions of a molecular field.

**Order.** SC1 and SC4 first: they need no new science, and they give the second host family and
the two-task command that every later item measures with. SC5 next, because a host series with a
cavity frame is the case where the co-field is expected to work, and EC7 has been waiting for its
set. SC6 before SC7, since the design loop on a guest table is unreadable without the
contributions. SC3 as the docking placement allows. SC2 at any time. SC8 is M7.

### Physical organic chemistry: a planar series in a frame given by rule (29 October 2026)

The COMPAS-1 study (`cmfqsar/pbh.py`, `benchmarks/run_compas.py`, measured in
`benchmarks/results/compas/`, manual section *A frame by rule: the gap of polybenzenoid
hydrocarbons*) is the first CMF model of a quantum-chemical property on an enumerated chemical
space: the HOMO–LUMO gap of the 8,678 cata-condensed polybenzenoid hydrocarbons of COMPAS-1D
(Gershoni-Poranne group, 2022). It came from an outside brief — a one-page proposal for a
computational-chemistry group — and was built inside the repository rather than as the separate
package the brief proposed, because every piece but five already existed. What it added:

* a planar frame by rule (`canonical_frame`): the inertia axes of the heavy atoms, the signs of
  the in-plane axes fixed by a fixed sequence of odd moments, and the third-, fourth- or
  sixth-moment direction where the in-plane moments are degenerate; the kernel-based choice
  among the four frames (alignment by prediction confidence) as an option;
* the typing scheme `pbh` (rim carbon, two-ring carbon, three-ring carbon) for the indicator
  fields, on the command line and in the application;
* **ring-centred fields**: one Gaussian per ring centroid, in one field per annulation class
  (terminal, linear, angular, branched) or weighted by the Clar-sextet share, carried as
  pseudo-atoms of the molecular field so that the kernel, the co-field and rule 3 need no change
  (`ring:<class>` in a field set, `FieldSet.create(ring_classes=...)`);
* rule 3 summed per ring (`ring_contributions`), and `mae` beside `rmse`;
* a COMPAS reader that matches the SMILES to the xyz atoms by graph and refuses a mismatch.

What it settled. The gap of a benzenoid is topology: the steric field alone reaches a test R² of
0.42 (five random 80/10/10 splits), the carbon-class indicator fields 0.49, the four ring-class
fields alone 0.65, and the four groups together 0.78 (q² 0.83, MAE 0.13 eV); the Clar-sextet
ring field on top takes that to 0.87 (q² 0.87, RMSE 0.14 eV, MAE 0.11 eV). On the
size-extrapolation splits — train on fewer than N rings, test on N — the sets without a ring
field have negative R² and the sets with one are positive (0.44 to 0.78), which is the one
result a proposal can rest on: the ring field is what carries over to larger molecules. The
frame costs nothing: a planar molecule needs no alignment step and the rule leaves nothing to
fit. The co-field of the ring-class fields over a six-ring reference molecule and the per-ring
contributions of four test molecules are drawn by the benchmark.

What it leaves open, in order:

* **PBH1. The Nyström path on COMPAS-1x, done** (34,072 molecules at GFN2-xTB, `--stage
  scaling`): with the attenuations and ridge of the COMPAS-1D model, 500 landmark molecules give
  q² 0.78 and test R² 0.80, and 1,000 and 2,000 give the same to three decimals while the rank
  of the feature map grows only from 2,244 to 2,722. The fields of planar molecules in one frame span a
  few thousand directions, so the 34k set is a quarter of an hour of kernel evaluation against a
  few hundred landmarks. Two things the run taught: the landmark path has to run on the compiled
  kernel engine (the NumPy path is single-threaded, and `fit_low_rank` builds the feature map
  three times), and the attenuations were not searched on the 34k set.
* **PBH2. A NICS-weighted ring field, replaced by a geometric one and calibrated (30 October
  2026).** A NICS field for the set is a week of serial ORCA on one desktop (5.5 min per six-ring
  molecule), so the field built is the HOMA index of every ring from the bond lengths of the DFT
  geometry (`ring:homa`, group F), and NICS(1) was computed for the 179 molecules of up to seven
  rings as its calibration (`--stage nics`): r = −0.77 between HOMA and NICS(1)zz over 1,158
  rings, −0.50 for the Clar share; the linear rings are the most shielded by NICS and not the
  most bond-equalised by HOMA, so a NICS field would weight them more. The HOMA field beats the Clar field in
  the linear model by the MAE (0.097 against 0.108 eV) and on the size splits (R² 0.83 against
  0.70 on the ten-ring molecules); the two together under the Gaussian layer give 0.050 eV MAE
  and R² 0.93 on the ten-ring molecules. The sum of the HOMA indices added to the counts takes
  the additivity scheme from 0.70 to 0.80. What is left is the NICS field itself on a cluster,
  and HOMA parameters for bonds to boron.
* **PBH3. Peri-condensed systems (COMPAS-3), done (30 October 2026)**: 8,844 molecules, the
  `C.3r` carbons and the fifth annulation class `peri` (every molecule holds one). The picture
  of COMPAS-1D repeats: ring classes alone 0.46, with the Clar field 0.83, with Clar and HOMA
  0.90 (linear), 0.097 eV RMSE and 0.072 eV MAE with the layer, R² 0.86 on the 6,891 ten-ring
  molecules from 1,953 smaller ones (descriptor forest −2.3). The linear four-group model is
  ill-conditioned on this set (a float64 refit moves one test prediction by 0.89 eV), so its
  per-ring reading is not usable here.
* **PBH4. Hetero-atom systems (COMPAS-2), measured on a 10,000-molecule subset (30 October
  2026)**: atom types N, N.H, O, S, B, B.H, one ring field per ring type (group R), the HOMA
  field, no Clar field. The best layered model explains 69 % of the variance (0.38 eV RMSE on a
  spread of 0.68 eV; 0.60 on the ten-ring molecules, against 0.56 and 0.43 for the descriptor
  forest and 0.51 and 0.36 for the additivity scheme); the steric attenuation goes to the
  narrow end of its grid and the ridge to a hundred times that of the benzenoid sets or more,
  because the inertia frame depends on the masses and molecules of
  one skeleton with different hetero atoms do not lie on top of each other. The next item on this
  set is a frame from the skeleton, not from the masses; the full 52,000 go through the landmark
  path unchanged.
* **PBH5. Δ-learning xTB → DFT, done in the residual form (30 October 2026)**: a straight line
  in the GFN2-xTB gap leaves 0.047 eV RMSE and 0.036 eV MAE; the layered field model on the
  residual reaches 0.026 ± 0.002 eV RMSE and 0.018 ± 0.001 eV MAE (0.030 eV on the ten-ring
  molecules), inside the range of the published graph networks for one xTB calculation per
  molecule. The multi-task form (`cmfqsar/multitask.py`) was not run.
* **PBH6. The grids (done 7 November 2026).** The published geometric graph networks
  (Weiss et al., J. Org. Chem. 2023, Table 1) reach a test MAE of 0.011 to 0.022 eV on the same
  8,678 molecules and a random split like ours; the sequence model on augmented annulation
  strings (Fite et al., J. Phys. Org. Chem. 2023) 0.05 eV; the field models here 0.11 to 0.13
  eV, with the steric attenuation at the top of its grid and the ridge at the bottom (1e-4) for
  every set with a ring field. The gap is fixed by the ring arrangement to a precision that the
  overlap of wide Gaussians does not resolve. Measured the same night (`--stage resolution`):
  the attenuation grid extended to 0.02 to 20 Å⁻² and the ridge down to 10⁻⁶ change nothing
  (0.11 eV), and the Gaussian kernel layer on the same kernel halves the error to 0.056 ± 0.004
  eV MAE, R² 0.964 ± 0.005 over three seeds, level with the annulation-string network and
  ahead of the descriptor forests, three to five times behind the graph networks. The
  resolution was the nonlinearity, not the width. On the size-extrapolation splits the layer
  gains as much: trained on the 2,270 molecules of up to nine rings, the layered five-group
  model predicts the 6,408 ten-ring molecules with R² 0.92 and RMSE 0.113 eV (linear 0.70 and
  0.213 eV; the descriptor forest −0.16). Nothing published measures the size-extrapolation
  split, which stays the field model's own claim. The two things left over were measured on 7
  November 2026 and finish the item. **The wider grid of layer widths** (`--stage resolution
  --wide-gammas`, stored apart in `resolution_wide_1D.json` and reported in its own table):
  nothing better is hidden under the edge the first grid stopped at. The criterion the width is
  chosen on changes by at most 0.016 eV between gamma 0.03 and 0.25, while from 0.25 to 8 it
  grows by 0.05 to 0.21 eV, so the minimum is a broad plateau that the first grid already
  reached. On the seven searches of ten where the wider grid moved the choice, the held-out
  error got worse, by up to 0.038 eV; on {A,B,C,D,E} trained up to eight rings it picked gamma
  0.03 and gave back the whole gain of the layer (test MAE 0.183 eV against 0.145 eV at 0.25,
  and 0.181 eV for the linear model). The reason is general enough to keep: the width is chosen
  by cross-validation inside the training part, which holds the smaller molecules, and there a
  layer wide enough to be almost the linear kernel loses little, while what the layer is worth
  shows on the larger molecules that are held out. The default grid therefore keeps its lower
  edge, now as a measured choice. **The Shapley reading** (`--stage ringshapley`, one ring as
  one player, every coalition evaluated, so the values are exact): for the linear model the
  Shapley values are rule 3's own per-atom shares summed over the same players, equal to within
  10⁻¹⁰ eV, so the stored per-ring decomposition differs from them only in giving half of a
  shared atom to each of two rings — a convention that moves a ring's value by 3.3 to 8.5 eV on
  these molecules. The layered reading cancels much less than the linear one: its absolute ring
  values sum to 1.7 to 3.1 times what they explain, against 4.5 to 61 times, where single
  values reach 10 eV on a prediction of 1.8 eV. And the two readings differ, rank correlation
  −0.15 to +0.66, so the layer changes which ring the gap is attributed to and not only the
  error. The model that gives up the co-field has the more stable reading of the two, which was
  not the expected result. Open: a Shapley reading of the field groups rather than the rings,
  and the same reading on a hetero-atom set, where a ring is not only a ring.
* **PBH7. Planarity and reflection.** Measured on 30 October 2026: 89 % of the COMPAS-1D
  molecules have a heavy atom more than 0.5 Å from their best plane (median 1.48 Å), most
  ten-ring cata-condensed isomers holding a fjord; COMPAS-3D median 1.21 Å. The frame is defined
  for them, but a mirror image lands in the mirrored frame and the model is not symmetric under
  reflection although the gap is. A kernel averaged over the two faces (the z-flip of one
  molecule) is one line and was not run.

* **EC11. A computed series of substituted porphyrins for HER and ORR, first batch done 17 November
  2026.** EC8 found a single-atom site too symmetric for a frame on the metal to resolve, and no
  machine-readable series of molecular catalysts gave a hydrogen and an oxygen descriptor with the
  ring varied, so the series is computed (`examples/make_porphyrin_examples.py`, data in
  `examples/porphyrin/`, benchmark `benchmarks/run_porphyrin.py`). Each of 54 listed porphyrins
  has Co or Fe in the ring and one adsorbate (none, H, OH, O or OOH) on one face. Geometries come
  from GFN2-xTB, energies from ORCA at r2SCAN-3c with a water model, the lowest spin state of each
  species, and the descriptors from the computational hydrogen electrode (ΔG_H, ΔG_OH, ΔG_O,
  ΔG_OOH, the ORR limiting potential). **Done:** the first batch of 21 porphyrins (about 22 hours;
  21 Co and 19 Fe complexes have all descriptors; two bare iron triplets did not converge, and
  seven cobalt-oxygen doublets use the quartet). **Measured:** the overlap kernel in a frame fitted
  to the 24 core atoms (mean distance 0.08 Å), the same kernel in the principal-axes frame and in
  the file's frame, the invariant kernel, a count of the substituents by position and a linear
  regression on the Hammett constants, with the ridge and the width chosen inside each training
  part, on random folds, leave-one-out and substituent-out folds, with and without the
  phthalocyanine. **No field kernel is clearly better than the Hammett regression.** For cobalt
  the Hammett regression is better than the overlap kernel for ΔG_H, ΔG_OH and ΔG_O (intervals
  exclude zero); for iron the overlap kernel is slightly ahead on the ORR limiting potential
  (0.024 V against 0.030 V, interval contains zero). The spread of the descriptors is small
  (cobalt ΔG_OH sd 0.17 eV with the phthalocyanine, 0.08 without; iron limiting potential sd
  0.04 V), below the usual error of one functional. **Not done, by decision:** the other 33
  porphyrins (about 25 hours more); the first batch gives no sign that they would change the
  verdict. **Open:** the spin order of iron is uncertain at this level (OH and OOH states within
  0.1 eV); the sign of the normal of the ring is arbitrary for out-of-plane substituents; there is
  no measured activity for these complexes.

* **EC12. HER and ORR on bimetallic alloy surfaces, done 19 November 2026.** EC8 and EC11 had too
  little structural variation. The set of Mamun et al. (Scientific Data 6 (2019) 76; Materials
  Cloud record xxdhq-f1v83, CC BY 4.0) has 1,928 slabs of 37 elements (a 2 x 2 cell of three
  layers) with H on 1,918 of them and OH on 213. The published files give only raw Quantum
  ESPRESSO logs, so `examples/make_alloy_examples.py` reads 17,212 H logs and 4,060 reference
  logs, matches each adsorbed slab to its bare slab (95.9 % matched), computes the adsorption
  energies, finds the site (top, bridge, fcc, hcp, subsurface) and removes 25 % duplicate
  geometries. Data in `examples/alloy/`; benchmark `benchmarks/run_alloy.py`. **Log faults:** the last
  position block of a log is the next, uncomputed step; the reader of ASE fails on 2,196 logs;
  458 logs hold several single-point runs; cells use different vectors and origins.
  **Measured:** two kinds of task. For a *slab* (target: the lowest energy over its sites) and for
  a *site* (target: the energy at that site), field kernels against element fractions, fractions
  by layer, tabulated element properties, and, for sites, the properties of the binding elements
  with the slab elements. Folds: random, slab-out and alloy-out; the kernel and ridge are chosen
  inside each training part. **Slab, H:** the best reference (mean properties of the whole slab,
  MAE 0.189 eV) is slightly better than the best field method (0.199 eV; +0.011 eV, interval
  +0.003 to +0.018). **Slab, OH:** indicator fields are better with random folds (-0.025 eV) and
  not with alloys held out. **Site, H:** the overlap kernel with extended fields beats the
  element-name and element-property references on new slabs (MAE 0.216 against 0.268 eV) and on
  new alloys (0.216 against 0.267 eV). Neighbour-count references (atoms of each element in four
  shells around the same point, added on 19 November with `--task counts`) halve that lead: the
  best of them has 0.244 eV (slabs held out) and 0.243 eV (alloys held out), so the difference
  is -0.027 eV, interval -0.040 to -0.015 in both. **Shell properties** (added on 19 November
  with `--task shells`, results in `results/alloy/shells.json`) remove the rest of the lead. Per
  shell (up to 2.5, 3.5, 4.5 and 6 A) they take the number of atoms and the sum of the
  standardised element properties, with the site kind, standardised columns and a Gaussian
  kernel. For H their MAE is 0.174 / 0.201 / 0.200 eV (random / slab-out / alloy-out), and the
  overlap kernel minus them is +0.035 [+0.024, +0.046], +0.016 [+0.004, +0.027] and +0.016
  [+0.005, +0.027]. **Site, OH:** no field method beats the references. The shell properties
  reach 0.208 / 0.220 / 0.222 eV, and the overlap kernel is worse by +0.032 with each kind of
  fold. A one-off check on H with slabs held out (not part of the benchmark) found why the
  neighbour counts are weaker. Starting from the shell properties: without the atom count of
  each shell, 0.222 eV; without standardised columns, 0.220 eV; with the first shell at 2.3 A
  instead of 2.5 A, 0.205 eV. All three together give the 0.246 eV of the neighbour-count
  property sums. **Graph neural network** (added on 19 November with `--task gnn`,
  `benchmarks/alloy_gnn.py`, results in `results/alloy/gnn.json`): a SchNet-type network in plain
  PyTorch, 3 layers of 32 features, edges up to 5 A, learned element vectors and the nine
  element properties of the references, no site kind; an ensemble of 3 members, each stopped on
  an inner validation part of the same kind as the test part. The network has the smaller error
  than the best field method, the best reference and (sites) the shell properties in every row.
  MAE (eV), random / slab-out or alloy-out: **slab H** 0.117 / 0.117 (references 0.189 / 0.190,
  fields 0.199); **slab OH** 0.176 / 0.193; **site H** 0.098 / 0.136 / 0.137 (shell properties
  0.174 / 0.201 / 0.200, so -0.076 [-0.085, -0.068] / -0.064 [-0.072, -0.056] / -0.063 [-0.072,
  -0.055]); **site OH** 0.186 / 0.192 / 0.196 (shell properties 0.208 / 0.220 / 0.222, so
  -0.022 [-0.028, -0.016] / -0.028 [-0.036, -0.020] / -0.026 [-0.033, -0.020]). The only
  interval that includes zero is slab OH with random folds against the best field method
  (-0.016 [-0.034, +0.002]). One training on 2,500 sites takes about 45 minutes on one core
  with the machine full, 5 minutes with it free. Pilot: three settings on the inner folds of
  one training part only. **Trap:** on a CPU the Gaussian distance features hold denormal
  numbers, which made every matrix product about 40 times slower until
  `torch.set_flush_denormal(True)`. **Verdict:** a smooth field of the site environment adds
  nothing to a count of the atoms and their properties at each distance from the site, for H or
  for OH, but a learned network on the same atoms beats both by 0.02 to 0.08 eV; the shell
  counts are not the limit of the data. **Ablation** (`--task ablate`, results in
  `results/alloy/ablation.json`; H sites, slabs held out, 7 variants of 3 members, seeds paired
  by fold and member): the full network has MAE 0.135 eV against 0.201 for the shell properties
  (-0.066 [-0.074, -0.058]). Distances replaced by the centre of four shells: +0.036 [+0.029,
  +0.043], more than half of the gap. A network with about the shell properties' own information
  (one layer, four shells, tabulated properties only, no site kind, nothing beyond 5 A) still
  beats them by -0.031 [-0.039, -0.022]: the other part of the gap is the learner (0.031 +
  0.036 = 0.067). No learned element vectors, no tabulated properties, or one layer: about +0.010
  each (the two element inputs replace each other). One network 0.150, the mean of three 0.135
  (0.015 [0.013, 0.017]). Site kind added: +0.002 [-0.001, +0.006], nothing. The 0.010 changes
  are about the seed spread of one network (members 0.145 to 0.154); a repeat of the full
  network gave 0.135 against 0.136. **Ablation on OH sites** (`--adsorbate OH`, results in
  `results/alloy/ablation_OH.json`): the full network has 0.193 eV against 0.220 for the shell
  properties (-0.027 [-0.034, -0.020]). Here the learner gives nothing: the network with the shell
  properties' information (one layer, four shells, no learned vectors) is no better than they
  are (-0.001 [-0.010, +0.010]). The gap comes from three layers (+0.017 when removed), exact
  distances (+0.010) and the ensemble (one network 0.205, three 0.193; 0.012 [0.010, 0.013]);
  learned vectors +0.003 and tabulated properties +0.005 matter little; the site kind helps a
  little (-0.004 [-0.007, -0.001], weak). Not done: other folds, tuning for each variant, a
  network with field input, an equivariant network. A tutorial was planned on this set
  and dropped for the first reason. **Not done:** the O and OOH energies
  (O.tar.gz, 6.1 GB, not downloaded; the set has no OOH, so no ORR limiting potential); the
  converged-only variant of the site tasks.

* **PO1. A catalytic series with a shared frame, done 5 November 2026.** The catalysis bullet of
  H named ligand libraries with a shared frame and a rate or a selectivity as the activity, and
  EC4, EC8 and EC9 recorded that no such series could be found in machine-readable form. One
  was: the screen of Zahrt, Henle, Rose, Wang, Darrow and Denmark (Science 363 (2019) eaau5631),
  43 BINOL-derived chiral phosphoric acids on 25 imine–thiol combinations, 1,075 N,S-acetal
  formations with their enantiomeric excess, public in the DeepReac repository
  (`docs/public_3dqsar_datasets.md`). The target is ΔΔG‡ at 298.15 K, the difference of two
  rate constants, so this is the first measured kinetic selectivity in the repository.
  `examples/make_denmark_examples.py` assembles the catalysts from the published fragments,
  gives all 43 the same axial configuration and places the phosphoric acid in a frame (phosphorus
  at the origin, acid oxygens on +z, the two C2 images as an ensemble); `benchmarks/run_denmark.py`
  is the two-endpoint model of SC1 with 25 endpoints, the covariance by the evidence, and the
  baseline that predicts the same thing without a field on every split. **Measured:** each
  catalyst held out in turn, MAD 0.224 kcal/mol (q² 0.82) against an endpoint-mean baseline of
  0.458 (0.17), difference −0.236 [−0.340, −0.142] over 1000 catalyst bootstraps; reactions
  10-fold, 0.148 to 0.164 against the additive catalyst + endpoint model at 0.183; each substrate
  combination held out, 0.158 against 0.186. The published model reached 0.211 on 19 held-out
  catalysts trained on 24 and 0.161 on new substrate combinations, so the field model is at the
  published accuracy on both kinds of split. **The frame is the result:** on the catalyst holdout
  the steric field alone gives q² 0.76, the hydrophobic 0.63, the electrostatic 0.41, and the same
  fields through the rotation-invariant kernel 0.26; the co-field, averaged over the endpoints,
  puts positive steric weight at the 3,3' ipso carbons flanking the acid and negative weight 3 to
  5 Å over the pocket (manual section *A kinetic selectivity as the activity*, README of the
  same name). **Not done:** a thiol no catalyst was run on is not predicted (0.406 against a
  baseline of 0.399), because the one-hot substrate descriptors know nothing about an unseen
  thiol and the aliphatic and aromatic thiols differ by 0.6 kcal/mol in their means; a field of
  the substrate aligned on its reacting group is the form that could carry it. The two worst
  catalysts have a methylene or a silicon between the scaffold and the aryl group, a conformer
  choice the lowest MMFF structure makes once; the ensemble of D8 on this series is one command
  (`--ensemble`, not yet written for this builder). The sign of the axial configuration is
  consistent across the 43 but not known to be (R) or (S); a co-field drawn for a design would
  need the enantiomer stated. EC9's potential-dependent target is not touched: this series has one
  condition.
  **Measured again 14 November 2026, after one structure was repaired.** The catalyst with SF5
  groups (`181_i`) had been minimised with UFF, which moved its fluorines 6 to 8 A from the
  sulfur and opened the biaryl dihedral to 71 degrees. The builder now finds its conformers with
  CF3 in place of each SF5 group and sets the groups to regular octahedra. A control run of the
  present program on the old files reproduces the stored summary exactly, so the changes are the
  repair. The numbers above are those of the first measurement. All five fields: unchanged, MAD
  0.224 and q2 0.82 on the catalyst holdout. Field by field: electrostatic 0.34 (was 0.41), the
  hydrogen-bond acceptor field 0.20 (was -3.4), and the rotation-invariant kernel 0.51 (was
  0.26) at the same width.
  **The invariant kernel given a search of its own, the same day.** It had been run at its
  default width of 0.75 A only, while the attenuation of the framed kernels was chosen from six
  values. `benchmarks/run_denmark.py` now runs six widths, reports each, and takes the one with
  the highest evidence: q2 0.75 at 0.15 A, **0.70 at 0.35 A (chosen)**, 0.48 at 0.75 A. The five
  fields in the frame minus the chosen one: **+0.13 [+0.05, +0.26]** over the catalysts, and the
  interval excludes zero at every width. So the frame is worth a measured and modest part, and
  the sentence "the frame is the result" above overstated it twice: by one faulty molecule and
  by a reference that was not tuned.
* **PO2. A reaction yield with several components in frames, done 15 November 2026.** The
  first table in the repository whose sample is a combination of molecules: the Buchwald-Hartwig
  screen of Ahneman, Estrada, Lin, Dreher and Doyle (Science 360 (2018) 186-190), 4-methylaniline
  coupled with 15 aryl halides under 4 ligands, 3 bases and 22 isoxazole additives, 3,955
  measured yields, MIT licence through the Yield-BERT repository (`docs/public_3dqsar_datasets.md`).
  `examples/make_buchwald_examples.py` puts each aryl halide in the frame of its C-X bond (four
  images) and each isoxazole in the frame of its N-O bond (two images); ligand and base enter by
  name. `benchmarks/run_buchwald.py` fits a kernel ridge regression on the ANOVA kernel, the
  product over the components of (1 + the component kernel), with every setting and the ridge
  chosen by a three-fold cross-validation inside the training part of the same kind as the
  outer split. Designs: the ten published random 70/30 splits, the four published splits that
  hold out five additives each, each additive held out (22 folds) and each aryl halide held out
  (15 folds), with 1000 bootstraps over the held-out components. Eight descriptions of the two
  built components: one-hot main effects, one-hot with all interactions, Morgan fingerprints,
  RDKit descriptors, fields with no frame (the invariant autocorrelation kernel), fields in the
  frames, and both field kernels under a Gaussian layer.
  **Measured** (R2; random / additive tests / each additive out / each aryl halide out): names
  only 0.909 / 0.683 / 0.626 / 0.243; fingerprints 0.937 / 0.727 / 0.713 / 0.696; fields with no
  frame 0.909 / 0.670 / 0.657 / 0.724; fields in the frames 0.841 / 0.537 / 0.545 / 0.720; fields
  in the frames with a Gaussian layer 0.917 / 0.545 / 0.579 / 0.659. Published on the same splits:
  Yield-BERT 0.951 / 0.73, DFT descriptors with a random forest 0.92 / 0.69. **Four findings.**
  (1) A new aryl halide needs the names of its parts, and fingerprints, descriptors and fields are
  level with them at 0.66 to 0.72 (the name of the whole aryl halide gives 0.24; see the note on the
  names of the parts below). (2) On a new additive, fields with no frame are not clearly
  better than names (+0.032 [-0.051, +0.128]); fingerprints are best and reach Yield-BERT on the
  four published tests. (3) The frame costs on the additives: fields in the frames minus fields
  with no frame -0.133 (range -0.208 to -0.093) on the additive tests and -0.112 [-0.184, -0.029]
  with each additive out, and -0.004 [-0.076, +0.063] with each aryl halide out. The +0.13 of
  PO1 is therefore a property of that series, where the varying groups sit at the same places in
  the frame, and not of frames in general. (4) **The Free-Wilson limit.** The 15 aryl halides
  are every combination of 5 arenes and 3 halogens; their linear frame kernel has 7 eigenvalues
  above 1e-3 of the largest, and 99.999 % of it lies in the span of the arene and halogen
  indicators (rank 7). A linear field model of a factorial set is a Free-Wilson model in three
  dimensions and can give no pair of parts an effect, while the mean yields have pair effects
  (the arene plus halogen regression explains 90.9 % of their variance; 4-ethylphenyl chloride is
  11.5 points below its parts). The Gaussian layer lifts the limit where the pairs are in the
  training part (+0.076 [+0.068, +0.084] on the random splits) and gains nothing where the pair
  is held out (-0.061 [-0.130, +0.006] with each aryl halide out). The manual now has a note on
  this, with the eigenvalue check, at the end of its section on second derivatives.
  **The cost of the setting search.** The frame with a Gaussian layer has 20 combinations of its
  two settings. On additive test 1 the best of them reaches 0.825 with the ridge chosen on the
  test part, but the search inside the training part (three folds of 17 additives) chose one
  that reaches at most 0.718. Fingerprints have no setting and lose nothing to the choice. The
  search chose the edge of the grid on the random splits (attenuation 8, gamma 8); a scan beyond
  it did not raise R2 on random split 1. The co-field of the linear frame model is largest at the
  halogen for every field and reads the halogen order; its main effects correlate with the mean
  yields at r = 0.97 (aryl halides) and 0.95 (additives), and it shows nothing the names do not.
  Run time: about 7 hours on one process (418 minutes of method time), 2 hours 50 minutes as
  three processes. README and manual sections *A reaction yield as the activity*.
  **The names of the parts, added 15 November 2026,** while the eleventh tutorial was written. The 15
  aryl halides are every combination of 5 arenes and 3 halogens, so a held-out aryl halide has its
  arene and its halogen in the training part. An aryl halide described by those two names only, with
  the additive by name, gives 0.700 (the names added) and 0.708 (with their product) when each aryl
  halide is held out, level with fingerprints 0.696, descriptors 0.720 and fields 0.659 to 0.724;
  every difference has an interval that contains zero, so finding (1) is corrected: a new aryl halide
  needs the names of its parts, not a structure. With each arene held out (all three halides together,
  five folds, new design) the parts give 0.446 against 0.198 for names, fingerprints 0.491, fields
  with no frame 0.409, fields in the frames with the Gaussian layer 0.485 and the linear frame -0.201;
  no structure is shown to add to the name of the halogen, and five arenes cannot show a gain of 0.05.
  `run_buchwald.py --parts` makes it in 24 minutes.
  **Open:** a
  field of the amine, which this screen does not vary; a fixed setting carried over from another
  set, to remove the search cost on the additive splits; and a second reaction table with a
  varying position that is not a grid of parts (the Suzuki-Miyaura screen of Perera et al. 2018
  is the next public one).

* **PO3. The continuous reaction field (CRF): a reaction as one set of fields. Planned
  24 November 2026.** The reactions bullet at the head of H named the difference field as the
  description of a transformation and made no commitment. This item is the commitment. It joins
  CMF with the condensed graph of reaction (CGR). A CGR is one graph that holds the reactants and
  the products together: an atom or a bond that does not change keeps a conventional label, and
  one that changes gets a dynamic label (bond made, bond broken, bond order changed, charge
  changed). A CRF is the same idea in space: the fields of the reactants and of the products in
  one coordinate frame, in two kinds of channels.

  *Conventional channels:* for each field f, the mean of the two sides,
  C_f(r) = ½ (X_f^P(r) + X_f^R(r)). *Dynamic channels:* the difference,
  D_f(r) = X_f^P(r) − X_f^R(r). An atom that does not change and does not move cancels exactly
  in D_f, so the dynamic channels hold the reaction centre and the relaxation around it. Two
  dynamic fields have no molecular counterpart and are the direct analogue of the CGR labels: a
  **bond-change field**, one Gaussian at the midpoint of each bond that changes, weighted by the
  change of bond order (positive for a bond made, negative for a bond broken), and a
  **charge-change field**, the change of the partial charge on each mapped atom.

  **What exists.** A difference of two fields is a field: `difference_field` in
  `cmfqsar/localenv.py` (LP2) joins the atoms of both sides and negates the weights of the
  second, and every kernel takes the result unchanged. BT6 did this for a pair of cells, PP1 for
  a mutant, MC6 for a matched pair. Pseudo-atoms that carry a field at a point that is not an
  atom exist since the ring-centred fields of the COMPAS study. Field weights per channel exist.
  **What is new,** in `cmfqsar/reaction.py`: a reader for a reaction with an atom-to-atom mapping
  and 3D geometries of both sides; the superposition of the two sides on their mapped atoms
  (all mapped heavy atoms, or the atoms of the reaction centre only, both measured); the
  conventional and dynamic channels; the bond-change field as pseudo-atoms; a refusal of a
  reaction whose two sides do not hold the same atoms, with the count of refusals reported.

  **Two identities fix what can be learned, and each becomes a test.**
  (1) The pair (C, D) is a rotation of the pair (R, P): k(R,R') + k(P,P') = 2 k(C,C') + ½ k(D,D').
  With these fixed weights the CRF kernel equals the kernel of the two sides as separate blocks.
  A gain can therefore come only from weighting C and D separately, from the frame, or from the
  bond-change field, and the benchmark has to say which. (2) Reversing a reaction leaves C
  unchanged and negates D. A ridge without intercept on the dynamic channels predicts exactly
  the opposite value for the reverse reaction, which is right for a reaction energy. A barrier
  is not odd: by the Marcus relation it is an intrinsic barrier, which is the same in both
  directions, plus half the reaction energy, plus a small quadratic term. The conventional
  channels are therefore the place for the intrinsic barrier and the dynamic channels the place
  for the reaction energy, and the benchmark reports the two parts separately.

  **The trap that is known in advance.** The overlap kernels are cosine-normalised, and the
  normalisation divides out the size of a difference field (`cmfqsar/celldiff.py` says so for
  BT6). The size of D is how much the reaction changes, which is likely to carry part of the
  target. So the norm of each dynamic channel goes into the references as a number of its own,
  and the kernel is also measured without the normalisation.

  **Data.** Grambow, Pattanaik and Green, *Reactants, products, and transition states of
  elementary chemical reactions based on quantum chemistry*, Scientific Data 2020; Zenodo
  10.5281/zenodo.3715478, CC BY 4.0. It holds 12,001 gas-phase reactions at ωB97X-D3/def2-TZVP
  (16,452 at B97-D3/def2-mSVP), each with the geometries of the reactant, the product and the
  transition state, the activation energy and the reaction enthalpy. The molecules have up to
  seven heavy atoms (C, N, O), so the whole set is small enough for exact kernels. To check when
  the files are read: that the three geometries of a reaction share one atom order; how a
  product of several molecules is stored (one complex or separate files); the licence text in
  the archive. The second set, for a single reaction class, is one of the three of van Gerwen,
  Briling, Calvino Alonso, Franke and Corminboeuf, *Benchmarking machine-readable vectors of
  chemical reactions on computed activation barriers*, Digital Discovery 3 (2024) 932, CC BY 3.0
  (GDB7-22-TS, Cyclo-23-TS, Proparg-21-TS; data and splits in the paper's repository). That
  paper reports the errors of the difference of SLATM vectors (SLATM_d), B2R2, the CGR graph
  network of Heid and Green (J. Chem. Inf. Model. 62 (2022), issue 9,
  doi 10.1021/acs.jcim.1c00975) and EquiReact on the same
  splits. Those numbers are read in the paper before any of them is quoted; none is written
  here from memory.

  **Two settings, kept apart.** (a) Reactant and product only. This is the setting of a CGR and
  the only one that is a usable model, because a transition state costs the calculation the
  model is meant to replace. Targets: the reaction enthalpy and the activation energy.
  (b) The transition state as a third state, with the fields X^TS − X^R and X^TS − X^P. This is
  an upper limit for what geometry can carry, not a model, and it is reported as such.

  **References, on the same folds.** (1) The counts of bonds made and broken, by bond type, and
  the norms of the dynamic channels: the count version of what the field may be measuring.
  (2) For the barrier, a linear regression on the reaction enthalpy alone (the Bell–Evans–Polanyi
  relation) and, in setting (a) with the enthalpy unknown, the same with the enthalpy that the
  model predicts. (3) A difference of Morgan fingerprints of the two sides in a Tanimoto or
  linear kernel, as the fragment form of a CGR. (4) The fields of the two sides as separate
  blocks with equal weights, which is identity (1). (5) The published numbers of SLATM_d, B2R2
  and the CGR network on the published splits of the second set.

  **Folds.** Ten repeats of five random folds, and five folds with whole reactants held out
  (one reactant gives many reactions in this set, so random folds overstate), and a third split
  with whole reaction types held out, a type being the set of bond changes. A reaction and its
  reverse never fall on two sides of a split. A forced-tie baseline is run first to audit the
  folds, as in MC3.

  *Gate:* on the activation energy of the Grambow set in setting (a), with whole reactants held
  out, the CRF (conventional, dynamic and bond-change channels) together with reference (1)
  has a lower error than references (1) and (3) together, by more than the bootstrap interval
  of rule 4 over reactants. The same comparison on the reaction enthalpy and on the second set
  is reported beside it and does not decide the gate. Whatever the outcome, the item reports
  which of the three possible sources of a gain (separate weights, the frame, the bond-change
  field) is responsible, each removed in turn, and the correlation of the CRF kernel with the
  kernels of references (3) and (4).

  **Risks stated before the work.** MC6 found that a transformation field does not transfer
  between series, because the effect of a group depends on the pocket. Here the target is a
  gas-phase property of the reaction itself, so that cause is absent, but the warning stands for
  any later use on yields. An atom that moves without changing gives a pair of opposite lobes in
  D; this can be signal (strain, relaxation) or noise from the choice of conformer, and the two
  superposition rules are the measure of it. Molecules of seven heavy atoms give the graph
  references an easy task, as the polymer and property benchmarks showed.

  **Stages and cost.** Stage 1: the reader, the two superpositions, the channels and the two
  identity tests, on 2,000 reactions drawn with a fixed seed; memory measured there before the
  full run. Stage 2: the full set, both targets, all references, the three splits. Stage 3: the
  second set against the published numbers, and setting (b). **Not in this item:** reactions of
  several components with conditions (the area of PO2), the mapping of literature reactions,
  the difference of electron densities on a grid (the route of M9), and the reaction path as an
  ensemble along its coordinate (the route of MS5). Each becomes an item only if the gate is
  met.

  **Stage 1 done 24 November 2026: the construction holds, and the item needs one correction.**
  `cmfqsar/reaction.py` (17 tests), `benchmarks/prepare_reactions.py`,
  `benchmarks/run_reactions.py`, `benchmarks/results/reactions/table.md`.
  *The data, as read.* The table has 11,961 reactions, not the 12,001 of the Zenodo page. The
  three geometries of every reaction have the atoms in the order of the map numbers, so no
  mapping step is needed, and no bond of either graph is longer than 1.28 times the sum of the
  covalent radii in its geometry. All 11,961 are read; none is refused. A product of several
  molecules (3,328 reactions with two, 229 with three) is stored as one optimised complex in one
  log file, so its molecules have a relative position, and that position is the one the
  optimiser found. The activation energy of the table is the electronic energy plus the
  zero-point energy and is reproduced from the logs to 1e-5 kcal/mol. The enthalpy of the table
  is not the sum that the logs give: the two differ by up to 4.3 kcal/mol, most for products of
  several molecules. The table's values stay the target; what the table's enthalpy is has to be
  read in the paper before stage 2 quotes it. The archive is 1.5 GB and is read as a stream;
  the prepared table of geometries is a file in the cache, not in the repository.
  *The correction: the superposition gives a frame inside one reaction, not between two.* The
  overlap kernel compares two fields point by point, so it needs every reaction of a set in one
  frame, and reactions of different types have none. For this set the description is therefore
  the rotation-invariant autocorrelation, and there the second identity changes. The
  autocorrelation is quadratic in a field, so the autocorrelation of the dynamic channel does
  not change sign when a reaction is reversed. The part that does is the cross-correlation of
  the conventional with the dynamic channel, and it equals half the difference of the
  autocorrelations of the two sides, (P x P − R x R) / 2. It does not depend on the
  superposition at all. The superposition enters only through the cross-correlation of the two
  sides, which is inside the two even rows. So of the three possible sources of a gain named
  in the gate, the frame can act only on the even rows, which the Marcus argument assigns to
  the intrinsic barrier. The overlap kernels stay in the module for a series of reactions that
  share a frame by some other rule (one reaction class with a common centre); the second set
  is where that can be tried.
  *Measured on 2,000 reactions (seed 0), five fields, attenuation 0.5 per square angstrom.*
  Every reaction is built under both superposition rules. Both identities hold to 1e-15 on the
  overlap kernels and on the invariant rows; the odd row is the same under both rules, to
  rounding. The two sides are far apart after the superposition: the RMSD over the fitted atoms
  is 0.71 A in the median on all heavy atoms and 1.09 A on the atoms of the changed bonds,
  and the displacement of all atoms 1.18 and 1.57 A. The dynamic invariant rows of the two
  rules correlate 0.70 over the sample, so the rule is a real choice. A reaction changes four
  bonds in the median and ten at most; none changes no bond; the count reference has 28
  columns. The share of the two sides that is left in the dynamic channel is 0.39 in the
  median for the electrostatic field, 0.25 for the hydrophobic one and 0.003 for the steric
  one: at this attenuation the steric Gaussians are so wide that almost everything cancels, so
  the widths have to be searched in stage 2 and not carried over.
  *Cost.* The invariant rows of the sample take 10 s (255 columns per part) and those of the
  full set about one minute. The overlap kernels of the sample take 291 s on one thread and
  1.5 GB at the peak; for the full set one part with all five fields is 5.3 GB, so the parts
  must not be held together, and the estimate is 2.9 hours.
  **Stage 2 as it now stands:** the invariant route on the full set, with the even rows (C x C,
  D x D, the bond-change row) and the odd row as separate blocks, both superposition rules,
  the widths and the distance grid searched, and the references and folds as written above.

  **Stage 2 done 24 November 2026; the gate is not met.** `benchmarks/run_reactions_models.py`
  (the features, the folds, the fits; 5 tests), `benchmarks/results/reactions/stage2.md`.
  *What was fitted.* All 11,961 reactions, reactant and product only. Eighteen fields: the five
  physicochemical ones and thirteen Sybyl atom types, so that a change of hybridisation shows in
  the dynamic channel. Blocks of invariant rows on a distance grid of 0.5 A up to 8 A (fixed, not
  searched): the odd row, the even row of the two sides, the rows of the conventional and of the
  dynamic channel under each superposition rule, and the row of the bond-change field. Every
  model, also every reference, is a Gaussian kernel on a weighted sum of the squared distances
  of its blocks, fitted by kernel ridge regression; block weights, width and ridge are chosen
  inside the training part, on 2,000 of its reactions with whole units held out. "CRF" below is
  the odd, conventional, dynamic and bond-change blocks with the product superposed on all heavy
  atoms. "Counts" are the 28 counts of bond changes and the lengths of the eighteen dynamic
  channels. Five folds; three sets of folds for the gate models with whole reactants held out,
  one set for everything else. The ten repeats the item asked for were not run: one set of folds
  of all seventeen models takes about 75 minutes.
  *The targets.* The source calls the second target an enthalpy. The paper says, and the logs
  confirm to 1e-5 kcal/mol, that it is the difference of the electronic plus zero-point energies
  of product and reactant: a reaction energy at 0 K. The paper's text gives 11,961 reactions.
  *The folds.* 1,156 distinct reactants (nine reactions each in the median, 34 at most), 1,458
  distinct sets of bond changes. 116 reactions have their reverse in the set and are kept on
  one side of every split. With whole reactants held out, no test reaction has its reactant in
  the training part, and the mean barrier of the same reactant equals the plain mean exactly.
  With random folds the reactant mean is no better than the plain mean either (q2 -0.008), so
  in this set random folds do not overstate, and the numbers of the two splits are close.
  *The gate: CRF + counts against counts + Morgan difference fingerprints, activation energy,
  whole reactants held out.* MAE 7.74 against 7.92 kcal/mol (mean of the training part 18.03).
  Difference in q2 over three sets of folds +0.006 [-0.001, +0.014]; on the three sets
  separately +0.019 [+0.011, +0.029], -0.002 and +0.001. The first set alone gave an interval
  above zero, and it held with wider grids too (+0.012 [+0.004, +0.021]; the reference chose
  the same settings and stayed at 8.14). The reference was weak on that set of folds (8.14
  against 7.87 and 7.76); the candidate was not better there than elsewhere. A margin on one
  set of folds was a property of the folds. With random folds the difference is -0.004
  [-0.012, +0.006], and with whole reaction types held out -0.026 [-0.038, -0.013].
  On the reaction energy, which does not decide the gate, the same comparison is +0.009
  [+0.002, +0.016] with reactants held out, on each of the three sets (6.93 against 7.33).
  *The variant with rows of unit length.* Each row divided by its length, which is what a
  cosine-normalised kernel does. It was put in as the check of the trap named above, with the
  expectation that it would lose. It is the best field model: 7.18 kcal/mol, +0.034 [+0.027,
  +0.042] over the reference with reactants held out (+0.048, +0.027, +0.026 on the three
  sets), +0.034 [+0.026, +0.043] with random folds, and +0.001 [-0.012, +0.014] with reaction
  types held out. The counts carry the size, so the rows need not. It was not the declared
  candidate, so this is a result to test where it is declared in advance, which is the second
  set of stage 3.
  *The sources of a gain, each removed in turn from CRF + counts* (activation energy; reactants
  held out on the first set of folds, random folds, types held out). Without the superposition
  (the even row of the two sides in place of the conventional and dynamic rows): -0.037,
  -0.024, -0.025 in q2, every interval below zero. Without the bond-change field: -0.013,
  -0.013, -0.014. With one weight for the four field blocks: -0.009, +0.002, +0.011, so
  separate weights are not a source. Of the two superposition rules, the one on the atoms of
  the changed bonds is equal on the first split (-0.005 [-0.011, +0.001]) and better on the
  other two (+0.014 and +0.019, intervals above zero). So the part of the description that neither side has alone, the
  cross-correlation of the two sides after the superposition, is what the channels add.
  *What the field is beside the references.* The field alone beats the fingerprints alone by
  2.7 kcal/mol with reactants held out (+0.162 in q2) and the two sides alone by 2.9 (+0.167).
  Added to counts + fingerprints it gains +0.035, +0.019 and +0.034 in q2 on the three splits
  (one set of folds each). Whole kernels: CRF with the fingerprints 0.22, with the counts
  0.40, with the two sides 0.35; counts + fingerprints with counts alone 0.99, so that
  reference is the counts with a correction.
  *Two expectations of the item that failed.* The Marcus argument: the odd block alone does not
  carry the reaction energy better than the even blocks by much (9.67 against 10.09 kcal/mol),
  a line in the true reaction energy explains 21 % of the variance of the barrier, and the
  true reaction energy as an extra block lowers the error of CRF + counts only from 7.66 to
  7.20. In this set the barrier is not mainly thermodynamic, and a Gaussian kernel does not
  keep the parity of a block. And the normalisation, as said above.
  *New reaction types are hard for every model:* 12.5 to 13.1 kcal/mol for the best five,
  against 18.2 for the mean.
  *Not done.* The distance grid and the field set were fixed before the fits and not searched;
  setting (b) with the transition state; the second data set and the published numbers; the
  ten repeats. The benchmark is not registered in `run_all.py`: the fits need the 1.5 GB
  archive and 9 GB of distance matrices in the cache, and the table is rebuilt from the
  committed `stage2.json` where the cache is absent.

  **Stage 3, declared 24 November 2026 before any geometry of the second set was read.**
  *The set:* Cyclo-23-TS, 5,269 [3+2] cycloadditions with activation free energies at
  B3LYP-D3(BJ)/def2-TZVP//def2-SVP (Stuyver, Jorner and Coley), in the copy of the benchmark of
  van Gerwen et al. 2024 (`data/cyclo` of github.com/lcmd-epfl/benchmark-barrier-learning; the
  data of that paper are CC BY 4.0 on Zenodo 10.5281/zenodo.8309465). It is the single-class
  set of the three, it has mapped SMILES and DFT geometries of both sides, and its reactant
  is two molecules, which the first set does not have. Only the table had been read when this
  was written.
  *The candidate:* the reaction field with rows of unit length plus counts, that is the odd,
  conventional, dynamic and bond-change rows, each divided by its length, and the counts of
  bond changes with the lengths of the dynamic channels. *The reference:* the same counts plus
  the difference and the sum of the Morgan count fingerprints. Both as in stage 2: Gaussian
  kernel on the blocks, kernel ridge regression, the first grids of stage 2, one pass of the
  search, settings chosen inside the training part.
  *Fixed in advance:* the fields are the five physicochemical ones and every Sybyl type that
  at least 2 % of the atoms of the set carry; the distance grid is that of stage 2 (0.5 A to
  8 A). The two reactant molecules have no position relative to each other, so each molecule
  of the side with more molecules is superposed by itself on the other side, on its heavy
  atoms. The maps of this set are on the heavy atoms only; a hydrogen is paired with the
  nearest hydrogen on the same heavy atom after that superposition, and a reaction whose
  hydrogens cannot be paired is refused and counted.
  *The gate:* activation free energy, five folds with whole reactant pairs held out (a pair of
  reactants gives several products), three sets of folds; candidate minus reference in q2 with
  its interval over reactant pairs above zero on the three sets together, and the difference
  of the same sign on each. Random folds are reported beside it. The published errors of
  SLATM_d, B2R2 and the CGR network are on ten random splits with 80 % for training; they are
  quoted from the paper's own result files beside the random folds, as a level and not as a
  paired comparison.

  **Stage 3 done 24 November 2026; the gate is not met, and the item is closed.**
  `benchmarks/prepare_cyclo.py`, `benchmarks/run_reactions_models.py --set cyclo`,
  `benchmarks/results/reactions/stage3.md`; in `cmfqsar/reaction.py` the three things the
  second set needed (`mol_from_geometry`, `reaction_from_mols`, `superpose_fragments`; the
  module now has 24 tests).
  *The set, as read.* 5,265 of 5,269 reactions; four are refused because a geometry is not
  the molecule of its SMILES. 3,038 folders hold a second geometry of one reactant
  (`..._alt.xyz`); the first is taken. Elements C, H, N, O, F, Cl, Br; 14 to 94 atoms; 2,667
  distinct reactant pairs. Thirteen Sybyl types pass the 2 % rule, so eighteen fields again.
  With each reactant molecule placed on the product by itself the RMSD is 1.24 A in the
  median: the molecules are larger and more flexible than in the first set.
  *The gate.* Activation free energy, whole reactant pairs held out, three sets of folds:
  the candidate 3.73 kcal/mol, the reference 3.61 (mean of the training part 7.64).
  Candidate minus reference in q2: -0.019 [-0.030, -0.009]; on the three sets -0.011, -0.016
  and -0.030. The candidate is behind the reference on every set, and the same with random
  folds (3.43 against 3.26; -0.021 [-0.030, -0.011]). The rows of unit length were the best
  field model of stage 2 and were chosen after its numbers had been seen; declared in advance
  on a second set they lose. Here they are no better than the rows as they are (3.66 for
  CRF + counts; +0.011 [+0.003, +0.019] in its favour). The result of stage 2 was a selection.
  *The superposition adds nothing here.* The candidate with the even row of the two sides in
  place of the conventional and dynamic rows gives the same error to two decimals (difference
  0.000 [-0.004, +0.004]). In stage 2 the superposition was the whole contribution of the
  channels. There the product was a complex that the optimiser had placed on a small rigid
  reactant; here two flexible reactant molecules are fitted on the product one by one, 1.2 A
  apart, and the cross-correlation of the two sides carries nothing the two sides do not.
  *What repeats on both sets: the field adds to the full reference.* Field + counts +
  fingerprints against counts + fingerprints: 3.37 against 3.61 with reactant pairs held out
  (+0.030 [+0.024, +0.035], on each of the three sets) and 3.00 against 3.26 with random folds
  (+0.028 [+0.023, +0.034]); in stage 2 it was +0.035, +0.019 and +0.034. The field with the
  fingerprints: whole kernels 0.41. So the two descriptions are different and each adds to
  the other, and neither replaces the other.
  *The level.* On ten random splits with 80 % for training the benchmark's own result files
  give 2.70 kcal/mol for SLATM_d with kernel ridge regression, 2.72 for the CGR network with
  the true maps, 3.56 for Morgan difference fingerprints with a random forest, 3.81 for B2R2
  and 5.95 for DRFP. Our random folds also train on 80 %, on other splits: 3.00 for the three
  descriptions together, 3.26 for counts + fingerprints, 3.43 for the candidate. In this set
  random folds do overstate, unlike in the first: 3,700 of the 5,265 test reactions have their
  reactant pair in the training part, and the mean of the same pair alone has q2 0.44.
  *Setting (b), the transition state as a third state, on the first set.* Three more blocks:
  the autocorrelation of transition state minus reactant with the graph of the reactant, of
  product minus transition state with the graph of the product, and the odd row of the step
  to the transition state. Added to the unit-length model with counts, whole reactants held
  out, three sets of folds: 6.26 against 7.18 kcal/mol (+0.044 [+0.039, +0.049] in q2). This
  was meant as the upper limit that geometry allows. A model that is given the geometry of the
  transition state and is still wrong by 6 kcal/mol is limited by the description: rows of
  pair distances, 0.5 A wide, summed over the molecule, do not keep what decides a barrier.
  *Verdict for the item.* The construction is sound: both identities hold exactly, and the
  two sets are read almost whole. As a model of its own the reaction field equals or loses to
  counts with fingerprints on both sets, in both stages, once the test is declared in advance
  and the folds are repeated. As a second description it gains 0.02 to 0.035 in q2 beside
  them, everywhere. The gate is not met. Not built, and not to be built on this result: yields
  with conditions, mapped literature reactions, grid densities, the path as an ensemble. The
  one direction this leaves open is the other route named in stage 1: a frame shared by the
  reactions of one class, so that the overlap kernel can compare two reaction fields point by
  point. The cycloadditions have such a frame (the five-membered ring that every reaction
  makes), and that is where it would be tried.

### CMF–neural device integration (30 October 2026)

**Goal.** Reuse the Continuous Molecular Fields representation inside the GNN/QSPR framework
(the neural device), so that alignment-based 3D field information and the graph-based model can
be combined and ablated on one data set.

**Rationale.** CMF is a fixed-kernel linear model on field space: it is the infinite-width limit
of a radial-basis-function network whose neurons tile 3D space. The neural device is the learned,
feature-learning end of the same spectrum. Merging the two means letting the device learn what
CMF currently fixes.

**Stages.**

* **ND1. CMF as a featuriser.** Compute the CMF kernel rows of every molecule (or a Nyström or
  random-feature approximation of them) and feed them as an input vector to the existing model.
  Baseline: CMF alone, the device alone, and the two combined.
  **Done 20 November 2026.** "The device" is the QSPR Neural Device (the project `bpz`, package
  `neurodevice`). `cmf lowrank --features` writes the CMF vector, whose inner products are the
  kernel, and `benchmarks/run_featuriser.py` measures it with `benchmarks/featuriser_device.py`,
  which runs the device and stores its prediction and its collectors (its learned descriptors)
  for every split. The device has no input for a vector of the whole molecule, so the two are
  combined after the device is trained: a ridge regression, a multilayer network or a random
  forest on the CMF vector joined with the collectors, and a mean of the two predictions.
  Random splits 70/15/15 of the device's protocol; every setting chosen on the validation rows.
  **COMPAS-1D** (8,678 molecules, five seeds, mean absolute error on the test rows): linear CMF
  model 0.111 eV, ridge regression on the CMF vector 0.112, multilayer network on the vector
  0.055, CMF model with the Gaussian layer 0.053, fingerprint 0.066, device one-shot 0.183,
  device with message passing 0.035, network on the collectors of message passing 0.033,
  network on the vector joined with these collectors **0.029**. Paired on the same test
  molecules: the joined network against the device -0.006 eV (95 % interval -0.007 to -0.005);
  with the learner held fixed, the vector added to the collectors -0.003 (-0.004 to -0.002)
  and the collectors added to the vector -0.026 (-0.027 to -0.025). A weighted mean of the two
  predictions is not better than the device (+0.001). **The eight Sutherland series** (ten
  seeds each, mean test R2): CMF kernel model 0.412, ridge regression on the vector 0.430,
  network on the vector 0.475, device one-shot 0.203, device with message passing 0.356,
  network on the vector joined with the one-shot collectors 0.490, plain mean of the CMF model
  and the device with message passing **0.506**. With the learner held fixed, the vector added
  to the collectors lowers the error in seven series (one-shot) and four (message passing) of
  eight and raises it in none. A random forest on the vector is worse than the ridge
  regression on COMPAS and in five series.
  **What it says:** the vector loses nothing against the kernel; a network on it gains what
  the Gaussian layer gains; on small superimposed series the fields hold most and the device
  adds through a mean of predictions; on the large set the device with message passing is
  ahead and the fields remove about a tenth of its error. The three comparisons with the
  learner held fixed were added after the first COMPAS seed had been read.
  **Open:** a device that receives the vector while it trains (this needs an input for a
  molecule vector in the device; ND2 did not do it, and it stays open there); a split that
  holds out scaffolds; the device with tuned settings.
* **ND2. A learnable CMF layer.** Make the Gaussian widths and the mixing weights of the field
  types trainable end to end; keep the regression-coefficient field (the co-field) exportable as
  a 3D map, so that the reading is not lost.
  **Done 21 November 2026.** `cmfqsar/learnable.py` trains the attenuation of every field (the
  width of the Gaussian on every atom), the weight of every field and the ridge by gradient.
  The coefficients stay the closed-form ridge solution over landmark molecules, so the model
  stays the kernel model. The criterion is the out-of-fold squared error of five folds inside
  the training part; its gradient is exact, because the derivative of a Gaussian overlap with
  respect to the attenuation has a closed form. The optimiser is L-BFGS-B, with early stopping
  on the validation rows. `cmf lowrank --train widths,weights` trains before the fit, and
  `--cofield PREFIX` writes the co-field of every field as a cube file.
  `benchmarks/run_learnable.py` measures it on the sets, the splits and the starts of ND1
  (every training starts from the settings of the grid search).
  **COMPAS-1D** (1,000 landmarks, five seeds, mean absolute error on the test rows): with the
  linear kernel 0.114 eV for the grid and for every trained model, and every paired interval
  includes zero. With the Gaussian kernel layer: grid 0.075, ridge 0.074, widths and weights
  **0.058** (against the ridge -0.0152 eV, 95 % interval -0.0167 to -0.0136); the untrained
  model of ND1 on all 6,074 training molecules has 0.053. A multilayer network trained with
  the fields 0.059 against 0.054 on fixed fields (+0.0049, +0.0036 to +0.0062); with the
  collectors of the device joined 0.028 in both cases (+0.0007, +0.0002 to +0.0012).
  **The eight Sutherland series** (ten seeds each, mean test R2): grid 0.412, ridge 0.425
  (better in six series, worse in none), weights 0.437, widths 0.440, widths and weights
  0.385, the same without early stopping 0.337. The median over the 80 splits is 0.504 for
  the grid and 0.521 for widths and weights: the mean is lowered by a few failed splits, and
  no series has a resolved difference. The criterion falls from 0.738 to 0.351.
  **The co-field** was written as a 3D map for every split. Where the training changed the
  settings, the map of the trained model correlates with the map of the grid model at
  0.66 on COMPAS and 0.55 to 0.80 on the Sutherland series (0.32 to 0.50 without early
  stopping). The reference, the grid models of two splits of a set, gives 0.71 and 0.37 to
  0.53: the training moves the map no further than a new draw of the training molecules.
  **What it says:** training gains with the Gaussian layer on the large set and nothing with
  the linear kernel; on small series only the continuous ridge is a reliable gain; a network
  trained with the fields is worse than a network on fixed fields. The grid search stays the
  default and `--train` is an option. ND2 does not lower the best COMPAS number of ND1
  (0.028 to 0.029 eV).
  **A fault found on the way:** with limits on every number, L-BFGS-B takes the gradient
  itself as its first step; on COMPAS the gradient is small and the method reported
  convergence at the start on three splits of five. The numbers are now scaled so that the
  first step has the length 0.5 in the logarithms, and all closed-form models were run again.
  **Open:** a device trained together with the layer (the device has no input for a vector of
  the whole molecule; this is a change in the device project and was not started); a split
  that holds out scaffolds; more than 30 iterations.
* **ND3. Field-to-graph fusion (optional, later).** Sample the field values at the atoms or at
  probe points and use them as node or edge attributes of an equivariant GNN, which removes the
  superposition requirement.

**Data set.** COMPAS-1, which is large enough for stages ND2 and ND3 and reuses the specification
of the CMF pilot above.

**Open questions.**

* The alignment protocol for stages ND1 and ND2.
* Which field types to include first: steric, electrostatic, hydrogen bond, CIF.
* How to quantify the loss of interpretability from one stage to the next.
* The interface between the R package and the Python/PyTorch device: export the kernels, or
  reimplement the field kernels in Python (`cmfqsar/kernels.py` already holds them in Python, so
  the export route is the one left to write).

**ND4. Transformers inside CMF (30 October 2026).** The CMF kernel is already a form of
attention. The kernel between two molecules is a double sum over their atoms, where each atom
pair contributes the product of its two atom coefficients times a Gaussian of the distance
between the atoms. A transformer's attention layer is the same object with the pair score learned
and a softmax added (the linear-attention form is a kernel method; see Tsai et al., EMNLP 2019,
and Choromanski et al., ICLR 2021). The question is therefore not whether a transformer fits, but
which part of the model it is allowed to learn. The four options below are ordered by how much of
CMF they keep: the closed-form kernel, the co-field and the exact Shapley values.

* **ND4a. A transformer that produces the atom coefficients.** Today the per-atom values are
  fixed: MMFF charges, van der Waals radii, hydrogen-bond strengths. A transformer on the
  molecular graph, or an equivariant 3D transformer (TorchMD-Net, Equiformer), produces them
  instead. The kernel, the co-field and the Shapley decomposition are untouched, because the
  network only produces a field; this is ND2 with the architecture named, and it stays inside
  the E11 exception, since the model remains the kernel model. End-to-end training is cheap
  because the landmark features of `cmfqsar/lowrank.py` make the ridge solution a
  differentiable function of the atom coefficients; the Gaussian-overlap kernel of
  `cmfqsar/kernels.py` is a few dozen lines in PyTorch. *The small-data constraint:* on a
  congeneric series of a few dozen molecules a transformer with thousands of parameters
  overfits. The remedy is to pretrain it on a per-atom quantity the program already computes
  without activity labels (xTB or ORCA charges, `cmfqsar/xtb.py` and `cmfqsar/orca.py`), then
  fine-tune it as a correction to the MMFF values with a penalty toward zero.
* **ND4b. A learned atom-pair score inside the kernel.** Replace the product of two fixed
  coefficients by the inner product of two learned atom embeddings. The result is still a
  positive-definite kernel, because it is the product of a graph-embedding kernel and the
  spatial Gaussian kernel. The co-field survives, but it becomes a field over space and
  embedding directions, so the embedding must be limited to a few named channels to keep the
  3D reading.
  **Done 3 December 2026; the gate is not met.** The embedding of an atom has one channel more
  than the amplitude of ND14a: `train(..., channels=D)` of `cmfqsar/amplitudes.py` gives every
  atom the amplitude of ND14a (with the fixed amplitude in it) and D extra channels, all
  outputs of the same network on the atoms. The pair score is the inner product of the two
  embeddings, so the kernel of a field is the sum over the channels of the kernel of that
  channel. It is positive definite, it stays in closed form, the model stays linear in the
  fields, and the co-field is one map for every channel (`cofield_gaussians(..., channel=c)`).
  The overlaps of the atom pairs are computed once for all channels. Tests: the kernel equals
  the inner product of the embeddings, the gradient agrees with finite differences, the
  prediction equals the sum of the overlaps of the co-fields, and no extra channel gives the
  model of ND14a to the last digit. A check on DHFR split 0 reproduced the mean absolute
  error of ND14a to ten digits. `benchmarks/run_pairscore.py` measured it on the sets, splits
  and starting values of ND14a: 3 channels on COMPAS-1D (five splits) and on the eight
  Sutherland series (ten seeds); 2 and 5 channels on the first five seeds of the series. The
  size of the extra channels at the start was chosen on the validation rows of DHFR split 0
  (0.2 of three values). **Result.** Against the amplitude of ND14a, 3 channels change the
  mean absolute error on COMPAS-1D by -0.0005 eV (95 % interval -0.0015 to +0.0010; both
  models 0.085 eV), and on DHFR by -0.005 (-0.028 to +0.019). The gate needed an interval
  that excludes zero on both, so it is not met. On the other seven series the interval
  excludes zero for 3 channels in one series (BZR, -0.052) and for 5 channels in one series
  in the wrong direction (THER, +0.257). The mean test R2 over the series is 0.452 (ND14a),
  0.460 (3 channels), and on the first five seeds 0.492 against 0.493. More channels fit the
  training molecules better (the criterion inside the training part falls from 0.480 for ND14a
  to 0.385 for 3 and 0.351 for 5 channels on the Sutherland series) and the validation error
  does not follow (0.749, 0.756, 0.781). On COMPAS-1D the extra channels hold only 1 to 2 % of
  the squared amplitude, so the model does not use them; on DHFR they hold 4 to 18 %, and they
  are not larger for one atom type than for another by more than a factor of two. The cost is
  1.7 times that of ND14a (68 minutes against 40 per COMPAS-1D split). Rule 5 applies: the
  channels stay in the program as an option (`channels=0` is ND14a), and nothing is built on
  them. ND4c and ND4d are not affected.
* **ND4c. Learned probe tokens.** The landmark construction of B6 is one cross-attention layer:
  the atoms of a molecule attend to fixed points in the frame, with the Gaussian as the
  attention score and a linear readout. Making the landmark positions and widths trainable and
  adding depth gives a set transformer. The co-field reading survives at the first layer only.
  **Done 3 December 2026; the gate is not met.** `cmfqsar/probetokens.py` describes a molecule by
  its responses at a set of Gaussian probes in the frame (the overlap of the fields with each
  probe), reads them with a ridge regression, trains the centres and the width factors of the
  probes through the out-of-fold error inside the training part (L-BFGS-B, early stopping on
  validation molecules), and has a second layer of 32 tanh units as an option. Tests: the
  response equals the overlap with a landmark of one atom, the gradient agrees with automatic
  differentiation, the result does not change with a translation of the frame, the ridge solution
  equals the closed form, and a second layer starts close to the first.
  `benchmarks/run_probetokens.py` used the splits of ND14a: COMPAS-1D (five splits, 111 probes in
  each of 9 fields) and the eight Sutherland series (ten splits each). The gate, named before any
  run: trained probes against the same probes left at their start, smaller absolute error on
  COMPAS-1D and on DHFR with intervals that exclude zero. **Result.** On COMPAS-1D the difference is
  +0.0021 eV (95 % interval -0.0034 to +0.0121; both 0.112 to 0.113 eV) and on DHFR -0.0030
  (-0.040 to +0.033), so the gate is not met. Trained probes are worse than one amplitude per atom
  of ND14a: +0.0294 eV on COMPAS-1D (+0.0194 to +0.0476), +0.128 on DHFR, and worse in 7 of 8
  Sutherland series (mean test R2 0.171 against 0.452; fixed probes 0.299). One COMPAS-1D split
  fails (R2 -8.19 trained, -1.26 fixed). The probes move by 0.6 Å on average. A second layer, not
  part of the gate, reaches 0.083 eV on COMPAS-1D against 0.085 for ND14a (difference -0.0014,
  interval -0.0044 to +0.0024) and is worse than ND14a in 7 of 8 series (mean R2 0.147); the rule
  for a lead needed both sets and is not met. Rule 5 applies: the module stays as an option and
  nothing is built on it. ND4a and ND4d are not affected.
* **ND4d. A full 3D transformer as the regressor.** An equivariant transformer on the atoms,
  with no superposition, is ND3. It gives up the co-field and the exact Shapley values, which
  is why "What is not planned" excludes it as the model, and it is data-hungry. It makes sense
  only on large sets such as COMPAS-1.

Options ND4a to ND4c still need superposed molecules; only ND4d removes that requirement.

**Order.** ND4a first, measured on COMPAS-1 and on one Sutherland set against the fixed MMFF
coefficients inside the same kernel. It answers the one question that matters: do learned atom
values improve on the physics-based ones? ND4b is the second step. ND4d stays excluded for the
medicinal-chemistry use case. *Gate:* ND4a continues only if it improves on the fixed
coefficients on both sets by more than the cross-validation noise; otherwise rule 5 applies and
the result is recorded.

**ND5 to ND10. Six more deep-learning methods, ordered by the CMF cost each removes (30 October
2026).** The four options of ND4 ask which part of the model a network may learn. The six items
below leave the model alone and put a network at one of the places where the method is expensive
or weak: the quality of the geometries and charges, the superposition, the small size of a
series, and the inverse step from a co-field to a molecule. Every one keeps the kernel as the
activity model, so rule 2 holds and the co-field and the exact Shapley values survive. Every one
follows the optional-dependency rule of E11: PyTorch and any model weights are optional, and the
module is absent rather than broken when they are missing.

* **ND5. Machine-learned interatomic potentials for the geometries and charges.** The fields are
  computed from MMFF conformations and MMFF charges, and the xTB study of part C showed that
  better charges help a minority of series. A machine-learned interatomic potential (MACE, UMA,
  ANI) gives a conformation of DFT quality at a cost close to MMFF, and a charge model trained on
  DFT (a charge-equilibration or multipole head of the same potential) gives charges to match.
  Nothing in the model changes: the item is a third source of geometries and charges next to xTB
  and ORCA, filled into the same `prop:` fields. It also supplies the pretraining target that
  ND4a needs, so it is worth running before ND4a. *Needed:* `cmfqsar/mlip.py`, which relaxes a
  conformation and returns charges with the caching and failure handling of `cmfqsar/xtb.py`;
  `benchmarks/run_mlip.py`, built on `run_xtb.py`. *Gate:* on the eight Sutherland sets, the
  five fields from the potential's geometries and charges against the MMFF reference of rule 1
  and against the xTB row, with the interval of rule 4. The potential becomes a default source
  only where it beats xTB at a lower cost per molecule; otherwise it is recorded as a third
  charge source.
  **Done 1 December 2026.** `cmfqsar/mlip.py` (NumPy at import; the model needs `fairchem-core`,
  ASE and a GPU, in the WSL environment) relaxes a conformation on UMA (`uma-s-1p2p1`, task `omol`;
  FIRE, at most 150 steps, largest force below 0.05 eV/Å, at most 0.1 Å per step, fixed before any
  run) and fits the result back onto the starting positions by a rigid rotation over the heavy
  atoms (`superpose`). **UMA has no charge output**, so `ChargeHead` is a ridge regression from the
  384 invariant features of an atom (the form of `cmfqsar/pretrained.py`) to the Hirshfeld charge
  of ORCA, trained on 338 molecules and 9,481 atoms of the repository (Hammett, phenazine,
  corrosion, benzimidazole); the charges of a molecule are shifted to sum to its formal charge.
  Held-out molecules: correlation 0.996, mean absolute error 0.0044 e (GFN2-xTB 0.0196 e,
  Gasteiger 0.0279 e); a whole calculation left out: 0.0051 to 0.0125 e. Only one training molecule
  is charged. 14 tests. `benchmarks/uma_relax_wsl.py` runs in WSL; `benchmarks/run_mlip.py`
  (stages dump, relax, head, gain) has seven rows of ridge regression on the five fields: Gasteiger
  (`base`), GFN2 (`xtb`), readout charges (`uma_q`), relaxed geometry with Gasteiger, GFN2 or
  readout charges, and an MMFF-relaxed control that is not part of the gate.
  **The gate is not met.** Source A (`uma_q`, one forward pass, 0.12 to 0.16 s per molecule) beats
  xTB on 1 series of 8 (COX2, +0.015, interval +0.005 to +0.026). Source B (`uma_geom_q`, the
  relaxation, 6 to 18 s per molecule against 0.2 to 1.0 s for xtb) has an interval above zero on
  ACE (+0.035) and COX2 (+0.020) but fails the cost condition everywhere, so it beats xTB on 0
  series. The potential is recorded as a third source of geometries and charges and is a default
  nowhere. **Mean q2 over the eight series:** `base` 0.577, `xtb` 0.572, `uma_q` 0.566,
  `uma_geom` 0.602, `uma_geom_xtb` 0.591, `uma_geom_q` 0.582, MMFF control 0.548. The relaxed
  geometry with Gasteiger charges is above `base` with an interval above zero on ACE only
  (+0.026) and below it on GPB (-0.027); the control is above it nowhere. More accurate charges do
  not give a better model. 14 % of the molecules converged in 150 steps on ACE and 19 % on THER.
  **Open:** a longer relaxation limit; a training set with charged molecules; another potential
  (MACE, ANI); the pretraining target for ND4a is the readout and the hidden states, not a charge
  head of the potential.
* **ND6. Amortised alignment.** Superposition is the step that scales worst, and the one that
  ND4a to ND4c still need. The pose protocol of C1 and the pocket placement of C3 produce a
  judged pose for every training molecule, and those poses are a training set. An equivariant
  network of the kind used for pose prediction (EquiBind, Uni-Mol) trained on them predicts the
  pose of a new molecule in one forward pass. The pose search then starts from the prediction and
  refines it, or runs in full only where the network's own score is low. The training loss is the
  kernel distance between the predicted pose and the judged one, whose gradient
  `cmfqsar/gradients.py` already holds. *Needed:* `cmfqsar/posenet.py`; `benchmarks/run_posenet.py`,
  with the C1 protocol of `run_poses.py` as the judge. *Data:* the docked pose sets of C1 where a
  series has more than a few hundred ligands; COMPAS does not need it, because its frame is given
  by rule. *Gate, in two parts:* (i) on held-out ligands the predicted pose is within the RMSD the
  C1 protocol accepts for a fraction of ligands large enough that prediction plus refinement is
  cheaper than the full search, with the factor stated with the measurement; (ii) q² on the
  predicted poses is within the interval of rule 4 of q² on the searched poses. If (ii) fails the
  network is a starting-point generator for the search only, recorded under rule 5.
  **Done 2 December 2026.** `cmfqsar/posenet.py` (PyTorch optional) is a network that places a
  molecule in the frame of a series from one template ligand in that frame. It sees only
  rotation-invariant numbers (element, ring, charge, hydrogens, the five field weights, and the
  distances inside the molecule), so its pose does not depend on the pose the molecule arrives in
  (a test checks this). A distance-based message-passing encoder, cross attention to the atoms of the
  template (with a "no counterpart" slot), the position of each atom as the weighted position of
  template atoms, and a weighted Kabsch fit in closed form (no mirror image); three passes that feed
  the pose back; a confidence head that predicts the kernel distance. The loss is the kernel distance
  of the plan at three widths, with the CMF kernel written in PyTorch (a test: it equals
  `atom_kernel_block` to 1e-10), plus the right template atom for every atom and the confidence.
  27 tests. **The data differ from the plan:** no series has a few hundred ligands (the 16 judged FEP
  sets have 21 to 44), so the network is trained on a pool of 88 series with crystal poses
  (`examples/openff` and the 67 series of `examples/ross`): 1,227 ligands and 21,158 pairs after the
  judged molecules (all with the same canonical SMILES, in every file) are removed, 121 validation
  molecules for the epoch and the threshold. `benchmarks/run_posenet.py` uses the protocol of C1:
  the same 16 sets, split, scrambling, reference ligand, model and measures. **The gate** (written
  before any run): (i) the pipeline (network, refinement where the confidence is good, full search
  elsewhere) is within 1 A for at least the share of the full search minus 5 points and costs less;
  (ii) the interval of the difference of the squared error of the predicted activity, pipeline minus
  search, is not entirely above zero. **The gate is met.** 140 held-out ligands: search 100 % within 1 A
  at 3.03 s per molecule; pipeline 100 % at 0.46 s (a factor of 6.6); difference of the squared
  error -0.0000 (interval -0.0000 to +0.0000); the R2pred of the two are equal on every set. **What
  it says:** the network alone takes 0.01 s and is within 1 A for 99 % (139 of 140); the refinement
  takes 0.45 s and fixes the one wrong pose (pde10, 1.17 A), whose confidence is the median of its
  set, so the confidence does not choose and the threshold trusts all poses (the fallback to the
  full search was not used and is not tested). 4 of 140 ligands have a molecule of the same
  connectivity in the pool; without them 99.3 % and 100 %. **A protein the network has not seen**
  (15 networks, each without any file of the protein; not part of the gate): the network alone 87 %
  (median 0.24 A), the pipeline 99 % at 0.42 s (a factor of 7.1), the test of the gate passed. **A
  generated conformation** (raw network, trained on crystal conformations): median 1.88 A, 14 %
  within 1 A, 54 % within 2 A; the best rigid placement leaves 1.68 A, so the network is 0.13 A above
  the limit of any rigid method; `mcs` of C1 gives 1.94 A. **Open:** training with generated
  conformations (`generated_share`, built and not run); a series with hundreds of ligands; a test of
  the fallback, which needs poses that are wrong; the network in `cmf` and the window; ND4a to ND4c,
  which needed this item. **Two checks added on 2 December 2026** (named in the docstring before
  they were run; stages `control` and `generated`). **Control, crystal conformations:** the same
  refinement without the network finds 70 % within 1 A, and a blind search of the same cost
  (`search_2`, 0.44 s) 84 %, against 100 % for the pipeline (0.47 s), so the network adds value; a
  blind search of 5 restarts finds 96 % at 0.88 s, so the saving against a fair search is a factor
  of 1.9, and 6.6 is the factor against the 20-restart search of C1. The network alone finds 99 % at
  0.02 s. **Generated conformations:** the test of the gate, with the share within 0.5 A of the
  best rigid placement as the measure, is passed (pipeline 55.7 % against 57.1 % for the search, a
  factor of 6.7 in cost, squared-error interval -0.031 to +0.080), but against a weak baseline: the
  raw network is within 0.5 A for 85 % and `mcs` for 86 %, and the refinement lowers the network to
  56 %. For a generated conformation the right rule is the raw network without refinement. The
  confidence trusted every molecule again, so the fallback is still untested. The registry
  minutes of `posenet` are 580 (254.6 hours in all). **Training with generated conformations (2
  December 2026; stages `confs`, `gentrain`, `genjudge`; test G1 to G3 named in the docstring before
  the run):** a second network, the same data, settings and seed, with half of the training pairs in
  one of 4 RDKit conformations of the molecule (the target is the crystal pose), and the threshold
  chosen on generated validation molecules. For generated conformations the raw network is within
  0.5 A of the best rigid placement for 95 % of the 140 ligands, against 85 % for the network
  trained on crystal conformations and 86 % for `mcs` (difference to `mcs` +8.6 points, interval
  +3.6 to +14.3); for crystal conformations 98.6 % against 99.3 % within 1 A; the squared error of
  the predicted activity is not worse than that of `mcs`. The test is met. The refinement still
  lowers the network to 57 %, and the confidence still trusts 97 % of the molecules (the four it
  does not trust are right), so the fallback is still untested. The first judging ran on a machine
  about 8 times slower than for the earlier rows, so the judge was run again at normal speed (the
  poses and shares were identical). One seed, one generator.
  **With each protein held out (3 December 2026; stages `genloso`, `genlosojudge`; test L1 to L3
  named in the docstring before the networks were trained):** 16 networks, each trained without any
  file of the protein of its set and with half of the pairs in a generated conformation. The raw
  network is within 0.5 A of the best rigid placement for 76.4 % of the 140 ligands, against 70.0 %
  for the `loso` networks and 86.4 % for `mcs`. L1 fails (difference to `mcs` -10.0 points, interval
  -17.1 to -2.9), L2 fails (crystal conformations 81.4 % within 1 A against 87.1 %: a loss of 5.7
  points, more than the 5 allowed), L3 holds (squared error difference -0.038, interval -0.138 to
  +0.067). **The test is not met.** The new networks are better than the `loso` networks for 6 sets,
  equal for 8 and worse for 2; for a protein not seen in training `mcs` is still the better rule.
  **Replacing the confidence head (3 December 2026; stage `trust`; test T1 to T3 named in the
  docstring before the run):** four signals of the raw pose that use neither the crystal pose nor
  training (`drift`, `overlap`, `cycle`, `pair`; `PoseNetwork.predict(..., signals=True)`), judged on
  the eight judging conditions. The head has a mean AUROC of 0.68 over the five conditions with at
  least 10 failures; the signals have 0.79 (`drift`), 0.82 (`cycle`), 0.84 (`overlap`) and 0.87
  (`pair`), so T1 holds for all four. T2 fails for all four: with 30 % of the ligands routed to
  `mcs` (protein held out, generated conformations) the share found is 81.4 % for the head and
  83.6 % to 84.6 % for the signals, against 86.4 % for `mcs` alone and 91.4 % for a perfect ranking
  (the gain must be 0.05 with an interval above zero). T3 fails for `pair` only. **The head stays.**
  For crystal conformations, refining the 30 % most doubtful poses gives 96 % to 98 % with `cycle`
  or `overlap`, against 91 % to 96 % with the head. The registry minutes of `posenet` are 1185
  (264.7 hours in all).
* **ND7. The graph neural tangent kernel as a kernel view.** The rationale above calls CMF the
  infinite-width limit of a radial-basis network. The same limit exists for a graph network: the
  graph neural tangent kernel (Du et al., NeurIPS 2019) is the kernel of an infinitely wide graph
  network at initialisation, computed in closed form from the bond graph with no training at
  all. Mixed with the five field kernels by the multiple kernel learning of E6, it adds what the
  bond graph knows and the aligned field does not, at no data cost. The model stays a kernel
  model and every interpretation tool works; the Shapley value of a graph view is per molecule
  rather than per point in space, and the co-field is read from the field views alone. *Needed:*
  `cmfqsar/gntk.py`, a few hundred lines of NumPy with no new dependency; a `gntk` view in
  `cmfqsar/mixing.py`; `benchmarks/run_gntk.py`. *Gate:* on the eight Sutherland sets and on
  COMPAS-1, the five fields plus the graph kernel against the five fields alone and against the
  five fields plus the invariant kernel of C5, with the interval of rule 4. A gain that the
  invariant kernel already gives is not a result.
  Built and measured 9 November 2026. `cmfqsar/gntk.py` is the kernel: one-hot atom types as the
  node features, two blocks of averaging over the bonded neighbourhood and a rectified layer whose
  infinite-width expectations are the arc-cosine terms, the tangent kernel carried as the sum of
  the covariance and the previous tangent kernel times the derivative term, the sum over atom
  pairs normalised to a cosine; symmetric, positive definite, independent of the atom order and
  of the coordinates, 0.07 ms per pair. `mixing.with_views` stacks any kernel view under the
  field kernels with the scale convention of the fields, so `evidence_mixing`, `sample_mixing`
  and `drop_one` treat it as one more term, and `mixing.joint_kernel` forms the kernel the ridge
  is fitted on. Measured by `benchmarks/run_gntk.py` (results in `benchmarks/results/gntk/` and
  `gntk_compas/`), checked by the 9 tests of `tests/test_gntk.py`, written up in the manual as a section of
  *The rotation-invariant autocorrelation kernel*.
  *Measured, and read as the gate asks.* Differences in q2 with their 95 % paired bootstrap intervals over the molecules. On the Sutherland sets the graph view changes q2 by +0.016 on average against the fields alone, with an interval that excludes zero on 2 of the eight sets in its favour and 0 against, and by -0.023 against the fields with the invariant kernel (1 in its favour, 3 against); added to the fields with the invariant kernel it changes q2 by +0.006 (1 in its favour, 0 against). The evidence gives the graph view 25% of the joint kernel on average, with a Bayes factor of +2.3 nats against it doing nothing (+2.7 before the repair of the ridge search on 10 November 2026, see SP1). On the 2,000 molecules of COMPAS-1D the view changes q2 by +0.470 [+0.438, +0.503] against the fields and +0.004 [-0.002, +0.011] against the fields with the invariant kernel, holding 100% of the kernel with a Bayes factor of +1857.5 (+1845.3 before the repair). Against the invariant kernel the graph view wins on DHFR and loses on COX2, BZR, ACE. On DHFR the evidence hands the graph 95% of the kernel with a Bayes factor of +16.1, and the bond graph alone predicts better than the aligned fields (q2 +0.712 against +0.641): that is the largest and most varied of the eight series, the one an alignment serves worst, and there the graph takes over from the fields rather than adding to them. Everywhere else the graph holds a few per cent of the kernel and changes q2 within its interval, and what the fields with the invariant kernel gain over the fields alone, the graph does not give. On COMPAS-1D the aligned fields are weak (q2 +0.439), the graph alone reaches q2 +0.908, the same as the invariant kernel (+0.004 [-0.002, +0.011]), and the two together gain +0.025 [+0.020, +0.030] over the invariant kernel alone, an interval well clear of zero. The gate asked for a gain the invariant kernel does not already give: it is met on the two largest series (DHFR with 361 molecules and COMPAS-1D with 2,000) and on none of the seven small ones. Whether the graph needs the molecules or the poor alignment these two series share, this benchmark cannot separate. The view stays in the library as one more term for the weights of item E6 to judge series by series, which is what they did here.
  *Open:* the graph view inside `CMFModel` itself, which today takes the stacked kernel through
  the library and not through `build`; node features beyond the atom type (bond orders, ring
  membership); and the Shapley value of the graph view per molecule, which the item describes
  and which needs the per-view Shapley machinery of F-part items on a stack of views.
* **ND8. Pretrained 3D representations as a kernel view.** E11 (iv) trains an encoder on
  unlabelled molecules of the same frame, and E10 found that unlabelled molecules close to a
  congeneric series gain nothing. A pretrained equivariant model (Uni-Mol, or the representation
  layer of a MACE or UMA potential) has already seen millions of molecules, and a Gaussian kernel
  on its per-molecule embedding enters the E6 mixing as one more view. This is the practical form
  of the semi-supervised item, with the unlabelled set large and varied, which is the case E10 did
  not cover. There is no fine-tuning: the embedding is fixed and the kernel width is the only
  parameter, so nothing overfits on thirty molecules. *Needed:* `cmfqsar/pretrained.py`, with one
  cached embedding per molecule; `benchmarks/run_pretrained.py`. *Gate:* as ND7, with one extra
  comparison against ND7, because the two views carry overlapping information; where they tie,
  the cheaper one (ND7) is kept.
  **Done 1 December 2026.** `cmfqsar/pretrained.py` (NumPy) makes a rotation-invariant vector of
  384 numbers per molecule from the hidden states of the potential UMA (checkpoint
  `uma-s-1p2p1`, task head `omol`; for each of 128 channels the number of degree 0 and the
  lengths of the vectors of degree 1 and 2, pooled by the mean over the atoms) and a Gaussian
  kernel on it with the width 1 times the median distance (`embedding_kernel`). The model runs
  once per molecule in the WSL environment, through `benchmarks/uma_embed_wsl.py`
  (`embed_molecules`); the vectors are kept in `results/pretrained/embeddings/`. The default
  settings of the fairchem package return the embedding of the first molecule for every later
  one; the program uses `inference_settings="batch"`. The vectors hold no activity, so the
  evidence of E6 is a fair judge, unlike in ND14b. `benchmarks/run_pretrained.py` follows ND7.
  **The check of EC5:** the kernel correlates at 0.19 to 0.55 with the equal-weight kernel of the
  five fields on a Sutherland series (0.19 on COMPAS-1D) and at 0.54 to 0.89 with the graph
  kernel of ND7 (0.61 on COMPAS-1D); it is a different description.
  **COMPAS-1D** (2,000 molecules of ND7, ten folds; mean absolute error in eV, q2): fields 0.239
  and 0.439; fields + invariant 0.095 and 0.904; fields + graph 0.093 and 0.908; **fields +
  pretrained 0.031 and 0.987** (against fields + invariant -0.0644 eV, 95 % interval -0.0679 to
  -0.0609; against fields + graph -0.062, interval -0.065 to -0.058). The evidence gives the
  pretrained kernel 99 % of the joint kernel.
  **The eight Sutherland series** (mean q2): fields 0.584; fields + invariant 0.622; fields +
  graph 0.599; fields + pretrained 0.608; fields + invariant + pretrained 0.630. Against fields +
  invariant the error is resolved higher in BZR (+0.049) and lower in no series; on DHFR it is
  +0.011 (interval -0.014 to +0.036). Against fields + graph it is lower in COX2 and higher in
  DHFR. The width and the pooling change little.
  **The gate** (named before any run: fields + pretrained against fields + invariant on COMPAS-1D
  and DHFR, interval excludes zero on both) **is not met**: it is met on COMPAS-1D and not on
  DHFR. The extra comparison with ND7: the two views tie on the Sutherland series, so the graph
  kernel, which needs no model, is kept there; on COMPAS-1D the pretrained view is far better.
  **What it says:** on COMPAS-1D the pretrained view is the only view that is clearly better than
  both the invariant kernel and the graph kernel, with no training on the series; on a
  congeneric series it adds nothing the invariant kernel does not give. It stays an option.
  **Open:** whether the molecules of COMPAS-1D are in the data the model was trained on; whether
  the gain comes from quantum-chemical training data (a second model would test it); other layers,
  models and poolings; the sum and the widths on COMPAS-1D; a scaffold split; the paper of the
  model was not read.
* **ND9. Diffusion models guided by the co-field, for inverse QSAR.** E11 (iii) decodes a field
  into pseudo-atoms and then matches fragments to them. A 3D diffusion model over atom positions
  and types (an EDM- or DiffSBDD-type generator) can instead be steered during denoising by the
  gradient of the kernel distance between the field of the current structure and the target
  co-field, in the way such models are steered by a pocket. The steering needs no training,
  because the gradient is the one of `cmfqsar/gradients.py`; only the unconditional generator
  needs training, and a published pretrained one serves. This is the item most likely to turn
  the co-field from a picture into a design tool. It is the generative counterpart of MC1 and
  MC7, which rank existing substituents and fragments rather than make new ones. *Needed:*
  `cmfqsar/fielddiffusion.py`, with a `cmf generate` entry that takes a fitted model and a target
  region; `benchmarks/run_fielddiffusion.py`. *Gate:* a generated molecule must be judged by a
  model that did not steer it. Fit the steering model on one half of a series, generate, and
  score the molecules with the model fitted on the other half; the gain over unsteered generation
  must exceed the interval of rule 4, and the molecules must be chemically valid and pass a
  synthetic-accessibility filter (the SA score of Ertl and Schuffenhauer 2009, below a stated
  cut-off). Without that the item is a display tool under rule 5.
  **Done 3 December 2026; the gate is not met.** `cmfqsar/fielddiffusion.py` steers the EDM model
  of Hoogeboom et al. (GEOM-Drugs weights of its authors; `benchmarks/prepare_edm.py` fetches the
  code and weights at a fixed commit) with a sampling loop without padding. In the late steps the
  predicted noise is changed by the gradient of a fitted model (the rotation-invariant
  autocorrelation kernel, so no frame is needed), centred and scaled to unit root mean square.
  Bonds are perceived from the distances, single bonds only; the molecule is the largest piece.
  The weights are read with `torch.load(weights_only=True)` and the file of arguments with a
  reader that allows only `argparse.Namespace`. Tests: guidance is a fixed-size move against the
  gradient, the reader refuses other objects, ethanol is perceived as ethanol, sampling is
  repeatable, and the guide equals the gradient of `prediction_gradient`.
  `benchmarks/run_fielddiffusion.py`: DHFR, three random splits into halves, both directions, 12
  pairs of molecules of 41 atoms per direction (144 molecules), a steered and an unsteered
  molecule from the same noise, judged by the model of the other half; scale 1.0 and the last
  half of the steps, fixed before the run. **Result.** The mean judge score of the counted
  molecules is 7.06 (51 of 72 counted) for the steered and 6.99 (42 of 72) for the unsteered
  arm: +0.073, 95 % interval -0.757 to +0.835. The gain part of the gate is not met; the validity
  part is met (71 % against 58 %). The steering model scores the steered molecules higher by
  0.605 (-0.101 to +1.302). Both arms score above the mean of the judge's half (6.15). Rule 5
  applies: the module stays as a research tool, no `cmf generate` entry was added. ND13 later
  tried a second generator (4 December 2026).
* **ND10. Predicted electron densities as the electrostatic field.** The electrostatic field is a
  sum of Gaussians on point charges, and point charges cannot reproduce the field above an
  aromatic ring or at a lone pair, which is where the ring work of part H put the chemistry. A
  network that predicts the electron density or atomic multipoles from the geometry (a DeepDFT-type
  density model, or the multipole output of a potential trained for it) gives a field with these
  features at the cost of one forward pass. The field enters as a sixth field type with its own
  mixing coefficient, in the way D9 adds a solvent field, and the kernel stays in closed form
  (rule 3) when the density is represented by Gaussians on atoms and bond midpoints with per-site
  coefficients, which is what the multipole output gives after projection. *Needed:*
  `cmfqsar/densityfield.py`; `benchmarks/run_densityfield.py`. *Gate:* on COMPAS-1 and on the
  Sutherland sets where the xTB charges helped, the five fields plus the density field against
  the five fields, and against the five fields with xTB charges, with the interval of rule 4. It
  replaces the point-charge electrostatic field only if it beats it on every set where the point
  charges were measured; otherwise it is a sixth view.
  **Done 4 December 2026; the gate is not met.** `cmfqsar/densityfield.py` reads the Molden file
  of `xtb --gfn 2 --molden` (a minimal basis of contracted Gaussians whose coefficients multiply
  unnormalised primitives), builds the density matrix, computes the overlap and dipole integrals
  with its own code (Numba), and divides the electrons over sites: an atom carries Z minus its
  on-site population, the midpoint of a bond carries minus its overlap population, and, as an
  option, every atom has its atomic dipole as a pair of charges. The sites are Gaussians, so
  rule 3 holds. Tests: closed-form overlaps, the Numba and the Python integrals agree for s, p and
  d functions, the Mulliken charges agree with xtb to 1e-5 and the dipole to 2e-3 a.u. (a
  molecule with C, N, O, H and one with S and Cl), the sites add up to the charge of the molecule,
  the dipole pairs reproduce the atomic dipoles. `benchmarks/run_densityfield.py` used the
  protocol of ND7 and ND8 (evidence mixing, the same ten folds, paired bootstrap): eight
  Sutherland series and 2,000 molecules of COMPAS-1D; one anion of THER does not converge in xtb
  and is left out. D3 found no Sutherland series with a resolved gain from the xtb charges, so
  every series is a set and DHFR is the gate series. **Result.** The density field as a sixth
  field against the fields with the xTB charges: COMPAS-1D -0.0072 eV (95 % interval -0.0089 to
  -0.0055; 0.2394 to 0.2322 eV), DHFR -0.016 (-0.036 to +0.004). The gate needed both intervals
  to exclude zero, so it is not met. Of the series only BZR resolves (-0.024), none is worse. Bond
  sites carry the gain (against atom sites only: -0.0051 eV on COMPAS-1D, -0.016 on BZR). The xtb
  charges alone add nothing. In the place of the electrostatic field the density is worse on
  COMPAS-1D (+0.0043) and THER (+0.067), so it does not replace it. Atomic dipoles raise the mean
  R2 of the series from 0.597 to 0.611 (THER -0.074, resolved) and are not part of the gate. The
  COMPAS-1D model is the weak model of ND8 (R2 0.44). Rule 5 applies: the module stays as a
  research tool and a sixth field the user may add.

**Order.** ND7 is done, taken before ND5 because it needed no computation beyond the kernels.
ND5 is done (1 December 2026; its gate was not met), and it gives ND4a its pretraining target.
ND6 is done (2 December 2026; its gate is met), the item that makes the method usable on a library.
ND4b is done (3 December 2026; its gate is not met).
ND4c is done (3 December 2026; its gate is not met).
ND9 is done (3 December 2026; its gate is not met).
ND10 is done (4 December 2026; its gate is not met).
ND8 to ND10 wait for the larger sets and for the ND4a gate.

**ND11 to ND13. Normalizing flows (30 October 2026).** A normalizing flow is an invertible
network with an exact likelihood and an exact inverse. CMF has one use for each of these two
properties and one for the degenerate one-dimensional case, which is the only flow that fits a
congeneric series. A flow that warps field space before the Gaussian kernel is not among them:
the kernel would stay positive definite, but the co-field would live in the warped coordinates
and lose its reading. A Boltzmann generator for conformer ensembles is not among them either,
because the fourth-dimension verdict says ensembles do not help, so it has nothing to improve.

* **ND11. A warped Gaussian process: a one-dimensional flow on the activity.** A monotone
  invertible transform of the response learned together with the GP (Snelson, Ghahramani and
  Rasmussen, NIPS 2003) handles a skewed or censored pIC50 scale with a handful of parameters,
  so it fits thirty molecules. The model stays linear in the field in the warped units, and the
  co-field is read in those units, which the output must say. *Needed:* a `--warp` option of the
  GP fit in `cmfqsar/model.py`, the transform stored in the model file so that `predict` and the
  conformal interval of `cmfqsar/conformal.py` report in the original units;
  `benchmarks/run_warped.py`. *Gate:* on the eight Sutherland sets and the 86-set collection,
  q² and the interval coverage and width of the warped GP against the plain GP and the conformal
  interval, with the interval of rule 4; a series whose activities are already close to normal
  must lose nothing. The item is kept as a default only if coverage improves on more series
  than it worsens; otherwise it is an option, recorded under rule 5.
  Built and measured 9 November 2026. `cmfqsar/warp.py` holds the transform -- a straight line
  plus `warp` tanh terms on the standardised activity, two by default, monotone by construction,
  inverted by bisection to machine precision -- and its fit by the warped marginal likelihood:
  the evidence of B4 with the amplitude profiled and the mean marginalised, plus the Jacobian
  that makes it the likelihood of the original activities. The transform is kept only if it
  beats the parameter penalty of the Bayesian information criterion (half the parameter count
  times log n), so a Gaussian series keeps the identity; the output says which happened and by
  how much. `CMFModel(warp=N)` learns it with the fit, fits the coefficients on the warped
  activities, computes every statistic and the cross-validated predictions in the original
  units with the warp refitted in every fold, and carries `predict` back through the inverse,
  so the conformal interval of E5 reports in the original units without being told;
  `predict_warped_interval` is the process's own interval, carried back, and no longer symmetric
  about the median it reports. `calibration` and `predict_with_sd` work in the warped units,
  where the process is Gaussian, and say so. The transform travels with the model file and with
  a fold model; `cmf build --warp N` is the option, and its report names the units the co-field
  is read in. Measured by `benchmarks/run_warped.py` (results in `benchmarks/results/warped/`
  and `warped_mittal/`), checked by the 18 tests of `tests/test_warp.py`, written up in the
  manual under *How certain is one prediction?*.
  *The collection is 38 sets, not 86.* The repository holds the 38 Mittal sets that the other
  collection benchmarks use (15 of them under forty molecules); the gate was read on those and
  on the eight Sutherland sets, 44 series in all, five 70/30 splits each. Two of the collection's 38 sets are not in the table, APZ and RYR, which have 16 and 17 molecules, too few for a 70/30 split with an interval.
  *Measured, and the item's own rule makes it an option, not a default.* The last column of each coverage group is what the gate reads. Over the 44 series the warped interval is closer to the promised 90% than the plain process's on 8 and further on 14 (1 and 2 on the Sutherland sets, 7 and 12 on the collection). The paired differences over the sets, with their 95 % bootstrap intervals: on the Sutherland sets coverage -0.2% [-0.5%, -0.0%] against the plain GP and -1.8% [-3.6%, +0.3%] against the conformal interval, width -0.044 [-0.133, +0.013] and -0.213 [-0.345, -0.080], q2 -0.002 [-0.012, +0.007]; on the collection coverage -1.1% [-2.1%, -0.2%] and -3.1% [-4.6%, -1.8%], width -0.099 [-0.170, -0.041] and -0.905 [-2.127, -0.243], q2 -0.045 [-0.086, -0.016]. The transform was kept on 32% of the Sutherland splits and 41% of the collection's, gaining +10.3 and +16.3 nats of evidence over the identity on average; where it was kept, q2 moved by -0.004 [-0.024, +0.013] on the 4 Sutherland sets concerned and -0.065 [-0.122, -0.025] on the 25 of the collection, and coverage by -0.5% [-0.8%, -0.1%] and -1.6% [-2.9%, -0.3%]. Coverage does not improve on more series than it worsens, so the warp stays an option (`--warp`) and not a default, as the item's own rule says.
  *What writing it found.* Three sets of the collection (PTC, DIAZEPAM, EV71) have no hydrogen-bond donor on any molecule, so the donor field is zero throughout, and the choice of attenuation and ridge by the evidence in `benchmarks/run_errorpred.py`, which the error benchmarks share, divided by the mean of that field's zero diagonal: the kernel filled with NaN and the evidence was finite for nothing. It now uses the model's own rule, a scale of zero for such a field; the Sutherland sets all have donors, so no stored number changed.
  *Open:* the warped process on the low-rank path, which refuses it; a transform with a
  learned number of terms rather than a fixed one; and the collection of 86 series the item
  named, which is not in the repository.
* **ND12. A flow on the landmark features as the density of a series in field space.** A flow
  on the landmark feature vector of B6, which has the fixed dimension a flow needs, learns the
  probability density of the training molecules in field space, and a new molecule gets a
  likelihood under it. This is a proper density, which none of the five scores of
  `cmfqsar/oneclass.py` is (they give a boundary or a distance) and which the GP variance is not
  either. *Needed:* `cmfqsar/fieldflow.py`, PyTorch optional, with a `flow` score next to the
  five of `cmfqsar/oneclass.py`; `benchmarks/run_fieldflow.py` under the protocol of E5 (Spearman
  ρ against the held-out error, risk–coverage efficiency, and the two-bin RMSE). *Data:* the
  docked pose sets of C1 with more than a few hundred ligands and COMPAS-1; on thirty molecules a
  flow is underdetermined, and the gate must show the point at which it stops being so. *Gate:*
  the likelihood ranks the held-out errors better than the GP variance and the best one-class
  score, with the interval of rule 4, on the sets where it is trained on more than a stated
  number of molecules; below that number the item is not used, and the number is recorded.
  **Done 1 December 2026.** `cmfqsar/fieldflow.py` (PyTorch optional) makes the landmark features of
  B6 (at most 200 random training molecules, 8 directions of largest variance, standardised), adds
  one coordinate, the distance of the molecule from the span of the landmarks, and trains a
  RealNVP flow on them (six couplings of 64 units, double precision, the last layer of each coupling
  starts at zero, so the untrained flow is the standard normal distribution; 10 % of the molecules
  are held out for early stopping, and the untrained state is one of the candidates). The extra
  coordinate is needed: a molecule unlike every landmark has a kernel row of zeros, and its
  features then look like the most typical molecule. The density is fitted on the training
  molecules that are not landmarks, which are reproduced exactly. `FlowScorer` has the interface
  of the scorers of `cmfqsar/oneclass.py`; `kind="gaussian"` gives the same coordinates with a
  plain Gaussian as the null. It is not in the command line or the window. 21 tests.
  `benchmarks/run_fieldflow.py` follows E5: the error of a ridge model on the stored joint kernel,
  and the efficiency, Spearman and two-bin RMSE of each estimate. *Data:* the docked series of C1
  have 25 ligands and are too small for a flow, so COMPAS-1D, 2D and 3D (stored kernels) are the
  large sets: training sizes 50 to 3,200 (nested), ten repeats, 1,000 test molecules each. The
  extra checks are the size-extrapolation splits of COMPAS and the eight Sutherland series. The
  gate was written in the docstring before any run.
  **The gate is not met.** The flow passes at no size from which it keeps passing, on none of the
  three sets (it needs two); the Gaussian null passes on none either. No number is recorded,
  because there is no size above which the item can be used. **COMPAS-1D:** the flow passes at 100,
  200 and 400 molecules (at 100: +0.134 above the GP variance, interval +0.105 to +0.163, and
  +0.045 above the distance to the centroid, interval +0.016 to +0.077). There it beats the plain
  Gaussian on its held-out tenth in 0 to 80 % of the fits, and where it does not it is the
  Gaussian, so the gain is from the coordinates. From 800 molecules the flow fits the density
  better in every fit and orders the errors worse: -0.124 against the Gaussian at 800 (interval
  -0.170 to -0.076), -0.159 at 3,200 (-0.180 to -0.137). **COMPAS-2D:** above the GP variance from
  400 molecules (+0.080 at 3,200, interval +0.050 to +0.112), below the best one-class score at
  every size (-0.071 at 3,200, interval -0.095 to -0.047). **COMPAS-3D:** every efficiency is
  between -0.07 and +0.03. **Size extrapolation** (9 splits): the flow is above the GP variance in
  5, above the best one-class score in 1, above the Gaussian in 5. **Sutherland** (mean
  efficiency): GP variance +0.198, best one-class +0.220, Gaussian +0.053, flow +0.105.
  **What it says:** a probability density does not order the errors better than a distance in the
  same space; a better likelihood is not a better ordering. The module stays an option under rule 5.
  **Open:** other architectures and settings (depth, width, learning rate were not varied); other
  learners than the ridge model; a larger series of a measured activity (none exists in the
  program); a better choice of landmarks than a random subset.
* **ND13. Flow matching as the generator of ND9, with design in latent space.** An equivariant
  flow over atom positions and types is invertible, so the ridge model on the decoded field is a
  differentiable function of the latent code, and design becomes gradient ascent of the
  predicted activity in latent space followed by an exact decode. That is what E11 (iii) wants and
  what a diffusion model cannot do exactly, because diffusion has no encoder. The classical
  discrete flows (RealNVP, Glow) do poorly on 3D molecules; the equivariant flow of Satorras et
  al. (NeurIPS 2021) works, and the form in use today is flow matching (Lipman et al., ICLR
  2023; FlowMol and EquiFM for molecules), which trains like a diffusion model and samples in a
  few steps. Those few steps are its gain over ND9 at library scale. *Needed:* a second generator
  in `cmfqsar/fielddiffusion.py` behind the same `cmf generate` entry, with a `--latent-ascent`
  mode; the benchmark of ND9 extended with a flow row. *Gate:* the gate of ND9, applied to both
  generators on the same series, plus the cost per accepted molecule; the two share one gate and
  the one that passes at the lower cost is kept, the other recorded under rule 5.
  **Done 4 December 2026; the gate is not met for either generator.** The user asked for the
  item to be built although the runner of ND9 says that nothing else is built on a failed ND9
  gate; ND13 differs because its generator (FlowMol3, Dunn and Koes, tag v3.1.0, GEOM-Drugs
  weights, MIT licence) makes bond orders and charges and so a molecule, and it applies the same
  gate. `cmfqsar/flowgen.py` steers the generator in two ways: the predicted end point moved in the
  last half of the steps (the settings of ND9), and *latent ascent*, in which the starting noise
  is moved along the gradient of the steering model, carried back through the 250 steps by a
  checkpointed replay of the position steps (the self-conditioning path kept; a finite difference
  agrees, -0.676 against -0.682). `benchmarks/prepare_flowmol.py` fetches the code and the weights
  (68 MB, checksums), `benchmarks/flowmol_env.sh` is the WSL recipe (Python 3.10, PyTorch with
  CUDA, the conda build of DGL), and `tests/test_flowgen.py` has five tests without the generator
  and three that need it. `benchmarks/run_flowgen.py`: DHFR, the halves, seeds and judge of ND9,
  72 seeds, four arms from the same noise and jumps (`unsteered`, `steered`, `latent`,
  `latent_random`, the last a control that moves the noise in random directions and takes the
  best of five by the steering score). **Result.** Every molecule of every arm is counted (EDM:
  58 % and 71 %). Judge score, mean of the counted molecules: unsteered 6.30, steered 6.57,
  latent 7.21, latent_random 7.08. Gain over unsteered: steered +0.268 (95 % interval -0.331 to
  +0.881), latent +0.907 (+0.347 to +1.466), latent_random +0.786 (+0.189 to +1.382). Gain of
  latent over latent_random +0.122 (-0.420 to +0.646), the third part of the gate, so it is not met;
  the last of the five latent samples gains +0.148 (-0.494 to +0.805). The gain of the latent
  route is the choice of the best of five by the steering score, not the direction of the
  gradient. The molecule is not a smooth function of the starting noise: it changed in all of 288
  moves, at every step size tried (0.05, 0.1, 0.25), because atom types and bonds jump; "an exact
  decode from a latent code" holds for the positions only. Cost per counted molecule: unsteered
  21 s, steered 34 s, latent 307 s, latent_random 89 s on a GPU shared by three jobs (EDM 113 s
  and 175 s on a CPU). Neither generator passes, so rule 5 applies to both: the modules stay as
  research tools and no `cmf generate` entry was added. **Open:** a generator conditioned on the
  target; other series; a step size that keeps the molecule (none was found); a judge that is not
  of the kind of the steering model.

**Order.** ND11 is done, the first item of this part to be built. ND12 after ND5 to ND7, on the
larger sets. ND13 was built after ND9 and met the same fate (4 December 2026).

**ND14. The neural device of 1997 as the atom-level network (7 November 2026).** The neural
device of Baskin, Palyulin and Zefirov (J. Chem. Inf. Comput. Sci. 37 (1997) 715) applies one
small network with shared weights to every atom and bond of the molecular graph, sums the
per-atom outputs into one molecule vector, and maps that vector to the property with a second
network. The sum over atoms makes the model independent of atom numbering. CMF has the same
structure with a fixed atom function: a Gaussian in space with a per-atom amplitude, summed into
a field, with the kernel the overlap of two such sums. When the Gaussian width goes to infinity
the overlap becomes the product of the two summed amplitudes, which is the inner product of two
device-style molecule vectors with one output unit. So the device is CMF with the spatial
resolution removed, and CMF is the device with a spatial pooling of finite width and a fixed
atom function; the invariant kernel of C5 sits between the two. This relation gives the device
three places in the items above, ordered by how much of CMF each keeps.

* **ND14a. The device supplies the atom amplitudes.** This is ND4a with the device in place of a
  transformer: its first level produces the per-atom amplitudes of the steric, electrostatic
  and hydrogen-bond fields, trained end to end through the differentiable ridge solution of the
  landmark features. The kernel, the co-field and the Shapley values survive, because the device
  only makes the field. The device is the better choice than a transformer on a congeneric
  series, because it has far fewer parameters and was built for data of that size; the same
  pretraining on xTB or ORCA charges and the same penalised correction to the MMFF values apply.
  It is the one route that makes the ND4a question (do learned atom values beat the physics-based
  ones inside the same kernel?) testable on a Sutherland set.
  **Done 23 November 2026.** `cmfqsar/amplitudes.py` trains a network on the atoms of the
  molecular graph (`train`; one network with shared weights on every atom, optionally with
  message passing over the bonds) that corrects the fixed amplitude of every field,
  `a = w + s d`, where `s` is the scale of the field. The last layer starts at zero, so the
  training starts at the model with the fixed amplitudes, and a penalty holds the correction
  near zero. The model stays the kernel model of ND2: the ridge solution is exact, and the
  network is trained through it. The gradient is exact and needs no stored array of overlaps
  (two passes over the atom pairs; a test compares it with finite differences, and another
  shows that the start equals the kernel model of ND2 to 1e-9). `atom_weights` returns the
  trained amplitudes as weights of the atoms, and `cofield_gaussians` gives the co-field of a
  linear model. The widths and the field weights are not trained here.
  **COMPAS-1D** (`benchmarks/run_amplitudes.py`; the splits of ND1, 1,000 landmarks, five
  splits; mean absolute error on the test rows): fixed amplitudes 0.114 eV; learned, the atom
  alone 0.105; learned, with neighbours **0.085** (against the fixed amplitudes -0.0273 eV, 95 %
  interval -0.0293 to -0.0252, lower on each split); with the Gaussian kernel layer 0.075 for
  the fixed amplitudes and **0.057** for the learned ones (difference -0.0173, interval -0.0187
  to -0.0158), which is level with ND2 (0.058, widths, weights and ridge trained).
  **The eight Sutherland series** (ten splits each, mean test R2): fixed amplitudes 0.425,
  learned with neighbours 0.452. The difference of the absolute error is resolved lower in two
  series (DHFR -0.034, THER -0.219), resolved higher in none, and not resolved in six. **The
  gate** (named before any run: COMPAS-1D and DHFR, interval excludes zero) **is met**.
  **The answer to the question of ND4a** (are learned atom values better than the physics-based
  ones inside the same kernel?): yes on a large set, and the neighbours are needed (the atom
  alone gains 0.008 eV, the neighbours 0.019 eV more); on a series of tens to hundreds of
  molecules it is not resolved in six of eight series. Early stopping on validation rows is
  needed: keeping the lowest value of the objective gives a mean R2 of 0.374 on the series.
  **What it says:** a gain of about a quarter of the error on a large set, with and without the
  Gaussian kernel layer, and it keeps the kernel, the co-field of a linear model and the weights
  of the atoms. It is not a new best model (0.055 eV for a network on the CMF vector, 0.035 for
  the device with message passing). On COMPAS-1D the co-field of the trained model correlates at
  only 0.26 to 0.66 with that of the fixed model, which is less than two splits of the fixed
  model do (0.59 to 0.80); on DHFR it correlates at 0.59 to 0.89, which is more.
  **Open:** the trainings stop at a fixed budget (30 iterations) and are not converged; one
  setting, chosen on one split of DHFR, and one start per split; no split that holds out
  scaffolds; the widths and field weights trained together with the amplitudes; the amplitudes
  not compared with chemical values (for example other charges); a model with the layer has
  no co-field. The training of all 85 splits took 15 hours on a GPU.
* **ND14b. The device's molecule vector as a kernel view.** This is ND7 or ND8 with a trained
  device instead of a tangent kernel or a pretrained model: the summed molecule vector of a
  device trained on the series, or on a larger unlabelled set of the same chemistry, under a
  Gaussian kernel in the mixing of E6. The kernel-correlation check of EC5 comes first; a view
  whose kernel correlates near one with the five fields plus the invariant kernel adds nothing.
  **Done 23 November 2026.** `cmfqsar/deviceview.py` (NumPy only) makes a Gaussian kernel on the
  molecule vector of a trained device, the 15 collectors of the QSPR Neural Device, as one more
  view for the mixing of E6 (`mixing.with_views`). It also holds the kernel-correlation check of
  EC5 (`kernel_correlation`) and the choice of the width and of the share of the view on the
  validation molecules (`choose_width`, `choose_weight`). `benchmarks/run_deviceview.py` uses
  the devices and the splits of ND1 (files in `results/featuriser/device/`); nothing is trained
  again. The device was trained on the training molecules, so the evidence of E6, computed on
  them, can trust its vectors too much; the benchmark therefore reports the weights by the
  evidence (as the plan says) and a share chosen on the validation molecules. Every score is on
  the test molecules.
  **The check of EC5:** the kernel on the collectors correlates at 0.20 to 0.54 with the kernel
  of the five fields on a Sutherland series and at 0.23 on COMPAS-1D, and at 0.22 to 0.55 and
  0.13 with the kernel of the fields plus the invariant kernel. It is far from one, so the check
  does not predict that the view adds nothing.
  **COMPAS-1D** (2,000 molecules of ND7, five splits; test R2, mean absolute error in eV): fields
  0.412 and 0.251; fields + invariant 0.907 and 0.097; **fields + device 0.981 and 0.034**
  (against fields + invariant -0.0627 eV, 95 % interval -0.0678 to -0.0574); the device itself
  0.987 and 0.035. Against the prediction of the device itself the difference is +0.0002 eV
  (interval -0.0020 to +0.0031): the view adds nothing to the device.
  **The eight Sutherland series** (ten splits each, mean test R2): fields 0.467; fields +
  invariant 0.492; fields + device 0.445; with the share chosen on the validation molecules
  0.458; without message passing 0.500; the device itself 0.356. Against fields + invariant the
  error is resolved higher in one series (THR, +0.114) and lower in none; on DHFR the difference
  is -0.028 (interval -0.081 to +0.021). The evidence gives the device 28 to 82 % of the joint
  kernel, also in AChE, GPB and THR, where the device itself has a test R2 of -0.02, 0.27 and
  0.11; there the model with the device is worse than the fields alone.
  **The gate** (named before any run: fields + device against fields + invariant, on COMPAS-1D
  and DHFR, interval excludes zero on both) **is not met**: it is met on COMPAS-1D and not on
  DHFR. The gain on COMPAS-1D is the accuracy of the device, which the view does not improve.
  **What it says:** the vector of a trained device is a different description, and a kernel on it
  is a usable view, but it carries the accuracy of the device and adds nothing to it on a large
  set, and on a congeneric series it does not beat the invariant kernel. A trained view is
  weighed too high by the evidence where the device is poor, and a share chosen on 17 to 54
  validation molecules corrects this only in part. The view stays in the library as an option.
  **Open:** the device trained on a larger unlabelled set of the same chemistry (the device needs
  activities, and no second activity exists for these series); the pretrained models of ND8; a
  split that holds out scaffolds; the evidence mixing with the device without message passing
  on COMPAS-1D.
* **ND14c. The co-field as an input feature of the device.** This is ND3 with the device as the
  regressor: the co-field read at each atom's position in the aligned frame enters as one more
  atom feature, and the device's second level replaces the ridge regression. It is the
  fitting-method change that the external check of BT7 on LiTraj pointed to. It keeps the
  alignment and gives up the linear co-field reading of the final model, so it belongs to the
  large sets (LiTraj, COMPAS-1) and not to a congeneric series.
  **Done 22 November 2026.** `cmfqsar/device.py` reads the co-field of every field at every
  atom (`atom_cofield`; the value is the overlap of the co-field with the Gaussian that the
  field puts on the atom, for a weight of one) and trains a network on the atoms
  (`train_device`: one network with shared weights on every atom, a sum over the atoms, a second
  network; called the atom network below). A training molecule reads a model fitted without its
  fold (`fold_models`), so that its features do not hold its own activity. The sum of the
  values times the weights of the atoms reproduces the linear model to 2e-11 eV on COMPAS-1D
  and 4e-7 eV on the hops. `cmf lowrank --atom-cofield FILE` writes the values for the low-rank
  model, without PyTorch. For the device of the separate project,
  `benchmarks/featuriser_device.py --atom-features FILE` adds numbers per atom from a file to
  its atom sensors; the device project is not changed.
  **COMPAS-1D** (`benchmarks/run_device.py`; the splits of ND1, the ridge regression over 1,000
  landmarks of ND2; mean absolute error on the test rows, five splits): ridge regression on the
  fields 0.114 eV; atom network on the field weights of the atom, with no place, 0.091; on the
  coordinates 0.078; on the co-field **0.083** (against the ridge regression -0.030 eV, 95 %
  interval -0.033 to -0.027: the gate is met); on the co-field of the full model 0.074; on the
  co-field and the coordinates 0.085. The co-field adds 0.009 eV to the field weights, it is
  0.0045 eV worse than the coordinates (interval 0.0024 to 0.0064), and it makes the network
  on the coordinates worse by 0.0066 eV.
  **The QSPR Neural Device without message passing** (COMPAS-1D, five splits, the settings
  it ships with): with the nine co-field values as extra atom sensors 0.127 eV. Against the
  ridge regression this is +0.0135 eV (interval +0.0105 to +0.0167), so with this device the
  gate is not met. Against the same device with its own sensors only (0.183 eV in ND1) it is
  -0.055 eV. Against the same device with the coordinates as sensors (0.122 eV) it is
  +0.0050 eV (interval +0.0025 to +0.0075). One run took 1.5 to 7.5 hours, against 2.5 to 10
  minutes in ND1.
  **LiTraj hops** (`benchmarks/run_device_hops.py`; 1,801 hops, ten folds that hold out
  structures, the best kernel model of BT7): ridge regression on the fields 0.742 eV
  (q2 +0.566); atom network on the field weights 0.564; on the place of the atom 0.535; on the
  co-field **0.514** (q2 +0.776; against the ridge regression -0.229 eV, interval -0.262 to
  -0.195: the gate is met); on the co-field of the full model 0.490. The co-field adds 0.050 eV
  to the field weights; against the place of the atom the difference is not resolved. The
  forests of BT7 stay better (0.354 to 0.374 eV), so the atom network closes about 60 % of the
  difference between the ridge regression and a forest.
  **The eight Sutherland series** (ten splits each, mean test R2): ridge regression 0.413,
  atom network on the co-field 0.342, on the co-field of the full model 0.444, on the
  coordinates 0.418. The error with the co-field is resolved higher than that of the ridge
  regression in three series and lower in none, as the item expected for congeneric series.
  **Out-of-fold values** are worse than the values of the full model on every set (resolved on
  COMPAS-1D, on the hops and in four Sutherland series). The fold models differ from the full
  model by 12 to 23 % of the spread of the values on COMPAS-1D and by 26 to 72 % on a
  Sutherland series, so training and test molecules read different features; this explanation
  was not tested on its own.
  **What it says:** with the atom network the gate is met on both large sets; with the device
  without message passing it is not met on COMPAS-1D. The reading is narrow. The atom network
  is better than the linear model on the same fields, but the co-field is not the reason: the
  atom network and the device both get as far or further with the plain coordinates. No row is a new
  best model (COMPAS-1D: 0.075 eV for the Gaussian kernel layer of ND2 on the same ridge
  regression, 0.035 for the device with message passing, 0.029 for the best model of ND1).
  The co-field stays a map for reading, and is not worth its cost as an input of a network.
  **Open:** the device with message passing and the co-field as a sensor (not run: a sensor
  with a different value on every atom removes the device's saving from equal rows, and a run
  would take days); a test of the explanation of the out-of-fold result; a split that holds
  out scaffolds; barriers from density functional theory (the hops of `nebdft`).

*Needed:* `cmfqsar/device.py`, a shared per-atom network, a sum and a second network in PyTorch
under the optional-dependency rule of E11, with the per-atom amplitudes as one output head and
the molecule vector as another; `benchmarks/run_device.py`, with rows for the three routes.
*Gate:* ND14a under the gate of ND4a, on one Sutherland set and on COMPAS-1; ND14b under the gate
of ND7, after its kernel-correlation check; ND14c under the interval of rule 4 against the ridge
regression on the same aligned fields, on LiTraj and COMPAS-1 only. *Order:* ND14a first,
because it is the cheapest test of the ND4a question and keeps every interpretation tool; ND14b
only if the correlation check leaves room; ND14c after ND14a, on the large sets.

### Multiscale modelling: the model as the fast level of a hierarchy (7 November 2026)

*Drafted 7 November 2026.* A multiscale scheme uses a fitted model between an electronic-structure
method and a coarser model: the fine level labels a few hundred structures, the model answers for
the thousands the coarse model needs. The hop model of BT7 already runs that chain by hand. The
program had the parts a hierarchy needs — the posterior variance (E2), the evidence with its
profiled amplitude (B4), the conformal interval and the measurement that the three estimates of the
error are one geometric fact (E5) — but not the form a hierarchy consumes them in. The items below
add that form, in the order of their value per unit of work; what they do not do is turn the
method into an interatomic potential, which is a field with larger data and engineering budgets and
would discard the typed fields and the global kernel that are the method's own.

* **MS1. A standard deviation in the units of the activity, its calibration, and the tolerance
  rule.** The variance of the Gaussian process is in the units of the kernel. The process that
  matches the ridge fit has the prior covariance $s\mathbf{K}$ and the noise $s\lambda$ with $s$ the
  amplitude the evidence profiles out, so $s\,(v + \lambda)$ is the predictive variance of a new
  measurement in the units of $y$, with the uncertainty of the marginalised constant mean added to
  $v$. Built and measured 7 November 2026: `cmfqsar/surrogate.py` (`Surrogate`, `cross_validate`,
  `Calibration`, `defer`, `tolerance_for_budget`, `Handoff`), `CMFModel.predict_with_sd` and
  `calibration`, `cmf build --calibration`, `cmf predict --sd --tolerance`, and
  `benchmarks/run_surrogate.py` with its table in the manual. *Measured* on the eight Sutherland
  sets, five 70/30 splits each: the root mean square of the standardised residual is 1.02 on the
  folds and 1.05 on the held-out molecules, two standard deviations hold 93 %, and the mean
  deviation is within 4 % of the error made on every set — the deviation is calibrated as it stands
  and the correction factor is reported, not needed. The rule at a tolerance equal to the
  cross-validated RMSE answers 61 % of the held-out molecules at an RMSE of 0.90 against 1.03 for
  the deferred ones, the answered error sitting at the tolerance as promised; the separation is the
  modest one E5 measured, and THER fails as it did there. *Measured on the hop sample
  of LiTraj* the same day (`run_surrogate.py --hops`: 1,801 hops in 393 structures, folds that
  hold out structures, the fine level a bond-valence barrier): calibrated again for the linear
  and the Gaussian kernel (z rms 1.05 and 0.99, 95 % and 96 % inside two standard deviations),
  and the rule separates by 1.8 rather than 1.1 — the Gaussian kernel answers 82 % of the hops at
  1.00 eV and returns 18 % whose error would have been 1.75 eV — because a held-out structure is
  often the only one of its chemical system, which is the situation a hierarchy is in. *On a
  set whose fine level is a DFT barrier* (nebDFT2k, 12 November 2026, see BT7) the deviation
  is calibrated again and orders the hops poorly (rank correlation with the absolute error
  +0.11 to +0.16), where the spread of the trees of a random forest reaches +0.45: the
  errors there grow with the barrier, and the deviation of a Gaussian process with one
  noise level cannot say that.
  **A constant deviation as the reference, added 15 November 2026,** while the seventh tutorial was written.
  The deviation is calibrated on average, and its rank correlation with the error is only +0.14, so
  the question is what it adds to a deviation that is the same for every structure. The reference
  gives every held-out structure the cross-validated RMSE of the training part. Both are scored by the
  negative log density that they give to the measured activities (nats per structure, smaller is
  better). The deviation of the model is ahead by +0.034 [+0.005, +0.061] (bootstrap over the 8 sets)
  and on 6 of the 8 sets; ACE and THER lose by 0.023 each. The held-out structures cut into thirds by
  their deviation have a root mean square of z of 1.06, 1.07 and 1.03 for the lowest, the middle and
  the highest third, and an RMSE of 0.85, 0.87 and 1.06 as the mean deviation goes from 0.70 to 0.80
  to 1.03. So the deviation is calibrated within each third, and it orders the errors, mildly. `python
  benchmarks/run_surrogate.py --reference` makes the table in under a minute.
  *Open:* a deviation that depends on the predicted value; a
  series where the kernel misses a part of the chemistry, which is where
  the factor should depart from one; and the low-rank path, whose Woodbury variance exists in
  `cmfqsar/lowrank.py` without the scale -- closed by MS6 on 9 November 2026.

* **MS2. A spatially resolved prediction as an output mode.** The global kernel returns one number
  per structure; a coarser model needs a map — a barrier per site, a reactivity per surface site, a
  growth rate per patch. The co-field lives in space, so decomposing a prediction into the
  contributions of atoms or regions is a projection and not a new model; M5 did it by hand with a
  site as the sample. *Gate:* the per-site contributions of a cell model, summed, equal its
  prediction, and the site ranking they give agrees with the site-resolved model of M5 on the SAC
  set at Spearman ρ above +0.7.
  Built and measured 9 November 2026. `cmfqsar/sitemap.py` is the output mode: `SiteMap` (the
  numbers, where each place is, the fitted constant as a place of its own, the prediction, and
  `check` for the sum), `site_map` and `site_maps` (a molecule split over its atoms by rule 3, a
  cell over its sites by the M5 split, chosen by what the structure is), `region_map` with
  `by_element` and `shells_around` (a group of places sums because a split is additive; the shells
  of a periodic cell are measured through the images), `write_maps` and `write_json` (one row per
  place with its position, in the form a kinetic Monte Carlo or phase-field code reads), and
  `site_predictions` for the other map — what a **site model** answers at every site of a cell,
  which is a prediction and not a share. `cmf sites` is the command, and it replaces the refusal
  `predict` used to give a site model. Four kernels are refused by name with the reason: the
  surface channels with their heights, the reciprocal-space structure factors, the three-body
  channels whose shares belong to triangles, and the periodic overlap kernel. Measured by
  `benchmarks/run_sites.py --agreement` (`benchmarks/results/sites/agreement.json`), checked by the
  27 tests of `tests/test_sitemap.py` and four more in `tests/test_cli_subcommands.py`, written up
  in the manual under *A site of the cell as the sample* and *The three decomposition rules*.
  *The first half of the gate is met, exactly.* On the single-atom catalyst set the places and the
  fitted constant differ from the model's own prediction by at most 3.5e-13 over all four targets,
  which is round-off, and the same holds for the atom split of a molecule under both the overlap and
  the rotation-invariant kernel.
  *The second half is not met on the reading the gate states.* Both models are fitted on the same
  catalysts with the same kernel, the same cutoff and the same ridge value — only the sample
  differs — and everything is out of fold over five folds. Within one cell, over all 127 sites, the
  rank correlation between the split and the site model's predictions is +0.025 to +0.476 on the four
  targets, above +0.7 on at most 13 % of the cells. Across the cells, at the one site of each cell
  that was measured, it is -0.001 to +0.743, so it passes +0.7 on one target of the four and not on the
  others. What the split does do is locate the property: the metal site is the largest place of the
  split in 62 to 77 % of the cells and carries 8.1 to 11.7 % of the weight where an even spread would
  give it 0.8 %.
  *Why, and what it means.* Two reasons, and neither is a fault in either model. The quantities
  differ: a contribution says how much of this cell's answer came from this place, and a prediction
  says what would be measured there, so the places a cell model leans on need not be the places
  that bind most strongly. And the site model was fitted on the metal site of every cell and on no
  other site, so its answers at the carbon and nitrogen sites are extrapolation — the gate compares
  the split against a model that was never shown the places the comparison runs over. Compared as
  models, where both stay inside their training data, the two predictions agree at +0.968 to +0.992 and
  both track the measurement (+0.771 to +0.952 and +0.762 to +0.956). So the map is an output mode and an
  interpretation; a number per site to hand to a coarser model comes from a site model, and MS7 can
  now write either of the two maps as a table that model reads.
  *Open:* the split of the four refused kernels, each of which needs its own derivation; a map of a
  surface patch rather than a site, which waits for the surface split; and a site-level data set
  with more than one measured site per cell, which is what would test the ranking without asking a
  model about places it never saw — the lithium set of M5 has many sites per cell but no cell-level
  target to split.

* **MS3. Analytic gradients with respect to the atom positions.** The overlap kernel is
  differentiable in closed form, as EC5 showed for the field gradient. The gradient of a prediction
  gives an effective force, which lets the co-field act as a potential of mean force in a
  relaxation, a Monte Carlo move or the design loop of M11, without the model becoming a force
  field. *Gate:* the analytic gradient agrees with finite differences to 1e-6 on every field type,
  and a relaxation of a posed molecule under it ends at the pose the confidence aligner finds.
  Built and measured 9 November 2026. The overlap kernel already had its gradient in
  `cmfqsar/gradients.py`; this item added the two pieces that were missing. The first is the
  gradient on the **rotation-invariant** kernel, which has no training atom to overlap with:
  `cmfqsar.invariant.autocorrelation_gradient` differentiates the distance channels of one
  structure, and `cmfqsar.gradients` carries the chain through the cosine normalisation, where the
  model collapses into one vector in channel space and the row length of item M15 appears as the
  second term of the derivative. Any kernel layer and the fitted block weights are included. The
  second is `cmfqsar/relax.py` (`relax_pose`, `relax_poses`, `pose_rmsd`): a rigid-body relaxation
  of a pose under the gradient, six parameters about the molecule's own centroid, with the
  displacement guard of `varalign`. Measured by `benchmarks/run_gradient.py --stage invariant` and
  `--stage relax` (results in `benchmarks/results/gradient/`), checked by the 41 tests of
  `tests/test_gradients.py` and the 9 of `tests/test_relax.py`, written up in the manual under
  *The gradient of a prediction*.
  *The first half of the gate is met.* On the invariant kernel the disagreement with central finite
  differences falls as the square of the step over four decades and bottoms at 3.1e-9 on the
  steroid set and 5.2e-9 on THR (five fields, 255 channels), and at 1.9e-8 on a local environment
  of the public hop set (ten fields, 935 channels, 22 atoms) -- positions and atom weights
  together, with every kernel layer. The analytic form is 414 to 565 times faster than the finite
  difference it replaces.
  *The second half is not met, and the measurement says why.* The relaxation itself is right: with
  the gradient it reaches the same value of its objective as the same search without one, and it
  gets there in 24 to 86 times fewer evaluations, the two searches stopping 0.00 to 0.09 A apart.
  But the pose it reaches is not the pose the confidence aligner finds. The two end 0.97 to 2.19 A
  apart, the posterior variance at the prediction's pose is 11 to 33 times the variance the aligner
  reaches, and the prediction at the aligner's pose is 1.4 to 2.2 units lower. The gate asked two
  different objectives to agree: raising the prediction moves a molecule towards the training
  molecules that are active, while raising confidence moves it towards the training set as a whole
  with redundant members down-weighted by the inverse kernel. Confidence remains the criterion for
  a pose to predict from, because it uses no activity value of the molecule being placed; the
  relaxation answers where a molecule would have to sit for the model to call it active.
  *Open:* the derivative of the surface, periodic, reciprocal-space and three-body channels, each
  of which builds its channels differently and is refused with that reason; the signed three-point
  block of the invariant kernel, whose sum is over triples and not pairs; and a free-atom
  relaxation with a term that keeps the geometry, which is what the steepest ascent of the
  benchmark shows is needed, since it pulls bond lengths apart by up to 0.8 A. MS7 can now hand
  forces to a simulation.

* **MS4. A resolution-aware kernel.** A sum of kernels over several Gaussian widths, with the
  mixture fixed by the evidence, lets one model see fine and coarse structure at once; the M6
  finding that a longer cutoff costs accuracy is the symptom. The same machinery lets a
  coarse-grained bead carry a wide Gaussian and an atom a narrow one. *Gate:* the kernel
  correlation between the all-atom and a bead description of the same structures (the whole-kernel
  criterion of EC5), and no loss of q² on the Sutherland sets against the single width.
  **Built and measured 15 November 2026.** `cmfqsar/resolution.py`: `width_kernels` stacks the
  joint kernel at several widths, `fit_width_mixture` fits their weights by the evidence
  (`mixing.evidence_mixing`), `mixed_kernel` sums them; `bead_groups` maps atoms to beads by a
  stated rule (`united`: a heavy atom with its hydrogens; `four`: up to four bonded heavy atoms,
  grown along bonds as in MARTINI), `beads_of` gives each bead the summed weights and the spread
  of its atoms, and `bead_kernels` computes their kernel through the radius-scaled overlap of the
  steric field, so a bead of one atom is that atom exactly. `benchmarks/run_resolution.py` on the
  eight Sutherland series, five folds repeated three times, every choice on the training block.
  *The width part of the gate is met:* widths weighted by the evidence against one width chosen
  by the evidence, mean q² difference +0.003, no series with its interval wholly below
  zero; no gain either, as the per-field widths and the wavelet screen found. *The bead part:*
  united-atom beads correlate 0.970 to 0.997 with the all-atom kernel at width 1 and
  their models equal the all-atom ones (mean +0.010); four-atom beads correlate
  0.632 to 0.909, their electrostatic field alone 0.20 to 0.81, and their
  models are worse on average (-0.041, interval below zero on COX2).
  The EC5 rule (0.98 or more: no model differs) held; below 0.98 the models may differ, and
  for the four-atom beads they did, mostly for the worse. 11 tests in
  `tests/test_resolution.py`. *Open:* the periodic kernel of M6 with a mixture of widths, which
  is the symptom the item named; beads for ensembles; a bead that keeps the dipole of its group.

* **MS5. Ensembles as the normal input.** Equation 10.1 makes the kernel of two ensembles exact.
  A trajectory or a sampled shell as the sample, with the single structure as the special case, is
  how temperature enters a static field method; BT5 did it for solvation shells. *Gate:* the
  ensemble path reproduces the BT5 numbers from the same frames through the general entry.
  **Built and measured 14 November 2026.** `cmfqsar/ensembles.py` makes any weighted set of
  structures one sample: `ensemble_molecule` keeps members with the same atoms as conformations
  and packs members with their own atoms side by side in one RDKit molecule, whose properties
  give each member's size, weight and atom map; `build_fields` gives the mean field of a packed
  ensemble in the ensemble mode and its first member otherwise. `load_dataset` groups records
  with `ensemble_by` and reads a weight per record with `member_weight`; until now it dropped
  records with other atoms without a message. The command line has `--member-weight` on `build`
  and `predict`, `--ensemble-by` on `predict`, and accepts `--conformer-weighting given`, which
  the manual already showed and the command line refused. *The gate is met exactly*
  (`benchmarks/run_ensembles.py`, `benchmarks/results/ensembles/`): the 989 shells of the 62
  electrolytes, written to one file and read back through the general entry, give tables
  identical to the last bit to BT5's at all four widths, and every number of BT5's two shell
  models (both targets, both splits) is reproduced; BT5's own path, run again as the control, is
  identical to the stored file. The first version moved the numbers by 5e-12, because the weights
  were divided by their sum twice; they are now divided once. The measurement also found that the
  fields of every ensemble, conformational ones included, dropped the non-field descriptors; they
  now travel with the ensemble. 16 tests in `tests/test_ensembles.py`.
  **What the ensemble is worth, added 15 November 2026,** while the fourteenth tutorial was written.
  The gate says that the general path equals BT5's path. It does not say what keeping 16 shells gives.
  Stage `members` of `run_ensembles.py` (14 minutes) reads the same shells through the general path
  with the alignment-free model of BT5 and the same folds, and keeps the 1, 2, 4, 8 or 16 members of
  largest weight, or all 16 with equal weights. On the activation energy the single heaviest shell has
  a mean absolute error of 2.05 kJ/mol with random folds and 2.15 with folds by composition, and the
  16 shells 1.61 and 1.68. The gain is +0.45 [+0.07, +0.86] and +0.47 [+0.09, +0.85]. It is small with
  4 shells (+0.12 and +0.12, with intervals that contain zero) and clear of zero from 8 shells (+0.41
  and +0.49). Equal weights give 1.61 and 1.71, so the given weights add nothing. On the log10 of the
  conductivity the shells add nothing over one shell: every gain is within 0.021 and every interval
  contains zero. The composition (the molality with the solvent fractions) is clearly below every
  shell model on the conductivity (the 16 shells minus the composition: -0.047 [-0.066, -0.029] and
  -0.029 [-0.047, -0.010]). On the activation energy the 16 shells are behind it by -0.24 [-0.57,
  +0.11] and -0.25 [-0.59, +0.12], which the interval does not separate from zero. So the ensemble is
  worth keeping for the activation energy, and the shells are worth no more than the composition on
  either target. The control, the 16 given members against the stored records of BT5, differs by 0.
  *Open:* an energy per
  member for a Boltzmann weighting of members with different atoms; an atom map found
  automatically for members that share a part.

* **MS6. A fit that scales.** A sparse Gaussian process or the Nyström form of B6 with the scale
  of MS1 attached, so the surrogate level can be trained on the hundred thousand structures of a
  public DFT set; LiTraj is the test case. *Gate:* the calibration of MS1 holds on the low-rank
  path within 0.1 in the root mean square of z.
  Built and measured 9 November 2026. `LowRankSurrogate` in `cmfqsar/surrogate.py` is the
  Gaussian-process reading of a fit made in the space of its landmarks: the scale, the posterior
  variance and the term of the unknown mean all have an m by m form through the Woodbury
  identity, and the Gram the low-rank fit already stores holds everything they need, so nothing
  of size n is built and a model read back from a file gives its deviation without its training
  set. `CMFModel.surrogate`, `predict_with_sd` and `calibration` reach it with the same calls as
  the exact path -- the refusal `surrogate()` used to give a low-rank model is gone --
  `lowrank.cross_validate` returns the out-of-fold deviation with `with_sd=True`, on the same
  folds the exact path uses for the same seed, and `LowRank.joint_self` is the exact self-kernel
  that keeps the deviation from falling to zero where the landmarks span nothing. Measured by
  `benchmarks/run_surrogate.py --low-rank` (`benchmarks/results/surrogate/lowrank_*.json`),
  checked by the 12 tests of `tests/test_lowrank_surrogate.py`, written up in the manual
  under *The model as the fast level of a hierarchy*.
  *The gate is met where the landmarks span the data.* On the stored splits of the eight Sutherland sets -- the same five splits,
  attenuation and ridge as MS1, so only the path differs -- the root mean square of z on the
  low-rank path differs from the exact path's by at most 1.1e-08 with the training
  molecules as the landmarks (the same kernel computed another way, so this is round-off, and the
  tests fix it), by at most 0.60 with half of them and 1.20 with a quarter,
  on the folds and on the held-out molecules alike. So the gate holds where the landmarks span the data, which is the reading's own claim, and the approximation loosens it in one direction: with half the molecules as landmarks the root mean square of z falls below the exact path's on every split, by 0.07 on the folds and 0.11 on the held-out molecules on average, and with a quarter by 0.16 and 0.23 -- the deviation of the approximate model is larger than its error. That is the term which keeps the variance from falling to zero where the landmarks span nothing being conservative by construction, not an error in reading it; the largest single-split differences, 0.60 and 1.20, are both GPB, where 46 training molecules leave a quarter at twelve landmarks.
  *What writing it found.* Two faults of the low-rank path, both older than this item and both
  invisible on a set where every molecule carries every field. The exact fit scales each field by
  one over the mean of its normalised training diagonal, which is 1 for a molecule whose field is
  not identically zero and 0 for one whose field is, so the scale is above one on a set with
  molecules that lack a donor or an acceptor; the low-rank path took one, and with the training
  molecules themselves as landmarks its kernel missed the exact one by 1 % on the ACE set. And the
  self-kernel it kept for the variance counted every field as one for every molecule, where the
  normalisation leaves a zero field at zero, so such a molecule had its deviation inflated by that
  field's whole share. Both are repaired in `fit_low_rank` and `LowRank.joint_self`, with a test
  on a series of acids, esters and a nitrile that would have caught them; `cmf build --low-rank`
  now uses the same scale when it chooses its ridge and reports `--calibration`, which it had
  passed over without a word. B6's own benchmark does not go through the repaired code, so its
  stored numbers stand.
  *What is not measured.* The deviation on a set of a hundred thousand structures. The path can
  compute it -- its memory is the rank squared whatever the number of molecules, as B6 measured
  -- but the test case this item names is held in the repository as a sample of 1,801 hops, and
  the hop model of that sample is the rotation-invariant local kernel, which has explicit
  features and does not go through the low-rank path at all. The measurement needs the overlap
  kernel on a large set in one frame.
  *Open:* that measurement; the normalised conformal interval of E5 on the low-rank path, which
  is still refused although the deviation it would divide by now exists; and a sparse
  Gaussian process proper (inducing points fitted rather than drawn), which this item did not
  need to meet its gate.

* **MS7. Interfaces.** An ASE calculator wrapper for a model, the co-field written as a cube file,
  and the site map of MS2 written as a table a kinetic Monte Carlo or phase-field code reads.
  *Gate:* the hop simulation of BT7 reads the model through the wrapper and gives the numbers the
  benchmark stores.
  Built and measured 9 November 2026. `cmfqsar/interfaces.py` holds the three ways in.
  `CMFCalculator` is an ASE calculator: the prediction as the energy, minus the analytic gradient
  of MS3 as the forces, and a `sign` that turns the objective round, because an ASE optimiser
  minimises while a design loop wants the prediction raised. It reports `energies only`, and names
  the kernel and the reason, for a model MS3 does not differentiate. `HopBarriers` takes a
  structure, enumerates the symmetry-distinct paths of the mobile ion, builds each environment the
  way the training set was built and returns a `BarrierTable` -- each path's end sites, length,
  midpoint, how many paths it stands for, its predicted barrier, `write_table` and `percolation()`
  -- with `hopset=` for a caller that already has the network. `write_cofield_cube` writes the
  co-field as a cube file, and for a model on one lattice the cube is one cell with the lattice
  vectors as its own axes, which the earlier export could not do (it needed a cubic cell);
  `cmf cofield --cell STRUCTURE` is that on the command line. The site map of MS2 needed no new
  interface and is re-exported from this module so that one import gives every way out. Measured
  by `benchmarks/run_hops.py --interfaces` (`benchmarks/results/hops/interfaces.json`), checked by
  the 18 tests of `tests/test_interfaces.py`, written up in the manual under *Reading the model
  from another program*.
  *The gate is met.* The public hop model was rebuilt at its stored width and ridge and read
  twice: by the route the benchmark script uses, and through `HopBarriers`, which is handed a
  structure and builds the environments itself. On the three hosts of the lithium interface study,
  which that model has never seen, the two routes agree to 1.2e-11 eV over
  48 distinct paths; the two barriers the stored table lists against a DFT
  elastic-band calculation come back as stored (both to every digit the stored table keeps); and the percolation thresholds
  of the three hosts, which is what a conductivity estimate starts from, come back as well. The
  interface is a way in and not another model, which is the only property a component of somebody
  else's calculation has to have. It is not faster: both routes pay for the same environments and
  the same kernel against the training set, and the interface pays a little more because it works
  one structure at a time.
  *What writing it found.* The periodic **overlap** kernel had no refusal in the gradient of MS3,
  because those refusals are written per kernel source and this kernel carries the ordinary one.
  It evaluates the overlap against an image-expanded table, so moving one atom moves every image
  of it and the derivative gains a term over the images. `cmfqsar/gradients.py` now refuses it by
  name, with the reason, instead of answering with a number nobody has checked.
  *Open:* the ASE calculator has no stress, since the derivative with respect to the cell is one
  of the gradients MS3 left out; a `HopModel` is not written to a file, so the barrier interface
  takes a model fitted in the same session rather than a saved one, which a command line of its
  own would need; and the site map of a surface patch waits for the surface split of MS2. MS8 can
  now read the chain through one interface.

* **MS8. One end-to-end chain with its error carried through.** DFT barriers, the model with its
  deviation, the hop simulation, the measured conductivity, and a statement of how the deviation of
  MS1 moves the final number. The hop model of BT7 is two thirds of this chain. *Gate:* the
  conductivity with an interval, against the measured one of at least three of the disordered
  conductors of M2.
  **The chain to the activation energy, built and measured 12 November 2026**
  (`benchmarks/run_conductors.py`, `benchmarks/results/conductors/`). The forest on the
  invariant field, fitted on the 1,652 DFT barriers of nebDFT2k (BT7), predicts the 6,408
  hops of the thirteen conductors with a standard deviation each (the spread of its trees,
  calibrated on folds; 46 % of the squared error is common to the hops of a structure, and
  the draws keep that). The percolation barrier of the hop network is set beside measured
  activation energies of six structures. *The error carried through:* the 95 % interval is
  about 1 eV wide, where the measured values lie between 0.25 and 0.44 eV; it is two to
  three times as wide as the standard deviation of one barrier (0.50 eV gives 1.12 eV,
  0.05 eV gives 0.15 eV), so a useful interval needs barriers at the accuracy of the DFT
  calculation. *Without the interval:* the mean absolute difference to the measured values
  is 0.24 eV, against 0.16 eV for the bond-valence network and 0.07 eV for one number for
  all six. *The model does not carry over:* its predictions correlate with the bond-valence
  barriers with r = +0.84 inside the training set and +0.09 for the conductors, which have
  partly occupied sites and four elements without a field of their own (Ge, La, N, Zr); the
  sulfides are within 0.08 eV and the garnets too high by a factor of two. The gate asks
  for a conductivity; an activation energy is what the program can give without an attempt
  frequency and a number of carriers. Five of the six measured values come from search
  summaries and are marked so.
  **The conductivity, built and measured 15 November 2026** (`cmfqsar/conduction.py`,
  `benchmarks/run_conductivity.py`, `benchmarks/results/conductivity/`). The hop simulation is
  solved exactly: the long-time diffusion coefficient of one ion on the periodic hop network
  follows from one linear system with the graph Laplacian, checked against kinetic Monte Carlo
  and against networks with a known answer; rates beyond 10^5 either way of the critical one
  are dropped or capped, which moves the result by under 1e-4. The rate is nu exp(-E/kT) with
  the attempt frequency drawn from 10^12.5 to 10^13.5 Hz; the conductivity is that of a
  lattice gas of the lithium sites, q^2 (N/V) c (1 - c) D / kT. Three conductors have a measured
  conductivity read in its source (Li10GeP2S12, Ta-doped LLZO, LLTO). *The gate as written is
  met:* each has a conductivity with an interval, and each interval holds the measured value.
  *It is worth little:* the intervals are about 20 decades wide; the point predictions
  are 6.0 decades off on average (LGPS -0.2,
  the garnet -11, LLTO
  -7), the bond-valence landscape
  4.2, and the mean of the other measured values
  0.7. *The deviation of MS1 carried through:* 0.50 eV per
  barrier gives 20 decades, 0.05 eV gives 2.6, 0.025 eV 1.6; the attempt
  frequency alone adds 1.0. 12 tests in
  `tests/test_conduction.py`. *Open:* DFT barriers of a few hops of the conductors, which would
  measure the transfer; a training set with partly occupied sites; site energies for the
  forest's network; measured values for the other conductors (the beta-Li3PS4 and Li3N pages
  showed a bot check or no absolute value).

* **MS9. A parameter set for a cell model, with its deviations.** A cell-level continuum model
  (the Doyle–Fuller–Newman model and its single-particle reductions, as PyBaMM implements them)
  is a set of partial differential equations over the electrode thickness and the particle
  radius, with time, boundary conditions and transport. It is not a model this program can be,
  since the program has no time axis and no transport equation; it is a model the program can
  feed. Its parameters are what the battery items predict: the open-circuit voltage from the
  ladder of BT3, the solid diffusion coefficient from the hop barriers of BT7 through an Arrhenius
  law and the percolation threshold of MS7's `BarrierTable`, the electrolyte conductivity and its
  activation energy from the shells of BT5, and the effective transport parameters of the porous
  electrode (tortuosity, effective conductivity) from a kernel on the tomographic phase field,
  which the microstructure pilot measured on elastic and conductivity labels and which carries
  the pilot's limit that a second-order statistic does not see percolation. The measured results
  say what the program contributes here. On three of the four cell-level averages measured so far
  the composition descriptor was not beaten, so the value is not a better parameter value. It is
  the standard deviation of MS1 in the parameter's own units, and the tolerance rule that says
  which parameter should go to DFT or molecular dynamics instead of to the model. The item has
  three parts. A writer in `cmfqsar/interfaces.py` takes the predictions of one or several models,
  converts each to the quantity and unit the cell model reads (a barrier to a diffusion
  coefficient at a temperature, with the deviation carried through the exponential; a ladder to a
  voltage-against-stoichiometry curve), and writes a parameter set in PyBaMM's form with a
  deviation per parameter. A sampler draws parameter sets from those deviations and runs the cell
  model once per draw, so the output is a distribution of capacity-against-cycle curves rather
  than one curve. A report says which parameter's deviation moves the final number most, as the
  share of the output variance attributed to each parameter by one-at-a-time sampling. *Gate:* on
  one cell whose parameters are published (the graphite/NMC cell of the Chen 2020 parameter set
  in PyBaMM is the usual reference), replace one parameter at a time by the model's prediction
  with its deviation and report the capacity-fade interval against the curve from the published
  value. The interval must contain the published curve for every parameter whose MS1 calibration
  holds (z rms near 1), and the report must rank the solid diffusion coefficient and the exchange
  current ahead of the voltage curve, as the cell-model literature does. What this item is not: a
  surrogate of the cell model, which runs in seconds and needs none, and not a model of
  degradation, whose dynamics stay in the cell model. A product kernel over materials and
  cell-design parameters for optimisation over many evaluations is a later item, and only if MS9
  shows that the materials kernel adds something a Gaussian process on the parameters alone does
  not. Under rule 5 the benchmark script is `benchmarks/run_cellmodel.py`, with PyBaMM an optional
  dependency as pymatgen is.
  **Built and measured 13 November 2026** (`cmfqsar/interfaces.py`, `cmfqsar/cellmodel.py`,
  `benchmarks/run_cellmodel.py`, `benchmarks/results/cellmodel/`). The writer, the sampler and
  the report are as described; the cell model is PyBaMM's single-particle model with electrolyte
  and the growth of the passivating layer, on the Chen 2020 set (4.992 A.h, 0.023 % lost over ten
  cycles). Four parameters are predicted, each with a deviation measured on held-out groups: the
  positive particle diffusivity from the forest on nebDFT2k through the percolation barrier of
  layered LiNiO2 (which percolates in two directions), the open-circuit voltage as a shift from
  the composition model on the 303 insertion pairs of BT3, the electrolyte conductivity as a
  factor from the composition model on the 62 electrolytes of BT5 with the cell's own solvent
  mixture held out, and the Bruggeman exponent from a kernel on 200 generated two-phase
  structures. A fifth, the exchange-current density, carries a stated spread. All four
  deviations are calibrated (z rms 0.98 to 1.07). **The gate is not met in either part.** The
  interval holds the published curve for four of five parameters; it misses for the Bruggeman
  exponent (4.983 to 4.990 A.h against 4.991), whose generated structures are more tortuous than
  the fitted 1.5. The ranking puts the open-circuit voltage first under both readings (72.8 % of
  the variance, elasticity -2.43), because this program's deviation on a voltage is about a volt;
  between the two transport parameters the expected order holds. *What it shows:* the
  electrolyte conductivity agrees with the published set to 1.3 %; the diffusion coefficient's
  interval spans sixteen orders of magnitude and holds the published curve only by covering
  every capacity from 0.61 to 5.01 A.h; its median barrier, 0.87 eV, is 0.41 eV above the one
  the published coefficient corresponds to, and the tolerance rule, which now reports whether a
  narrowed interval still holds the published value, finds no deviation that is both narrow and
  right -- the error is a bias and not a spread. The deviations move the level of the capacity
  curve and not its slope (0.18 to 0.20 % lost over 100 cycles at every edge). *Open:* barriers
  for a cathode with partly occupied sites, and a measured electrode microstructure in place of
  generated ones; the product kernel over materials and cell design stays a later item, since
  MS9 did not show the materials kernel adding anything.
  **The electrolyte under stress, measured 13 November 2026** (`--stage stress`). At the
  one-hour rate the cell does not respond to its electrolyte, so the conductivity and the
  Bruggeman exponent were drawn again with the full Doyle-Fuller-Newman model at 1 to 2.5
  times that rate, and the conductivity at 263 and 253 K, carried there by the activation
  energy BT5's composition model also predicts (13.56 +/- 0.91 kJ/mol against 13.68
  measured, z rms 1.13). The published electrolyte functions have no temperature dependence,
  so the reference is the electrolyte as CALiSol-23 measured it. The predicted interval holds
  the measured electrolyte's capacity under all eight conditions and, in the cold, excludes
  the published curve (up to 0.055 A.h too high). The Bruggeman exponent takes over at fast
  discharge: at 2.5C it explains 99.7 % of the variance and misses the published curve by
  0.53 A.h (0.0015 A.h at 1C).
  **A second reference, measured 13 November 2026.** Landesfeind and Gasteiger (2019)
  measured all four transport parameters of the same electrolyte against concentration and
  temperature, and PyBaMM ships their functions (`ORegan2022`), so nothing was downloaded.
  Against their conductivity the predicted interval holds under 6 of 8 conditions; it
  misses at 263 K and 1.5C (0.010 A.h) and at 253 K and 1.5C (0.33 A.h, below their
  measured range), because one activation energy does not describe the conductivity below
  about 263 K (14.6 kJ/mol from 298 to 263 K, 20.7 from 263 to 253 K). With all four
  measured, the cell gives 4.609 A.h at 2.5C against the published 3.675, and the Bruggeman
  interval misses by 0.035 A.h instead of 0.53: most of that miss came from the published
  electrolyte's diffusivity. Their transference number and thermodynamic factor are read
  at +20 degrees Celsius in colder cells, since the study calls them less precise below
  it and the fitted transference number is negative from 0 degrees down. *Open on the
  electrolyte side:* the diffusivity, the transference number and the thermodynamic factor
  now have a measured reference but no prediction, and in the cold they decide the
  capacity; the conductivity prediction is one condition, a molality compared with a
  molarity. The three are items BT9, BT10 and BT11 of the battery section, and the
  conversion to a molarity is part of them.
  **How accurate the three would have to be, measured 13 November 2026**
  (`--stage tolerance`). The response curve of the cell to each of the three was run around
  the measured function under the same eight conditions. For a capacity that may move by 5 %
  the diffusion coefficient may be as low as 0.32 of the measured value at 1C and 0.83 at
  2.5C, and has to be within 4 to 10 % in the cold cells that exhaust their electrolyte. The
  two published constants cost at most 0.8 % and 2.2 % at room temperature. The record is in
  the battery section, before item BT9.
  *Open on the electrode side:* the exchange-current density keeps its stated spread. What
  can be given a value from data is its activation energy, which decides it in a cold cell.
  That is item BT12 of the battery section. Its tolerance stage (`--stage exchange`, run
  13 November 2026) says that the stated spread of a factor of 10 moves the capacity by less
  than 5 % under all eight conditions, and that a cold cell tolerates an activation energy
  that is 32 kJ/mol or more above the published one on one electrode.
  *The same scheme with a field model in every channel, 14 November 2026*
  (`benchmarks/run_cellmodel_fields.py`, `benchmarks/results/cellmodel_fields/`, 9 tests in
  `tests/test_cellmodel_fields.py`; the channels of `run_cellmodel.py` were made reusable for
  it, and its own parameter set came out identical afterwards). The entry above takes for
  every parameter the model with the smallest error, and for the voltage and the
  conductivity that is a kernel on the composition, for the barriers a forest. The question
  here is narrower: is the scheme implemented when every predicted channel is a kernel on
  continuous fields? It is. The barriers come from kernel ridge regression on the invariant
  field of a hop (0.298 eV with structures held out, against 0.228 for the forest on the
  same rows), the voltage from the kernel on the periodic fields of the cell (0.701 against
  0.555 V), the conductivity from the kernel on the fields of the sampled solvation shells
  with the molality (0.113 against 0.069 on the base-ten logarithm), and the tortuosity from
  the same field kernel as before. All four deviations are calibrated, with z rms from 0.91
  to 1.23. Each parameter was drawn alone and all five together: the cell model completes
  122 of 200 joint runs, with a capacity between 0.049 and 5.403 A.h, and refuses the rest
  because a drawn voltage far from the published one leaves no capacity inside the voltage
  limits. *What this does not claim.* The field models are not the better ones in three of
  the four channels, and the verdict of this item does not change: the intervals of the
  diffusion coefficient and of the voltage cover almost every capacity the cell can give.
  One observation is recorded and not read as a result: for the cathode itself the kernel
  on the fields gives 3.9e-14 m2/s and the forest 4.8e-22, against 4e-15 published. It is
  one structure, inside intervals of many orders of magnitude.

**Order.** MS1, MS2, MS3, MS6 and MS7 are done: a deviation in the units of the activity, a map,
a gradient, the same deviation on the path that scales, and the interfaces that carry them out.
MS4 after M6 is revisited; MS5 as its data arrive; MS8 last among the hop items, since it needs
all of the others. MS9 can run alongside MS8: both carry the deviation of MS1 through a coarser
model, MS8 through a hop simulation to a conductivity and MS9 through a cell model to a capacity
curve, and MS9 needs no new data because its reference parameter set is published.

### Spectroscopy: a spectrum as the target, the sample and the bridge (9 November 2026)

*Drafted 9 November 2026.* A spectrum meets the method in three roles, and the repository already
holds a measurement in two of them. As a **target**, a spectroscopic observable is a property like
any other: LP2 predicts 13C shifts from the local field (q² +0.973 and 8.8 ppm against +0.853 and
20.5 ppm for an atom-centred count, with the best envelope width at 1.0 Å, which is the behaviour a
short-range property should show), and the periodic kernel predicts the top of a phonon spectrum
(MAE 92 cm⁻¹ on Matbench phonons, where the field that mattered was the inverse square root of the
mass). As a **sample**, a measured curve is a function on an axis, and M12 showed that a measured
pair distribution function can stand in for a structure (R² +0.303 where the typed descriptor
reaches +0.771 on the bulk modulus), that a curve as computed is too sharp to compare until it is
broadened to the resolution of the instrument, and that a model fitted on computed curves does not
predict measured ones. As a **bridge**, a spectrum sits between the structure and the property, and
the kernel CCA of `cmfqsar/kcca.py` is the tool that reads one against the other.

The observation the items below rest on is simple. A spectrum of broadened lines is a sum of
Gaussians (or Lorentzians) on one axis, which is a molecular field in one dimension. The overlap
kernel between two such spectra is therefore closed form (rule 3), its width is the resolution of
the instrument rather than a fitted parameter, and the co-field solver on a one-dimensional grid
gives a *co-spectrum*: the regions of the axis where intensity raises or lowers the property. That
is the interpretable object which partial least squares on spectra, the standard tool of
chemometrics, does not give in this form. What the role of the sample loses is equally clear: a
spectrum carries no frame, so the superposition and the three-dimensional co-field that are the
method's own play no part in it. Two lessons of earlier items apply to everything here. From EC5, a
new channel is judged by the correlation of its whole kernel with the structural kernel before any
accuracy is measured, not by the best of many columns. From M15, the cosine form of the kernel is
what divides the intensity scale (concentration, path length, sample mass) out of a measured curve.

* **SP1. A spectrum as a one-dimensional field: the kernel and the co-spectrum.** A reader for a
  stick spectrum (positions and intensities, as ORCA writes a vibrational spectrum and as
  pymatgen's diffraction calculator writes a powder pattern) and for a measured curve on its
  instrument grid, which is the reader of M12 with the axis generalised from r and Q to
  wavenumber, 2θ, binding energy or ppm. The kernel of two stick spectra with positions x_i, y_j
  and intensities a_i, b_j is Σ a_i b_j exp(−(x_i − y_j)² / 4σ²), the steric kernel in one
  dimension; a measured curve enters as the same sum over its grid points. The cosine form is the
  default, a sum over several widths follows MS4, and the co-spectrum comes from `cofields.py` on a
  one-dimensional grid and is drawn as a curve over the axis. The spectral kernel joins the
  structural kernel as one more block in the mixing of `cmfqsar/mixing.py` (`with_views`), so the
  same fit can carry a computed structure and a measured spectrum together. The item has two
  halves with two gates. *(a) Computed, no new data.* On the 1,265 crystals of Matbench phonons the
  computed powder diffraction pattern is the sample, against the periodic kernel (MAE 92 cm⁻¹) on
  the same folds. This is the question of M12 put in reciprocal space, where M6 says the untyped
  structure factor sits; the expected outcome is the one M12 found, that losing the types costs
  accuracy, and the measurement is worth making because the pattern is what an experiment
  measures. *(b) Measured.* A set with measured spectra and a measured property, fitted on measured
  curves only, as the second finding of M12 requires. No such set is in the repository. The search
  goes into `docs/public_3dqsar_datasets.md` as the earlier searches did, with three candidates to
  check first: the RRUFF collection (Raman, infrared and powder patterns of minerals, free for
  research use) paired with a mineral property from another source; the infrared spectra of the
  NIST Chemistry WebBook, whose terms of use for a bulk download have to be read; and the computed
  vibrational spectra of the QM9 molecules, which can serve only the computed half. *Gate:* the
  kernel correlation of the spectral block with the structural kernel is reported first. The item
  is a result (rule 4) when the structural kernel with the spectral block beats the structural
  kernel alone by more than the interval, or, where no atomic structure is available, when the
  spectrum alone reaches the composition descriptor on the same folds. Under rule 5 the script is
  `benchmarks/run_spectra.py`.
  **Half (a) built and measured 10 November 2026** (`cmfqsar/spectrum.py`,
  `benchmarks/run_spectra.py`, `benchmarks/results/spectra/`). The module holds the two forms
  of a spectrum, the kernel in closed form and on a grid, the kernel of several widths, the
  co-spectrum, and readers for two-column text, ORCA infrared spectra and calculated powder
  patterns. On the 1,265 crystals of Matbench phonons, with the settings chosen inside the five
  Matbench folds, the mean absolute error is 294.2 cm⁻¹ for the X-ray powder pattern and 278.3
  for the neutron pattern, against 324.0 for the mean of the training part, 97.6 for the
  composition (a Gaussian kernel on the fractions of the elements), 92.7 for the structural
  kernel and 287.6 for the pair distribution function of M12. A Gaussian kernel on top lowers
  the two patterns to 257.4 and 196.1, still +98.4 [+84.2, +113.1] above the composition.
  *The gate:* the kernel of the X-ray patterns correlates with the structural kernel with r
  +0.047 (+0.203 at most over the widths). Joined with the structural kernel the pattern gets a
  share of 0.00 and changes the error by +0.3 [-1.2, +1.7]; joined with the composition it
  changes the error by -0.6 [-2.5, +1.3]. Neither condition of the gate is met.
  *Why:* the frequency depends on which elements the crystal holds, and a pattern does not name
  them. For the crystals without hydrogen the pattern gives 247.9, the mean 273.8 and the
  composition 81.9, so hydrogen is not the whole reason.
  *Rule that follows:* before a spectrum is used as the sample for a property, the correlation
  of its kernel with the products of the centred targets is computed. It needs no fit: here it
  is +0.009 for the pattern, +0.140 for the composition and +0.181 for the structural kernel.
  *Fault found and repaired the same day:* `mixing.drop_one` gave a log Bayes factor of +53.9
  for a kernel with a share of 0.00. It took the best of five fixed ridges that end at 0.001,
  the best ridge is 2.1e-05, and a joined kernel of two has twice the scale, which acts as half
  the ridge. `drop_one` now takes each evidence at its best ridge, searched relative to the
  scale of the kernel (`mixing.best_ridge_evidence`), and gives -1.4. The Bayes factors of the
  mixing benchmark (E6) and of the graph view on the eight Sutherland sets (ND7) were computed
  again: they moved by 4.5 and by 2.7 at most, the Spearman correlation of E6 went from +0.121
  to +0.143, the mean factor of ND7 from +2.7 to +2.3, and no reading changed. The factor of
  ND7 on COMPAS-1D, computed again on 11 November 2026, went from +1845.3 to +1857.5. Nothing
  else in the result files of the benchmarks changed.
  *Side result:* the structural kernel is not separated from the composition on this task
  (-4.9 [-14.0, +3.5]).
  **Second measurement of half (a), 11 November 2026: a pair in which the spectrum holds the
  answer** (`benchmarks/run_spectra_ir.py`, `benchmarks/results/spectra_ir/`,
  `examples/spectra/benzoic_acids_ir.json` from stage `--ir` of the builder). The sample is the
  infrared stick spectrum of each of the 189 benzoic acids of SP2, from its ORCA frequency job.
  The target is the Hammett constant, a measured number that the calculation is not told. Ten
  repeats of ten folds, every setting chosen inside the folds; the numbers are for whole
  substituents held out.
  *Result:* the spectrum reaches q2 +0.809, against +0.629 for the atom-centred counts, +0.697
  for the five fields and +0.798 for the electrostatic field with quantum charges. It is
  +0.111 [+0.023, +0.244] above the five fields, not separated from the field with quantum
  charges (+0.010 [-0.063, +0.111]), and +0.067 [+0.015, +0.130] above a linear regression on
  the position of the carbonyl band (+0.742). The region of the carbonyl stretch alone gives
  +0.737 and the spectrum without it +0.661.
  *The gate is met on this pair:* joined with the five fields the q2 is +0.831,
  +0.134 [+0.056, +0.253] above the five fields alone; the spectrum alone is above the counts.
  Joined with the field with quantum charges the spectrum adds nothing
  (-0.007 [-0.071, +0.066]).
  *The rule of the first measurement held:* the correlation of the kernel with the products of
  the centred targets, before any fit, is +0.438 for the spectrum (+0.009 for the powder
  pattern), +0.432 for the field with quantum charges and +0.199 for the five fields.
  *The co-spectrum is read by region and out of fold:* no single grid point is above the
  scramble null, but what a region adds to the prediction of a held-out acid correlates with
  the constant at +0.82 (O-H stretch), +0.79 (C=O stretch), +0.67 (ring stretch), +0.55
  (C-O stretch and O-H bend), against +0.20 at most for constants in random order.
  *Limits:* the kernel reads the position of one line less exactly than a regression on the
  position (the C=O length from the spectrum: q2 +0.858 against +0.973); the spectrum is
  computed by a quantum program on its own optimised geometry, so its gain over the five
  fields is what a quantum calculation knows, and no measured spectrum is used.
  *The search for measured spectra, 11 November 2026* (`docs/public_3dqsar_datasets.md`, the
  survey of that date). One open set of measured infrared spectra with structures was found:
  Chemotion IR, 4,183 JCAMP-DX files with SMILES, CC BY-SA 4.0. The gas-phase spectra of NIST
  are copyrighted and cannot be copied. The Raman Open Database (CC0) and RRUFF hold measured
  spectra and powder patterns of minerals. No open set has measured spectra and a measured
  property of the same compounds. The survey suggests two tests before any property model: a
  measured spectrum against other measured spectra of the same compounds, and a measured
  spectrum against a computed library.
  *The first test on measured spectra, 11 November 2026*
  (`benchmarks/prepare_chemotion_ir.py`, `benchmarks/run_spectra_measured.py`,
  `benchmarks/results/spectra_measured/`). `spectrum.read_jcamp` reads JCAMP-DX files with
  their compressed forms, and `spectrum.absorbance` converts a transmittance. Chemotion IR is
  fetched into the cache and is not copied into the repository: 2,114 infrared spectra of
  1,925 compounds. 19 curves are copies of another curve of the same compound and 8 files are
  attached to two different compounds; these are left out. 138 compounds have spectra of two
  or more samples. A measured spectrum finds the other sample of its compound among 1,912
  compounds in 87.6 % of the queries (among the first ten: 95.4 %), with the kernel of the
  slopes of the spectra (`spectrum.slope`, closed form `spectrum.slope_overlap`) at a width of
  4 cm⁻¹, chosen on half of the compounds. The plain kernel finds 59.9 % (difference
  +27.9 points, 95 % interval +21.8 to +34.4), because a measured curve has a baseline. The
  region from 700 to 1800 cm⁻¹ alone gives 87.9 %. A wrong answer is a relative of the right
  compound (Tanimoto similarity 0.59 against 0.10 at random). This is the ceiling for a
  measured query against a computed library, which is the next test.
  *Open:* half (b), a set of measured spectra with a measured property, which has to be a pair
  in which the experiment shows what decides the property, and which the second measurement
  now justifies; a kernel that reads the position of a line as exactly as a regression does
  (a co-spectrum of the derivative, or the positions of assigned lines as descriptors); the
  scattering vector as the axis of a pattern in place of the angle of one wavelength.
* **SP2. A localised band position as a local target.** The analogue of LP2 for a vibrational
  band. The carbonyl stretch of the substituted benzoic acids of the Hammett series
  (`examples/hammett/`, `benchmarks/results/hammett/`, structures already in the repository) is
  computed with ORCA through a frequency run added to `cmfqsar/orca.py` (harmonic frequencies with
  the usual scaling factor; two to three minutes a molecule on the serial build, so the series
  costs a few hours). The sample is the environment of the carbonyl carbon: the local field of LP2
  with the width scanned, where the expectation is a best width near 1 Å as for the shift; the
  reference under rule 1 is the shell count of LP2; the interpretation is the local co-field of LP3
  around the carbonyl group. If a table of measured carbonyl bands for the series is found in the
  literature, the measured values replace the computed ones and the computed ones become a second
  column. *Gate:* the local field beats the count by more than the interval, and the local co-field
  reproduces the meta/para picture of the Hammett co-fields from the band alone, as LP3 did from
  the acidity. What this is not: a predictor of whole vibrational spectra, which needs the
  thousands of spectra and the calculated geometries the dedicated programs use.
  **Built and measured 9 and 10 November 2026.** One correction to the item as written: the
  Hammett set of `examples/hammett/` holds X-C6H5, not benzoic acids, so the acids were built --
  the 95 substituents meta and para to the carboxyl group, 189 acids,
  `examples/make_band_examples.py` and `examples/spectra/`. `cmfqsar/orca.py` gains the
  frequency run: `make_frequency_input` (optimisation and harmonic frequencies), parsers for the
  frequencies, the normal modes and the infrared intensities, `bond_stretch_mode` (the mode that
  moves the two atoms of a bond apart most inside a window, with the share of the mode that is
  this bond), `FREQUENCY_SCALE` by level,
  `run_band` and `band_positions` with the cache, the status file and the failure rule of the
  property runs, and three safeguards: `retry_band` moves a molecule that ended with an imaginary
  frequency along that mode and optimises it once more; `changed_bonds` compares every bond
  length with the covalent radii, and `run_band` reports a molecule whose optimisation broke or
  made a bond as a failure; and `run_band` continues an optimisation that stopped at ORCA's limit
  of cycles from its last geometry with a computed Hessian. The bond check comes from a fault of
  the first run: UFF left the SF5 group of two acids far from an octahedron (S-F from 1.25 to
  2.17 A), ORCA broke the group apart, and the data script now builds SF5 as a regular
  octahedron (`regular_sf5`). ORCA 6.1 at r2SCAN-3c, analytical Hessian, 14 to 100 minutes an acid
  with ten to twenty acids running at the same time, 8.7 hours for the series (not the few hours
  the item expected) and 0.9 GB of job files; the band written on the carbonyl carbon as
  `atom.dprop.co_stretch`. 13 acids ended on a saddle point, 11 took the second optimisation, 5
  keep one imaginary frequency of 8 to 17 cm⁻¹.
  `benchmarks/run_band.py` measures the local invariant kernel and the posed overlap at eight
  widths against the shell count, a linear regression on the Hammett constant and a linear
  regression on the C=O bond length, on the
  optimised geometries and on the start geometries, and reads the co-field at the ring positions
  at three widths with the noise error and a y-scramble null.
  34 tests (`tests/test_orca_frequencies.py` on a real ORCA output, `tests/test_band.py`).
  *Measured:* the bands span 1711 to 1737 cm⁻¹ (sd 4.5) and follow sigma
  (r +0.87; in cross-validation the linear regression on sigma gives q2 +0.740 with one
  equation for all acids and +0.781 with separate equations for meta and para).
  **The optimised geometries give a result that does not count.** There the field at 1 A reaches
  q2 +0.978, but a linear regression on the C=O bond length of those geometries reaches +0.973
  (Badger's rule), and the field is above it by +0.005 [+0.002, +0.009] only: the optimisation that
  gives the band also gives the length. On the start (force-field) geometries the narrow field is
  at q2 +0.191 to +0.326, far below the count (+0.616); at 7 and 10 A the invariant kernel
  reaches +0.742 and +0.746, above the count by +0.130 [+0.043, +0.209] and equal to
  the regression on the Hammett constant with one equation (+0.006 [-0.065, +0.077]).
  *Gate:* the first half is met narrowly and not robustly: the width is the best of eight, the
  posed overlap's interval begins at +0.002, and without the five acids that keep an imaginary
  frequency the invariant kernel's interval is [-0.005, +0.174] (a control that is not stored).
  The expectation of a best width near 1 A was wrong: the first atom of the substituent is 4.8 to
  6.4 A from the carbonyl carbon, and the envelope has to reach it. The second half is met in
  part: at 10 A the electrostatic co-field is positive at meta and para (+3.68 and +5.01 cm⁻¹
  per unit of field), the direction of the Hammett slope, and para is above meta by 4.3
  standard deviations of the noise, but the ratio is inside the y-scramble null (z +0.3); at
  3.2 A, the width LP3 used, the map cannot be read. One correction to the gate's wording: LP3
  read the ring picture from the shifts, with the indicator fields, and drew no co-field from the
  acidity. *Rule that follows:* a local target computed on its own optimised geometry is
  predicted from the start geometries, and the bond-length regression is one of its references.
  **The indicator fields of LP3 on this series, measured 10 November 2026** (part 7 of
  `run_band.py`, `indicator.json`). Start geometries, envelope width 10 A fixed beforehand, one
  Gaussian field for each of the 15 Sybyl types that occur in at least ten acids, the
  cross-validation repeated ten times with other folds, intervals by a paired bootstrap.
  *With whole acids held out:* the five fields q2 +0.741, the indicator fields alone +0.749, both
  together +0.776, the separate Hammett regressions +0.782. Both together are
  +0.036 [-0.047, +0.116] from the five fields and -0.005 [-0.090, +0.072] from the separate
  Hammett regressions: the regressions are reached and not passed. A field for every type in at
  least two acids (25 types) gives +0.784. The posed overlap does not gain (+0.718 against
  +0.707). The two kernels correlate with r +0.33 only, so the indicator fields are a different
  description that reaches the same q2.
  *The series holds each substituent twice, and this changes the reading of the item.* The meta
  and the para band of a substituent correlate with r +0.80, and a fold over acids usually keeps
  one of the two in the training set. With whole substituents held out (95 groups) the five
  fields fall to +0.676, both field sets to +0.705 and the count to +0.623. The Hammett
  regressions stay at +0.742 and +0.782, because sigma is a measured value of the substituent.
  There the five fields are below the separate Hammett regressions (-0.106 [-0.243, -0.011]) and
  both field sets are -0.076 [-0.229, +0.033] from them.
  *Correction to the gate.* The margin over the count quoted above (+0.130) was read on one set
  of folds, on which the count has its lowest q2 of ten repeats (+0.616; mean +0.650). Over the
  ten repeats the margin is +0.091 [+0.017, +0.162] with whole acids held out and
  +0.053 [-0.097, +0.168] with whole substituents held out. The first half of the gate is
  therefore met on folds over acids and not met on folds over substituents.
  *What the model stores:* the effects of one atom of a type at the place of the first atom of
  the substituent follow the mean observed shifts (r +0.85 over 22 pairs of a type and a place),
  as LP3 found for the shifts.
  *Second rule that follows:* a series that holds each substituent at more than one position is
  validated on folds that hold out whole substituents, and a result is repeated over several
  sets of folds before a margin of 0.1 in q2 is quoted.
  **Quantum charges in the electrostatic field, measured 10 November 2026** (part 8 of
  `run_band.py`, `charges.json`; `examples/spectra/benzoic_acids_xtb.sdf` from stage `--xtb` of
  the builder, 13 seconds). The question was whether a description that carries resonance and
  needs no optimisation passes the separate Hammett regressions for meta and para. The charge
  of every atom comes from one GFN2-xTB calculation on the start geometry. Gasteiger charges
  are the same on the carboxyl group of every acid (standard deviation at most 0.0001 e); the
  quantum charge of the carbonyl oxygen correlates with the band with r +0.875. The width (one
  of 10, 4.47, 2 and 1 A) and the ridge are chosen inside the folds, ten repeats, invariant
  local kernel.
  *Result: reached, not passed.* With whole acids held out the electrostatic field alone goes
  from q2 +0.562 (Gasteiger) to +0.824 (quantum), and the five fields with quantum charges and
  the two Fukui fields reach +0.837. Against the separate Hammett regressions (+0.782) these
  are +0.042 [-0.005, +0.093] and +0.056 [-0.006, +0.120]. With whole substituents held out
  they reach +0.799 and +0.823 (+0.017 [-0.038, +0.074] and +0.042 [-0.050, +0.115]). The five
  fields with Gasteiger charges, with the width chosen in the same way, give +0.718 and +0.640.
  *Two references that this part added.* A linear regression on the quantum charge of the
  carbonyl oxygen reaches +0.758 and +0.760, and a multiple linear regression on the quantum
  charges of the four atoms of the carboxyl group reaches +0.786 and +0.783. No field set is
  separated from the second one, so most of what the fields predict is in those four charges.
  *Resonance.* The band of the para acid minus the band of the meta acid of one substituent
  (94 substituents) is predicted with q2 +0.41 and +0.44 by the electrostatic field with
  quantum charges, +0.42 and +0.60 by the set with the Fukui fields, +0.42 by the separate
  Hammett regressions and -0.30 and +0.18 by the five fields with Gasteiger charges. These q2
  have no intervals.
  *What a choice by the result adds.* At a fixed width of 2 A with the ridge chosen by the q2
  the set with the Fukui fields is +0.080 [+0.025, +0.146] and +0.078 [+0.028, +0.131] above
  the separate Hammett regressions. Chosen inside the folds, the margin is +0.056 and +0.042
  and the intervals hold zero.
  *One substituent outside the range.* The five fields with quantum charges alone give +0.651
  and +0.361, with a standard deviation over the repeats of 0.238 and 0.324. The two acids of
  SF5 hold 73 % of the squared error on folds over substituents: the charge of the sulfur atom
  is +2.05 e, and the largest charge in all other acids is +1.40 e. Scored without them, after
  the result was known, the same predictions give +0.815 and +0.825.
  *Third and fourth rule that follow:* when the description holds a number that the target
  follows at one place, the width and the ridge are chosen inside the folds and the regression
  on that number is a reference; and a field from quantum charges needs a check that the
  charges of a new molecule are inside the range of the training set.
  *Also repaired:* a job of `cmfqsar/xtb.py` that was read again from its directory gave
  charges with 3 decimals where the first run gave 8, so a second build of a data file differed
  from the first.
  *Open:* a table of measured carbonyl bands for the series, which would make the computed
  column the second one; the check of the range of the charges before a prediction, which is
  described and not written; intervals for the q2 of the difference between the para and the
  meta acid; a field of the quantum electron density or of the quantum electrostatic potential
  in place of charges on the atoms, and charges of a second quantum method; the same
  run on the acidity set's acids, where the band and the pKa of one carbon would be two targets
  of one sample; and the band of another bond (the O-H stretch, the C-O stretch),
  which the same code gives for another window.
* **SP3. The spectrum as the bridge: which part of the field moves a band, and which structure
  fits a spectrum.** Two parts. *(a)* The kernel CCA of `cmfqsar/kcca.py` with the structural field
  kernel as one view and the spectral kernel of SP1 as the other. The first pairs of directions
  say which part of the field moves which region of the spectrum, read as a co-field on the
  structural side and a co-spectrum on the spectral side. On the series of SP2 the first structural
  direction should load on the neighbourhood of the carbonyl group and the first spectral direction
  on the carbonyl band. *(b)* A structure from a spectrum among candidates. For a measured curve, or
  a computed one broadened to the resolution of an instrument, the candidate structures (isomers,
  conformers, polymorphs) are ranked by the kernel between the curve and each candidate's computed
  spectrum at that resolution. This is the loop of M11 with a spectrum as the objective, and the
  broadening rule of M12 is what makes the comparison work. *Gate:* on the series of SP2, a
  spectrum computed at a second level of theory (or measured, where SP1(b) finds one) ranks its own
  molecule first among the series in most cases, where a composition descriptor cannot tell the
  isomers of the series apart at all.
  **Built and measured 11 November 2026** (`benchmarks/run_spectra_bridge.py`,
  `benchmarks/results/spectra_bridge/`). The second level is GFN2-xTB: `xtb.run_vibrations`
  (an optimisation with frequencies in one call) and stage `--xtb-ir` of the builder give
  `examples/spectra/benzoic_acids_ir_xtb.json` in less than a minute. Its carbonyl band is
  29 cm⁻¹ above the ORCA one and its O-H stretch 182 cm⁻¹ below.
  *Part (b), the gate.* The ORCA spectra are the library and a GFN2-xTB spectrum is the query.
  The width, a map of the axis and the centring are fitted on the acids of half of the
  substituents and used on the other half, ten times; the map is chosen inside the calibration
  acids. The query ranks its own acid first in 42.3 % of the cases (sd 3.2) and among the first
  three in 66.9 %; chance gives 0.5 %, the carbonyl band alone 2.7 %. *Among the whole series
  the gate is not met.* Among the candidates with the composition of the query (99 % of the
  acids share a formula with another acid) the spectrum is first in 70.6 %, against 45.0 % for
  the composition alone, and it puts the right isomer above the other in 74.9 %: *for the
  isomers, which the gate names, it is met.* Centring the spectra by the mean spectrum of each
  level is what matters (27.0 % without it). A map of the axis does not help, two factors are
  worse than none (36.0 %), and the width chosen is 50 to 100 cm⁻¹: the two levels agree on
  regions and not line by line. A measured-like curve (4 cm⁻¹ resolution, 2 % noise) gives
  37.8 % and 78.1 % among the isomers.
  *Part (a).* A kernel CCA of a structural kernel and the spectrum kernel, on held-out
  substituents against 100 shuffled pairings. With the five fields four pairs are above the
  shuffled pairing. Pair 1 (held-out correlation +0.822) is the Hammett constant (r -0.79 and
  -0.83 for the two variates) and is carried by the O-H and the C=O stretch. Pair 2 (+0.804) is
  para against meta (r +0.86) and is carried by the bending modes below 1550 cm⁻¹. No target
  was given. The expectation of the item holds on the spectral side with the O-H stretch as an
  equal partner of the carbonyl band. On the structural side it holds with quantum charges
  (the first pair is strongest at an envelope of 1 A, +0.893) and not with Gasteiger charges
  (+0.105 at 1 A, +0.822 at 10 A), which is the finding of SP2 again.
  *A second density functional as the second level, 11 November 2026.* Every acid was
  optimised again with ORCA at B97-3c from the geometry of the library (stage `--orca-ir`,
  4.6 hours with 16 jobs, none failed; `examples/spectra/benzoic_acids_ir_b97-3c.json`). Its
  lines are 5.0 cm⁻¹ from those of the library at the median, and its carbonyl band 4.8 cm⁻¹
  below. In the same protocol a B97-3c spectrum ranks its own acid first in 99.6 % of the
  cases (sd 0.5), and as a measured-like curve in 96.3 %; the carbonyl band alone gives 6.4 %.
  No map of the axis and no centring is needed (98.6 % without both), and the width chosen is
  10 to 20 cm⁻¹. *With a second density functional the gate is met among the whole series.*
  The 42 % was a limit of GFN2-xTB and not of the kernel. Control: GFN2-xTB started from the
  geometries of the library gives 43.3 %, so the start geometry is not the reason.
  *A measured query against a GFN2-xTB library, 11 November 2026*
  (`benchmarks/prepare_chemotion_xtb.py`, `benchmarks/run_spectra_computed.py`,
  `benchmarks/results/spectra_computed/`). The queries are the measured Chemotion IR spectra
  (see SP1: measured against measured gives 87.6 % among 1,912 compounds, the ceiling). The
  library is one GFN2-xTB spectrum for each of 1,645 compounds, from the SMILES alone: one
  conformer, one molecule in the gas phase (81 minutes, none failed). With the form of the
  kernel, the width, a factor on the wavenumbers, the region, the power, the centring and
  the division of the computed intensities by the wavenumber chosen on half of the compounds,
  the compound is first in 5.6 % of the queries (sd 0.6) and among the first ten in 24.5 %;
  chance gives 0.06 %. The right compound is in the best one per cent of the library for
  31 % of the queries (median rank 56 of 1,645). *The gate is not met for a measured query
  with a GFN2-xTB library*: it is a coarse filter. The width chosen is 64 cm⁻¹ (4 cm⁻¹
  between two measured samples). The region 700 to 1800 cm⁻¹ alone gives 2.8 %, against the
  expectation. Rigid and flexible compounds are found equally often, so the level of theory
  is the probable limit and not the conformer.
  *The two levels on the same small compounds, 12 November 2026*
  (`benchmarks/prepare_chemotion_dft.py`, `run_spectra_computed.py --subset`). The 231
  compounds of the library with at most 25 atoms were optimised again with ORCA at B97-3c
  from the geometry of xtb, so both levels have the same conformer: 13.5 hours with 14 jobs
  (164 hours of one core), 230 spectra; one diyne did not converge and was stopped by hand.
  With these 230 compounds as the candidates, the same 255 measured queries and the same
  20 splits, the compound is first in 32.3 % of the queries (sd 3.4) with the B97-3c library
  and in 11.3 % (sd 2.4) with the GFN2-xTB library: +21.2 points (95 % interval +16.5 to
  +26.2). Among the first ten: 71.9 % against 37.2 %; median rank 3 against 20. *The reading
  is confirmed: the level of theory is a large part of the limit. It is not the whole of it,
  and the gate is not met for a measured query with a B97-3c library either.* With B97-3c
  the widths from 4 to 32 cm⁻¹ give the same result, and the region 700 to 1800 cm⁻¹ alone is
  enough, as between two measured spectra. A compound without a hydrogen-bond donor is found
  first in 46 % of the cases and one with a donor in 29 % (GFN2-xTB: 18 % and 12 %), so the
  molecule alone in the gas phase is the next limit; the one conformer is not (45 % for
  3 to 5 rotatable bonds, 36 % for fewer).
  *Open:* a model of the hydrogen bonds for the compounds with a donor (a pair of molecules
  or a cluster); a density-functional library for larger compounds; a conformer search; a
  library larger than the set; the co-field of a structural direction in space.
  *The searches a spectroscopist would use, 16 November 2026* (`run_spectra_bridge.py --part
  reference`), while the thirtieth tutorial was written. Binned spectra and a peak-table search,
  with their settings chosen on the calibration acids as the kernel's are: with a B97-3c query the
  kernel finds 99.6 %, the peak tables 86.8 %, the binned spectra 77.0 %; with a GFN2-xTB query
  42.8 %, 8.2 % and 32.9 %. The kernel is ahead in all ten splits at both levels; its smallest
  lead is +9.9 points [+3.4, +16.7] over the binned spectra with GFN2-xTB. That lead was +19.3
  while the bins stopped at 100 cm⁻¹, the width the reference chose; with wider bins it chose
  200. In part (a) the carbonyl band itself (r +0.87) and the first principal component of the
  spectra alone (+0.75) already follow the Hammett constant, so pair 1 adds little; pair 2 (para
  against meta, +0.84) is what neither description shows alone (0.45 and 0.60).

* **SP4. Multi-way spectra as two- and three-dimensional fields.** A 1H–13C HSQC spectrum, an
  LC-MS or GC×GC map and an excitation-emission fluorescence matrix are peak lists in two
  dimensions, and a GC×GC-MS run is one in three. They are fields in the literal sense, and the
  standard tools (PARAFAC, multivariate curve resolution) need them as dense arrays and assume
  that the array factorises along its axes. The kernel of two peak lists is closed form over the
  peaks and costs nothing for the grid: Σ a_i b_j exp(−Δx² / 4σ_x² − Δy² / 4σ_y²), with one width
  per axis, as the height channels of the surface kernel (`SurfaceSpec` in `cmfqsar/invariant.py`)
  already separate one direction from the others. The reader of SP1 gains a second and a third
  axis, the co-field solver returns a map over the two axes (for an HSQC spectrum, a map over the
  cross-peaks, each of which is one CH pair, so the map reads directly as an assignment), the
  kernel Fisher discriminant of `cmfqsar/model.py` and the one-class scores of
  `cmfqsar/oneclass.py` give the classification and the authentication case, and the difference of
  co-fields of `cmfqsar/multitask.py` says which region separates two classes rather than one class
  from the rest. Replicate spectra of one sample enter as an ensemble. *Data:* a public metabolomics
  study with class labels and either NMR or LC-MS raw data (MetaboLights at EMBL-EBI holds such
  studies under open licences; the first candidates are the studies the metabolomics papers use as
  benchmarks), and for fluorescence the demonstration data of the drEEM toolbox, which is the
  reference PARAFAC data set; both to be checked and written up in
  `docs/public_3dqsar_datasets.md` before anything is fitted. *Reference under rule 1:* PLS
  discriminant analysis on the binned grid, which is what the metabolomics literature reports, on
  the same folds. *Gate:* the kernel correlation first; then the classifier on the peak-list kernel
  matches or beats the binned PLS-DA within the interval (rule 4) at a cost independent of the bin
  size, and the co-map names the cross-peaks the study's own paper names as its markers.
  **Built, and measured on fluorescence maps and on simulated peak lists, 12 November 2026**
  (`cmfqsar/spectrum2d.py`, `benchmarks/prepare_fluorescence.py`,
  `benchmarks/run_fluorescence.py`, `benchmarks/results/fluorescence/`). The module holds
  the closed-form kernel of two peak lists with one width for each axis, the broadening of a
  map with missing values, the mask for scattered light and the co-map. The survey found
  two sets of fluorescence maps that can be fetched (110 honeys in four botanical origins
  with six false honeys; 720 maps of 24 olive oils during ageing with a measured
  absorbance, CC BY 4.0) and no HSQC or LC-MS set with a class for every sample.
  *The kernel correlation, first:* the kernels of the broadened maps correlate at 0.96 to
  1.00 with the kernel of the map as measured, which predicts no gain on smooth maps.
  *Honey:* the kernel Fisher discriminant finds the class of 87.9 % of the honeys (sd 2.1)
  and PLS-DA on the map as measured of 87.0 %: +0.6 points [-0.7, +2.0]. A description of
  the real honeys alone puts a false honey behind a real one in 98 % of the pairs (six
  false honeys). *Olive oil, whole oils held out:* the absorbance at 268 nm is read with an
  error of 0.032 by kernel ridge, 22 % below PLS on the map as measured and within the
  interval of PLS with the same choices; the absorbance at 232 nm is not read by any model
  (at most 12 % below the mean); random folds make the two errors look 59 % and 35 %
  smaller; the mean of the three maps of a sample, the ensemble, lowers the error at 268 nm
  from 0.032 to 0.028. *Simulated peak lists* (two classes, 40 peaks, four of them
  stronger in one class): without jitter of the places all routes find 92 %; with a jitter
  of 1 the kernel of the peak lists finds 86.7 % and PLS-DA on bins with the bin size
  chosen inside the fit 80.4 % (+6.3 points [+3.9, +8.4]), and the kernel correlation of the
  two descriptions falls from 0.91 to 0.4. The model does not matter there, the
  description does. *The gate:* the correlation is reported and predicted both outcomes;
  the classifier matches PLS-DA on measured maps and beats it on simulated lists whose
  peaks move; the co-map is listed and not yet compared with the markers of the paper.
  *Open:* a measured set of peak lists with a class for every sample (a LC-MS study of
  MetaboLights is the next place to look); the markers of the honey paper against the
  co-map; a third axis; the difference of two co-maps.
* **SP5. Resolution mismatch and calibration transfer.** Two Gaussians of widths σ_1 and σ_2
  overlap in closed form with the combined width σ_1² + σ_2², so a spectrum from one instrument and
  a spectrum from another compare with each carrying its own width, and a model fitted on one
  instrument reads the other's spectra without transfer standards for the resolution part. This is
  the second finding of M12 used on purpose: a sharper curve is broadened to the coarser instrument
  by the kernel itself. The reader of SP1 takes a width per spectrum, or per instrument, and the
  co-spectrum is reported at the coarser width, which is the only one at which both instruments
  carry information. What the width does not absorb is a wavelength shift between instruments and a
  baseline; the shift is the alignment problem of part C in one dimension (a rigid shift and a
  stretch, fitted on the standards the chemometric methods use, or the one-dimensional
  autocorrelation kernel of SP1 when no standard is available), and the baseline is the background
  subtraction the periodic kernel already has. *Data:* the two public calibration-transfer sets
  every method in the literature is measured on, both near-infrared: the corn set (80 samples on
  three instruments, with moisture, oil, protein and starch) and the pharmaceutical tablet set of
  the 2002 shoot-out (655 tablets on two instruments, with the content of the active ingredient).
  Both are broad-band spectra, where the plan expects the field to add little to PLS on one
  instrument, so the comparison is not accuracy on one instrument but the loss when the model
  crosses to the other. *Reference under rule 1:* PLS fitted on instrument A and applied to
  instrument B with and without piecewise direct standardisation, the standard transfer method,
  on the same samples. *Gate:* the kernel with per-instrument widths and the shift fitted loses
  less on the crossing than PLS without standardisation by more than the interval, and comes within
  the interval of PLS with standardisation while using no transfer standards. If the loss on the
  crossing is a wavelength shift and not a resolution difference, which the corn set may show,
  the item reports that and its gate moves to a pair of instruments that differ in resolution
  (Raman at two gratings, or powder diffraction on two diffractometers, where RRUFF holds several
  spectra of one mineral).
  **Built and measured on the two sets 12 November 2026** (`spectrum.matched_widths`,
  `spectrum.fit_shift`, `spectrum.fit_width`, `benchmarks/prepare_calibration_transfer.py`,
  `benchmarks/run_calibration_transfer.py`, `benchmarks/results/calibration_transfer/`). Both
  sets are in the data archive of Eigenvector Research without a stated licence and are
  fetched into the cache; the tablet file holds 655 tablets. *The case that this entry
  foresaw is the one found: the instruments of both sets do not differ in resolution.* The
  fitted difference in resolution is zero for all four pairs, the shift is 0.1 to 0.8 nm on
  a grid of 2 nm, and 97 % of the squared difference between two corn instruments is one
  spectrum that is the same for all samples. A model read on another instrument without
  treatment has an error of 0.9 to 2.7 times the spread of the property (kernel ridge on the
  slopes; PLS alike). Centring each instrument on its own mean spectrum, which needs no
  standard, gives 0.49 to 0.52 for corn and 0.33 and 0.37 for the tablets; PDS with 8
  standards gives 0.45 to 0.56 and 0.31 and 0.34; a model fitted on the target itself 0.10
  to 0.43 and 0.24. *The gate:* the first half is met in all 26 cases (a crossing and a
  property), and says little. The second half is met for both tablet crossings and in 12 of
  the 24 corn cases (5 within the interval of PLS with PDS, 7 below, 12 above); on average
  the error without standards is 6 % and 1 % above PDS with 8 standards and about 10 % above
  PDS with 16. Centring has a cost of its own, because the test samples do not have exactly
  the mean of the samples of the fit: within the most precise corn instrument it raises the
  error from 0.10 to 0.22. PLS on the same rows equals kernel ridge within 2 to 4 %, so the
  gain is in the treatment of the spectra and not in the model, and neither the widths nor
  the shift had anything to repair. A limit of 15 PLS components was unfair to the reference
  on one instrument and was raised to 30. *The claim about resolution, on a simulated
  coarser target:* a broadening of 8 nm that is not handled gives an error of 1.4 times the
  spread; matched widths return the error to that of the instrument itself (0.31 for corn,
  0.24 for the tablets), and the difference is found from the two mean spectra without a
  standard in every split.
  *Open:* the gate on a pair of real instruments that differ in resolution; the cost of the
  centring against the number of test samples; the glass standards of the corn file.
  **A reference that corrects every spectrum by itself, added 15 November 2026,** while the eighteenth
  tutorial was written.
  The first step of a chemometric model is often a correction of every spectrum by itself: the
  standard normal variate (SNV), which takes off the mean of the spectrum and divides by its
  standard deviation along the axis, or the multiplicative scatter correction (MSC), which takes off
  an offset and a gain against a reference spectrum. Neither needs a standard.
  `run_calibration_transfer.py --scatter` (3 minutes) asks whether such a correction already repairs
  the crossing, on the 20 splits of the benchmark (the same seed, so the columns without a
  correction repeat the numbers above). It does not. With SNV or MSC the error stays between 1.0 and
  3.2 times the spread of the property, against 0.9 to 3.5 with no treatment. Centring each
  instrument is better than SNV by 1.4 to 1.9 for corn and by 1.1 to 1.4 for the tablets (PLS on the
  plain spectra and kernel ridge on the slopes; every interval is far from zero). The difference
  between two instruments is one spectrum with a shape along the axis, and an offset and a gain per
  spectrum cannot remove it. SNV before the centring adds nothing: +0.06 for corn (the interval
  excludes zero) and a difference not separated from zero for the tablets. Within one instrument SNV
  raises the error on corn by 0.09 to 0.10, so the level and the scale of a corn spectrum carry
  information about its properties. Against PDS with 8 standards the centring is +0.011 [-0.002,
  +0.024] (PLS) and +0.020 [+0.006, +0.034] (kernel ridge) for corn, and +0.047 and +0.025 for the
  tablets.
* **SP6. Mixtures and quantification.** Beer–Lambert linearity says that the spectrum of a mixture
  is the sum of the component spectra weighted by their concentrations, so the field of a mixture is
  the weighted sum of the component fields and the identity MS5 rests on applies exactly: the kernel
  of two mixtures is the concentration-weighted sum of the pairwise component kernels, which is
  `combine_members` of `cmfqsar/fields.py` with the concentrations as the weights. A concentration
  is then linear in the field, and the co-spectrum is the regression vector, read against the
  component spectra; band broadening with concentration, matrix effects and saturation enter through
  the nonlinear layer, with Shapley values in place of the co-spectrum under rule 2. One point of
  care: the cosine form divides the total amount out, so it serves fractions and compositions, and
  the raw kernel serves absolute amounts; the item reports both and says which the property asked
  for. Two halves. *(a) Computed, no new data.* Mixture spectra are synthesised from the computed
  spectra of the series of SP2 with known weights, with noise and a baseline added, and the model
  has to recover the weights; this tests the identity and the reader before any measured mixture is
  touched. *(b) Measured.* The tablet set of SP5 (the content of the active ingredient in a matrix
  of excipients) and, if found, a public mid-infrared or Raman set of ternary mixtures with known
  compositions. *Reference under rule 1:* PLS on the grid, the method quantification is done with
  in practice. *Gate:* in (a) the weights are recovered to within the noise; in (b) the model is
  within the interval of PLS on the linear case, which is the expected outcome and not a loss, and
  beats it by more than the interval where the calibration curve is nonlinear, which is the only
  place the item claims a gain. If no public set shows a nonlinear calibration, the item records that
  the method matches PLS and adds the co-spectrum, and stops.
  **Half (a) built and measured 11 November 2026** (`spectrum.mix`,
  `spectrum.mixture_kernel`, `benchmarks/run_mixtures.py`,
  `benchmarks/results/mixtures/`). The identity holds to rounding error. Mixtures of four
  components with a varying total amount, a baseline and noise were synthesised from the
  computed spectra of the benzoic acids and from the measured Chemotion IR spectra, 20 repeats.
  *The gate of (a) is met:* kernel ridge on the linear kernel finds the amounts with an error
  9 to 11 % above the floor (a least-squares fit with the known pure spectra) and equals PLS.
  *The point of care of this entry was half right.* The cosine form removes the total amount,
  but a fraction is then a ratio of two linear functions, and the error is 7 to 19 times the
  floor; the predicted amounts of the kernel that is not normalised, divided by their sum,
  give 1.07 to 1.10 times the floor. With a baseline that the mixtures to fit did not have,
  the plain rows fail (80 times the floor) and the slopes of the spectra hold (1.25 times).
  With stray light (a bent calibration curve) the models that learn from mixtures stay at
  0.0040 where the fit with the pure spectra is at 0.054, and the Gaussian layer adds nothing
  clear to the linear kernel, so the gain that this entry allows the nonlinear layer is not
  shown. The co-spectrum of the model for an amount is the net analyte signal of the
  component (cosine 0.99 for computed and 0.97 for measured components).
  *A first reading of half (b), 12 November 2026.* The tablets of SP5 are measured mixtures
  with a known amount of one component. Within one instrument kernel ridge on the linear
  kernel has an error 2 % below PLS on the same rows (4.04 and 4.10 against 4.13 and 4.20 mg,
  the interval over the splits below zero), which is the expected outcome of the linear
  case. A nonlinear calibration was not looked for.
  *Open:* the rest of half (b): a set of measured mixtures with every composition known; band shifts with the composition; a case in which every band of a component is
  saturated.

**Order.** ~~SP2 first~~ **done 10 November 2026**: the frequency run, the series of 189 acids,
and the finding that the field predicts the band from the structure as well as a linear
regression on the Hammett constant, and only at a width that reaches the substituent. The
indicator fields of LP3 were measured on the series the same day: they reach the separate
Hammett regressions on folds over acids and stay below them on folds over whole
substituents. ~~SP1(a)
next, since it needs no fetch~~ **done 10 November 2026**: the kernel, the co-spectrum
and the readers, and the finding that a calculated powder pattern predicts the phonon
frequency little better than the mean does; on 11 November 2026 the infrared spectra of the
acids of SP2 predicted the Hammett constant as well as the best structural description; SP1(b)
when a set is found; ~~SP3 after SP1, because it needs the spectral kernel of the one and the series
SP2 now holds~~ **done 11 November 2026**: a spectrum of a second level finds its acid among the
189 in 99.6 % of the cases when that level is a second density functional (42 % with
GFN2-xTB, 71 % among the isomers), and a kernel CCA finds the Hammett
constant and the position of the substituent as its first two pairs. The structural side of
SP3 and SP6 uses the start geometries of that series, for
the reason SP2 found: an optimised geometry carries the bond length that decides the band.
SP4 to SP6 after SP1, whose reader and
kernel they extend: SP6(a) can run as soon as SP2's spectra exist, SP5 needs only the two public
sets it names, and SP4 waits on the data search. Electronic spectra (absorption maxima, which
depend on conjugation) are not among these items: the classical fields do not carry them, the
state fields of EC1 are the input they would need, and the kernel-correlation test of EC5 on a
series of absorption maxima is the check to run before an item is written for them.

### Protein physics: the extensions a variant of one protein asks for (11 November 2026)

*Drafted 11 November 2026.* The method already meets a protein as the **receptor**:
`cmfqsar/protein.py` reads a binding site, `cmfqsar/complementarity.py` builds its fields with the
same parameterisation as a ligand's and scores a molecule, a co-field and a pose against them, and
`cmfqsar/md.py` and `cmfqsar/trajectory.py` turn a simulation of a ligand in its pocket into a
conformational ensemble. What the program has never done is take **the protein itself as the
sample**. This section asks where that is well posed.

The answer follows from the method's one requirement, a shared frame. Proteins of different folds
have none, and the invariant kernels of M6 and M10 give up exactly the localisation that makes a
co-field readable, so a model of arbitrary proteins is not what the method is for; sequence models
and structure predictors are the strong references there and a field kernel has no reason to beat
them. **Variants of one protein are the opposite case.** Every point mutant keeps the backbone of
the wild type, so the superposition problem does not arise, and the backbone of a residue gives a
frame by rule -- the origin at the alpha carbon, one axis along the bond to the nitrogen, the plane
through the carbonyl carbon -- in which a change at one position is comparable with a change at
another. That frame is what lets one model cover every site of a protein, and it makes the
co-field a map around a generic residue: where added bulk, charge or a hydrogen bond raises or
lowers the stability.

Two lessons of earlier items apply before any of this is measured. From LP2, a difference field
removes what the two samples share, and when what they share is what tells them apart the
description collapses; the diagnostic that found it -- the mean kernel between difference-field
samples -- is the first thing to compute here. From EC5, a new channel is judged by the
correlation of its whole kernel with the target before any accuracy is measured.

* **PP1. A point mutant as a difference field in the frame of its residue.** The sample is the side
  chain of the mutant minus the side chain of the wild type, both in the backbone frame of the
  mutated residue, which is the signed field of `cmfqsar/localenv.py` applied to a protein. The
  target is the change of folding free energy. The reference is the substitution alone: the change
  of residue volume, of hydropathy and of formal charge, and the one-hot codes of the two
  residues, which know nothing about where the position is. Gate: beats that reference by more
  than the interval of rule 4, with whole positions held out and then whole domains.
  **Done 11 November 2026, and the gate fails, with the reason named: what the description adds
  over the substitution is how buried the site is, and one count of the atoms around it gives
  the same.** `cmfqsar/mutants.py`: `Mutation` and
  `substitution_features` are the labels and the reference columns; `prepare_wild_type` and
  `build_mutant` build a variant with PDBFixer and relax it with Amber ff14SB through OpenMM;
  `protein_from_pdb` turns a protein with explicit hydrogens into a chemically sound RDKit
  molecule, which needs two repairs a PDB file cannot give (the ring double bond of a histidine
  put on the unprotonated nitrogen, and formal charges set from the valence); `backbone_frame`,
  `in_residue_frame`, `side_chain_field`, `site_context` and `site_difference` are the frame and
  the three fields; `frame_shift` and `side_chain_geometry` are the checks that a build kept the
  fold and placed the side chain properly. 26 tests.

  **The data** are the mega-scale set of Tsuboyama et al. (Nature 620, 434-444, 2023), CC BY 4.0,
  prepared by `examples/make_mutant_examples.py` with the origin, the licence and every filter in
  `examples/mutants/README.md`: four small natural domains of different fold clusters, 1356, 1353,
  1236 and 1301 single substitutions measured in them, and `ddG_ML` in kcal/mol as the target. The
  structures are built, not stored, at about twenty seconds each.

  **The measurement** (`benchmarks/run_mutants.py`, `benchmarks/results/mutants/`) uses 657
  substitutions at 174 positions of the four domains, four of the substitutions measured at each
  position, drawn with a fixed seed because the cost of a kernel grows with the square of the
  sample count and the cost of a fit with its cube. Three ways of holding out, ten folds each
  except the last, three repeats, with the kernel and the ridge chosen on three inner folds of the
  same kind inside every training part. The standard deviation of the target is 1.23 kcal/mol.

  | Description | positions held out | segments held out | domains held out |
  |---|---|---|---|
  | the mean of the training part | -0.010 | -0.015 | -0.026 |
  | volume, hydropathy and charge of the substitution | +0.181 | +0.174 | +0.158 |
  | those three columns and the one-hot codes | +0.127 | +0.133 | +0.086 |
  | atom counts in shells about the site, with the codes | +0.049 | +0.027 | -0.191 |
  | **how many atoms surround the site, with the three columns** | **+0.300** | **+0.262** | +0.156 |
  | the surroundings of the site, without the replaced side chain | +0.190 | +0.148 | +0.051 |
  | the new side chain alone | +0.065 | +0.069 | +0.055 |
  | the difference field | +0.156 | +0.148 | +0.139 |
  | the difference field and the surroundings, joined | +0.311 | +0.291 | +0.141 |

  **What the item asked, answered.** The difference field *equals* the three-column reference and
  never passes it: -0.025 [-0.072, +0.025] with positions held out, -0.027 [-0.062, +0.006] with
  segments, -0.019 [-0.071, +0.036] with domains, three intervals that all contain zero. Joined
  with the field of the surroundings it appears to pass that reference (+0.130 [+0.035, +0.237]
  and +0.116 [+0.044, +0.198]), and the surroundings are what carry it (+0.143 [+0.088, +0.199]
  over the difference field alone). **A second reference, added for exactly that question, takes
  the margin away.** How buried the site is -- the number of atoms inside each envelope and the
  sum of the envelope factors, which is a soft count, together with the same three substitution
  columns -- reaches +0.300 and +0.262 on its own, and the joined field description beats it by
  +0.011 [-0.086, +0.111] with positions held out, +0.028 [-0.051, +0.114] with segments and
  -0.015 [-0.113, +0.057] with domains: three intervals that again contain zero. The burial
  columns are themselves worth +0.119 [+0.035, +0.199] over the three substitution columns, which
  is the whole of the field description's apparent margin. **So the gate fails. What a field of the
  surroundings adds over the substitution is burial, which a biochemist measures with one number,
  and the field is worth that number and no more.** The field of the surroundings on its own is in
  fact *worse* than the burial columns (-0.110 [-0.241, +0.017]).

  **The same measurement on the other draw of the substitutions** (four of each position enter it,
  and which four is a choice; `--seed 1`, in `mutants_seed1.json` and the last table of the
  report) says the same thing and makes it plainer: burial +0.327 against the joined field
  description's +0.293 with positions held out, +0.292 against +0.297 with segments. Which of the
  two is ahead depends on the draw, which is what two descriptions of equal worth look like.

  Two smaller answers stand. The signed difference is the right sample: the new side chain on its
  own is worse by -0.079 [-0.133, -0.022], so what matters is the change and not what replaced it.
  And across whole domains nothing beats the three substitution columns at all -- the joined
  description gives -0.017 [-0.189, +0.190] and burial -0.002 [-0.179, +0.141] -- but with four
  domains those intervals are too wide to call anything, which is what PP2 exists for.

  **Two diagnostics worth more than the numbers.** First, this is *not* the collapse of LP2: the
  same substitution made at another position gives a difference-field kernel of +0.329 over 637
  such pairs, so the description does tell positions apart. What it adds beyond the identity of the
  two residues is real variation in where the side chain ended up, and that variation does not
  track the target -- the correlation of the whole kernel with it is +0.103, against +0.032 for the
  surroundings and +0.034 for the new side chain. Second, **holding out a position does not hold
  out its surroundings**, because the contexts of neighbouring residues share most of their atoms;
  the `segment` protocol, which holds out nine consecutive residues at a time, was added for that
  reason and shows the leak is not the explanation (+0.291 against +0.311).

  **One trap in the build.** The Amber hydrogens bound to nitrogen and oxygen carry no repulsion
  radius, so a hydrogen and an acceptor of opposite charge attract each other with nothing to stop
  them: the pair falls together and the energy runs away towards minus infinity. A rule that keeps
  the lowest-energy rotamer keeps exactly that, and four structures of 1356 came out with two
  atoms at a distance of zero and energies of -10^5 kJ/mol. `closest_approach` and
  `MIN_SEPARATION` are the check; the field step had rejected all four anyway, because such a
  structure does not read back as a molecule, so nothing corrupt entered a measurement, but a
  check that happens to catch a fault is not a check.

  **Not done:** no panel in the application (the module is a library and a benchmark); only 657 of
  the 5246 substitutions the four tables hold, because one structure costs twenty seconds and this
  machine builds about ten a minute whatever way the work is split; no co-field (PP5); and the
  shell and backbone choices of the build were fixed by inspecting a handful of hard cases rather
  than measured against the target.

  **A reference that PP1 left out, added 15 November 2026,** while the twenty-fifth tutorial was
  written. The burial reference of PP1 is a linear regression, and the field models are not
  linear. `run_mutants.py --sites` asks the question again on every one of the 280 positions that
  the repository holds (four substitutions of each, two draws, wild-type structures only, the
  three substitution columns in place of the difference field, Gaussian kernels on standardised
  columns with a width fixed in advance). A Gaussian kernel on one count of atoms and the three
  columns reaches q2 +0.458 on both draws with positions held out, against +0.346 and +0.348 for
  the linear regression and +0.383 and +0.385 for the columns joined with the field of the
  surroundings. The count is ahead of the joined field by +0.075 (+0.013 to +0.139) and +0.073
  (+0.014 to +0.134), and with segments and with domains held out all six intervals exclude zero.
  The field of the surroundings alone reaches +0.189 and +0.218. So "a field of the surroundings
  is worth a count" holds against a linear count only. Not tested: whether the cosine
  normalisation of the kernel, which divides out the size of a field and so the count, is the
  reason. PP3 has to test it.
* **PP2. Does it carry to a protein the model has not seen?** PP1 leaves exactly one question open,
  and it is the one a user has: the joined description beats the reference inside a protein and
  four domains cannot resolve whether it does so for a new one. The item is the same measurement
  on twenty or more domains of the same collection, which costs structures and nothing else, with
  the domain held out as the only protocol that matters and the interval of rule 4 as the verdict.
  Twenty domains at four substitutions per position is about a day of building on this machine, and
  the sample set it gives resolves a difference of about 0.05 in q2. Nothing new has to be written:
  `--domains` already takes the list.

  **Done 19 November 2026; the surroundings carry, the field does not beat a count.** Twenty
  domains chosen by the rules of PP1 (`NEW_DOMAINS` in `examples/make_mutant_examples.py`),
  24 in all, 1,597 positions, 6,386 substitutions on each of two draws, whole domains held out
  in eight folds (`benchmarks/run_new_proteins.py`). Every site description beats the three
  substitution columns (q2 +0.217, +0.207) by +0.20 to +0.27, every interval far from zero.
  The field of the surroundings (+0.427, +0.422) equals one count (+0.421, +0.413); the
  accessible area (+0.490, +0.471) beats the count by +0.070 and +0.058, both intervals
  excluding zero. The energy terms of PP4 add to the area, +0.034 and +0.048 with both
  intervals excluding zero, which four domains could not resolve; the area with the energy is
  best (+0.524, +0.519; median correlation inside a held-out protein 0.75 and 0.77). Building
  took about six hours on twelve processes, not a day. PP5 may start: a description now
  predicts out of its own protein. PP6 may start on the same ground, with the reading that the
  field gains nothing a count and the area do not give.
* **PP3. Can a field of the site beat a count of its neighbours?** This is the question PP1 ends
  on, and it decides the rest of this section. PP1 measured the surroundings with the envelope of
  LP2 and a cosine kernel, and that description is worth exactly what the number of atoms inside
  the envelope is worth. The item tries the descriptions that a count cannot imitate: the typed
  fields separately rather than summed (a count does not know an acceptor from a carbon), the
  anisotropy of the surroundings in the residue frame (a count has no direction), and the field at
  anchored points of the frame as EC3 builds them. The references are the burial columns of PP1 and
  the solvent-accessible area, which is the quantity a biochemist would reach for and which this
  item has to add, and the Gaussian kernel on one count of atoms that the note at the end of PP1
  gives, which is ahead of the field of PP1. The held-out unit is the segment or the domain, never the position, for the
  reason PP1 found. Gate: beats both references by more than the interval of rule 4. If it fails,
  this section ends here, and the honest summary is that a field model of a protein's own stability
  is worth a count and a substitution table.

  **Done 18 November 2026, gate not passed.** `benchmarks/run_site_fields.py`, the same 280
  positions and two draws of 1,120 substitutions as PP1, every description joined with the three
  substitution columns, every choice made in inner folds, three repeats. With segments held out
  the count reaches q2 +0.450 and +0.451, the burial columns +0.464 and +0.478, the
  solvent-accessible area +0.522 and +0.517. The anisotropy (+0.469, +0.473) is level with the
  count and the burial columns, with every interval containing zero; the typed fields (+0.416,
  +0.413) and the anchored points (+0.443, +0.416) are behind. With domains held out the order is
  the same. Every candidate is behind the area, and all 30 intervals exclude zero. The area is
  ahead of the count by +0.061 to +0.072 under every hold-out, with every interval excluding zero.
  The cosine normalisation is not the reason: the raw typed kernel equals the cosine one except
  with domains held out (+0.008 and +0.049). So the summary is slightly worse than the
  one written above: a field model of a protein's own stability is worth less than the
  accessible area and a substitution table. PP2, PP5 and PP6 depend on a pass and stay closed;
  PP4 does not, since a force-field energy is not a field.
* **PP4. The strain the mutation leaves.** A mutant built by minimisation carries an energy, and
  the difference of that energy from the wild type is a physical quantity the field never sees.
  The item joins it to the kernel as one more block in `cmfqsar/mixing.py` and asks what it adds,
  which is the honest way to ask whether a field model competes with a force field or completes
  it. The energy is already stored on every structure `build_mutant` writes, so the item costs a
  fit and no new data.

  **Done 18 November 2026.** The last sentence above was wrong: the wild type was completed
  but never minimised, so it had no energy to compare with. `relax_wild_type` relaxes it at
  each of the 174 positions with built mutants exactly as a mutant there is relaxed (relaxation
  lowers its energy by 183 kJ/mol at the median site), and `energy_terms` splits every energy
  into the residue, its surroundings and their interaction (`benchmarks/run_strain.py`, about
  20 minutes). On 657 substitutions, two draws, every description joined with the three
  substitution columns, with segments held out: the energy terms alone reach q2 +0.305 and
  +0.278, below one count (+0.428, +0.426). Joined with the count they reach +0.516 and +0.488,
  a gain of +0.06 to +0.12 under every hold-out with every interval excluding zero; joined with
  the field of the surroundings they gain +0.05 to +0.12 with segments or domains held out.
  Joined with the accessible area (+0.479, +0.493) they gain +0.007 to +0.055, and only one
  interval of six excludes zero. The count with the energy is level with the area. So a
  force-field energy completes a field model or a count, and carries about what the accessible
  area carries; next to the area it adds nothing the interval resolves. The plain difference of
  the total energies (+0.201, +0.208) is mostly a label of the substitution, as expected.
* **PP5. The co-field around a generic residue.** PP1 builds the frame in which every position of
  every domain is one sample, so the co-field solver gives a map of what a site wants: where
  volume helps, where a charge hurts, where a donor is worth having. The item is the readout, the
  figure and the check that the map is not an artefact of the alignment, by the protocol of F2. It
  waits on PP2 or PP3, because a co-field of a description that does not predict out of its own
  protein is a picture of noise.

  **Done 19 November 2026.** `benchmarks/run_site_cofield.py`, the field of the surroundings
  joined with the three columns, fitted on draw 0 of PP2 (6,386 substitutions, 1,597
  positions, 24 domains; q2 +0.424 with domains held out). The steric co-field is real: two
  disjoint halves of the domains give the same map (median r +0.84 over twenty splits, the
  same sign at 97 % of the points the F2 mask keeps), while the same halves after the
  surroundings are shuffled among the positions of a domain give r +0.04 and 51 % (the check
  that the map is not an artefact of the alignment). It is negative in front of the alpha
  carbon along the beta carbon and positive just behind it: burial with a direction. The other
  four fields agree between halves only at r +0.13 to +0.29. Of three pairs of substitution
  classes, the charge pair has the sign physics expects in 16 of 20 half-models; the donor pair
  has the opposite sign in 20 of 20, because the acceptor field around a site is mostly
  backbone oxygens and measures burial. The figure is `docs/figures/site_cofield.png`.
* **PP6. Binding, not folding.** The same frame and the same difference field apply to a mutation
  at an interface, where the target is the change of binding free energy and the environment is the
  partner protein rather than the protein's own core. SKEMPI is the public collection. The item is
  worth starting only if PP2 passes, because a binding set is smaller and noisier than the folding
  set of PP1 and would not resolve what the folding set could not.

  **Done 19 November 2026, gate not passed.** `benchmarks/run_binding.py` on SKEMPI 2.0 (a
  CC BY 4.0 copy in Zenodo record 23716666, since the SKEMPI site did not answer), every
  single substitution with two numeric affinities, the deposited complexes from the PDB
  completed by `prepare_complex`: 3,992 substitutions at 2,793 positions of 308 complexes
  (eight complexes could not be completed). Every description is taken from the wild-type
  complex. With whole complexes held out, the buried area (the area of the residue in the
  complex and the area binding buries) reaches q2 +0.198, two counts (all atoms around the
  site, partner atoms) +0.169, one count +0.108, the field of the whole complex +0.095, the
  field of the partner joined with the two counts +0.200, and the buried area with the field
  of the partner +0.225. With whole families held out the same order holds at lower values
  (+0.102, +0.125, +0.068, -0.007, +0.131, +0.133). The partner is what carries: two counts
  beat one by +0.06 and the buried area beats the accessible area by +0.10 and +0.06, all
  intervals excluding zero. The field of the partner is level with the counts and with the
  buried area (+0.002 to +0.031, every interval containing zero), and adds +0.027 and +0.031
  to the buried area with intervals that just contain zero. The field of the whole complex
  falls behind one count with families held out (-0.074, interval excluding zero). Fetching
  the 323 PDB entries took about 40 minutes, preparing the complexes 8, the measurement 78.

**Order.** PP1 first and it is done: the data, the builder, the three fields and the measurement,
with the finding that the change on its own is worth no more than the change of residue volume,
hydropathy and charge, that the surroundings of the site are what add to it, and that a count of
the atoms around the site is worth the same as the field of them. PP3 next, because PP1 leaves one
question that decides whether anything else here is worth doing: can *any* field description of a
site beat burial, measured as PP1 measures it? PP4 with it, since its input is already stored and
a force-field energy is not a count. PP2 after those two and only if one of them passes, because
twenty domains of structures is a day of building and there is no point spending it on a
description that a count already matches. PP5 after whichever of them predicts out of its own
protein. PP6 last and only on a pass; it was done on 19 November 2026 and did not pass its
gate. Folding itself,
large conformational change and allostery are not among these items and should not be: they have
no shared frame, and the method's own strength, a readable map in a fixed frame, is exactly what
they take away.

### Polymers: a repeat unit as the sample (18 November 2026)

A polymer data set gives a repeat unit and a property of a long chain. The program had the
periodic chain of item M1 and nothing that turned a repeat unit into atoms.

* **PL1. Oligomers from repeat units, and a measured property.** **Done 18 November 2026.**
  `cmfqsar/polymer.py`: a repeat unit with two attachment points becomes a capped oligomer (three
  units by default), every atom labelled with its unit; stereocentres the unit leaves open are
  fixed once and copied (isotactic) or left open; the most extended of four ETKDG conformations
  from random coordinates; MMFF94 with the end-to-end distance held fixed, because a free
  optimisation in vacuum halved the length of a polythiophene trimer. `autocorrelation_rows`
  gives the field autocorrelation of the pairs that start in one chosen set of atoms (the middle
  unit), sparse, equal to the library's to 1e-15 with every atom in the set. The command
  `cmf polymers` writes an SD file for `cmf build`. Measured on the PolyMetriX glass transition
  temperatures (7,316 homopolymers, CC BY 4.0) against the published model, gradient boosting on
  the 100 PolyMetriX descriptors, rerun on the same folds (33.0 K on random folds; the paper
  33.5 K). The field plus eight counts equals it (+0.009 [+0.004, +0.014] on random folds,
  +0.001 [-0.021, +0.035] with classes held out); the field alone is 0.06 to 0.07 behind; with
  the counts the 3D distances equal the bond graph (+0.001); the middle unit equals the whole
  trimer; ECFP4 in a Tanimoto kernel is best (+0.903 and +0.779). Details in the manual,
  *Polymers: a repeat unit built as an oligomer*.

Open after PL1:

* **PL2. A second polymer property where geometry could matter.** Tg is a property of the whole
  repeat unit, as logP and the boiling point are, and the graph carries it. Fractional free volume
  and density of the Open Polymer Prediction set (computed by molecular dynamics, about 7,000
  labels) and gas permeabilities depend on how chains pack, which is closer to what a field
  describes. Gate: the field plus counts above the bond-count kernel plus counts by more than the
  interval. **Done 18 November 2026; the gate is met on gas permeability with groups held out
  and not on density.** The Open Polymer Prediction data need a Kaggle sign-in and the acceptance
  of its rules, so two open sets stand in (`benchmarks/prepare_polymer_packing.py`,
  `run_polymer_packing.py`): the density of 1,077 polymers from RadonPy PI1070 (molecular
  dynamics, BSD 3-Clause, 20 classes) and the measured permeability to CH4, CO2, H2, N2 and O2
  of 742 polymers (torch-molecule, MIT; 31 ladder polymers refused by the builder). Five random
  folds and five folds of whole groups (classes; ECFP4 Butina clusters for permeability), ten
  repeats each. Central unit plus counts minus bond-count kernel plus counts: on permeability
  +0.059 to +0.084 with groups held out, every interval above zero; on random folds +0.039 to
  +0.043 for CH4, N2 and O2, and +0.031 [-0.004, +0.068] for CO2 and +0.012 [-0.010, +0.034]
  for H2. On density -0.009 [-0.030, +0.009] and +0.043 [-0.023, +0.134]. The whole trimer
  plus counts is a little better (+0.08 to +0.12 with groups held out). ECFP4 is the best
  permeability model, 0.03 to 0.10 ahead. The field widths settle at 0.005 A (0.0025 and
  0.001 A were offered and lose). Details in the manual, *Density and gas permeability:
  properties set by how chains pack*.
* **PL5. What the field sees in a permeable polymer.** PL2 shows that the 3D distances add to
  the graph on permeability, not what they carry. Candidates with one number each: the
  end-to-end distance and the radius of gyration of the extended trimer per unit mass (chain
  stiffness), and the bulk of the side groups. Test each as a fourth kernel beside the counts,
  as the count references of the other items were tested, before reading the co-pattern.
  **Done 18 November 2026; one graph number accounts for the margin**
  (`benchmarks/run_polymer_permeability.py`). Five candidates were added as columns of the
  counts: span and radius of gyration per mass, side-chain fraction, largest side group and van
  der Waals volume per mass. With the side-chain fraction or the largest side group, the margin
  of central unit plus counts over the reference falls to -0.015 to +0.007 on random folds and
  -0.086 to -0.007 with clusters held out, on every gas. With all five the reference is ahead
  on N2 and O2 with clusters held out, within 0.02 of ECFP4 on three gases. The field cut to distances below
  3 Å keeps the whole margin (+0.025 to +0.042 random, +0.058 to +0.098 clusters); the full
  field adds -0.015 to +0.017 to it, and the part from 3 Å on is no better than the reference.
  The margin comes from near neighbours typed by exact distance, not from packing, so the
  co-pattern was not read. Details in the manual, *What the field sees in a permeable
  polymer*.
* **PL6. Ladder polymers.** A repeat unit with four attachment points (the polymers of intrinsic
  microporosity) needs a builder that joins two strands; PL2 had to leave out 31 of them, the
  most permeable class. **Done 19 November 2026; the gate is not met**
  (`benchmarks/run_polymer_ladders.py`). `cmfqsar.polymer` reads four attachment points as two
  ends (map numbers 1-2 and 3-4, or the closest pairs in the bond graph), joins two bonds per
  junction, and optimises a ladder without the end-to-end restraint. 27 of the 31 ladders are
  kept; all build without geometry faults. The source has two faults that PL2 missed: 99 rows
  with a benzene ring written as a cyclohexadiene and 12 with =CH2 for a carbonyl oxygen,
  repaired in a table of PL6's own (`permeability_pl6.csv`); on the repaired linear polymers the
  PL2 numbers move little (random-fold q2 by -0.008 to +0.017). Gate: trained on the linear
  polymers, central unit + counts against bond-count kernel + counts on the ladders. Its RMSE is
  larger by +0.26 to +0.60 log units (interval above zero for four gases). Every model predicts
  the ladders 0.8 to 1.8 log units too low and none ranks them; with other ladders in training
  the error halves (0.5 to 0.9). Details in the manual, *Ladder polymers*.
* **PL3. The periodic chain against the trimer.** Item M1 computes the field of a chain per
  repeat length, but needs a cell with the right repeat distance. A builder that takes it from
  the extended trimer would make the comparison possible. **Done 19 November 2026; the gate is
  not met** (`benchmarks/run_polymer_chain.py`). The extended trimer gives no repeat: its units
  have different conformations, and even the copy that the junction screw makes misses the
  next unit by 4.1 A (median). `cmfqsar.polymer.chain_screw` builds the chain as copies of the middle unit
  related by the screw that carries the junction before it onto the junction after it;
  `chain_autocorrelation_rows` gives its field, and `periodic_chain` M1's cell when the screw is
  a translation (one polymer of 1,725). 705 chains (41 %) meet themselves and are left out.
  On the other 1,020, chain + counts minus central unit + counts is -0.018 to -0.089 on random
  folds (every interval below zero) and -0.020 to -0.116 with groups held out, on the density
  and all five gases. The chain cut to its nearest copies is close to the trimer (-0.058 to
  +0.022); the far copies cost 0.045 to 0.094. Details in the manual, *The periodic chain
  against the trimer*.
* **PL4. Copolymers.** A random copolymer as the weighted mean of its repeat units' fields
  (the packed ensembles of item MS5), against a weighted mean of descriptors. **Done 19 November
  2026; the gate is met on the electron affinity only, and only just**
  (`benchmarks/prepare_copolymers.py`, `benchmarks/run_copolymers.py`). The data are 1,575
  copolymers of the VIPEA set (computed xTB electron affinity and ionization potential; 9
  diboronic acids, 25 of 680 dibromides drawn with a fixed seed; alternating, random and block).
  No open measured set of useful size was found. `cmfqsar.polymer.environment_weights` counts the
  local environments (a unit and its two neighbours) over the source's octamers;
  `build_sequence` builds one trimer for each, and the copolymer's row is the weighted mean of
  their middle-unit rows (MS5's mean map). The evidence chose ridges of 1e-4 to 1e-3 in some
  blocks, and two references then failed on held-out dibromides (q2 -0.33 and -0.45). A second
  selection with ridges of at least 0.1 is reported next to the first. Gate, sequence ensemble +
  counts minus counts + architecture, dibromides held out: +0.096 [+0.001, +0.222] (electron
  affinity), -0.027 [-0.105, +0.037] (ionization potential). The ensemble is best on random
  folds (q2 0.983 and 0.984) and predicts the differences between architectures (r 0.44 and
  0.75), but on new dibromides it does not beat the mean of the homopolymer units. Details in
  the manual, *Copolymers: a sequence as an ensemble of local environments*.

## I. Medicinal chemistry: the approaches the co-field makes cheap (months 6 to 12)

*Drafted 26 October 2026. Parts A to G build the model and part H leaves medicinal chemistry for
other fields; this part stays inside medicinal chemistry and asks a different question: which task
of lead optimisation does a finished CMF model already answer, and at what price. It is placed last
because it was written last, and not because it comes last. MC1 to MC4 can be done as soon as the
data they name are in hand.*

One identity organises the section. A model linear in the field predicts an activity as the overlap
of the co-field with the molecular field, and a molecular field is a sum over atoms. Two analogues
that share a core in one pose therefore differ in predicted activity by the overlap of the co-field
with the field difference of their two substituents alone:

`y(A) − y(B) = ⟨C, X_A − X_B⟩`, where `C = Σ_j a_j X_j` is the co-field and `X_A`, `X_B` are the
fields of the two substituents and of nothing else.

The identity is exact for the overlap kernel, it is local, and it needs no refitting. It also says
what interchangeability of two groups means in this program: their fields must agree where the
co-field has weight, which is not the same as their fields agreeing. That is the whole content of
field-based bioisosterism, and here it costs one integral per candidate group. Under rule 2 the
Gaussian layer breaks the identity, and the Shapley values of `cmfqsar/shapley.py` take its place
there.

What the items build on is already measured. `cmfqsar/design.py` and the `design` command enumerate
substituents at one position and rank them by prediction and posterior standard deviation (E3);
`cmfqsar/active.py` and `suggest` give six acquisition rules and the finding that the posterior
standard deviation of a CMF model is the distance to the training set in other units (E2);
`cmfqsar/multitask.py` gives the selectivity of two endpoints as a difference of co-fields (A6);
`cmfqsar/stereo.py` sees handedness on a synthetic set and has no real series to prove it on (C7);
`cmfqsar/fielddiff.py` gives the field difference of two molecules and `cmfqsar/complementarity.py`
the field a pocket would reward.

Rule 1 applies with two references: on a whole series the five-field single-conformation aligned
model, and on anything built out of substituents the topomer model of E3, whose cost is known (a
mean loss of 0.101 q² against the aligned model on the eight Sutherland sets). Of those eight sets
only GPB and THER have a scaffold that comes off at acyclic single bonds, so every substituent item
below is measured on those two and reports that limit, as E3's benchmark does.

**Small (days each)**

* **MC1. A bioisostere table weighted by the co-field.** `cmf design` ranks candidate substituents
  by the predicted activity of the whole molecule. The table a medicinal chemist asks for answers
  the other question: which groups are interchangeable at this position, so that one of them can be
  chosen for a property the model does not describe. The identity above gives that table directly,
  as one integral per pair of groups rather than one model fit. Needed: the field difference of two
  posed substituents restricted to their own atoms, which is a mask on the atom sums of
  `cmfqsar/kernels.py`; its overlap with the co-field; and a square table of a library against
  itself holding that distance and the predicted activity change, with the conformal interval
  carried through. Gate: matched molecular pairs taken from GPB and THER with RDKit's `rdMMPA`; the
  co-field-weighted substituent distance ranks the measured activity difference of a pair better
  than the unweighted field distance of the same two substituents, and better than a 2D fingerprint
  distance, by more than the interval of rule 4. If the weighting adds nothing then the ranking is
  shape similarity and needs no model, which is a result of the same kind as D5.
  **Done 27 October 2026, and the gate is passed on two of the three sets with no set against
  it.** `cmfqsar/bioisostere.py` and the subcommand `cmf isosteres`. The table needs no new
  model: the prediction of the overlap kernel is a sum over the atoms (decomposition rule 3), so
  the part of it that belongs to a substituent is the sum over that substituent's own atoms, and
  exchanging group A for group B is the difference of two such sums -- one integral per pair of
  groups rather than one model fit per group. The masking is exact and not an approximation,
  because the kernel is itself a sum over pairs of atoms; `masked_field` builds the subset as a
  field object of its own and a test checks that for any division of a molecule in two,
  K(whole, whole) = K(a,a) + 2K(a,b) + K(b,b). 26 tests.
  **The pairs** are matched molecular pairs from RDKit's `rdMMPA` as the gate asks: one single
  bond cut at a time, both pieces tried as the core, two molecules with the same core and
  different groups, two molecules that match on several cores counted once. 730 pairs on GPB,
  142 on THER, 751 on THR.
  **Measured** by `benchmarks/run_bioisostere.py` as the rank correlation between each measure
  of how far apart two groups are and the size of the measured activity difference, with the
  dual coefficients refitted without **both** members of every pair so that the predicted change
  has not seen the two activities it is judged against. GPB: fingerprint -0.025, field distance
  +0.005, predicted change +0.561. THER: +0.084, +0.162, +0.277. THR: +0.144, +0.242, +0.335.
  The gains of the predicted change over the two references are, on GPB +0.586 [+0.505, +0.669]
  and +0.556 [+0.479, +0.632]; on THR +0.191 [+0.106, +0.279] and +0.093 [+0.008, +0.181]; on
  THER +0.193 [-0.059, +0.437] and +0.116 [-0.089, +0.313], which contains zero and is the set
  with the fewest pairs. On no set is the co-field worse than either reference.
  **A reference that is a model, added 16 November 2026,** while the twenty-eighth tutorial was
  written. Both references above are distances, which are fitted to nothing. Kernel ridge on
  Morgan fingerprints of the whole molecules, chosen and refitted the same way, reaches +0.522 on
  GPB, +0.398 on THER and +0.392 on THR; the co-field is ahead by +0.039 [-0.026, +0.103] on GPB
  and behind by -0.121 [-0.281, +0.030] on THER and -0.057 [-0.132, +0.022] on THR, every
  interval containing zero. The co-field beats a distance and does not beat a model: what a
  distance lacks is the fitting, not the field. The rows measured before are unchanged.
  **What this does and does not show.** The field distance is not a weak reference: it compares
  the two groups **in their poses**, so it already knows the shape and the charge each of them
  puts where, and the co-field still adds to it. What the co-field has that the references cannot
  is whether the activity depends on the place where the two groups differ. Against that, the gap
  between the honest column and the whole model is large (+0.561 against +0.631, +0.277 against
  +0.641, +0.335 against +0.711), so a table built from a model that has seen the compounds it is
  asked about will look better than it is; and the field types, the attenuation and the ridge
  were still chosen on all the molecules.
  **What the table is read for is the size rather than the ranking.** A predicted change smaller
  than twice the conformal half width is a change the model cannot see, and the groups inside
  that bound are the ones the table calls interchangeable; that part is the model's own error bar
  and not a claim about the chemistry. On the GPB model, whose half width is 1.5 log units, the
  bound covers every pair of the 35 groups at that position, which is the table saying honestly
  that this model cannot separate them. What is left is the order, and it is chemically
  reasonable: the groups it puts closest to the carboxamide are the methyl carbamate (+0.02),
  butyramide (+0.04) and acetamide (+0.05).
  This unblocks MC6 and MC7, which the plan puts after MC1.
* **MC2. A batch rule that refits between picks.** E2 names this as not done. A laboratory makes ten
  or twenty compounds at once, and the cosine filter of `cmfqsar/active.py` keeps a batch from being
  one molecule several times over without saying how much it loses. The posterior covariance is in
  hand, so a batch that maximises the determinant of its own covariance block is a greedy selection
  with one Cholesky update per candidate, which costs less than refitting. Gate: on the eight
  Sutherland sets, with the protocol of `benchmarks/run_active.py` and batches of ten, the
  determinant rule beats the cosine filter in both of E2's two measures (the best molecule acquired,
  and the error on what is left) by more than the bootstrap interval. E2's finding about the
  posterior standard deviation predicts that the gain will be small; that the cheap filter is
  enough is an acceptable outcome and closes the item.
  **Done 27 October 2026; the gate is not met, the cheap filter is enough, and the item is
  closed on the outcome it allowed.** `active.condition_on` is one Cholesky step with a
  candidate as the pivot, `active.batch_by_covariance` is the greedy batch built from it -- the
  acquisition recomputed after every pick from the conditional standard deviations, so there is
  no threshold anywhere -- and `active.batch_by_cosine` is the old filter, pulled out as a
  function of its own so that the two can be measured against each other.
  `CMFModel.predict_with_covariance` returns the whole posterior covariance of a block of
  candidates. With the variance acquisition the rule is the greedy maximisation of the
  determinant of the batch's covariance block, and a test checks it against the exhaustive best
  on a small matrix. `learning_curve` acquires a batch between fits and reports the error after
  the last one; `cmf suggest --batch-rule covariance` is the command line. 16 tests.
  **Measured** by `benchmarks/run_batch.py` with the protocol of `run_active.py` on the eight
  Sutherland sets, 20 molecules to start, 10 repeats, the same starting set for every rule, in
  batches of 10. Paired run by run, the covariance rule minus the similarity filter: expected
  improvement +0.037 [-0.015, +0.110] in the best acquired and -0.016 [-0.035, +0.002] in the
  error on what is left; the variance acquisition -0.137 [-0.267, -0.013] and +0.014 [-0.008,
  +0.037]. None of the four favours the covariance rule beyond its interval and one favours the
  filter, so the gate asked for by this item is not met.
  **The useful finding is beside the gate**: a batch costs nothing measurable. Against the
  one-at-a-time loop, which sees every measurement before choosing the next molecule and pays
  thirty-five fits for it, the batch differs by +0.025 [-0.025, +0.079] in the best acquired and
  +0.008 [-0.016, +0.033] in the error. A plate of ten chosen at once is worth as much as ten
  chosen one after another, at a tenth of the fitting.
* **MC3. A series in which both enantiomers are measured.** This is the one part of C7 left open,
  restated here because it is a data task of medicinal chemistry and not a kernel task. Needed: a
  series with enantiomeric pairs and a separate potency for the eutomer and the distomer, prepared
  by a script under `examples/` as rule 6 requires, with the configuration taken from the
  publication and not from a compound name. Beta-blockers, the profens and the published
  eudismic-ratio tabulations are the first places to look. Gate, two parts: the stereo channels of
  `cmfqsar/stereo.py` gain on this set, where they gained nothing on five sets that hold no
  enantiomeric pair; and the model puts the eutomer above the distomer in more pairs than chance,
  with the chiral part of the co-field near the stereocentre and nowhere else.
  **Built and measured 13 November 2026** (`examples/make_enantiomer_examples.py`,
  `benchmarks/run_enantiomers.py`, `benchmarks/results/enantiomers/`). The series is from ChEMBL:
  314,192 binding measurements of 60 human targets, fixed by UniProt accession before any count
  was seen, hold 3,937 pairs of mirror images whose two potencies come from one assay; 3,849 pass
  the checks and 3,834 are written as 54 files. A pair is found by inverting every tetrahedral
  centre and comparing structures, never from a name or a CIP letter, so diastereomers are
  refused; the configuration of each built structure is read back from its coordinates and checked
  against the record (85 pairs refused); the two members are one conformation and its reflection;
  and pairs are never selected by how much their potencies differ.
  *The null is exact.* The two members of a pair have identical two-point rows (the largest
  difference over 3,834 pairs is zero), so a model without the handedness channels must give them
  the same number and names the better enantiomer in exactly 50.0 % of pairs. Every share below is
  measured against that.
  **The second part of the gate is met.** With whole scaffolds held out and each of the 51 targets
  with at least fifteen pairs fitted on its own, the channels read at the stereocentres name the
  better enantiomer in 59.1 % of the 1,144 pairs whose potencies differ by at least one log unit
  (interval 56.3 to 61.9, binomial p = 8 x 10^-10) and in 53.8 % of all 3,667 pairs
  (p = 5 x 10^-6). Holding out pairs instead of scaffolds gives 60.5 % and 55.2 %, about one point
  more, so the ranking is not read off a near neighbour.
  **And the localisation it asks for is met, sharply.** Built from the stereocentres alone the
  channels are the best variant; built from every other centre of the same molecules they are at
  chance (49.8 %, interval 48.2 to 51.4). Reading more centres adds noise, not information.
  **The first part of the gate is not met.** Adding the 25 handedness columns to the two-point
  kernel does not improve the potency itself: the median q2 over the 51 targets moves from -0.018
  to -0.023, it improves on 16 of 51 targets, and the mean change is -0.044. The channels carry
  the difference inside a pair, which is a small part of the variance of a potency across a
  series, and they dilute the kernel for the larger task.
  *The size of it:* predicted and measured differences correlate at 0.199, a predicted difference
  is wrong by 0.78 log units against a spread of 1.04, and the share is above 50 % on 31 of 51
  targets with the interval clear of 50 % on 7 and clear below on 2. Best: beta-2 adrenergic
  93.6 % of 39 pairs, alpha-1A adrenergic 79.1 % of 44, fatty acid amide hydrolase 75.0 % of 54.
  *A trap worth recording.* When a stereocentre is a ring atom it survives into the Bemis-Murcko
  scaffold, so the two members of a pair fall into different scaffold groups and the pair is split
  between training and test -- and a split pair is ranked backwards, because the model has seen
  one member and predicts the other as that one's measured value, which carries the opposite sign
  once the pair's mean is removed. 260 of 3,834 pairs were split at first, and the exact null
  exposed it: the blind description scored 47.9 % where it has to score 50.0 %. The configuration
  is now removed before the scaffold is read, and `check_groups` refuses a run in which any pair
  would be split.
  *A cheap reference, added 14 November 2026,* while the thirteenth tutorial was written. The channels
  had been compared with the exact null of 50.0 % only. A rule that learns one bit for each
  target, whether the R or the S member of a pair was the better one more often among the training
  pairs, read at one stereocentre, names the better enantiomer in 58.3 % of the 1,144 pairs
  that differ by a log unit or more when it reads the centre of lowest canonical rank, and in
  54.8 % when it reads the centre of highest rank, against 59.1 % for the channels. The channels
  minus the rules: +0.9 points (-2.7 to +4.5) and +4.4 points (+1.1 to +7.6). On the 676 pairs
  with one stereocentre, where no centre is chosen: +2.7 points (-1.6 to +7.1) and +3.8 points
  (-0.4 to +8.1). The two agree on the better member in 52 % of the pairs, so they do not read
  the same thing. The localisation at the stereocentre and the exact null stand; the channels are
  not shown to read more than a configuration label except on a few targets (beta-2 adrenergic
  93.6 % against 66.7 %). `run_enantiomers.py --reference` makes the comparison from the saved
  result in 35 seconds. Whether the rule and the channels together beat each alone was not
  tried.
  *Open:* the difference inside a pair is predicted as an ordering and not as a quantity, so a
  eudismic ratio is not yet a number this program predicts; the structures are single
  conformations, and a receptor may select different conformations of the two enantiomers, which a
  reflection cannot represent; and 130 pairs with equal potencies are a reminder that a reported
  difference can be below the error of its assay.
* **MC4. An anti-target panel and the selectivity co-field.** The two-task model gives the
  selectivity of two endpoints as a difference of co-fields, measured on the Am/Eu extractants, and
  E1 extends it to several tasks. Medicinal chemistry asks the same question of hERG, of a
  cytochrome and of a kinase panel: where may field be added for the target that is not also added
  for the off-target. What is missing is data in the program's format. Needed: one congeneric series
  with a potency and at least one anti-target activity measured on the same compounds, scripted from
  ChEMBL under rule 6, with the assay conditions as columns, because an anti-target number from
  another laboratory is a different measurement. Gate, two parts: the two-task fit of the potency is
  not worse than the single fit by more than the interval of rule 4; and the difference co-field
  places weight of one sign on the groups that are known to drive the off-target, which for hERG is
  the basic nitrogen and the lipophilic region beside it.
  **Done 27 October 2026; both parts of the gate are met, the second with a sign the item did
  not expect.** The data were the missing piece and are now
  `examples/antitarget/h3_herg.sdf`, built by `examples/make_antitarget_examples.py` from one
  ChEMBL document under rule 6: Lazewska and co-workers, *Novel and highly potent histamine H3
  receptor ligands. Part 1: withdrawing of hERG activity*, Bioorg. Med. Chem. Lett. 21 (2011)
  5378, whose own subject is this question. 78 of the paper's 224 compounds with both numbers
  form one series by the common-substructure rule; each carries an H3 Ki (displacement of
  [125I]iodoproxyfan) and a hERG IC50 (displacement of [3H]dofetilide), **one assay each from
  one laboratory**, with the assay descriptions as columns as the item requires. The spreads are
  0.68 log units each and the correlation is -0.22. 12 tests; `examples/antitarget/README.md` is
  the data statement.
  **The first part.** The task correlation by the evidence is -0.431. The potency reaches q2
  +0.341 with the second endpoint against +0.319 alone, which is +0.022 [-0.005, +0.048] paired
  over the molecules: not worse. The selectivity itself is predicted at q2 +0.471, better than
  either endpoint alone, which is the 2003 paper's claim met on another kind of series.
  **The second part**, read with `cofields.atom_effect` as what one more atom at that place
  would do to the predicted selectivity: at the basic nitrogen steric +12.84 [+9.68, +15.99] and
  hydrophobic +6.96 [+5.46, +8.47]; at the carbons within 5 A of it +11.56 and +7.35; over every
  other heavy atom +0.03 [-2.39, +2.45] and +0.70 [-0.77, +2.17], neither clear of the noise.
  The weight is of one sign and concentrated exactly at the groups the item names.
  **The sign is positive, not negative.** Lipophilicity does drive hERG in this series as
  expected -- cLogP correlates +0.38 with the hERG activity and -0.31 with the selectivity over
  a range of 3.0 to 7.0 -- but a co-field is about a place and cLogP is about a molecule. What
  the series says is that the lipophilicity costing selectivity is the lipophilicity far from
  the amine, while the amine region is where the H3 affinity is made; the paper kept that region
  and changed what is far from it. A whole-molecule number cannot make that distinction, which
  is the only thing a co-field adds.
  **What it is not**: one series, one paper, hERG by displacement rather than patch-clamp, and
  an alignment by common substructure rather than by a crystal structure. A second series
  measured another way is what would turn the reading into a rule.

**Medium (one to two weeks each)**

* **MC5. Scoring a candidate only where the co-field has weight.** E3 says what scaffold hopping
  lacks: the topomer frame is defined against a scaffold that is held fixed, so replacing the
  scaffold leaves no frame. The way through is to stop asking for a match over the whole molecule.
  Multiply the co-field by a soft mask, itself a sum of Gaussians placed on the atoms whose
  contribution is largest, and score a candidate by its overlap with the masked co-field alone. A
  product of two Gaussians is a Gaussian, so the masked overlap stays in closed form and rule 3
  holds. The candidate is then free everywhere else, which is what a replacement scaffold needs, and
  the complement of the mask gives the second score: the field the candidate must not place where
  the model rewards none. Needed: a mask beside the co-field in `cmfqsar/cofields.py`, the masked
  overlap in `cmfqsar/kernels.py`, and a screen over a conformer library. Gate: on a published pair
  of scaffolds with the same activity, with the model fitted on the first scaffold only, the second
  scaffold ranks above the posed decoys of `examples/decoys/` by the masked score, and ranks higher
  by the masked score than by the unmasked field similarity.
  **Built and measured 31 October 2026. The gate fails on its own background, passes on a harder
  one, and the method is kept under rule 5 for what the measurement makes it: a diagnosis and not
  a better ranking.**
  **What was built.** `kernels.gaussian_product` (the Gaussian expansion of the pointwise product
  of two expansions) and `kernels.expansion_overlap` (the overlap of two expansions, the module's
  own pair formula written for bags of Gaussians that need not be molecules); `cofields.CofieldMask`,
  `cofields.top_atom_mask` and `cofields.masked_cofield`; `cmfqsar/maskedmatch.py` with
  `MaskedScorer`, `score_candidates` and `screen_conformers`, which keeps the best conformation of
  every candidate. Three numbers per candidate: **inside** (the part of the prediction that comes
  from the masked region), **outside** (the rest -- the complement the item asks for, obtained as
  the unmasked overlap minus the masked one, so that `1 - m` never has to be represented) and a
  **cosine** in the inner product the mask defines, which does not grow with the size of the
  molecule. 16 tests, each against something independent: the product against a dense evaluation
  of both factors, its integral against the closed-form overlap, the overlap against the
  quadrature already in the module, and `inside + outside + bias` against the model's own
  `predict`, which is rule 3 holding.
  **The measurement** (`benchmarks/run_maskedmatch.py`, `results/maskedmatch/table.md`): a model
  on the largest chemotype of a Sutherland set, and the molecules of every other chemotype that
  are at least as active to be ranked above a background. Against the posed presumed inactives --
  the gate's own background -- the unmasked field similarity is already at its ceiling (AUC 0.918
  mean, 1.000 on two sets) because those molecules come from other targets and differ in size and
  shape, so the gate cannot distinguish two measures and the mask, which throws size away, is
  worse (0.584). Against the weakly active molecules of the same other chemotypes, where nothing
  but the activity differs, the masked cosine reaches 0.729 and the masked overlap 0.743 against
  0.566 for field similarity: **+0.163 AUC, ahead on 3 of 4 sets**. Neither beats the model's own
  prediction (0.718), and on the two sets whose single-chemotype model has a positive q² (GPB
  +0.587, AChE +0.096) the prediction is ahead of the masked cosine on both.
  **What is kept, and why.** The inside/outside split behaves as the item predicted on every set
  and every mask size -- the active molecules of the unseen scaffolds collect more of their
  prediction inside the mask than the weak ones (GPB +0.477 against +0.121, AChE +0.309 against
  +0.078) -- so the two numbers say how much of a candidate's promise the model has evidence for.
  That is what the construction is for; ranking by it is not better than predicting.
  **Not done:** no subcommand and no panel (the mask is in the library and in the benchmark
  only); the mask is chosen by a count of atoms and not by a share of the prediction, which would
  be the better rule; and the one measurement that could still overturn the verdict is a series
  with a *measured* scaffold hop -- two scaffolds with the same activity and a published pair --
  which is a data task of the same kind as MC3.
* **MC6. Matched pairs as transformation fields.** A matched molecular pair in a fixed pose has a
  field difference, and that difference is a local object placed in space rather than a number
  attached to an atom type. Collecting one per pair over many series asks whether a transformation
  carries its effect with it. D5 is both the warning and the reference: increments fitted on one
  series did not transfer, and the vectors fitted on two sets agreed to +0.89 at best. Needed: the
  pair finder of MC1, the difference field of `cmfqsar/fielddiff.py` averaged over the pairs of one
  transformation, and the predicted change for that transformation in a series held out. Gate: the
  held-out prediction beats the mean change of that series by more than the interval of rule 4. The
  FEP sets (`examples/schindler/`, `examples/ross/`) are the only data with a crystal pose for every
  ligand and are where this is measured; their narrow activity ranges are the known risk, and a
  negative result stands beside D5 rather than replacing it.
  **Done 27 October 2026, and the gate is not passed: the negative result stands beside D5, as
  the item allowed.** `cmfqsar/transformfield.py`. A pair becomes one field: the two groups,
  each masked out of its molecule by the rule of MC1, placed in the frame of their attachment
  point (origin at the core atom carrying the group, x along the bond to it, the plane fixed by
  one more neighbour chosen by atom type so that both members pick the same one), the second
  minus the first. The overlap kernel is bilinear, so reversing a pair reverses its kernel row,
  and a ridge with no intercept predicts exactly the opposite change for the reverse of a pair;
  a test fixes that. `average_field` is the transformation field the item asks for, the mean of
  the difference fields of all the pairs of one transformation. 16 tests.
  **Measured** by `benchmarks/run_transformfield.py` on 3814 matched pairs in 17 congeneric
  series with a crystal pose for every ligand (the ten Merck KGaA sets, the duplicate
  `eg5_alternativeloop` left out, and the eight Schrodinger JACS sets), holding out a whole
  series at a time with the ridge chosen inside the training series the same way, and q2 taken
  against each series' own mean change: no change at all -0.025; the transformation as a number,
  which is D5's increment averaged over the series that have it, -0.073; the transformation as a
  field -0.025 [-0.118, +0.035]; the field against the number +0.048 [-0.017, +0.108].
  **Two controls say the construction is not what failed.** Described without a frame, as the
  rotation-invariant autocorrelation of the difference field, the same pairs give the same
  -0.025, so the frame convention is not the problem. Trained **inside** each series, with whole
  molecules held out so that two pairs sharing a molecule cannot leak into each other, the same
  difference fields reach q2 +0.465. The descriptor describes a change; it does not transfer.
  The ridge chosen in every outer fold sits at the strong end of a grid that runs to 1e4, which
  is the model saying it has nothing.
  **The data answer the item before any model is fitted.** Of the twelve transformations that
  occur in the most series, eleven raise the activity in one series and lower it in another:
  methyl to chloro is +0.15 on average over 10 series and runs from -0.93 to +1.07; methyl to
  ethyl -0.17 and runs from -1.15 to +1.01. There is no single effect for a field or a number to
  carry. What a group does depends on the pocket it does it in, which is D5's finding in another
  form, and the place for the difference field is inside one project rather than across them.
  **The narrow activity ranges are the known risk and they are visible**: the spread of the
  change inside a series is often well under one log unit.
* **MC7. Growing and linking a fragment.** `cmfqsar/complementarity.py` scores a ligand against a
  pocket by field overlap. A bound fragment leaves a gap, which is the field the pocket would reward
  minus the field the fragment already places. Needed: that difference as a field object, an
  enumeration of linkers or of growth vectors, and the overlap of each candidate with the gap field,
  ranked as E2 ranks. Gate: on a published fragment-linking case with structures for the two
  fragments and for the linked compound, the true linker is among the first ten of the enumeration.
  This is the item most likely to return nothing, because a one-body field score has never been
  shown to rank linkers, and under rule 5 it becomes a display tool if the gate fails.
  **Done 27 October 2026; the gate is not met and rule 5 applies, which is what the item
  expected.** `cmfqsar/fraggrow.py`. The pocket's offer is its own field with the sign
  convention of `complementarity.COMPLEMENTARY_PAIRS`; the **gap** is that offer in the space
  free of the protein and of the fragment, which is how "minus what the fragment already places"
  is taken. The other reading, subtracting the fragment's field from the pocket's offer, was
  tried first and is wrong: it compares two different quantities and erases the contact region a
  new group would use. Candidates are built from SMILES with ETKDG and a force field, never from
  a crystal structure, placed on the growth vector by rule -- origin at the growing atom, x
  along the direction its own bonds leave empty, the bond length the sum of two covalent radii,
  the turn about the new bond scanned -- and a placement closer than 2.5 A to the protein is
  refused. 17 tests.
  **Measured** by `benchmarks/run_fraggrow.py` on 25 growing cases from the fragment sets of the
  Schrodinger collection (`examples/ross/fragments/`, with the pockets of
  `examples/pockets/ross/fragments/`), a library of 201 groups taken from the ligands of the
  same collection, 12 turns per candidate. The median rank of the group that was really added,
  out of 201: at random 82; refusing the placements that clash and shuffling the rest 15 (among
  the first ten in 40% of the cases); those candidates sorted by size 28 (12%); sorted by the
  field score 25 (28%).
  **The field score is worse than not scoring at all.** All of the ranking comes from the
  geometry -- whether the group fits -- and ordering what fits by the score pushes the right
  answer down, because the score rewards whatever fills most of the gap and so prefers the
  largest group that still fits, while these additions are a fluorine, a methyl, a chlorine.
  Under rule 5 the gap becomes a display tool: a picture of where there is room beside a bound
  fragment and what the pocket would reward there.
  **What the measurement cannot settle**: the library always contains the answer, which is the
  easy part of a real enumeration; the cases are few, because a public set with a pocket, a
  fragment and the compound it grew into is rare; and every candidate gets one embedded
  conformation and a turn, where a real growing tool would minimise the group in the site.
* **MC8. Soft spots: a target that belongs to one atom.** The site of metabolism and the pKa of a
  group are properties of an atom, and LP1 and LP2 are the items that make a per-atom target
  possible. The use in medicinal chemistry is blocking a metabolic position, which is a question
  about one atom and its surroundings. Needed: nothing beyond LP1, LP2 and a data set; the item
  exists so that the measurement is made on drug-like molecules and not only on the small molecules
  those items will use. Gate: the correct site among the first two predicted on a public
  site-of-metabolism set, against a 2D baseline.
  **Done 27 October 2026; the gate is passed, but by the field next to the count and not by the
  field alone.** **A reference that needs no field, added 16 November 2026,** while the
  twenty-seventh tutorial was written: the properties a rule-based predictor scores an atom with
  (element, hydrogens, aromatic, in a ring, heavy neighbours, accessibility) reach 55.2 % alone
  and 74.4 % added to the count over distance, which is no better than the count with the field
  (-2.5 % [-5.5, +0.2]); added to that mixture they change nothing (+0.0 % [-1.3, +1.3]). The
  verdict of the item is unchanged, and every row measured before stayed the same. The data set is `examples/local/metabolism.sdf`, prepared by
  `examples/make_local_examples.py --som`: 636 molecules, 1301 sites among 14 488 heavy atoms,
  from the benchmark of Zaretzki, Matlock and Swamidass (J. Chem. Inf. Model. 53 (2013) 3373) in
  the preprocessed form the FAME.AL project publishes under the MIT licence, the sites merged over
  the cytochrome P450 isoforms. `localenv.topological_counts` is the two-dimensional baseline the
  gate names -- the centre's atom type and the types one to four bonds away, which is what an
  atom's topological fingerprint holds. `localenv.top_hits` and `localenv.top_k_accuracy` are the
  measure: in what share of the molecules is a true site among the one, or the two, atoms the
  model ranks highest, ranked inside each molecule. `cmf local` gained `--rank`, which reports it,
  and `--primal`, because 14 488 atoms give a 1.7 GB kernel and the primal route of LP5 is the
  same model in 10 MB. 13 tests.
  **Measured** by `benchmarks/run_metabolism.py` on 10 folds that hold out whole molecules, the
  ridge searched the same way for every row, as the share of molecules whose site is among the
  first two: count over bonds (the 2D baseline) 70.9%; count over distance 73.9%, +3.0% [+0.3%,
  +5.5%]; the local field at its best width (rho 0.25) 71.1%, +0.2% [-3.3%, +3.8%], which is no
  better than the baseline; the count and the field together **76.9%**, +3.0% [+0.5%, +5.7%] over
  the count alone and +6.0% [+3.3%, +8.8%] over the baseline, which is the gate.
  **What the rows say.** Geometry gains, and it gains in its simplest form: the same atom types
  placed in space rather than along the bond graph are worth three points. The field adds three
  more on top of the count, so the two descriptions hold different things. The field alone is weak
  here for a reason that belongs to the descriptor: the autocorrelation of an environment never
  names its centre, and how easily an atom is oxidised depends first of all on what the atom is.
  Giving the field only the centre's own atom type already reaches 74.8%. On the shift set of LP2
  that costs little because every sample is a carbon; here the candidates are carbons, nitrogens,
  oxygens and sulfurs at once. The width is interior: the field rows rise to rho 0.25 and fall on
  both sides. The mixture that passes the gate lives in the benchmark, not in `cmf local`, which
  fits one descriptor at a time; and the merged isoforms make this a question about the atom
  rather than about the fit of a molecule into one binding site, which is the half of the
  statement an isoform-resolved target would test.
* **MC9. Scoring a conformational restriction.** Rigidifying a molecule is one of the few moves in
  medicinal chemistry whose effect is purely conformational, and the fourth-dimension verdict says
  that ensembles do not improve a prediction. They may still answer a different question. The
  variance field of D10 says where a molecule places field only part of the time; weighted by the
  squared co-field it says how much of the activity-relevant field is intermittent. A restriction is
  then scored by two numbers: how much of the weighted mean field it keeps, and how much of the
  weighted variance it removes. Needed: D10, the weighting, and the score as an option of
  `cmf explain` or of a subcommand of its own. Gate: on pairs of a flexible compound and its
  restricted analogue with measured potencies, the weighted variance removed correlates with the
  potency gain. Both members of a pair must come from the same conformer generator with the same
  settings, since the comparison is between two ensembles and not between two molecules.
  **Done 27 October 2026; the gate is not passed, and the half of the score that works is the
  mean field rather than the variance.** `cmfqsar/restriction.py` and the subcommand
  `cmf restriction`. The square of the co-field is a weight that is positive everywhere and
  large only where the model reads the field, so a molecule gets two amounts on a grid: the
  **relevant** field it places (the weight times the squared mean field) and the
  **intermittent** part of it (the same weight on the variance field of D10). A pair is scored
  by `kept` = relevant(B)/relevant(A) and `removed` = 1 - intermittent(B)/intermittent(A).
  20 tests.
  **The pairs are found by a rule, not by eye**, so the measurement cannot be steered: one ring
  more, at least one rotatable bond fewer, at most two heavy atoms more, an atom composition
  differing by at most two atoms, and a common substructure covering at least 80 per cent of the
  smaller member. A fingerprint is deliberately not used for the likeness. Closing a ring changes
  the environment of every atom near the new bond, so butylphenol and 2-methylchroman -- the same
  eleven heavy atoms, one bond more -- are only 0.15 alike as Morgan fingerprints, and a
  threshold high enough to be useful would throw away exactly the pairs the item is about.
  **Measured** by `benchmarks/run_restriction.py` on 439 pairs from 4 aligned Sutherland sets
  (THR 33, COX2 145, DHFR 190, ACE 71), 3 conformations per molecule from the same generator for
  both members, correlated with the potency gain: the weighted variance removed +0.043 [-0.030,
  +0.111], which contains zero; the same with the pair left out of the co-field +0.020 [-0.061,
  +0.093], so there was nothing for the weight to learn; the unweighted variance removed -0.034
  [-0.140, +0.062]. The reference of rule 1 is the cheapest thing a chemist could use instead,
  the number of rotatable bonds the closure removed, and it reaches +0.236 [+0.151, +0.317]
  without geometry, conformations or a model.
  **What does track the gain is the mean field**: how much of the activity-relevant field the
  restricted analogue still places, +0.220 [+0.120, +0.315]. A ring closure helps when the
  molecule still puts its field where the model reads it and hurts when the ring holds it
  somewhere else, which is the expected statement and does not need the variance to make it.
  This is the third measured place where the conformational ensemble carries less than it
  promises, after D9 (averaging does not predict better) and D10 (the variance adds nothing as a
  block of the kernel); the variance field stays the map D10 made it.
  **Two limits of this measurement**, both stated in the benchmark: the ensembles are three
  conformations from a distance-geometry generator superimposed on the aligned pose, which is a
  narrow view of what a molecule does in water; and a ring closure is never purely conformational
  in practice, since it changes the shape and often an atom or two as well. A public set of pairs
  differing in nothing but one bond, with measured potencies, was looked for and not found.

**Large (a month or more each)**

* **MC10. Peptidomimetics.** The direct route is closed and the repository says so: the 130
  decapeptides of `examples/mittal/` are modelled by no configuration, the reason is a superposition
  error of 3.2 Å over a flexible chain, and C2, C3 and C4 are three measured failures to fix an
  alignment with the means the program has. What is left is a route that never aligns whole
  molecules. The template is the bioactive conformation, taken from a structure or from a
  constrained analogue and not from a model fitted on peptides. The scoring is MC5: match a
  candidate scaffold to the masked co-field of the side-chain positions that carry the weight, and
  ignore the backbone the mimetic is meant to replace. The restriction is scored by MC9, which is
  how a cyclisation, an N-methylation or an α-methylation is compared with another. Needed: MC5,
  MC9, D10 and a template. Gate, and it is hard: on a published peptide with several mimetics, the
  mimetic scaffold that was active ranks above the ones that were not, and the predicted order of
  two restrictions of the same peptide agrees with the measured potencies. Until that gate is passed
  this is a hypothesis, and the plan expects peptides to stay hard.
* **MC11. A design loop with more than one objective.** E2 and E3 close the loop on potency alone.
  Lead optimisation has at least three objectives, and once E1 and MC4 are done they live on one
  kernel: potency, selectivity against the panel, and whatever property of the same series is
  measured. Needed: a scalarised or Pareto acquisition over the tasks, the batch rule of MC2, and a
  report that says for each suggestion which objective it gains and which it loses. Gate:
  retrospectively on a series with two measured endpoints, the Pareto front the loop reports
  contains the compounds the authors went on to make. The risk is plain: three endpoints measured on
  one congeneric series are rare in public data, so this item waits on MC4's data more than on its
  own code.
  **Done 27 October 2026; the machinery is there and the gate is not met.**
  `cmfqsar/multiobjective.py`: `pareto_layers` and `pareto_front` over any number of objectives
  with a direction each; an acquisition that adds the expected improvement of every objective
  against the best already made, which is scale-free because each term is in its own objective's
  units of improvement; `batch`, which is MC2's rule with more than one task -- after a pick,
  **every** objective's posterior covariance is conditioned on it and the acquisition recomputed
  -- and `trade`, which says for one suggestion what it gains and what it loses against the best
  compound already made, with a change smaller than the model's own error reported as no change.
  `CMFModel.predict_with_covariance` (added for MC2) is what makes the batch possible on a real
  model. 17 tests, one of which fixes the property that surprises: conditioning removes the
  uncertainty and not the promise, so two compounds the model is sure are a log unit better are
  both still worth making.
  **The data for the retrospective test** came with MC4's series, which is in two parts. The
  loop is trained on the 78 compounds of part 1 with both endpoints and scores 427 candidates
  (`examples/antitarget/h3_candidates.sdf`, built by the same script with `--candidates`): every
  other H3 ligand in ChEMBL that fits the frame, of which 16 are the compounds the same authors
  made next, in part 2 of the paper. The loop sees no activity of any candidate.
  **Measured** by `benchmarks/run_designloop.py`: the Pareto front holds 5 of the 427 and none
  of the 16; nor do the first 50 by the acquisition. The compounds they made sit at Pareto layer
  22 of 51 against 19 for the rest and at rank 344 of 427 against 209, so the loop puts them in
  the worse half; the best of them reaches layer 2 and rank 79. (Measured again on 14 November
  2026 after the candidate file was rebuilt without counter-ions: 30 of its records were
  hydrochlorides with the chloride embedded on top of the compound. Before the repair the
  numbers were layer 23 of 47 and rank 343 of 425 against 208; no reading changed.)
  **Why, in three parts.** The model does see that they are good -- measured affinity 9.15
  against 7.97 for the pool, predicted 8.68 against 8.57, the order right and the size not,
  which is what q2 +0.28 on a narrow series buys. What sinks them is the second objective: their
  hERG is predicted at 6.29 against 5.90, and an acquisition that adds improvements prefers a
  candidate extreme in one objective to one that is good in both. And no hERG was ever measured
  for them, so that prediction cannot be checked.
  **What the test cannot settle**: the compounds the authors made were chosen with knowledge the
  loop does not have, so the ones they did not make are not known failures; and only one of the
  two objectives can be checked against what happened. A series with both endpoints measured on
  the follow-up compounds would decide it, and the plan's own warning about three endpoints on
  one congeneric series stands.

**What this does not cover.** Equivalence of frontier orbitals, which is the literal form of the
isolobal analogy, needs a frontier-orbital field, and that road has been measured twice: a Fukui
function is not a sum of atom Gaussians (relative fit error 0.8 to 0.9) and the model did not care,
and giving every atom a direction fixed the fit and not the model (−0.004 q²). Quantum-chemical
fields earned their place on the Hammett constants only, where resonance needs whole-molecule
charges, so a field-based equivalence of groups rests on the five physico-chemical fields, which is
MC1. Properties measured across a diverse set, such as solubility, permeability and clearance, have
no superposition and therefore no field model; inside one congeneric series they are extra tasks on
the shared kernel, which is where lead optimisation works anyway, and `cmf diagnose` is expected to
report that a one-dimensional descriptor does as well on the diverse case. Covalent inhibitors and
bifunctional degraders break the sample of one molecule in one pose: a warhead's effect is a
reaction rate, and a degrader binds two proteins through a linker whose conformation is the whole
problem. Which analogue can be made, and in how many steps, is not a property of a field; MC1, MC2
and MC11 rank candidates and a chemist removes the ones nobody will synthesise.

**Order.** MC1 and MC2 first: they need no new science, they use the two loops E2 and E3 have
already measured, and MC1 is the item that answers the question most often asked of a 3D-QSAR model.
MC3 and MC4 are data tasks and run beside them, since every later item that mentions selectivity
waits on MC4's set and C7 cannot be closed without MC3's. MC5 next, because masked matching is the
construction E3 names as missing and MC10 cannot start without it. MC9 after D10, which it needs,
and before MC10. MC6 and MC7 at any time after MC1, and both are allowed to fail. MC8 with LP1 and
LP2. MC11 last, after E1, MC2 and MC4.

## Sequence

**How to read this.** The table says what the *entries* say, and nothing else. An item records
its own completion in bold with a date -- "Done 27 October 2026", "Built 27 October 2026",
"measured 1 November 2026" -- so an item named below as not finished is one whose entry carries no
such statement, and one marked *partly* carries a date for a part of itself and says in its entry
what is left. Five entries do not follow that convention and were read by hand: E11 (all four versions
measured), EC8 (a pilot measured, without the cut-and-terminate step and without M5), and PBH1 and PBH2,
which record completion in their titles.

The previous version of this table was written by hand and had drifted far enough to mislead: 29
items whose entries record a completion date were still listed in it as pending. It is now
generated from the entries by `docs/plan_status.py`, which prints exactly the rows below, so the
way to keep it true is to regenerate it rather than to edit it:

    python docs/plan_status.py            # these rows, ready to paste
    python docs/plan_status.py open       # only what is not finished, item by item

That script also records the two things that make reading the file by machine unreliable: the
**Order.** paragraph at the end of each section names every item's completion date, so an item's
own text has to stop before it, and five entries state their status in a form of their own.

| Part | Items | Finished | Not finished |
|---|---|---|---|
| A. The platform | 6 | 6 | -- |
| B. Scale and speed | 6 | 6 | -- |
| C. The alignment problem | 7 | 7 | -- |
| D. Fields and kernels | 11 | 11 | -- |
| E. Learning | 11 | 11 | -- |
| F. Interpretation | 7 | 7 | -- |
| G. The application and the tool | 6 | 5 | G5 |
| H. Materials and periodicity | 16 | 15 | M16 |
| H. Nanotechnology | 12 | 10 | NT10, NT12 |
| H. Electrochemistry | 12 | 11 | EC9 |
| H. Battery science | 13 | 9 | BT9 (partly), BT10 (partly), BT11 (partly), BT13 (partly) |
| H. Local properties | 6 | 6 | -- |
| H. Supramolecular and host-guest | 8 | 7 | SC8 |
| H. Physical organic | 10 | 10 | -- |
| H. Deep learning | 19 | 16 | ND3, ND4a, ND4d |
| H. Multiscale modelling | 9 | 9 | -- |
| H. Spectroscopy | 6 | 2 | SP1 (partly), SP4 (partly), SP5 (partly), SP6 (partly) |
| H. Protein physics | 6 | 6 | -- |
| H. Polymers | 6 | 6 | -- |
| I. Medicinal chemistry | 11 | 9 | MC3 (partly), MC10 |

**188 items: 169 finished, 9 partly, 10 open.**
 Parts A to F and the battery, local-property and
periodicity work are substantially done; what is left falls into three kinds, and they are not
equally blocked.

* **Waiting for data, not for code.** EC9 needs a measured catalytic property at more than one
  potential, EC8 one at a periodic site, SC4
  a host-guest set curated by conditions, and NT12 the structure sets the nanotechnology part
  would be judged on. Four items in a row had recorded that no machine-readable series could be
  found for the catalytic case; PO1 found one on 5 November 2026, a measured enantioselectivity
  on 43 molecular catalysts at one condition, which answers the molecular case and not EC8's or
  EC9's. The search is written up in `docs/public_3dqsar_datasets.md`. MC3 was on this list
  until 13 November 2026, when its series of enantiomers measured in one assay was built
  from ChEMBL.
* **Waiting for the application.** G5 is what is left of this block: the particle side of
  the window, where a structure that is neither a molecule nor a cell needs a data model of its
  own (NT1, built 16 November 2026). It needs no new measurement. NT8 was finished on
  17 November 2026 with instanced drawing for ten thousand atoms, and NT11 on the same day with
  the particle surface kernel on the command line and in the crystal window. Five of the six are
  done. M13 closed the crystal side on
  6 November 2026; **EC10 and NT9 closed the surface side and the reading on the same day** --
  the slab behind the molecules, the surface frame with its two numbers, the vector co-field as
  arrows, and the chart of channel weight against distance that the kernels without a co-field
  are read by, in both windows. The window, the viewer and the panels those three added are what
  G5 extends.
* **Open on their own merits.** SC8, MC10, and the deep-learning part ND3 to ND14. ND1, the fields as a vector for the neural device,
  was measured on 20 November 2026, and ND2, the learnable layer, on 21 November 2026; the
  other stages have not been started. BT9 to BT11,
  the three electrolyte parameters of a cell model that MS9 found without a prediction, were
  opened on 13 November 2026; their first stage was run the same day and says that the
  diffusion coefficient needs a prediction under every condition and the other two only in
  cold cells. BT12, the activation energy of charge transfer at an electrode, was opened the
  same day. Its first stage says that the item is not needed at room temperature, and that a
  cold cell needs the activation energy of each electrode to about 15 kJ/mol. The collection
  of 162 measured values (13 to 16 November) says that the constants of the cell set are 27
  and 50 kJ/mol too low, and that the mean per electrode is accurate enough for a carbonate
  electrolyte. The 13 single solvents of the table are enough to test the regression on the
  binding energy and not enough to separate a field model from it. The regression was run:
  it lowers the held-out error to 7 to 9 kJ/mol for solvents that hold the ion with one
  atom, it fails for solvents that wrap the ion, and it leaves 1 to 2 kJ/mol for a model of
  the solvent alone. Part (c) of the gate is closed without a field model, and the item
  was finished on 19 November 2026.
* **Closed on 5 November 2026.** D11, the charge model that an element or a valence state could
  void, found by EC4 inside the d block and by EC3 outside it. Its gate moved one published
  conclusion: 72 % of item BT5's solvation shells had carried a spurious net charge of +1, and
  correcting it cost BT5 its headline interval on random folds.


The order inside a part follows the dependencies: nothing in C or E is judged without the protocol
of C1 and the intervals of rule 4; D6 and E6 wait for B4; E3 waits for E2 and the topomer rule; E11 waits for the landmark features of B6 and the COMPAS tables of PBH1, and its gate (c) for the fragment libraries of E3 and MC7;
F2 needs the GP view that B4 makes the default; E8 and E9 are judged on the classification sets
of E4 and E9 reuses the Newton step of the Laplace classifier, E10 waits for both because its
screening gate needs a classifier to compare with; D9 waits for D4 and, with D10, for the
verdict of D8; in part I the substituent items wait for the topomer rule E3 measured, MC9 for
the variance field of D10, MC10 for MC5 and MC9 together, and MC11 for the panel data of MC4. F6 needs the cosine of F3 to compare the two co-fields of a component, and the features of B6 to run on a set large enough for the question to matter.

## What is not planned

* **Neural networks on fields as the model.** A 3D convolutional network on a field grid gives up
  the closed-form kernel, the co-field and the exactness of the Shapley values at once. The
  nonlinear kernel layer and the Shapley decomposition already cover the case where a linear
  model is not enough. The one exception is E11, where a network is trained on the closed-form
  kernel distance and the activity model stays the kernel model; a network that replaces the
  model is still not planned.
* **A web service.** The program is a desktop application and a library; serving it is a different
  project.
* **General docking.** The pocket placement in `cmfqsar/docking.py` exists to pose conformations for
  a field model, not to compete with docking programs; C3 uses it as a prior and no more.

## Risks

* **Breadth.** Twenty-nine modules and one author. Rule 5 is the control: a feature that cannot be
  measured is documented as a display tool or removed, and the test count rises with every module
  that stays.
* **Data for the alignment work.** The FEP sets are the only series with a crystal pose for every
  ligand, and their activity ranges are narrow. Congeneric series from PDBbind with several
  structures per series are the next source and should be collected during A3.
* **The confidence criterion may not be enough.** C2 to C4 may show that confidence alone cannot
  pose a flexible molecule without a pocket. That is a result, not a failure, and the alignment-free
  route of C5 and the diagnosis of C6 are the plan's answer to it.
* **Dependencies.** ORCA is the serial build and xTB is not yet in the tool chain; RDKit's MMFF set-up
  alters aromaticity flags in place, so every new module that optimises geometry must re-sanitise, as
  the conformer generator does.
* **Data for the medicinal-chemistry items.** Part I is limited by data and not by code. Four of
  its eleven items need a set the repository does not hold: enantiomeric pairs with two
  potencies (MC3), one series with a potency and an off-target activity (MC4), a
  site-of-metabolism set (MC8) and pairs of a flexible compound with its restricted analogue
  (MC9). The control is the order: MC1 and MC2 are measured on the Sutherland sets that are
  already in place, so the part returns a result even if no new set is found.
* **Metals and small series.** EC4 asks RDKit to hold coordination complexes it was not built
  for, and the catalyst series behind it are dozens of compounds with turnover frequencies that
  differ between laboratories by the factor the model is meant to explain. The control is the
  order: the loader and the parameters first, measured on the geometry alone (does the series
  load, align and give a steric kernel that separates the known chemotypes), then one tabulated
  series with GP intervals, and the vector kernel and anchored points only if that series shows
  signal. A q² on twenty catalysts without its interval is not reported.
* **Trajectories cost more than they may return.** D8 needs simulations that take longer than
  every benchmark in the repository together, and the fourth-dimension verdict says that ensembles
  have not helped so far. The control is the order: the reader first, the measurement on one set
  second, and the two new fields only after the measurement; an unconverged trajectory gives a mean
  field with sampling error that would look like chemistry, so D8 reports the block-averaged error of
  the mean field next to the q² interval.
