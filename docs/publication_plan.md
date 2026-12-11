# Publication plan for the CMF implementation

*Drafted 20 October 2026, revised 22 October 2026, rewritten 27 October 2026 after the results of
the development plan's parts B to I, and revised 31 October 2026 after the medicinal-chemistry
items, the trajectory and hydration-site studies, the cheap quantum stage, the local-kernel
comparison with SOAP, the COMPAS-1 pilot and the lithium-hop model, and rewritten on 6 November
2026 so that the periodic capability leads the plan instead of sitting inside one long section.
It was revised on 14 November 2026 after the spectra, the chain from a model to a battery cell
model, the electrolyte items and the hop barriers on DFT labels: two new papers (23 and 24) and
new results for papers 1, 3, 4, 8, 10 and 17. It was revised again on 11 December 2026, after
the question whether a study built on this method could be published in a journal of the first
rank (Science, Nature): a section on venues now opens the plan, the four weeks of items since
14 November are assigned to papers, paper 19 is counted, and three papers were added (25, when a
field carries more than a count; 26, four physical properties; 27, polymers). The plan names what each
paper takes from the repository, what it still needs, which journal it is aimed at, and in which
order the papers are written. File references point at the material a paper is written from. The
companion document, `docs/development_plan.md`, says what gets built; this one says what gets
written.*

## Where the papers can go, and what a journal of the first rank would need (11 December 2026)

The question was asked on 11 December 2026 whether a study built on this method could be
published in Science or Nature. The answer decides the venue column of the table below, so it is
written here in three parts: what the record supports, what a reviewer at such a journal asks
first, and the three routes by which a paper of that rank could come out of this repository.

**What the record supports.** Science and Nature publish discoveries, not methods. A method paper
reaches them only when the method is the step that makes a result possible which chemists outside
the subfield care about, and that result is confirmed by experiment. The record of this repository
is a method measured on about 200 benchmarks. Where it stands against the strongest published or
measured method on the same task:

| Task and set | Field kernel | Strongest other method | Where |
|---|---|---|---|
| HOMO-LUMO gap of 8,678 benzenoids (COMPAS-1D) | 0.11 eV with ring fields; 0.029 eV with a network trained on the field vector (ND1) | 0.011 to 0.015 eV, equivariant networks (Weiss et al.) | `results/compas/`, `featuriser/` |
| Highest phonon frequency of 1,265 crystals (Matbench) | 92 to 97 cm⁻¹ | 29 cm⁻¹, the best graph network | `matbench_phonons/` |
| Formation energy of perovskites (1,500 of 18,928 cells) | 0.38 eV per cell | about 0.03 eV, the leaderboard | `periodic_overlap/` |
| Defect energies on one lattice, 5,933 cells per material (2DMD) | 1.9 and 4.4 meV per site | 2.6 and 4.8 meV, a sparse graph network, on another split | `2dmd/` |
| Lithium hop barriers from DFT, 1,652 hops (nebDFT2k) | 0.212 eV, a forest on the field rows | 0.25 to 0.29 eV, published structure-to-barrier models; 0.07 to 0.11 eV for potentials that run the elastic band | `nebdft/` |
| Hydrogen on the sites of 1,928 alloy slabs (EC12) | 0.216 eV | 0.098 eV, a SchNet-type network trained here; 0.174 eV, properties of the neighbour shells | `alloy/` |
| Micrographs of ultra-high-carbon steel | 0.61 | 0.87, a pretrained convolutional network | `microstructure/` |
| Glass transition of 7,316 polymers (PL1) | q² 0.782 | 0.903, a kernel on ECFP4 fingerprints; 0.844 published | `polymer_tg/` |
| Eight Sutherland series, 66 to 361 molecules each | mean test R² 0.452 (the field model of ND14a) | 0.056, a 3D transformer; 0.356, the neural device | `transformer3d/`, `featuriser/` |

The pattern is the same in every row. On sets of thousands of samples a trained network is three
to ten times more accurate than the kernel. On series of a few hundred molecules the kernel is
ahead and the networks fail. And in seventeen items since October (paper 25 lists them) a single
number or a short count of the surroundings matched the field. That record supports claims of the
kind J. Chem. Inf. Model., J. Comput.-Aided Mol. Des., JACS, Chem. Sci. or Nature Communications
publish, and the table below places each paper there. It does not support a flagship claim,
because "level with the specialised methods inside one framework, and readable" does not answer
the question a reader of Science or Nature asks, which is what can now be done that could not be
done before.

**What a reviewer at a journal of the first rank asks first, and where the answer stands.**

1. *How does it compare with equivariant networks and pretrained models?* Measured in four places
   (COMPAS-1D, the alloy slabs, Matbench, the hop barriers) and lost in three of them on the large
   sets. A paper that leaves this comparison out is returned by the editor.
2. *Is the target measured?* In the materials and electrochemistry papers (14, 17, 21, 22, 24)
   most targets are computed, and two carry a stated offset. The measured targets are the molecular
   series, the physical properties of paper 26, the Hammett constants, the enantioselectivities,
   the glass transitions and the critical micelle concentrations.
3. *Does it hold outside the author's own benchmarks?* Yes where a public split exists: LiTraj,
   nebDFT2k, the OPERA test sets, the SurfPro test set, the Denmark and Buchwald-Hartwig splits.
4. *What is now possible that was not?* The co-field of a crystal, a surface and a spectrum; a
   design loop whose number is where the best candidate lands; a kernel that makes a hop, a site,
   a spectrum or a mixture of solvation shells one sample. Each is a capability, not yet a result.

**Three routes to a paper of the first rank, in decreasing order of realism.**

1. *A closed loop with experiment.* The method proposes compounds or materials, a laboratory makes
   and measures them, and the prediction holds where the standard models fail. This is the standard
   form of a Science or Nature paper in this field, and it is the only route that does not depend
   on winning a benchmark. Three candidates are in the repository, and each needs a partner
   laboratory and about a year:
   * The A2BB'O6 prototype space of item M11: 140,608 candidate cells, none computed, a generator
     and a loop that reached the best cell of a perovskite pool in a median of 8 calls with a cheap
     oracle (`results/prototypes/`). The loop would run on a DFT oracle and the best cells would be
     made. Partner: a solid-state chemistry group.
   * A chiral phosphoric acid designed in the frame of its own reaction centre (paper 20): the
     co-field says where bulk helps and where it hurts, and no published descriptor of that series
     can draw it. The designed acid would be made and its enantioselectivity measured. Partner: an
     organocatalysis group. ACS Catalysis asks for this; Science would ask for the designed catalyst
     to outperform the known ones.
   * An electrolyte solvent chosen for its desolvation energy (items BT4 and EC7) and measured in a
     cell, with the tolerance stage of items BT9 to BT12 saying in advance which prediction the
     cell can use. Partner: a battery laboratory.
   This route is where the features that only this method has (a frame given by rule, a readable
   co-field, a design loop, calibrated intervals) are the enabling step and not one more descriptor.
2. *A law found without supervision.* Kernel canonical correlation of structure and spectrum found
   the Hammett constant without being given it (item SP3, `results/spectra_bridge/`). Extended to
   several reaction families and several laws (Taft's inductive and resonance constants, solvent
   parameters, the Tolman electronic parameter from the carbonyl stretch of a complex), on measured
   spectra (the Chemotion set, 1,912 compounds with structures) and not only computed ones, and with
   the recovered quantity checked against the measured constants, this becomes a statement about
   what a spectrum encodes. Venue: Nature Chemistry, Nature Communications or JACS, not the flagship.
3. *When does a field carry information beyond a count?* The repeated finding that a count, a
   composition, an accessible area or one textbook number matches the field is itself a result of
   broad interest, and the conditional dependence test (`results/hsic/`) makes it a method. This is
   paper 25. Its ceiling is Nature Machine Intelligence or Nature Computational Science, because it
   is a methods paper with a mostly negative verdict.

**What this does to the plan.** No venue in the table is raised on the record as it stands. The
methodological account goes where the table says. Route 1 is a track beside the tiers and not a
tier, because it waits on a partner; the first step is to name the partner, and the three
candidate loops are listed so that the conversation can start from a number. Paper 25 moves into
the second tier, because it is the one paper of broad interest whose material is in hand. Route 2
is the open half of paper 23 and is written there.

## What leads this plan (6 November 2026)

This program has made two contributions and not one. The first is the molecular method: closed-form
kernels for every field type, the co-field with its error bar, and the checks around a q2, measured
on 86 series. The second is that the same method now describes **periodic structures** -- crystals,
surfaces, defect arrangements, migration paths and single sites. No earlier CMF paper covers it,
and it is the larger step, because it carries the method to objects that have no molecular boundary
and no shared frame, and it keeps the co-field, which is the part a reader can look at.

The materials results are therefore three papers and not one long section:

* **Paper 14** states the capability: what a field of an infinite solid is, the two kernels it
  gives, and the objects it turns into samples.
* **Paper 21** is where the capability is measured against the methods a materials reader knows:
  the defect arrangements of 2DMD, the one set where the frame is free.
* **Paper 22** is the boundary: on which electrochemical targets the arrangement of the atoms
  beats their composition, and on which it does not.

Papers 16 and 17 stay separate because each has a claim of its own, a frame given by rule for a
planar series and a migration path as the sample. The three diagnostics that came out of the
electrochemistry items move to paper 3, the paper about what decides a model: the kernel
correlation that says in advance whether a new field can help, the anchored-column result that
looks like the same test and is a selection effect, and the pose-dependent score that must be
reported at a pose the method can produce.

## What changed since 14 November

Four weeks of work, about 410 commits, and most of the items of part H measured: the development
plan stands at 188 items, 177 finished, 10 partly and 1 open. Three papers were added, paper 19
is counted, and the rest of the month goes into the papers that exist.

* **Four physical properties and a surfactant property (16 to 18 November, paper 26).** logP
  (SangsterLogP and Huuskonen), water solubility (Delaney and AqSolDB), the normal boiling point
  and the vapour pressure (OPERA, with their published test sets) and the critical micelle
  concentration (SurfPro, 1,203 train and 140 test). The rotation-invariant field kernel beats the
  refitted increment scheme it generalises on every one (logP against clogP +0.042 to +0.060 in q²,
  solubility against ESOL +0.055 to +0.12, boiling point against Joback), and with eight plain
  descriptors it equals the published OPERA models on their test sets (boiling 0.957 and 17.4 °C
  against 0.93 and 22.1 °C; vapour pressure 0.921 and 1.00 against 0.92 and 1.00) while keeping the
  extrapolation to the eChemPortal sets that the increment combinations lose (`results/logp/`,
  `solubility/`, `boiling/`, `vapour/`, `cmc/`). On the vapour pressure the eight descriptors alone
  are ahead of the field; on the micelle concentration with series held out the five field totals
  win (0.613 against 0.413 for the descriptors).
* **The count as the reference, measured across the program (paper 25).** Protein stability (items
  PP2 to PP6): the accessible area of the residue beats the field of its surroundings by +0.061 to
  +0.072 in q² under every hold-out, the field equals a count of the atoms around the site, and the
  steric co-field, which is real (split-half r +0.84 against +0.04 for a shuffled null), says why the
  area beats a sphere count; on the SKEMPI binding set no field beats the buried area
  (`results/site_fields/`, `new_proteins/`, `site_cofield/`, `binding/`). Metal particles (NT2 to
  NT7): a linear regression on neighbour counts in four lattice shells reaches q² 0.994 on the
  energy of 150 particles against 0.91 for the kernel, while coordination and exposure fields win on
  the energy per atom with geometries held out (8.3 against 14.8 meV) and on 2,090 adsorption sites
  of 48 particles (0.929 against 0.902) (`results/particles/`, `shape/`, `core_fields/`,
  `particle_sites/`). Carbon nanotubes: the textbook law in the inverse diameter reaches 0.953 on
  the gap, the fields 0.885 to 0.924 (`nanotubes/`). Alloy slabs (EC12): properties summed over the
  neighbour shells beat every field on hydrogen and hydroxyl sites, and a SchNet-type network beats
  both (`alloy/`). Porphyrins (EC11): no field kernel beats the Hammett regression (`porphyrin/`).
  Melting points of 665 molecular crystals (M8): eight descriptors 0.704, the molecule's field
  0.654, the periodic field 0.28 (`molcrystals/`). Carbon 1s binding energies (LP6): the local field
  with two tight-binding numbers reaches 0.30 eV on the published evaluation set, level with the
  published network (0.33), and a count of bonded neighbours with the same two numbers reaches the
  same (`xps/`). Peptide mimetics (MC10): the heavy-atom count 0.720 against 0.596 for the masked
  score (`mimetics/`). Crown ethers and cryptands (SC5): ring counts beat the fields on the potassium
  constant, and the fields win on the sodium-potassium selectivity with families held out (+0.320
  against -0.111) (`crowns/`). The conditional dependence test (`hsic/`) is the tool that asks the
  question in one step: given the count, does the activity still depend on the field? It has 5.2 %
  false positives with exact strata and 84 % power at a field signal of 5 % of the variance, where
  the comparison of two models has 2.5 %.
* **Polymers (items PL1 to PL6, paper 27).** A repeat unit built as an oligomer makes a polymer a
  sample. On 7,316 glass transitions the field with counts equals the published model (+0.001 to
  +0.009) and a fingerprint kernel is best (`polymer_tg/`); on gas permeability with polymer groups
  held out the field adds +0.059 to +0.084 over the bond-count model, and the gain is the typing of
  neighbours within 3 Å, not the packing (`polymer_packing/`, `polymer_permeability/`); the periodic
  chain is worse than the trimer everywhere (`polymer_chain/`), copolymers as an ensemble of local
  environments gain on the electron affinity only (`copolymers/`), and ladder polymers did not meet
  their gate.
* **The neural items (ND1 to ND14, E11; paper 19, now counted).** Sixteen items, nine of which did
  not meet their gate. The ones that did: a network trained on the field vector joined with the
  device's collectors reaches 0.029 eV on COMPAS-1D (ND1); a network on the atoms that learns the
  field amplitudes lowers the kernel model from 0.114 to 0.085 eV (ND14a); a plain transformer on
  the atoms reaches 0.032 eV, and a copy that never sees a coordinate 0.026 eV, so the three
  dimensions are not what it learns (ND4d); a pose network places 95 % of generated conformations
  within 0.5 Å of the best rigid placement for proteins seen in training, and fails for a new
  protein (ND6); a Gaussian kernel as one more view, weighted by the evidence, equals the searched
  Gaussian layer on eight property sets (`gauss_view/`). On the eight Sutherland series every
  trained model is behind the field model (mean test R² 0.056 for the transformer against 0.452).
* **Kernel mean embeddings as the theory section (15 and 16 November).** The manual states that a
  field is the kernel mean embedding of its atoms, with the literature read for it; the four tools
  that follow are measured and assigned: kernel herding, a few molecules that stand for many, gains
  no accuracy as a training-set design and is kept for landmarks (`herding/`; paper 12); the
  conditional dependence test (`hsic/`; papers 4 and 25); the expected field at an activity and the
  pattern map, whose split-half correlation is +0.73 against +0.52 for the co-field (`cme/`;
  paper 7); weighted conformal intervals under covariate shift, 91 % coverage where the plain rule
  gives 86 % and 19 to 26 % narrower intervals (`shift/`; paper 8); random Fourier features of the
  field kernel, grid-free and unbiased, as a build option (`rff/`; paper 1).
* **The electrolyte simulations (items BT8 to BT13, paper 24).** BT8 is a slab generator whose
  machine-learned potential carries an offset of -0.1 to -0.33 eV against a reference far above the
  slab (paper 14). BT9 ran the 18 boxes that were not diffusive at 4 ns for 20 ns and both verdicts
  stay (rank correlation 0.82, level 0.76); its temperature pilot gives an activation energy of
  31.6 kJ/mol against 18.0 measured, so the gate is not met (`diffusion/`). BT10, the transference
  number, scatters by 0.136 at 4 ns and six boxes of 30 ns are prepared. BT11, the thermodynamic
  factor, reaches 0.49 of the measured value from 1.1 mol/L and weaker charges keep raising it; the
  gate is not met. BT13 part (a) tested the hop model's domain on the LIBE potentials with families
  held out, gate not met, and the check against measured onsets is not decided (`interphase/`).
* **Two more frames that did not pay (paper 2 and paper 20).** The continuous reaction field
  (PO3), a reactant and its product as one set of fields: with the counts and difference
  fingerprints it beats the counts and fingerprints by 0.019 to 0.035 in q² on both public sets,
  the unit-length variant that led on the first set was behind on the second (a selection after the
  fact, caught by declaring it), and the published level on Cyclo-23-TS (2.70 kcal/mol) is below
  ours (3.00) (`reactions/`). A slab generator and a DFT grid field (M9): the overlap of two
  electron densities on a grid beats the same grid fitted on the atoms (+0.216 in R²), and a ridge
  regression on the total energy of the same DFT run beats the grid (+0.940 against +0.825), so a
  grid field costs one DFT run and is never the cheap predictor (`gridfields/`; paper 14).
* **Items already written into their sections before this revision:** NT10, NT12, MC10, M16, EC9
  and the BT13 tolerance stage (paper 14), SC4 (paper 13), the second enantiomer reading of MC3
  (paper 4), and the repaired BT11 and BT9 numbers (paper 24).
* **Software (paper 1):** 146 modules, 36 subcommands, about 3,800 tests, 32 tutorials with figures,
  203 registered benchmarks; the program runs on Linux and in a window under WSL (G5, partly done).
  The formulation quantities a predicted binding constant gives (SC2) and the polymer builder are
  new commands.

## What changed since 6 November

Eight days of work, two new papers, one paper that lost its main limitation, and a set of
repairs that changed numbers in five others.

* **A spectrum is now a sample (items SP1 to SP6, paper 23).** A spectrum is a field on one axis,
  and its kernel has a closed form. It predicts a property where the spectrum holds the cause:
  the computed infrared spectrum of 189 benzoic acids predicts the measured Hammett constant at
  q² +0.809 with whole substituents held out, +0.111 [+0.023, +0.244] above the five fields
  (`results/spectra_ir/`). It fails where the spectrum does not hold the cause: an X-ray powder
  pattern predicts the highest phonon frequency of 1,265 crystals at 294 cm⁻¹ mean absolute
  error, against 324 for the mean and 98 for the composition (`results/spectra/`). Both outcomes
  were stated in advance by the *target alignment*, the correlation of the kernel with the
  products of the targets, which needs no fit. A spectrum also links two calculations of one
  molecule: the spectrum from one density functional (B97-3c) finds its own acid in a library
  from another (r2SCAN-3c) in 99.6 % of the queries, against 42 % for the tight-binding method
  GFN2-xTB, and kernel canonical correlation of structure and spectrum finds the Hammett constant
  without being given it (`results/spectra_bridge/`). On measured spectra a kernel of the slopes
  finds the second measured spectrum of the same compound first in 87.6 % among 1,912 compounds
  (`results/spectra_measured/`); a measured spectrum against a computed library puts the right
  compound first in 32.3 % of 230 candidates with B97-3c and in 11.3 % with GFN2-xTB, which is a
  short list and not an identification (`results/spectra_computed/`). On the three standard
  chemometric tasks the kernel equals PLS (partial least squares regression): the amounts in
  mixtures (`results/mixtures/`), the classes and quality of honeys and olive oils from
  fluorescence maps (`results/fluorescence/`), and the transfer of a calibration between
  near-infrared instruments, where the gain comes from centring each instrument and not from the
  kernel (`results/calibration_transfer/`).
* **A vibrational band as a target on an atom (item SP2, paper 10).** On the quantum-optimised
  geometries of the 189 acids the local field reaches q² 0.976 on the carbonyl band, and a linear
  regression on the C=O bond length alone reaches 0.973: the optimisation that gives the band also
  gives the length. On force-field geometries the fields reach the linear regression on the
  Hammett constant with separate equations for meta and para, and do not pass it
  (`results/band/`).
* **The chain from a model to a battery cell model (items MS1, MS8 and MS9; papers 8 and 24).**
  MS1 gives every prediction a standard deviation in activity units and checks it: on eight
  Sutherland sets the root mean square of the standardised errors (z rms; 1 is ideal) is 1.02 on
  the folds and 1.05 on the test sets, and a rule sends the predictions that are too uncertain to
  a more expensive method (`results/surrogate/`). MS8 carries predicted hop barriers into the
  activation energy of 13 disordered lithium conductors: the intervals are about 1 eV wide, and
  the barrier model trained on DFT labels does not carry over to these conductors (correlation
  +0.09 with their bond-valence barriers, against +0.84 in training) (`results/conductors/`).
  MS9 hands a battery cell model (PyBaMM, the published Chen 2020 cell) a parameter set with an
  interval on every predicted parameter. All deviations are calibrated (z rms 0.98 to 1.07), and
  the gate is not met: the interval of the Bruggeman exponent misses the published capacity
  curve, and the voltage, not the diffusion, decides most of the spread. The error of the
  cathode diffusivity is a bias, not a spread: a narrower interval around it closes on the wrong
  capacity (`results/cellmodel/`). Against two measured electrolytes the predicted conductivity
  holds the measured capacity in 8 of 8 conditions (CALiSol) and in 6 of 8 (Landesfeind and
  Gasteiger 2019, all four transport parameters measured). The same scheme with a field model in
  every channel runs and stays calibrated, and the field models have the larger error in three
  channels of four (`results/cellmodel_fields/`).
* **The electrolyte parameters a cell model reads (items BT9 to BT12, paper 24).** A tolerance
  stage was run first: how far may each parameter move before the capacity moves by 5 %? The salt
  diffusion coefficient is needed under every condition (the tolerated factor at 298 K is 0.32
  at 1C to 0.83 at 2.5C on the low side); the transference number and the thermodynamic factor
  only in cold cells; the activation energy of charge transfer only in cold cells and to about
  15 kJ/mol. BT9 simulates the electrolyte by molecular dynamics at the six concentrations of the
  measurement. With the ion charges scaled by 0.7 and the length of the run corrected for, the
  salt diffusion coefficient is 0.35 to 1.07 of the measured one and within 10 % at 4 of 6
  concentrations; as simulated it is within 10 % at none, so gate (a) is not met, and yet the
  cell at 298 K tolerates the simulated values up to 2C (`results/diffusion/`). BT12 collected
  92 measured activation energies from 16 studies, each read in its own paper. For a carbonate
  electrolyte the mean per electrode is enough. Across solvents, a linear regression on the
  computed binding energy of Li⁺ to one solvent molecule gains 7.6 kJ/mol [+0.2, +13.2] over the
  mean of the series for solvents with one donor atom, and nothing when the two chelating solvents
  are included. The table cannot separate a field model from that regression, so none was built
  (`results/charge_transfer/`). Part (b) of item BT13 (`results/film_phases/`) tested the hop
  model on five vacancy hops of LiF, Li₂O and Li₂CO₃ calculated with VASP: the root mean square
  of z is 0.89 (the gate said inside the domain at 1.5), the mean absolute error 0.29 eV, and the
  rank correlation of the five barriers −0.10. The paper has to say that the test is weak.
* **The hop barrier on DFT labels (paper 17).** On the public LiTraj set (1,801 hops, bond-valence
  labels) the kernel reaches q² +0.600 and a random forest on the same rows +0.742, or +0.844 with
  the rows before normalisation, against +0.94 published on 96,849 hops: the distance is the
  fitting method, not the description (`results/litraj/`). On the nebDFT2k set (1,652 hops with
  DFT barriers) the forest on the invariant field rows reaches 0.212 eV mean absolute error on the
  published test part, against 0.25 to 0.29 eV for the published models of the same kind and
  0.40 eV for the M3GNet network; the linear kernel reaches only what the bond-valence barrier
  alone gives (`results/nebdft/`). Item M15 measured what the cosine normalisation removes:
  keeping the length of the row gains +0.144 in q² on hop environments and costs 0.043 on a
  molecular set (`results/rowlength/`, `colweights/`).
* **Handedness read at the stereocentre (item MC3, paper 4).** 3,834 pairs of enantiomers from
  ChEMBL, both measured in one assay. A model without handedness channels must give both members
  the same value, so its share of correctly named eutomers (the more potent member) is exactly
  50 %. Channels from the stereocentres name the eutomer in 59.1 % [56.3, 61.9] of the 1,144
  pairs that differ by one log unit or more; channels from the other centres give 51.8 %, which
  is chance. They do not improve the prediction of the potency itself (`results/enantiomers/`).
* **Three screens that close questions.** A Mexican-hat wavelet kernel at four scales correlates
  0.980 to 0.998 with the Gaussian kernel and changes q² by -0.05 to +0.05 (`results/wavelet/`;
  paper 3, as a third case of the kernel-correlation test). For 657 point mutants of a protein,
  in the frame of the mutated residue, the field of the surroundings with the difference field
  reaches q² +0.311 with positions held out, and a count of the atoms around the site with three
  columns of the substitution reaches +0.300 (`results/mutants/`; paper 10). For microstructures
  the autocorrelation kernel equals a Gaussian process on principal components from 100 samples
  on, and on micrographs of ultra-high-carbon steel a pretrained convolutional network wins, 0.87
  against 0.61 (`results/microstructure/`; supplementary material of paper 14).
* **Repairs that changed numbers.** SF5 groups had been built wrongly in three places (the
  Hammett set, a Denmark catalyst and four enantiomer pairs); a new test reads every example
  structure file (318 files, 31,746 records) and found three causes of wrongly built
  structures. The frameless route of `cmf diagnose` had searched a parameter it does not have,
  and its guard against columns that leak the activity was redesigned; its advice now gains
  +0.058 [-0.048, +0.225] in q² per set, and the gain rests on one set. The evidence of kernels
  of different scale is now compared with the ridge searched relative to the scale. The
  corrected numbers are in papers 2, 3, 4, 9 and 20.
* **Software (paper 1):** 115 modules, 32 subcommands, more than 3,000 tests and 13 tutorials;
  the newer tutorials cover a substituent constant, a catalyst series, a metal complex, a
  spectrum as the sample, a mixture, a surface, a hop in a crystal, and the choice of a route
  before modelling.

## What changed since 27 October

Four days of work, 65 commits, and three new papers:

* **The medicinal-chemistry items of part I are measured** (MC1 to MC11), and most of them did
  not pass their gate. What passed: the co-field weighting ranks the measured activity difference
  of matched pairs better than a fingerprint distance (`results/bioisostere/`); tying an
  anti-target to a potency costs the potency nothing and puts the difference co-field at the basic
  nitrogen (`results/antitarget/`, the H3/hERG series of `examples/antitarget/`); a masked co-field
  recognises active molecules of a scaffold the model never saw (`results/maskedmatch/`); the
  cheap similarity filter is as good as the posterior rule for a batch of ten (`results/batch/`).
  What did not: a transformation does not carry its effect across series
  (`results/transformfield/`), a field score cannot say what to grow a fragment into
  (`results/fraggrow/`), the variance field does not score a ring closure (`results/restriction/`),
  the two-objective loop puts the compounds the authors made in the worse half
  (`results/designloop/`), and the local field finds a metabolic site next to the count, not
  instead of it (`results/metabolism/`).
* **The fourth dimension is closed.** A trajectory in the crystal site does not beat the crystal
  pose, with one reading fixed in advance (`results/md/`); the water as a field helps at none of
  sixteen definitions of a hydration site, and the pre-registered tests of the site definition
  failed on three sets (`results/solvent/`); where the pose is not known the ensemble is worse,
  not better. With the conformer and protonation results this is now a paper, not a note.
* **A cheap quantum stage over every series** (GFN2-xTB, 0.25 s a molecule against 360 s for
  ORCA): 7 of 52 series are helped beyond the interval and 1 is made worse (`results/xtb/`).
  Kernel canonical correlation says why so few: what the reactivity fields know about the activity
  is the part of them that shape and charge already contain (`results/kcca_quantum/`).
* **What the field sees that a fingerprint does not**: on the Sutherland sets the part of the
  field a fingerprint does not contain predicts the activity at q² +0.16, the part it contains at
  +0.48 (`results/kcca/`). The contact profile with the pocket is not a predictor on its own
  (`results/kcca_pocket/`).
* **Four learners measured and none replaces the ridge**: kernel PLS ties it in cross-validation
  and is behind it on the test sets (`results/kpls/`);
  kernel Fisher discriminant analysis gains no accuracy and is kept because it is the classifier
  that has a co-field (`results/kfda/`); kernel logistic regression ties the GP classifier and no
  classifier beats the base rate on calibration (`results/klr/`); molecules without an activity
  do not help, and measurably hurt on two sets (`results/lapkrr/`).
* **The local kernel against SOAP** on 5096 carbons: the two-point kernel 8.8 ppm, SOAP 5.7, the
  three-distance autocorrelation with the fields as channels 5.5 (`results/soap_gate/`,
  `results/triangles/`); the error is flat from about 800 molecules, so the model is limited by
  its representation and not by data.
* **COMPAS-1**: the HOMO-LUMO gap of 8,678 polybenzenoid hydrocarbons in a frame given by rule,
  with ring-centred fields, test R² 0.87 and positive R² on size extrapolation where every
  representation without a ring field is negative (`results/compas/`, `REPORT.md` there).
* **The lithium hop**: 1732 symmetry-distinct hops in 472 lithium oxides, the barrier from the
  field around the path with the rotation about the path averaged in closed form, q² +0.65
  against +0.49 for the counts (`results/hops/`); partial occupancy as the exact mean field.
* **Surfaces**: a molecule posed on a surface by rule, without the slab, gives q² about 0.3 on
  the benzimidazoles and 0 on the quinolines; the rest of the earlier number was the relaxation
  telling the model which molecules it had bound (`results/fe110/`). Paper 14 states that.
* **Software**: 92 modules, 31 subcommands, 1618 tests; a supported interface of nine names with a
  test that holds their signatures; the low-rank path fits in the space of the landmarks with the
  co-field intact and saves as a model (`results/lowrank/`); project files and undo in the
  application; readers for trajectories.
* **Paper 6 is extended to five scaffold nodes and across chemotypes**
  (`examples/corrosion_fe110/potency_reliability.py`): between different first authors the spread
  of one compound's potency is 1.17 units on the benzimidazole node, 1.19 over five nodes and 1.19
  across chemotypes, so the ceiling of q² 0.6 for pooled node medians is a constant of the
  literature, not a property of one node. A third node with a UMA run is not needed.

## What changed since 22 October

The 22 October plan had eight papers, five of them waiting for runs. Those runs are done, and
the five days since produced results that the old plan had no place for:

* The frameless kernels have a measured verdict on their own ground: seven cyclodextrin tables
  with no scaffold, where the alignment-free kernel beats the aligned one on six of seven
  (`benchmarks/results/cyclodextrin/`); the `cmf diagnose` recommendation checked on sets whose
  answer is known (`results/diagnose/`); handedness, which the signed channels cannot carry
  between molecules and a stereo-centre descriptor can (`results/chirality/`).
* Two kernels that leave the molecule behind: the periodic autocorrelation of a crystal, measured
  on Matbench phonons (`results/matbench_phonons/`), and the in-plane invariant kernel of an
  adsorbed molecule, measured on 72 benzimidazoles and 63 quinolines relaxed on Fe(110) and on
  OC20's DFT energies (`examples/corrosion_fe110/`).
* A target that belongs to an atom: 13C shifts predicted from the field around the carbon
  (q² +0.97 against +0.85 for the atom-centred count), carboxylic acid pKa where the same
  construction gains nothing, and a co-field around one aromatic carbon that reproduces the
  substituent-increment tables (`results/local/`, `results/local_cofield/`).
* Several endpoints on one kernel: the selectivity co-field, two cyclodextrin cavities, seven
  hosts with one never measured, and the AMPA/glycine set of the 2003 J. Med. Chem. paper
  on which the selectivity field was first proposed (`results/multitask/`, `two_endpoints/`,
  `tasks/`, `selectivity/`).
* The uncertainty tools measured: conformal intervals that hold their coverage where the
  Gaussian-process variance does not (`results/conformal/`), which estimate identifies a bad
  prediction (`results/errorpred/`), ranking by a confidence bound (`results/bound/`), the
  evidence as a selector of hyper-parameters (`results/evidence/`, `perfield/`, `mixing/`).
* Screening against measured inactives on LIT-PCBA, where every one-class field description
  loses to a fingerprint and the kernel used with the inactives as unlabelled data draws level
  (`results/screening/`, `fusion/`).
* The interpretation tools measured instead of only implemented: the error bar of a co-field
  (`results/cofield_error/`), the co-field pharmacophore as a query (`results/query/`), the
  co-field cosine as a map of SAR transfer (`results/transfer/`), and three series worked
  through with pockets (`results/cases/`).
* Which molecule to make next: six acquisition rules on the Sutherland sets
  (`results/active/`), the substituent design loop (`results/design/`), the same loop on a table
  without a scaffold (`results/guest_design/`).
* Negative results that close questions: protonation ensembles (`results/protonation/`),
  increments fitted to the data (`results/increments/`), the Am/Eu quantum stage
  (`results/am_eu/`), atoms with a direction (`results/anisotropic/`), a one-body
  complementarity score against a cyclodextrin cavity (`results/host_pocket/`).
* The software side of paper 1 is in place: `pip install`, continuous integration on three
  operating systems (`.github/workflows/ci.yml`), a lock file, a data statement
  (`docs/public_3dqsar_datasets.md`), four tutorials that run in Colab, an HTML API reference,
  and one entry point that rebuilds every table (`benchmarks/run_all.py --manifest`).

What is still not in hand is unchanged: a public release with a DOI, and a medicinal chemist's
judgement of the case studies.

## Rules the plan follows

1. **A table appears in one paper only.** Several papers draw on the same series (the corrosion
   sets, the cyclodextrin tables, the Sutherland sets, the LIT-PCBA sets, the shift set). Each
   paper takes one question from a series and cites the others for the rest. The assignment below
   is the rule.
2. **Each paper has one claim that a reader can state in a sentence.** Results that do not
   serve the claim go to the supplementary material or to another paper.
3. **Negative results are reported with a positive control and an interval.** "Nothing helped"
   is not a paper; "this did not help, that did, and the data can resolve differences down to
   0.1 in q²" is. A gate that was set before the measurement and not met is reported as that.
4. **The repository is cited by DOI from the first paper on.** No paper is submitted before the
   release of item 0 below, and every table in a paper is produced by a script named in it.
5. **Three papers at a time at most**, since there is one author. The tiers below are the order.

## Item 0: the release

Before any submission: a public repository, a release tag, a Zenodo DOI, the package on PyPI,
the manual (`docs/CMF_manual.pdf`) as supplementary material, and a run of
`benchmarks/run_all.py` on a machine that is not this one, so the claim "the numbers reproduce"
has been tested once. The version is 1.0.0 in `cmfqsar/__init__.py` and `CITATION.cff`; the
release should carry the commit the manifest records. The supported interface of nine names
(`tests/test_stable_surface.py`) is what the release promises to keep.

**The steps are written out in `docs/release_checklist.md`, in the order that works** (2 November
2026). Done there: the manual names every benchmark and its PDF is current, the four data items of
unclear licence status are decided with the reason written down, `.zenodo.json` supplies the
archive's metadata, the package builds and passes `twine check` (1.6 MB source distribution,
993 kB wheel, neither carrying the examples), the name `cmfqsar` is free on PyPI, and
`.github/workflows/reproduce.yml` is the reproduction run: the benchmarks of 30 minutes or less
that need no outside file -- 66 of 104, 16.7 hours in seven groups -- each group measuring its
benchmarks again, rebuilding every table from its new result files and failing if one differs. **Released 7 November 2026.** The manifest was regenerated at the commit that carries it, with
nothing uncommitted, and the regeneration found eighteen result files of plan item M15 that an
additive patch had missed; the repository is public; Zenodo is connected; `v1.0.0` is tagged on
commit `65ffa08` and released with the manual attached; the archive has concept DOI
[10.5281/zenodo.24043660](https://doi.org/10.5281/zenodo.24043660), which papers cite, and version DOI
[10.5281/zenodo.24043661](https://doi.org/10.5281/zenodo.24043661), both written into `CITATION.cff` and `README.md`.
Two steps are left and neither blocks a submission that cites the DOI: upload to TestPyPI and
then PyPI, which needs the account token; and run the reproduction workflow and record in
`docs/public_3dqsar_datasets.md` which tables were reproduced elsewhere and which stayed here.

**The reproduction run had to be repaired first** (7 November 2026). The first run was green in
all four groups and had measured almost nothing: the scripts reused the result files the clone
carries, and the check that was meant to compare the tables ran after the step that rewrites
them. Both are repaired, a failing script now fails the run, the groups are computed from the
rule instead of written out by hand -- which had quietly left seven benchmarks out of every
reproduction run -- and the check now reports how far each table moved.

The second run, that night, measured for real: 66 benchmarks, 5 hours 14 minutes of runner time,
and red in all seven groups. Two groups stopped for want of a package the locked versions did
not install, five named a table difference, and the comparison itself turned out to see only a
part of what moved: 30 of the 66 tables moved and the check named six, because a script writes
its own table while it measures and the check was reading that file. `--check --against-commit`
compares every table with the one the repository carries instead. Step 7 of
`docs/release_checklist.md` records both runs table by table, `fluctuation` included, whose q2
on thrombin moved 0.302 to 0.278 on both runners because a runner generates other conformers.
What is left of the step is the reading of the 30 tables under rule 4.

## The papers

| # | Paper, with its one-sentence claim | Source material | Venue | Status |
|---|---|---|---|---|
| 1 | **Software paper.** A library, a tool and an application that give every CMF kernel in closed form, with co-fields, their uncertainty, and the checks around a q² | implementation, manual, tutorials, the three reproductions (`docs/benchmark.md` parts 1 and 2), speed and scale (`results/speed/`, `nystrom/`, `lowrank/`, screening in blocks), the supported interface | J. Chem. Inf. Model. (application note) or J. Cheminformatics | Ready to write; item 0 is done (v1.0.0, Zenodo DOI); 146 modules, 36 subcommands, about 3,800 tests, 32 tutorials, 203 registered benchmarks |
| 2 | **Hammett equation as a CMF model.** Substituent constants are a co-field around the ring, and resonance needs whole-molecule charges | `results/hammett/`, README "A field-based Hammett equation" | J. Phys. Org. Chem., J. Org. Chem. or J. Chem. Inf. Model. | Results done; three additions below |
| 3 | **Alignment, not the kernel, and not the learner or the hyper-parameters either.** On 86 series the superposition decides fifteen times as much as the kernel; the evidence chooses as well as cross-validation; kernel PLS does not beat the ridge; and the part of the field a fingerprint does not contain carries little of the activity | `docs/benchmark.md` part 3, `results/alignment/`, `evidence/`, `perfield/`, `mixing/`, `pharmfields*/`, `kpls/`, `kcca/`, `wavelet/` | J. Chem. Inf. Model. or J. Comput.-Aided Mol. Des. | Results done; a plain 2D baseline still needed |
| 4 | **Working without a frame.** The rotation-invariant autocorrelation kernel, the topomer rule and the diagnosis that says which route a series needs | README "Alignment-free, but geometry-aware", "Topomer fields", `results/topomer*/`, `diagnose/`, `chirality/`, `enantiomers/`, `structure/`, `corrosion/` (the frame columns only) | J. Comput.-Aided Mol. Des. or J. Chem. Inf. Model. | Results done |
| 5 | **Quantum-chemical fields in CMF.** They help on about one series in eight, a cheap semi-empirical stage finds which, and what they know about the activity is mostly what shape and charge already contain | `results/xtb/`, `kcca_quantum/`, `corrosion_qm/`, `cdft_kernels/`, `anisotropic/`, `am_eu/` (the quantum rows), Hammett cited from paper 2 | J. Chem. Inf. Model. or J. Comput. Chem. | Results done |
| 6 | **Corrosion inhibitors: what the literature data can support.** The pooled potency of a scaffold node is reproducible between laboratories (r 0.64) yet no model reaches a third of that ceiling, because the node is a set of series-specific trends with no shared scale; within one protocol fields and frontier-orbital descriptors are level, and a computed adsorption energy predicts nothing of inhibition; the protonation state is one state, not an ensemble | `examples/corrosion_fe110/` (the potency, mixed-model, leave-paper-out, descriptor-baseline, E_ads and reliability rows), `results/corrosion_hcl/`, `protonation/`, `examples/scaffold_tree_export.py` | Corrosion Science or J. Mol. Liq. | Results done on five nodes |
| 7 | **How much of a co-field is real, and what it can be read for.** The co-field has a closed-form error bar; masked by it, it is a usable pharmacophore, a map of SAR transfer, a bioisostere table and a scaffold-hopping score; a transformation read from it does not transfer between series | `results/cofield_error/`, `query/`, `transfer/`, `cases/`, `bioisostere/`, `maskedmatch/`, `transformfield/`, `kfda/` (the co-field rows), README "Three series, worked through", Shapley and field-difference sections | J. Chem. Inf. Model. | Results done; needs a chemist's judgement of the cases |
| 8 | **How certain is one prediction.** A standard deviation in activity units is calibrated on eight sets, conformal intervals keep their coverage, the GP variance does not, no estimate orders the errors well, no classifier beats the base rate on calibration, and molecules without an activity do not help | `results/conformal/`, `errorpred/`, `bound/`, `ranking/`, `klr/`, `lapkrr/`, `surrogate/` (the Sutherland rows), `cmfqsar/surrogate.py`, README "Chance, domain and uncertainty" | J. Chem. Inf. Model. or J. Cheminformatics | Results done |
| 9 | **Several endpoints on one kernel: the selectivity co-field.** Selectivity is a difference of co-fields; sharing helps only when the endpoints share molecules unevenly; an anti-target beside the potency costs the potency nothing and the difference co-field says where the two part; an endpoint nobody measured can be predicted from its neighbours | `results/selectivity/`, `multitask/` (method rows), `two_endpoints/`, `tasks/`, `antitarget/`, `designloop/`, `cmfqsar/multitask.py`; the 2003 J. Med. Chem. set and the H3/hERG set | J. Med. Chem. (perspective) or J. Chem. Inf. Model. | Results done |
| 10 | **A target that belongs to an atom.** The field around a carbon predicts its shift better than its atom-centred count and, with three distances, as well as SOAP; a frame around one atom gives a co-field that reads as a substituent table; the same construction finds a metabolic site beside the count and not instead of it, and on a vibrational band and on a protein site a bond length or a count matches the field | `results/local/`, `local_cofield/`, `soap_gate/`, `triangles/`, `metabolism/`, `band/`, `mutants/`, `examples/local/`, `cmfqsar/atomtargets.py`, `localenv.py`, `localalign.py`, `triangles.py` | J. Chem. Inf. Model., Magn. Reson. Chem. or J. Org. Chem. | Results done; a HOSE-code lookup is the reference in tutorial 29, a graph-network predictor is still wanted; the C 1s binding energies (LP6, `results/xps/`) are a third atom target |
| 11 | **Virtual screening with measured inactives.** One-class field descriptions lose to a fingerprint on LIT-PCBA; the same kernel with the inactives as unlabelled data draws level; four classifiers tie; the posing rule is half of any such figure | `results/screening/`, `fusion/`, `kfda/` and `klr/` (the accuracy rows), `examples/litpcba/`, `cmfqsar/pu.py`, the one-class and GP-classifier sections of the README | J. Chem. Inf. Model. or J. Cheminformatics | Results done; two targets only |
| 12 | **Which molecule to make next.** A confidence bound finds hits and a variance rule improves the model, and the two are different tasks; the substituent loop ranks held-out groups at ρ +0.4; a plate of ten needs only the cheap filter; and three questions the posterior cannot answer: what to grow a fragment into, whether a ring closure will pay, and which transformation to copy | `results/active/`, `design/`, `guest_design/`, `batch/`, `fraggrow/`, `restriction/`, `cmfqsar/design.py` | J. Chem. Inf. Model. or Mol. Inform. | Results done |
| 13 | **Host-guest binding without a frame.** Seven cyclodextrin tables, where the invariant kernel beats the alignment, names the group that enters the cavity, and a one-body complementarity score points the wrong way | `results/cyclodextrin/`, `guest_atoms/`, `host_pocket/`, `examples/cyclodextrin/`; the seven-host sharing cited from paper 9 | Phys. Chem. Chem. Phys., J. Phys. Chem. B or J. Incl. Phenom. | Results done; the crown ethers and cryptands in the frame of their cavity (SC5, `results/crowns/`) and the SAMPL hosts (SC4) are the second and third host families; the formulation quantities of SC2 are a display tool |
| 14 | **Continuous molecular fields of periodic structures.** The field of an infinite solid is the scattering description of it; two kernels follow, one invariant to the choice of cell and one that keeps the co-field inside it, and between them they make a cell, a site, a surface, a migration path and a measured curve into samples | `results/matbench_phonons/`, `periodic_overlap/`, `reciprocal/`, `scattering/`, `sites/`, `threebody/`, `fe110/`, `microstructure/` (supplementary), `cmfqsar/periodic.py`, `reciprocal.py`, `scattering.py`, `sites.py`, `threebody.py`, `planealign.py` | Digital Discovery, J. Chem. Theory Comput. or npj Comput. Mater. | Results done on four Matbench tasks (the perovskite one on 8 % of its cells); the particles, tubes and clusters of NT1 to NT7 and NT12, the frameworks of M7, the grid fields of M9 and the slab generator of BT8 are its supplementary cases; needs a materials co-author |
| 15 | **Review.** The CMF series from 2009 to the present, the successor of the 2014 Springer chapter | papers 1 to 24 | WIREs Comput. Mol. Sci. or J. Comput.-Aided Mol. Des. (perspective) | Year 2 |
| 16 | **The gap of a benzenoid in a frame given by rule.** On 8,678 polybenzenoid hydrocarbons the HOMO-LUMO gap is topology: ring-centred fields carry it, and they are the one representation that extrapolates to larger molecules | `results/compas/` (`table.md`, `REPORT.md`, `NOTES.md`), `cmfqsar/pbh.py`, `benchmarks/run_compas.py`, manual "A frame by rule" | J. Chem. Inf. Model., J. Phys. Chem. A or Phys. Chem. Chem. Phys. | Results done; the gap to the equivariant networks must be stated |
| 17 | **The barrier of a lithium hop from the field around the path.** The hop is the sample and the rotation about it is averaged in closed form; on DFT barriers a forest on these fields is more accurate than the published structure-to-barrier models, and on bond-valence labels the distance that remains is the fitting method, not the description | `results/hops/`, `litraj/`, `nebdft/`, `rowlength/`, `colweights/`, `cmfqsar/hops.py`, `vasp.py`, `examples/hops/` | Chem. Mater., J. Mater. Chem. A or npj Comput. Mater. | Results done on DFT labels; needs a co-author in solid-state ionics |
| 18 | **The fourth dimension, measured.** Conformer ensembles, protonation ensembles, a trajectory in the crystal site and the water as a field: none beats one well-posed conformation, and where the pose is unknown the ensemble is worse | README "The verdict on the fourth dimension", `results/protonation/`, `md/`, `solvent/`, `trajectory/`, `examples/md/`, the Hammett ensemble rows | J. Comput.-Aided Mol. Des. or J. Chem. Inf. Model. | Results done |
| 20 | **A kinetic selectivity as the activity.** On 1,075 catalysed N,S-acetal formations the chiral phosphoric acid in the frame of its own reaction centre predicts the enantioselectivity at the published accuracy, and the frame adds +0.13 [+0.05, +0.26] in q² to the same fields compared without it | `results/denmark/`, `examples/make_denmark_examples.py`, `benchmarks/run_denmark.py`, manual "A kinetic selectivity as the activity" | J. Chem. Inf. Model. or J. Org. Chem. | Results on three tables: the frame gains on the catalysts, loses on the Buchwald-Hartwig additives (PO2) and the reaction field of PO3 adds 0.02 to 0.04 in q² over fingerprints and does not reach the published level, so the claim is a condition; a section of paper 2 |
| 21 | **A congeneric series in the crystal sense.** Symmetry averaging turns the overlap kernel into an arrangement kernel: on 5,933 DFT-labelled defect cells per material it reaches 1.9 and 4.4 meV per defect site, extrapolates from two defects to three where the autocorrelation cannot, and its per-defect contributions are the single-defect energies of the set | `results/2dmd/`, `prototypes/`, `threebody/` (the extrapolation rows), `cmfqsar/periodic.py`, `prototypes.py`, `threebody.py` | npj Comput. Mater., Digital Discovery or Chem. Mater. | Results done; needs one split shared with the published networks |
| 22 | **Fields of electrochemical objects.** An average over a cell or over a liquid belongs to the composition and the energy of one object belongs to its field: the cell voltage and the electrolyte conductivity go to the composition, the reduction potential of a complex and the binding energy of a cation to the fields | `results/battery/`, `ether/`, `solvation/`, `shells/`, `metal/`, `phenazine/`, `cmfqsar/battery.py`, `celldiff.py`, `solvation.py`, `shells.py`, `complexes.py` | J. Chem. Inf. Model., J. Phys. Chem. C or Chem. Mater. | Results done; the targets are computed, which the paper states; the catalytic side (EC8, EC11, EC12, EC9) adds that a property of the neighbour shell or a Hammett constant is the reference on a surface site |
| 23 | **A spectrum as the sample.** A spectrum is a field on one axis with a closed-form kernel; it predicts a property where the spectrum holds the cause and not otherwise, which a correlation computed before any fit says in advance; it links a structure to its spectrum across two levels of theory; on the standard chemometric tasks it equals PLS, and the gain there comes from the treatment of the data | `results/spectra/`, `spectra_ir/`, `spectra_bridge/`, `spectra_measured/`, `spectra_computed/`, `mixtures/`, `fluorescence/`, `calibration_transfer/`, `cmfqsar/spectrum.py`, `spectrum2d.py`, `kcca.py` | Anal. Chem., J. Chem. Inf. Model. or J. Chemometrics | Results done on computed and measured spectra; no measured spectrum with a measured property yet |
| 24 | **From a field model to a battery cell model.** A CMF model hands a cell model a parameter set with a calibrated interval on every parameter, and a tolerance stage run first says which parameters matter; the intervals are calibrated and still too wide where the error is a bias, and only the electrolyte side at room temperature gives a usable cell prediction | `results/surrogate/` (the hop rows), `nebdft/` (the tolerance rule), `conductors/`, `cellmodel/`, `cellmodel_fields/`, `diffusion/`, `charge_transfer/`, `cmfqsar/surrogate.py`, `cellmodel.py`, `transport.py` | J. Electrochem. Soc., Batteries & Supercaps or Digital Discovery | Built and measured; BT9 to BT11 and BT13 are partly done (the diffusion coefficient keeps its rank, the activation energy, the transference number and the thermodynamic factor miss their gates); the exchange-current channel has no field model |
| 19 | **CMF as a layer of a neural model.** A trained layer on the field helps where there are thousands of molecules and not where there are hundreds; a transformer that never sees a coordinate is as good as one that does; nine of sixteen items did not meet their gate; a pose network places a molecule in the frame of its series | `results/featuriser/`, `learnable/`, `amplitudes/`, `transformer3d/`, `posenet/`, `pretrained/`, `gauss_view/`, `fieldae_versions/`, the other ND tables, `cmfqsar/posenet.py`, `transformer3d.py` | J. Chem. Inf. Model. or Digital Discovery | Counted since 11 December 2026; the comparison with the published networks on COMPAS-1D is in its own numbers |
| 25 | **When does a field carry information beyond a count?** Across the program a single number or a short count of the surroundings matches the field more often than not; where the field wins, the varying atoms sit at comparable places in a frame or the label is set by the arrangement around one site; a conditional dependence test asks the question in one step | the paired tables listed in its section, `results/hsic/`, the rules of the plan (a count in the references, a reference at the edge of its grid, an exact null) | Nat. Mach. Intell. or Nat. Comput. Sci.; J. Chem. Inf. Model. otherwise | Material in hand; one script that assembles the table from the result files |
| 26 | **Four physical properties with the invariant kernel.** On public sets of 1,000 to 5,400 molecules with published splits the field kernel beats the refitted increment schemes it generalises, and with eight plain descriptors equals the published OPERA models while keeping the extrapolation they lose | `results/logp/`, `solubility/`, `boiling/`, `vapour/`, `cmc/`, `examples/logp/` and the four other example folders, manual "Four physical properties of molecules" | J. Chem. Inf. Model., J. Cheminformatics or Mol. Inform. | Results done; nothing needed |
| 27 | **Polymers as oligomers.** A repeat unit built as an oligomer makes a polymer a sample; with counts the field equals the published glass-transition model; on gas permeability with polymer groups held out it adds to the graph, and the gain is the typing of neighbours within 3 Å | `results/polymer_tg/`, `polymer_packing/`, `polymer_permeability/`, `polymer_chain/`, `copolymers/`, `cmfqsar/polymer.py` | Macromolecules, J. Polym. Sci. or J. Chem. Inf. Model. | Results done; needs a measured copolymer set and a polymer co-author |

Short communication, written only if a journal asks for a separate note: increments fitted to
the data, which improve the number they are fitted on and nothing else (`results/increments/`);
otherwise supplementary material of paper 1. Paper 19, the CMF-neural integration, was counted on
11 December 2026; the dates of its sixteen items are in its section.

### 1. Software paper

The contribution is what is new in the implementation, not the reproduction: closed-form
kernels for every field type including probe fields and ensembles, the invariant, surface,
periodic and local kernels as one framework, the error bar of a co-field, exact Shapley
attribution under a nonlinear kernel, the descriptor block, the checks around a q², the
corrected parameterisation, and a supported interface of nine names whose signatures a test
holds. The reproductions of the 2013, 2015 and Am/Eu numbers are the validation section, and the
hydrogen-counting bug of the original scripts is reported there. Speed belongs here and nowhere
else: the exact shortcuts (3 to 4 times), the compiled kernel (5 to 16 times with the threads),
the low-rank path that fits in the space of the landmarks with the co-field intact (exact to
2e-11 when nothing is approximated, -0.004 in q² at worst with a grid of Gaussian centres), and
screening a library in blocks. The learners that were added and did not replace the ridge
(kernel PLS, the Fisher discriminant, logistic regression, the Laplacian ridge) are listed here as
options; their measurements are papers 3, 7, 8 and 11.

Before submission: item 0; a figure that shows the application on one series with its pocket
(`docs/screenshot.png` is the basis); the data statement as a supplementary table.

### 2. Hammett equation as a CMF model

Unchanged from the 22 October plan. Hammett's equation is CMF on a series with a trivial
alignment; the co-field is the sensitivity map of benzoic-acid ionisation to charge and bulk
around the ring; fragment charges carry the field effect and whole-molecule charges add the
resonance effect. The three additions reviewers will ask for are still open: held-out
substituents and Taft's σ_I and σ_R; one other scaffold (pyridine or naphthalene); a comparison
with published DFT-based σ predictions. The ensemble result is in hand and is one paragraph:
the conformer ensemble changes nothing, and the measurement says why.

The constants themselves are no longer a risk. All 95 σ_m and σ_p values were checked against
Table I of the 1991 review on 31 October 2026 by reading its page images row by row: 92 agree to
the last digit, and three were corrected in the data and the benchmark (CH2OCH3 row 223,
i-C3H7 row 288, N(CF3)2 row 169). One value the paper itself brackets as suspected of being
inaccurate is in the set, the σ_p of O-i-C3H7, and the paper will say so. The 69 hydrophobic
constants π are not in that review at all and are still traced to no page: they are the one
provenance gap left, and the paper either cites the compilation they do come from or drops them.

Papers 10 and 16 give this paper two more readings: the local co-field around an aromatic
carbon is the same construction applied to a shift, and the ring-centred fields of COMPAS-1 are
the same construction applied to a gap. The three cite each other and share no table. Paper 20,
the catalyst series, is a section of this paper until it has its published splits, a substrate
field and a second series (5 November 2026): a reaction centre gives the frame for free on a
constant and on a selectivity alike, and on the selectivity the frame is measured directly.

### 3. Alignment, not the kernel

Written from the third part of `docs/benchmark.md`, with the results added since: the
evidence chooses α and λ as well as cross-validation at a quarter of the cost (+0.007 in
R²pred, interval containing zero, `results/evidence/`); one width per field and a posterior over
the field weights both gain nothing (`perfield/`, `mixing/`); six pharmacophore features beat
twenty Sybyl indicators below forty molecules and lose above (`pharmfields*/`); kernel PLS, the
learner of CoMFA, ties the ridge in cross-validation (q² 0.62 against 0.63 over eight sets) and
is behind it on the published test sets (R²pred 0.36 against 0.44, better on none of the eight;
`kpls/`). The claim is broader than in October:
on an aligned series the kernel, its layer, its widths, its weights and its learner all move q²
by less than the bootstrap interval, and the superposition moves it by 0.1 to 0.7.

Kernel canonical correlation (`kcca/`) is the 2D baseline reviewers will ask for, with its
reason. On the eight Sutherland sets the fingerprint contains most of the field: the part of the
field the fingerprint does not contain predicts the activity at q² +0.162, the part it contains
at +0.478 and the whole field at +0.528, so what a 3D model adds over a 2D one on an aligned
congeneric series is small, and the paper says so.

**Three diagnostics, from the electrochemistry items of 5 November 2026.** They are statements
about kernel methods rather than about electrochemistry, so they belong in this paper, beside the
measurement that the kernel decides little and the alignment much.

**Item EC5 is done (5 November 2026) and it is a negative result that was predicted before it was
measured.** The electric-field kernel pairs two molecules by the integral of their field
*gradients*, which is the quantity the oriented-electric-field literature on catalysis is about,
and for atom-centred Gaussians that integral is the ordinary overlap multiplied by
`3 alpha / 2 - alpha^2 d^2 / 4`. So it is exact, costs no quadrature, and keeps the co-field and
the Shapley decomposition. It is also the only pair integral in the method that changes sign, at
2.45 angstrom for alpha = 1, beyond which 72 % of a real series' atom pairs lie; the kernel matrix
stays positive semidefinite because it is an inner product of two vector fields.

The paper's use of this item is methodological and it is the diagnostic, not the model. One number
computed before any fitting says what the vector kernel can do: it correlates **+0.980** with the
scalar kernel over the 4465 pairs of the Hammett series. The models then behave exactly as that
number predicts — nothing on sigma_m (+0.0034 [-0.0048, +0.0137]) or sigma_p
(+0.0053 [-0.0061, +0.0186]), and on a nickel redox potential the sixth field makes the model
*worse* by -0.0138 V [-0.0342, -0.0005]. Two nearly collinear kernel blocks cost accuracy, which
is a statement about kernel methods rather than about electrostatics, and the kernel correlation
is the cheap test that tells a reader in advance which new field is worth adding. That is the
transferable claim: before building a new field, correlate its cosine kernel with the kernels
already in the model.

The item also leaves two smaller statements. Used in place of the electrostatic field rather than
beside it, the vector kernel ties the five-field model on the electronic properties (on pi it is
a little behind, -0.0167 [-0.0300, -0.0033]), so it is a substitute at the same price there; and
its co-field is a direction rather than a value, which on the nickel series puts
the strongest arrows 5.6 to 6.6 angstrom from the metal pointing inward, the second-sphere
statement in the only form a vector kernel can make it. The through-space prediction the item
named — that the vector kernel should win on cationic porphyrins — is tested only on 25 nickel
complexes, because no machine-readable porphyrin series was found, and there it wins under
leave-one-out (+0.0299 V [+0.0144, +0.0459]) and not under random folds.

**Item EC3 is done (5 November 2026) and its contribution to a paper is a warning about
diagnostics.** The item reads a field and its gradient at a few anchored points of a shared frame
— for the electrostatic field, the oriented electric field the catalysis literature is about — and
offers both the field set's Gaussian field and the true point-charge potential, since a Gaussian
field is not a Coulomb potential and only the latter is in e/angstrom. Reading a few places loses
to reading everywhere on every target measured: against the five-field model, -0.034 units on
sigma_m [-0.067, -0.004], -0.037 on sigma_p [-0.073, -0.006], -0.506 on pi and -0.015 V on a
nickel reduction potential, with 100 anchored columns against 95 substituents, so the field
model's advantage is not that it has more numbers. One secondary result is not firm enough for a
paper: the true Coulomb potential is the better anchored descriptor on sigma_m (+0.0253 units
[+0.0017, +0.0522]) and on no other target, and with one faulty record that the series held until
14 November 2026 the interval contained zero.

The warning is the part a methods paper should carry, and it pairs with item EC5. EC5 established
a cheap test: before building a new field, correlate its cosine kernel with the kernels the model
already has, and a correlation near one says the new field cannot change anything. That test
predicted EC5's own result exactly. The same question asked of a *descriptor block* misleads. The
best single anchored column here reaches |r| = 0.85 with the nickel oxidation potential and 0.83
with sigma_p, which looks like a model waiting to be fitted; the block gives R2 = -0.88 and +0.51
under nested cross-validation, the second of these against +0.71 for the five fields. The difference is selection: a kernel correlation is one number
computed once, while the best of 60 columns on 25 molecules is a maximum over 60 tries. A paper
that recommends the first diagnostic should say plainly that the second is not the same thing,
because the two look alike and one of them is a selection effect.

**Item EC6 is done (5 November 2026) and it supplies the paper's cleanest example of a score that
measures its own input.** A slab becomes the same receptor object a protein pocket becomes, so the
complementarity machinery applies to an electrode unchanged, and the Fe(110) sets give what no
protein set does: a relaxed reference pose for every molecule, from a machine-learned potential,
with its adsorption energy.

Two findings are worth stating before the main one, because they bound what any field method can
do on a metal. Four of the five physicochemical fields are identically zero on a one-element metal
slab — no electronegativity differences means no charges, and the hydrophobic and hydrogen-bond
increments are fitted to organic fragments — so all four complementary pairs vanish and a
complementarity score on a clean metal is a shape score. And the image charge, which is the term a
conductor answers with, is invariant to translation in the plane and to rotation about the normal
(measured at 4e-17 eV), so it can set a height and never a position; at -0.033 eV for
benzimidazole it is also two orders of magnitude smaller than the chemisorption energies of the
series.

The main finding is a trap. Evaluated at the relaxed pose, the burial score predicts the adsorption
energy with a leave-one-out q2 of +0.638 and +0.624 on the two nodes, against the straight-line
control on the pose's own height at +0.472 and +0.423: it looks like a model, and it beats the
control a careful reader would ask for. Evaluated at a pose the method produces itself, the same
score gives +0.115 and +0.049. The score reads off how close and how flat the relaxation left the
molecule, and reads it off better than the height does. Item EC2 had already found that a relaxed
frame carries the outcome of the relaxation; EC6 measures that the better the score, the more of
that outcome it carries. For a methods paper that is the sharpest available argument for a rule the
field has not adopted: a pose-dependent score must be reported at a pose the method can produce,
and the gap between the two numbers is the size of the leak.

A fourth stage removes the last way out of that argument, because a referee could answer that the
leak is an artefact of a computed target. The same six slab terms were measured on 23 congeneric
series of iron corrosion inhibitors with a **measured** potency in acid and 830 **measured**
Langmuir adsorption free energies, at poses the program produces itself. Over the series the five
ordinary fields reach q2 +0.279 on the potency and atom-type counts +0.189 -- reproducing exactly
the number this work had already published for them, which is the check that the comparison is the
same one -- while the slab terms reach +0.032 and drag the field model down to +0.190 when added
to it. On the measured free energy they are -0.057. The conclusion therefore holds on a measured
target and at an honest pose: on a clean metal a slab receptor adds nothing, and the q2 of 0.64
was the relaxation talking.

The kernel-correlation test has a third case since 7 November: a Mexican-hat wavelet kernel at
four scales correlates 0.980 to 0.998 with the Gaussian kernel on the Sutherland sets, and the
cross-validated q² moves by -0.05 to +0.05 (`wavelet/`). The reason is exact: a wavelet
transform with equal weights on the scales keeps the inner product of two fields, so weighting
the scales only changes the radial profile, which the Gaussian width already sets.

Before submission: one plain 2D baseline on all 86 sets (ECFP ridge or random forest), since the
canonical-correlation result covers eight; Wilcoxon signed-rank beside each paired t-test; a
figure of the paired differences.

### 4. Working without a frame

Paper 3 is about an aligned series; this paper is about a series that has no frame. The
rotation-invariant autocorrelation kernel, the topomer rule, the count baseline, and
`cmf diagnose`, which runs all four routes and reads the paired intervals, checked on thirteen
sets whose answer is known (`results/diagnose/`). The pose rule of the topomer costs 0.066 q²
on average and the cut 0.035; where the alignment is automatic the verdict reverses. Handedness
is the honest limit: the signed three-point channels cannot carry it between molecules, and a
stereo-centre descriptor can (`results/chirality/`); the five real sets cannot separate the two
because none holds an enantiomeric pair, so the synthetic experiment is reported as such.
Since 13 November the limit has a measurement on real pairs (`enantiomers/`): 3,834 pairs of
enantiomers from ChEMBL, both members measured in one assay, 51 targets. The two members are
one conformation and its mirror image, so their rows without handedness channels are identical
and such a model names the eutomer in exactly 50 % of the pairs. This null needs no argument,
and it found an error in the folds: it first scored 47.9 %, because 260 pairs were split
between folds. Channels from the stereocentres
name the eutomer in 59.1 % [56.3, 61.9] of the 1,144 pairs that differ by one log unit or more,
and channels from the other centres in 51.8 %, which is chance: the handedness is read where it
is. The channels do not improve the potency itself (median q² -0.018 without them, -0.023 with).

The corrosion series appear here for the frame question only (`results/corrosion/`: aligned,
topomer, invariant, counts); the cyclodextrin tables for the one line that the invariant kernel
wins on six of seven hosts, with the rest in paper 13. The three-distance autocorrelation of
paper 10 is a local kernel and stays there.

### 5. Quantum-chemical fields in CMF

The claim is sharper than in October, and no longer only negative. A GFN2-xTB stage costs 0.25 s
a molecule against 360 s for ORCA, which is the first time a quantum field could be tried on every
series in the repository: of 52 series, 7 are helped beyond the interval, the best model being
the five fields plus the Fukui field, and 1 is made worse (`results/xtb/`). Kernel canonical
correlation says why the share is small: the directions of the reactivity fields that shape and
charge do not already contain predict the activity at q² -0.058 against +0.181 for the directions
they do contain (`kcca_quantum/`). The earlier results stand as the measurements behind that:
Hammett (paper 2) as the positive control, where resonance needs whole-molecule charges; the
corrosion series with ORCA, where Fukui fields, Hirshfeld electrostatics and descriptors add
nothing; a Fukui function that cannot be fitted by isotropic Gaussians (relative error 0.8 to 0.9),
which a direction on every atom fixes for the fit (0.6) and not for the model (-0.004); the Am/Eu
quantum stage, which reproduces the classical model to the third decimal.

Before submission: bootstrap intervals on every corrosion comparison; the seven helped series
named and their co-fields read, since a reader will ask what they have in common.

### 6. Corrosion inhibitors: what the literature data can support

A critical paper rather than an application, after the benzimidazole node was taken apart
(`examples/corrosion_fe110/README.md`).  Its spine is the per-experiment database (1600
measurements, 62 articles) behind one scaffold node: a compound's potency agrees between
laboratories at r 0.64, so a perfect model of the pooled medians could reach q² 0.6, yet no
model of any kind passes 0.2 on the 73 compounds, and 0.4 is the most that size and
lipophilicity descriptors with a random forest reach.  The reason is measured: a mixed model
with compound and paper effects (paper offsets of sd 1.05 against a within-paper residual of
0.77) does not make the pooled target more predictable, the 39 compounds that link the
laboratories are unpredictable in every frame, and centred potencies with whole papers held
out show that the structure-potency trend of one series does not transfer to another.  Within
one laboratory's series the picture is the conventional one: CMF on the 18 compounds of Hu
2011 reaches q² 0.66, the frontier-orbital descriptors the corrosion literature favours 0.65
to 0.80, level with the fields rather than beaten by them, and ΔN alone correlates at 0.9.
The computed adsorption energy on Fe(110) (paper 14's tier) predicts nothing of inhibition:
r 0.14 with the potency, no gain as a descriptor or as a second task (the two-endpoint fit
chooses ρ = 0 in every fold), Spearman 0.07 for the ranking of analogues within a series.

Kept from the earlier plan: scaffold-tree series as the way to define congeneric sets from a
2D database, and the protonation state at pH 0 as one state (the pKa-weighted ensemble is
worse, +0.261 against +0.324, because only 1% of the molecules are mixtures and
independent-site pKa picks the state badly).  Dropped: the claim that fields beat the quantum
descriptors; where the earlier series showed it, the comparison must be redone with the
descriptor baselines of `descriptor_baselines.py` (gas-phase indices, ridge, kernel ridge and
a forest, same folds) before it is stated.

Added on 31 October: the reproducibility analysis on five nodes at once and on the 35 compounds
measured in 1 M HCl by three or more papers (`potency_reliability.py`, its CSV outputs beside
it). The shared compounds of the new nodes are mostly one group publishing twice, and
same-author pairs agree to 0.63 units; between different first authors the spread is 1.17 on
the benzimidazole node, 1.19 over five nodes and 1.19 across chemotypes, so one paper's value
has a reliability of about 0.6 within a node and 0.7 across chemotypes. The ceiling of q² 0.6
for pooled node medians is therefore general, which is the sentence the paper's title can carry.

Before submission: one single-protocol series beyond Hu 2011 with ten or more compounds, if the
database has one.

Papers 4, 5, 6 and 14 all use corrosion data. The rule: paper 4 takes the frame columns, paper 5
the quantum columns, paper 6 the chemistry, paper 14 the Fe(110) adsorption energies.

### 7. How much of a co-field is real, and what it can be read for

The measurements of October: the closed-form standard deviation of a co-field masks 70% of what
would have been drawn and raises the sign stability of what remains from 0.906 to 0.978
(`cofield_error/`); the pharmacophore read out of a masked co-field separates the active quarter
at AUC 0.665 against 0.495 for the same features in random places (`query/`); the cosine of two
co-fields separates two models of one SAR from two models of two SARs by +0.22 and tracks how
well one orders the other's molecules (`transfer/`).

Three readings added since, two of them positive. The sum of the co-field over a substituent's
atoms is a bioisostere table: on matched molecular pairs it ranks the measured activity
difference better than both the fingerprint distance and the field distance on two of three sets
and worse on none, and the paper reports how much of that is memory (the whole model reaches
+0.63 to +0.71, a model refitted without the pair +0.28 to +0.56; `bioisostere/`). A co-field
multiplied by a soft mask on the atoms that carry the prediction recognises active molecules of
a scaffold the model never saw (AUC 0.729 against 0.566 for the unmasked similarity, against the
weak actives of those scaffolds), and loses against decoys from other targets because the mask
discards size (`maskedmatch/`). A matched pair read as a difference of fields does not carry
its effect to a series the model never saw (q² -0.025, with or without a frame;
`transformfield/`), which stands beside the increment result and says what a co-field is: a
property of one series in one pocket. The Fisher discriminant is here as the classifier that
has a co-field (`kfda/`, its co-field against the support-vector classifier's); its accuracy is
paper 11's.

Shapley attribution, the field difference and pocket complementarity are the tools, shown on
the three worked series, where one of the three fails its own y-randomisation and is kept for
that reason.

Before submission: a medicinal chemist co-author to judge the three cases; this is the one paper
in the first three tiers that cannot be finished alone.

### 8. How certain is one prediction

Conformal intervals hold their nominal coverage at 80, 90 and 95% on the Sutherland sets, and
the Gaussian-process interval under-covers at every level (`conformal/`). Of four error
estimates, none orders the errors well (risk-coverage efficiency 0.18 to 0.20) and the GP
variance is marginally best (`errorpred/`). Ranking by a lower confidence bound improves
BEDROC over the point estimate (`bound/`). Fitting the order instead of the values gains nothing
on a clean set and a little on sets pooled from sources with offsets (`ranking/`). Added since:
kernel logistic regression ties the Gaussian-process classifier on accuracy, and on calibration
no classifier beats the base rate, which the reliability table explains (`klr/`); molecules
without an activity, added through the Laplacian penalty, gain -0.023 in R²pred where the hidden
activities themselves are worth +0.118, and even the best weight chosen on the test set gains
nothing (`lapkrr/`). Added on 7 November (item MS1): the variance of the Gaussian process is
turned into a standard deviation in activity units, with the amplitude estimated from the
data, and checked: on eight Sutherland sets the root mean square of the standardised errors is
1.02 on the folds and 1.05 on the test sets, 93 % of the test errors lie inside two standard
deviations, and no correction factor is needed (`surrogate/`). A rule that answers only where
the standard deviation is below a tolerance answers 61 % of the test molecules at an error of
0.90 against 1.03 for those it sends on, which is a modest separation, as the error-estimate
table predicts. The hop rows of the same benchmark belong to paper 24. The claim is modest and
reliable: the program says how often it is right,
says it in a way that was checked, and does not pretend that unlabelled molecules are data.

Paper 12 uses the same posterior for acquisition and is the active-learning side of this one;
the two cite each other and share no table.

### 9. Several endpoints on one kernel: the selectivity co-field

The most distinctive paper of the set after paper 2, and the one with the longest history: the
selectivity field was proposed in 2003 on 52 AMPA/glycine antagonists with CoMFA, and the data
set is rebuilt here (`examples/selectivity/`). With five fields the direct model of Δ reaches
q² +0.53 against +0.46 for the difference of two models, and the hydrophobic and hydrogen-bond
fields are what the selectivity needed. The method is the multi-task fit on one kernel with a
task covariance, which gives the selectivity as a difference of co-fields rather than a ratio.
Three regimes, measured: two endpoints with their own molecules (corrosion, cyclodextrin pairs),
where sharing gains nothing the intervals can see; seven endpoints of which five are small, where
sharing gains +0.076 mean q² and a free-form covariance a further +0.034 (`tasks/`); and a host
removed entirely and predicted from the other six through a descriptor covariance.

Added since: the case a medicinal chemist asks for, a potency with an anti-target on the same
compounds from one laboratory (78 histamine H3 ligands with their hERG activity,
`examples/antitarget/`). Tying the anti-target to the potency changes the potency by +0.022 with
an interval that contains zero, so the selectivity co-field costs nothing, and at the basic
nitrogen the difference co-field is of one sign in the steric and hydrophobic fields
(`antitarget/`). The two-objective design loop on the same series is the honest counterpart: run
backwards on the part the authors made later, its Pareto front contains none of their compounds
and ranks them in the worse half (`designloop/`). Reading where two endpoints part is what the
model can do; choosing the next compound from two objectives is not yet.

The 2003 paper is the natural frame for a J. Med. Chem. perspective; otherwise J. Chem. Inf.
Model. The two-cavity selectivity, which follows the size of the guest, is this paper's; the
single-host tables are paper 13's.

### 10. A target that belongs to an atom

The field around a carbon under a Gaussian envelope, turned into the invariant autocorrelation,
predicts 13C shifts at q² +0.97 and 8.8 ppm against +0.85 and 20.5 ppm for the atom-centred
count, on 5096 carbons of 400 molecules with folds that hold out whole molecules (`local/`).
Against the representation the materials community uses, SOAP with one channel per element
reaches 5.7 ppm on the same carbons, and the three-distance autocorrelation with the fields as
channels reaches 5.5 (`soap_gate/`, `triangles/`): a field kernel with angular information is
level with SOAP and keeps the field types as its channels. The error is flat from about 800
molecules (10.8 ppm at 100 molecules, 9.8 at 6000 for the two-point kernel), so the model is
limited by its representation and not by data, and averaging over conformers costs rather than
gains. The same construction gains nothing on 912 carboxylic acid pKa values, and the difference
field of the acid and its anion is worse, because every acid loses its proton the same way. A
frame around one aromatic carbon, fixed by a rule, allows the overlap kernel and a co-field: q²
+0.90 against +0.77, and with one indicator field per atom type the co-field becomes a table of
what an atom of each type at each ring position adds to the shift (`local_cofield/`). On the
site of metabolism (636 molecules, 1301 sites) the local field finds a true site among the top
two in 71.1% of the molecules against 70.9% for the two-dimensional count, and counting the
same atom types over distance reaches 73.9%: the field adds beside the count, not instead of it
(`metabolism/`).

Two further atom and site targets follow the same rule. The carbonyl stretching band of 189
benzoic acids (`band/`): on the geometries optimised by the same quantum calculation that
gives the band, the local field reaches q² 0.976, and a linear regression on the C=O bond
length alone reaches 0.973, because the optimisation that gives the band also gives the
length. On force-field geometries the fields reach the linear regression on the Hammett
constant with separate equations for meta and para and do not pass it. A target computed on
its own optimised geometry must therefore be predicted from a start geometry, with the
regression on the bond length as a reference. The second is a site in a protein
(`mutants/`): 657 point mutants at 174 positions, each in the frame of its own residue, so
that one model covers every site. The field of the surroundings with the difference field
reaches q² +0.311 with positions held out, and a count of the atoms around the site with three
columns of the substitution reaches +0.300: the field measures how buried the site is.

Before submission: one published shift predictor on the same molecules (the HOSE-code method
of nmrshiftdb2 or a graph network) so the 5.5 ppm has a reference point; SOAP is a
representation, not a shift predictor, and does not settle this.

### 11. Virtual screening with measured inactives

The successor of the two 2011 one-class papers, and the least favourable result in the
repository, reported as such. On ESR1 antagonists and p53 from LIT-PCBA, posed by one rule that
knows nothing about the class, the best one-class field description reaches AUC 0.544 against
0.685 for the ECFP4 Tanimoto to the same actives; some descriptions are below chance on p53,
which is what the AVE debiasing of that benchmark does to resemblance methods. What survives is
the kernel used discriminatively: with the inactives treated as unlabelled (bagging PU) it reaches
0.689, level with the fingerprint and +0.110 above the same learner told the inactives were
negative. The posing rule is half of the measurement: a generous placement is worth +0.141 AUC
to the field descriptions and +0.000 to the fingerprint. Data fusion over the similarities to
the individual actives (`fusion/`) beats every fitted one-class description and belongs here.
Added since: the support-vector classifier, the Gaussian-process classifier, the Fisher
discriminant and logistic regression tie on these sets, every AUC difference containing zero
(`kfda/`, `klr/`), and the Laplacian ridge loses no enrichment (`lapkrr/`); the learner is not
where the answer is.

Before submission: three more LIT-PCBA targets, since two decide nothing on their own.

### 12. Which molecule to make next

On 80 runs over the Sutherland sets, the confidence bound and expected improvement find a hit in
three to four acquisitions where random takes six, and the variance rule improves the model where
the greedy rule degrades it (`active/`): finding an active and improving the model are different
tasks and need different rules. A plate of ten chosen at once needs only the cheap similarity
filter: the posterior-conditioned rule is the same within the interval, and the batch loses
nothing measurable against one molecule at a time (`batch/`). The substituent design loop,
leave-one-group-out on two sets, ranks held-out groups at Spearman +0.40 and its first
suggestion is 1.4 log units above the library mean (`design/`); on a table with no scaffold the
invariant kernel puts adamantyl first of 11 with every adamantyl guest removed, and a held-out
group is pulled towards the mean (`guest_design/`).

Three questions the model cannot answer, each with the gate it failed and what did pass it. What
to grow a fragment into: the true group has a median rank of 25 in a library of 201, where
refusing the placements that clash and shuffling the rest gives 15, so the field score is worse
than not scoring (`fraggrow/`). Whether a ring closure will pay: the share of intermittent field
it removes correlates with the potency gain at +0.04, the count of rotatable bonds removed at
+0.24, and the activity-relevant field the restricted analogue still places at +0.22
(`restriction/`). Which transformation to copy from another series: none (paper 7). The paper
is the one place the positive and the negative answers stand together.

### 13. Host-guest binding without a frame

An application paper for a supramolecular readership. Seven cyclodextrin tables, 1669 guests
sharing no scaffold: the invariant kernel beats the best superposition the program can make on
six of seven hosts and the atom-type counts on all (`cyclodextrin/`); its per-atom split names
the three cavity groups positive and the three polar groups negative on beta-cyclodextrin and
not on alpha or gamma (`guest_atoms/`); and a one-body complementarity score with the cavity
correlates at -0.35 with log K where the guest's size alone gives +0.35, because the score has
no term for the water that leaves the cavity (`host_pocket/`). The last is the result a
supramolecular reader will recognise, and the paper is built around it.

A second host family was added on 5 December 2026 (`hostguest/`, plan item SC4): 87 guests of
eight hosts of the SAMPL challenges (octa acids, cucurbit[8]uril, a clip, WP6). In one model with
the level of each host removed, the five fields remove 12 % of the error of the host mean, are not
shown to be better than a line in the heavy-atom count (mean squared error difference -0.235,
interval -0.654 to +0.235), and a water probe field adds nothing that can be seen (-0.008, interval
-0.089 to +0.065). It belongs to this paper as a second, small data set that agrees with the
statement that a field of the guest alone has no term for the solvent.

### 14. Continuous molecular fields of periodic structures

**The claim in one sentence: the field description of this program applies to a periodic
structure, in two kernels, one of which keeps the co-field inside the cell.**

This is the second contribution of the program beside the molecular method, and no earlier CMF
paper covers it. What had to be solved, and is:

1. **A field of an infinite solid that works as a descriptor.** The pair sum runs over a tapered
   neighbour list with the periodic images and is divided by the number of atoms in the cell, so
   that the descriptor is intensive: a supercell describes the same material and gives the same
   channels. The uniform background is removed pair of field types by pair of field types, as the
   Faber-Ziman partial structure factors do, and the self term stays, so the composition is still
   in the descriptor (`cmfqsar/periodic.py`).
2. **A direct link to a measurement.** The continuous indicator fields of the 2015 paper, one per
   element, have pair products that are the partial structure factors of each element pair, which
   is what a diffraction experiment contains. The field description of a crystal is the scattering
   description of it, and not an analogy with the molecular case.
3. **Two kernels with different powers.** The periodic autocorrelation needs no frame and is
   invariant to the choice of origin and of unit cell, but a distance distribution cannot say
   *where*. The periodic overlap kernel works inside the cell and keeps the co-field, which is the
   part of a model a reader can look at.
4. **A congeneric series in the crystal sense.** The overlap kernel averaged in closed form over
   the symmetry operations of the host makes two arrangements comparable with no frame chosen by
   hand: 768 operations for the supercell of paper 21.
5. **Partly occupied sites as the exact mean field**, so a refined structure can be used as a
   database serves it, which is most of the solid-electrolyte literature (plan item M2).
6. **New objects that can be a sample**: a whole cell, a single site, a migration path, a defect
   arrangement, a molecule on a surface, and a measured scattering curve.
7. **Surfaces beside bulk.** The in-plane invariant kernel keeps the height of an adsorbate and
   discards its lateral position, the plane frame gives a co-field above the metal, and a slab is
   the same receptor object a protein pocket is (`cmfqsar/planealign.py`, `slab.py`).
8. **Long-range order at a fixed cost.** The real-space descriptor and the typed structure factors
   are one object by Poisson summation, and the width of the Gaussian field acts as a resolution
   limit in reciprocal space (`cmfqsar/reciprocal.py`).
9. **Everything downstream carries over unchanged**: the co-field with its error bar, exact
   Shapley attribution, the uncertainty tools, the acquisition rules and the application, because
   each of them needs only a field and a kernel.

**The boundary belongs in the abstract.** On general materials leaderboards this is not the most
accurate method: 0.38 eV per five-atom cell on the perovskite formation energies against about
0.03 for the leaders, and 92 to 97 cm-1 on Matbench phonons against 29 for the best graph network.
Where the frame is free and the series is congeneric it is competitive, and that measurement is
paper 21. What this paper claims is the description, its two kernels, and what they make readable,
with cost and extrapolation as the advantages.

The measurements that fill the sections follow.

The periodic autocorrelation kernel on Matbench phonons gives 92 to 97 cm⁻¹ against 324 for the
dummy predictor, 68 for a random forest and 29 for the best graph network, and three findings
worth more than the number: the inverse square root of the atomic mass is the field the
spectrum asks for, the taper beats a hard cutoff, and the background subtraction argued for on
physical grounds costs accuracy. The in-plane invariant kernel keeps the height of an adsorbate
and discards its lateral position, and the claim it supports is bounded on three sides
(`examples/corrosion_fe110/README.md`): on 72 benzimidazoles relaxed on Fe(110) with UMA it
reaches q² 0.66 where the overlap kernel reaches 0.52 with or without a lateral registration;
on 63 quinolines it is level with the unregistered overlap kernel (0.52 to 0.58 against 0.56)
and above the registered one (0.47); on OC20's DFT energies of small fragments on copper it is
level with the other geometric representations (0.76 against 0.71 for the overlap and 0.82 for
the fully invariant kernel) and far below the identity of the fragment (0.92).  What holds
every time: shuffling the poses in the plane changes nothing, scrambled targets give nothing,
and the fully invariant kernel, which throws the height away, loses the signal on both nodes
(0.11 and 0.02).  The model read in its own channels (`surface_channels_eads.png`) says why:
density 2 to 3 Å above the metal strengthens adsorption in every field pair and density at 4
to 6 Å weakens it.  "Alignment-free at no cost, with the height as the carrier" is the
statement; "better" is not.

Added since: the molecule posed on the surface by rule, without the slab (`planealign.py`,
`results/fe110/`). The number to quote for "can CMF predict a machine-learned adsorption energy
from the structure alone" is about 0.3 on the benzimidazole node and 0 on the quinoline node;
the rest of 0.5 to 0.66 was the relaxation telling the model which molecules it had bound. The
rule aligner did not pass the gate the plan set it and stays a display tool. The same README
holds the physics of the tier: the OC20 head of UMA makes the ideal Fe(110) surface a saddle
point (the slab is kept rigid), has no dispersion (the poses are docked before they are
relaxed), and its energies are learnable at q² 0.5 by the overlap kernel in the surface frame
but say nothing about inhibition (paper 6).

Added since: the **periodic overlap kernel** of item M4 and the co-field it gives inside the
cell, which is the one thing this tier could not do before -- an autocorrelation is a distance
distribution and cannot say *where*. Measured on 1,500 cells of `matbench_perovskites` (a second
Matbench task, so the formation-energy row of the list below is partly answered): R² +0.479 on
one lattice against +0.497 for the autocorrelation, +0.350 in the cells as they come. The frame
is the whole finding -- it is worth +0.129 to the overlap kernel, nothing to the invariant one
and -0.069 to the same overlap without the images -- and the kernel does not beat the
autocorrelation, because giving 18,928 different compounds a common lattice takes the lattice
constant out of the kernel. **The section this supports is "the co-field in the cell, and what a
frame costs a set that has none"; "better" is again not the claim.** The MAE is 0.38 eV per
five-atom cell against about 0.03 for the leaderboard, on 8 % of the set and four fields, and
that comparison has to be stated rather than avoided.

**Item M6 is done (1 November 2026)**, and it gives the theory section of this paper the piece
it was missing. The periodic autocorrelation and the typed structure factors are one object: the
real-space lattice sum of a Gaussian and the sum over the reciprocal lattice are equal by Poisson
summation, which `parseval_residual` checks to one part in 1e13 on 120 crystals of three Matbench
tasks. **The section this supports is "one descriptor, two resolutions"**: the width of the
Gaussian field is a resolution limit in reciprocal space, exp(-a² q²), and the measurement shows
it behaving as one -- accuracy falls steadily as the field widens (R² +0.785 to +0.587) and
changes by at most 0.002 when the sum over G is taken half as far again. What the channels buy
for prediction is smaller and should be stated as it is: alone they are level with the best
real-space cutoff on all three tasks, with no neighbour list; added to it they gain +0.066
[+0.045, +0.090] on the formation energy of the perovskites, +0.015 [+0.002, +0.027] on the shear
modulus and nothing on the bulk modulus. The result for the methods section is the third one:
taking the real-space cutoff from 4 to 10 Å *loses* about 0.10 of R² on both moduli, because a
longer sum adds many weakly informative distance channels, while the reciprocal channels give it
back without growing in number. That is the honest case for reciprocal space in this program --
not more accuracy, but long-range order at a fixed cost -- and it is also what makes the
scattering item M12 worth starting.

**Item M12 is done (1 November 2026)**, and what it adds to this paper is a section and a
warning, not a result on measured data. The section is **"the measured curve is the untyped
descriptor"**: the reduced pair distribution function G(r) is the one-field periodic
autocorrelation of the same program, with the uniform background kept and the self term dropped,
divided by r, by the mean scattering length squared and by the integral of the channel's
Gaussian, and the background term of the descriptor is exactly the -4 pi r rho_0 that the
standard definition subtracts. The difference against a direct sum is 8.2e-05 of the curve at a
0.05 Å channel and falls with the channel width. That makes a measurement a sample and gives the
program a route to amorphous and nanocrystalline materials, which is worth stating on its own.
The cost is large and must be stated with it: on the three Matbench tasks the one curve an
experiment can measure reaches R² +0.303 and +0.192 on the two elastic moduli against +0.771 and
+0.684 for the typed descriptor, and +0.012 against +0.418 on the perovskite formation energies,
where the curve alone is no better than the mean. The warning is the part a reader will need
most, and it was not expected: a curve as computed, at a channel 0.05 Å wide, carries nothing a
kernel can use (+0.003 on the bulk modulus), while the same curve cut at Q_max = 20 1/A reaches
+0.327 -- the finite resolution of the instrument is what makes two curves comparable -- and a
model fitted on computed curves cannot predict measured ones at all (transfer R² below +0.06 in
all 36 settings tried). Anyone who fits a model to measured curves must compute the training
curves at the resolution of the measurement. **No experimental data is used**, and the paper must
say so: there is no public set of measured curves with measured properties, so this section
reports how good a measurement would have to be, and finding or making that set is the next step
of the item.

**Item M5 is done (1 November 2026)**, and it gives this tier the reading it was missing:
which **site** of the cell carries the property. The autocorrelation of a cell is a sum over
ordered pairs, so it splits exactly into one row per site; a linear model on the whole cell
therefore splits into one number per site with nothing attributed, which is rule 3 for an
invariant kernel. On the single-atom catalysts of item EC8 a model of the OH binding energy
(q² +0.908) puts 8.6 % of its weight on the metal site, 10.9 times an even share of the 127
sites of the sheet, and the channels at that site name the d electron count of the metal and the
electrostatic field in the first shell: a figure for the interpretation section that no
autocorrelation could draw. The same split makes a site a **sample**, and on those catalysts the
site profile taken inside the periodic cell, with nothing cut out of it, is level with the cut
cluster of the pilot and with the whole cell (mean q² over the four endpoints +0.786, +0.695 and
+0.763 in the three fold designs, against +0.802 / +0.738 / +0.725 for the invariant kernel of
the cut cluster, +0.761 / +0.658 / +0.712 for its overlap kernel and +0.796 / +0.747 / +0.719
for the whole cell; of the twelve paired comparisons one is clear of zero in its favour against
the whole cell and two against it). **The section this supports is "reading a crystal model site
by site"**, and what the site model itself supports is "the cut is not needed", not "better".
The per-site model is not a claim of its own yet: it needs a set with many measured sites in
each of many cells, which neither the catalysts (one site per cell) nor the three lithium
electrolytes (three cells) can be.

**Item M10 is done (2 November 2026)**, and it gives this paper the result that the periodic
sections were missing: a case where the standard description of a crystal does not merely lose
accuracy but fails, and a cheap block that repairs it. Every descriptor of the program so far
counts field weight at a distance from field weight, so two structures with the same multiset of
distances are one structure for it, and a mirror image is indistinguishable from its original.
The three-body block resolves the triangle around every atom -- two distances to a pair of
neighbours and the distance between them -- and the handedness block is the determinant of three
field-weighted vector sums about each centre, which changes sign under a reflection. **The
section this supports is "what a histogram of distances cannot see"**, and its measurement is on
the defect series of M14, which is paper 21: trained on the cells with one or two defects and
asked about the cells
with three, the two-point description is no better than predicting the mean (R² -0.015, 1,222 meV
per site on MoS2; +0.060 and 1,096 on WSe2) and the three-body channels hold (+0.940 and 240 meV
per site; +0.954 and 198). On ordinary property tasks the gain must be stated as small: +0.089
[+0.041, +0.140] on the perovskite formation energies, where the cells differ by a tilt angle,
and nothing measurable on the two elastic moduli. Two side results belong in the methods section.
The plan expected the handedness block to cost a sum over triples of atoms; with the centre atom
as the origin the factorisation survives the lattice sum, so both blocks cost one pass over the
pairs of neighbours. And the mixed kernel, which fails on the extrapolation split although its
three-body part alone succeeds, is a clean example of a general trap: a setting chosen on a
random inner split cannot see the failure an extrapolating test asks about. **No chiral crystal
set is used**, so the handedness block is reported as tested and not as measured.

Before submission: two more Matbench tasks (formation energy and band gap are the natural ones)
so the kernel is placed on the leaderboard rather than on one task, and the perovskite task on
the **whole** 18,928 cells rather than 1,500, since the present number cannot be compared with a
leaderboard; a DFT anchor on the benzimidazole structures themselves (VASP single points on
eight to ten UMA geometries), since OC20's fragments could not supply one; a co-author from
materials science for the reading of the co-patterns.

A porous-framework measurement was added on 5 December 2026 (`mofuptake/`, plan item NT10): the
simulated methane uptake of 2,500 metal-organic frameworks of a published set, with folds that hold
out whole families of frameworks. Six geometry numbers give q² 0.937. The periodic fields add +0.010
[+0.007, +0.012] to them, which met the gate that was fixed before the run, and the score of a
methane molecule in two pores adds +0.001 [-0.001, +0.002]. The fields alone reach 0.752 from the
structure file, and element fractions alone 0.334. It belongs to this paper as the statement of
what the periodic description is worth on a label that geometry nearly fixes: small, and not a
replacement for a pore analysis. The unit and the conditions of the label are not documented.

A second structure-set measurement followed on the same day (`clusters/`, plan item NT12): DFT
energies of 2,963 clusters of six metals from the Quantum Cluster Database, with folds that hold
out whole sizes. Counts of neighbours and shape numbers explain 0.687 of the variance of the energy
above the lowest cluster of the same size. The periodic fields add +0.019 [+0.010, +0.035], which
met the gate that was fixed before the run, and they add +0.004 [-0.006, +0.012] with random
folds. Alone, the fields reach 0.227. It belongs to this paper as the second statement of the
same kind: on a label that simple counts nearly fix, the fields give a small gain that depends on
the split.

The third set of item NT12 was measured on 10 December 2026 (`nanotube_gaps/`): 437 measured
optical transition energies of 187 carbon nanotube species, read out of the supplementary table of
the atlas of carbon nanotube optical transitions. One sample is a tube and the transition index of
the atlas, and folds hold out whole tubes. The transition index divided by the diameter, the law of
the textbook, explains 0.950 of the variance; the periodic field of the tube adds
+0.010 [+0.005, +0.017], which met the gate that was fixed before the run. The same gain comes from
giving the diameter as a second plain number (0.960), and the field adds +0.000 [-0.005, +0.006] to
that two-number reference. It belongs to this paper as the third statement of the same kind, and as
the clearest one: where a field only recovers a number that one line of code gives, the gate has to
be written against that number. The label is an optical transition energy and not a band gap.

A third measurement of a different kind followed on 6 December 2026 (`mimetics/`, plan item MC10): a
route for peptide mimetics that never aligns whole molecules. The template is the bound conformation
of Ala-Val-Pro-Ile from the crystal structure 1G73, a mask on its side-chain atoms selects the
region, and 634 compounds of 14 XIAP BIR3 assays from ChEMBL are placed by a rigid-body search. The
gate fixed before the run was not met: the mean AUC of the masked cosine is 0.596 [0.494, 0.693], not
distinguished from the whole-molecule cosine (+0.034 [-0.012, +0.093]) or from the number of heavy
atoms alone (0.720 [0.666, 0.781]), and the change of the mean masked cosine at a ring closure does
not follow the measured gain (rank correlation +0.024 [-0.200, +0.158] in 410 pairs). It belongs to
this paper as a negative result with a size reference: the plan expected peptides to stay hard, and
the one lead, the change of the best masked cosine (+0.290 [+0.062, +0.446]), needs a new test.

A fourth measurement followed on 6 December 2026 (`bilayers/`, plan item M16): is an interface an
object of its own? Of the three sets that the plan named, only the van der Waals Bilayer Database
could be confirmed, so the gate was read on one set: 4,171 bilayers of 350 monolayers, with folds that
hold out whole monolayers and a second set of folds. The gate was not met. The reference of two layers
and the geometry explains most of the binding energy (q² +0.410), and no interface description adds to
it. On the effect of the stacking the reference has no skill (−0.078) and the field of the pairs
between the layers adds +0.135 [+0.095, +0.181] and +0.169 [+0.104, +0.255], but its gain over the plain
cell added to the reference is not decided (+0.161 [−0.028, +0.337]). It belongs to this paper as
a negative result on the question whether an interface needs a class of its own, with one lead: the
field on the dividing plane (+0.074 [+0.018, +0.134] on the binding energy).

A fifth measurement followed on 6 December 2026 (`ocx24/`, plan item EC9): should a catalyst be
described by its whole curve? The public set with curves and structures was the Open Catalyst
Experiments 2024, with 56 electrodes of 52 compositions measured at five current densities. The gate
fixed before the run was not met. A product kernel over catalysts and current density predicts a
new current density better than interpolated separate models for one target of three (the
efficiency of carbon monoxide, +0.061 [+0.003, +0.106]), and the fields of the fitted crystal phases do
not add to a composition reference (−0.019 [−0.076, +0.065]). It belongs to this paper as a negative
result on a small set, with the limits that the diffraction fits are rough and 136 more electrodes
could not be used.

A sixth measurement followed on 6 December 2026 (`ageing/`, plan item BT13, tolerance stage): how
accurately must the film of the negative electrode be known in a cell model? The published cell was
cycled 300 times under seven conditions with each film parameter of five film models changed over
13 points. The gate fixed before the run was met (two changes of the set-up after a first run are
stated in the table). The tolerated shift of a film barrier is 6 to 16 meV, against an error of
0.212 eV for the hop model, and the tolerated shift of the potential of the film-forming reaction is
10 to 95 mV, against 0.390 V for the computed potentials. It belongs to this paper as a result that
closes two parts of the item without a model: a film parameter has to be far more accurate than a
computed barrier or potential. The limit is that the tolerance is a share of a small loss.

### 15. Review

Year 2, after the first four tiers are in print: the CMF series from the 2009 Doklady paper to
the present, organised by what the measurements settled (the alignment decides; the kernel,
the learner, the hyper-parameters and the fourth dimension do not; the co-field has an error
bar and a selectivity; the same kernel reaches atoms, rings, hops, surfaces and crystals).

### 16. The gap of a benzenoid in a frame given by rule

A pilot written for a collaborating group (`results/compas/REPORT.md`), and complete as a
study. The HOMO-LUMO gap of the 8,678 cata-condensed polybenzenoid hydrocarbons of COMPAS-1D,
every molecule in the frame of its own inertia tensor with the signs of the axes fixed by a
rule, so nothing is aligned. The steric field alone reaches a test R² of 0.42, the carbon-class
indicators 0.49, four ring-centred fields (one Gaussian per ring centroid per annulation class)
0.65, the four groups together 0.78, and a ring field weighted by the Clar-sextet share takes
that to 0.87 (MAE 0.11 eV). The result the paper rests on is the size extrapolation: trained on
fewer than N rings and tested on N, every representation without a ring field has negative R²
and every one with it is positive (0.44 to 0.78), where a random forest on descriptors, 0.91 on
random splits, is negative. The co-field over a six-ring reference and the per-ring
contributions are the reading. The follow-ups of 30 October are in the table: the Gaussian layer
gains as much on the extrapolation splits, the resolution was the nonlinearity and not the width,
2,000 landmarks give the same model as 500, and a HOMA ring field stands in for NICS.

What must be stated, since a reader will know it: the equivariant networks of Weiss et al.
reach 0.011 to 0.015 eV on random splits of the same molecules, ten times better. The claim is
not accuracy; it is that a linear model in closed form with ten fields extrapolates in size
where nothing published has been measured to, and can be read ring by ring.

Before submission: the open items of the pilot in order (a skeleton frame, a kernel invariant
to the flip of the plane, a NICS field from the ORCA stage); the collaborating group's reading
of the co-fields. Co-authorship with that group is the natural form.

### 17. The barrier of a lithium hop from the field around the path

The hop is the sample: the environment is cut from the periodic cell about the midpoint of two
lithium sites with the migrating ion removed, the frame is the hop itself, and the rotation about
it is averaged in closed form (the overlap kernel with the cosine replaced by a modified Bessel
function), which is what 96 finite poses approximate at the cost of 96 squared. On 1732
symmetry-distinct hops in 472 ternary lithium oxides of the Materials Project, with folds that
hold out whole structures, the rotation-averaged overlap reaches q² +0.65 and 0.33 eV mean
absolute error against +0.49 for the counts about the midpoint and +0.10 for the hop length and
bottleneck; the difference over the counts is +0.16 with an interval of +0.10 to +0.25
(`hops/`). Partial occupancy enters as the exact mean field, which lets the conductor families
with disordered sites into the set (plan item M2). The co-field along the hop is drawn per field.

**The limitation that decided the venue is removed (6 and 12 November 2026).** The labels
above are bond-valence barriers. Two public sets now place the description against other
people's models on the same labels. On LiTraj (1,801 hops of 393 structures, bond-valence
labels, folds that hold out structures) the kernel reaches q² +0.600, and the published models
+0.94 on 96,849 hops. The distance is the fitting method and not the description: a random
forest on exactly the rows the kernel is built from reaches +0.742, and +0.844 at 0.374 eV when
it also gets the rows before normalisation (`litraj/`). Item M15 measured what that
normalisation removes: on hop environments keeping the length of the row gains +0.144
(`rowlength/`, `colweights/`). On nebDFT2k (1,652 hops of 852 structures with barriers from
nudged-elastic-band DFT) the forest on the invariant field rows reaches 0.212 eV [0.175, 0.259]
mean absolute error on the published test part, against 0.25 to 0.29 eV for the published
structure-to-barrier models and 0.40 eV for the M3GNet network; potentials that run the
elastic band themselves reach 0.07 to 0.11 eV (`nebdft/`). The linear kernel on the same
fields reaches only what the bond-valence barrier alone gives, which must be stated beside the
forest result. An error of 0.21 eV is a factor of about 7,000 in a hop rate at 300 K, so the
accuracy is that of a screen, and paper 24 shows what it gives when carried into a
conductor.

Before submission: a description from the relaxed path or with the vacancy, which is the open
part of the item; the polarisability field the plan names; a co-author from solid-state
ionics. If time runs short the hop table joins paper 14 as one of its cases.

### 18. The fourth dimension, measured

Everything the program can average over, against one well-posed conformation, with the bootstrap
interval of rule 4 on every difference. Conformer ensembles on five routes of placement, none
better than the single conformation on an aligned series (README, "The verdict on the fourth
dimension"); protonation ensembles at pH 0, worse than one state (`protonation/`); the Hammett
ensembles, which change nothing and say why; a short simulation of each ligand in its crystal
site read nine ways, where the reading fixed in advance gains nothing, two of three sets disagree
with the third, and the own-frame control corrects what one set seemed to say (`md/`); the water
of that simulation as a field at the hydration sites, which helps at none of sixteen definitions
of a site, and the pre-registered tests of the definition that failed on a second and a third set
(`solvent/`); and the case a user actually has, a pose that is not known, where the ensemble is
worse and not better. The reader for trajectories and what thinning the frames costs
(`trajectory/`) are the methods section.

The methodological contribution is the design: a reading fixed before the measurement, a
control that destroys the frame, and a definition sweep that reports the range rather than one
point. The positive control is the crystal pose itself, which every ensemble is measured against.

### 19. CMF as a layer of a neural model

The development plan's ND1 to ND3 (the kernel rows as a featuriser, trainable widths and mixing
weights with the co-field kept exportable, field values as node attributes of an equivariant
network) are the content. ND1 was measured on 20 November 2026 on COMPAS-1D and the eight
Sutherland series: the fields as a vector lose nothing against the kernel, and joined with the
learned descriptors of the neural device they lower its error by 0.006 eV on COMPAS-1D. ND2
was measured on 21 November 2026 on the same sets: training the widths and the weights of the
fields gains nothing with the linear kernel, lowers the error of the model with the Gaussian
layer over 1,000 landmarks from 0.074 to 0.058 eV on COMPAS-1D, and does not lower the best
number of ND1. This is a result against paper 16's model. ND14c was measured on 22 November
2026: a network that reads the co-field of the ridge regression at every atom lowers the error
of that ridge regression from 0.114 to 0.083 eV on COMPAS-1D and from 0.742 to 0.514 eV on
1,801 lithium hops. The same network on the plain coordinates of the atoms is as good or
better, so the co-field is not the reason, and the neural device without message passing with
the co-field as atom sensors (0.127 eV) does not beat the ridge regression. ND14a was measured on 23 November 2026: amplitudes that a network on the atoms
learns lower the error of the kernel model from 0.114 to 0.085 eV on COMPAS-1D (0.075 to 0.057 eV
with the Gaussian kernel layer, level with ND2) and are not resolved on six of eight
Sutherland series. ND4b was measured on 3 December 2026: replacing the product of two atom
amplitudes by the inner product of two learned embeddings of three channels does not improve on
one amplitude per atom (0.085 eV for both on COMPAS-1D, interval of the difference -0.0015 to
+0.0010 eV; DHFR -0.028 to +0.019), and the gate is not met. ND4c was measured on 3 December 2026:
training the centres and widths of Gaussian probes does not improve on the same probes left
where they start (difference on COMPAS-1D +0.0021 eV, interval -0.0034 to +0.0121; DHFR -0.040
to +0.033), and the probes are worse than the landmark molecules of ND14a (0.113 against 0.085 eV;
worse in 7 of 8 Sutherland series); the gate is not met. ND9 was measured on 3 December 2026:
steering a pretrained diffusion model (EDM) with the gradient of a fitted model does not raise the
score of a second model fitted on the other half of the series DHFR (judge score 7.06 against
6.99, difference +0.073, interval -0.757 to +0.835, 144 molecules), although the steering model
itself scores the steered molecules higher by 0.6; the gate is not met. ND13 was measured on
4 December 2026 with a flow-matching generator (FlowMol3), which makes molecules with bond orders
(all 72 molecules of each arm counted): steering the end point gains +0.268 (interval -0.331 to
+0.881) in the judge score, and moving the starting noise along the gradient gains +0.907 (+0.347
to +1.466) but only +0.122 (-0.420 to +0.646) over moving it in random directions, so the gain is
the choice of the best of five molecules; the molecule is not a smooth function of the noise; the
gate is not met for either generator. ND10 was measured on
4 December 2026: the electrons of a GFN2-xTB calculation divided over atoms and bond midpoints
make a sixth field that lowers the error on COMPAS-1D by 0.0072 eV (interval -0.0089 to -0.0055)
and on DHFR by 0.016 (-0.036 to +0.004); the gate needs both and is not met. The bond sites carry
the gain, and the field does not replace the electrostatic field. The three other versions of the field autoencoder of E11 were measured on 4 December 2026 (`results/fieldae_versions/`): a model on denoised decoded fields is worse than one on the raw fields (0.176 against 0.145 eV on COMPAS-1D); samples from a variational prior and steps along the gradient of a fitted model give small gains in closeness to the training set and in the measured gap (-0.076 eV against a predicted -1.5 eV); and the code as a kernel view gains 0.010 to 0.017 eV, which two controls without an autoencoder gain by more; a Gaussian kernel added as one more view, with its weight set by the evidence, lowers the error on all of eight logP, solubility, boiling-point and vapour-pressure sets (8.6 % on average at the largest size) and equals the Gaussian layer with a searched width (`results/gauss_view/`). ND14b was measured on 23 November 2026: a kernel on the molecule vector of a trained device
gives the accuracy of the device on COMPAS-1D (0.034 eV) and adds nothing to it, and on the
Sutherland series it does not beat the invariant kernel. ND8 was measured on 1 December 2026: a kernel on the hidden states of a pretrained potential
lowers the cross-validated error on 2,000 molecules of COMPAS-1D from 0.095 eV (invariant
kernel) to 0.031 eV, and adds nothing on the Sutherland series. ND12 was measured on
1 December 2026: a normalizing flow on the landmark features as the density of a series does
not order the errors of the ridge model better than the best one-class score on any of
COMPAS-1D, 2D and 3D, and from 800 molecules on it is worse than a plain Gaussian on the same
coordinates. ND5 was measured on 1 December 2026: a ridge readout of the hidden states of
UMA gives Hirshfeld charges with a mean absolute error of 0.0044 e, but the five fields from these
charges beat the xTB charges on one Sutherland series of eight, and the UMA-relaxed geometry costs
8 to 52 times as much as xtb. ND6 was measured on 2 December 2026: a network that places a
molecule in the frame of a series from one template ligand finds 100 % of 140 held-out ligands within
1 A after a short refinement, as the full search does, at 0.46 s per molecule against 3.03 s; the
network alone finds 99 % in 0.01 s, and 87 % on a protein it has not seen. A blind search of the
same cost finds 84 %, so the network adds value, but against a search of 5 restarts (96 % at 0.88 s)
the saving is a factor of 1.9; for a generated conformation the raw network is better than the
refined pipeline (85 % against 56 % within 0.5 A of the best rigid placement). A network trained
with generated conformations reaches 95 %, against 86 % for the substructure superposition, with no
loss for crystal conformations (one seed, one conformer generator). This holds for proteins seen in
training. With each protein held out the gain is smaller (70 % to 76 %, below the 86 % of the
substructure superposition), and a pre-registered test is not met. The confidence head of the network
ranks failing poses of a new protein poorly (AUROC 0.68); four signals rank them better (0.79 to
0.87), but a pre-registered routing test is not met. ND4d was measured on 7 December 2026 (`results/transformer3d/`): a transformer on the atoms, with no
superposition, has an error of 0.0321 eV on COMPAS-1D against 0.0570 eV for the best field model of ND14a
(difference -0.0249 eV, interval -0.0263 to -0.0234, lower on all five splits), and the gate is met. The
CMF vector with a message-passing network of ND1 is still lower (0.0294 eV), a copy of the transformer that
never sees a coordinate is not worse (0.0263 eV), and one training changes by 0.011 eV by chance, so the
3D distances add nothing that can be shown. The network needs about 2,000 training molecules to match the
field model, and on the eight Sutherland series (66 to 361 molecules) it is worse than the field model in
seven (mean test R2 0.056 against 0.452). It gives no co-field and no Shapley values.

**The paper is counted since 11 December 2026.** The comparison with the published networks is
in its own numbers: the best trained model on the field (ND1) reaches 0.029 eV on COMPAS-1D, the
plain transformer 0.032 eV, and the published equivariant networks 0.011 to 0.015 eV. The claim
in one sentence: a trained layer on the field helps where there are thousands of molecules and
not where there are hundreds, a network needs about 2,000 molecules to match the field model,
and a copy of the transformer that never sees a coordinate is as good as the one that does, so
on this set the three-dimensional arrangement is not what the networks learn. Nine of the
sixteen items did not meet their gate, and the paper reports each with its gate. The one piece
of software that comes out of the series is the pose network (ND6): it places 95 % of generated
conformations within 0.5 Å of the best rigid placement for proteins seen in training, the
refinement step harms a generated conformation, and for a protein not seen in training the
substructure superposition is still better. Venue: J. Chem. Inf. Model. or Digital Discovery.
Before submission: a second seed and a second conformer generator for the pose network; the
published networks' own split on COMPAS-1D, which Weiss et al. publish, run once.

### 20. A kinetic selectivity as the activity: the frame measured on a catalyst series

The claim: a measured enantioselectivity is a free-energy difference between two transition
states, and a congeneric catalyst series with the reaction centre as its frame is a CMF problem
like any binding series. On the 1,075 N,S-acetal formations of Zahrt et al. (Science 2019), the
field model of the 43 chiral phosphoric acids, with the 25 substrate combinations as endpoints of
one multi-task model, reaches the published accuracy on both of the paper's splits (0.224
kcal/mol on a catalyst it has not seen, 0.149 to 0.164 on a reaction of one it has; published
0.211 and 0.161). The second table measures the shared frame, which the binding sets can never
isolate because their alignment is itself uncertain: the same fields through the
rotation-invariant kernel give q² 0.70 where the framed kernel gives 0.82, a difference of
+0.13 [+0.05, +0.26] over the catalysts, with the width of the invariant kernel chosen by the
evidence. That is a measured gain and a modest one. (Until 14 November 2026 this paragraph quoted
0.26 and called the frame most of the result. One faulty structure, the catalyst with SF5 groups,
and an invariant kernel that was run at its default width only had produced that number; both
are corrected. The claim of this paper is weaker for it, and the statement in its status column
stands: it is a section of paper 2.) The co-field is a map of where bulk helps and where it
hurts in the acid's own frame, which the published steric-occupancy descriptor cannot draw.

Source material: `results/denmark/` (`table.md`, `cofields.png`), `examples/make_denmark_examples.py`,
`benchmarks/run_denmark.py`, manual section *A kinetic selectivity as the activity*. Venue:
J. Chem. Inf. Model. or J. Org. Chem.; ACS Catalysis would ask for a designed catalyst made
and tested, which is outside this repository.

What stands in the way of a paper of its own, and what the judgement of 5 November 2026
says. Matching the published accuracy is not news: this set has been modelled by at least six
groups since 2019, and 0.15 to 0.22 kcal/mol is where every method lands, so the paper cannot
lead with the error. The splits are not the paper's: leave-one-catalyst-out trains on 42
catalysts where the published model trained on 24, so the fair comparison runs the published
600/475 design and the DeepReac catalyst folds, both available, an afternoon of runs. The frame
result is measured on one series, and "a frame beats no frame on a congeneric series" will be
read as obvious unless it is shown twice; the Denmark group's expanded set of the same reaction
(13 thiols, 2,795 reactions, in a 2025 preprint on Bayesian optimisation) is the near one and a
Sigman-type ligand library the independent one. The thiol holdout fails (0.406 against a
baseline of 0.399) because the substrate side is one-hot, so the model ranks catalysts and does
not take a new substrate; a substrate field aligned on the reacting group is a week of work.
Two cheap loose ends: the axial configuration of the 43 catalysts is consistent but not known to
be (R) or (S) from the source files, which the paper's supplementary material settles, and the
two worst catalysts (a benzyl and a silyl substituent) are a single conformer choice that the
ensemble option would test.

Until those are in hand the result is a section of paper 2, the Hammett paper, where the same
construction on constants and on a selectivity make one argument: a reaction centre gives the
frame for free, and the co-field is the sensitivity map of the reaction. With the published
splits, the substrate field and a second series it becomes a paper of its own. The data files
are the paper's supplementary material fetched from a public copy, so either paper cites them
and redistributes nothing.

**The second catalytic table, measured 15 November 2026 (plan item PO2).** The paragraph above
asks for the frame result to be shown twice. The Buchwald-Hartwig yield screen (Ahneman et al.,
Science 2018; 3,955 couplings of 15 aryl halides and 22 isoxazole additives under 4 ligands and
3 bases) is the second test, and the frame does not pass it. Each aryl halide is in the frame of
its C-X bond and each additive in the frame of its N-O bond, inside an ANOVA kernel over the four
components, with every setting chosen inside the training part. The frame loses to the same
fields without a frame on new additives (−0.133 in R² on the four published additive tests,
−0.112 [−0.184, −0.029] with each additive held out) and is level on new aryl halides (−0.004
[−0.076, +0.063]). Fingerprints are the best description of the additives (0.727 on the
published tests, Yield-BERT 0.73) and every structure-based description is level on new aryl
halides (0.70 to 0.72 against 0.24 for names). The table adds one methods result of its own:
on a factorial set (5 arenes × 3 halogens) a linear field kernel is a Free-Wilson model, with
rank 7 of 15, and only a nonlinear layer can fit the pair effects of the yields (+0.076 on the
random splits). Source material: `results/buchwald/` (`table.md`, `summary.json`),
`examples/make_buchwald_examples.py`, `benchmarks/run_buchwald.py`, manual section *A reaction
yield as the activity*.

What this does to the paper. The claim "a reaction centre gives the frame for free, and the frame
adds accuracy" is now false as a general claim: it held on the catalysts, where the varying
groups sit at the same places relative to the acid, and failed on the additives, where they
differ in a few small substituents. The claim that survives is a condition: a frame adds accuracy
when the parts that change occupy comparable places in it, and the comparison against the
invariant kernel is the test that says whether they do. That is a fair section of paper 2 with
both tables, and it is not yet a paper of its own. The Free-Wilson result belongs in the software
paper (paper 1), beside its attribution under a nonlinear kernel, rather than here. Readiness
unchanged: a section of paper 2.

### 21. A congeneric series in the crystal sense: defect arrangements

**The claim in one sentence: averaging the overlap kernel over the symmetry operations of the host
makes two defect arrangements comparable, and on a public set of DFT energies that kernel is level
with a published graph network, although not yet under the same split, and extrapolates where a
histogram of distances does not.**

This is the measurement that places the capability of paper 14 against the methods a materials
reader knows. The set is the one case where the frame is free: one lattice, one host, 5,933
DFT-labelled cells per material, and nothing to rescale.

**Item M14 is done (1 November 2026) on a public set**, and it is what makes the periodic
overlap kernel a paper of its own rather than a section of paper 14: 2DMD, one to three point
defects on the 8 x 8 supercell of MoS2 and of WSe2, 5,933 DFT-labelled cells per material on
one lattice, where the frame is free and nothing has to be rescaled to get it. With the kernel
averaged over the 768 operations of the host the arrangement kernel reaches 1.8 and 5.2 meV per
defect site on 2,000 cells against 8.3 and 15.7 for the periodic autocorrelation, 41 for the
count kernel and 60 for the fixed frame, and 1.9 and 4.4 against 3.0 and 6.0 on all 5,933 cells
(the paired intervals exclude zero at both sizes; the lead is a factor of three to four at
2,000 cells and 1.0 and 1.5 meV at 5,933); it extrapolates
from one and two defects to three where the autocorrelation does not; and its per-defect
contributions are the single-defect energies of the set to 0.2 eV. The published errors on this
set are 2.6 and 4.8 meV for a sparse graph network and 11.8 and 14.7 for gradient boosting on
descriptors, on the authors' own split. **This is the claim of the paper: the symmetry average
makes a count kernel of the linear overlap and an arrangement kernel of the layer, and the
comparison with the graph networks has to be made under one split before "better" is claimed.**
The beta-Li3PO4 vacancy series remains the case the
conductivity literature argues about, and can be a case study of this paper at the measured
cost of two nights of one workstation; the co-field of a vacancy energy read on the oxygens that
coordinate it is still the figure the grant paragraph of the Li3PO4/Li3BP2O8/LiBO2 study needs.

**Item M11 is done (2 November 2026)**, and it turns the acquisition sections of this
program into a crystal design section with a result that is partly a warning. The generator is
the piece that was missing: a prototype cell with site classes, composition or arrangement
substitution, indexing that builds one candidate from one integer so a sample can be drawn from an
enumeration of millions, and the symmetry of the prototype as the test for which candidates are
one structure. **The section this supports is "a budget, a prototype and a loop"**, and its gate
is met: on 4,000 cells of `matbench_perovskites`, with 100 calls after a start set of 100, the
greedy rule reaches the best cell of the pool (median rank 1 of 4,000, the best one per cent after
a median of 8 calls) and improves on its start set in 7 of the 10 runs, where one of the ten start
sets already held the best cell. Random choice is at chance (median rank 27 and 14 for the 125 and
200 cells it computes). The result that should lead the section, though, is the failure next to it:
on the 2DMD defect series the same rule reaches median rank 1 of 2,000 on WSe2 in 10 of 10 runs and
is worse than random choice on MoS2 (median rank 10, the best one per cent in 0 of 10), and the
reason is not the accuracy of the model. On MoS2 the model orders the candidates it has not
computed with rank correlation +0.87 and R² +0.84, above the perovskite pool at its best, and still
puts the best arrangement at place 894 of 1,900, because that arrangement lies 0.41 eV below the
rest of the best one per cent, while on WSe2 the best one per cent lies within 0.002 eV of the best
cell. **The sentence the section exists for: for a design loop the number to report is where the
model puts the best candidate, not how well it predicts on average, and the rule must be chosen
for the pool.** Two limits must be stated with it. **No DFT or machine-learned-potential oracle was
run** -- the closed loop is measured with an EMT calculator, which is why the whole pool could also
be computed exhaustively and the rank made exact -- and the perovskite composition space is already
98.4 % computed in the published set, so a design claim worth making needs a space nobody has
enumerated, for which the A2BB'O6 prototype (140,608 candidates, none computed) is ready.

Before submission: the comparison with the published networks under one split, since the
authors' own split and ours are not the same; a materials co-author for the reading of the
per-defect contributions. The beta-Li3PO4 vacancy series is the optional case study, at the
measured cost of two nights of one workstation.

### 22. Fields of electrochemical objects: where the arrangement beats the composition

**The claim in one sentence: an average over a whole cell or over a liquid belongs to the
composition, while the energy of one object belongs to its field, and six targets fall on one side
or the other.**

The papers of this program have asked whether a field description helps. These items answer a
sharper question, which a referee can check on each target: the cell voltage and the electrolyte
conductivity go to the composition, the reduction potential of one complex and the binding energy
of one cation go to the fields. The boundary is the result, and the rule it suggests is simple: a
field describes one object, so a target that is an average over many objects is not its target.

**Items BT1 to BT3 are done (3 November 2026)**, and what they add to this paper is a
measured negative result with a baseline strong enough to make it one, which is what rule 3 of
this plan asks for. The property is the **average voltage** of an insertion electrode, and the
data route is worth a methods paragraph of its own: the Materials Project serves structures and
formation energies through OPTIMADE without an account, a formation energy carries the elemental
reference, so elemental lithium cancels in the voltage and V follows from two formation energies
per host formula unit. 303 insertion pairs over 157 host frameworks were built that way,
from 19,412 public structures in four minutes of fetching, with no key and no licence question.
Before the set was used, the reconstruction was checked against four textbook cathodes: it is
0.39 V low on average and low every time (LiCoO2
3.77 against 4.10, LiFePO4
3.33 against 3.45), because the energies carry
none of the corrections a battery database applies. On five folds that keep a host framework
together, the mean absolute error is 0.569 +/- 0.115 V for a
linear kernel on the element fractions and the crystal descriptors of item BT2,
0.650 +/- 0.146 V for the periodic autocorrelation kernel of
the fields and 0.582 +/- 0.117 V for the two together, against
1.203 V for predicting the mean voltage of the set. **The sentence the
section exists for: an average voltage is a thermodynamic property of a composition, and on this
set the arrangement of the atoms adds nothing to the composition that the fold-to-fold spread
does not cover.** Three things must be stated with it: the target carries the
0.39 V offset above, the pairs are matched by host *composition* and
not by host *structure*, so a topotactic criterion would refuse some of them, and the set holds
lithium alloys (Li-Mg, Li-Sn, Li-Si and the rest, mean voltage 0.34 V) beside the oxide and
phosphate cathodes. Item BT6, done the same day, closes the question from the other side: the
difference of the two cells' fields is itself a field in the cell, 42 of the 303 pairs have the
single lattice a difference needs, and over those the difference field is +0.090 V [-0.034, +0.216]
against the lithiated cell alone and +0.134 V [+0.004, +0.273] against the element fractions, so
the pair as the sample changes nothing. What it does give the paper is a measured geometric fact:
the inserted ion sits in 5.0 +/- 1.1 oxygens at 2.22 +/- 0.13 angstrom over 33 hosts. Item BT1 is
the repair this measurement needed on the way: a part-delithiated
composition had no charge-balanced assignment of oxidation states, so its electrostatic field was
built from the electronegativity proxy without a word, and one guess (Li(0.5)FePO4 as Fe(II)) was
returned although it leaves half a charge over.

**Item EC7 is done (4 November 2026) and it is the positive result this section needs.** The
property is not the electrode but the electrolyte: the energy a cation gains from a solvent
molecule. The set is public and needed no computing of our own -- 1,085 saturated acyclic ethers
with the binding energy of Li(+), Na(+) and Mg(2+) at wB97X-D3/def2-TZVP and the relaxed geometry
of 1,050 lithium complexes, from Wang, Yang, Harris and Gomez-Bombarelli, Chem. Commun. 56 (2020)
8920. Three results belong in the paper. **First, a prediction that needs no model at all**: a
probe field is a map of an energy, so its deepest point is where the ion should sit, and the
lithium probe field puts it 0.36 +/- 0.55 angstrom from the lithium the DFT relaxation placed,
within 1.0 angstrom in 97 per cent of the complexes, against 0.65 +/- 0.74 angstrom for the
centroid of the oxygens. **Second, the arrangement beats the composition here**, which is the
opposite of what the voltage section above reports: by nested cross-validation with no frame, the
mean absolute error on Li(+), Na(+) and Mg(2+) is 0.117, 0.171 and 0.254 eV for the five fields
with the ion probe, against 0.296, 0.279 and 0.505 eV for the oxygen count with the
carbon-to-oxygen ratio, and 0.454, 0.449 and 1.235 eV for predicting the mean. The ion probe beats
the electrostatic field alone by 0.069 eV [0.060, 0.078] on lithium, which is the comparison the
plan item set. **Third, the selectivity between two ions is nearly unpredictable and the reason is
in the probe's own definition**: the lithium-minus-sodium difference has a spread of 0.364 eV, no
relation to the oxygen count (-0.049), and the best field model reaches q2 +0.218; a second
singly charged probe beside the first adds nothing (+0.001 eV [-0.000, +0.003]), because an ion
probe is the electrostatic potential sampled at one distance and two monovalent ions differ by
their polarisation, which a fixed probe charge cannot carry. The three ions as three endpoints of
one kernel (item E1) add a readable covariance: lithium is related to magnesium (0.46) more
closely than to sodium (0.27), so the size of the ion decides which endpoint helps another, not
its charge. Two limits must be stated: the geometries are the lithium complexes, so the sodium and
magnesium models stand on a lithium-shaped conformation, and the targets are gas-phase
one-to-one complexes rather than solvation free energies.

**Item BT4 is done (4 November 2026) and it answers the question item EC7 leaves open**: is the
solvent molecule the right object, or is the complex? `cmfqsar/solvation.py` places one to six
solvent molecules, and optionally an anion, around a cation, optimises the complex with GFN2-xTB
and frames it on the ion with the coordination polyhedron fixing the orientation. Three results
belong in the paper, and one of them is a method caveat worth stating for its own sake.
**The builder works where the molecule is small and loses the longer chains.** Measured against
150 of the 1,050 DFT-relaxed Li(+)-ether complexes: it reaches 3.81 +/- 0.84 of the 4.24 +/- 0.87
oxygens that touch the ion, with a mean Li-O distance of 1.926 against 1.995 angstrom, and its
binding energies correlate +0.555 with the published ones, while xTB re-optimising the published
geometry correlates +0.907. The reason is measured: the five starting conformers of one molecule
spread 1.52 +/- 0.71 eV, so the start decides. **GFN2-xTB overbinds a lithium ion to an ether by
1.323 eV and still ranks the complexes at +0.907**, which is a sentence any paper using
tight-binding energies for this chemistry should carry. **The gate is met by a small margin:**
on 1,048 complexes the alignment-free model of the complex gives 0.114 +/- 0.013 eV against
0.124 +/- 0.016 for the free solvent, a paired gain of 0.010 eV [0.004, 0.016] on a set where
predicting the mean costs 0.454 eV. The frame, which was the item's structural promise, costs
0.018 eV [0.010, 0.027] and lets the ion add nothing (+0.002 eV [-0.003, +0.008]); what it buys
is the co-field, which the alignment-free kernel cannot have, and that co-field passes its own
reading gate -- the electrostatic one has its largest magnitude 1.37 angstrom from the ion and
1.37 from the nearest donor oxygen, while the hydrogen-bond donor field, which an ether cannot
fill, points 12.5 angstrom away. A computed series of 19 carbonates, ethers and fluorinated
ethers adds two readings a reviewer can check against the literature: FEC binds 0.29 eV less than
EC, and the fluorinated ethers hold their fourth molecule at a desolvation energy of 0.02 to
0.33 eV against 0.92 to 1.35 eV for the carbonates, which is why they are used as diluents.

**Item BT5 is done (4 November 2026) and it settles the fourth-dimension question for an
electrolyte**: is a distribution of solvation shells worth sampling, or is one optimised complex
enough? `cmfqsar/electrolyte.py` runs one bulk box per formulation and `cmfqsar/shells.py` cuts
every molecule with a donor atom within 2.613 angstrom of a lithium ion out of the trajectory,
repairs the periodic boundary, thins the shells to 16 representatives weighted by population, and
hands them to the ensemble builder of item D4. Four results belong in the paper.

**A distribution of shells is one field, which is why this costs almost nothing.** The field is a
sum of Gaussian functions on atoms and the kernel is bilinear, so the weighted mean field of a set
of shells is itself a field whose atoms are all the shells' atoms. The kernel of two such mean
fields is exactly the weighted mean of the shell-to-shell kernels, the matrix stays positive
definite, and the model stays linear in the mean field, so the co-field and the Shapley
decomposition keep their meaning. This is a general statement about the method and not about
electrolytes, and it is the part of the item most worth writing down.

**The answer depends on the target, in the way predicted in advance.** On 62 LiPF6 formulations
over 22 solvent compositions, with measured conductivities from CALiSol-23 and only the descriptor
computed, the sampled shells beat the single optimised complex on the activation energy at 298 K by
0.323 kJ/mol [-0.082, +0.786] on random folds and 0.546 kJ/mol [+0.137, +1.038] on folds grouped
by composition, where predicting the mean costs 3.535 kJ/mol; on the conductivity at the same
temperature there is no gain at all (-0.016 [-0.036, +0.004] and +0.000 [-0.018, +0.019]). Those
numbers are the ones item D11 left behind: until the charge model was repaired, 72 % of these
shells carried a spurious net charge of +1, and correcting it cost the shell model enough to take
the random-fold interval off the clear-of-zero list while leaving the grouped-fold one and both
fold-chosen-weight variants on it. A paper that reports the first set would be reporting an
artefact, and the episode is itself the argument for the reporting rule of item EC6: a number is
only as good as the inputs it was computed from, and both have to be re-measured together. The
reason was stated before the measurement: an ion moves by leaving one shell and entering the next,
so the barrier is the quantity a distribution of shells has a claim on, while a conductivity at one
temperature is set largely by how much salt is dissolved and how viscous the mixture is. A paper
can therefore say what the fourth dimension is for, rather than whether it works.

**An ensemble pays for a frame in a way a single complex does not.** The cation frame of item BT4
costs the sampled shells 0.621 kJ/mol [0.223, 1.003] and 1.230 [0.697, 1.792], against 0.068 kJ/mol
with an interval containing zero for one complex. Sixteen shells have sixteen coordination
polyhedra, and one frame cannot hold them all. This is the sharpest statement in the battery tier
about the cost of the co-field, because the co-field needs the frame: the picture and the
prediction are in competition here, and the paper should present both readings rather than the
better one. The co-field itself is readable -- with the donor atoms at 2.14 +/- 0.17 angstrom from
the ion, the hydrophobic field peaks 0.41 angstrom from a coordinating atom, the hydrogen-bond
acceptor field 1.12 and the electrostatic field 1.22, while the hydrogen-bond donor field, which a
carbonate cannot fill, carries exactly zero weight.

**The composition is still the baseline that is not beaten**, as in items BT1 to BT3 and BT6. The
shell field draws level with the molality and the solvent weight fractions on the activation energy
(-0.081 [-0.397, +0.256]) and is behind them on the conductivity. Four battery items now say the
same thing, and the honest framing for the paper is that a field describes one object while these
targets are averages over a whole liquid.

Two limits must be stated. The force field is not polarisable, so the 6.95 +/- 0.40 donor atoms at
the ion are above the 4.24 oxygens item BT4 measured on complexes relaxed with density functional
theory; and the alignment-free comparison model for the optimised complex was added after the
framed comparison was seen to fail, so the gate's pass rests on a model chosen for a stated reason
but after the first numbers, which the gain holding in both fold schemes and under a free kernel
weight supports but does not erase.

**Item EC1 is done (5 November 2026) and it is a negative result with a measured cause**, which is
worth a short section rather than a paper. The quantum stage can now be told the oxidation state,
the spin state and the solvent: `charge` and `multiplicity` are read from the record (a
multiplicity of the wrong parity for the electron count is refused, not adjusted), a continuum
solvent is named either by a name ORCA knows or by its dielectric constant and refractive index, a
def2 effective core potential is named explicitly from rubidium upward, the Mulliken spin
populations of both ionic states arrive as `prop:spin_anion` and `prop:spin_cation`, and
`cdft.py` reads the electrostatic-potential cube. Two things make this publishable.

**The spin population of a radical anion is a field, and on a series with one redox centre it is
nearly a constant.** On 69 substituted phenazines with computed one-electron reduction potentials,
the populations behave exactly as they should — they sum to 1.0000 +/- 0.0000, as a doublet must,
and 34.5 +/- 5.9 % of the unpaired electron sits on the two core nitrogens — and the field built
from them predicts nothing: 0.290 V against the 0.285 V of the training mean. Nor does any other
quantum field improve on the five ordinary ones: Hirshfeld charge +0.006 V [-0.016, +0.028], the
Fukui fields +0.007 [-0.012, +0.029], all of them together +0.007 [-0.015, +0.031]. The cause is
measurable in one table. The kernel is a normalised field overlap, so what matters is how much a
field varies across the series, and through the spin field two members are 0.910 +/- 0.127 alike,
through f+ 0.953 +/- 0.032, against 0.315 for the electrostatic field and 0.344 for the Hirshfeld
charge field. The added electron goes to the same place in every member, so the field that says
where it went cannot separate two of them. The co-field confirms it: the Hirshfeld charge field
carries twice the weight of anything else and peaks 2.87 angstrom from the nearest core nitrogen,
among the substituents.

**The general claim this supports** is about descriptors and not about electrochemistry: a
physically correct description of the property being predicted is worthless to a kernel method
when the series does not vary in it. That is a statement a referee can check from the similarity
table, and it names the series the spin field is for — one whose members reduce at different
places, such as a quinone with two competing centres — rather than one fixed core with different
substituents.

Two limits must be stated. The target is computed and not measured, and it comes from the same
kind of calculation as the spin field, so the electron affinity alone (one number, no geometry,
correlated +0.77 with the target) is the control that separates "the field predicts the potential"
from "the field recovers the global number"; no field beats it with an interval excluding zero.
And with a source table held out, nothing separates at all: every model sits near 0.23 V against a
training mean of 0.285 V, so this series supports a statement about which fields are redundant and
not about what any of them can extrapolate.

**Item EC4 is done (5 November 2026) and it is the first inorganic target where a field beats a
composition.** The item's contribution to a paper is two findings and one repair, and the repair
is worth stating first because it is the kind of fault a reader can check for in their own code: a
single d-block metal atom makes the Gasteiger charge scheme return "not a number" for *every* atom
of a molecule, so the electrostatic field of a coordination complex was identically zero — 197 of
200 iron complexes checked — which is not an error message and not a field.

The first finding is a comparison that went the other way from the battery items. On 2216
iron(II) complexes from the structural database with a computed Fe(III)/Fe(II) reduction potential,
the frameless field autocorrelation reaches a mean absolute error of 0.253 V against 0.313 V for
the element counts with the metal site, a paired difference of +0.060 V [+0.049, +0.071] that
survives holding whole coordination spheres out of training. Items BT1 to BT3 found the composition
ahead of every field on an average cell voltage; the difference is what the target is, since a
voltage is set by what the cell is made of and the potential of one complex by what sits around
its metal and how. A paper can put the two side by side and name the boundary rather than claim a
method is better in general.

The second finding is about the frame, and it is quantitative. The overlap kernel on the same
complexes in the frame their file happens to carry scores 0.490 V against a training-mean error of
0.523 V (R² = +0.083): with no shared frame, that kernel learns almost nothing. Putting each
complex in the frame of its own metal and principal axes is worth +0.188 V [+0.173, +0.202], which
lifts it just past the composition (+0.012 V [+0.001, +0.022]) and still leaves it behind the
kernel that needs no frame (+0.049 V [+0.039, +0.058]). On a congeneric nickel series, where the
first coordination spheres can be matched onto each other to 0.03 angstrom, the same
principal-axes rule puts the donors 1.82 angstrom from where the match puts them. So a rule frame
is far better than no frame, barely better than no geometry at all, worse than a matched frame,
and worse than not needing one — four statements a referee can check from one table.

The gate of the item is passed on that nickel series: 25 substituted triaqua
nickel–bis(pyrazolyl)pyridine complexes, where the five ordinary fields reach 0.150 V on the
Ni(III)/Ni(II) potential against 0.345 V for the natural population analysis of the calculation
that produced the target, a difference of +0.195 V [+0.068, +0.321]. The co-field places its
largest weights 4.5 to 7.3 angstrom from the nickel atom, among the substituents rather than at
the metal or its donors, which is the second-sphere effect the molecular-electrocatalysis
literature describes. The limits are the usual two and must be stated: both targets are computed
rather than measured, and neither series varies the metal, so nothing here supports a claim about
transferring a model between metals.

Before submission: every target of this paper is computed rather than measured, which the paper
states in the abstract, and two of the sets carry a stated offset (the reconstructed voltage is
0.39 V low, GFN2-xTB overbinds a lithium ion to an ether by 1.323 eV). A measured series for one
of the four targets would make the boundary statement stronger; none was found that is machine
readable.

### 23. A spectrum as the sample

**The claim in one sentence: a spectrum is a field on one axis, it predicts a property where the
spectrum holds the cause and nowhere else, and a correlation computed before any fit says which
case a pair of spectrum and property is.**

The construction is the CMF one with a wavenumber or an angle in place of space: lines are
Gaussian functions, the kernel of two spectra has a closed form, and the co-spectrum is the
co-field on the axis (`cmfqsar/spectrum.py`; maps with two axes in `spectrum2d.py`). Four results
belong in the paper.

**The rule, with a case on each side.** A computed infrared spectrum predicts the measured Hammett
constant of 189 benzoic acids at q² +0.809 with whole substituents held out, +0.111 [+0.023,
+0.244] above the five fields and +0.067 [+0.015, +0.130] above a linear regression on the
position of the carbonyl band (`spectra_ir/`). An X-ray or neutron powder pattern predicts the
highest phonon frequency of 1,265 crystals barely better than the mean (294 and 278 cm⁻¹
against 324) while the composition reaches 98 (`spectra/`): a diffraction pattern does not name
the elements, and the masses decide that frequency. The target alignment, which needs no fit,
gave +0.438 for the infrared spectrum and +0.009 for the powder pattern before either model was
fitted. The co-spectrum is read by region and out of fold: the O-H and C=O stretching regions
carry the Hammett constant (+0.82 and +0.79), against +0.20 at most for scrambled constants. Two
limits must be stated: the spectrum is computed by a density functional on its own optimised
geometry, so its gain over the five fields is what a quantum calculation knows, and quantum
charges in the electrostatic field hold the same information (not separated, +0.010).

**A bridge between two levels of theory.** The spectrum from one density functional (B97-3c)
finds its own acid among the 189 in a library computed with another (r2SCAN-3c) in 99.6 % of the
queries; with GFN2-xTB as the query it is 42 %, and GFN2-xTB started from the density-functional
geometries gives 43 %, so the limit is the tight-binding method and not the geometry
(`spectra_bridge/`). Kernel canonical
correlation of a structural kernel and the spectrum kernel, given no target, finds as its first
pair a direction that follows the Hammett constant (r -0.79 on the structure side, -0.83 on the
spectrum side), carried by the O-H and C=O stretching bands.

**Measured spectra.** Among 2,079 measured infrared spectra of 1,912 compounds (Chemotion,
CC BY-SA), the kernel of the slopes finds the other spectrum of the same compound first in
87.6 %, the plain kernel in 59.9 % (`spectra_measured/`): a measured curve has a baseline, and
the slope removes it.
A measured query against a computed library of the same 230 small compounds puts the right
compound first in 32.3 % with B97-3c and in 11.3 % with GFN2-xTB, and among the first ten in 72 %
and 37 % (`spectra_computed/`). That is a short list and not an identification, and the paper
says which limit is next: the molecule alone in the gas phase, since compounds with a
hydrogen-bond donor are found less often (28.9 % against 46.1 % with B97-3c).

**The chemometric tasks, where the kernel equals PLS.** Amounts in four-component mixtures:
equal to PLS within 0.0001, and a fraction is found by dividing the predicted amounts by their
sum (`mixtures/`). Fluorescence maps of 104 honeys and 240 olive oils: the kernel Fisher
discriminant and kernel ridge equal PLS within their intervals, which the kernel correlation of
0.96 to 1.00 between a smoothed and an unsmoothed map said in advance; on simulated peak lists a
kernel on the peaks gains 6 to 9 points over bins, and only when the peaks move
(`fluorescence/`). Calibration transfer between near-infrared instruments (corn and tablets):
centring each instrument without any standard sample brings the error from 0.9 to 2.7 to 0.33 to
0.52 of the spread of the property, which is close to piecewise direct standardisation with eight
standards; the fitted shift and width add nothing (`calibration_transfer/`). These three are
the negative half of the paper and its control: where the kernel is the linear model of the
field, it is PLS, and what gains is the treatment of the data.

Before submission: a measured spectrum with a measured property (half (b) of item SP1); measured
mixtures of known composition (half (b) of SP6); a set of measured peak lists with a class per
sample (SP4); a co-author from analytical chemistry or chemometrics.

### 24. From a field model to a battery cell model

**The claim in one sentence: a CMF model can hand a physical cell model a parameter set with a
calibrated interval on every parameter, a tolerance stage run first says which parameters matter,
and where an error is a bias a calibrated interval is still the wrong answer.**

This is the paper of the multiscale items. Its material is a chain: a prediction with a standard
deviation in its own units (item MS1), a rule that sends the uncertain predictions to a more
expensive method, the barrier carried into a conductor (MS8), and a full parameter set for the
cell model that a battery engineer would run (MS9), with the electrolyte parameters that the
program does not yet predict as the open items BT9 to BT12.

**The rule on DFT barriers.** On the nebDFT2k hops of paper 17 all four standard deviations are
calibrated (z rms 0.99 to 1.01). The spread of the trees of the forest orders the errors (rank
correlation +0.45), the kernel variances barely do (+0.03 to +0.16). Sending 20 % of the hops to
DFT brings the error of the rest from 0.222 to 0.168 eV; halving it needs 76 % (`nebdft/`, the
rule). On the 13 disordered conductors the interval of the activation energy is two to three
times the spread of the barriers, about 1 eV wide, and the model does not carry over to them
(`conductors/`).

**The cell model.** PyBaMM with the published Chen 2020 cell. Four parameters are predicted: the
cathode diffusivity from the hop barrier, the voltage of the cathode, the electrolyte conductivity
from the sampled shells of item BT5, and the Bruggeman exponent from a two-phase field. Every
deviation is calibrated (z rms 0.98 to 1.07), and the gate is not met: the interval of the
Bruggeman exponent misses the published capacity curve, and the voltage, not the diffusion,
takes most of the spread (72.8 % against 27.2 %). The finding a reader can use elsewhere is about
the tolerance: a first scan found a narrower diffusivity interval "narrow enough" by its width,
and that interval closed on 0.611 A.h, the wrong capacity. A tolerance must also say whether it
still holds the published value (`cellmodel/`). The same scheme with a field model in every
channel runs and is calibrated in every channel, and the field models have the larger error in
three channels of four (`cellmodel_fields/`); the paper keeps the two claims apart: the scheme is
implemented with fields throughout, and the usable cell prediction comes from the electrolyte.

**The electrolyte at faster discharge and in the cold.** The predicted conductivity holds the
measured capacity in 8 of 8 conditions against the CALiSol measurement and in 6 of 8 against
Landesfeind and Gasteiger (2019), who measured all four transport parameters; it misses in the
coldest cells, where one activation energy no longer describes the conductivity. With all four
measured, the Bruggeman miss at 2.5C shrinks from 0.53 to 0.035 A.h, so most of that miss was the
published electrolyte. The tolerance stage of BT9 to BT12 orders what is missing: the salt
diffusion coefficient under every condition, the transference number and the thermodynamic
factor only in the cold, the activation energy of charge transfer only in the cold and to about
15 kJ/mol. The diffusion coefficient from molecular dynamics, with the ion charges scaled by 0.7,
is 0.35 to 1.07 of the measured one over 0.1 to 3 mol/L and fails its 10 % gate as simulated; in
the cell at 298 K the simulated values cost under 5 % of the capacity up to 2C (`diffusion/`). For
the activation energy of charge transfer, 92 measured values from 16 studies show that the mean
per electrode is enough in a carbonate electrolyte, and that across solvents a linear regression
on the binding energy of Li⁺ gains 7.6 kJ/mol [+0.2, +13.2] for one-donor solvents; no field
model was built, because the table cannot separate one from that regression
(`charge_transfer/`).

Before submission: the rest of BT9 as the development plan states it; BT11 as an input of BT9;
a co-author from battery modelling. The paper states in its abstract that the cell is one
published cell and which predicted channels are trained on computed rather than measured
targets.

### 25. When does a field carry information beyond a count?

**The claim in one sentence: across the program a single number or a short count of the
surroundings matches the field description more often than not, the cases where the field wins
share one property, and a conditional dependence test asks the question in one step.**

This is route 3 of the venue section, and the one paper of broad interest whose material is in
hand. Every other paper of this plan measures a field against the reference that its own field
asks for; this paper collects those pairs and reads them together. The rule it rests on was learned
item by item and is written in the development plan: a reference must include the one-number
version of what the field could be measuring (a neighbour count, a size, a burial, a composition,
a textbook law), and a reference must not be read at the edge of its search grid.

**Where the count matches the field** (the difference is field minus reference, with its interval
where one was computed):

| Set and item | The reference | Field against it |
|---|---|---|
| 657 point mutants of a protein, segments held out (PP3) | accessible area of the residue, q² +0.522 | typed fields +0.416; the area beats every candidate, 30 of 30 |
| 24 protein domains held out whole (PP2) | count of the atoms around the site, +0.421 | field +0.427; area +0.490 |
| 3,992 substitutions on 308 complexes, SKEMPI (PP6) | buried area, +0.198 | field of the whole complex +0.095 |
| 150 metal particles, geometries held out (NT3) | neighbour pairs in four lattice shells, q² 0.994 | kernel 0.910 |
| 147 carbon nanotubes (NT4) | linear regression on the inverse diameter, 0.953 | fields 0.885 to 0.924 |
| 437 measured optical transitions of nanotubes (NT12) | index over diameter and the diameter, 0.960 | +0.000 [-0.005, +0.006] |
| 2,963 metal clusters, sizes held out (NT12) | neighbour counts and shape numbers, 0.687 | +0.019 [+0.010, +0.035] |
| 2,500 frameworks, families held out (NT10) | six geometry numbers, 0.937 | +0.010 [+0.007, +0.012] |
| hydrogen on 1,928 alloy slabs, sites (EC12) | properties summed over neighbour shells, 0.174 eV | overlap kernel 0.209 eV, +0.035 [+0.024, +0.046] |
| 21 porphyrins with hydrogen and oxygen descriptors (EC11) | Hammett regression | no field kernel beats it |
| 139 single-atom catalysts (EC8) | properties of the metal, +0.75 | whole cell +0.80, cluster +0.59 |
| 665 molecular crystals, melting point (M8) | eight descriptors, +0.704 | molecular field +0.654, periodic field +0.28 |
| 4,074 carbon 1s binding energies (LP6) | bonded neighbours with two tight-binding numbers, 0.30 eV | field with the same two numbers, -0.019 [-0.058, +0.023] |
| 634 peptide mimetics (MC10) | heavy-atom count, AUC 0.720 | masked score 0.596 |
| 72 adsorbates on Fe(110) (tutorial 06) | atoms within 3 Å of the metal, 0.657 | surface kernel 0.655 |
| 303 insertion pairs, average voltage (BT1 to BT3) | element fractions and crystal descriptors, 0.569 V | fields 0.650 V |
| 1,265 crystals, highest phonon frequency from the powder pattern (SP1) | composition, 98 cm⁻¹ | pattern 294 cm⁻¹ |
| 7,316 polymers, glass transition (PL1) | eight descriptors, 0.827 | field 0.782; with counts +0.001 |

**Where the field wins**, and what the cases share: logP against the refitted Crippen increments
(+0.042 to +0.060) and against a topological autocorrelation (+0.019 to +0.022), solubility
against refitted ESOL (+0.055 to +0.12), the boiling point against a topological kernel (+0.15),
the micelle concentration with series held out (field totals 0.613 against 0.413), gas
permeability with polymer groups held out (+0.059 to +0.084, carried by the typing within 3 Å),
the binding energy of a cation to an ether (0.117 against 0.296 eV for the oxygen count), the
reduction potential of 2,216 iron complexes (0.253 against 0.313 V) and 25 nickel complexes (0.150
against 0.345 V), the carbon shift (8.8 against 20.5 ppm), the lithium hop (+0.65 against +0.49),
the defect arrangements of 2DMD (1.9 against 41 meV for the count kernel), the Hammett constant
from an infrared spectrum, and the enantioselectivity of a catalyst in its own frame (0.82 against
0.70 without it). In each the label is set by the arrangement of a few atoms around one site or one
reaction centre, or the varying atoms sit at comparable places in a frame; where the label is an
average over a whole object (a cell, a liquid, a chain, a protein's stability) a count carries it.

**The tool.** The conditional dependence test (`cmfqsar/hsic.py`, `cmf dependence --given`) asks,
given the count, whether the activity still depends on the field, with stratified permutations:
5.2 % false positives with exact strata of the heavy-atom count against 91 % for the plain test;
84 % power at a field signal of 5 % of the variance, where the comparison of two models detects
2.5 %; agreement with the model comparison on 23 of 24 real cases. Two further rules of the paper
are measured elsewhere in the plan: a reference read at the edge of its grid overstated a gap by
40 % (item SP5), and an exact null exposed 260 split pairs (item MC3).

Venue: Nature Machine Intelligence or Nature Computational Science, since the finding concerns
every three-dimensional description and not this one; J. Chem. Inf. Model. otherwise. Before
submission: one script that assembles the table above from the result files, so every row is
reproduced by `benchmarks/run_all.py`; the rows that were measured on one set of folds repeated
(rule of item SP2); and the paper must apply its own rule to the other 26 papers of this plan,
which is the reason it is written early.

### 26. Four physical properties with the invariant kernel

**The claim in one sentence: on public sets of 1,000 to 5,400 molecules with published splits the
rotation-invariant field kernel beats the refitted increment scheme it generalises, and with eight
plain descriptors it equals the published models while keeping the extrapolation they lose.**

The hydrophobic field's sum over a molecule equals the Crippen logP exactly, so a linear
regression on the increments is the reference the field has to beat, and it does: on logP +0.071
and +0.076 in q² against the clogP regression, +0.042 to +0.060 against the refitted increments
and +0.019 to +0.022 against a topological autocorrelation of the same atom types, all intervals
above zero (`results/logp/`; SangsterLogP class P, 2,999 values, and Huuskonen, 1,847). On water
solubility the gain over the refitted ESOL equation is +0.055 to +0.12, and over the five field
totals only +0.010 to +0.017: most of the gain is in the sums of the field weights, not in the
distances (`solubility/`; Delaney, 1,114, and AqSolDB reliable, 1,002). On the normal boiling point
the field kernel is far ahead of the topological one (+0.15 to +0.16) and, with the Joback groups,
reaches 0.947 and 19.3 °C on OPERA's own test set against the published 0.93 and 22.1 °C
(`boiling/`; PHYSPROP 4,059 train, 1,353 test). On the vapour pressure the eight descriptors alone
are ahead of the field (0.893 against 0.874), and the two together reach 0.921 and 1.00 log unit
on the test set, the published numbers (`vapour/`). The default reference this paper leaves for
any new molecular property is the field kernel plus eight descriptors: it equals the classical
descriptor combination on clean data and, unlike it, extrapolates to the heavier eChemPortal sets
(the Joback combinations reach -0.165 and -0.162 there). The fifth set is the critical micelle
concentration of 1,203 surfactants (`cmc/`): with series held out the five field totals win (0.613
against 0.413 for the descriptors and 0.516 for the kernel), and on the published test set the
field with descriptors reaches 0.450 RMSE against 0.346 for the published attention network.

Venue: J. Chem. Inf. Model., J. Cheminformatics or Mol. Inform. Before submission: nothing; the
data statement names the one set whose licence is non-commercial (SurfPro) and the one with no
licence stated (Delaney).

### 27. Polymers as oligomers

**The claim in one sentence: a repeat unit built as an oligomer makes a polymer a sample of this
method; with counts the field equals the published glass-transition model, and on gas
permeability with polymer groups held out it adds to the graph, where the gain is the typing of
neighbours within 3 Å and not the packing.**

`cmfqsar/polymer.py` builds a trimer from a repeat unit with its end-to-end distance held, since a
free force-field optimisation in vacuum folds the chain. On 7,316 glass transitions (PolyMetriX,
22 polymer classes) the field alone is 0.06 to 0.07 behind the descriptors, the central unit with
counts equals the published gradient-boosting model (+0.009 [+0.004, +0.014] on random folds,
+0.001 [-0.021, +0.035] with classes held out) and a fingerprint kernel is best (0.903; `polymer_tg/`).
On the density and the permeability of five gases (RadonPy and a permeability table) the field with
counts beats the bond-count model with counts by +0.059 to +0.084 on new polymer groups for every
gas, with every interval above zero, and not on the density (`polymer_packing/`). Item PL5 asks what
the field sees: no one-number candidate (side-chain fraction, largest side group, van der Waals
volume per mass) removes the margin, the field cut below 3 Å keeps all of it, and the long-range
channels dilute it, so the gain is finer typing of the near neighbours (`polymer_permeability/`).
The periodic chain is worse than the trimer everywhere (`polymer_chain/`), a copolymer as an
ensemble of local environments gains on the electron affinity and not on the ionisation potential
with new monomers held out (`copolymers/`, a computed set), and the ladder-polymer builder did not
meet its gate.

Venue: Macromolecules, J. Polym. Sci. or J. Chem. Inf. Model. Before submission: a measured
copolymer set, of which none open was found; the co-pattern of the permeability model read; a
polymer co-author. If time runs short the glass-transition and permeability tables join paper 25
as two of its rows.

## Sequence

| Tier | When | Papers | Why these first |
|---|---|---|---|
| 0 | Month 1 | Release (item 0) | Done 7 November 2026; every paper cites the DOI |
| 1 | Months 1 to 3 | 1, 2, 9 | 1 and 2 to ChemRxiv in the same week so each cites the other; 9 is the most distinctive result, continues the 2003 paper and now carries the anti-target case |
| 2 | Months 3 to 6 | 3, 4, 25 | 3 and 4 are one argument in two halves; 25 is the paper of broad interest whose material is in hand, and it applies its rule to every later paper, so it goes before them |
| 3 | Months 6 to 9 | 14, 26, 21 | 14 states the second contribution of the program; 26 is ready and rests on public sets with published splits; 21 carries the comparison with the networks for 14 and needs one split |
| 4 | Months 9 to 12 | 16, 10, 22 | The COMPAS pilot, which a collaborating group is waiting for; the atom targets with their three cases; 22 closes the materials group with the boundary statement, now with its catalytic side |
| 5 | Months 12 to 15 | 7, 8, 12 | The co-field read four ways and the pattern map; the posterior with the weighted intervals; the design questions with their three negatives and the herding result |
| 6 | Months 15 to 18 | 5, 6, 19 | The quantum stage with its share of helped series; the corrosion data paper on five nodes; the neural items, now counted |
| 7 | Months 18 to 24 | 17, 23, 13, 27 | 17 needs only its co-author; 23 has results on computed and on measured spectra and holds route 2 of the venue section; 13 is complete; 27 needs a polymer co-author |
| 8 | Year 2 | 18, 11, 24, then 15 | 18 and 11 fold into others if needed; 24 waits for BT9 to BT11 and a co-author in battery modelling; the review comes after tiers 1 to 4 are in print |
| beside the tiers | from month 1 | route 1 of the venue section | a closed loop with experiment needs a partner laboratory before anything is run; the three candidate loops (a prototype space, a designed catalyst, an electrolyte solvent) are named so the conversation can start from a number |

Twenty-seven papers in two years is not realistic for one author, and the plan does not
assume it is. The tiers are an order of priority, and rule 5 limits the work in progress to
three. If time runs out, the papers that fold into others are 12 (into 8), 13 (into 4 and 9), 5
(into 6), 17 (into 14), 21 and 22 (into 14, as the two sections they were until 6 November 2026),
24 (into 22 and 8), 19 (into 16), 26 and 27 (into 25, as rows of its table), 18 (a short
communication) and 11 (a short communication). Papers 1, 2, 3, 4, 9, 10, 14, 16, 23 and 25 do
not fold into anything.

## What each paper still needs, in one table

| # | Open item | Effort |
|---|---|---|
| 0 | Done except the upload to PyPI and the reading of the 30 tables that moved in the reproduction run | days |
| 1 | Figure of the application; nothing else | days |
| 2 | Taft constants, one more scaffold, published DFT σ predictions as the reference, a source for the π values | one to two weeks of runs |
| 3 | Plain 2D baseline on 86 sets, Wilcoxon tests, paired-difference figure; the three diagnostics are in hand | days |
| 4 | Nothing; the enantiomer limitation is stated | none |
| 5 | Bootstrap intervals on the corrosion comparisons; the seven helped series read | days |
| 6 | One single-protocol series beyond Hu 2011 with ten or more compounds, if the database has one | days |
| 7 | A medicinal chemist's judgement of three cases | a co-author |
| 8 | Nothing | none |
| 9 | Nothing; the 2003 set and the H3/hERG set are in place | none |
| 10 | A graph-network shift predictor on the same molecules (the HOSE-code lookup is in place) | one week |
| 11 | Three more LIT-PCBA targets | one to two weeks of runs |
| 12 | Nothing | none |
| 13 | Nothing | none |
| 14 | The perovskite task on all 18,928 cells, a VASP anchor on the benzimidazole structures, a materials co-author; four Matbench tasks are measured | weeks, and a co-author |
| 21 | The published networks' own split, run on our kernel; a materials co-author | days, and a co-author |
| 22 | Nothing; the computed targets and the two offsets are stated | none |
| 16 | Skeleton frame, plane-flip kernel, NICS field; the collaborating group's reading | one to two weeks, and the group |
| 17 | A description from the relaxed path or with the vacancy, the polarisability field, a co-author in solid-state ionics | one to two weeks, and a co-author |
| 18 | Nothing | none |
| 23 | A measured spectrum with a measured property; measured mixtures of known composition; measured peak lists with classes; a co-author in analytical chemistry | weeks, mostly finding the data |
| 24 | The 30 ns boxes of BT10, the rest of BT9 and BT11, the onsets check of BT13, a co-author in battery modelling | weeks, and a co-author |
| 19 | A second seed and conformer generator for the pose network; the published COMPAS-1D split run once | days |
| 25 | One script that assembles its table from the result files; the one-fold rows repeated | one week |
| 26 | Nothing | none |
| 27 | A measured copolymer set, the permeability co-pattern read, a polymer co-author | weeks, and a co-author |
| 20 | The published 600/475 split and the DeepReac catalyst folds; a substrate field aligned on the reacting group; a third catalytic series in which the varying groups sit at comparable places in the frame (the expanded 2,795-reaction set, or a ligand library), since the Buchwald-Hartwig screen (PO2) was the second and the frame lost there; the (R)/(S) label from the supplementary material | two to three weeks of runs, or a section of paper 2 now |

## Risks

* **Overlap.** Twenty-one papers from one repository will look like one paper cut into pieces
  unless each has a claim of its own. Rule 2 is the control, and the assignment of tables in rule
  1; a reviewer who sees the same table twice is right to object. The new assignments are:
  the H3/hERG table to paper 9, the three design negatives to paper 12, the bioisostere and
  masked-match tables to paper 7, the metabolism table to paper 10, the classifier accuracies to
  paper 11 and their calibration to paper 8. Within the materials group: the Matbench tables, the
  scattering curves and the site split to paper 14, the 2DMD tables and the design loop to paper
  21, the battery and complex tables to paper 22, and the three diagnostics to paper 3. Since
  14 November: the spectra tables to paper 23, the band and mutant tables to paper 10, the
  Sutherland rows of the surrogate to paper 8 and its hop rows with the cell model, the
  conductors and the electrolyte items to paper 24, the LiTraj and nebDFT2k tables to paper 17,
  the wavelet screen to paper 3, the enantiomer pairs to paper 4. Since 11 December: the five
  property tables to paper 26 and the polymer tables to paper 27, each cited by paper 25 as a
  row and not reproduced there; the protein, particle, alloy, porphyrin, melting-point, XPS and
  mimetic tables to paper 25, with the particle tables also the supplementary cases of paper 14;
  the neural tables to paper 19; the kernel-mean-embedding tools to papers 1, 4, 7, 8 and 12 as
  the section above says; the reaction field to paper 2.
* **Novelty of paper 1.** Eight prior publications on the method. The paper opens with what is
  new in the implementation and treats the reproductions as validation.
* **Negative results.** Papers 5, 8, 11, 12 and 18 are mostly negative. Each carries its positive
  control (Hammett and the seven helped series; conformal coverage; the PU result; the acquisition
  rules; the crystal pose) and its intervals, and says what the data can and cannot resolve. A
  gate set before the measurement and not met is reported as a gate, with the baseline that did
  pass it.
* **Accuracy against the networks, now measured in four places.** Paper 16 is ten times less
  accurate than the published equivariant networks on random splits, paper 14 sits in the lower
  middle of the Matbench leaderboard, a SchNet-type network trained in paper 22's alloy item beats
  every field and every reference, and paper 19 measures that a trained layer helps only from
  about 2,000 molecules on. Those papers claim extrapolation, reading, cost and the small-series
  regime, not accuracy, and say so in the abstract. Paper 21 is the one place where the
  comparison is close, and it is only close under one split, which is why that split is what it
  needs before submission. The venue section at the top of the plan is the consequence.
* **Paper 25 judges the others.** Its rule, that a reference must hold the one-number version of
  what the field could be measuring, applies to every table of this plan. A paper submitted before
  25 that lacks such a reference will be asked for it, so each later paper names, in its methods
  section, the count or composition it was measured against. The papers written before the rule
  was learned (2, 3, 9, 13) have it in their tables already because the Sutherland and
  cyclodextrin benchmarks carry atom-type counts.
* **The venue.** A paper aimed higher than its record and returned costs months. The table's
  venues are the ones the record supports on 11 December 2026; the flagship ambition is attached
  to a closed loop with experiment that has no partner yet, and nothing else in the plan waits
  for it.
* **Cheap labels, and the learner.** Paper 17 now has DFT labels (nebDFT2k). Its best result
  is a random forest on the field rows; the linear kernel on the same rows is not better than
  the bond-valence barrier alone. The paper says so, or a referee will.
* **A scheme is not a prediction.** Paper 24 shows that the chain runs with calibrated
  intervals; it does not show that the intervals are useful except on the electrolyte side at
  room temperature. The two claims stay apart in the abstract.
* **Small series.** The corrosion sets of 20 to 30 molecules cannot separate differences below
  about 0.1 in q²; every comparison on them is reported with a bootstrap interval. The three
  worked cases of paper 7 are 22 to 33 molecules, and one of them fails its own check, which the
  paper reports.
* **Two targets, one task.** Paper 11 rests on two LIT-PCBA targets. Paper 14 now rests on three
  Matbench tasks, two of its own kernels and the scattering section, so one task is no longer the
  risk it was; two more tasks are still wanted to place it on a leaderboard. Paper 11 is not
  submitted until its count is raised.
* **Co-authors.** Papers 7, 14, 16, 17 and 21 need a judgement the author cannot supply alone (a
  medicinal chemist, a materials scientist for 14 and 21, the COMPAS group, a solid-state ionics
  group). All but 16 are placed after the papers that need nobody else; 16 is placed early because
  the group is waiting.
* **The release.** Everything cites the DOI. Item 0 is a week of work and is the first thing
  done, not the last.
