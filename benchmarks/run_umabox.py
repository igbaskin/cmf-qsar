#!/usr/bin/env python
"""
A small box of one electrolyte on the machine-learned potential UMA (plan items BT9 to BT11).

The fixed-charge force field of the transport runs gives the wrong level of several properties
(see ``run_diffusion.py``, ``run_onsager.py``, ``run_kbpilot.py``).  Its one free number is the
factor on the ion charges; 0.7 was chosen because it gave the measured diffusion coefficient.
This script asks whether a machine-learned potential can set that factor without a measurement.
It uses one electrolyte: LiPF6 in EC:EMC 3:7 by weight at 1.11 mol/kg and 298.15 K, in a box of
1,034 atoms (25 EC, 48 EMC, 8 ion pairs).

What the speed allows (measured before the rule below was written)
------------------------------------------------------------------
One UMA step (uma-s-1p2p1, task omol, settings "multigpu") takes 0.46 s on the RTX 4070 Laptop,
which is 7.9 ps per hour with a step of 1 fs.  The fixed-charge force field runs the same box
at 633 ns per day, about 3,300 times faster.  The fastest UMA mode ("default") stops with a CUDA
driver error on this machine.  A self-diffusion coefficient needs nanoseconds, so it cannot be
measured with UMA here.  The test therefore uses energies of single frames, which cost one step
each, and a few short UMA runs that are described and not judged.

The test
--------
The fixed-charge run stores 5,001 frames (one per picosecond).  For every frame, UMA gives the
energy U_UMA and the force field gives U_FF(s) for six factors s on the ion charges (0.5 to 1.0).
Every frame also has two counts: n_pair, the number of Li-P distances below 4.5 angstrom (ion
pairs in contact), and n_O, the number of Li-O distances below 2.7 angstrom.  A linear regression
of U_UMA - U_FF(s) on n_pair and n_O gives the slope b(s) in eV per contact pair.  b(s) > 0 means
that the force field with factor s binds an ion pair more strongly than UMA does.  The factor
s* with b(s*) = 0 is the charge factor that UMA supports.  Intervals are 95 % intervals from a
bootstrap over 20 blocks of 250 frames.

Reading rule, fixed before any UMA energy of a frame was read
-------------------------------------------------------------
* *Readable*: the half-width of the interval of b(0.7) is at most 0.10 eV, and the interval of
  s* is at most 0.2 wide.  If not readable, nothing further is concluded.
* *UMA supports the factor in use*: the interval of s* holds 0.7.
* *UMA can replace the measurement*: readable, and s* is between 0.6 and 0.8.

Expectations
------------
1. The test is readable.
2. b(1.0) > 0 with its interval above 0: full charges bind ion pairs too strongly.
3. b(s) falls as s falls, and crosses 0 between 0.5 and 1.0.
4. s* is between 0.6 and 0.8.
5. The interval of s* holds 0.7.

Extension, fixed after the first reading and before any new frame was read
--------------------------------------------------------------------------
The first reading (5,001 frames) was not readable: the half-width of b(0.7) was 0.149 eV and
the interval of s* was 0.52 to 0.87.  The cause is the scatter of U_UMA - U_FF from frame to
frame (3.9 eV), not a fault of the method.  By the square-root law about four times as many
frames are needed.  A second, independent fixed-charge run of 15 ns (another seed for the
velocities) adds 15,001 frames, so the extended test has 20,002 frames in 80 blocks.  The rule
and the expectations are unchanged, and the extended test is read once.  The first reading
stays in the result file.

Short UMA runs (described only)
-------------------------------
Three runs of 5 ps at constant volume start from the frames at 0, 2 and 4 ns, after 1 ps
with a strong thermostat.  The first plan was six runs of 10 ps.  It was shortened on
22 December 2026, before any short run had finished: with the stress and the energy stored, one
step takes 1.15 s and not 0.46 s, so six runs of 10 ps need about 20 hours.  Reported: the mean pressure (the stress of the omol task was not
trained on liquids, so this is a weak indication of the density), the position of the first
Li-O peak, and n_pair and n_O at the end against the force field over the same frames.  Five
picoseconds are too short for the shell to exchange molecules, so the counts show at most a
direction.

Result of the run (22 December 2026)
-----------------------------------
First reading, 5,001 frames in 20 blocks: not readable.  b(0.7) = +0.035 eV (-0.125 to +0.172),
half-width 0.149; the factor with b = 0 is 0.62 (0.52 to 0.87).

Extended test, 20,002 frames in 80 blocks, read once: not readable.  The half-width of b(0.7)
is 0.069 eV and is inside its limit.  The factor with b = 0 is 0.62, interval 0.53 to 0.75,
which is 0.22 wide against the limit 0.2, and it exists in 62 % of the bootstrap samples only.
So the rule allows no conclusion on the factor 0.7.  The slopes: 0.5 -0.010 (-0.079 to
+0.059); 0.6 -0.006 (-0.075 to +0.064); 0.7 +0.034 (-0.034 to +0.104); 0.8 +0.111 (+0.043 to
+0.182); 0.9 +0.225 (+0.156 to +0.298); 1.0 +0.377 (+0.304 to +0.451).  The slope is flat and
near zero from 0.5 to 0.7, so the crossing is poorly defined; more frames narrow b but not the
crossing.  As a description: with the factors 0.8 to 1.0 the force field binds an ion pair
more strongly than UMA, and with 0.7 and below the two agree within the interval.

Expectations: 1 failed (not readable).  2 held.  3 held in the point values.  4 and 5 are true
of the point values, and the rule allows no conclusion on them.

Short runs, three of 5 ps: temperature 291 to 294 K; pressure -1,900 to -2,900 bar with the
kinetic term added (UMA would make the box denser, or its stress is not reliable for a
liquid); first Li-O peak 1.93 to 1.97 angstrom against 2.01 with the force field; the counts
of contacts stay within one contact of the force field over the same frames.

Speed: 0.46 s per step for forces alone, 0.65 to 1.1 s per step with the energy and the stress
stored; the fixed-charge force field is about 3,300 times faster.

Stages
------
``classical``   (WSL environment ``md``)  builds the box, finds its volume and stores the frames.
``speed``       (WSL environment ``~/uma-env``)  the time of one UMA step.  Scores nothing.
``ff_energy``   (``md``)  U_FF(s) of every frame.
``uma_energy``  (``~/uma-env``)  U_UMA of every frame; can be stopped and started again.
``uma_md``      (``~/uma-env``)  the short runs; can be stopped and started again.
``analyse``     (any Python with NumPy)  the regression and the table.

Usage
-----
    python benchmarks/run_umabox.py --stage classical
    python benchmarks/run_umabox.py --stage ff_energy
    python benchmarks/run_umabox.py --stage uma_energy
    python benchmarks/run_umabox.py --stage uma_md
    python benchmarks/run_umabox.py --stage classical --part extension
    python benchmarks/run_umabox.py --stage ff_energy --part extension
    python benchmarks/run_umabox.py --stage uma_energy --part extension
    python benchmarks/run_umabox.py --stage analyse
    python benchmarks/run_umabox.py --report
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CACHE = os.path.join(HERE, "cache", "umabox")
RESULTS = os.path.join(HERE, "results", "umabox")

SALT = "LiPF6"
SOLVENTS = {"EC": 0.3, "EMC": 0.7}
MOLALITY = 1.11
TEMPERATURE = 298.15
N_SOLVENT = 73                 # with 8 ion pairs: about 1,000 atoms
CHARGE_SCALE = 0.7             # the factor on the ion charges that the transport runs use
CUTOFF_NM = 0.9                # the box side is about 2.3 nm, so 1.0 nm leaves little room
EQUILIBRATION_PS = 1000.0
SETTLE_PS = 100.0
CLASSICAL_PS = 5000.0
EXTENSION_PS = 15000.0
EXTENSION = os.path.join(CACHE, "extension")
SEED = 20261222

MODEL = "uma-s-1p2p1"
TASK = "omol"
UMA_SETTINGS = "multigpu"      # "default" stops with a CUDA driver error on this machine
SCALES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
PAIR_CUT, OXYGEN_CUT = 4.5, 2.7            # angstrom: Li-P and Li-O
BLOCK, BOOT = 250, 2000
MD_STARTS = (0, 2000, 4000)
MD_HEAT_PS, MD_PS, MD_SAMPLE_FS, MD_STRESS_FS = 1.0, 5.0, 20, 100
EV_PER_KJ = 1.0 / 96.48533212


def formulation():
    from cmfqsar.electrolyte import Formulation
    return Formulation(SALT, dict(SOLVENTS), MOLALITY, temperature=TEMPERATURE)


def build_system(workdir=CACHE):
    """(form, counts, topology, system with unscaled charges, positions, ion atoms)."""
    from cmfqsar import electrolyte as E

    os.makedirs(workdir, exist_ok=True)
    form = formulation()
    counts = form.counts(N_SOLVENT, 4)
    base = E.Settings(temperature=TEMPERATURE, cutoff_nm=CUTOFF_NM, n_solvent=N_SOLVENT,
                      min_ions=4, seed=1)
    packed, side = E.pack(form, counts, workdir, seed=1)
    top, system, positions = E.build(form, counts, packed, side, base)
    ion_res = E.ION_RESIDUE.get(form.cation, form.cation.upper())
    ions = [a.index for res in top.residues() if res.name in (ion_res, "ANI") for a in res.atoms()]
    return form, counts, top, system, positions, ions


def classical(workdir=CACHE, production_ps=CLASSICAL_PS, seed=SEED, say=print):
    """Build the box, find its volume and store all atoms every picosecond."""
    import openmm
    from openmm import app, unit
    from cmfqsar import transport as T

    form, counts, top, system, positions, ions = build_system(workdir)
    names, starts, molecule_mass, atom_mass = T._molecule_table(top, system)
    T.scale_ion_charges(system, ions, CHARGE_SCALE)
    numbers = np.array([a.element.atomic_number for a in top.atoms()], int)

    kelvin = TEMPERATURE * unit.kelvin
    step = 2.0 * unit.femtosecond
    platform = openmm.Platform.getPlatformByName("CUDA")
    per_ps = 500

    first = openmm.LangevinMiddleIntegrator(kelvin, 1.0 / unit.picosecond, step)
    first.setRandomNumberSeed(seed)
    sim = app.Simulation(top, system, first, platform)
    sim.context.setPositions(positions)
    sim.minimizeEnergy(maxIterations=5000)
    sim.context.setVelocitiesToTemperature(kelvin, seed)
    say(f"{len(numbers)} atoms, counts {counts}; constant pressure for {EQUILIBRATION_PS:.0f} ps")
    sim.step(int(0.5 * EQUILIBRATION_PS) * per_ps)
    volumes = []
    for _ in range(int(0.5 * EQUILIBRATION_PS)):
        sim.step(per_ps)
        volumes.append(sim.context.getState().getPeriodicBoxVolume()
                       .value_in_unit(unit.nanometer ** 3))
    mean_volume = float(np.mean(volumes))
    state = sim.context.getState(getPositions=True, getVelocities=True)
    box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    factor = (mean_volume / float(abs(np.linalg.det(box)))) ** (1.0 / 3.0)
    pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    centre = T._centres(pos, starts, molecule_mass, atom_mass)
    sizes = np.diff(np.append(starts, len(atom_mass)))
    pos = pos + np.repeat((factor - 1.0) * centre, sizes, axis=0)
    velocities = state.getVelocities(asNumpy=True)
    del sim

    for k in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(k), openmm.MonteCarloBarostat):
            system.removeForce(k)
    second = openmm.NoseHooverIntegrator(kelvin, 1.0 / unit.picosecond, step)
    sim = app.Simulation(top, system, second, platform)
    sim.context.setPeriodicBoxVectors(*(box * factor * unit.nanometer))
    sim.context.setPositions(pos * unit.nanometer)
    sim.context.setVelocities(velocities)
    sim.step(int(SETTLE_PS) * per_ps)

    frames = int(production_ps)
    out = np.empty((frames + 1, len(numbers), 3), np.float32)
    say(f"constant volume for {production_ps:.0f} ps")
    t0 = time.time()
    for k in range(frames + 1):
        if k:
            sim.step(per_ps)
        out[k] = sim.context.getState(getPositions=True).getPositions(
            asNumpy=True).value_in_unit(unit.angstrom)
    seconds = time.time() - t0
    last = sim.context.getState(getVelocities=True).getVelocities(
        asNumpy=True).value_in_unit(unit.angstrom / unit.picosecond)
    side_a = float(mean_volume ** (1.0 / 3.0) * 10.0)
    density = form.mass(counts) / 6.02214076e23 / (side_a ** 3 * 1.0e-24)
    np.savez_compressed(os.path.join(workdir, "classical.npz"), positions=out, numbers=numbers,
                        names=np.array(names), starts=starts, masses=atom_mass,
                        velocities=np.asarray(last, np.float32), side=side_a, dt_ps=1.0)
    info = {"atoms": int(len(numbers)), "counts": counts, "side_angstrom": side_a,
            "density_g_cm3": float(density), "realised_molality": form.realised_molality(counts),
            "production_ps": float(production_ps), "seconds": float(seconds),
            "ns_per_day": float(production_ps / 1000.0 / seconds * 86400.0)}
    with open(os.path.join(workdir, "classical.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    say(json.dumps(info))
    return info


def uma_atoms(numbers, positions, side, settings="default"):
    """An ASE box with the UMA calculator attached."""
    from ase import Atoms
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    unit_ = pretrained_mlip.get_predict_unit(MODEL, device="cuda", inference_settings=settings)
    atoms = Atoms(numbers=numbers, positions=positions, cell=[side] * 3, pbc=True)
    atoms.info.update(charge=0, spin=1)
    atoms.calc = FAIRChemCalculator(unit_, task_name=TASK)
    return atoms


def speed(workdir=CACHE, steps=100, settings="default", say=print):
    """The time of one UMA step on the last classical frame.  Scores nothing."""
    import torch
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    z = np.load(os.path.join(workdir, "classical.npz"))
    t0 = time.time()
    atoms = uma_atoms(z["numbers"], z["positions"][-1].astype(float), float(z["side"]), settings)
    atoms.set_masses(z["masses"])
    e0 = atoms.get_potential_energy()
    load = time.time() - t0
    forces = atoms.get_forces()
    MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE,
                                 rng=np.random.default_rng(SEED))
    dyn = Langevin(atoms, 1.0 * units.fs, temperature_K=TEMPERATURE, friction=0.01 / units.fs)
    dyn.run(10)
    t0 = time.time()
    dyn.run(steps)
    per_step = (time.time() - t0) / steps
    out = {"settings": settings, "atoms": int(len(atoms)), "load_seconds": load,
           "seconds_per_step": per_step, "ps_per_hour": 3.6 / per_step,
           "energy_first": float(e0), "energy_last": float(atoms.get_potential_energy()),
           "largest_force": float(np.abs(forces).max()),
           "temperature_last": float(atoms.get_temperature()),
           "properties": sorted(atoms.calc.implemented_properties),
           "gpu_memory_gb": float(torch.cuda.max_memory_allocated() / 2 ** 30)}
    say(json.dumps(out))
    return out


def ff_energy(workdir=CACHE, say=print):
    """U_FF(s) in eV for every stored frame and every factor on the ion charges."""
    import copy
    import openmm
    from openmm import unit
    from cmfqsar import transport as T

    z = np.load(os.path.join(workdir, "classical.npz"))
    form, counts, top, system, positions, ions = build_system(os.path.join(workdir, "rebuild"))
    numbers = np.array([a.element.atomic_number for a in top.atoms()], int)
    if not np.array_equal(numbers, z["numbers"]):
        raise SystemExit("the rebuilt box has another atom order than the stored frames")
    for k in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(k), openmm.MonteCarloBarostat):
            system.removeForce(k)
    side = float(z["side"]) / 10.0
    frames = z["positions"]
    out = np.empty((len(SCALES), len(frames)))
    platform = openmm.Platform.getPlatformByName("CUDA")
    for j, scale in enumerate(SCALES):
        sys_j = copy.deepcopy(system)
        T.scale_ion_charges(sys_j, ions, scale)
        ctx = openmm.Context(sys_j, openmm.VerletIntegrator(0.001), platform,
                             {"Precision": "double"})
        ctx.setPeriodicBoxVectors(*(np.eye(3) * side * unit.nanometer))
        for k, frame in enumerate(frames):
            ctx.setPositions(frame.astype(float) / 10.0 * unit.nanometer)
            out[j, k] = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
                unit.kilojoule_per_mole) * EV_PER_KJ
        say(f"factor {scale}: mean {out[j].mean():.2f} eV, sd {out[j].std():.2f} eV")
        del ctx
    np.savez(os.path.join(workdir, "ff_energy.npz"), energy=out, scales=np.array(SCALES))


def uma_energy(workdir=CACHE, say=print):
    """U_UMA in eV for every stored frame."""
    z = np.load(os.path.join(workdir, "classical.npz"))
    frames = z["positions"]
    path = os.path.join(workdir, "uma_energy.npz")
    out = np.full(len(frames), np.nan)
    if os.path.exists(path):
        out = np.load(path)["energy"]
    atoms = uma_atoms(z["numbers"], frames[0].astype(float), float(z["side"]), UMA_SETTINGS)
    t0 = time.time()
    for k in range(len(frames)):
        if np.isfinite(out[k]):
            continue
        atoms.set_positions(frames[k].astype(float))
        out[k] = atoms.get_potential_energy()
        if k % 100 == 0:
            np.savez(path, energy=out)
            say(f"frame {k}: {out[k]:.3f} eV, {time.time() - t0:.0f} s")
    np.savez(path, energy=out)


def uma_md(workdir=CACHE, say=print):
    """The short UMA runs at constant volume from stored frames."""
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    z = np.load(os.path.join(workdir, "classical.npz"))
    atoms = uma_atoms(z["numbers"], z["positions"][0].astype(float), float(z["side"]),
                      UMA_SETTINGS)
    atoms.set_masses(z["masses"])
    for start in MD_STARTS:
        path = os.path.join(workdir, f"uma_md_{start}.npz")
        if os.path.exists(path):
            continue
        atoms.set_positions(z["positions"][start].astype(float))
        MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE,
                                     rng=np.random.default_rng(SEED + start))
        t0 = time.time()
        Langevin(atoms, 1.0 * units.fs, temperature_K=TEMPERATURE,
                 friction=0.02 / units.fs, fixcm=False).run(int(MD_HEAT_PS * 1000))
        say(f"start {start}: thermostat stage done, {time.time() - t0:.0f} s")
        dyn = Langevin(atoms, 1.0 * units.fs, temperature_K=TEMPERATURE,
                       friction=0.002 / units.fs, fixcm=False)
        pos, temp, stress, energy = [atoms.get_positions().astype(np.float32)], [], [], []
        for k in range(1, int(MD_PS * 1000) + 1):
            dyn.run(1)
            if k % MD_SAMPLE_FS == 0:
                pos.append(atoms.get_positions().astype(np.float32))
                temp.append(atoms.get_temperature())
                energy.append(atoms.get_potential_energy())
            if k % MD_STRESS_FS == 0:
                stress.append(atoms.get_stress(voigt=True))
            if k % 200 == 0:
                say(f"start {start}: {k / 1000:.1f} ps, {np.mean(temp[-10:]):.0f} K, "
                    f"{time.time() - t0:.0f} s")
        np.savez_compressed(path, positions=np.array(pos), temperature=np.array(temp),
                            stress=np.array(stress), energy=np.array(energy),
                            seconds=time.time() - t0)


def contact_counts(frames, numbers, side):
    """(n_pair, n_O) for every frame: Li-P pairs below PAIR_CUT, Li-O pairs below OXYGEN_CUT."""
    li, ph, ox = (np.where(numbers == n)[0] for n in (3, 15, 8))
    n_pair, n_o = np.empty(len(frames), int), np.empty(len(frames), int)
    for k, f in enumerate(frames):
        f = f.astype(float)
        for group, cut, target in ((ph, PAIR_CUT, n_pair), (ox, OXYGEN_CUT, n_o)):
            d = f[li][:, None, :] - f[group][None, :, :]
            d -= side * np.round(d / side)
            target[k] = int((np.sqrt((d ** 2).sum(-1)) < cut).sum())
    return n_pair, n_o


def slopes(delta, n_pair, n_o):
    """The slope on n_pair, for every row of `delta`, from the regression on both counts."""
    X = np.column_stack([np.ones(len(n_pair)), n_pair, n_o])
    coef, *_ = np.linalg.lstsq(X, delta.T, rcond=None)
    return coef[1], coef[2]


def crossing(scales, b):
    """The factor where b is 0, by linear interpolation; NaN if b does not change its sign."""
    scales, b = np.asarray(scales, float), np.asarray(b, float)
    for i in range(len(b) - 1):
        if b[i] == 0:
            return float(scales[i])
        if b[i] * b[i + 1] < 0:
            return float(scales[i] - b[i] * (scales[i + 1] - scales[i]) / (b[i + 1] - b[i]))
    return float("nan")


def first_peak(frames, numbers, side, upper=3.0, width=0.02):
    """The Li-O distance with the most pairs below `upper` angstrom."""
    li, ox = np.where(numbers == 3)[0], np.where(numbers == 8)[0]
    hist = np.zeros(int(upper / width))
    for f in frames:
        f = f.astype(float)
        d = f[li][:, None, :] - f[ox][None, :, :]
        d -= side * np.round(d / side)
        r = np.sqrt((d ** 2).sum(-1)).ravel()
        hist += np.histogram(r, bins=len(hist), range=(0.0, upper))[0]
    r_mid = (np.arange(len(hist)) + 0.5) * width
    return float(r_mid[int(np.argmax(hist / r_mid ** 2))])


def energy_reading(parts):
    """The regression and its intervals over the frames of the folders in `parts`."""
    delta, n_pair, n_o, blocks, offset = [], [], [], [], 0
    for folder in parts:
        z = np.load(os.path.join(folder, "classical.npz"))
        ff = np.load(os.path.join(folder, "ff_energy.npz"))["energy"]
        uma = np.load(os.path.join(folder, "uma_energy.npz"))["energy"]
        if not np.isfinite(uma).all():
            raise SystemExit(f"the UMA energies in {folder} are not complete")
        p, o = contact_counts(z["positions"], z["numbers"], float(z["side"]))
        delta.append(uma[None, :] - ff)
        n_pair.append(p)
        n_o.append(o)
        blocks += [offset + np.arange(i, i + BLOCK) for i in range(0, len(p) - BLOCK + 1, BLOCK)]
        offset += len(p)
    delta, n_pair, n_o = np.hstack(delta), np.concatenate(n_pair), np.concatenate(n_o)
    b, c = slopes(delta, n_pair, n_o)
    rng = np.random.default_rng(SEED)
    bs, ss = [], []
    for _ in range(BOOT):
        pick = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        bb, _ = slopes(delta[:, pick], n_pair[pick], n_o[pick])
        bs.append(bb)
        ss.append(crossing(SCALES, bb))
    bs, ss = np.array(bs), np.array(ss)
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    finite = np.isfinite(ss)
    s_lo, s_hi = (np.percentile(ss[finite], [2.5, 97.5]) if finite.any() else (np.nan, np.nan))
    j7 = SCALES.index(0.7)
    out = {
        "frames": int(len(n_pair)), "blocks": len(blocks),
        "n_pair": {"mean": float(n_pair.mean()), "sd": float(n_pair.std()),
                   "min": int(n_pair.min()), "max": int(n_pair.max())},
        "n_O": {"mean": float(n_o.mean()), "sd": float(n_o.std())},
        "correlation_of_counts": float(np.corrcoef(n_pair, n_o)[0, 1]),
        "sd_delta_0p7": float(delta[j7].std()),
        "scales": list(SCALES), "b": b.tolist(), "b_low": lo.tolist(), "b_high": hi.tolist(),
        "c": c.tolist(),
        "s_star": crossing(SCALES, b), "s_low": float(s_lo), "s_high": float(s_hi),
        "s_star_share_defined": float(finite.mean()),
    }
    half = 0.5 * (hi[j7] - lo[j7])
    out["readable"] = bool(half <= 0.10 and np.isfinite(s_lo) and (s_hi - s_lo) <= 0.2
                           and finite.mean() > 0.975)
    out["half_width_b_0p7"] = float(half)
    out["supports_0p7"] = bool(out["readable"] and s_lo <= 0.7 <= s_hi)
    out["replaces_measurement"] = bool(out["readable"] and 0.6 <= out["s_star"] <= 0.8)
    return out


def analyse(workdir=CACHE, results=RESULTS):
    z = np.load(os.path.join(workdir, "classical.npz"))
    numbers, side, frames = z["numbers"], float(z["side"]), z["positions"]
    first = energy_reading([workdir])
    extended = os.path.exists(os.path.join(EXTENSION, "uma_energy.npz"))
    out = energy_reading([workdir, EXTENSION]) if extended else dict(first)
    out["first"] = first if extended else None
    out["peak_ff"] = first_peak(frames[::10], numbers, side)
    runs = []
    for start in MD_STARTS:
        path = os.path.join(workdir, f"uma_md_{start}.npz")
        if not os.path.exists(path):
            continue
        m = np.load(path)
        last = m["positions"][len(m["positions"]) // 2:]
        p_u, o_u = contact_counts(last, numbers, side)
        stop = min(start + int(MD_PS), len(frames) - 1)
        ref = frames[start + int(MD_PS) // 2:stop + 1] if stop > start else frames[start:start + 1]
        p_f, o_f = contact_counts(ref, numbers, side)
        p0, o0 = contact_counts(frames[start:start + 1], numbers, side)
        stress = m["stress"][len(m["stress"]) // 2:]
        kelvin = float(m["temperature"][-250:].mean())
        # the stress of the calculator has no kinetic term: add N k T / V (eV per cubic angstrom)
        kinetic = len(numbers) * 8.617333262e-5 * kelvin / side ** 3
        runs.append({"start_ps": int(start), "temperature": kelvin,
                     "pressure_bar": float((kinetic - stress[:, :3].mean()) * 1.602176634e6),
                     "kinetic_pressure_bar": float(kinetic * 1.602176634e6),
                     "n_pair_start": int(p0[0]), "n_pair_uma": float(p_u.mean()),
                     "n_pair_ff": float(p_f.mean()),
                     "n_O_start": int(o0[0]), "n_O_uma": float(o_u.mean()),
                     "n_O_ff": float(o_f.mean()),
                     "peak_uma": first_peak(last, numbers, side),
                     "seconds": float(m["seconds"])})
    out["runs"] = runs
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(workdir, "classical.json"), encoding="utf-8") as fh:
        out["box"] = json.load(fh)
    with open(os.path.join(results, "umabox.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def read(results=RESULTS):
    with open(os.path.join(results, "umabox.json"), encoding="utf-8") as fh:
        return json.load(fh)


def report(results=RESULTS):
    r = read(results)
    yes = lambda v: "yes" if v else "no"                                   # noqa: E731
    L = ["# A small box on the machine-learned potential UMA", "",
         f"LiPF6 in EC:EMC 3:7, {r['box']['realised_molality']:.2f} mol/kg, 298.15 K, "
         f"{r['box']['atoms']} atoms, density of the fixed-charge box "
         f"{r['box']['density_g_cm3']:.3f} g/cm3. {r['frames']} frames, {r['blocks']} blocks.",
         "",
         f"Ion pairs in contact per frame: mean {r['n_pair']['mean']:.2f}, standard deviation "
         f"{r['n_pair']['sd']:.2f}, from {r['n_pair']['min']} to {r['n_pair']['max']}. "
         f"Li-O contacts: mean {r['n_O']['mean']:.1f}. Correlation of the two counts "
         f"{r['correlation_of_counts']:+.2f}. Standard deviation of U_UMA - U_FF(0.7): "
         f"{r['sd_delta_0p7']:.2f} eV.", "",
         "| factor on the ion charges | slope b, eV per contact pair | 95 % interval |",
         "|---|---|---|"]
    for s_, b, lo, hi in zip(r["scales"], r["b"], r["b_low"], r["b_high"]):
        L.append(f"| {s_:.1f} | {b:+.3f} | {lo:+.3f} to {hi:+.3f} |")
    if r.get("first"):
        f = r["first"]
        j = f["scales"].index(0.7)
        L += ["", f"First reading, {f['frames']} frames: b(0.7) {f['b'][j]:+.3f} "
                  f"({f['b_low'][j]:+.3f} to {f['b_high'][j]:+.3f}); factor with b = 0 "
                  f"{f['s_star']:.2f} ({f['s_low']:.2f} to {f['s_high']:.2f}); not readable."]
    L += ["",
          f"Factor with b = 0: {r['s_star']:.2f} (95 % interval {r['s_low']:.2f} to "
          f"{r['s_high']:.2f}; defined in {100 * r['s_star_share_defined']:.0f} % of the "
          f"bootstrap samples).", "",
          "| reading | result |", "|---|---|",
          f"| readable (half-width of b(0.7) at most 0.10 eV: {r['half_width_b_0p7']:.3f}; "
          f"interval of the factor at most 0.2 wide) | {yes(r['readable'])} |",
          f"| UMA supports the factor 0.7 | {yes(r['supports_0p7'])} |",
          f"| UMA can replace the measurement (factor between 0.6 and 0.8) | "
          f"{yes(r['replaces_measurement'])} |"]
    if r["runs"]:
        L += ["", "## Short UMA runs (described only)", "",
              f"First Li-O peak with the fixed-charge force field: {r['peak_ff']:.2f} angstrom.",
              "",
              "| start, ps | temperature, K | pressure, bar | first Li-O peak, angstrom | "
              "contact pairs: start, UMA, force field | Li-O contacts: start, UMA, force field |",
              "|---|---|---|---|---|---|"]
        for q in r["runs"]:
            L.append(f"| {q['start_ps']} | {q['temperature']:.0f} | {q['pressure_bar']:+.0f} | "
                     f"{q['peak_uma']:.2f} | {q['n_pair_start']}, {q['n_pair_uma']:.1f}, "
                     f"{q['n_pair_ff']:.1f} | {q['n_O_start']}, {q['n_O_uma']:.1f}, "
                     f"{q['n_O_ff']:.1f} |")
    text = "\n".join(L) + "\n"
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", choices=["classical", "speed", "ff_energy", "uma_energy",
                                        "uma_md", "analyse"])
    ap.add_argument("--part", choices=["first", "extension"], default="first")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--settings", default=UMA_SETTINGS, help="the UMA inference settings")
    ap.add_argument("--steps", type=int, default=100)
    args = ap.parse_args(argv)
    folder = EXTENSION if args.part == "extension" else CACHE
    if args.stage == "classical":
        if args.part == "extension":
            classical(folder, EXTENSION_PS, SEED + 1)
        else:
            classical()
    elif args.stage == "speed":
        speed(steps=args.steps, settings=args.settings)
    elif args.stage == "ff_energy":
        ff_energy(folder)
    elif args.stage == "uma_energy":
        uma_energy(folder)
    elif args.stage == "uma_md":
        uma_md()
    elif args.stage == "analyse":
        analyse()
        print(report())
    if args.report:
        print(report())


if __name__ == "__main__":
    main()
