#!/usr/bin/env python3
"""
A vacancy hop of lithium, from its two end states to its barrier, with VASP in WSL.

This is the VASP route of plan item BT13, part (b). It runs inside WSL (it needs ``python3`` with
ASE, ``mpirun`` and ``vasp_gam``, see ``~/vasp_env.sh``), and reads ``examples/sei_phases/jobs.json``
that ``prepare_film_phases.py`` writes.

For one job it does three things.

1. Relaxes the two end states (ions only, the cell of the Materials Project structure).
2. Builds the band of images between them (five images, interpolation by the image-dependent
   pair potential) and runs the nudged elastic band with the climbing image (the VTST force
   code of this build of VASP; its optimizers are not active, so VASP's own quasi-Newton step is used).
3. Writes ``result.json``: the energies of the ends and of the images, and whether each step
   converged. The barrier is the highest image minus the initial end state.

Settings, the same for every job: PBE, plane waves to 520 eV, PAW potentials ``Li_sv``, ``F``,
``O``, ``C``, Gaussian smearing of 0.05 eV, spin-unpolarised, the gamma point only. The vacancy
is a lithium ion that is missing, and the cell has one electron more (charge -1): a vacancy of a
closed-shell insulator in its charge state. Forces below 0.03 eV/A for the ends and 0.05 eV/A
for the band.

Usage (from Windows)
--------------------
    wsl -e bash -c "source ~/vasp_env.sh && python3 /mnt/c/.../benchmarks/vasp_neb.py \\
        /mnt/c/.../examples/sei_phases/jobs.json LiF_0 --np 20"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

POTENTIALS = {"Li": "Li_sv", "F": "F", "O": "O", "C": "C"}
ENCUT = 520
IMAGES = 5
KPOINTS = "Gamma" + chr(10) + "0" + chr(10) + "Gamma" + chr(10) + "1 1 1" + chr(10) + "0 0 0" + chr(10)

COMMON = """PREC = Normal
ENCUT = {encut}
EDIFF = 1E-5
ISMEAR = 0
SIGMA = 0.05
ISPIN = 1
ISYM = 0
LREAL = Auto
NELECT = {nelect}
LWAVE = .FALSE.
LCHARG = .FALSE.
NCORE = {ncore}
"""

RELAX = COMMON + """IBRION = 2
ISIF = 2
NSW = 200
EDIFFG = -0.03
POTIM = 0.4
"""

BAND = COMMON + """IBRION = 1
POTIM = {potim}
ICHAIN = 0
IMAGES = {images}
SPRING = -5
LCLIMB = .TRUE.
NSW = {nsw}
EDIFFG = -0.05
"""


def atoms_of(d):
    from ase import Atoms
    return Atoms(symbols=d["symbols"], positions=d["positions"], cell=d["cell"], pbc=True)


def zvals(symbols):
    """Valence electrons of each element, from the POTCAR headers."""
    root = os.path.expanduser("~/vasp_pps/potpaw_PBE")
    out = {}
    for s in sorted(set(symbols)):
        with open(f"{root}/{POTENTIALS[s]}/POTCAR") as fh:
            for line in fh:
                m = re.search(r"ZVAL\s*=\s*([\d.]+)", line)
                if m:
                    out[s] = float(m.group(1))
                    break
    return out


def write_inputs(folder, atoms, text):
    from ase.io import write
    os.makedirs(folder, exist_ok=True)
    write(f"{folder}/POSCAR", atoms, format="vasp", direct=True, sort=True)
    with open(f"{folder}/INCAR", "w") as fh:
        fh.write(text)
    with open(f"{folder}/KPOINTS", "w") as fh:
        fh.write("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
    write_potcar(folder, atoms)


def write_potcar(folder, atoms):
    from ase.io import read
    first = read(f"{folder}/POSCAR") if os.path.exists(f"{folder}/POSCAR")         else read(f"{folder}/00/POSCAR")
    order = []
    for s in first.get_chemical_symbols():
        if s not in order:
            order.append(s)
    root = os.path.expanduser("~/vasp_pps/potpaw_PBE")
    with open(f"{folder}/POTCAR", "wb") as out:
        for s in order:
            with open(f"{root}/{POTENTIALS[s]}/POTCAR", "rb") as fh:
                out.write(fh.read())


def run(folder, nproc, log):
    t0 = time.time()
    with open(f"{folder}/stdout", "w") as out:
        subprocess.run(["mpirun", "-np", str(nproc), "vasp_gam"], cwd=folder, stdout=out,
                       stderr=subprocess.STDOUT, check=False)
    log(f"  {os.path.basename(folder)} done in {time.time() - t0:.0f} s")


def last_energy(folder):
    """E0 of the last ionic step in the OSZICAR of a folder, and the number of steps."""
    e, n = None, 0
    try:
        with open(f"{folder}/OSZICAR") as fh:
            for line in fh:
                m = re.search(r"F=\s*(\S+)\s+E0=\s*(\S+)", line)
                if m:
                    e, n = float(m.group(2)), n + 1
    except FileNotFoundError:
        pass
    return e, n


def reached(folder):
    try:
        with open(f"{folder}/OUTCAR", errors="ignore") as fh:
            return "reached required accuracy" in fh.read()
    except FileNotFoundError:
        return False


def max_force(folder):
    """The largest force on an atom in the last ionic step of an OUTCAR, in eV/A."""
    import numpy as np
    rows, block = [], []
    try:
        with open(f"{folder}/OUTCAR", errors="ignore") as fh:
            lines = fh.read().splitlines()
    except FileNotFoundError:
        return None
    start = None
    for k, line in enumerate(lines):
        if "TOTAL-FORCE (eV/Angst)" in line:
            start = k + 2
    if start is None:
        return None
    k = start
    while k < len(lines) and not lines[k].startswith(" ----"):
        rows.append([float(x) for x in lines[k].split()[3:6]])
        k += 1
    return float(np.linalg.norm(np.array(rows), axis=1).max())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("jobs")
    ap.add_argument("name")
    ap.add_argument("--np", type=int, default=20, help="mpi ranks; a multiple of the images")
    ap.add_argument("--nsw", type=int, default=250, help="most steps of the band")
    ap.add_argument("--potim", type=float, default=0.3, help="step of the quasi-Newton optimiser")
    ap.add_argument("--stage", default="all", choices=("all", "ends", "band"))
    ap.add_argument("--root", default=os.path.expanduser("~/work/interphase"))
    a = ap.parse_args(argv)

    from ase.neb import NEB
    from ase.io import read

    job = json.load(open(a.jobs))[a.name]
    init, fin = atoms_of(job["initial"]), atoms_of(job["final"])
    z = zvals(init.get_chemical_symbols())
    nelect = int(round(sum(z[s] for s in init.get_chemical_symbols()))) - job["charge"]
    base = os.path.join(a.root, a.name)
    os.makedirs(base, exist_ok=True)

    def log(msg):
        print(time.strftime("%H:%M:%S ") + msg, flush=True)

    fmt = dict(encut=ENCUT, nelect=nelect, ncore=4, images=IMAGES, nsw=a.nsw, potim=a.potim)
    result_path = f"{base}/result.json"
    result = json.load(open(result_path)) if os.path.exists(result_path) else {}
    result.update({"name": a.name, "phase": job["phase"], "atoms": len(init), "nelect": nelect,
                   "hop_length": job["hop"]["length"]})

    def save():
        with open(result_path, "w") as fh:
            json.dump(result, fh, indent=1)

    if a.stage in ("all", "ends"):
        for tag, atoms in (("initial", init), ("final", fin)):
            folder = f"{base}/{tag}"
            if reached(folder):
                log(f"{tag}: already relaxed")
            else:
                write_inputs(folder, atoms, RELAX.format(**fmt))
                run(folder, a.np, log)
            e, n = last_energy(folder)
            result[tag] = {"energy": e, "steps": n, "converged": reached(folder),
                           "max_force": max_force(folder)}
            log(f"{tag}: E = {e}, {n} steps, converged {result[tag]['converged']}")
            save()

    if a.stage in ("all", "band"):
        ends = [read(f"{base}/initial/CONTCAR"), read(f"{base}/final/CONTCAR")]
        # one atom of the same index in both: put the final end back in the order of the first
        images = [ends[0]] + [ends[0].copy() for _ in range(IMAGES)] + [ends[1]]
        NEB(images).interpolate(method="idpp", mic=True)
        band = f"{base}/band"
        from ase.io import write
        for k, im in enumerate(images):
            os.makedirs(f"{band}/{k:02d}", exist_ok=True)
            write(f"{band}/{k:02d}/POSCAR", im, format="vasp", direct=True, sort=True)
        with open(f"{band}/INCAR", "w") as fh:
            fh.write(BAND.format(**fmt))
        with open(f"{band}/KPOINTS", "w") as fh:
            fh.write(KPOINTS)
        write_potcar(band, images[0])
        log("band: start")
        run(band, a.np, log)
        energies = []
        for k in range(1, IMAGES + 1):
            e, n = last_energy(f"{band}/{k:02d}")
            energies.append(e)
        steps = last_energy(f"{band}/01")[1]
        result["band"] = {"image_energies": energies, "steps": steps,
                          "converged": reached(f"{band}/01"),
                          # the total force on the atoms of each image: it is not the force of the
                          # band, which has no component along the path, so it is not zero
                          "max_total_force": [max_force(f"{band}/{k:02d}")
                                              for k in range(1, IMAGES + 1)]}
        if result.get("initial", {}).get("energy") is not None and None not in energies:
            e0, e1 = result["initial"]["energy"], result["final"]["energy"]
            top = max(energies)
            result["barrier"] = top - e0
            result["barrier_reverse"] = top - e1
            result["reaction_energy"] = e1 - e0
        save()
        log(f"band: barrier {result.get('barrier')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
