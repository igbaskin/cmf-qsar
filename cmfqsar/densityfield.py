"""A density field from the electron density of GFN2-xTB (plan item ND10).

The electrostatic field of CMF puts a point charge on every atom. A point charge cannot show the
electrons that sit between two atoms: the bonding density, the pi cloud of a ring. This module
reads the electron density that GFN2-xTB computes and turns it into charges on *sites*: the
atoms and the midpoints of the bonds. The sites are Gaussians, so the kernel of the field stays in
closed form, and the field is one more field of the program.

Where the numbers come from
---------------------------
``xtb molecule.xyz --gfn 2 --molden`` writes the orbitals in a Molden file. The basis of GFN2 is
a minimal basis of contracted Gaussians (one s and one p shell on a heavy atom, one s shell on
hydrogen, and a d shell on some heavier elements, written as six cartesian functions). This module reads that file, builds the density
matrix ``P`` (the occupied orbitals, each with its occupation), and computes the overlap matrix
``S`` and the dipole integrals of the basis itself, with its own integrals (:func:`integrals`).
Nothing else is needed: the numbers are checked against xtb in the tests, namely the Mulliken
charges of xtb and the molecular dipole moment of xtb.

The sites and their charges
---------------------------
The electrons of the density are divided as in a Mulliken population analysis, but the part that
sits between two atoms is kept between them:

* the *on-site population* of atom A is ``sum P_mn S_mn`` over the basis functions m, n of A;
* the *overlap population* of a pair of atoms A and B is ``2 sum P_mn S_mn`` over m of A and n of B.

The site of atom A carries the charge ``Z_A - (on-site population of A)``, with ``Z_A`` the number
of valence electrons that GFN2 gives the atom. The site at the midpoint of a bond A-B carries the
charge ``-(overlap population of A and B)``. The overlap population of two atoms that are not
bonded is divided between them, one half to each atom. The charges of all sites add up to the
total charge of the molecule, and the charge of an atom plus half the charges of its bonds is its
Mulliken charge (the charge xtb reports), so the field holds the same information as the xtb
charges and places part of it where the bonds are.

With ``dipoles=True`` every atom also gets its *atomic dipole*: the dipole of the on-site part of
the density, ``-sum P_mn <m|r - R_A|n>`` for m, n of A. A dipole is written as two charges of
opposite sign, ``+/- |d| / (2 s)`` at the distance ``s`` from the atom, along the dipole. This is
what puts charge at a lone pair or above a ring.

What the module does not do
---------------------------
It does not run xtb (see :mod:`cmfqsar.xtb`), and it does not compute the density on a grid. It
reads one file per molecule. The basis functions up to ``l = 2`` are supported (s, p and d, as
cartesian functions).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:                                                   # pragma: no cover - import guard
    import numba
    HAVE_NUMBA = True
except ImportError:                                    # pragma: no cover
    numba = None
    HAVE_NUMBA = False

BOHR = 0.52917721067           # angstrom
#: distance of the two charges of an atomic dipole from the atom, angstrom
DIPOLE_OFFSET = 0.35

#: valence electrons that GFN2-xTB gives each element (its core charge Z)
VALENCE = {1: 1, 2: 2, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8, 11: 1, 12: 2, 13: 3,
           14: 4, 15: 5, 16: 6, 17: 7, 18: 8, 19: 1, 20: 2, 31: 3, 32: 4, 33: 5, 34: 6, 35: 7,
           36: 8, 53: 7}


# --------------------------------------------------------------------------- #
# The Molden file
# --------------------------------------------------------------------------- #

@dataclass
class Orbitals:
    """What the Molden file of xtb holds."""
    numbers: np.ndarray        # (atoms,) atomic numbers
    coords: np.ndarray         # (atoms, 3) in bohr
    shells: List[List[Tuple[int, np.ndarray, np.ndarray]]]   # per atom: (l, exponents, coefficients)
    energy: np.ndarray         # (orbitals,) hartree
    occupation: np.ndarray     # (orbitals,)
    coefficients: np.ndarray   # (basis functions, orbitals)


def _floats(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def read_molden(path_or_text: str) -> Orbitals:
    """Read the atoms, the basis and the molecular orbitals of an xtb Molden file."""
    text = path_or_text
    if "\n" not in text and os.path.exists(text):
        with open(text, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    lines = text.splitlines()
    section = ""
    numbers: List[int] = []
    coords: List[List[float]] = []
    shells: List[List[Tuple[int, np.ndarray, np.ndarray]]] = []
    unit = 1.0
    mo_energy: List[float] = []
    mo_occ: List[float] = []
    mo_cols: List[List[float]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        low = line.lower()
        if low.startswith("["):
            section = low.split("]")[0] + "]"
            if section == "[atoms]":
                unit = 1.0 if "au" in low else 1.0 / BOHR
            if section in ("[5d]", "[5d7f]", "[7f]"):
                raise ValueError("the Molden file has spherical functions, which are not "
                                 "supported; xtb writes cartesian d functions")
            i += 1
            continue
        if section == "[atoms]" and line:
            parts = line.split()
            numbers.append(int(parts[2]))
            coords.append([_floats(v) * unit for v in parts[3:6]])
        elif section == "[gto]":
            if not line:
                i += 1
                continue
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit():
                shells.append([])
            else:
                letter, count = parts[0].lower(), int(parts[1])
                ang = {"s": 0, "p": 1, "d": 2}.get(letter)
                if ang is None:
                    raise ValueError(f"the basis of the Molden file has a shell '{letter}'; "
                                     "only s, p and d are supported")
                exps, coef = [], []
                for k in range(count):
                    i += 1
                    e, c = lines[i].split()[:2]
                    exps.append(_floats(e))
                    coef.append(_floats(c))
                shells[-1].append((ang, np.array(exps), np.array(coef)))
        elif section == "[mo]":
            if low.startswith("ene="):
                mo_energy.append(_floats(line.split("=")[1]))
                mo_cols.append([])
            elif low.startswith("occup="):
                mo_occ.append(_floats(line.split("=")[1]))
            elif low.startswith("sym=") or low.startswith("spin="):
                pass
            elif line:
                parts = line.split()
                if len(parts) == 2 and parts[0].isdigit():
                    mo_cols[-1].append(_floats(parts[1]))
        i += 1
    if not numbers or not mo_cols:
        raise ValueError("the Molden file has no atoms or no molecular orbitals")
    return Orbitals(np.array(numbers), np.array(coords, float), shells, np.array(mo_energy),
                    np.array(mo_occ), np.array(mo_cols, float).T)


# --------------------------------------------------------------------------- #
# The basis: cartesian Gaussians
# --------------------------------------------------------------------------- #

def _double_factorial(n: int) -> int:
    out = 1
    while n > 1:
        out *= n
        n -= 2
    return out


#: the cartesian powers of a shell, in the order of the Molden file of xtb
_CART = {0: [(0, 0, 0)], 1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
         2: [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]}

def basis_functions(orb: Orbitals):
    """The contracted cartesian functions of the basis of the file.

    Returns ``(centres, powers, exps, coefs, atom)``: for each function its centre (bohr), its
    powers (lx, ly, lz), its primitives (exponents and coefficients; the coefficients include the
    normalisation of the contracted function) and its atom.
    """
    cart: List[Tuple[int, Tuple[int, int, int], np.ndarray, np.ndarray]] = []
    for a, atom_shells in enumerate(orb.shells):
        for ang, exps, coef in atom_shells:
            for p in _CART[ang]:
                # the coefficients of the Molden file of xtb multiply *unnormalised* primitives
                # x^lx y^ly z^lz exp(-e r^2); each contracted function is then normalised
                pair = exps[:, None] + exps[None, :]
                square = (math.pi / pair) ** 1.5
                for l in p:
                    square = square * _double_factorial(2 * l - 1) / (2.0 * pair) ** l
                norm = math.sqrt(float(coef @ square @ coef))
                cart.append((a, p, exps, coef / norm))
    atom = np.array([c[0] for c in cart])
    powers = np.array([c[1] for c in cart], np.int64)
    ncart = len(cart)
    nprim = max(len(c[2]) for c in cart)
    ex = np.zeros((ncart, nprim))
    co = np.zeros((ncart, nprim))
    for k, c in enumerate(cart):
        ex[k, :len(c[2])] = c[2]
        co[k, :len(c[3])] = c[3]
    return orb.coords[atom], powers, ex, co, atom


def _make_kernel(jit):
    @jit
    def one_d(i, j, a, b, A, B, t):
        """t[ii, jj] = integral of (x-A)^ii (x-B)^jj exp(-a (x-A)^2 - b (x-B)^2), ii <= i+1."""
        p = a + b
        mu = a * b / p
        P = (a * A + b * B) / p
        pa = P - A
        pb = P - B
        t[0, 0] = math.sqrt(math.pi / p) * math.exp(-mu * (A - B) * (A - B))
        for ii in range(0, i + 2):
            for jj in range(0, j + 1):
                if ii == 0 and jj == 0:
                    continue
                if ii > 0:
                    v = pa * t[ii - 1, jj]
                    if ii > 1:
                        v += (ii - 1) / (2.0 * p) * t[ii - 2, jj]
                    if jj > 0:
                        v += jj / (2.0 * p) * t[ii - 1, jj - 1]
                else:
                    v = pb * t[ii, jj - 1]
                    if jj > 1:
                        v += (jj - 1) / (2.0 * p) * t[ii, jj - 2]
                t[ii, jj] = v

    @jit
    def core(centres, powers, ex, co):
        n = centres.shape[0]
        nprim = ex.shape[1]
        S = np.zeros((n, n))
        D = np.zeros((3, n, n))
        tx = np.zeros((4, 4))
        ty = np.zeros((4, 4))
        tz = np.zeros((4, 4))
        for m in range(n):
            for k in range(m + 1):
                sij = 0.0
                d0 = 0.0
                d1 = 0.0
                d2 = 0.0
                for ka in range(nprim):
                    a = ex[m, ka]
                    ca = co[m, ka]
                    if ca == 0.0:
                        continue
                    for kb in range(nprim):
                        b = ex[k, kb]
                        cb = co[k, kb]
                        if cb == 0.0:
                            continue
                        one_d(powers[m, 0], powers[k, 0], a, b, centres[m, 0], centres[k, 0], tx)
                        one_d(powers[m, 1], powers[k, 1], a, b, centres[m, 1], centres[k, 1], ty)
                        one_d(powers[m, 2], powers[k, 2], a, b, centres[m, 2], centres[k, 2], tz)
                        sx = tx[powers[m, 0], powers[k, 0]]
                        sy = ty[powers[m, 1], powers[k, 1]]
                        sz = tz[powers[m, 2], powers[k, 2]]
                        cc = ca * cb
                        sij += cc * sx * sy * sz
                        d0 += cc * (tx[powers[m, 0] + 1, powers[k, 0]] + centres[m, 0] * sx) * sy * sz
                        d1 += cc * sx * (ty[powers[m, 1] + 1, powers[k, 1]] + centres[m, 1] * sy) * sz
                        d2 += cc * sx * sy * (tz[powers[m, 2] + 1, powers[k, 2]] + centres[m, 2] * sz)
                S[m, k] = sij
                S[k, m] = sij
                D[0, m, k] = d0
                D[0, k, m] = d0
                D[1, m, k] = d1
                D[1, k, m] = d1
                D[2, m, k] = d2
                D[2, k, m] = d2
        return S, D

    return core


_core_python = _make_kernel(lambda f: f)
_core_numba = _make_kernel(numba.njit(cache=True)) if HAVE_NUMBA else None


def integrals(orb: Orbitals, use_numba: bool = True):
    """(S, D, atom): overlap and dipole integrals of the basis of the file.

    ``S`` is (n, n) and ``D`` is (3, n, n), the dipole integrals ``<m|x|n>`` about the origin, in
    bohr. The functions are normalised, so the diagonal of ``S`` is one.
    """
    centres, powers, ex, co, atom = basis_functions(orb)
    core = _core_numba if (use_numba and _core_numba is not None) else _core_python
    S, D = core(np.ascontiguousarray(centres, float), np.ascontiguousarray(powers, np.int64),
                np.ascontiguousarray(ex, float), np.ascontiguousarray(co, float))
    return S, D, atom


# --------------------------------------------------------------------------- #
# The density and the sites
# --------------------------------------------------------------------------- #

def density_matrix(orb: Orbitals) -> np.ndarray:
    """The density matrix of the basis of the file, from its occupied orbitals."""
    C = orb.coefficients
    return (C * orb.occupation) @ C.T


@dataclass
class Populations:
    """The division of the electrons of one molecule."""
    numbers: np.ndarray
    coords: np.ndarray            # angstrom
    onsite: np.ndarray            # (atoms,) electrons on the atom
    overlap: np.ndarray           # (atoms, atoms) overlap population of every pair, symmetric
    dipole: np.ndarray            # (atoms, 3) atomic dipole of the on-site density, e*angstrom
    valence: np.ndarray           # (atoms,) core charge Z
    total_dipole: np.ndarray      # (3,) molecular dipole in atomic units, from the density
    electrons: float

    @property
    def mulliken(self) -> np.ndarray:
        """The Mulliken charge: Z - on-site population - half of every overlap population."""
        return self.valence - self.onsite - 0.5 * self.overlap.sum(axis=1)


def populations(orb: Orbitals) -> Populations:
    """The populations and the atomic dipoles of the density of an xtb calculation."""
    S, D, atom = integrals(orb)
    P = density_matrix(orb)
    if abs(float(np.sum(P * S)) - float(orb.occupation.sum())) > 1e-3:
        raise ValueError("the density of the Molden file does not hold its electrons: the sum "
                         f"of P S is {float(np.sum(P * S)):.4f} for {orb.occupation.sum():.1f}; "
                         "the basis of the file was not read correctly")
    PS = P * S
    n_atoms = len(orb.numbers)
    onsite = np.zeros(n_atoms)
    overlap = np.zeros((n_atoms, n_atoms))
    atom_sum = np.zeros((n_atoms, len(atom)))
    for a in range(n_atoms):
        atom_sum[a, atom == a] = 1.0
    block = atom_sum @ PS @ atom_sum.T
    onsite = np.diag(block).copy()
    overlap = 2.0 * (block - np.diag(np.diag(block)))
    # the dipole of the on-site density about its atom: -sum P_mn <m|r - R_A|n>, m and n of A
    dip = np.zeros((n_atoms, 3))
    for a in range(n_atoms):
        idx = np.flatnonzero(atom == a)
        for x in range(3):
            Dx = D[x][np.ix_(idx, idx)] - orb.coords[a, x] * S[np.ix_(idx, idx)]
            dip[a, x] = -float(np.sum(P[np.ix_(idx, idx)] * Dx))
    z = np.array([VALENCE[int(k)] for k in orb.numbers], float)
    total = np.array([float(np.sum(z * orb.coords[:, x]) - np.sum(P * D[x]))
                      for x in range(3)])
    return Populations(orb.numbers, orb.coords * BOHR, onsite, overlap * 1.0, dip * BOHR, z,
                       total, float(np.sum(P * S)))


@dataclass
class Sites:
    coords: np.ndarray            # (sites, 3) angstrom
    charges: np.ndarray           # (sites,) electrons
    kind: List[str]               # "atom", "bond" or "dipole"
    atom: np.ndarray              # (sites,) the atom a site belongs to (the first one for a bond)


def sites(pop: Populations, bonds: Sequence[Tuple[int, int]], dipoles: bool = False,
          offset: float = DIPOLE_OFFSET) -> Sites:
    """The charges of the atoms and of the bond midpoints (and of the dipole pairs).

    `bonds` are the atom pairs that carry a bond site. The overlap population of every other
    pair is divided between the two atoms. The charges add up to the charge of the molecule.
    """
    n = len(pop.numbers)
    bonded = np.zeros((n, n), bool)
    for i, j in bonds:
        bonded[i, j] = bonded[j, i] = True
    other = np.where(bonded, 0.0, pop.overlap)
    atom_charge = pop.valence - pop.onsite - 0.5 * other.sum(axis=1)
    centres = [pop.coords[i] for i in range(n)]
    charges = [float(atom_charge[i]) for i in range(n)]
    kind = ["atom"] * n
    owner = list(range(n))
    for i, j in bonds:
        centres.append(0.5 * (pop.coords[i] + pop.coords[j]))
        charges.append(float(-pop.overlap[i, j]))
        kind.append("bond")
        owner.append(i)
    if dipoles:
        for i in range(n):
            d = pop.dipole[i]
            size = float(np.linalg.norm(d))
            if size < 1e-9:
                continue
            u = d / size
            q = size / (2.0 * offset)
            centres.append(pop.coords[i] + offset * u)
            charges.append(q)
            centres.append(pop.coords[i] - offset * u)
            charges.append(-q)
            kind += ["dipole", "dipole"]
            owner += [i, i]
    return Sites(np.array(centres, float), np.array(charges, float), kind, np.array(owner, int))


# --------------------------------------------------------------------------- #
# Running xtb
# --------------------------------------------------------------------------- #

def _save(path: str, pop: Populations) -> None:
    np.savez_compressed(path, numbers=pop.numbers, coords=pop.coords, onsite=pop.onsite,
                        overlap=pop.overlap, dipole=pop.dipole, valence=pop.valence,
                        total_dipole=pop.total_dipole, electrons=pop.electrons)


def _load(path: str) -> Populations:
    z = np.load(path, allow_pickle=False)
    return Populations(z["numbers"], z["coords"], z["onsite"], z["overlap"], z["dipole"],
                       z["valence"], z["total_dipole"], float(z["electrons"]))


def populations_of(mol, name: str, jobdir: str, xtb: Optional[str] = None,
                   timeout: float = 600.0) -> Populations:
    """Run GFN2-xTB on a molecule (a single point, its geometry as it stands) and divide its density.

    The result is kept in ``jobdir/populations.npz``; a second call reads it and runs nothing.
    The molecule needs its hydrogen atoms and a conformer.
    """
    import subprocess
    from rdkit import Chem
    from . import orca as QO
    from . import xtb as QX

    path = os.path.join(jobdir, "populations.npz")
    if os.path.isfile(path):
        pop = _load(path)
        if len(pop.numbers) == mol.GetNumAtoms():
            return pop
    os.makedirs(jobdir, exist_ok=True)
    mol = QO.prepare_molecule(mol)
    charge = Chem.GetFormalCharge(mol)
    mult = QO.multiplicity_for(mol, charge)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    with open(os.path.join(jobdir, "geom.xyz"), "w", newline="\n") as fh:
        fh.write(QO.xyz_block(symbols, mol.GetConformer().GetPositions(),
                              f"{name} charge={charge} mult={mult}"))
    args = [QX.find_xtb(xtb), "geom.xyz", "--gfn", "2", "--chrg", str(int(charge)), "--uhf",
            str(int(mult) - 1), "--molden"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        proc = subprocess.run(args, cwd=jobdir, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise QX.XtbError(f"xtb did not finish within {timeout:g} s")
    text = (proc.stdout or "") + (proc.stderr or "")
    if "normal termination of xtb" not in text:
        tail = " / ".join(line.strip() for line in text.strip().splitlines()[-3:])
        raise QX.XtbError(f"xtb failed (exit {proc.returncode}): {tail}")
    orb = read_molden(os.path.join(jobdir, "molden.input"))
    if len(orb.numbers) != len(symbols):
        raise QX.XtbError(f"xtb wrote {len(orb.numbers)} atoms, the molecule has {len(symbols)}")
    pop = populations(orb)
    _save(path, pop)
    for leftover in ("molden.input", "xtbrestart", "wbo", "xtbtopo.mol"):
        try:
            os.remove(os.path.join(jobdir, leftover))
        except OSError:
            pass
    return pop


def molecule_sites(mol, pop: Populations, dipoles: bool = False) -> Sites:
    """The sites of a molecule whose populations are known; its bonds carry the bond sites."""
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    if len(pop.numbers) != mol.GetNumAtoms():
        raise ValueError("the populations and the molecule have different numbers of atoms")
    return sites(pop, bonds, dipoles=dipoles)
