"""
Transport and thermodynamic properties of a 1:1 electrolyte from the mean spherical approximation.

The mean spherical approximation (MSA) is a theory of ionic solutions.  It describes the ions as
charged hard spheres of diameter `sigma` in a continuous solvent of a given permittivity.  It
extends the Debye-Hueckel theory, which treats the ions as points, to higher concentrations: the
Debye screening parameter kappa is replaced by 2 Gamma, with

    2 Gamma sigma = sqrt(1 + 2 kappa sigma) - 1.

From one set of ion parameters this module gives the four properties that a cell model needs:
the conductivity, the salt diffusion coefficient, the cation transference number and the
thermodynamic factor.

What is taken from the literature
---------------------------------
* The electrophoretic term (the flow that the ion cloud drags along): the velocity of an ion
  under a field E changes by  - z e E Gamma / (3 pi eta (1 + Gamma sigma))  (Bernard, Kunz, Blum
  and Turq, J. Phys. Chem. 96 (1992) 3833; printed as equation 26 of Bernard, Jardat, Rotenberg
  and Illien, J. Chem. Phys. 159 (2023) 164105).
* The relaxation term (the pull of the deformed ion cloud), for a 1:1 electrolyte, equation 44
  of the 2023 paper.  It does not depend on the mobilities of the two ions.
* The activity coefficient of the charged spheres,  ln gamma = - l_B Gamma / (1 + Gamma sigma),
  with l_B the Bjerrum length, and the Carnahan-Starling term of hard spheres.

What is added here (and is not part of the published theory)
-------------------------------------------------------------
* Salt diffusion and transference.  The same electrophoretic term is applied to the two forces
  that act on the ions in diffusion.  With g = k T Gamma / (3 pi eta (1 + Gamma sigma)) and the
  diffusion coefficients D1 (cation) and D2 (anion) of the free ions this gives

      t+ = (D1 - g) / (D1 + D2 - 2 g)
      D  = (2 D1 D2 - g (D1 + D2)) / (D1 + D2 - 2 g)   times the thermodynamic factor.

  To first order in g the second line is the Onsager-Fuoss correction of the Nernst-Hartley
  coefficient.  There is no relaxation term in diffusion, since both ions move the same way.
* Ion pairs.  A fraction 1 - alpha of the salt forms neutral pairs (mass action with the
  constant `association`, the free ions with the electrostatic activity coefficient above).
  Pairs carry no current.  They diffuse as a sphere with the volume of both ions.
* Viscosity.  The solution becomes more viscous with the salt.  The viscosity is
  eta0 exp(B c); all mobilities are divided by exp(B c).  This is an empirical factor.
* The conductivity is the product form  (1 + electrophoretic) x (1 + relaxation), which stays
  positive at high concentration.

What is left out: the difference between the reference frames of the measured and the computed
coefficients, the change of the permittivity with the salt, and ions of unequal diameter in the
screening (one mean diameter is used).

Units are SI: concentrations in mol/m3, lengths in m, diffusion coefficients in m2/s, the
association constant in m3/mol, the viscosity coefficient B in m3/mol.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict

import numpy as np
from scipy.optimize import brentq

BOLTZMANN = 1.380649e-23
AVOGADRO = 6.02214076e23
GAS = BOLTZMANN * AVOGADRO
FARADAY = 96485.33212
CHARGE = 1.602176634e-19
VACUUM = 8.8541878128e-12


@dataclass(frozen=True)
class Ions:
    """The parameters of one 1:1 electrolyte at one temperature."""
    d_cation: float            # diffusion coefficient of the free cation at infinite dilution
    d_anion: float             # the same for the anion
    sigma: float               # mean diameter of the ions
    association: float         # constant of ion pairing, m3/mol; 0 is no pairing
    viscosity_b: float         # viscosity = eta0 exp(viscosity_b * c)
    bjerrum: float             # Bjerrum length of the solvent
    eta0: float                # viscosity of the solvent, Pa s

    def scaled(self, factor: float) -> "Ions":
        """The same ions in a solvent whose viscosity is `1 / factor` times as large."""
        return replace(self, d_cation=self.d_cation * factor, d_anion=self.d_anion * factor,
                       eta0=self.eta0 / factor)


def bjerrum_length(permittivity: float, temperature: float) -> float:
    """The distance at which two unit charges interact with the energy k T."""
    return CHARGE ** 2 / (4.0 * np.pi * VACUUM * permittivity * BOLTZMANN * temperature)


def screening(c_free: float, bjerrum: float, sigma: float):
    """The Debye parameter kappa and the MSA parameter Gamma (both 1/m) of `c_free` mol/m3 of
    free 1:1 salt."""
    kappa = np.sqrt(8.0 * np.pi * bjerrum * AVOGADRO * max(float(c_free), 0.0))
    gamma = (np.sqrt(1.0 + 2.0 * kappa * sigma) - 1.0) / (2.0 * sigma)
    return kappa, gamma


def ln_gamma_charge(c_free: float, bjerrum: float, sigma: float) -> float:
    """The electrostatic part of the logarithm of the mean activity coefficient."""
    _, gamma = screening(c_free, bjerrum, sigma)
    return -bjerrum * gamma / (1.0 + gamma * sigma)


def ln_gamma_spheres(c: float, sigma: float) -> float:
    """The hard-sphere part (Carnahan and Starling) for 2 c mol/m3 of spheres."""
    x = min(np.pi / 6.0 * sigma ** 3 * 2.0 * c * AVOGADRO, 0.45)
    return (8.0 * x - 9.0 * x ** 2 + 3.0 * x ** 3) / (1.0 - x) ** 3


def free_fraction(c: float, association: float, bjerrum: float, sigma: float) -> float:
    """The fraction alpha of the salt that is free ions:
    association * c * alpha^2 * gamma(alpha c)^2 = 1 - alpha."""
    if association <= 0.0 or c <= 0.0:
        return 1.0

    def excess(alpha):
        g = np.exp(ln_gamma_charge(alpha * c, bjerrum, sigma))
        return association * c * alpha ** 2 * g ** 2 - (1.0 - alpha)
    return float(brentq(excess, 1e-12, 1.0, xtol=1e-13))


def relaxation(c_free: float, bjerrum: float, sigma: float) -> float:
    """The relative change of the conductivity by the relaxation of the ion cloud (negative)."""
    kappa, gamma = screening(c_free, bjerrum, sigma)
    if kappa == 0.0:
        return 0.0
    lam = 1.0 / kappa
    r2 = np.sqrt(2.0)
    top = 1.0 - np.exp(-r2 * sigma / lam)
    bottom = 1.0 + 2.0 * r2 * gamma * lam \
        + 4.0 * gamma ** 2 * lam ** 2 * (1.0 - np.exp(-sigma / (r2 * lam)))
    return -bjerrum / (6.0 * sigma * (1.0 + gamma * sigma) ** 2) * top / bottom


def _ln_gamma_salt(c: float, p: Ions) -> float:
    """Logarithm of the mean activity coefficient of the salt as weighed in (pairs included)."""
    alpha = free_fraction(c, p.association, p.bjerrum, p.sigma)
    return np.log(alpha) + ln_gamma_charge(alpha * c, p.bjerrum, p.sigma) \
        + ln_gamma_spheres(c, p.sigma)


def thermodynamic_factor(c: float, p: Ions, step: float = 1e-3) -> float:
    """1 + d ln(gamma) / d ln(c) of the salt."""
    up, down = _ln_gamma_salt(c * np.exp(step), p), _ln_gamma_salt(c * np.exp(-step), p)
    return 1.0 + (up - down) / (2.0 * step)


def properties(c: float, temperature: float, p: Ions) -> Dict[str, float]:
    """The four properties of the electrolyte at the concentration `c` (mol/m3).

    Returns the conductivity (S/m), the salt diffusion coefficient (m2/s), the cation
    transference number, the thermodynamic factor and the free fraction of the salt.
    """
    c = float(c)
    kT = BOLTZMANN * temperature
    alpha = free_fraction(c, p.association, p.bjerrum, p.sigma)
    _, gamma = screening(alpha * c, p.bjerrum, p.sigma)
    thick = np.exp(p.viscosity_b * c)
    d1, d2 = p.d_cation / thick, p.d_anion / thick
    g = kT * gamma / (3.0 * np.pi * p.eta0 * thick * (1.0 + gamma * p.sigma))
    carried = d1 + d2 - 2.0 * g                       # what carries the current
    if carried <= 0.0:
        return {"conductivity": float("nan"), "diffusivity": float("nan"),
                "transference": float("nan"), "thermodynamic_factor": float("nan"),
                "free_fraction": alpha}
    kappa = FARADAY ** 2 * alpha * c / (GAS * temperature) * carried \
        * (1.0 + relaxation(alpha * c, p.bjerrum, p.sigma))
    d_pair = (d1 ** -3 + d2 ** -3) ** (-1.0 / 3.0)
    tdf = thermodynamic_factor(c, p)
    d_ions = (2.0 * d1 * d2 - g * (d1 + d2)) / carried
    return {"conductivity": float(kappa),
            "diffusivity": float(tdf * (alpha * d_ions + 2.0 * (1.0 - alpha) * d_pair)),
            "transference": float((d1 - g) / carried),
            "thermodynamic_factor": float(tdf),
            "free_fraction": float(alpha)}


# --------------------------------------------------------------------------- fitting
#: the fitted quantities, their lower and upper bounds, and whether the logarithm is fitted
BOUNDS = {
    "d_sum": (1e-11, 1e-8, True),          # d_cation + d_anion, m2/s
    "t0": (0.10, 0.60, False),             # d_cation / (d_cation + d_anion)
    "sigma": (0.3e-9, 1.2e-9, True),
    "association": (1e-6, 1.0, True),      # m3/mol; 1e-3 m3/mol is 1 L/mol
    "viscosity_b": (0.0, 3e-3, False),     # m3/mol
    "bjerrum": (1.0e-9, 6.0e-9, True),
    "eta0": (2e-4, 2e-2, True),
}
NAMES = tuple(BOUNDS)


def to_ions(values: Dict[str, float]) -> Ions:
    return Ions(d_cation=values["d_sum"] * values["t0"],
                d_anion=values["d_sum"] * (1.0 - values["t0"]),
                sigma=values["sigma"], association=values["association"],
                viscosity_b=values["viscosity_b"], bjerrum=values["bjerrum"], eta0=values["eta0"])


def from_ions(p: Ions) -> Dict[str, float]:
    total = p.d_cation + p.d_anion
    return {"d_sum": total, "t0": p.d_cation / total, "sigma": p.sigma,
            "association": p.association, "viscosity_b": p.viscosity_b, "bjerrum": p.bjerrum,
            "eta0": p.eta0}


def _encode(name: str, value: float) -> float:
    low, high, logarithm = BOUNDS[name]
    if logarithm:
        return (np.log(value) - np.log(low)) / (np.log(high) - np.log(low))
    return (value - low) / (high - low)


def _decode(name: str, x: float) -> float:
    low, high, logarithm = BOUNDS[name]
    x = min(max(float(x), 0.0), 1.0)
    if logarithm:
        return float(np.exp(np.log(low) + x * (np.log(high) - np.log(low))))
    return float(low + x * (high - low))


#: how a difference between a computed and a measured value is counted in a fit
TRANSFERENCE_SCALE = 0.3
#: what a point counts where the theory has no value
NO_VALUE = 10.0


def residuals(p: Ions, temperature: float, measured: Dict[str, Dict[float, float]]) -> np.ndarray:
    """Differences between the theory and measured values.

    `measured` maps a property ("conductivity", "diffusivity", "transference",
    "thermodynamic_factor") to {concentration in mol/m3: value}.  The conductivity, the diffusion
    coefficient and the thermodynamic factor count by the logarithm of their ratio, the
    transference number by its difference divided by 0.3.
    """
    out = []
    cache = {}
    for name, table in measured.items():
        for c, value in table.items():
            if c not in cache:
                cache[c] = properties(c, temperature, p)
            got = cache[c][name]
            if not np.isfinite(got) or (name != "transference" and got <= 0.0):
                out.append(NO_VALUE)
            elif name == "transference":
                out.append((got - value) / TRANSFERENCE_SCALE)
            else:
                out.append(np.log(got / value))
    return np.asarray(out, float)


def fit(temperature: float, measured: Dict[str, Dict[float, float]], free=NAMES,
        start: Dict[str, float] = None, fixed: Ions = None, starts: int = 8, seed: int = 0):
    """Least-squares fit of the quantities named in `free`; the others are read from `fixed`.

    Returns a list of (cost, Ions), one per start, the best first.  The first start is `start`
    (or `fixed`) when one is given; the others are drawn at random inside the bounds, where the
    theory has a value at every measured point.
    """
    from scipy.optimize import least_squares
    free = tuple(free)
    base = from_ions(fixed) if fixed is not None else None
    if base is None and set(free) != set(NAMES):
        raise ValueError("quantities that are not fitted need `fixed`")

    def ions(x):
        values = dict(base) if base is not None else {}
        for name, xi in zip(free, x):
            values[name] = _decode(name, xi)
        return to_ions(values)

    rng = np.random.default_rng(seed)
    first = start if start is not None else base
    x0s = []
    if first is not None:
        x0s.append(np.clip([_encode(n, first[n]) for n in free], 0.02, 0.98))
    tries = 0
    while len(x0s) < max(int(starts), 1):
        x0 = rng.uniform(0.05, 0.95, len(free))
        tries += 1
        # a start where the theory has no value cannot move: draw again (up to 500 times)
        if tries <= 500 and np.any(residuals(ions(x0), temperature, measured) == NO_VALUE):
            continue
        x0s.append(x0)
    found = []
    for x0 in x0s:
        res = least_squares(lambda x: residuals(ions(x), temperature, measured), x0,
                            bounds=(0.0, 1.0), x_scale=0.1, max_nfev=400)
        found.append((float(2.0 * res.cost), ions(res.x)))
    found.sort(key=lambda t: t[0])
    return found
