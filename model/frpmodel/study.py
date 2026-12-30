"""Parametric study: which beams are simulated and how."""
import numpy as np
import pandas as pd
from scipy.stats import qmc

from .beam import debonding, section, yield_moment
from .database import tensile_strength

# parameter: (minimum, maximum, logarithmic scale). See the README for the source of every range
RANGES = {
    "uniform": (0, 1, False),       # 0: two point loads, 1: uniform load
    "a_d": (3, 12.5, True),         # distance from the support to the maximum moment / effective depth
    "h": (100, 600, True),          # beam depth, mm
    "d_h": (0.75, 0.95, False),     # effective depth / depth
    "rho": (0.3, 2.0, True),        # tension steel, %
    "rho_c": (0, 1.5, False),       # compression steel / tension steel
    "fy": (250, 650, False),        # yield strength of the steel, MPa
    "fc": (14, 56, False),          # mean cylinder strength of the concrete, MPa
    "K": (20, 600, True),           # laminate stiffness Ef tf, kN/mm
    "bf_b": (0.15, 1, False),       # laminate width / beam width
    "spacing": (25, 200, True),     # mean crack spacing, mm
    "Gf": (0.1, 2.5, True),         # bond energy, N/mm
    "tau": (2, 14, True),           # peak bond stress, MPa
}
WIDTH = 200.0                       # mm. Moments are proportional to the width, so one value is enough
RUPTURE = 16.0                      # laminate rupture strain, per mille (median of the database)
LARGEST = 25.0                      # per mille: the simulation stops here
SEED_TRAIN, SEED_TEST = 2027, 90210


def sample(n, seed):
    """Sobol sequence: fills the space of parameters evenly. n must be a power of two."""
    u = qmc.Sobol(len(RANGES), scramble=True, rng=seed).random(n)
    return from_unit(u)


def from_unit(u):
    """Parameters from numbers between 0 and 1, one column each."""
    out = {}
    for (name, (low, high, log)), c in zip(RANGES.items(), np.asarray(u).T):
        out[name] = (c >= 0.5).astype(float) if name == "uniform" else low * (high / low) ** c if log else low + (high - low) * c
    return pd.DataFrame(out)


def beam(p):
    """Model input for a set of parameters. The number of bars only affects the crack spacing, which is given."""
    b, d = WIDTH, p.d_h * p.h
    As = p.rho / 100 * b * d
    return dict(b=b, h=p.h, d=d, a=p.a_d * d, load="uniform" if p.uniform else "point", As=As, nb=2, phi=np.sqrt(2 * As / np.pi),
                Asc=p.rho_c * As, dc=p.h - d, fy=p.fy, Es=200e3, fcm=p.fc, fctm=tensile_strength(p.fc), Ef=1000 * p.K, tf=1.0, bf=p.bf_b * b)


def law(p):
    """Bilinear law with the given energy and peak. The slip at the peak is a fifth of the last one: it has no effect."""
    sf = 2 * p.Gf / p.tau
    return p.tau, 0.2 * sf, sf


def simulate(p):
    """One beam: strain and moment at debonding, and at concrete crushing and steel yielding.

    Debonding is computed as if the concrete could not crush, so that the result changes smoothly with the
    parameters. What happens first is decided afterwards.
    """
    v = beam(p)
    r = debonding(v, law(p), min(p.spacing, v["a"] / 2), curvature=False, ef_max=LARGEST / 1000, crushing=False)
    s = section(v, ef_max=LARGEST / 1000)
    return dict(strain=r["strain_max"], M=r["M"], strip=r["strip"], strain_crushing=1000 * s["ef"][-1], M_crushing=s["M"][-1],
                M_yield=yield_moment(v, section(v, ef_max=LARGEST / 1000, crushing=False)))


def simulate_all(params, jobs=-1):
    from joblib import Parallel, delayed
    rows = Parallel(jobs)(delayed(simulate)(p) for p in params.itertuples())
    return pd.concat([params.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def failure_mode(t):
    """What happens first: debonding, concrete crushing or laminate rupture."""
    first = np.minimum(t.strain_crushing, RUPTURE)
    return np.where(t.strain < first, "debonding", np.where(t.strain_crushing < RUPTURE, "concrete crushing", "laminate rupture"))
