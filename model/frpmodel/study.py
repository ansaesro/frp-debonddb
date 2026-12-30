"""Parametric study: which beams are simulated and how."""
import numpy as np
import pandas as pd
from scipy.stats import qmc

from .database import tensile_strength
from .whole_beam import WholeBeam

# parameter: (minimum, maximum, logarithmic scale). See the README for the source of every range
RANGES = {
    "uniform": (0, 1, False),       # 0: two point loads, 1: uniform load
    "a_d": (3, 12.5, True),         # distance from the support to the maximum moment / effective depth
    "h": (100, 600, True),          # beam depth, mm
    "d_h": (0.75, 0.95, False),     # effective depth / depth
    "rho": (0.3, 2.0, True),        # tension steel, %
    "rho_c": (0, 1.5, False),       # compression steel / tension steel
    "fy": (250, 650, False),        # yield strength of the steel, MPa
    "phi": (8, 28, True),           # diameter of the tension bars, mm
    "fc": (14, 56, False),          # mean cylinder strength of the concrete, MPa
    "K": (20, 600, True),           # laminate stiffness Ef tf, kN/mm
    "bf_b": (0.15, 1, False),       # laminate width / beam width
    "spacing": (25, 200, True),     # mean crack spacing, mm
    "Gf": (0.1, 2.5, True),         # bond energy, N/mm
    "tau": (2, 14, True),           # peak bond stress, MPa
}
WIDTH = 200.0                       # mm. Moments are proportional to the width, so one value is enough
RUPTURE = 16.0                      # laminate rupture strain, per mille (median of the database)
LARGEST = 20.0                      # per mille: the simulation stops here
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
    """Model input for a set of parameters. The number of bars need not be whole: only their perimeter matters."""
    b, d = WIDTH, p.d_h * p.h
    As = p.rho / 100 * b * d
    return dict(b=b, h=p.h, d=d, a=p.a_d * d, load="uniform" if p.uniform else "point", As=As, nb=4 * As / (np.pi * p.phi**2), phi=p.phi,
                Asc=p.rho_c * As, dc=p.h - d, fy=p.fy, Es=200e3, fcm=p.fc, fctm=tensile_strength(p.fc), Ef=1000 * p.K, tf=1.0, bf=p.bf_b * b)


def law(p):
    """Bilinear law with the given energy and peak. Slip at the peak / slip at debonding as in the law of Lu et al. (2005)."""
    ft, sf = 0.395 * (p.fc / 0.8) ** 0.55, 2 * p.Gf / p.tau
    return p.tau, min(0.0195 * 1.5 / 0.616 * ft**1.5, 0.5) * sf, sf


def simulate(p):
    """One beam: strain and moment when the laminate comes off, when the concrete crushes and when the laminate breaks.

    The calculation goes on after crushing and after rupture, so that the result changes smoothly with the
    parameters. What happens first is decided afterwards. The last two are empty if the laminate comes off before.
    """
    v = beam(p)
    b = WholeBeam(v, spacing=min(p.spacing, v["a"] / 2), law=law(p))
    r = b.run(LARGEST / 1000, stop_at_crushing=False)
    path = np.array(b.path)
    i = int(np.argmax(path[:, 2] >= RUPTURE))
    M = np.interp(RUPTURE, path[i - 1:i + 1, 2], path[i - 1:i + 1, 1]) if i else np.nan
    return dict(strain=r["strain"], M=r["M"], concrete=r["ec"], sudden=float(b.sudden), strain_crushing=r["strain_crushing"], M_crushing=r["M_crushing"],
                M_rupture=max(M, path[:i, 1].max()) if i else np.nan)


def simulate_all(params, jobs=-1):
    from joblib import Parallel, delayed
    rows = Parallel(jobs)(delayed(simulate)(p) for p in params.itertuples())
    return pd.concat([params.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def failure(t, rupture=RUPTURE):
    """What happens first in every simulated beam, with its moment and laminate strain."""
    crush = t.strain_crushing.fillna(np.inf)
    e = np.minimum(np.minimum(t.strain, crush), rupture)
    mode = np.where(t.strain <= e, "debonding", np.where(crush <= e, "concrete crushing", "laminate rupture"))
    M = np.select([mode == "debonding", mode == "concrete crushing"], [t.M, t.M_crushing], t.M_rupture)
    return pd.DataFrame(dict(M=M, strain=e, mode=mode), index=t.index)
