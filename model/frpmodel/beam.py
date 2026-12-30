"""Reinforced concrete beam strengthened in flexure: intermediate crack debonding of the laminate.

A beam is a dict in mm and MPa: b, h, d (section and effective depth), As, nb, phi (tension bars: area, number and
diameter), Asc, dc (compression bars: area and depth), fy, Es, fcm, fctm, Ef, tf, bf (laminate) and a, the distance
from the support to the first section with the maximum moment. Optional: load, 'point' (default), 'uniform', or the
list of distances from the support to the loads on half a span.
"""
import numpy as np

from .bond import KAPPA, bond_stress, friction_stress, lu_law

FIBRES = (np.arange(50) + 0.5) / 50       # the compression zone in 50 layers, from the neutral axis to the top
STRENGTH_RATIO, UNIFORM = 1.08, 0.05      # class B bars (Eurocode 2, table C.1): tensile/yield strength, strain at the largest force


def hardening_modulus(fy, Es=200e3):
    """Slope of the steel after yielding, MPa, for class B bars."""
    return (STRENGTH_RATIO - 1) * fy / (UNIFORM - fy / Es)


def section(v, n=400, ef_max=0.017, crushing=True, hardening=False):
    """Cracked section for increasing laminate strain: plane sections, parabola-rectangle concrete (Eurocode 2),
    elastic-plastic steel, with or without hardening, and elastic laminate. Returns laminate strain, moment (kN m),
    concrete and steel strain."""
    H = hardening_modulus(v["fy"], v["Es"]) if hardening else 0.0
    ef = np.linspace(1e-5, ef_max, n)
    low, high = np.full(n, 1e-3 * v["h"]), np.full(n, 0.95 * v["d"])
    for _ in range(50):                    # bisection on the depth of the neutral axis
        x = (low + high) / 2
        ec, es, e2 = (ef * z / (v["h"] - x) for z in (x, v["d"] - x, x - v["dc"]))
        r = np.minimum(ec[:, None] * FIBRES / 0.002, 1)
        s = v["fcm"] * (2 * r - r**2)
        Fc, z = s.mean(1) * v["b"] * x, x * (1 - (s * FIBRES).mean(1) / s.mean(1))
        Fs = v["As"] * np.minimum(v["fy"] + H * np.maximum(es - v["fy"] / v["Es"], 0), v["Es"] * es)
        F2 = v["Asc"] * np.clip(v["Es"] * e2, -v["fy"], v["fy"])
        Ff = v["Ef"] * v["bf"] * v["tf"] * ef
        excess = Fc + F2 > Fs + Ff
        high, low = np.where(excess, x, high), np.where(excess, low, x)
    M = (Fs * (v["d"] - z) + Ff * (v["h"] - z) + F2 * (z - v["dc"])) / 1e6
    end = np.argmax(ec >= 0.0035) + 1 if crushing and (ec >= 0.0035).any() else n
    return dict(ef=ef[:end], M=np.maximum.accumulate(M)[:end], ec=ec[:end], es=es[:end])


def yield_moment(v, table=None):
    """Moment at which the tension steel yields, kN m."""
    t = table or section(v)
    return t["M"][np.argmax(t["es"] >= v["fy"] / v["Es"])]


def crack_spacing(v):
    """Mean crack spacing, mm. fib Bulletin 90 (Codina et al. 2023, eqs. 16-21)."""
    Mcr = max(1.6 - v["h"] / 1000, 1) * v["fctm"] * v["b"] * v["h"] ** 2 / 6
    bond = v["nb"] * np.pi * v["phi"] * 0.43 * v["fcm"] ** (2 / 3)
    return 1.5 * Mcr / (0.85 * v["h"] * bond)


def moment_shape(v, x):
    """Moment at the distance x from the section of maximum moment towards the support, divided by the maximum."""
    load, a = v.get("load", "point"), v["a"]
    if isinstance(load, str):
        return 1 - x / a if load == "point" else 1 - (x / a) ** 2
    z, p = a - np.asarray(x, float), np.asarray(load, float)
    M = lambda z: len(p) * z - np.maximum(z[..., None] - p, 0).sum(-1)
    return M(z) / M(np.asarray(float(a)))


def strip(v, sr, law, e2, tau_friction=0.0, dx=1.0, n=601):
    """Largest laminate strain at the more loaded crack for each strain e2 at the less loaded one.

    The strip between two cracks is solved like the joint, but it starts with the strain e2 and an unknown slip:
    n slips are tried and the one that holds most is kept (boundary conditions of Teng, Yuan and Chen 2006,
    10.1016/j.ijsolstr.2005.07.023).
    """
    K, e2 = v["Ef"] * v["tf"], np.atleast_1d(e2)
    slices = max(round(sr / dx), 4)
    dx = sr / slices
    s = np.linspace(-law[2], law[2], n)[:, None] * np.ones(len(e2))
    e = e2 + bond_stress(s, law, tau_friction) * dx / 2 / K
    for i in range(slices):
        s = s + e * dx
        e = e + bond_stress(s, law, tau_friction) * (dx if i < slices - 1 else dx / 2) / K
    return e.max(axis=0)


def debonding(v, law=None, sr=None, friction=True, curvature=True, curvature_at="less loaded crack",
              ef_max=0.017, crushing=True, dx=1.0, n=601, steps=1500):
    """Moment at which the first strip between two cracks lets go.

    Cracks are placed every sr from the section of maximum moment to the support. A strip fails when the strain at
    its more loaded crack exceeds what bond, friction and curvature can hold (fib Bulletin 90, Codina et al. 2023).
    Returns the maximum moment M (kN m), P (kN, two point loads), the laminate strain at the failing strip and at the
    section of maximum moment (per mille), the three contributions (kN), the strip and the failure mode.
    """
    law = law or lu_law(v["fcm"], v["bf"], v["b"])
    sr = sr or crack_spacing(v)
    t, K, width = section(v, ef_max=ef_max, crushing=crushing), v["Ef"] * v["tf"], v["bf"] / 1000
    grid = np.linspace(0, t["ef"][-1], 70)
    bond = strip(v, sr, law, grid, dx=dx, n=n)
    rubbed = strip(v, sr, law, grid, friction_stress(v["fcm"]), dx=dx, n=n) if friction else bond
    curv = lambda e: KAPPA * sr / K * (e + np.interp(e, t["ef"], t["ec"])) / v["h"] * curvature
    x = np.arange(0, v["a"] + 1e-9, sr)
    M = np.linspace(1e-3, 1, steps) * t["M"][-1]
    e = np.interp(M[:, None] * moment_shape(v, x), t["M"], t["ef"])
    e1, e2 = e[:, :-1], e[:, 1:]
    extra = curv(e1 if curvature_at == "more loaded crack" else e2)
    use = e1 / (np.interp(e2, grid, rubbed) + extra)
    fails = (use >= 1).any(axis=1)
    i = np.argmax(fails) if fails.any() else -1
    j = use[i].argmax()
    u, r = (np.interp(e2[i, j], grid, c) for c in (bond, rubbed))
    limit = "concrete crushing" if t["ec"][-1] >= 0.0035 else "laminate rupture"
    return dict(M=M[i], P=2 * M[i] / (v["a"] / 1000), strain=1000 * e1[i, j], strain_max=1000 * e[i, 0], sr=sr, strip=int(j),
                bond=(u - e2[i, j]) * K * width, friction=(r - u) * K * width, curvature=extra[i, j] * K * width,
                mode="debonding" if fails.any() else limit)
