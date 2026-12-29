"""Mechanical models used in the analysis (units: N, mm, MPa unless stated)."""
import math

import numpy as np


def chen_teng_2001(fc, Ef_GPa, tf, bf, bc, Lb, alpha=0.427):
    """Chen & Teng (2001) bond strength in kN; alpha = 0.427 is the mean fit, 0.315 the design value.

    J. Struct. Eng. 127(7):784-791, doi 10.1061/(ASCE)0733-9445(2001)127:7(784)
    """
    fc, Ef, tf, bf, bc, Lb = (np.asarray(v, float) for v in (fc, np.asarray(Ef_GPa, float) * 1e3, tf, bf, bc, Lb))
    Le = np.sqrt(Ef * tf / np.sqrt(fc))
    r = np.clip(bf / bc, 0, 1)
    beta_p = np.sqrt((2 - r) / (1 + r))
    beta_L = np.where(Lb >= Le, 1.0, np.sin(np.pi * Lb / (2 * Le)))
    return alpha * beta_p * beta_L * np.sqrt(fc) * bf * Le / 1e3, Le


def aci440_strain_limit(fc, Ef_GPa, tf_total, ffu):
    """ACI 440.2R debonding strain limit 0.41 sqrt(fc/(n Ef tf)) <= 0.9 efu."""
    e = 0.41 * np.sqrt(np.asarray(fc, float) / (np.asarray(Ef_GPa, float) * 1e3 * np.asarray(tf_total, float)))
    return np.minimum(e, 0.9 * np.asarray(ffu, float) / (np.asarray(Ef_GPa, float) * 1e3))


def _conc(eps_top, x, fc, b):
    """Force and lever arm (from the top) of a parabola-rectangle block; eps_c2 = 0.002."""
    e = eps_top / 0.002
    if e <= 1:
        a = e - e * e / 3
        g = (e / 3 - e * e / 12) / a if a else 1 / 3
        return a * fc * b * x, g * x
    a = 1 - 1 / (3 * e)
    g = (0.5 - 1 / (3 * e) + 1 / (12 * e * e)) / a
    return a * fc * b * x, g * x


def section_moment(eps_f, b, h, d, As, fy, Es, fc, Af, Ef):
    """Moment (N mm) and top strain for a given FRP strain at depth h (cracked section, no compression steel)."""
    lo, hi = 1e-3 * h, 0.95 * d
    for _ in range(80):
        x = 0.5 * (lo + hi)
        et = eps_f * x / (h - x)
        es = eps_f * (d - x) / (h - x)
        T = As * min(fy, Es * es) + Af * Ef * eps_f
        C, g = _conc(et, x, fc, b)
        if C > T:
            hi = x
        else:
            lo = x
    M = As * min(fy, Es * es) * (d - g) + Af * Ef * eps_f * (h - g)
    return M, et


def frp_strain_at_moment(M_kNm, b, h, d, As, fy, Es_GPa, fc, Af, Ef_GPa):
    """FRP strain that balances the measured failure moment (strain compatibility). NaN if not reachable."""
    Es, Ef, M = Es_GPa * 1e3, Ef_GPa * 1e3, M_kNm * 1e6
    lo, hi = 1e-6, 0.06
    if section_moment(hi, b, h, d, As, fy, Es, fc, Af, Ef)[0] < M:
        return math.nan, math.nan
    for _ in range(60):
        e = 0.5 * (lo + hi)
        if section_moment(e, b, h, d, As, fy, Es, fc, Af, Ef)[0] < M:
            lo = e
        else:
            hi = e
    return e, section_moment(e, b, h, d, As, fy, Es, fc, Af, Ef)[1]
