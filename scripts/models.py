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


def _inputs(fc, Ef_GPa, tf, bf, bc, Lb):
    fc, Ef, tf, bf, bc, Lb = (np.asarray(v, float) for v in (fc, Ef_GPa, tf, bf, bc, Lb))
    return fc, Ef * 1e3, tf, bf, np.clip(bf / bc, 0, 1), Lb


def neubauer_rostasy_1997(fc, Ef_GPa, tf, bf, bc, Lb):
    """Neubauer & Rostasy (1997), mean value, kN. Concrete tensile strength taken as 0.3 fc^(2/3)."""
    fc, E, tf, bf, r, Lb = _inputs(fc, Ef_GPa, tf, bf, bc, Lb)
    ft = 0.3 * fc ** (2 / 3)
    x = np.minimum(Lb / np.sqrt(E * tf / (2 * ft)), 1)
    return 0.64 * np.sqrt(1.125 * (2 - r) / (1 + bf / 400)) * bf * np.sqrt(E * tf * ft) * x * (2 - x) / 1e3


def lu_2005(fc, Ef_GPa, tf, bf, bc, Lb):
    """Lu, Teng, Ye & Jiang (2005), kN, doi 10.1016/j.engstruct.2005.01.014. ft = 0.395 fcu^0.55 with fcu = fc/0.8."""
    fc, E, tf, bf, r, Lb = _inputs(fc, Ef_GPa, tf, bf, bc, Lb)
    ft = 0.395 * (fc / 0.8) ** 0.55
    bw = np.sqrt((2.25 - r) / (1.25 + r))
    Gf, tm, s0 = 0.308 * bw ** 2 * np.sqrt(ft), 1.5 * bw * ft, 0.0195 * bw * ft
    sf = 2 * Gf / tm
    k1, k2 = np.sqrt(tm / (s0 * E * tf)), np.sqrt(tm / ((sf - s0) * E * tf))
    a = np.arcsin(0.99 * np.sqrt((sf - s0) / sf)) / k2
    Le = a + np.log((k1 + k2 * np.tan(k2 * a)) / (k1 - k2 * np.tan(k2 * a))) / (2 * k1)
    return np.sin(np.pi / 2 * np.minimum(Lb / Le, 1)) * bf * np.sqrt(2 * E * tf * Gf) / 1e3


def dai_2005(fc, Ef_GPa, tf, bf, bc, Lb):
    """Dai, Ueda & Sato (2005), kN: (bf + 7.4) sqrt(2 Ef tf Gf), Gf = 0.514 fc^0.236. No length factor."""
    fc, E, tf, bf, r, Lb = _inputs(fc, Ef_GPa, tf, bf, bc, Lb)
    return (bf + 7.4) * np.sqrt(2 * E * tf * 0.514 * fc ** 0.236) / 1e3


def maeda_1997(fc, Ef_GPa, tf, bf, bc, Lb):
    """Maeda et al. (1997), kN: mean stress 110.2e-6 Ef tf over Le = exp(6.13 - 0.58 ln(Ef tf)), Ef in GPa for Le."""
    fc, E, tf, bf, r, Lb = _inputs(fc, Ef_GPa, tf, bf, bc, Lb)
    return 110.2e-6 * E * tf * bf * np.minimum(Lb, np.exp(6.13 - 0.58 * np.log(E * tf / 1e3))) / 1e3


def zhang_2023(fc, Ef_GPa, tf, bf, bc, Lb, c=45.22):
    """Zhang et al. (2023), kN: strain c sqrt(sqrt(fc)/(Ef tf)) in percent; 45.22 predictive, 33.64 design.

    Algebraically Chen & Teng (2001) without width and length factors: 0.452 against 0.427."""
    fc, E, tf, bf, r, Lb = _inputs(fc, Ef_GPa, tf, bf, bc, Lb)
    return c / 100 * np.sqrt(np.sqrt(fc) / (E * tf)) * E * tf * bf / 1e3


def law_terms(fc, Ef_GPa, tf, bf, bc, Lb):
    """Regressors of the refitted law: ln fc, ln Ef tf, ln bf, ln of the Chen & Teng width and length factors, ln of L/Le beyond Le, and 1 for laminates of 1 mm or more."""
    fc, E, tf, bf, r, Lb = _inputs(fc, Ef_GPa, tf, bf, bc, Lb)
    Le = np.sqrt(E * tf / np.sqrt(fc))
    return np.c_[np.log(fc), np.log(E * tf), np.log(bf), 0.5 * np.log((2 - r) / (1 + r)), np.log(np.sin(np.pi / 2 * np.minimum(Lb / Le, 1))), np.log(np.maximum(Lb / Le, 1)), (tf >= 1).astype(float)]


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
