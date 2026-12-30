"""Bond between an FRP laminate and concrete. Units: mm, MPa, N/mm."""
import numpy as np

KAPPA = 33_300.0        # N/mm, curvature term of fib Bulletin 90, mean value (Codina et al. 2023, eq. 15)


def lu_law(fc, bf, bc, k_energy=1.0, k_peak=1.0):
    """Bilinear bond-slip law of Lu et al. (2005), 10.1016/j.engstruct.2005.01.014.

    fc: mean cylinder strength; bf, bc: widths of the laminate and of the concrete.
    k_energy and k_peak multiply the fracture energy and the peak stress of the general law.
    Returns (tau_max, s0, sf): peak stress (MPa), slip at the peak and slip at debonding (mm).
    """
    ft = 0.395 * (fc / 0.8) ** 0.55
    bw = np.sqrt((2.25 - bf / bc) / (1.25 + bf / bc))
    tau_max, s0, Gf = 1.5 * bw * ft, 0.0195 * bw * ft, 0.308 * bw**2 * np.sqrt(ft)
    tau_max, Gf = tau_max * k_peak, Gf * k_energy
    sf = 2 * Gf / tau_max
    return tau_max, np.minimum(s0, 0.5 * sf), sf


def fracture_energy(law):
    """Area under the law, N/mm."""
    return law[0] * law[2] / 2


def friction_stress(fcm):
    """Friction on the debonded surface, MPa. fib Bulletin 90, mean value (Codina et al. 2023, eq. 14)."""
    return 17.5 * fcm**-0.89


def bond_stress(s, law, tau_friction=0.0):
    """Bond stress for the slip s, in both directions. The debonded part keeps the friction stress."""
    tau_max, s0, sf = law
    a = np.abs(s)
    softening = np.where(a < sf, tau_max * (sf - a) / (sf - s0), 0.0)
    return np.sign(s) * np.where(a <= s0, tau_max * a / s0, np.maximum(softening, tau_friction))
