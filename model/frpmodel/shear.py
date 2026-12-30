"""Shear is not in the beam model. These checks say whether a beam would reach the load that the model gives."""
import numpy as np

from .beam import moment_shape


def shear_force(v, M):
    """Shear (kN) for the maximum moment M (kN m), at a distance d from the support when the load is spread."""
    z = v["d"] if isinstance(v.get("load", "point"), str) and v.get("load") == "uniform" else 1.0
    x = v["a"] - np.array([z, z + 1.0])
    return M * 1000 * abs(np.diff(moment_shape(v, x))[0])


def without_stirrups(v):
    """Shear (kN) that the concrete holds without stirrups. Eurocode 2, equation 6.2a, mean strength and no safety factor."""
    k, rho = min(1 + np.sqrt(200 / v["d"]), 2), min(v["As"] / v["b"] / v["d"], 0.02)
    f = v["fcm"]
    return max(0.18 * k * (100 * rho * f) ** (1 / 3), 0.035 * k**1.5 * np.sqrt(f)) * v["b"] * v["d"] / 1000


def largest_with_stirrups(v):
    """Shear (kN) that crushes the inclined struts at 45 degrees, however many stirrups there are. Eurocode 2, equation 6.9."""
    return 0.5 * v["b"] * 0.9 * v["d"] * 0.6 * (1 - v["fcm"] / 250) * v["fcm"] / 1000


def shear_check(v, M):
    """1: concrete alone holds the shear. 2: the beam needs stirrups. 3: it cannot reach the load, whatever the stirrups."""
    V = shear_force(v, M)
    return 1 if V <= without_stirrups(v) else 2 if V <= largest_with_stirrups(v) else 3
