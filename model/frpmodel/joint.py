"""FRP-to-concrete joint loaded at one end."""
import numpy as np

from .bond import bond_stress


def joint(Ef, tf, bf, L, law, dx=0.5, n=1500):
    """Pull-off test by finite differences, marching from the free end, where the laminate has no strain.

    Same equation as Gomez, Torres and Barris (2020), 10.3390/ma13071770. Every slip tried at the free end
    gives one point of the load-slip curve. Returns the curve and the maximum load (kN).
    """
    slices = max(round(L / dx), 1)
    dx = L / slices
    s = np.geomspace(1e-30, law[2], n)
    strain = bond_stress(s, law) * dx / 2 / (Ef * tf)
    history = [s]
    for i in range(slices):
        s = s + strain * dx
        strain = strain + bond_stress(s, law) * (dx if i < slices - 1 else dx / 2) / (Ef * tf)
        history.append(s)
    P = Ef * tf * bf * strain / 1000
    return dict(x=np.linspace(0, L, slices + 1), slip=np.array(history), slip_loaded=s, P=P, Pmax=P.max())


def joint_exact(Ef, tf, bf, L, law):
    """Closed-form maximum load of Yuan et al. (2004), 10.1016/j.engstruct.2003.11.006, in kN."""
    tau_max, s0, sf = law
    l1, l2 = np.sqrt(tau_max / (s0 * Ef * tf)), np.sqrt(tau_max / ((sf - s0) * Ef * tf))
    low, high = 0.0, min(L, np.pi / 2 / l2)
    for _ in range(200):                         # length of the softening zone at the maximum load
        a = (low + high) / 2
        if np.tanh(l1 * (L - a)) > l2 / l1 * np.tan(l2 * a):
            low = a
        else:
            high = a
    a = (low + high) / 2
    return tau_max * bf / l2 * sf / (sf - s0) * np.sin(l2 * a) / 1000
