"""What the tests say about two inputs of the beam model, without using any beam load: bond energy and crack spacing."""
import numpy as np
from scipy.stats import t as student

from .beam import crack_spacing
from .bond import fracture_energy, lu_law
from .database import amade_beams, load_distribution_beams, reference_joints
from .joint import joint_exact

K_SPACING = 0.55       # measured / calculated crack spacing: four beams of two laboratories, see spacing_factor()


def energy_factor():
    """Bond energy of the long joints divided by the energy of the general law of Lu et al. (2005).

    A long joint reaches 97 % of the load of an infinite one, so its load only depends on the energy:
    P = bf sqrt(2 Gf Ef tf). One value per laboratory, then the mean, its 95 % interval and the scatter.
    """
    j = reference_joints()
    laws = [lu_law(r.fc_cyl_MPa, r.bf_mm, r.bc_mm) for r in j.itertuples()]
    infinite = np.array([r.bf_mm * np.sqrt(2 * fracture_energy(q) * 1000 * r.Ef_GPa * r.tf_mm) / 1000 for r, q in zip(j.itertuples(), laws)])
    exact = np.array([joint_exact(1000 * r.Ef_GPa, r.tf_mm, r.bf_mm, r.Lb_mm, q) for r, q in zip(j.itertuples(), laws)])
    j["ln_k"] = 2 * np.log(j.P_u_kN / infinite)
    long = j[exact >= 0.97 * infinite]
    m = long.groupby("cluster").ln_k.mean()
    half = student.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m))
    p5, p95 = np.exp(m.quantile([0.05, 0.95]))
    return dict(mean=float(np.exp(m.mean())), low=float(np.exp(m.mean() - half)), high=float(np.exp(m.mean() + half)),
                percentile_5=float(p5), percentile_95=float(p95), joints=len(long), laboratories=len(m))


def spacing_factor():
    """Measured / calculated crack spacing. One value per laboratory, then the mean."""
    out = {}
    for lab, (table, beams) in dict(AMADE=amade_beams(), PolyU=load_distribution_beams()).items():
        t = table[table.spacing_mm.notna()]
        out[lab] = {n: float(t.spacing_mm[n] / crack_spacing(beams[n])) for n in t.index}
    return dict(factor=float(np.mean([np.mean(list(v.values())) for v in out.values()])), beams=out)
