"""Comparison of the beam model with tests."""
import numpy as np
import pandas as pd

from .beam import crack_spacing, debonding, section, yield_moment
from .bond import lu_law
from .calibration import K_SPACING
from .database import amade_beams, beam_from_row, ic_beams, load_distribution_beams, rupture_strain

# fib: calculated crack spacing, with bond, friction and curvature (method assessed in Codina et al. 2023)
# study: crack spacing as measured, with bond and friction. It is the version used in the parametric study
OPTIONS = dict(fib=dict(k_spacing=1.0, curvature=True), study=dict(k_spacing=K_SPACING, curvature=False))


def predict(v, option="study", ef_max=0.017, **kwargs):
    """Failure of a beam: debonding, concrete crushing or laminate rupture, whichever comes first."""
    o = OPTIONS[option]
    sr = min(max(o["k_spacing"] * crack_spacing(v), 25), v["a"] / 2)
    return debonding(v, lu_law(v["fcm"], v["bf"], v["b"]), sr, curvature=o["curvature"], ef_max=ef_max, **kwargs)


def database_table():
    """Test and prediction for every IC beam of the database, with the moments at yielding and without laminate."""
    t = ic_beams()
    rows = []
    for r in t.itertuples():
        v, rot = beam_from_row(r), rupture_strain(r)
        s = section(v, ef_max=rot)
        row = dict(M_yield=yield_moment(v, s), M_plain=section({**v, "bf": 1e-6}, ef_max=0.06)["M"][-1],
                   strain_test=1000 * np.interp(r.M_u_kNm, s["M"], s["ef"]))
        for o in OPTIONS:
            p = predict(v, o, rot)
            row |= {f"M_{o}": p["M"], f"strain_{o}": p["strain_max"], f"mode_{o}": p["mode"]}
        rows.append(row)
    t = pd.concat([t, pd.DataFrame(rows)], axis=1)
    t["a_d"], t["K"] = t.shear_span_mm / t.d_mm, t.Ef_GPa * t.tf_mm
    t["bf_b"], t["rho"] = np.minimum(t.bf_mm / t.b_mm, 1), 100 * t.As_mm2 / t.b_mm / t.d_mm
    return t


def other_beams():
    """The same for the beams of AMADE and of Fu (2016)."""
    rows = []
    for lab, (table, beams) in dict(AMADE=amade_beams(), PolyU=load_distribution_beams()).items():
        for n, v in beams.items():
            M = table.P_kN[n] / 2 * v["a"] / 1000 if lab == "AMADE" else table.M_kNm[n]
            row = dict(lab=lab, beam=n, M_test=M, strain_test=table.strain_permille[n], M_yield=yield_moment(v))
            for o in OPTIONS:
                p = predict(v, o)
                row |= {f"M_{o}": p["M"], f"strain_{o}": p["strain_max"]}
            rows.append(row)
    return pd.DataFrame(rows)


def ratio(test, model):
    """Mean and coefficient of variation (%) of test / model."""
    q = np.asarray(test, float) / np.asarray(model, float)
    return q.mean(), 100 * q.std() / q.mean()


def slope_within(t, column, option, min_change=1e-6):
    """Slope of ln(test/model) against ln(parameter) inside each study: 0 when the model responds as the tests do.

    Only studies that change the parameter count. The interval is a t interval with errors clustered by study.
    """
    from scipy.stats import t as student
    y, x = np.log(t.M_u_kNm / t[f"M_{option}"]), np.log(t[column])
    g = t.study_id
    y, x = y - y.groupby(g).transform("mean"), x - x.groupby(g).transform("mean")
    k = x.abs() > min_change
    y, x, g = y[k], x[k], g[k]
    b = (x * y).sum() / (x**2).sum()
    score = (x * (y - b * x)).groupby(g).sum()
    n = len(score)
    se = np.sqrt((score**2).sum() * n / (n - 1)) / (x**2).sum()
    half = student.ppf(0.975, n - 1) * se
    return dict(slope=b, low=b - half, high=b + half, tests=int(k.sum()), studies=n)
