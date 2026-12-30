"""Comparison of the beam models with tests."""
import numpy as np
import pandas as pd

from .beam import crack_spacing, debonding, section, yield_moment
from .bond import lu_law
from .calibration import K_SPACING
from .database import amade_beams, beam_from_row, ic_beams, load_distribution_beams, matthys_beams, rupture_strain
from .shear import shear_check
from .whole_beam import WholeBeam

# fib: calculated crack spacing, with bond, friction and curvature (method assessed in Codina et al. 2023)
# strip: crack spacing as measured, with bond and friction, one strip between two cracks at a time
# whole: all the cracks at once, with slip of the bars and of the laminate. It is the model of the study
OPTIONS = dict(fib=dict(k_spacing=1.0, curvature=True), strip=dict(k_spacing=K_SPACING, curvature=False))


def predict(v, option="whole", ef_max=0.017):
    """Failure of a beam: debonding, concrete crushing or laminate rupture, whichever comes first."""
    if option == "whole":
        r = WholeBeam(v).run(ef_max)
        return dict(M=r["M"], strain=r["strain"], mode=r["mode"])
    o = OPTIONS[option]
    r = debonding(v, lu_law(v["fcm"], v["bf"], v["b"]), min(max(o["k_spacing"] * crack_spacing(v), 25), v["a"] / 2), curvature=o["curvature"], ef_max=ef_max)
    return dict(M=r["M"], strain=r["strain_max"], mode=r["mode"])


def _row(v, M_test, rupture, options):
    """Predictions for one beam, moments at yielding and without laminate, and laminate strain that corresponds to the test."""
    s = section(v, ef_max=rupture)
    hard = section(v, ef_max=0.025, crushing=False, hardening=True)
    row = dict(M_yield=yield_moment(v, s), M_plain=section({**v, "bf": 1e-6}, ef_max=0.06)["M"][-1], strain_section=1000 * np.interp(M_test, hard["M"], hard["ef"]), shear=shear_check(v, M_test))
    for o in options:
        row |= {f"{k}_{o}": x for k, x in predict(v, o, rupture).items()}
    return row


def database_table(options=("fib", "strip")):
    """Test and prediction for every IC beam of the database."""
    from joblib import Parallel, delayed
    t = ic_beams()
    rows = Parallel(-1 if "whole" in options else 1, batch_size=2)(delayed(_row)(beam_from_row(r), r.M_u_kNm, rupture_strain(r), options) for r in t.itertuples())
    t = pd.concat([t, pd.DataFrame(rows)], axis=1)
    t["a_d"], t["K"] = t.shear_span_mm / t.d_mm, t.Ef_GPa * t.tf_mm
    t["bf_b"], t["rho"] = np.minimum(t.bf_mm / t.b_mm, 1), 100 * t.As_mm2 / t.b_mm / t.d_mm
    return t


def other_beams(options=("fib", "strip", "whole")):
    """The same for the beams of AMADE, of Matthys (2000) and of Fu (2016)."""
    rows = []
    for lab, (table, beams) in dict(AMADE=amade_beams(), Matthys=matthys_beams(), Fu=load_distribution_beams()).items():
        for n, v in beams.items():
            M = table.M_kNm[n] if lab == "Fu" else table.P_kN[n] * v["a"] / (2000 if lab == "AMADE" else 1000)
            rows.append(dict(source=lab, beam=n, M_test=M, strain_test=table.strain_permille[n] if "strain_permille" in table else np.nan, **_row(v, M, 0.017, options)))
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
