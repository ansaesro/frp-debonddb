"""The surrogate against real beams."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .beam import crack_spacing
from .bond import fracture_energy, lu_law
from .calibration import K_SPACING
from .database import ROOT, beam_from_row, rupture_strain
from .study import RANGES, WIDTH
from .surrogate import crushing_strain, mechanical_features, moment


def parameters(v):
    """Parameters of the study for a beam: general bond law and crack spacing as measured."""
    q, load = lu_law(v["fcm"], v["bf"], v["b"]), v.get("load", "point")
    return dict(uniform=float(not isinstance(load, str) or load == "uniform"), a_d=v["a"] / v["d"], h=v["h"], d_h=v["d"] / v["h"],
                rho=100 * v["As"] / v["b"] / v["d"], rho_c=v["Asc"] / v["As"], fy=v["fy"], fc=v["fcm"], K=v["Ef"] * v["tf"] / 1000,
                bf_b=v["bf"] / v["b"], spacing=min(max(K_SPACING * crack_spacing(v), 25), v["a"] / 2), Gf=fracture_energy(q), tau=q[0])


def outside(p):
    """Parameters of a beam that are outside the ranges of the study."""
    return [k for k, (low, high, _) in RANGES.items() if not low <= p[k] <= high]


def predict_table(network, beams, rupture):
    """Moment (kN m), strain (per mille) and mode given by the network for a list of beams."""
    p = pd.DataFrame([parameters(v) for v in beams])
    crush, debond = crushing_strain(p), network.strain(p)
    e = np.minimum(np.minimum(debond, crush), 1000 * np.asarray(rupture))
    out = pd.DataFrame(dict(M_network=moment(p, e) * np.array([v["b"] for v in beams]) / WIDTH, strain_network=e,
                            mode_network=np.where(debond <= e, "debonding", np.where(crush <= e, "concrete crushing", "laminate rupture"))))
    out["outside"] = [", ".join(outside(r)) for r in p.to_dict("records")]
    return out


def database_beams(t):
    return [beam_from_row(r) for r in t.itertuples()], [rupture_strain(r) for r in t.itertuples()]


def new_laboratory(t):
    """Typical error of several ways of predicting the laminate strain, always in laboratories that were left out.

    Every method gets one factor, fitted with the other laboratories. The load is then computed from the strain with the
    same section analysis. The last two methods learn from the tests of the other laboratories. The interval of the
    strain error comes from repeating the calculation with laboratories drawn at random (bootstrap).
    """
    beams, rupture = database_beams(t)
    p = pd.DataFrame([parameters(v) for v in beams])
    lab = t.study_id.map(pd.read_csv(ROOT / "data/processed/studies.csv", keep_default_na=False).set_index("study_id").cluster).to_numpy()
    limit = np.minimum(crushing_strain(p), 1000 * np.asarray(rupture))
    width = np.array([v["b"] for v in beams]) / WIDTH
    x, test = mechanical_features(p).to_numpy(), t.strain_test.to_numpy()
    base = {
        "same strain for all": np.ones(len(t)),
        "ACI 440.2R-17": 1000 * np.minimum(0.41 * np.sqrt(t.fc_cyl_MPa / (1000 * t.K)), 0.9 * np.asarray(rupture)).to_numpy(),
        "form of Teng et al. (2003)": (np.sqrt((2 - t.bf_b) / (1 + t.bf_b)) * np.sqrt(np.sqrt(t.fc_cyl_MPa) / t.K)).to_numpy(),
        "fib Bulletin 90 method": t.strain_fib.to_numpy(),
        "model of the study": t.strain_study.to_numpy(),
        "neural network": t.strain_network.to_numpy(),
    }
    learn = {
        "neural network corrected with tests": (t.strain_network.to_numpy(), lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 4, 11)))),
        "learning only from the tests": (np.ones(len(t)), lambda: RandomForestRegressor(400, min_samples_leaf=3, max_features=0.5, random_state=0)),
    }
    rng, labs = np.random.default_rng(0), np.unique(lab)
    draws = [np.concatenate([np.flatnonzero(lab == q) for q in rng.choice(labs, len(labs))]) for _ in range(2000)]
    rows = []
    for name in [*base, *learn]:
        strain = np.zeros(len(t))
        for q in np.unique(lab):
            k = lab != q
            if name in base:
                b = base[name]
                strain[~k] = b[~k] * np.exp(pd.Series(np.log(test[k] / b[k])).groupby(lab[k]).mean().mean())
            else:
                b, make = learn[name]
                strain[~k] = b[~k] * np.exp(make().fit(x[k], np.log(test[k] / b[k])).predict(x[~k]))
        e, m = np.abs(strain / test - 1), np.abs(moment(p, np.minimum(strain, limit)) * width / t.M_u_kNm.to_numpy() - 1)
        low, high = np.percentile([np.median(e[i]) for i in draws], [2.5, 97.5])
        rows.append(dict(method=name, strain_error=100 * np.median(e), strain_low=100 * low, strain_high=100 * high, load_error=100 * np.median(m),
                         load_p95=100 * np.percentile(m, 95), load_within_20=100 * (m < 0.2).mean()))
    return pd.DataFrame(rows)
