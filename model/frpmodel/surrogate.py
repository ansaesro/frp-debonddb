"""Surrogate of the beam model.

Three neural networks replace the slow calculation:
- strain: laminate strain when it comes off;
- section: how much the moment differs then from the one of a plane section with that strain, and strain of the concrete;
- crushing: laminate strain and moment when the concrete crushes, for the beams in which it does so before.

Each one is the mean of three equal networks that start from different weights, because together they miss less than one alone.
"""
import json

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .beam import hardening_modulus
from .bond import friction_stress
from .study import LARGEST, RANGES, RUPTURE, WIDTH

ES, CRUSHING = 200e3, 3.5                    # steel modulus, MPa, and strain of the concrete at crushing, per mille


def raw_features(t):
    """The 14 parameters as they are, in logarithms where the range was sampled so."""
    return pd.DataFrame({k: np.log(t[k]) if log else t[k] for k, (_, _, log) in RANGES.items()})


def mechanical_features(t):
    """The same information in the 13 quantities that appear in the equations. All are dimensionless but the last two."""
    d = t.d_h * t.h
    K, a = 1000 * t.K, t.a_d * d
    sr = np.minimum(t.spacing, a / 2)
    return pd.DataFrame({
        "uniform": t.uniform,
        "bond_strain": np.log(np.sqrt(2 * t.Gf / K)),                       # strain that the bond energy can hold
        "friction_strain": np.log(friction_stress(t.fc) * sr / K),          # strain that friction holds in one strip
        "gradient": np.log(sr / a),                                         # moment lost from one crack to the next
        "short_strip": np.log(sr * t.tau / np.sqrt(2 * t.Gf * K)),          # length of the strip / length that works
        "steel_ratio": np.log(t.rho / 100 * t.fy / t.fc),                   # mechanical ratio of the tension steel
        "yield_strain": np.log(t.fy / ES),
        "laminate_steel": np.log(K * t.bf_b / (t.rho / 100 * d * ES)),      # stiffness of the laminate / of the steel
        "bar_bond": np.log(10 * np.sqrt(t.fc) * sr / (t.phi * t.fy)),       # stress that the bond gives to a bar in one strip / yield
        "d_h": t.d_h,
        "rho_c": t.rho_c,
        "spacing": np.log(sr),                                              # the bond law of the bars has fixed slips, in mm
        "concrete": np.log(t.fc),
    })


class GaussianProcess:
    """Gaussian process. Its scales are fitted with a part of the data and then all the data are used."""

    def __init__(self, subset=1000, most=8192, seed=0):
        self.subset, self.most, self.seed = subset, most, seed

    def fit(self, X, y):
        X, y = np.asarray(X, float)[: self.most], np.asarray(y, float)[: self.most]
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        i = np.random.default_rng(self.seed).choice(len(Z), min(self.subset, len(Z)), replace=False)
        kernel = ConstantKernel(1.0) * Matern(np.full(Z.shape[1], 3.0), (0.1, 1e3), nu=2.5) + WhiteKernel(1e-3, (1e-8, 1e-1))
        first = GaussianProcessRegressor(kernel, normalize_y=True, random_state=self.seed).fit(Z[i], y[i])
        self.gp = GaussianProcessRegressor(first.kernel_, optimizer=None, normalize_y=True).fit(Z, y)
        return self

    def predict(self, X):
        Z = self.scaler.transform(np.asarray(X, float))
        return np.concatenate([self.gp.predict(z) for z in np.array_split(Z, max(len(Z) // 2000, 1))])


class NeuralNetwork:
    """Mean of several networks with three hidden layers. The outputs are scaled too, so that all of them count the same.

    alpha was chosen with 1,024 of the beams to learn from, not with the test beams.
    """

    def __init__(self, seed=0, members=3):
        self.members = [TransformedTargetRegressor(make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(128, 128, 64), alpha=1e-2, learning_rate_init=2e-3, max_iter=800, early_stopping=True, n_iter_no_change=40, random_state=seed + k)),
            transformer=StandardScaler()) for k in range(members)]

    def fit(self, X, y):
        for m in self.members:
            m.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)


def candidates(seed=0):
    """The algorithms that are compared, from the simplest to the most flexible."""
    return {
        "linear (power law)": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "quadratic polynomial": lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2), RidgeCV(np.logspace(-4, 2, 13))),
        "random forest": lambda: RandomForestRegressor(300, max_features=0.6, random_state=seed, n_jobs=-1),
        "gradient boosting": lambda: HistGradientBoostingRegressor(max_iter=2000, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed),
        "Gaussian process": lambda: GaussianProcess(seed=seed),
        "neural network": lambda: NeuralNetwork(seed),
    }


def _forces(t):
    t = t[[k for k in RANGES if k in t]].astype(float)
    d, h, b = (t.d_h * t.h).to_numpy(), t.h.to_numpy(), WIDTH
    As, fy = t.rho.to_numpy() / 100 * b * d, t.fy.to_numpy()
    return dict(b=b, h=h, d=d, dc=h - d, As=As, Asc=t.rho_c.to_numpy() * As, fy=fy, H=hardening_modulus(fy, ES), fc=t.fc.to_numpy(), EA=1000 * t.K.to_numpy() * t.bf_b.to_numpy() * b)


def _equilibrium(v, laminate, concrete):
    """Plane section. Depth of the neutral axis by bisection; laminate and concrete give the two strains for a trial depth."""
    low, high = 1e-3 * v["h"], 0.95 * v["d"]
    for _ in range(50):
        x = (low + high) / 2
        ef, ec = laminate(x), concrete(x)
        es, e2 = ef * (v["d"] - x) / (v["h"] - x), ef * (x - v["dc"]) / (v["h"] - x)
        r = ec / 0.002                                                      # parabola-rectangle: mean stress and depth of the force
        area = np.where(r < 1, r - r**2 / 3, 1 - 1 / (3 * np.maximum(r, 1)))
        z = x * np.where(r < 1, (4 - np.minimum(r, 1)) / (12 - 4 * np.minimum(r, 1)), (6 * r**2 - 4 * r + 1) / np.maximum(12 * r**2 - 4 * r, 1))
        Fs = v["As"] * np.minimum(ES * es, v["fy"] + v["H"] * np.maximum(es - v["fy"] / ES, 0))
        F2 = v["Asc"] * np.clip(ES * e2, -v["fy"], v["fy"])
        excess = v["fc"] * area * v["b"] * x + F2 > Fs + v["EA"] * ef
        high, low = np.where(excess, x, high), np.where(excess, low, x)
    return ef, (Fs * (v["d"] - z) + v["EA"] * ef * (v["h"] - z) + F2 * (z - v["dc"])) / 1e6


def moment(t, strain):
    """Moment (kN m) of each cracked section when the laminate has the given strain (per mille), if it stays plane."""
    v, e = _forces(t), np.asarray(strain, float) / 1000
    return _equilibrium(v, lambda x: e, lambda x: e * x / (v["h"] - x))[1]


def crushing_strain(t):
    """Laminate strain (per mille) when the top of the plane section reaches 3.5 per mille."""
    v = _forces(t)
    return 1000 * _equilibrium(v, lambda x: 0.0035 * (v["h"] - x) / x, lambda x: np.full_like(v["h"], 0.0035))[0]


def plain_moment(t):
    """Moment capacity (kN m) of the same beams without laminate."""
    v = _forces(t)
    v["EA"] = 0 * v["EA"]
    return _equilibrium(v, lambda x: 0.0035 * (v["h"] - x) / x, lambda x: np.full_like(v["h"], 0.0035))[1]


def targets(t):
    """What the first two networks learn: logarithm of the laminate strain; moment / moment of the plane section, and logarithm of the concrete strain."""
    return np.log(t.strain).to_numpy()[:, None], np.column_stack([t.M / moment(t, t.strain), np.log(t.concrete)])


def crushing_targets(t):
    """What the third one learns: the laminate strain and the moment at crushing, both divided by those of the plane section."""
    return np.column_stack([np.log(t.strain_crushing / crushing_strain(t)), t.M_crushing / moment(t, t.strain_crushing)])


class Network:
    """A trained neural network, stored as plain numbers: it only needs numpy to predict."""

    def __init__(self, members):
        self.members = members

    @classmethod
    def from_regressor(cls, regressor):
        members = []
        for m in regressor.members:
            scaler, net, out = m.regressor_[0], m.regressor_[-1], m.transformer_
            members.append(dict(features=[str(c) for c in scaler.feature_names_in_], mean=scaler.mean_, scale=scaler.scale_, out_mean=out.mean_, out_scale=out.scale_,
                                layers=[(w, b) for w, b in zip(net.coefs_, net.intercepts_)]))
        return cls(members)

    @classmethod
    def from_list(cls, members):
        return cls([dict(features=d["features"], **{k: np.array(d[k]) for k in ("mean", "scale", "out_mean", "out_scale")},
                         layers=[(np.array(q["weights"]), np.array(q["bias"])) for q in d["layers"]]) for d in members])

    def to_list(self):
        short = lambda a: [float(f"{x:.5g}") for x in a] if np.ndim(a) == 1 else [short(r) for r in a]
        return [dict(features=m["features"], **{k: short(m[k]) for k in ("mean", "scale", "out_mean", "out_scale")},
                     layers=[dict(weights=short(w), bias=short(b)) for w, b in m["layers"]]) for m in self.members]

    def predict(self, t):
        """Outputs for a table with the parameters of the study, one column each."""
        table, total = mechanical_features(t), 0
        for m in self.members:
            x = (table[m["features"]].to_numpy(float) - m["mean"]) / m["scale"]
            for i, (w, b) in enumerate(m["layers"]):
                x = x @ w + b
                if i < len(m["layers"]) - 1:
                    x = np.maximum(x, 0)
            total = total + x * m["out_scale"] + m["out_mean"]
        return total / len(self.members)


class Surrogate:
    """The three networks together: failure of a beam in microseconds."""

    PARTS = ("strain", "section", "crushing")

    def __init__(self, networks):
        self.networks = networks

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf8") as f:
            d = json.load(f)
        return cls({k: Network.from_list(d[k]) for k in cls.PARTS})

    def save(self, path, **info):
        with open(path, "w", encoding="utf8", newline="\n") as f:
            json.dump(dict(**info, **{k: self.networks[k].to_list() for k in self.PARTS}), f, separators=(",", ":"))
            f.write("\n")

    def strain(self, t):
        """Laminate strain (per mille) when the laminate comes off."""
        return np.minimum(np.exp(self.networks["strain"].predict(t)[:, 0]), LARGEST)

    def failure(self, t, rupture=RUPTURE):
        """What happens first in every beam: moment (kN m, beam 200 mm wide), laminate strain (per mille) and mode."""
        strain, (ratio, concrete), (fraction, crushed) = self.strain(t), self.networks["section"].predict(t).T, self.networks["crushing"].predict(t).T
        crush = np.where(np.exp(concrete) > CRUSHING, np.minimum(np.exp(fraction) * crushing_strain(t), strain), np.inf)
        e = np.minimum(np.minimum(strain, crush), rupture)
        mode = np.where(crush <= e, "concrete crushing", np.where(strain <= e, "debonding", "laminate rupture"))
        return pd.DataFrame(dict(M=moment(t, e) * np.where(mode == "concrete crushing", crushed, ratio), strain=e, mode=mode), index=t.index)
