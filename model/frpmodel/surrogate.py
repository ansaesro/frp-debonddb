"""Surrogate of the beam model.

Machine learning only replaces the slow part: the laminate strain at which the first strip between cracks lets go.
The moment is still computed from the equilibrium of the section.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .bond import friction_stress
from .study import RANGES, RUPTURE, WIDTH

CAP = 20.0                                   # per mille: beyond this strain the laminate is already broken
ES = 200e3
FIBRES = (np.arange(50) + 0.5) / 50


def target(t):
    return np.log(np.minimum(t.strain, CAP)).to_numpy()


def raw_features(t):
    """The 13 parameters as they are, in logarithms where the range was sampled so."""
    return pd.DataFrame({k: np.log(t[k]) if log else t[k] for k, (_, _, log) in RANGES.items()})


def mechanical_features(t):
    """The same information in ten dimensionless groups, the ones that appear in the equations."""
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
        "d_h": t.d_h,
        "rho_c": t.rho_c,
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


def candidates(seed=0):
    """The algorithms that are compared, from the simplest to the most flexible."""
    return {
        "linear (power law)": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "quadratic polynomial": lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2), RidgeCV(np.logspace(-4, 2, 13))),
        "random forest": lambda: RandomForestRegressor(300, max_features=0.6, random_state=seed, n_jobs=-1),
        "gradient boosting": lambda: HistGradientBoostingRegressor(max_iter=2000, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed),
        "Gaussian process": lambda: GaussianProcess(seed=seed),
        "neural network": lambda: make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(128, 128, 64), alpha=1e-4, learning_rate_init=2e-3, max_iter=800, early_stopping=True, n_iter_no_change=40, random_state=seed)),
    }


def _forces(t):
    t = t[[k for k in RANGES if k in t]].astype(float)
    d, h, b = (t.d_h * t.h).to_numpy(), t.h.to_numpy(), WIDTH
    As = t.rho.to_numpy() / 100 * b * d
    return dict(b=b, h=h, d=d, dc=h - d, As=As, Asc=t.rho_c.to_numpy() * As, fy=t.fy.to_numpy(), fc=t.fc.to_numpy(), EA=1000 * t.K.to_numpy() * t.bf_b.to_numpy() * b)


def _equilibrium(v, laminate, concrete):
    """Depth of the neutral axis by bisection. laminate and concrete give the two strains for a trial depth."""
    low, high = 1e-3 * v["h"], 0.95 * v["d"]
    for _ in range(50):
        x = (low + high) / 2
        ef, ec = laminate(x), concrete(x)
        es, e2 = ef * (v["d"] - x) / (v["h"] - x), ef * (x - v["dc"]) / (v["h"] - x)
        r = np.minimum(ec[:, None] * FIBRES / 0.002, 1)
        s = v["fc"][:, None] * (2 * r - r**2)
        Fs, F2 = v["As"] * np.minimum(v["fy"], ES * es), v["Asc"] * np.clip(ES * e2, -v["fy"], v["fy"])
        excess = s.mean(1) * v["b"] * x + F2 > Fs + v["EA"] * ef
        high, low = np.where(excess, x, high), np.where(excess, low, x)
    z = x * (1 - (s * FIBRES).mean(1) / s.mean(1))
    return ef, (Fs * (v["d"] - z) + v["EA"] * ef * (v["h"] - z) + F2 * (z - v["dc"])) / 1e6


def moment(t, strain):
    """Moment (kN m) of each cracked section when the laminate has the given strain (per mille)."""
    v, e = _forces(t), np.asarray(strain, float) / 1000
    return _equilibrium(v, lambda x: e, lambda x: e * x / (v["h"] - x))[1]


def crushing_strain(t):
    """Laminate strain (per mille) when the top of the section reaches 3.5 per mille."""
    v = _forces(t)
    return 1000 * _equilibrium(v, lambda x: 0.0035 * (v["h"] - x) / x, lambda x: np.full_like(v["h"], 0.0035))[0]


def plain_moment(t):
    """Moment capacity (kN m) of the same beams without laminate."""
    v = _forces(t)
    v["EA"] = 0 * v["EA"]
    return _equilibrium(v, lambda x: 0.0035 * (v["h"] - x) / x, lambda x: np.full_like(v["h"], 0.0035))[1]


def failure(t, strain):
    """Failure of the beams once the debonding strain is known: moment, laminate strain and mode."""
    strain, crush = np.asarray(strain, float), crushing_strain(t)
    e = np.minimum(np.minimum(strain, crush), RUPTURE)
    mode = np.where(strain <= e, "debonding", np.where(crush <= e, "concrete crushing", "laminate rupture"))
    return pd.DataFrame(dict(M=moment(t, e), strain=e, mode=mode))


class Network:
    """The trained neural network, stored as plain numbers: it only needs numpy to predict."""

    def __init__(self, weights):
        self.w = weights

    @classmethod
    def from_pipeline(cls, pipeline):
        scaler, net = pipeline[0], pipeline[-1]
        return cls(dict(features=[str(c) for c in scaler.feature_names_in_], mean=scaler.mean_, scale=scaler.scale_,
                        layers=[(w, b) for w, b in zip(net.coefs_, net.intercepts_)]))

    @classmethod
    def load(cls, path):
        import json
        d = json.loads(open(path, encoding="utf8").read())
        return cls(dict(features=d["features"], mean=np.array(d["mean"]), scale=np.array(d["scale"]),
                        layers=[(np.array(q["weights"]), np.array(q["bias"])) for q in d["layers"]]))

    def save(self, path, **info):
        import json
        short = lambda a: [float(f"{x:.7g}") for x in a] if np.ndim(a) == 1 else [short(r) for r in a]
        d = dict(**info, features=self.w["features"], mean=short(self.w["mean"]), scale=short(self.w["scale"]),
                 layers=[dict(weights=short(w), bias=short(b)) for w, b in self.w["layers"]])
        with open(path, "w", encoding="utf8", newline="\n") as f:
            json.dump(d, f, separators=(",", ":"))
            f.write("\n")

    def strain(self, t):
        """Laminate strain (per mille) at debonding for a table with the parameters of the study."""
        x = (mechanical_features(t)[self.w["features"]].to_numpy(float) - self.w["mean"]) / self.w["scale"]
        for i, (w, b) in enumerate(self.w["layers"]):
            x = x @ w + b
            if i < len(self.w["layers"]) - 1:
                x = np.maximum(x, 0)
        return np.exp(x[:, 0])
