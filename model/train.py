"""Step 3. Train and compare the algorithms with the simulations, and keep the best one.

    python model/train.py        # about 6 min with two cores

Writes results/algorithms.csv, results/learning_curve.csv and results/network.json. The test beams come from another
sequence and are only used to measure the error.
"""
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from frpmodel.study import RUPTURE, failure_mode
from frpmodel.surrogate import Network, candidates, failure, mechanical_features, raw_features, target

warnings.filterwarnings("ignore")
RESULTS, SEED = HERE / "results", 0


def errors(test, strain):
    """Errors in the strain (beams that debond) and in the moment (all beams), in %."""
    debonds = failure_mode(test) == "debonding"
    e = 100 * np.abs(np.asarray(strain) / test.strain.to_numpy() - 1)[debonds]
    exact, learnt = failure(test, test.strain), failure(test, strain)
    m = 100 * np.abs(learnt.M / exact.M - 1)
    return dict(strain_median=np.median(e), strain_p95=np.percentile(e, 95), moment_median=np.median(m), moment_p95=np.percentile(m, 95),
                moment_max=m.max(), same_mode=100 * (exact["mode"] == learnt["mode"]).mean())


def simple_rules(train, test):
    """What can be said without machine learning: one strain for every beam and the formula of ACI 440.2R-17."""
    d = train[failure_mode(train) == "debonding"]
    constant = np.exp(np.log(d.strain).mean())
    aci = lambda t: 1000 * np.minimum(0.41 * np.sqrt(t.fc / (1000 * t.K)), 0.9 * RUPTURE / 1000)
    return {"same strain for all": np.full(len(test), constant), "ACI 440.2R-17": aci(test)}


def show(row):
    print("  ".join(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}" for k, v in row.items()), flush=True)


def main():
    t = pd.read_csv(RESULTS / "simulations.csv")
    train, test = (t[t.set == s].reset_index(drop=True) for s in ("train", "test"))
    rows = [dict(inputs="none", algorithm=n, **errors(test, s)) for n, s in simple_rules(train, test).items()]
    for inputs, features in (("13 parameters", raw_features), ("10 groups", mechanical_features)):
        for name, make in candidates(SEED).items():
            start = time.time()
            m = make().fit(features(train), target(train))
            rows.append(dict(inputs=inputs, algorithm=name, **errors(test, np.exp(m.predict(features(test))))))
            show({**rows[-1], "seconds": time.time() - start})
            if (inputs, name) == ("10 groups", "neural network"):
                best = m
    pd.DataFrame(rows).to_csv(RESULTS / "algorithms.csv", index=False, float_format="%.4g")

    net = Network.from_pipeline(best)
    net.save(RESULTS / "network.json", description="Neural network that gives ln(laminate strain at debonding, per mille) from ten dimensionless groups",
             activation="relu in the hidden layers, linear at the end", trained_with=f"{len(train)} simulations of results/simulations.csv")
    show(dict(saved="network.json", **errors(test, Network.load(RESULTS / "network.json").strain(test))))

    curve = []
    for name in ("gradient boosting", "Gaussian process", "neural network"):
        for n in 2 ** np.arange(8, 15):
            if name == "Gaussian process" and n > 8192:
                continue
            m = candidates(SEED)[name]().fit(mechanical_features(train[:n]), target(train[:n]))
            curve.append(dict(algorithm=name, simulations=int(n), **errors(test, np.exp(m.predict(mechanical_features(test))))))
            show(curve[-1])
    pd.DataFrame(curve).to_csv(RESULTS / "learning_curve.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    main()
