"""Step 3. Train and compare the algorithms with the simulations, and keep the best one.

    python model/train.py        # about 6 min with two cores

Writes results/algorithms.csv, results/learning_curve.csv, results/surrogate.csv and results/networks.json. The test beams
come from another sequence and are only used to measure the error.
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
from frpmodel.study import RUPTURE, failure
from frpmodel.surrogate import Network, NeuralNetwork, Surrogate, candidates, crushing_targets, mechanical_features, raw_features, targets

warnings.filterwarnings("ignore")
RESULTS, SEED = HERE / "results", 0


def error(exact, predicted):
    """Median and 95th percentile of the error, in %."""
    e = 100 * np.abs(np.asarray(predicted) / np.asarray(exact) - 1)
    return dict(median=np.median(e), p95=np.percentile(e, 95))


def simple_rules(train, test):
    """What can be said without machine learning: one strain for every beam and the formula of ACI 440.2R-17."""
    d = train[failure(train)["mode"] == "debonding"]
    aci = 1000 * np.minimum(0.41 * np.sqrt(test.fc / (1000 * test.K)), 0.9 * RUPTURE / 1000)
    return {"same strain for all": np.full(len(test), np.exp(np.log(d.strain).mean())), "ACI 440.2R-17": aci}


def show(row):
    print("  ".join(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}" for k, v in row.items()), flush=True)


def main():
    t = pd.read_csv(RESULTS / "simulations.csv")
    train, test = (t[t.set == s].reset_index(drop=True) for s in ("train", "test"))
    exact = failure(test)
    k = (exact["mode"] == "debonding").to_numpy()                      # the strain is examined in the beams that debond
    y = np.log(train.strain).to_numpy()

    rows = [dict(inputs="none", algorithm=n, **error(test.strain[k], s[k])) for n, s in simple_rules(train, test).items()]
    for inputs, features in (("14 parameters", raw_features), ("13 groups", mechanical_features)):
        for name, make in candidates(SEED).items():
            start = time.time()
            m = make().fit(features(train), y)
            rows.append(dict(inputs=inputs, algorithm=name, **error(test.strain[k], np.exp(np.ravel(m.predict(features(test))))[k])))
            show({**rows[-1], "seconds": time.time() - start})
    pd.DataFrame(rows).to_csv(RESULTS / "algorithms.csv", index=False, float_format="%.4g")

    curve = []
    for name in ("gradient boosting", "Gaussian process", "neural network"):
        for n in 2 ** np.arange(8, int(np.log2(len(train))) + 1):
            if name == "Gaussian process" and n > 8192:
                continue
            m = candidates(SEED)[name]().fit(mechanical_features(train[:n]), y[:n])
            curve.append(dict(algorithm=name, simulations=int(n), **error(test.strain[k], np.exp(np.ravel(m.predict(mechanical_features(test))))[k])))
            show(curve[-1])
    pd.DataFrame(curve).to_csv(RESULTS / "learning_curve.csv", index=False, float_format="%.4g")

    c = train[train.strain_crushing.notna()]
    strain, section = targets(train)
    learn = lambda t, y: Network.from_regressor(NeuralNetwork(SEED).fit(mechanical_features(t), y))
    Surrogate(dict(strain=learn(train, strain), section=learn(train, section), crushing=learn(c, crushing_targets(c)))).save(
        RESULTS / "networks.json", description="Three neural networks, each the mean of three, that repeat the beam model of frpmodel/whole_beam.py. How to use them: model/README.md",
        activation="relu in the hidden layers, linear at the end", trained_with=f"{len(train)} simulations of results/simulations.csv, {len(c)} of them for the third network")
    s = Surrogate.load(RESULTS / "networks.json")
    learnt = s.failure(test)
    rows = [dict(beams="debond first", tests=int(k.sum()), quantity="strain at debonding", **error(test.strain[k], s.strain(test)[k])),
            dict(beams="debond first", tests=int(k.sum()), quantity="moment at failure", **error(exact.M[k], learnt.M[k])),
            dict(beams="crush first", tests=int((exact["mode"] == "concrete crushing").sum()), quantity="moment at failure", **error(*(q.M[exact["mode"] == "concrete crushing"] for q in (exact, learnt)))),
            dict(beams="all", tests=len(test), quantity="moment at failure", **error(exact.M, learnt.M))]
    table = pd.DataFrame(rows).assign(same_mode=[100 * (exact["mode"] == learnt["mode"])[q].mean() for q in (k, k, exact["mode"] == "concrete crushing", exact.M > 0)])
    table.to_csv(RESULTS / "surrogate.csv", index=False, float_format="%.4g")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
