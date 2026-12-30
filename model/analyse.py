"""Step 4. What governs debonding and how the model and the networks compare with real beams.

    python model/analyse.py      # about 4 min

Writes results/sensitivity.csv, results/effects.csv, results/beams.csv, results/other_beams.csv, results/validation.csv,
results/new_laboratory.csv, results/shear.csv and results/key_results.json.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc, sobol_indices

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from frpmodel.database import amade_beams, load_distribution_beams, matthys_beams
from frpmodel.real_beams import database_beams, new_laboratory, predict_table
from frpmodel.shear import shear_check
from frpmodel.study import RANGES, beam, failure, from_unit, sample, simulate
from frpmodel.surrogate import Surrogate, plain_moment
from frpmodel.validation import database_table, other_beams, ratio

warnings.filterwarnings("ignore")
RESULTS = HERE / "results"
MODELS = {"M_fib": "fib Bulletin 90 method", "M_strip": "strip between two cracks", "M_whole": "whole beam", "M_network": "neural network", "M_yield": "yield moment"}


def outputs(net, t):
    """ln(strain at debonding) and gain in capacity over the beam without laminate, in %."""
    return np.log(net.strain(t)), 100 * (net.failure(t).M.to_numpy() / plain_moment(t) - 1)


def sensitivity(net, n=8192):
    """Sobol indices: share of the variance of each result that comes from every parameter over the ranges of the study.

    Estimators of Saltelli et al. (2010) as programmed in scipy. The interval comes from drawing the samples again.
    """
    d = len(RANGES)
    u = qmc.Sobol(2 * d, rng=1, bits=64).random(n)
    A, B = u[:, :d], u[:, d:]
    run = lambda x: np.array(outputs(net, from_unit(x)))
    f = dict(f_A=run(A), f_B=run(B), f_AB=np.array([run(np.where(np.arange(d) == j, B, A)) for j in range(d)]))
    r = sobol_indices(func=f, n=n)
    draws = np.random.default_rng(0).integers(0, n, (400, n))
    low, high = np.percentile([sobol_indices(func={k: q[..., i] for k, q in f.items()}, n=n).total_order for i in draws], [2.5, 97.5], axis=0)
    rows = [dict(result=result, parameter=name, first=r.first_order[i, j], total=r.total_order[i, j], total_low=low[i, j], total_high=high[i, j])
            for i, result in enumerate(("strain", "gain")) for j, name in enumerate(RANGES)]
    return pd.DataFrame(rows), n * (d + 2)


def effects(net, points=21, beams=2000):
    """Mean result when one parameter goes through its range and the others keep the values of a sample of beams."""
    base, rows = sample(2048, 7)[:beams], []
    for name, (low, high, log) in RANGES.items():
        for v in ([0, 1] if name == "uniform" else np.geomspace(low, high, points) if log else np.linspace(low, high, points)):
            y, g = outputs(net, base.assign(**{name: v}))
            rows.append(dict(parameter=name, value=v, strain=np.exp(y.mean()), gain=np.median(g)))
    return pd.DataFrame(rows)


def shear_table(tests, simulations):
    """How many beams need stirrups to reach the load, and whether the model does worse in them."""
    text = {1: "concrete alone holds the shear", 2: "needs stirrups", 3: "cannot reach the load"}
    M = failure(simulations).M
    simulated = pd.Series([shear_check(beam(p), m) for p, m in zip(simulations.itertuples(), M)], index=simulations.index)
    rows = []
    for k, name in text.items():
        d = tests[tests.shear == k]
        mean, cov = ratio(d.M_u_kNm, d.M_whole) if len(d) else (np.nan, np.nan)
        rows.append(dict(shear=name, tests=len(d), test_model=mean, cov=cov, simulated_two_loads=100 * (simulated[simulations.uniform == 0] == k).mean(), simulated_uniform_load=100 * (simulated[simulations.uniform == 1] == k).mean()))
    return pd.DataFrame(rows)


def speed(net):
    """Time of one simulation and of one prediction. It depends on the computer, so it is only printed."""
    p, many = sample(16, 3), sample(65536, 5)
    start = time.perf_counter()
    for q in p.itertuples():
        simulate(q)
    middle = time.perf_counter()
    net.failure(many)
    print(f"one simulation: {1000 * (middle - start) / 16:.0f} ms   one prediction of the networks: {1e6 * (time.perf_counter() - middle) / len(many):.1f} microseconds")


def main():
    net = Surrogate.load(RESULTS / "networks.json")
    s, evaluations = sensitivity(net)
    s.to_csv(RESULTS / "sensitivity.csv", index=False, float_format="%.4g")
    effects(net).to_csv(RESULTS / "effects.csv", index=False, float_format="%.5g")

    t = database_table(("fib", "strip", "whole"))
    t = pd.concat([t, predict_table(net, *database_beams(t))], axis=1)
    columns = ["record_id", "study_id", "specimen", "confirmed", "a_d", "h_mm", "K", "bf_b", "fc_cyl_MPa", "rho", "M_u_kNm", "strain_section", "shear", "M_plain", "M_yield",
               *[f"{k}_{o}" for o in ("fib", "strip", "whole", "network") for k in ("M", "strain", "mode")], "outside"]
    t[columns].to_csv(RESULTS / "beams.csv", index=False, float_format="%.5g")

    o = other_beams()
    v = {**amade_beams()[1], **matthys_beams()[1], **load_distribution_beams()[1]}
    o = pd.concat([o, predict_table(net, [v[b] for b in o.beam], [0.017] * len(o))], axis=1)
    o.to_csv(RESULTS / "other_beams.csv", index=False, float_format="%.5g")

    rows = []
    for group, d in (("load confirmed", t[t.confirmed]), ("load confirmed, a/d >= 3", t[t.confirmed & (t.a_d >= 3)]), ("all", t),
                     ("all, a/d >= 3", t[t.a_d >= 3]), ("all, a/d < 3", t[t.a_d < 3])):
        for c, name in MODELS.items():
            mean, cov = ratio(d.M_u_kNm, d[c])
            rows.append(dict(beams=group, tests=len(d), studies=d.study_id.nunique(), prediction=name, test_model=mean, cov=cov,
                             within_20=100 * (np.abs(d[c] / d.M_u_kNm - 1) < 0.2).mean()))
    pd.DataFrame(rows).to_csv(RESULTS / "validation.csv", index=False, float_format="%.4g")

    new_laboratory(t).to_csv(RESULTS / "new_laboratory.csv", index=False, float_format="%.3g")
    shear_table(t, pd.read_csv(RESULTS / "simulations.csv")).to_csv(RESULTS / "shear.csv", index=False, float_format="%.3g")

    difference = 100 * np.abs(t.M_network / t.M_whole - 1)
    key = dict(sensitivity_evaluations=evaluations, network_against_model_on_real_beams_percent=dict(median=round(difference.median(), 2), p95=round(np.percentile(difference, 95), 2)))
    (RESULTS / "key_results.json").write_text(json.dumps(key, indent=1) + "\n", encoding="utf8")
    print(json.dumps(key))
    speed(net)


if __name__ == "__main__":
    main()
