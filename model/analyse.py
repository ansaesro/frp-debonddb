"""Step 4. What governs debonding and how the model and the network compare with real beams.

    python model/analyse.py      # about 2 min

Writes results/sensitivity.csv, results/effects.csv, results/beams.csv, results/other_beams.csv, results/validation.csv,
results/new_laboratory.csv and results/key_results.json.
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
from frpmodel.database import amade_beams, load_distribution_beams
from frpmodel.real_beams import database_beams, new_laboratory, predict_table
from frpmodel.study import RANGES, from_unit, sample, simulate
from frpmodel.surrogate import CAP, Network, crushing_strain, failure, plain_moment
from frpmodel.validation import database_table, other_beams, ratio

warnings.filterwarnings("ignore")
RESULTS = HERE / "results"


def outputs(net, t):
    """ln(strain at debonding) and gain in capacity over the beam without laminate, in %."""
    strain = net.strain(t)
    return np.log(np.minimum(strain, CAP)), 100 * (failure(t, strain).M / plain_moment(t) - 1)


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


def speed(net):
    """Time of one simulation and of one prediction. It depends on the computer, so it is only printed."""
    p, many = next(sample(16, 3).itertuples()), sample(65536, 5)
    start = time.perf_counter()
    for _ in range(10):
        simulate(p)
    middle = time.perf_counter()
    net.strain(many)
    print(f"one simulation: {100 * (middle - start):.0f} ms   one prediction of the network: {1e6 * (time.perf_counter() - middle) / len(many):.1f} microseconds")


def main():
    net, key = Network.load(RESULTS / "network.json"), {}
    s, evaluations = sensitivity(net)
    s.to_csv(RESULTS / "sensitivity.csv", index=False, float_format="%.4g")
    effects(net).to_csv(RESULTS / "effects.csv", index=False, float_format="%.5g")

    t = database_table()
    t = pd.concat([t, predict_table(net, *database_beams(t))], axis=1)
    columns = ["record_id", "study_id", "specimen", "confirmed", "a_d", "h_mm", "K", "bf_b", "fc_cyl_MPa", "rho", "M_u_kNm", "strain_test", "M_plain", "M_yield",
               "M_fib", "strain_fib", "mode_fib", "M_study", "strain_study", "mode_study", "M_network", "strain_network", "mode_network", "outside"]
    t[columns].to_csv(RESULTS / "beams.csv", index=False, float_format="%.5g")

    o = other_beams()
    v = {**amade_beams()[1], **load_distribution_beams()[1]}
    o = pd.concat([o, predict_table(net, [v[b] for b in o.beam], [0.017] * len(o))], axis=1)
    o.to_csv(RESULTS / "other_beams.csv", index=False, float_format="%.5g")

    rows = []
    for group, d in (("load confirmed", t[t.confirmed]), ("load confirmed, a/d >= 3", t[t.confirmed & (t.a_d >= 3)]), ("all", t),
                     ("all, a/d >= 3", t[t.a_d >= 3]), ("all, a/d < 3", t[t.a_d < 3])):
        for name, c in (("fib Bulletin 90 method", "M_fib"), ("model of the study", "M_study"), ("neural network", "M_network"), ("yield moment", "M_yield")):
            mean, cov = ratio(d.M_u_kNm, d[c])
            rows.append(dict(beams=group, tests=len(d), studies=d.study_id.nunique(), prediction=name, test_model=mean, cov=cov,
                             within_20=100 * (np.abs(d[c] / d.M_u_kNm - 1) < 0.2).mean()))
    pd.DataFrame(rows).to_csv(RESULTS / "validation.csv", index=False, float_format="%.4g")

    new_laboratory(t).to_csv(RESULTS / "new_laboratory.csv", index=False, float_format="%.3g")

    difference = 100 * np.abs(t.M_network / t.M_study - 1)
    key = dict(sensitivity_evaluations=evaluations, network_against_model_on_real_beams_percent=dict(median=round(difference.median(), 2), p95=round(np.percentile(difference, 95), 2)))
    (RESULTS / "key_results.json").write_text(json.dumps(key, indent=1) + "\n", encoding="utf8")
    print(json.dumps(key))
    speed(net)


if __name__ == "__main__":
    main()
