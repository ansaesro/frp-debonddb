"""Checks that the model gives the published values and that the saved results can be repeated.

    python -m pytest model/tests        # about 2 min
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL))
from frpmodel.beam import crack_spacing, debonding, section, strip
from frpmodel.bond import fracture_energy, lu_law
from frpmodel.calibration import K_SPACING, energy_factor, spacing_factor
from frpmodel.database import amade_beams, load_distribution_beams, matthys_beams
from frpmodel.joint import joint, joint_exact
from frpmodel.real_beams import predict_table
from frpmodel.study import RANGES, SEED_TEST, SEED_TRAIN, failure_mode, sample, simulate, simulate_all
from frpmodel.surrogate import Network, crushing_strain, failure, mechanical_features, moment
from frpmodel.validation import database_table, other_beams, predict, ratio
from frpmodel.whole_beam import WholeBeam, predict_whole

RESULTS = MODEL / "results"


@pytest.fixture(scope="module")
def simulations():
    t = pd.read_csv(RESULTS / "simulations.csv")
    return {s: t[t.set == s].reset_index(drop=True) for s in ("train", "test")}


@pytest.fixture(scope="module")
def network():
    return Network.load(RESULTS / "network.json")


@pytest.mark.parametrize("length", [50, 100, 150, 260, 400])
def test_joint_against_exact_solution(length):
    law = lu_law(42.7, 50, 200)
    assert joint(170_000, 1.4, 50, length, law)["Pmax"] == pytest.approx(joint_exact(170_000, 1.4, 50, length, law), rel=1e-3)


def test_strip_against_energy_balance():
    v = amade_beams()[1]["EB"]
    law, K = lu_law(v["fcm"], v["bf"], 200), v["Ef"] * v["tf"]
    assert strip(v, 400, law, 0.004)[0] == pytest.approx(np.sqrt(0.004**2 + 2 * fracture_energy(law) / K), rel=2e-3)


@pytest.mark.parametrize("beam, spacing, load, bond, friction, curvature", [
    ("EBR-I-d10", 115.56, 45.6, 4.9, 3.5, 8.9), ("EBR-II-d10", 111.37, 51.6, 7.5, 2.0, 7.8), ("EBR-II-d8", 139.22, 48.4, 8.7, 2.6, 8.7)])
def test_published_values_of_the_fib_method(beam, spacing, load, bond, friction, curvature):
    """Codina et al. 2023 (10.3390/polym15030769), table 7, method MA1."""
    v = amade_beams()[1][beam]
    r = debonding(v, (0.53 * np.sqrt(v["fcm"] * v["fctm"]), 0.002, 0.21), spacing, curvature_at="more loaded crack")
    assert r["P"] == pytest.approx(load, rel=0.015)
    for name, value in (("bond", bond), ("friction", friction), ("curvature", curvature)):
        assert r[name] == pytest.approx(value, abs=0.5)
    assert crack_spacing(v) == pytest.approx(spacing, rel=0.02)


def test_loads_of_the_amade_beams():
    loads = [round(float(debonding(v)["P"]), 1) for v in amade_beams()[1].values()]
    assert loads == pytest.approx([47.6, 45.4, 47.4, 41.5], abs=0.1)


def test_calibration():
    saved = json.loads((RESULTS / "calibration.json").read_text(encoding="utf8"))
    assert spacing_factor()["factor"] == pytest.approx(K_SPACING, abs=0.005)
    assert energy_factor()["mean"] == pytest.approx(saved["energy_factor"]["mean"], rel=1e-4)


def test_comparison_with_the_database(network):
    """Repeats the 177 beams with the two versions of the model."""
    t = database_table()
    saved = pd.read_csv(RESULTS / "beams.csv")
    assert list(t.record_id) == list(saved.record_id)
    for c in ("M_fib", "M_study", "M_yield", "strain_study"):
        np.testing.assert_allclose(t[c], saved[c], rtol=1e-3)
    v = pd.read_csv(RESULTS / "validation.csv").set_index(["beams", "prediction"])
    assert ratio(t.M_u_kNm, t.M_study) == pytest.approx(tuple(v.loc[("all", "model of the study"), ["test_model", "cov"]]), rel=1e-3)


def test_other_beams(network):
    saved = pd.read_csv(RESULTS / "other_beams.csv")
    np.testing.assert_allclose(other_beams().M_study, saved.M_study, rtol=1e-3)
    beams = [*amade_beams()[1].values(), *load_distribution_beams()[1].values()]
    np.testing.assert_allclose(predict_table(network, beams, [0.017] * len(beams)).M_network, saved.M_network, rtol=1e-3)


@pytest.mark.parametrize("name, n, seed", [("train", 16384, SEED_TRAIN), ("test", 2048, SEED_TEST)])
def test_simulations_can_be_repeated(simulations, name, n, seed):
    params = sample(n, seed)
    saved = simulations[name]
    np.testing.assert_allclose(params[list(RANGES)], saved[list(RANGES)], rtol=1e-5)
    rows = np.random.default_rng(1).choice(n, 40, replace=False)
    again = simulate_all(params.iloc[rows], jobs=1)
    for c in ("strain", "M", "strain_crushing", "M_crushing", "M_yield"):
        np.testing.assert_allclose(again[c], saved[c].iloc[rows], rtol=1e-4)


def test_ten_groups_are_enough():
    """Two beams with the same ten groups come off at the same strain, whatever their size."""
    small = sample(64, 11).iloc[:6]
    big = small.assign(h=2 * small.h, spacing=2 * small.spacing, K=2 * small.K, Gf=2 * small.Gf)
    np.testing.assert_allclose(mechanical_features(small), mechanical_features(big), atol=1e-12)
    for a, b in zip(small.itertuples(), big.itertuples()):
        assert simulate(a)["strain"] == pytest.approx(simulate(b)["strain"], rel=0.01)


def test_section_of_the_surrogate(simulations):
    """The direct solution of the section agrees with the table used in the simulations."""
    t = simulations["test"]
    k = t.strain < 24.9
    np.testing.assert_allclose(moment(t, t.strain)[k], t.M[k], rtol=5e-3)
    k = t.strain_crushing < 24.9
    np.testing.assert_allclose(crushing_strain(t)[k], t.strain_crushing[k], rtol=0.04)


def test_network(simulations, network):
    """Error of the saved network in the beams that it has not seen."""
    t = simulations["test"]
    strain, debonds = network.strain(t), failure_mode(t) == "debonding"
    error = 100 * np.median(np.abs(strain / t.strain - 1)[debonds])
    saved = pd.read_csv(RESULTS / "algorithms.csv")
    saved = saved[(saved.inputs == "10 groups") & (saved.algorithm == "neural network")].iloc[0]
    assert error == pytest.approx(saved.strain_median, abs=0.01)
    load = 100 * np.median(np.abs(failure(t, strain).M / failure(t, t.strain).M - 1))
    assert load == pytest.approx(saved.moment_median, abs=0.01)


def test_prediction_is_the_model_of_the_study():
    v = amade_beams()[1]["EB"]
    assert predict(v)["M"] == pytest.approx(debonding(v, None, K_SPACING * crack_spacing(v), curvature=False)["M"])
    assert section(v)["M"][-1] > predict(v)["M"]


def test_equilibrium_of_the_whole_beam():
    """Forces and moments at every crack, computed apart from the solver."""
    for v in (amade_beams()[1]["EB"], load_distribution_beams()[1]["LP4SP1000"]):
        b = WholeBeam(v)
        b.run()
        assert b.imbalance() < 1e-5


def test_steps_and_mesh_of_the_whole_beam():
    v = amade_beams()[1]["EB"]
    M = WholeBeam(v).run()["M"]
    assert WholeBeam(v).run(steps=480)["M"] == pytest.approx(M, rel=0.01)
    assert WholeBeam(v, dx=3.0).run()["M"] == pytest.approx(M, rel=0.01)


def test_whole_beam_against_saved_results():
    saved = pd.read_csv(RESULTS / "whole_beam.csv").set_index("beam")
    beams = {**amade_beams()[1], **matthys_beams()[1], **load_distribution_beams()[1]}
    for name, v in beams.items():
        assert predict_whole(v)["M"] == pytest.approx(saved.M_whole[name], rel=5e-3)
