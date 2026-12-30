"""Checks that the model gives the published values and that the saved results can be repeated.

    python -m pytest model/tests        # about 3 min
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
from frpmodel.database import amade_beams, beam_from_row, ic_beams, load_distribution_beams, matthys_beams, rupture_strain
from frpmodel.joint import joint, joint_exact
from frpmodel.real_beams import predict_table
from frpmodel.shear import largest_with_stirrups, shear_force, without_stirrups
from frpmodel.study import RANGES, SEED_TEST, SEED_TRAIN, beam, failure, sample, simulate, simulate_all
from frpmodel.surrogate import Surrogate, crushing_strain, mechanical_features, moment
from frpmodel.validation import database_table, predict, ratio
from frpmodel.whole_beam import WholeBeam

RESULTS = MODEL / "results"


@pytest.fixture(scope="module")
def simulations():
    t = pd.read_csv(RESULTS / "simulations.csv")
    return {s: t[t.set == s].reset_index(drop=True) for s in ("train", "test")}


@pytest.fixture(scope="module")
def networks():
    return Surrogate.load(RESULTS / "networks.json")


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


def test_comparison_with_the_database():
    """Repeats the 177 beams with the strip models, and 25 of them with the whole beam."""
    t, saved = database_table(), pd.read_csv(RESULTS / "beams.csv")
    assert list(t.record_id) == list(saved.record_id)
    for c in ("M_fib", "M_strip", "M_yield", "strain_strip", "strain_section"):
        np.testing.assert_allclose(t[c], saved[c], rtol=1e-3)
    v = pd.read_csv(RESULTS / "validation.csv").set_index(["beams", "prediction"])
    for c, name in (("M_strip", "strip between two cracks"), ("M_whole", "whole beam")):
        assert ratio(saved.M_u_kNm, saved[c]) == pytest.approx(tuple(v.loc[("all", name), ["test_model", "cov"]]), rel=1e-3)
    rows = np.random.default_rng(2).choice(len(t), 25, replace=False)
    again = np.array([predict(beam_from_row(r), "whole", rupture_strain(r))["M"] for r in ic_beams().iloc[rows].itertuples()])
    difference = np.abs(again / saved.M_whole.iloc[rows] - 1)
    assert np.median(difference) < 1e-3 and np.quantile(difference, 0.9) < 0.02 and difference.max() < 0.05


def test_other_beams(networks):
    saved = pd.read_csv(RESULTS / "other_beams.csv").set_index("beam")
    beams = {**amade_beams()[1], **matthys_beams()[1], **load_distribution_beams()[1]}
    assert list(beams) == list(saved.index)
    np.testing.assert_allclose([predict(v)["M"] for v in beams.values()], saved.M_whole, rtol=0.03)
    np.testing.assert_allclose(predict_table(networks, list(beams.values()), [0.017] * len(beams)).M_network, saved.M_network, rtol=1e-3)


@pytest.mark.parametrize("name, n, seed", [("train", 8192, SEED_TRAIN), ("test", 2048, SEED_TEST)])
def test_simulations_can_be_repeated(simulations, name, n, seed):
    """In another computer the last decimals can change the length of the steps, and with it the load a little."""
    params, saved = sample(n, seed), simulations[name]
    np.testing.assert_allclose(params[list(RANGES)], saved[list(RANGES)], rtol=1e-5)
    rows = np.random.default_rng(1).choice(n, 40, replace=False)
    difference = np.abs(failure(simulate_all(params.iloc[rows])).M.to_numpy() / failure(saved.iloc[rows]).M.to_numpy() - 1)
    assert np.median(difference) < 1e-4 and np.quantile(difference, 0.9) < 0.02 and difference.max() < 0.05


def test_thirteen_groups_are_enough():
    """Two beams with the same 13 groups come off at the same strain, and the moment goes with the square of the depth."""
    small = sample(64, 11).iloc[:6]
    big = small.assign(h=2 * small.h, a_d=small.a_d / 2, bf_b=2 * small.bf_b)
    np.testing.assert_allclose(mechanical_features(small), mechanical_features(big), atol=1e-12)
    for a, b in zip(small.itertuples(), big.itertuples()):
        x, y = simulate(a), simulate(b)
        assert x["strain"] == pytest.approx(y["strain"], rel=0.02)
        assert 4 * x["M"] == pytest.approx(y["M"], rel=0.02)


def test_section_of_the_surrogate():
    """The direct solution of the plane section agrees with the table of the strip model."""
    t = sample(64, 12)
    M, crush = moment(t, np.full(len(t), 8.0)), crushing_strain(t)
    for p, m, e in zip(t.itertuples(), M, crush):
        s = section(beam(p), n=2000, ef_max=0.06, crushing=False, hardening=True)
        assert np.interp(0.008, s["ef"], s["M"]) == pytest.approx(m, rel=2e-3)
        if e < 59:
            assert 1000 * np.interp(0.0035, s["ec"], s["ef"]) == pytest.approx(e, rel=0.01)


def test_networks(simulations, networks):
    """Error of the saved networks in the beams that they have not seen."""
    t = simulations["test"]
    exact, learnt = failure(t), networks.failure(t)
    saved = pd.read_csv(RESULTS / "surrogate.csv").iloc[-1]
    error = 100 * np.abs(learnt.M / exact.M - 1)
    assert np.median(error) == pytest.approx(saved["median"], abs=0.01)
    assert np.percentile(error, 95) == pytest.approx(saved.p95, abs=0.05)
    assert 100 * (exact["mode"] == learnt["mode"]).mean() == pytest.approx(saved.same_mode, abs=0.2)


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


def test_a_beam_with_one_crack_is_a_joint():
    """Without friction the laminate has to come off at the strain of a long joint, whose solution is exact."""
    v = dict(b=200, h=300, d=260, a=1500, As=100, nb=2, phi=8, Asc=0, dc=40, fy=400, Es=200e3, fcm=30, fctm=12, Ef=165e3, tf=1.2, bf=50)
    b = WholeBeam(v, spacing=750, friction=False)                # the concrete is so strong in tension that only one crack opens
    b.run(0.02, stop_at_crushing=False)
    assert b.N == 1 and b.sudden
    assert max(p[2] for p in b.path) == pytest.approx(1000 * np.sqrt(2 * fracture_energy(b.law) / (v["Ef"] * v["tf"])), rel=2e-3)


def test_sudden_debonding():
    """With a little more deflection than at the last point, the only equilibrium has much less load."""
    v = load_distribution_beams()[1]["LP8SP1000"]
    b = WholeBeam(v)
    r = b.run()
    assert b.sudden
    q, M, _ = b.solve(1.02 * b.path[-1][0], b.q, b.M)
    b.plastic, b.largest = b._plastic, b._largest
    assert M < 0.95 * r["M"] and b.loose().max() > 0.999


def test_shear():
    """By hand, for a section of 200 x 450 mm with 804 mm2 of steel and concrete of 40 MPa."""
    v = dict(b=200, d=410, a=1250, As=804.2, fcm=40.0)
    assert shear_force(v, 100) == pytest.approx(80, rel=1e-6)
    assert shear_force({**v, "load": "uniform"}, 100) == pytest.approx(160 * (1 - 410 / 1250), rel=2e-3)
    assert without_stirrups(v) == pytest.approx(0.18 * (1 + np.sqrt(200 / 410)) * (0.9807 * 40) ** (1 / 3) * 82, rel=1e-3)
    assert largest_with_stirrups(v) == pytest.approx(0.5 * 200 * 369 * 0.6 * 0.84 * 40 / 1000, rel=1e-6)


def test_abaqus_files(tmp_path):
    """The input files are read and solved in the elastic range: the forces balance and the stiffness is that of beam theory."""
    sys.path.insert(0, str(MODEL / "fem"))
    from abaqus_beam import write
    from check_input import check
    for name in ("EB", "LP2SP1000", "LP2SP1750", "LP8SP1000", "BF8"):
        r = check(write(name, folder=tmp_path))
        assert abs(r["balance"]) < 1e-6
        assert r["stiffness"] == pytest.approx(1, abs=0.04) and r["shape"] == pytest.approx(1, abs=0.01)


def test_finite_elements_before_cracking(tmp_path):
    """Pushed 0.3 mm, the beam of the explicit calculation is as stiff as the elastic solution, which is found in another way."""
    sys.path.insert(0, str(MODEL / "fem"))
    from abaqus_beam import write
    from check_input import elastic, model, read
    from explicit import Explicit
    path = write("EB", 15.0, folder=tmp_path)
    r = elastic(model(read(path)))
    out, _, _ = Explicit(path, 63.0).push(0.3, 0.06, damping=200.0, moments=60)
    assert (out[-10:, 2] / out[-10:, 1]).mean() == pytest.approx(2 * r["load"] / 1000 / r["midspan"], rel=0.03)
