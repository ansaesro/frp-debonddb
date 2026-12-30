#!/usr/bin/env python3
"""Analysis of the reference joints: what controls the debonding load, how far the models can be trusted, what is missing.

    python scripts/analyse_joints.py      writes tables/joints_*.csv, figures/fig9 and fig10, and docs/data/results.js
"""
import json
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import build_database as bd
from common import OUT, ROOT
from models import chen_teng_2001, dai_2005, law_terms, lu_2005, maeda_1997, neubauer_rostasy_1997, zhang_2023
from subsets import INPUTS, load_joints, reference_joints

warnings.filterwarnings("ignore")
TAB, FIG = ROOT / "tables", ROOT / "figures"
J, ST = load_joints(OUT)
steps = []
R = reference_joints(J, steps).reset_index(drop=True)
A = [R[c].values.astype(float) for c in ("fc_cyl_MPa", "Ef_GPa", "tf_mm", "bf_mm", "bc_mm", "Lb_mm")]
fc, Ef, tf, bf, bc, L = A
P, y, g, sid = R.P_u_kN.values, np.log(R.P_u_kN.values), R.cluster.values, R.study_id.values
Le = np.sqrt(Ef * 1e3 * tf / np.sqrt(fc))
Z = law_terms(*A)
ct = np.log(chen_teng_2001(*A)[0])
F = {}  # what the page needs
rnd = lambda v, n=3: [None if not np.isfinite(x) else round(float(x), n) for x in v]


def save(df, name, **k):
    df.to_csv(TAB / f"joints_{name}.csv", index=k.pop("index", False), **k)


# ------------------------------------------------------------------ evidence base
def evidence():
    F["steps"] = steps
    c = J[J.is_canonical]
    B = pd.read_csv(OUT / "beams.csv", low_memory=False)
    B["year"] = pd.to_numeric(B.study_id.map(ST.year), errors="coerce")
    yj, yb = c.year.dropna().astype(int).value_counts(), B[B.is_canonical].year.dropna().astype(int).value_counts()
    ys = range(min(yj.index.min(), yb.index.min()), max(yj.index.max(), yb.index.max()) + 1)
    t = pd.DataFrame(dict(year=ys, joints=[int(yj.get(i, 0)) for i in ys], beams=[int(yb.get(i, 0)) for i in ys]))
    save(t, "tests_per_year")
    F["years"] = t.values.tolist()
    F["n"] = dict(records=len(J) + len(B), joints=len(J), beams=len(B), joints_u=int(J.is_canonical.sum()), beams_u=int(B.is_canonical.sum()), ref=len(R), ref_studies=int(R.study_id.nunique()), ref_groups=int(R.cluster.nunique()),
                  studies=int((ST.index != "unreferenced_liu25").sum()), studies_doi=int((ST.doi != "").sum()), sources=int(J.source_id.nunique() + B.source_id.nunique()), no_year=int(c.year.isna().sum() + B[B.is_canonical].year.isna().sum()),
                  open_joints=int((J.licence == "CC-BY-4.0").sum()), open_beams=int((B.licence == "CC-BY-4.0").sum()))
    # what is reported for the unique joints
    rep = [("Concrete strength", "fc_reported_MPa"), ("FRP modulus", "Ef_GPa"), ("FRP tensile strength", "ffu_MPa"), ("Failure mode", "failure_class"), ("Adhesive modulus", "Ea_GPa"), ("Adhesive strength", "fa_MPa"),
           ("Surface preparation", "surface_prep"), ("Peak bond stress", "tau_max_MPa"), ("Fracture energy", "Gf_N_mm"), ("Test set-up", "test_setup")]
    q = pd.DataFrame([(n, round(100 * (c[k].notna() & (c[k] != "not stated")).mean(), 1)) for n, k in rep], columns=["item", "percent"]).sort_values("percent", ascending=False)
    save(q, "reporting")
    F["reporting"] = q.values.tolist()
    # thinly covered regions
    K = Ef * tf
    gaps = [("FRP stiffness of 200 kN/mm or more", K >= 200), ("Bond length over 300 mm", L > 300), ("Stiff and long: over 100 kN/mm and 300 mm", (K >= 100) & (L > 300)), ("Concrete of 60 MPa or more", fc >= 60), ("Concrete under 20 MPa", fc < 20),
            ("FRP covering over 70% of the block width", bf / bc > .7), ("Glass fibre", R.fibre.eq("glass").values), ("Basalt fibre", R.fibre.eq("basalt").values), ("Aramid fibre", R.fibre.eq("aramid").values)]
    q = pd.DataFrame([(n, int(m.sum()), round(100 * m.mean(), 1), int(R.study_id[m].nunique())) for n, m in gaps], columns=["region", "joints", "percent", "studies"])
    save(q, "gaps")
    F["gaps"] = q.values.tolist()
    e = c[c.exposure != "none"].groupby("exposure").agg(n=("record_id", "size"), studies=("study_id", "nunique")).sort_values("n", ascending=False).reset_index()
    save(e, "exposures")
    F["exposures"] = e.values.tolist()


# ------------------------------------------------------------------ overlap of the compilations
def overlap():
    d = pd.read_csv(OUT / "duplicates.csv")
    d = d[d.level == "joint"]
    m = J.set_index("record_id")
    s = m.source_id
    pairs = d[(d.record_a.map(s) == "AKL23") & (d.record_b.map(s) == "HUA20")]
    hua = set(pairs.record_b)
    liu = d[(d.record_b.map(s) == "LIU25")]
    # agreement of the two compilations for the same test (same study in both, means apart)
    q = pairs[(pairs.record_a.map(m.study_id) == pairs.record_b.map(m.study_id))]
    a, b = m.loc[q.record_a], m.loc[q.record_b]
    ok = lambda x, z, t: np.abs(x.values - z.values) <= t * np.maximum(x.values, z.values)
    rows = [("Block width", ok(a.bc_mm, b.bc_mm, .02)), ("Load", np.abs(a.P_reported_kN.values - b.P_reported_kN.values) <= .011), ("FRP width", ok(a.bf_mm, b.bf_mm, .02)), ("Bond length", ok(a.Lb_mm, b.Lb_mm, .02)),
            ("FRP stiffness", ok(a.Ef_GPa * a.tf_mm, b.Ef_GPa * b.tf_mm, .06)), ("Concrete strength", ok(a.fc_reported_MPa, b.fc_reported_MPa, .06))]
    t = pd.DataFrame([(n, round(100 * v.mean(), 1), len(v)) for n, v in rows], columns=["variable", "percent_equal", "pairs"])
    save(t, "agreement")
    # chance: the loads of LIU25 displaced by a few hundredths of kN
    for f in (bd.build_hua20, bd.build_liu25, bd.build_akl23):
        f()
    X, Y = [r for r in bd.JOINTS if r["source_id"] == "LIU25"], [r for r in bd.JOINTS if r["source_id"] == "AKL23"]
    n0 = len(bd.pair_up(X, Y, 5, 0., .0051, bd.liu_rule))
    dec = [len(bd.pair_up(X, Y, 5, 0., .0051, bd.liu_rule, shift=k)) for k in (-.13, -.11, -.09, -.07, -.05, -.03, .03, .05, .07, .09, .11, .13)]
    u = J[J.is_canonical]
    F["overlap"] = dict(hua=len(hua), hua_n=int((s == "HUA20").sum()), liu=int(liu.record_b.nunique()), liu_n=int((s == "LIU25").sum()), liu_exact=n0, decoy_mean=round(float(np.mean(dec)), 1), decoy_max=int(max(dec)), agreement=t.values.tolist(),
                        groups=int(J.duplicate_group.nunique()), only_nc=int((u.licence != "CC-BY-4.0").sum()), akl_n=int((s == "AKL23").sum()), akl_u=int(((J.source_id == "AKL23") & J.is_canonical).sum()))
    assert len(hua) == 852 and n0 == 123


# ------------------------------------------------------------------ what controls the load
TH = dict(fc=.25, K=.5, bf=1., w=1., l=1., x=0., t=0.)
LAW = "y~" + "+".join(TH)


def controls():
    d = pd.DataFrame(Z, columns=list(TH)).assign(y=y, g=g)
    m = smf.mixedlm(LAW, d, groups=d.g).fit(reml=True)
    ci = m.conf_int()
    t = pd.DataFrame([dict(term=k, theory=TH[k], estimate=m.params[k], low=ci.loc[k, 0], high=ci.loc[k, 1]) for k in TH]).round(3)
    save(t, "exponents")
    F["law"] = dict(b0=round(float(m.params.Intercept), 4), **{k: round(float(m.params[k]), 4) for k in TH}, tau=round(float(np.sqrt(m.cov_re.iloc[0, 0])), 4), sigma=round(float(np.sqrt(m.scale)), 4))
    F["exponents"] = t.values.tolist()
    # the same exponents in subsets
    sub = [("All reference joints", np.ones(len(y), bool)), ("Under 1 mm, mostly sheets", tf < 1), ("1 mm or more, mostly plates", tf >= 1), ("Carbon only", R.fibre.eq("carbon").values), ("Concrete under 35 MPa", fc < 35),
           ("Concrete of 35 MPa or more", fc >= 35), ("Single-lap tests only", R.test_setup.eq("single-lap shear").values), ("Compilation without the Auckland tests", sid != "auckland2023")]
    rows = []
    for n, k in sub:
        q = smf.mixedlm(LAW if 0 < d.t[k].sum() < k.sum() else LAW.removesuffix("+t"), d[k], groups=d.g[k]).fit(reml=True)
        c = q.conf_int()
        rows.append(dict(subset=n, n=int(k.sum()), K=q.params.K, K_low=c.loc["K", 0], K_high=c.loc["K", 1], fc=q.params.fc, fc_low=c.loc["fc", 0], fc_high=c.loc["fc", 1]))
    s = pd.DataFrame(rows).round(3)
    save(s, "exponents_subsets")
    F["exp_subsets"] = s.values.tolist()
    # versions of the law, from the terms of Chen and Teng alone to the one adopted (x: growth beyond Le, t: level of laminates of 1 mm or more)
    rows = []
    for n, f in (("Terms of Chen and Teng", "y~fc+K+bf+w+l"), ("and another level from 1 mm", "y~fc+K+bf+w+l+t"), ("and growth beyond Le", "y~fc+K+bf+w+l+x"), ("and both (adopted)", LAW), ("and another stiffness exponent from 1 mm", LAW + "+K:t")):
        q = smf.mixedlm(f, d, groups=d.g).fit(reml=False)
        c, k = q.conf_int(), len(q.params)
        rows.append([n, k, q.llf, 2 * k - 2 * q.llf] + [v for p in ("K", "x", "t", "K:t") for v in ((q.params[p], c.loc[p, 0], c.loc[p, 1]) if p in q.params else (np.nan,) * 3)])
    t = pd.DataFrame(rows, columns=["law", "parameters", "log_likelihood", "AIC"] + [f"{a}{b}" for a in ("K", "x", "t", "K_change") for b in ("", "_low", "_high")]).round(3)
    save(t, "law_versions")
    # groups that tested both, with everything but the thickness level taken into account
    r = y - Z[:, :6] @ m.params[["fc", "K", "bf", "w", "l", "x"]].values
    q = pd.DataFrame(dict(g=g, thick=tf >= 1, r=r)).groupby(["g", "thick"]).r.agg(["mean", "size"]).unstack()
    q = q[(q["size"] >= 3).all(axis=1)]
    main = R.groupby("cluster").short.agg(lambda s: s.value_counts().index[0] + (" and others" if s.nunique() > 1 else ""))
    b = pd.DataFrame(dict(group=main[q.index], under_1_mm=q["size", False].astype(int), from_1_mm=q["size", True].astype(int), load_ratio=np.exp(q["mean", True] - q["mean", False]).round(3))).sort_values("load_ratio").rename_axis("cluster").reset_index()
    save(b, "sheets_and_plates")
    F["plate"] = dict(level=round(float(np.exp(m.params.t)), 3), lo=round(float(np.exp(ci.loc["t", 0])), 3), hi=round(float(np.exp(ci.loc["t", 1])), 3), groups=b.drop(columns="cluster").values.tolist(), n=int((tf >= 1).sum()), n_groups=int(R.cluster[tf >= 1].nunique()))
    # series inside one study in which only one variable changes
    V = dict(fc=fc, K=Ef * tf, bf=bf, L=L)
    other = dict(fc=np.round(fc, 1), K=np.round(Ef * tf, 1), bf=bf, L=L, bc=bc)
    S = []
    for v, x in V.items():
        key = pd.Series(list(zip(sid, R.surface_prep.fillna(""), R.fibre.fillna(""), *(other[o] for o in other if o != v))))
        for _, i in key.groupby(key).groups.items():
            i = np.asarray(i)
            if v == "L":
                i = i[L[i] >= Le[i]]
            if len(i) < 2 or np.ptp(np.log(x[i])) < np.log(1.15):
                continue
            S.append((v, sid[i[0]], np.polyfit(np.log(x[i]), y[i], 1)[0], len(i), x[i].min(), x[i].max()))
    S = pd.DataFrame(S, columns=["variable", "study_id", "exponent", "tests", "from", "to"]).round(3)
    save(S, "one_variable_series")
    q = S.groupby("variable").exponent.quantile([.25, .5, .75]).unstack().round(2)
    F["series"] = {v: [[r.study_id, r.exponent, int(r.tests), round(r[4 + 1], 1), round(r[5 + 1], 1)] for r in S[S.variable == v].itertuples()] for v in V}
    F["growth"] = [int((S[S.variable == "L"].groupby("study_id").exponent.median() > 0).sum()), int(S[S.variable == "L"].study_id.nunique())]
    F["series_q"] = {v: q.loc[v].tolist() + [int((S.variable == v).sum()), int(S[S.variable == v].study_id.nunique())] for v in V}
    # bond length: load over the average of the long joints of the same study
    x = L / Le
    full = y - (ct - np.log(np.sin(np.pi / 2 * np.minimum(x, 1))))
    mu = pd.Series(np.where(x >= 1.2, full, np.nan)).groupby(g).transform("mean").values
    k = np.isfinite(mu)
    nb = np.exp(full - mu)
    bins = [.25, .4, .55, .7, .85, 1, 1.25, 1.5, 2, 3, 5, 20]
    t = pd.DataFrame(dict(b=pd.cut(x[k], bins), x=x[k], v=nb[k], s=sid[k])).groupby("b", observed=True).agg(x=("x", "median"), n=("v", "size"), studies=("s", "nunique"), median=("v", "median"), p25=("v", lambda s: s.quantile(.25)), p75=("v", lambda s: s.quantile(.75))).reset_index(drop=True).round(3)
    t["sine"] = np.sin(np.pi / 2 * np.minimum(t.x, 1)).round(3)
    save(t, "bond_length")
    F["length"] = dict(bins=t.values.tolist(), x=rnd(x[k]), v=rnd(nb[k]), id=R.record_id[k].tolist())


# ------------------------------------------------------------------ design models
MODELS = {"Chen & Teng 2001": lambda *a: chen_teng_2001(*a)[0], "Lu et al. 2005": lu_2005, "Neubauer & Rostásy 1997": neubauer_rostasy_1997, "Dai et al. 2005": dai_2005, "Maeda et al. 1997": maeda_1997, "Zhang et al. 2023": zhang_2023}


def variance(l):
    """Standard deviations of ln(measured/predicted): between groups of studies and inside them."""
    q = smf.mixedlm("l~1", pd.DataFrame(dict(l=l, g=g)), groups=g).fit(reml=True)
    return float(np.sqrt(q.cov_re.iloc[0, 0])), float(np.sqrt(q.scale))


def replicate_sd():
    k = [R.study_id, *(R[c] for c in INPUTS), R.surface_prep.fillna(""), R.fibre.fillna("")]
    v = pd.Series(y).groupby([x.values for x in k]).agg(["size", "var"])
    v = v[v["size"] > 1]
    return float(np.sqrt((v["var"] * (v["size"] - 1)).sum() / (v["size"] - 1).sum())), int(v["size"].sum()), len(v)


def models():
    law = F["law"]
    M = {n: f(*A) for n, f in MODELS.items()}
    M["Refitted law (this work)"] = np.exp(law["b0"] + Z @ np.array([law[k] for k in TH]))
    rows, by = [], {}
    for n, p in M.items():
        q = P / p
        l = np.log(q)
        b, w = variance(l)
        s = pd.Series(q).groupby(sid)
        rows.append(dict(model=n, mean=q.mean(), cov_percent=100 * q.std(ddof=1) / q.mean(), median=np.median(q), R2_one_factor=r2_score(P, p * np.exp(l.mean())), between_sd=b, within_sd=w, below_one_percent=100 * (q < 1).mean()))
        by[n] = {k: [round(v.mean(), 3), round(v.std(ddof=1), 3), len(v)] for k, v in s if len(v) >= 5}
    t = pd.DataFrame(rows).round(3)
    save(t, "models")
    F["models"] = t.values.tolist()
    F["by_study"] = by
    pd.DataFrame([(n, k, *v) for n, d in by.items() for k, v in d.items()], columns=["model", "study_id", "mean", "sd", "tests"]).to_csv(TAB / "joints_models_by_study.csv", index=False)
    rep, nrep, grep = replicate_sd()
    b, w = variance(y - ct)
    F["variance"] = dict(between=round(b, 3), within=round(w, 3), replicate=round(rep, 3), n_rep=nrep, g_rep=grep, share_between=round(100 * b * b / (b * b + w * w), 0), share_fit=round(100 * (w * w - rep * rep) / (b * b + w * w), 0), share_rep=round(100 * rep * rep / (b * b + w * w), 0))
    # equations meant to be exceeded by 95 % of the tests
    x = L / Le
    G = [("All", np.ones(len(P), bool)), ("Under 1 mm", tf < 1), ("1 mm or more", tf >= 1), ("Bond length over 300 mm", L > 300), ("Shorter than Le", x < 1), ("Le or longer", x >= 1)]
    d = []
    for n, p in (("Chen & Teng 2001, 0.315", chen_teng_2001(*A, alpha=.315)[0]), ("Zhang et al. 2023, 33.64", zhang_2023(*A, c=33.64))):
        bad = P < p
        d.append([n] + [round(100 * bad[m].mean(), 1) for _, m in G] + [int((pd.Series(bad).groupby(g).mean() > .05).sum())])
    t = pd.DataFrame(d, columns=["equation"] + [n for n, _ in G] + ["groups_over_5_percent"])
    save(t, "design_equations")
    F["design"] = dict(cols=[n for n, _ in G], n=[int(m.sum()) for _, m in G], rows=d, groups=int(R.cluster.nunique()))
    # joints against beams with the same materials
    B = pd.read_csv(OUT / "beams.csv", low_memory=False).set_index("record_id")
    e = pd.read_csv(TAB / "table8_beam_frp_strain.csv").set_index("record_id")
    z = B.loc[e.index]
    t_ = (z.Af_mm2 / z.bf_mm).where(z.Af_mm2.notna(), z.tf_mm)
    pj = chen_teng_2001(z.fc_cyl_MPa, z.Ef_GPa, t_, z.bf_mm, z.b_mm, np.full(len(z), 1e4))[0]
    q = e.eps_f / (pj * 1e3 / (z.bf_mm * t_ * z.Ef_GPa * 1e3))
    k = np.isfinite(q)
    F["beam_joint"] = dict(pts=[[i, e.failure_class[i], round(float(z.Ef_GPa[i] * t_[i]), 1), round(float(100 * e.eps_f[i]), 3), round(float(q[i]), 2)] for i in e.index[k]],
                           ic=[round(v, 2) for v in q[k & (e.failure_class == "IC")].quantile([.25, .5, .75])], pe=[round(v, 2) for v in q[k & (e.failure_class == "PE")].quantile([.25, .5, .75])],
                           n=[int((k & (e.failure_class == c)).sum()) for c in ("IC", "PE")], studies=int(z.study_id[k & (e.failure_class == "IC")].nunique()))
    q.rename("strain_over_joint_strain").round(3).to_csv(TAB / "joints_beam_strain_ratio.csv")


# ------------------------------------------------------------------ prediction on new laboratories
X = np.log(np.c_[bc, fc, Ef, tf, bf, L])


def folds(groups, n, k, rng):
    if groups is None:
        return rng.permutation(np.arange(n) % k)
    u, c = np.unique(groups, return_counts=True)
    o = rng.permutation(len(u))
    o = o[np.argsort(-c[o], kind="stable")]
    load, f = np.zeros(k), {}
    for i in o:
        j = rng.choice(np.flatnonzero(load == load.min()))
        f[u[i]] = j
        load[j] += c[i]
    return np.array([f[a] for a in groups])


def fit_predict(m, tr, te, s, small=False):
    if m == "Chen & Teng, one factor":
        return ct[te] + np.mean(y[tr] - ct[tr])
    if m == "Refitted law":
        d = pd.DataFrame(Z[tr], columns=list(TH)).assign(y=y[tr], g=g[tr])
        b = smf.mixedlm(LAW, d, groups=d.g).fit(reml=True).fe_params.values
        return b[0] + Z[te] @ b[1:]
    mod = {"Gradient boosting": GradientBoostingRegressor(n_estimators=200 if small else 400, learning_rate=.08 if small else .05, max_depth=4, subsample=.8, random_state=s), "Random forest": RandomForestRegressor(300, max_features=.6, n_jobs=-1, random_state=s),
           "Power law": make_pipeline(StandardScaler(), Ridge(1e-3))}[m]
    return mod.fit(X[tr], y[tr]).predict(X[te])


def prediction(reps=10):
    combo = R[["study_id", *INPUTS]].astype(str).agg("|".join, axis=1).values
    rows = []
    for lab, gr in (("Random split", None), ("Replicates together", combo), ("Whole studies held out", g)):
        for s in range(reps):
            f = folds(gr, len(y), 10, np.random.default_rng(s))
            for m in ("Gradient boosting", "Random forest", "Power law", "Refitted law", "Chen & Teng, one factor"):
                p = np.zeros(len(y))
                for j in range(10):
                    p[f == j] = fit_predict(m, f != j, f == j, s)
                rows.append((lab, m, s, r2_score(P, np.exp(p)), np.mean(np.abs(np.exp(p) - P) / P) * 100))
    t = pd.DataFrame(rows, columns=["validation", "model", "repeat", "R2", "MAPE"]).groupby(["validation", "model"], sort=False).agg(R2=("R2", "mean"), R2_sd=("R2", "std"), MAPE=("MAPE", "mean"), MAPE_sd=("MAPE", "std")).reset_index().round(3)
    save(t, "validation")
    F["cv"] = t.values.tolist()
    # error against the number of studies available for training
    rng, u, rows = np.random.default_rng(1), np.unique(g), []
    for r in range(80):
        o = rng.permutation(u)
        te = np.isin(g, o[-8:])
        for n in (3, 5, 8, 12, 17, 23, 30, 38, 46):
            tr = np.isin(g, o[:n])
            if tr.sum() >= 30:
                for m in ("Gradient boosting", "Power law", "Chen & Teng, one factor"):
                    rows.append((n, m, np.mean(np.abs(np.exp(fit_predict(m, tr, te, 0, True)) - P[te]) / P[te]) * 100, int(tr.sum())))
    t = pd.DataFrame(rows, columns=["groups", "model", "MAPE", "tests"])
    t = t.groupby(["model", "groups"]).agg(MAPE=("MAPE", "median"), p25=("MAPE", lambda s: s.quantile(.25)), p75=("MAPE", lambda s: s.quantile(.75)), tests=("tests", "median")).reset_index().round(1)
    save(t, "learning_curve")
    F["learning"] = t.values.tolist()
    # own tests used to correct the mechanical model
    lr, rng = y - ct, np.random.default_rng(0)
    b, w = variance(lr)
    big = [a for a in u if (g == a).sum() >= 12]
    rows = []
    for k in (0, 1, 2, 3, 5, 8):
        e = []
        for a in big:
            i, out = np.flatnonzero(g == a), g != a
            mu = pd.Series(lr[out]).groupby(g[out]).mean().mean()
            for _ in range(300):
                c = rng.choice(i, k, replace=False)
                te = np.setdiff1d(i, c)
                est = (k * np.mean(lr[c]) / w ** 2 + mu / b ** 2) / (k / w ** 2 + 1 / b ** 2) if k else mu
                e.append(np.mean(np.abs(np.exp(est - lr[te]) - 1)) * 100)
        rows.append((k, round(np.mean(e), 1), round(np.percentile(e, 90), 1)))
    t = pd.DataFrame(rows, columns=["own_tests", "mean_error_percent", "p90_error_percent"])
    save(t, "own_tests")
    F["own"] = dict(rows=t.values.tolist(), groups=len(big))


# ------------------------------------------------------------------ grooves, loading rate, temperature
def special():
    C = J[J.is_canonical & J.P_u_kN.notna()]
    G = C[(C.loading_type == "monotonic") & (C.exposure == "none")]
    K = ["study_id", "Ef_GPa", "tf_mm", "bf_mm", "bc_mm", "Lb_mm"]
    e = G[G.technique == "EBR"]
    rows = []
    for r in G[G.technique == "EBROG"].itertuples():
        m = e[(e[K] == [getattr(r, k) for k in K]).all(axis=1) & ((e.fc_cyl_MPa / r.fc_cyl_MPa - 1).abs() < .08)]
        if len(m):
            t = re.search(r"width of groove\s*=\s*(\d+)\s*mm\s*height of groove\s*=\s*(\d+)", r.notes, re.I) or re.search(r"groove width\s*=\s*(\d+)\s*mm,?\s*groove depth\s*=\s*(\d+)", r.notes, re.I)
            d = float(t[2]) if t else float(re.search(r"groove depth\s*=\s*(\d+)", r.notes, re.I)[1]) if re.search(r"groove depth\s*=\s*(\d+)", r.notes, re.I) else None
            rows.append((r.record_id, r.study_id, d, float(t[1]) if t else None, r.P_u_kN / m.P_u_kN.mean(), len(m), "FRP rupture" if r.failure_class in ("FRP rupture", "mixed") else "debonding"))
    t = pd.DataFrame(rows, columns=["record_id", "study_id", "groove_depth_mm", "groove_width_mm", "gain", "flat_joints", "failure"]).round(3)
    save(t, "grooves")
    q = t.groupby("groove_depth_mm").gain.agg(["size", "median"]).round(2)
    F["grooves"] = dict(pts=[[r.record_id, None if pd.isna(r.groove_depth_mm) else r.groove_depth_mm, r.gain, r.failure == "FRP rupture"] for r in t.itertuples()], med=round(float(t.gain.median()), 2), p25=round(float(t.gain.quantile(.25)), 2), p75=round(float(t.gain.quantile(.75)), 2),
                        depth=[[float(i), int(v["size"]), float(v["median"])] for i, v in q.iterrows()], studies=int(t.study_id.nunique()), ruptured=int((t.failure == "FRP rupture").sum()))
    # loading rate against the slowest test of the series
    H = C[C.study_id.isin(["yuan2020dyn", "salimian2019", "zhangzh2019"])].copy()
    H["rate"] = H.notes.str.extract(r"loading rate in source: ([\d.]+)")[0].astype(float)
    H["fcg"] = np.where(H.study_id == "salimian2019", np.where(H.fc_cyl_MPa < 35, 23., 48.), H.fc_cyl_MPa)
    H["lay"] = H.specimen.str.extract(r"^[A-Z]+?S?([CB]{1,2})-")[0].fillna("")
    H.loc[H.study_id == "yuan2020dyn", "lay"] = H.specimen.str.replace(r"^(QS|D)", "", regex=True).str.split("-").str[0]
    rows = []
    for (s, f, t_, b), q in H.groupby(["study_id", "fcg", "tf_mm", "lay"]):
        q = q.groupby("rate").P_u_kN.agg(["mean", "size"])
        for rt, v in q.iterrows():
            rows.append((s, f"{b} {t_:g} mm, {f:.0f} MPa".strip(), rt, rt / q.index.min(), v["mean"] / q["mean"].iloc[0], int(v["size"])))
    t = pd.DataFrame(rows, columns=["study_id", "series", "rate", "rate_ratio", "load_ratio", "tests"]).round(3)
    save(t, "loading_rate")
    F["rate"] = t.values.tolist()


def figures():
    INK, MUT, BLUE, ORANGE, GREEN = "#15171a", "#6b6f74", "#2a78d6", "#eb6834", "#1baf7a"
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e4e2", "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 10, "axes.titlelocation": "left", "savefig.dpi": 200, "svg.hashsalt": "frp-debonddb", "legend.frameon": False})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(wspace=.28))
    t = pd.DataFrame(F["cv"], columns=["v", "m", "R2", "sd", "mape", "msd"])
    for m, c in (("Gradient boosting", BLUE), ("Power law", ORANGE), ("Chen & Teng, one factor", MUT)):
        q = t[t.m == m]
        ax[0].plot(q.v, q.mape, marker="o", lw=2, color=c, label=m, ms=7, mec="white")
    ax[0].set_xticks(range(3), ["random\nsplit", "replicates\ntogether", "whole studies\nheld out"])
    ax[0].set(ylabel="mean absolute error (%)", ylim=(0, 32), title="Error on the reference joints")
    ax[0].legend(loc="lower right")
    q = pd.DataFrame(F["learning"], columns=["m", "n", "mape", "lo", "hi", "k"])
    for m, c in (("Gradient boosting", BLUE), ("Power law", ORANGE), ("Chen & Teng, one factor", MUT)):
        z = q[q.m == m]
        ax[1].plot(z.n, z.mape, marker="o", lw=2, color=c, ms=6, mec="white")
    ax[1].set(xlabel="groups of studies used for training", ylim=(0, 60), title="Error on eight unseen groups")
    fig.savefig(FIG / "fig9_new_laboratories.png", bbox_inches="tight")
    fig.savefig(FIG / "fig9_new_laboratories.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    fig, a = plt.subplots(figsize=(7.4, 3.2))
    lab = dict(fc="concrete strength", K="FRP stiffness", bf="FRP width", L="bond length beyond Le")
    rng = np.random.default_rng(0)
    ci = {r[0]: r for r in F["exponents"]}
    for i, (v, th, p) in enumerate((("fc", .25, "fc"), ("K", .5, "K"), ("bf", 1, "bf"), ("L", 0, "x"))):
        e = np.array([r[1] for r in F["series"][v]])
        a.scatter(np.clip(e, -.8, 1.8), i + rng.uniform(-.2, .2, len(e)), s=14, color=BLUE, alpha=.45, edgecolor="none")
        a.plot([th] * 2, [i - .33, i + .33], color=ORANGE, lw=2.6)
        a.plot(ci[p][3:5], [i, i], color=INK, lw=7, solid_capstyle="butt")
        a.text(ci[p][2], i - .37, f"{ci[p][2]:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK, bbox=dict(fc="white", ec="none", pad=.6, alpha=.85))
    a.set_yticks(range(4), [lab[k] for k in ("fc", "K", "bf", "L")])
    a.set(xlabel="exponent (blue: series inside one study; black: 95 % interval of the mixed-effects model; orange: Chen and Teng)", ylim=(3.6, -.75), title="How the load grows with each variable")
    fig.savefig(FIG / "fig10_exponents.png", bbox_inches="tight")
    fig.savefig(FIG / "fig10_exponents.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    evidence(); overlap(); controls(); models(); prediction(); special(); figures()
    F["ref_ids"] = R.record_id.tolist()
    (ROOT / "docs" / "data").mkdir(parents=True, exist_ok=True)
    txt = "window.FRES=" + json.dumps(F, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=lambda v: v.item()) + ";\n"
    (ROOT / "docs" / "data" / "results.js").write_text(txt, encoding="utf8")
    (TAB / "joints_key.json").write_text(json.dumps({k: F[k] for k in ("n", "steps", "overlap", "law", "exponents", "exp_subsets", "plate", "growth", "series_q", "variance", "design", "own", "cv", "models", "gaps")}, indent=1, ensure_ascii=False, default=lambda v: v.item()), encoding="utf8")
    print(f"results.js {len(txt.encode()) / 1e3:.0f} kB; {len(R)} reference joints of {R.study_id.nunique()} studies")
