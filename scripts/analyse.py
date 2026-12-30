#!/usr/bin/env python3
"""Analysis of FRP-DebondDB: coverage, audit, design-model bias, cross-validation, environment and beams.

    python scripts/analyse.py          writes tables/*.csv, figures/*.png|svg and tables/key_results.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT, ROOT
from subsets import study_labels
from models import aci440_strain_limit, chen_teng_2001, frp_strain_at_moment

TAB, FIG = ROOT / "tables", ROOT / "figures"
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
INK, MUTED, GRID, BLUE, ORANGE, AQUA, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894", "#b9b9b9"
RAMP = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
_have = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": [f for f in ("Liberation Sans", "Arial", "DejaVu Sans") if f in _have], "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlecolor": INK, "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0, "svg.fonttype": "none", "svg.hashsalt": "frp-debonddb", "savefig.dpi": 200, "figure.facecolor": "white"})
KEY: dict = {}

J = pd.read_csv(OUT / "joints.csv", low_memory=False)
B = pd.read_csv(OUT / "beams.csv", low_memory=False)
S = pd.read_csv(OUT / "sources.csv", dtype=str, keep_default_na=False).set_index("source_id")
ST = pd.read_csv(OUT / "studies.csv", dtype=str, keep_default_na=False).set_index("study_id")
D = pd.read_csv(OUT / "duplicates.csv")
L = pd.read_csv(OUT / "load_basis_audit.csv")
for X in (J, B):
    X["flags"] = X["flags"].fillna("")
    X["cluster"] = X.study_id.map(ST.cluster)
    X["short"] = X.study_id.map(study_labels(ST))


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=.12)
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", pad_inches=.12, metadata={"Date": None})
    plt.close(fig)


def src_label(s):
    a = S.loc[s, "authors"].split(";")[0].split(",")[0].strip()
    a = a.rsplit(" ", 1)[0] if " " in a and a.split()[-1].isupper() else a
    return f"{a} {S.loc[s, 'year']}" + {"AKL23": "a", "AKL25": "b"}.get(s, "")  # two datasets of the same authors and year


# ------------------------------------------------------------------ 1 coverage
def coverage():
    rows = []
    for lev, X in (("joint", J), ("beam", B)):
        for s, g in X.groupby("source_id"):
            rows.append(dict(level=lev, source_id=s, source=src_label(s), doi=S.loc[s, "doi"], licence=S.loc[s, "licence"], records=len(g), canonical=int(g.is_canonical.sum()), duplicates=int((~g.is_canonical).sum()),
                             primary_studies=g.study_id.nunique()))
    t = pd.DataFrame(rows).sort_values(["level", "records"], ascending=[False, False])
    t.to_csv(TAB / "table1_coverage.csv", index=False)
    KEY.update(records=len(J) + len(B), joints=len(J), beams=len(B), joints_unique=int(J.is_canonical.sum()), beams_unique=int(B.is_canonical.sum()), sources=len(S), studies=int((ST.index != "unreferenced_liu25").sum()),
               studies_with_doi=int((ST.doi != "").sum()), records_with_doi=int(J.study_id.map(ST.doi).ne("").sum() + B.study_id.map(ST.doi).ne("").sum()),
               records_nc=int((J.licence == "CC-BY-NC-3.0").sum() + (B.licence == "CC-BY-NC-3.0").sum()), dup_pairs=len(D), dup_groups_joint=int(J.duplicate_group.nunique()), dup_groups_beam=int(B.duplicate_group.nunique()))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.6), gridspec_kw=dict(wspace=.42))
    for a, lev, ttl in ((ax[0], "joint", "Joint tests"), (ax[1], "beam", "Beam tests")):
        g = t[t.level == lev].iloc[::-1]
        a.barh(g.source, g.canonical, color=BLUE, height=.62, label="unique tests")
        a.barh(g.source, g.duplicates, left=g.canonical, color=GREY, height=.62, label="repeated tests", edgecolor="white", linewidth=1)
        for y, (n, m) in enumerate(zip(g.records, g.duplicates)):
            a.text(n + g.records.max() * .015, y, f"{n}", va="center", color=INK, fontsize=8.5)
        a.set_title(f"{ttl}: {g.records.sum():,} records, {g.canonical.sum():,} unique", pad=10)
        a.grid(axis="y", visible=False)
        a.set_xlabel("records")
        a.set_xlim(0, g.records.max() * 1.12)
        a.tick_params(axis="y", labelcolor=INK)
    ax[0].legend(loc="lower right")
    save(fig, "fig1_coverage")


# ------------------------------------------------------------------ 2 completeness
def completeness():
    VJ = {"fc": "fc_reported_MPa", "bc": "bc_mm", "Ef": "Ef_GPa", "tf": "tf_mm", "bf": "bf_mm", "Lb": "Lb_mm", "ffu": "ffu_MPa", "Ea": "Ea_GPa", "Pu per face": "P_u_kN", "τmax": "tau_max_MPa", "Gf": "Gf_N_mm", "failure mode": "failure_class"}
    VB = {"b": "b_mm", "h": "h_mm", "d": "d_mm", "span": "L_mm", "shear span": "shear_span_mm", "As": "As_mm2", "fy": "fy_MPa", "fc": "fc_reported_MPa", "Ef": "Ef_GPa", "tf": "tf_mm", "bf": "bf_mm", "Mu": "M_u_kNm", "failure mode": "failure_class"}
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.6), gridspec_kw=dict(wspace=.5))
    out = []
    for a, X, V, ttl in ((ax[0], J, VJ, "Joint tests"), (ax[1], B[~B.is_control], VB, "Beam tests (strengthened)")):
        order = X.source_id.value_counts().index
        M = np.array([[X[X.source_id == s][c].notna().mean() * 100 for c in V.values()] for s in order])
        im = a.imshow(M, cmap=RAMP, vmin=0, vmax=100, aspect="auto")
        a.set_xticks(range(len(V)), V.keys(), rotation=45, ha="left", rotation_mode="anchor")
        a.xaxis.tick_top()
        a.set_yticks(range(len(order)), [src_label(s) for s in order])
        a.tick_params(labelcolor=INK, labelsize=8.5)
        a.grid(False)
        a.set_xticks(np.arange(-.5, len(V)), minor=True)
        a.set_yticks(np.arange(-.5, len(order)), minor=True)
        a.grid(which="minor", color="white", linewidth=2)
        a.tick_params(which="minor", length=0)
        for s_ in a.spines.values():
            s_.set_visible(False)
        a.set_title(ttl, pad=46)
        for i, s in enumerate(order):
            out.append(dict(level="joint" if X is J else "beam", source_id=s, **{k: round(M[i, j], 1) for j, k in enumerate(V)}))
    cb = fig.colorbar(im, ax=ax, shrink=.7, pad=.02)
    cb.set_label("% of records with a value")
    cb.outline.set_visible(False)
    pd.DataFrame(out).to_csv(TAB / "table2_completeness.csv", index=False)
    save(fig, "fig2_completeness")


# ------------------------------------------------------------------ 3 parameter ranges
def ranges():
    c = J[J.is_canonical]
    V = [("fc_cyl_MPa", "Concrete strength fc (MPa)", np.arange(5, 81, 5)), ("Ef_GPa", "FRP modulus Ef (GPa)", np.arange(0, 441, 20)), ("tf_mm", "FRP thickness tf (mm)", np.arange(0, 3.21, .2)),
         ("bf_mm", "FRP width bf (mm)", np.arange(0, 161, 10)), ("Lb_mm", "Bond length Lb (mm)", np.arange(0, 601, 50)), ("P_u_kN", "Ultimate load per face Pu (kN)", np.arange(0, 66, 5))]
    fig, ax = plt.subplots(2, 3, figsize=(9.6, 4.9), gridspec_kw=dict(hspace=.55, wspace=.25))
    rows = []
    for a, (col, lab, bins) in zip(ax.flat, V):
        x = c[col].dropna()
        a.hist(x.clip(upper=bins[-1] - 1e-9), bins=bins, color=BLUE, rwidth=.88)
        a.axvline(x.median(), color=MUTED, lw=1.2, ls=(0, (5, 3)))
        a.set_title(lab, fontsize=9)
        a.grid(axis="x", visible=False)
        a.text(.98, .93, f"median {x.median():.3g}", transform=a.transAxes, ha="right", color=MUTED, fontsize=8.5)
        rows.append(dict(level="joint", variable=col, n=len(x), min=x.min(), p5=x.quantile(.05), median=x.median(), p95=x.quantile(.95), max=x.max()))
    ax[0, 0].set_ylabel("unique tests")
    ax[1, 0].set_ylabel("unique tests")
    save(fig, "fig3_parameter_ranges")
    cb = B[B.is_canonical & ~B.is_control]
    for col in ("fc_cyl_MPa", "b_mm", "h_mm", "L_mm", "shear_span_mm", "fy_MPa", "Ef_GPa", "tf_mm", "bf_mm", "M_u_kNm"):
        x = cb[col].dropna()
        rows.append(dict(level="beam", variable=col, n=len(x), min=x.min(), p5=x.quantile(.05), median=x.median(), p95=x.quantile(.95), max=x.max()))
    r = pd.DataFrame(rows).round(3)
    r.to_csv(TAB / "table3_parameter_ranges.csv", index=False)
    q = c[["fc_cyl_MPa", "tf_mm", "Ef_GPa"]].dropna()
    KEY.update(share_fc_gt_50=round((q.fc_cyl_MPa > 50).mean() * 100, 1), share_plates=round((c.tf_mm >= 1).mean() * 100, 1), share_low_modulus=round((c.Ef_GPa < 120).mean() * 100, 1))


# ------------------------------------------------------------------ 4 meaning of the printed load
def load_audit():
    z = L[L.source_table.str.startswith("ZHO18") & L.ratio_control.notna()].copy()
    z["table"] = z.source_table.str[-7:]
    col = {"total load": BLUE, "half of total load (shear force)": ORANGE, "quarter of total load": AQUA, "unresolved": GREY}
    nm = {"Table 1": "Table 1\nflexural failure", "Table 2": "Table 2\nIC debonding", "Table 3": "Table 3\nend debonding"}
    fig, a = plt.subplots(figsize=(8.6, 3.7))
    rng = np.random.default_rng(3)
    for y, t in enumerate(("Table 3", "Table 2", "Table 1")):
        g = z[(z.table == t) & (z.ratio_control < 2.5)]
        j = rng.uniform(-.27, .27, len(g))
        for b, c in col.items():
            k = (g.load_basis == b).values
            a.scatter(g.ratio_control[k], y + j[k], s=26 + 9 * g.n[k], color=c, edgecolor="white", linewidth=1.2, alpha=.92, zorder=3)
    for v, l in ((.25, "quarter"), (.5, "half of load"), (1., "total load")):
        a.axvline(v, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
        a.text(v, 2.86, l, ha="center", color=MUTED, fontsize=8.5)
    a.set_yticks(range(3), [nm[t] for t in ("Table 3", "Table 2", "Table 1")])
    a.tick_params(axis="y", labelcolor=INK)
    a.set_ylim(-.5, 2.8)
    a.set_xlim(0, 2.45)
    a.grid(axis="y", visible=False)
    a.set_xlabel("Control-beam moment if the printed load were the total load ÷ calculated moment capacity")
    h = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=7, markeredgecolor="white") for c in col.values()]
    a.legend(h, ["total load", "half (shear force)", "quarter", "unresolved"], loc="upper right", title="Meaning assigned", title_fontsize=8.5, bbox_to_anchor=(1, .99))
    save(fig, "fig4_load_meaning")
    q = L[L.source_table.str.startswith("ZHO18")]
    s = q.groupby(["source_table", "load_basis"]).agg(groups=("n", "size"), beams=("n", "sum")).reset_index()
    s.to_csv(TAB / "table4_load_meaning.csv", index=False)
    y = q[q.rule_control_beam.notna() & (q.rule_control_beam != "unresolved") & (q.rule_two_bounds != "unresolved")]
    i = q[q.independent.notna() & q.rule_control_beam.notna()]
    KEY.update(audit_groups=int(len(q)), rule_agree=int((y.rule_control_beam == y.rule_two_bounds).sum()), rule_total=int(len(y)), rule_control_vs_independent=f"{int((i.rule_control_beam == i.independent).sum())}/{len(i)}",
               t1_testable=int(((q.source_table == "ZHO18 Table 1") & (q.load_basis != "unresolved")).sum()), t1_half=int(((q.source_table == "ZHO18 Table 1") & (q.load_basis == "half of total load (shear force)")).sum()))
    b = B[(B.source_id == "ZHO18")]
    KEY["load_meaning"] = {t: b[b.source_table == t].load_basis.value_counts().to_dict() for t in ("Table 1", "Table 2", "Table 3")}


# ------------------------------------------------------------------ 5 design model
from subsets import reference_joints as _ref  # noqa: E402


def reference_joints():
    return _ref(J)


def design_model():
    c = reference_joints()
    c["P_ct"], _ = chen_teng_2001(c.fc_cyl_MPa, c.Ef_GPa, c.tf_mm, c.bf_mm, c.bc_mm, c.Lb_mm)
    c["ratio"] = c.P_u_kN / c.P_ct
    g = c.groupby("study_id").ratio
    c.loc[c.study_id == "unreferenced_liu25", "short"] = "No reference"
    t = pd.DataFrame(dict(study=c.groupby("study_id").short.first(), n=g.size(), mean=g.mean(), sd=g.std(), cov=g.std() / g.mean())).sort_values("mean")
    t.round(3).to_csv(TAB / "table5_chen_teng_by_study.csv")
    lr = np.log(c.ratio)
    k = c.cluster
    n, G = len(c), k.nunique()
    msb = sum(len(v) * (v.mean() - lr.mean()) ** 2 for _, v in lr.groupby(k)) / (G - 1)
    msw = sum(((v - v.mean()) ** 2).sum() for _, v in lr.groupby(k)) / (n - G)
    n0 = (n - (k.value_counts() ** 2).sum() / n) / (G - 1)
    icc = (msb - msw) / n0 / ((msb - msw) / n0 + msw)
    KEY.update(ct_n=n, ct_studies=int(c.study_id.nunique()), ct_mean=round(c.ratio.mean(), 3), ct_cov=round(c.ratio.std() / c.ratio.mean(), 3), ct_p5=round(c.ratio.quantile(.05), 2), ct_below_mean_fit=round((c.ratio < 1).mean() * 100, 1),
               ct_study_min=round(t[t.n >= 5]["mean"].min(), 2), ct_study_max=round(t[t.n >= 5]["mean"].max(), 2), ct_icc=round(icc, 2))
    fig, ax = plt.subplots(1, 2, figsize=(10, 9.6), gridspec_kw=dict(wspace=.42, width_ratios=[1, .95]))
    a = ax[0]
    a.scatter(c.P_ct, c.P_u_kN, s=16, color=BLUE, alpha=.45, edgecolor="white", linewidth=.4)
    a.plot([1, 250], [1, 250], color=MUTED, lw=1.4, ls=(0, (5, 3)))
    a.set(xscale="log", yscale="log", xlim=(1.8, 220), ylim=(1.3, 220), xlabel="Predicted by Chen & Teng 2001, mean fit (kN)", ylabel="Measured (kN)")
    for f in (a.xaxis, a.yaxis):
        f.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        f.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xticks([2, 5, 10, 20, 50, 100, 200])
    a.set_yticks([2, 5, 10, 20, 50, 100, 200])
    a.set_aspect("auto")
    a.text(60, 47, "measured = predicted", rotation=52, rotation_mode="anchor", color=MUTED, fontsize=8, ha="left", va="center")
    a.set_title(f"{n:,} reference joints: mean ratio {c.ratio.mean():.2f}, CoV {c.ratio.std() / c.ratio.mean():.0%}", pad=10)
    a = ax[1]
    u = t[t.n >= 5]
    y = np.arange(len(u))
    a.hlines(y, u["mean"] - u.sd, u["mean"] + u.sd, color="#9dc8f7", lw=2.4)
    a.scatter(u["mean"], y, s=34, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3)
    a.axvline(1, color=MUTED, lw=1.2, ls=(0, (5, 3)))
    a.set_yticks(y, [f"{s} ({m})" for s, m in zip(u.study, u.n)], fontsize=7.6)
    a.tick_params(axis="y", labelcolor=INK)
    a.set_xlabel("measured ÷ predicted, mean ± SD per study (tests)")
    a.set_title("The bias depends on the study", pad=10)
    a.grid(axis="y", visible=False)
    a.set_ylim(-.7, len(u) - .3)
    save(fig, "fig5_design_model")
    return c


# ------------------------------------------------------------------ 6 cross-validation
XJ = ["bc_mm", "fc_cyl_MPa", "Ef_GPa", "tf_mm", "bf_mm", "Lb_mm"]


def split(groups, n, k, rng):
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
    return np.array([f[g] for g in groups])


def model(name, seed):
    return {"Random forest": RandomForestRegressor(300, max_features=.6, n_jobs=-1, random_state=seed), "Gradient boosting": GradientBoostingRegressor(n_estimators=400, learning_rate=.05, max_depth=4, subsample=.8, random_state=seed),
            "Power law": make_pipeline(StandardScaler(), Ridge(1e-3))}[name]


def cross_validation(reps=10, k=10):
    H = J[J.source_id == "HUA20"].copy()
    H["combo"] = H[XJ].astype(str).agg("|".join, axis=1)
    # one record per test inside this set, whatever the source of the canonical record
    U = H[~(H.duplicate_group.notna() & H.duplicated("duplicate_group"))]
    SC = [("As published, random split", H, None), ("Duplicates removed, random split", U, None), ("Replicates kept together", U, U.combo.values), ("Whole studies held out", U, U.cluster.values)]
    rows = []
    for lab, d, g in SC:
        x, y = np.log(d[XJ].values), np.log(d.P_u_kN.values)
        ct = np.log(chen_teng_2001(d.fc_cyl_MPa, d.Ef_GPa, d.tf_mm, d.bf_mm, d.bc_mm, d.Lb_mm)[0])
        for s in range(reps):
            f = split(g, len(d), k, np.random.default_rng(s))
            for m in ("Random forest", "Gradient boosting", "Power law", "Chen & Teng 2001 (rescaled)"):
                p = np.zeros(len(d))
                for j in range(k):
                    tr, te = f != j, f == j
                    p[te] = ct[te] + np.mean(y[tr] - ct[tr]) if m.startswith("Chen") else model(m, s).fit(x[tr], y[tr]).predict(x[te])
                q, t = np.exp(p), d.P_u_kN.values
                rows.append(dict(scenario=lab, model=m, repeat=s, n=len(d), R2=r2_score(t, q), RMSE_kN=np.sqrt(np.mean((q - t) ** 2)), MAPE=np.mean(abs(q - t) / t) * 100, CoV=np.std(t / q) / np.mean(t / q)))
    r = pd.DataFrame(rows)
    t = r.groupby(["scenario", "model"], sort=False).agg(n=("n", "first"), R2=("R2", "mean"), R2_sd=("R2", "std"), RMSE_kN=("RMSE_kN", "mean"), MAPE=("MAPE", "mean"), CoV=("CoV", "mean")).reset_index()
    t.round(3).to_csv(TAB / "table6_cross_validation.csv", index=False)
    P = t.pivot(index="scenario", columns="model", values="R2").loc[[s[0] for s in SC]]
    KEY["cv"] = {m: {s: round(P.loc[s, m], 3) for s in P.index} for m in P.columns}
    out = []
    for s in range(reps):  # held-out tests with at least one variable outside the training range
        f = split(U.cluster.values, len(U), k, np.random.default_rng(s))
        v = U[XJ].values
        out.append(np.mean([((v[i] < v[f != f[i]].min(0)) | (v[i] > v[f != f[i]].max(0))).any() for i in range(len(U))]))
    ct0 = chen_teng_2001(U.fc_cyl_MPa, U.Ef_GPa, U.tf_mm, U.bf_mm, U.bc_mm, U.Lb_mm)[0]
    KEY.update(cv_out_of_range_percent=round(100 * np.mean(out), 1), ct_unfitted_R2=round(r2_score(U.P_u_kN, ct0), 3))
    KEY.update(hua20_unique_inputs=int(U.combo.nunique()), hua20_unique=len(U), hua20_clusters=int(U.cluster.nunique()))
    fig, a = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(4)
    ct = P["Chen & Teng 2001 (rescaled)"].iloc[-1]
    a.axhline(ct, color=MUTED, lw=1.4, ls=(0, (5, 3)))
    a.text(-.12, ct - .008, f"Chen & Teng 2001, one scale factor: {ct:.2f}", color=MUTED, fontsize=8.5, va="top")
    for m, c, dy in (("Random forest", ORANGE, -.016), ("Gradient boosting", BLUE, .014), ("Power law", AQUA, .014)):
        a.plot(x, P[m], color=c, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=m)
        a.text(3.08, P[m].iloc[-1] + (dy if m != "Power law" else -.014), f"{m} {P[m].iloc[-1]:.2f}", va="center", color=INK, fontsize=8.8)
    a.text(0, P["Gradient boosting"].iloc[0] + .012, f"{P['Gradient boosting'].iloc[0]:.2f}", ha="center", color=INK, fontsize=8.8)
    a.set_xticks(x, ["As published,\nrandom split", "Duplicates removed,\nrandom split", "Replicates kept\ntogether", "Whole studies\nheld out"])
    a.tick_params(axis="x", labelcolor=INK)
    a.set(ylabel="R² on unseen tests (10-fold, 10 repeats)", ylim=(.6, 1.0), xlim=(-.2, 3.95))
    a.grid(axis="x", visible=False)
    a.legend(loc="lower left")
    save(fig, "fig6_cross_validation")


# ------------------------------------------------------------------ 7 environment
def environment():
    R = []

    def add(panel, series, x, ret, n):
        R.append(dict(exposure=panel, series=series, level=x, retention_percent=round(100 * ret, 1), n=n))

    z = J[J.source_id == "LIU25"].set_index("source_row")
    for nm, a, b in (("fc 43", 137, 152), ("fc 55", 153, 168), ("fc 43, 1 ply 0.17", 169, 172), ("plate 1.4 mm", 173, 182), ("sheet 0.12 mm", 193, 197), ("sheet 0.17 mm", 201, 205)):
        g = z.loc[a:b]
        m = g.groupby(g.exposure_level.fillna(0)).P_reported_kN.agg(["mean", "size"])
        for n, v in m.iterrows():
            add("Freeze-thaw (cycles)", nm, n, v["mean"] / m.loc[0, "mean"], int(v["size"]))
    z = J[J.source_id == "LIU22"].copy()
    z["mix"] = z.specimen.str.extract(r"-F(\d+)-")[0].astype(int)
    for mix, g in z.groupby("mix"):
        p0 = g[g.exposure_level.isna()].P_reported_kN.iloc[0]
        for r in g.itertuples():
            add("Sulfate wet-dry (days)", f"fly ash {mix} %", 0 if np.isnan(r.exposure_level) else r.exposure_level, r.P_reported_kN / p0, 1)
    z = J[J.source_id == "GUO20"]
    for fr, g in z.groupby("fibre"):
        p0 = g[g.exposure_level.isna()].P_reported_kN.iloc[0]
        for r in g.itertuples():
            add("Outdoor, subtropical (days)", fr, 0 if np.isnan(r.exposure_level) else r.exposure_level, r.P_reported_kN / p0, 1)
    z = J[(J.source_id == "HEJ20") & J.specimen.str.contains("L35")].groupby("test_temperature_C").P_reported_kN.agg(["mean", "count"])
    for T, v in z.iterrows():
        add("Service temperature (°C)", "BFRP, preloaded", T, v["mean"] / z["mean"].iloc[0], int(v["count"]))
    z = J[(J.study_id == "carlos2018") & (J.source_id == "AKL23")].groupby("test_temperature_C").P_reported_kN.agg(["mean", "count"])
    for T, v in z.iterrows():
        add("Service temperature (°C)", "CFRP plate", T, v["mean"] / z["mean"].iloc[0], int(v["count"]))
    z = J[J.source_id == "GON21"]
    for ser in ("C30-20", "C50-40"):
        g = z[z.specimen.str.startswith(ser)]
        p0 = g[g.exposure_level.isna()].P_reported_kN.iloc[0]
        for r in g.itertuples():
            add("Steel corrosion (% mass loss)", ser + " mm cover", 0 if np.isnan(r.exposure_level) else r.exposure_level, r.P_reported_kN / p0, 1)
    z = J[J.source_id == "WAN26"]
    p0 = z[z.exposure == "none"].P_reported_kN.iloc[0]
    for cool in ("air", "water"):
        g = z[z.notes.str.endswith(f"cooled in {cool}")]
        add("Fire-damaged concrete (peak °C)", f"cooled in {cool}", 20, 1., 1)
        for T, v in g.groupby("exposure_level").P_reported_kN.agg(["mean", "size"]).iterrows():
            add("Fire-damaged concrete (peak °C)", f"cooled in {cool}", T, v["mean"] / p0, int(v["size"]))
    z = J[(J.study_id == "tajmir2019heat") & (J.source_id == "AKL23")]
    for bw, g in z.groupby("bf_mm"):
        m = g.groupby(g.exposure_level.fillna(20)).P_reported_kN.agg(["mean", "size"])
        for T, v in m.iterrows():
            add("Fire-damaged concrete (peak °C)", f"CFRP sheet, {bw:.0f} mm wide", T, v["mean"] / m["mean"].iloc[0], int(v["size"]))
    t = pd.DataFrame(R)
    t.to_csv(TAB / "table7_environment_retention.csv", index=False)
    z = J[(J.source_id == "LIU19") & J.specimen.str.startswith("CP")].groupby("exposure").P_reported_kN.mean()
    KEY["thermal_cycles_plate"] = {k: round(100 * v / z["none"], 1) for k, v in z.items() if k != "none"}
    last = t.sort_values("level").groupby(["exposure", "series"]).last().retention_percent
    KEY["env_last"] = {e: [round(last[e].min(), 0), round(last[e].max(), 0)] for e in t.exposure.unique()}
    P = list(t.exposure.unique())
    fig, ax = plt.subplots(2, 3, figsize=(9.8, 5.2), sharey=True, gridspec_kw=dict(hspace=.5, wspace=.12))
    for a, e in zip(ax.flat, P):
        g = t[t.exposure == e]
        for ser, q in g.groupby("series"):
            a.plot(q.level, q.retention_percent, color="#9dc8f7", lw=1.4, zorder=2)
            a.scatter(q.level, q.retention_percent, s=20, color=BLUE, edgecolor="white", linewidth=.8, zorder=3)
        a.axhline(100, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
        a.set_title(e, fontsize=9)
        a.set_ylim(0, 215)
        a.set_yticks([0, 50, 100, 150, 200])
        a.text(.02, .05, f"{g.series.nunique()} series", transform=a.transAxes, color=MUTED, fontsize=8.2)
    for a in ax[:, 0]:
        a.set_ylabel("load retained (%)")
    save(fig, "fig7_environment")


# ------------------------------------------------------------------ 8 beams
NEEDB = ["b_mm", "h_mm", "d_mm", "As_mm2", "fy_MPa", "Es_GPa", "fc_cyl_MPa", "tf_mm", "bf_mm", "Af_mm2", "Ef_GPa", "ffu_MPa", "M_u_kNm"]
BADB = "GEOMETRY_IMPOSSIBLE|WIDER|AREA_MISMATCH|MODULUS_OUT|FRP_STRAIN_OUT|SOURCE_ROW_SHIFT|MECHANICALLY|SOURCE_INTERNAL|ZERO_IN|FRP_BEYOND"


def beams():
    a_ = B[B[NEEDB].notna().all(axis=1) & B.is_canonical & ~B["flags"].str.contains(BADB) & (B.technique == "EBR") & B.failure_class.isin(["IC", "PE"])].copy()
    e = [frp_strain_at_moment(r.M_u_kNm, r.b_mm, r.h_mm, r.d_mm, r.As_mm2, r.fy_MPa, r.Es_GPa, r.fc_cyl_MPa, r.Af_mm2, r.Ef_GPa)[0] for r in a_.itertuples()]
    a_["eps_f"] = e
    a_["eps_fu"] = a_.ffu_MPa / a_.Ef_GPa / 1e3
    a_["eps_aci"] = aci440_strain_limit(a_.fc_cyl_MPa, a_.Ef_GPa, a_.tf_mm, a_.ffu_MPa)
    a_["use"], a_["q"], a_["cut"] = a_.eps_f / a_.eps_fu, a_.eps_f / a_.eps_aci, a_.cutoff_mm / a_.shear_span_mm
    a_[["record_id", "study_id", "failure_class", "load_basis_grade", "M_u_kNm", "eps_f", "eps_fu", "eps_aci", "use", "q", "cut"]].round(5).to_csv(TAB / "table8_beam_frp_strain.csv", index=False)
    s = []
    for lab, g in (("grades A, B and C", a_), ("grades A and B", a_[a_.load_basis_grade.isin(["A", "B"])]), ("grade A", a_[a_.load_basis_grade == "A"])):
        for f, x in g.groupby("failure_class"):
            s.append(dict(subset=lab, failure=f, n=len(x), median_use=x.use.median(), median_vs_aci=x.q.median(), p25=x.q.quantile(.25), p75=x.q.quantile(.75), below_limit_percent=(x.q < 1).mean() * 100))
    s = pd.DataFrame(s).round(3)
    s.to_csv(TAB / "table9_beam_strain_summary.csv", index=False)
    bins = [-.001, .05, .10, .20, 1]
    pe = a_[(a_.failure_class == "PE") & a_.cut.notna()]
    cu = pe.groupby(pd.cut(pe.cut, bins, labels=["0-5 %", "5-10 %", "10-20 %", "> 20 %"]), observed=True).agg(n=("use", "size"), median_use=("use", "median"), median_vs_aci=("q", "median")).round(3)
    cu.to_csv(TAB / "table10_cutoff_effect.csv")
    m = s[s.subset == "grades A, B and C"].set_index("failure")
    KEY["beam_strain"] = dict(n_ic=int(m.n.IC), n_pe=int(m.n.PE), ic_vs_aci=float(m.median_vs_aci.IC), pe_vs_aci=float(m.median_vs_aci.PE), ic_below=float(m.below_limit_percent.IC), pe_below=float(m.below_limit_percent.PE), cutoff=cu.median_use.to_dict(), cutoff_n=cu.n.to_dict(),
                        spearman_cut=round(float(pe[["cut", "use"]].corr("spearman").iloc[0, 1]), 2))
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.1), gridspec_kw=dict(wspace=.3, width_ratios=[1, 1.15]))
    x, rng = ax[0], np.random.default_rng(1)
    for i, (f, c) in enumerate((("IC", BLUE), ("PE", ORANGE))):
        v = a_[a_.failure_class == f].q
        i *= 1.4
        x.scatter(i + rng.uniform(-.2, .2, len(v)), v.clip(upper=3.4), s=16, color=c, alpha=.5, edgecolor="white", linewidth=.4)
        x.hlines(v.median(), i - .32, i + .32, color=INK, lw=2.2, zorder=4)
        x.text(i + .35, v.median(), f"median {v.median():.2f}", va="center", fontsize=8.8)
    x.axhline(1, color=MUTED, lw=1.2, ls=(0, (5, 3)))
    x.text(2.48, 1.05, "ACI 440.2R limit", color=MUTED, fontsize=8.5, ha="right")
    x.set_xticks([0, 1.4], [f"Intermediate crack\n({int(m.n.IC)} beams)", f"Plate end\n({int(m.n.PE)} beams)"])
    x.tick_params(axis="x", labelcolor=INK)
    x.set(ylabel="FRP strain at failure ÷ ACI 440.2R limit", xlim=(-.5, 2.5), ylim=(0, 3.5))
    x.grid(axis="x", visible=False)
    x.set_title("Plate-end debonding starts at lower FRP strain", pad=10)
    y = ax[1]
    y.scatter(pe.cut * 100, pe.use * 100, s=20, color=ORANGE, alpha=.6, edgecolor="white", linewidth=.5)
    y.set(xlabel="Distance from FRP end to support (% of shear span)", ylabel="FRP strain at failure (% of rupture strain)", xlim=(-1, 62), ylim=(0, 115))
    y.set_title("The farther the FRP stops, the less it is used", pad=10)
    save(fig, "fig8_beams")


def quality():
    f = pd.concat([J["flags"], B["flags"]]).str.split(";").explode()
    f = f[f != ""].value_counts()
    d = pd.read_csv(ROOT / "data" / "curated" / "flags.psv", sep="|").set_index("flag")
    t = d.assign(records=f).fillna({"records": 0}).astype({"records": int}).reset_index().sort_values(["severity", "records"], ascending=[True, False])
    t.to_csv(TAB / "table11_quality_flags.csv", index=False)
    g = lambda X, k: int(X["flags"].str.contains(k).sum())
    z = J[J.source_id == "LIU25"]
    KEY["flags"] = {k: g(J, k) + g(B, k) for k in d.index}
    KEY.update(liu25_n=len(z), liu25_traced=int(z["flags"].str.contains("REFERENCE_RECOVERED").sum()), liu25_pgf=g(z, "P_GF_MISMATCH"), liu25_area=g(z, "GF_AREA_MISMATCH"), liu25_stress=g(z, "STRESS_ABOVE_STRENGTH"),
               liu25_clean=int((~z["flags"].str.contains("P_GF_MISMATCH|GF_AREA_MISMATCH|STRESS_ABOVE_STRENGTH|ZERO_IN_SOURCE")).sum()))


if __name__ == "__main__":
    coverage(); completeness(); ranges(); load_audit(); design_model(); cross_validation(); environment(); beams(); quality()
    (TAB / "key_results.json").write_text(json.dumps(KEY, indent=1, ensure_ascii=False, default=float), encoding="utf8")
    print(f"{len(list(TAB.glob('*.csv')))} tables and {len(list(FIG.glob('*.png')))} figures written")
