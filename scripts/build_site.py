#!/usr/bin/env python3
"""Write docs/data for the interactive paper (GitHub Pages serves the docs folder) and refresh the numbers of its text.

    python scripts/build_site.py

db.js is a plain script that sets window.FDB, so docs/index.html also opens from disk without a server.
"""
import json
import re
import shutil

import numpy as np
import pandas as pd

from common import CUR, OUT, ROOT
from models import chen_teng_2001
from subsets import load_joints, reference_joints, study_labels

DOC = ROOT / "docs" / "data"
TAB = ROOT / "tables"
DOC.mkdir(parents=True, exist_ok=True)


def clean(v, nd=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        r = round(float(v), nd)
        return int(r) if r == int(r) else r
    return v


def columnar(df, text):
    """Column arrays; text columns are dictionary-encoded as {d: [...], i: [...]}."""
    out = {}
    for c in df.columns:
        if c in text:
            s = df[c].fillna("").astype(str)
            d = list(dict.fromkeys(s))
            k = {x: n for n, x in enumerate(d)}
            out[c] = {"d": d, "i": [k[x] for x in s]}
        else:
            out[c] = [clean(v) for v in df[c]]
    return out


J = pd.read_csv(OUT / "joints.csv", low_memory=False)
B = pd.read_csv(OUT / "beams.csv", low_memory=False)
ST = pd.read_csv(OUT / "studies.csv", dtype=str, keep_default_na=False)
S = pd.read_csv(OUT / "sources.csv", dtype=str, keep_default_na=False)
F = pd.read_csv(TAB / "table11_quality_flags.csv", keep_default_na=False)
K = json.loads((TAB / "key_results.json").read_text(encoding="utf8"))

J["ref"] = J.record_id.isin(set(reference_joints(load_joints(OUT)[0]).record_id)).astype(int)
J["Kf"] = J.Ef_GPa * J.tf_mm
J["eps"] = 100 * J.P_u_kN / (J.bf_mm * J.tf_mm * J.Ef_GPa)
ct = chen_teng_2001(J.fc_cyl_MPa, J.Ef_GPa, J.tf_mm, J.bf_mm, J.bc_mm, J.Lb_mm)[0]
J["ct"] = J.P_u_kN / ct
j = J.rename(columns={"fc_cyl_MPa": "fc", "Ef_GPa": "Ef", "tf_mm": "tf", "bf_mm": "bf", "bc_mm": "bc", "Lb_mm": "Lb", "P_u_kN": "P", "P_reported_kN": "Prep", "Gf_N_mm": "Gf", "tau_max_MPa": "tau", "s_ult_mm": "su", "ffu_MPa": "ffu",
                      "exposure_level": "lev", "exposure_unit": "unit", "is_canonical": "uniq", "duplicate_group": "dup", "failure_class": "fail", "source_id": "src", "study_id": "st", "source_table": "tab", "source_row": "row", "record_id": "id",
                      "test_setup": "setup", "P_basis": "basis", "exposure": "expo", "technique": "tech", "loading_type": "ldt"})
j = j[["id", "src", "tab", "row", "specimen", "st", "ref", "setup", "tech", "ldt", "fibre", "expo", "lev", "unit", "fail", "basis", "bc", "fc", "Ef", "tf", "bf", "Lb", "ffu", "Kf", "Prep", "P", "eps", "ct", "tau", "su", "Gf", "flags", "dup", "uniq", "licence", "notes"]]

e = pd.read_csv(TAB / "table8_beam_frp_strain.csv").set_index("record_id")
B["use"] = B.record_id.map(100 * e.use)
B["cut"] = 100 * B.cutoff_mm / B.shear_span_mm
B["Kf"] = B.Ef_GPa * B.tf_mm
b = B.rename(columns={"fc_cyl_MPa": "fc", "Ef_GPa": "Ef", "tf_mm": "tf", "bf_mm": "bf", "b_mm": "b", "h_mm": "h", "d_mm": "d", "L_mm": "L", "shear_span_mm": "a", "As_mm2": "As", "fy_MPa": "fy", "ffu_MPa": "ffu", "P_total_kN": "P", "load_reported_kN": "Prep",
                      "M_u_kNm": "M", "gain_percent": "gain", "failure_class": "fail", "is_canonical": "uniq", "duplicate_group": "dup", "source_id": "src", "study_id": "st", "source_table": "tab", "source_row": "row", "record_id": "id", "technique": "tech",
                      "load_basis": "basis", "load_basis_evidence": "why", "load_basis_grade": "grade", "is_control": "ctrl"})
b = b[["id", "src", "tab", "row", "specimen", "st", "tech", "fibre", "anchorage", "fail", "ctrl", "basis", "grade", "why", "b", "h", "d", "L", "a", "cut", "As", "fy", "fc", "Ef", "tf", "bf", "Kf", "ffu", "Prep", "P", "M", "gain", "use", "flags", "dup", "uniq", "licence", "notes"]]
TXT = {"id", "src", "tab", "specimen", "st", "setup", "fibre", "expo", "unit", "fail", "basis", "flags", "dup", "licence", "notes", "tech", "ldt", "anchorage", "grade", "why"}

L = pd.read_csv(OUT / "load_basis_audit.csv")
L = L[L.source_table.str.startswith("ZHO18") & L.ratio_control.notna() & (L.ratio_control < 2.5)]
lab = ST.set_index("study_id")
short = study_labels(lab)
nm = lambda s: short.get(s, s)
find = dict(
    load=[[int(r.source_table[-1]), round(r.ratio_control, 3), int(r.n), {"total load": 0, "half of total load (shear force)": 1, "quarter of total load": 2}.get(r.load_basis, 3), nm(r.study_id)] for r in L.itertuples()],
    env=pd.read_csv(TAB / "table7_environment_retention.csv").values.tolist(),
    cut=[[round(100 * r.cut, 1), round(100 * r.use, 1), r.record_id] for r in e.reset_index().itertuples() if r.failure_class == "PE" and np.isfinite(r.cut)],
)
used = set(J.study_id) | set(B.study_id)
db = dict(
    joints=columnar(j, TXT), beams=columnar(b, TXT),
    studies={r.study_id: [nm(r.study_id), r.title, r.doi] for r in ST.itertuples() if r.study_id in used},
    sources=[[r.source_id, r.authors, r.year, r.title, r.container, r.doi, r.licence, int(r.n_records), r.level] for r in S.itertuples()],
    flags=[[r.flag, r.severity, r.meaning, int(r.records)] for r in F.itertuples()],
    key={k: v for k, v in K.items() if k != "flags"}, find=find)
txt = "window.FDB=" + json.dumps(db, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + ";\n"
(DOC / "db.js").write_text(txt, encoding="utf8")
(DOC / "open").mkdir(exist_ok=True)
for f in ("joints.csv", "beams.csv", "sources.csv", "studies.csv", "open/joints.csv", "open/beams.csv"):
    shutil.copy(OUT / f, DOC / f)
print(f"db.js {len(txt.encode()) / 1e3:.0f} kB")

# numbers of the text: every <x data-n="key"> of docs/index.html takes its value from the analysis
res = json.loads((DOC / "results.js").read_text(encoding="utf8")[len("window.FRES="):-2])
n, law, ov, cv = res["n"], res["law"], res["overlap"], {(a, b): (r2, mape) for a, b, r2, _, mape, _ in res["cv"]}
exp = {r[0]: r for r in res["exponents"]}
mod = {r[0]: r for r in res["models"] if not r[0].startswith("Refitted")}
agree = {r[0]: r[1] for r in ov["agreement"]}
own = {int(r[0]): r[1] for r in res["own"]["rows"]}
gaps, rep = {g[0]: g for g in res["gaps"]}, dict(res["reporting"])
var = res["variance"]
b2, w2, r2 = var["between"] ** 2, var["within"] ** 2, var["replicate"] ** 2
ref = J[J.ref == 1]
bo = pd.read_csv(OUT / "open" / "beams.csv", low_memory=False)
gd = {int(d[0]): d[2] for d in res["grooves"]["depth"]}
ds = {r[0]: r[1:] for r in res["design"]["rows"]}
z1, z2 = ds["Chen & Teng 2001, 0.315"], ds["Zhang et al. 2023, 33.64"]
i, f0, f1, f2 = (lambda v: f"{int(v):,}"), (lambda v: f"{v:.0f}"), (lambda v: f"{v:.1f}"), (lambda v: f"{v:.2f}")
sub, law = {r[0]: r for r in res["exp_subsets"]}, pd.read_csv(ROOT / "tables" / "joints_law_versions.csv")
N = dict(tests_u=i(n["joints_u"] + n["beams_u"]), records=i(n["records"]), sources=i(n["sources"]), studies=i(n["studies"]), ref=i(n["ref"]), joints_u=i(n["joints_u"]), beams_u=i(n["beams_u"]), groups=i(n["ref_groups"]), no_year=i(n["no_year"]),
         exp_K=f2(exp["K"][2]), exp_K_lo=f2(exp["K"][3]), exp_K_hi=f2(exp["K"][4]), exp_fc=f2(exp["fc"][2]), exp_fc_lo=f2(exp["fc"][3]), exp_fc_hi=f2(exp["fc"][4]), exp_fc_weak=f2(sub["Concrete under 35 MPa"][5]), exp_fc_strong=f2(sub["Concrete of 35 MPa or more"][5]), exp_x=f2(exp["x"][2]), exp_x_lo=f2(exp["x"][3]), exp_x_hi=f2(exp["x"][4]), dbl_L=f0(100 * (2 ** exp["x"][2] - 1)),
         grow_up=i(res["growth"][0]), grow_n=i(res["growth"][1]), aic_gain=f0(law.AIC.iloc[0] - law.AIC.iloc[3]), pl_less=f0(100 * (1 - res["plate"]["level"])), pl_lo=f0(100 * (1 - res["plate"]["hi"])), pl_hi=f0(100 * (1 - res["plate"]["lo"])), pl_g=i(len(res["plate"]["groups"])), pl_dn=i(sum(g[3] < .9 for g in res["plate"]["groups"])),
         share_between=f0(100 * b2 / (b2 + w2)), share_between1=f1(100 * b2 / (b2 + w2)), share_fit1=f1(100 * (w2 - r2) / (b2 + w2)), share_rep1=f1(100 * r2 / (b2 + w2)),
         gb_rand=f0(cv["Random split", "Gradient boosting"][1]), gb_out=f0(cv["Whole studies held out", "Gradient boosting"][1]), ct_out=f0(cv["Whole studies held out", "Chen & Teng, one factor"][1]), pl_out=f0(cv["Whole studies held out", "Power law"][1]),
         own0=f0(own[0]), own1=f0(own[1]), own3=f0(own[3]), own_g=i(res["own"]["groups"]), decoy=f1(ov["decoy_mean"]), liu_exact=i(ov["liu_exact"]), liu=i(ov["liu"]), hua=i(ov["hua"]), pairs=i(res["overlap"]["agreement"][0][2]), dis_K=f0(100 - agree["FRP stiffness"]), dis_fc=f0(100 - agree["Concrete strength"]),
         med_tf=f2(ref.tf_mm.median()), med_L=f0(ref.Lb_mm.median()), gap_sl=f1(gaps["Stiff and long: over 100 kN/mm and 300 mm"][2]), gap_ba=i(gaps["Basalt fibre"][1] + gaps["Aramid fibre"][1]), rep_sp=f0(rep["Surface preparation"]), rep_ea=f0(rep["Adhesive modulus"]),
         m_min=f2(min(r[1] for r in mod.values())), m_max=f2(max(r[1] for r in mod.values())), cov_min=f0(min(r[2] for r in mod.values())), cov_max=f0(max(r[2] for r in mod.values())), d_ct=f1(z1[0]), d_ct_thick=f1(z1[2]), d_ct_long=f1(z1[3]), d_z_short=f1(z2[4]),
         gr_gain=f0(100 * (res["grooves"]["med"] - 1)), gr_2=f0(100 * (gd[2] - 1)), gr_10=f0(100 * (gd[10] - 1)), gr_rup=i(res["grooves"]["ruptured"]), gr_n=i(len(res["grooves"]["pts"])), gr_s=i(res["grooves"]["studies"]),
         bj_n=i(res["beam_joint"]["n"][0]), bj_ic=f1(res["beam_joint"]["ic"][1]), cut1=f0(100 * K["beam_strain"]["cutoff"]["0-5 %"]), cut4=f0(100 * K["beam_strain"]["cutoff"]["> 20 %"]),
         open_joints=i(n["open_joints"]), open_beams=i(n["open_beams"]), only_nc=i(ov["only_nc"]), nc_beams=i(n["beams_u"] - bo.is_canonical.sum()))
assert int((J.exposure == "sustained load, saline").sum()) == 7
P = ROOT / "docs" / "index.html"
h = P.read_text(encoding="utf8")
used, changed = set(), []


def put(m):
    used.add(m[2])
    if m[3] != N[m[2]]:
        changed.append(f"{m[2]}: {m[3]} -> {N[m[2]]}")
    return f'<{m[1]} data-n="{m[2]}">{N[m[2]]}</{m[1]}>'


h2 = re.sub(r'<(\w+) data-n="(\w+)">([^<]*)</\1>', put, h)
assert used == set(N), used ^ set(N)
P.write_text(h2, encoding="utf8")
print(f"{len(used)} numbers of the text checked, {len(changed)} updated", *changed, sep="\n  ")
