#!/usr/bin/env python3
"""Write docs/data for the interactive page (GitHub Pages serves the docs folder).

    python scripts/build_site.py

db.js is a plain script that sets window.FDB, so docs/index.html also opens from disk without a server.
"""
import json
import shutil

import numpy as np
import pandas as pd

from common import CUR, OUT, ROOT
from models import chen_teng_2001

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

J["Kf"] = J.Ef_GPa * J.tf_mm
J["eps"] = 100 * J.P_u_kN / (J.bf_mm * J.tf_mm * J.Ef_GPa)
ct = chen_teng_2001(J.fc_cyl_MPa, J.Ef_GPa, J.tf_mm, J.bf_mm, J.bc_mm, J.Lb_mm)[0]
J["ct"] = J.P_u_kN / ct
j = J.rename(columns={"fc_cyl_MPa": "fc", "Ef_GPa": "Ef", "tf_mm": "tf", "bf_mm": "bf", "bc_mm": "bc", "Lb_mm": "Lb", "P_u_kN": "P", "P_reported_kN": "Prep", "Gf_N_mm": "Gf", "tau_max_MPa": "tau", "s_ult_mm": "su", "ffu_MPa": "ffu",
                      "exposure_level": "lev", "exposure_unit": "unit", "is_canonical": "uniq", "duplicate_group": "dup", "failure_class": "fail", "source_id": "src", "study_id": "st", "source_table": "tab", "source_row": "row", "record_id": "id",
                      "test_setup": "setup", "P_basis": "basis", "exposure": "expo"})
j = j[["id", "src", "tab", "row", "specimen", "st", "setup", "fibre", "expo", "lev", "unit", "fail", "basis", "bc", "fc", "Ef", "tf", "bf", "Lb", "ffu", "Kf", "Prep", "P", "eps", "ct", "tau", "su", "Gf", "flags", "dup", "uniq", "licence", "notes"]]

e = pd.read_csv(TAB / "table8_beam_frp_strain.csv").set_index("record_id")
B["use"] = B.record_id.map(100 * e.use)
B["cut"] = 100 * B.cutoff_mm / B.shear_span_mm
B["Kf"] = B.Ef_GPa * B.tf_mm
b = B.rename(columns={"fc_cyl_MPa": "fc", "Ef_GPa": "Ef", "tf_mm": "tf", "bf_mm": "bf", "b_mm": "b", "h_mm": "h", "d_mm": "d", "L_mm": "L", "shear_span_mm": "a", "As_mm2": "As", "fy_MPa": "fy", "ffu_MPa": "ffu", "P_total_kN": "P", "load_reported_kN": "Prep",
                      "M_u_kNm": "M", "gain_percent": "gain", "failure_class": "fail", "is_canonical": "uniq", "duplicate_group": "dup", "source_id": "src", "study_id": "st", "source_table": "tab", "source_row": "row", "record_id": "id", "technique": "tech",
                      "load_basis": "basis", "load_basis_evidence": "why", "load_basis_grade": "grade", "is_control": "ctrl"})
b = b[["id", "src", "tab", "row", "specimen", "st", "tech", "fibre", "anchorage", "fail", "ctrl", "basis", "grade", "why", "b", "h", "d", "L", "a", "cut", "As", "fy", "fc", "Ef", "tf", "bf", "Kf", "ffu", "Prep", "P", "M", "gain", "use", "flags", "dup", "uniq", "licence", "notes"]]
TXT = {"id", "src", "tab", "specimen", "st", "setup", "fibre", "expo", "unit", "fail", "basis", "flags", "dup", "licence", "notes", "tech", "anchorage", "grade", "why"}

L = pd.read_csv(OUT / "load_basis_audit.csv")
L = L[L.source_table.str.startswith("ZHO18") & L.ratio_control.notna() & (L.ratio_control < 2.5)]
lab = ST.set_index("study_id")
nm = lambda s: f"{lab.first_author.get(s, s)} {lab.year.get(s, '')}".strip()
find = dict(
    load=[[int(r.source_table[-1]), round(r.ratio_control, 3), int(r.n), {"total load": 0, "half of total load (shear force)": 1, "quarter of total load": 2}.get(r.load_basis, 3), nm(r.study_id)] for r in L.itertuples()],
    cv=pd.read_csv(TAB / "table6_cross_validation.csv")[["scenario", "model", "R2", "MAPE", "n"]].values.tolist(),
    bias=[[r.study, int(r.n), round(r.mean, 3), round(r.sd, 3)] for r in pd.read_csv(TAB / "table5_chen_teng_by_study.csv").itertuples() if r.n >= 5],
    env=pd.read_csv(TAB / "table7_environment_retention.csv").values.tolist(),
    cut=[[round(100 * r.cut, 1), round(100 * r.use, 1), r.record_id] for r in e.reset_index().itertuples() if r.failure_class == "PE" and np.isfinite(r.cut)],
)
used = set(J.study_id) | set(B.study_id)
db = dict(
    joints=columnar(j, TXT), beams=columnar(b, TXT),
    studies={r.study_id: [nm(r.study_id), r.title, r.doi] for r in ST.itertuples() if r.study_id in used},
    sources=[[r.source_id, r.authors, r.year, r.title, r.container, r.doi, r.licence, int(r.n_records), r.level] for r in S.itertuples()],
    flags=[[r.flag, r.severity, r.meaning, r.meaning_es, int(r.records)] for r in F.itertuples()],
    key={k: v for k, v in K.items() if k != "flags"}, find=find)
txt = "window.FDB=" + json.dumps(db, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + ";\n"
(DOC / "db.js").write_text(txt, encoding="utf8")
(DOC / "open").mkdir(exist_ok=True)
for f in ("joints.csv", "beams.csv", "sources.csv", "studies.csv", "open/joints.csv", "open/beams.csv"):
    shutil.copy(OUT / f, DOC / f)
print(f"db.js {len(txt.encode()) / 1e3:.0f} kB")
