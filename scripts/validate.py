#!/usr/bin/env python3
"""Validate FRP-DebondDB: raw hashes, identifiers, ranges, links and reproducibility rules.

    python scripts/validate.py        (exit code 1 if any check fails)
"""
import json
import sys

import numpy as np
import pandas as pd

from common import CUR, OUT, ROOT, sha256_text

fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        fails.append(name)


J = pd.read_csv(OUT / "joints.csv", keep_default_na=False, na_values=[""], low_memory=False)
B = pd.read_csv(OUT / "beams.csv", keep_default_na=False, na_values=[""], low_memory=False)
S = pd.read_csv(OUT / "sources.csv", dtype=str, keep_default_na=False)
T = pd.read_csv(OUT / "studies.csv", dtype=str, keep_default_na=False)
D = pd.read_csv(OUT / "duplicates.csv")
M = pd.read_csv(OUT / "raw_manifest.csv")
F = pd.read_csv(CUR / "flags.psv", sep="|")
DD = pd.read_csv(CUR / "data_dictionary.psv", sep="|", keep_default_na=False)
HASH = json.loads((CUR / "source_hashes.json").read_text())

# 1 transcriptions identical to the tables served by the repositories/journals
bad = [r.file for r in M.itertuples() if r.sha256_text != sha256_text(ROOT / r.file) or HASH.get(r.file.split("/")[-1]) != r.sha256_text]
check("raw transcriptions match the hashes computed on the source pages", not bad, f"{len(M)} files" if not bad else str(bad))
# 2 identifiers and links
for n, X in (("joints", J), ("beams", B)):
    check(f"{n}: unique record_id", X.record_id.is_unique, f"{len(X)} records")
    check(f"{n}: every record has a source, a table row, a study and a licence", X[["source_id", "source_table", "source_row", "study_id", "licence"]].notna().all().all())
    check(f"{n}: source_id and study_id exist in the catalogues", set(X.source_id) <= set(S.source_id) and set(X.study_id) <= set(T.study_id))
    used = set(X["flags"].dropna().str.split(";").explode())
    check(f"{n}: all flags are documented", used <= set(F.flag), str(used - set(F.flag) or f"{len(used)} flags"))
    cols = set(DD[DD.table.isin(["both", n])].column)
    check(f"{n}: every column is in the data dictionary", set(X.columns) == cols, str(set(X.columns) ^ cols or f"{len(cols)} columns"))
    g = X[X.duplicate_group.notna()].groupby("duplicate_group").is_canonical.sum()
    check(f"{n}: exactly one canonical record per duplicate group", (g == 1).all(), f"{len(g)} groups")
    lic = dict(zip(S.source_id, S.licence))
    check(f"{n}: record licence equals source licence", (X.source_id.map(lic) == X.licence).all())
for n, X in (("joints", J), ("beams", B)):
    o = pd.read_csv(OUT / "open" / f"{n}.csv", keep_default_na=False, na_values=[""], low_memory=False)
    g = o[o.duplicate_group.notna()].groupby("duplicate_group").is_canonical.sum()
    check(f"open/{n}: only CC BY 4.0 records, one canonical per group", (o.licence == "CC-BY-4.0").all() and (g == 1).all() and len(o) == (X.licence == "CC-BY-4.0").sum(), f"{len(o)} records, {o.is_canonical.sum()} unique")
# 3 physical ranges of harmonised values
R = {"fc_cyl_MPa": (5, 120), "Ef_GPa": (5, 450), "tf_mm": (.05, 10), "bf_mm": (5, 500), "ffu_MPa": (40, 5500)}
for n, X in (("joints", J), ("beams", B)):
    for c, (a, b) in R.items():
        v = X[c].dropna()
        check(f"{n}: {c} within {a}-{b}", v.between(a, b).all(), f"{v.min()} to {v.max()}")
check("joints: P_u_kN positive and below 200 kN", J.P_u_kN.dropna().between(.1, 200).all(), f"{J.P_u_kN.min()} to {J.P_u_kN.max()}")
# 4 internal consistency
x = B[B.M_basis.fillna("").str.startswith("derived P/2")]
e = (x.M_u_kNm - x.P_total_kN / 2 * x.shear_span_mm / 1e3).abs().max()
check("beams: derived moment = P/2 x shear span", e < .02, f"max error {e:.4f} kNm")
x = B[(B.source_id == "COD23") & B.M_u_kNm.notna() & ~B["flags"].fillna("").str.contains("SOURCE_INTERNAL_CONFLICT")]
e = ((x.P_total_kN / 2 * x.shear_span_mm / 1e3) / x.M_u_kNm - 1).abs().max()
check("COD23: unflagged rows satisfy M = P/2 x shear span", e < .02, f"max deviation {100 * e:.1f} %")
crit = J["flags"].fillna("").str.contains("SOURCE_ROWS_SWAPPED")
check("joints: critically flagged rows carry no harmonised load", J[crit].P_u_kN.isna().all(), f"{crit.sum()} rows")
crit = B["flags"].fillna("").str.contains("SOURCE_ROW_SHIFT")
check("beams: critically flagged rows carry no harmonised load", B[crit][["P_total_kN", "M_u_kNm"]].isna().all().all() and not B[crit].is_canonical.any(), f"{crit.sum()} rows")
# 5 independent moments
m = B.set_index("record_id")
pairs = [(m.M_u_kNm.get(a), m.M_u_kNm.get(b)) for a, b in D[D.level == "beam"][["record_a", "record_b"]].itertuples(index=False) if {m.source_id[a], m.source_id[b]} == {"ZHO18", "TWO22"} and m.study_id[a] == m.study_id[b]]
p = np.array([x for x in pairs if np.isfinite(x).all()])
check("beams: moments derived for ZHO18 agree with TWO22 within 1 % (same study)", (abs(p[:, 0] / p[:, 1] - 1) < .01).all(), f"{len(p)} beams")
print(f"\n{'ALL CHECKS PASSED' if not fails else str(len(fails)) + ' CHECK(S) FAILED'}")
sys.exit(bool(fails))
