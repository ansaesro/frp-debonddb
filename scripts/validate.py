#!/usr/bin/env python3
"""Validate FRP-DebondDB: raw hashes, identifiers, ranges, links and reproducibility rules.

    python scripts/validate.py        (exit code 1 if any check fails)
"""
import json
import re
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
    d = X[X.duplicate_group.notna()]
    g = d.groupby("duplicate_group").is_canonical.sum()
    mean = d.groupby("duplicate_group")["flags"].apply(lambda f: f.str.contains("MEAN_OF_LISTED_TESTS").all())
    check(f"{n}: one canonical record per duplicate group, none for means of tests listed one by one", ((g == 1) | (mean & (g == 0))).all(), f"{len(g)} groups, {mean.sum()} of means")
    lic = dict(zip(S.source_id, S.licence))
    check(f"{n}: record licence equals source licence", (X.source_id.map(lic) == X.licence).all())
for n, X in (("joints", J), ("beams", B)):
    o = pd.read_csv(OUT / "open" / f"{n}.csv", keep_default_na=False, na_values=[""], low_memory=False)
    d = o[o.duplicate_group.notna()]
    g = d.groupby("duplicate_group").is_canonical.sum()
    mean = d.groupby("duplicate_group")["flags"].apply(lambda f: f.fillna("").str.contains("MEAN_OF_LISTED_TESTS").all())
    check(f"open/{n}: only CC BY 4.0 records, one canonical per group", (o.licence == "CC-BY-4.0").all() and ((g == 1) | (mean & (g == 0))).all() and len(o) == (X.licence == "CC-BY-4.0").sum(), f"{len(o)} records, {o.is_canonical.sum()} unique")
# 3 physical ranges of harmonised values
R = {"fc_cyl_MPa": (5, 120), "Ef_GPa": (5, 450), "tf_mm": (.03, 10), "bf_mm": (5, 500), "ffu_MPa": (40, 5500)}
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
# 6 findings about the University of Auckland files that the texts rely on
R = [l.split("|") for l in (ROOT / "data/raw/auckland2026_all_dataset.psv").read_text(encoding="utf8").rstrip("\n").split("\n")]
h = {c: i for i, c in enumerate(R[0])}
empty = [r for r in R[1:] if not any(r[2:])]
load = [r for r in R[1:] if r[h["Nd_exp_N"]] not in ("", "-")]
check("AKL23: 3162 rows, 751 with only author and number, 2407 with a load", (len(R) - 1, len(empty), len(load)) == (3162, 751, 2407), f"{len(R) - 1}, {len(empty)}, {len(load)}")
off = [r for r in load if r[h["Nd_exp_kN"]] and abs(float(r[h["Nd_exp_N"]]) / 1e3 / float(r[h["Nd_exp_kN"]]) - 1) > .01]
i0 = R.index(off[0])
check("AKL23: the kN column of 13 consecutive rows equals the N column of the next row", len(off) == 13 and all(abs(float(R[i0 + k][h["Nd_exp_kN"]]) - float(R[i0 + k + 1][h["Nd_exp_N"]]) / 1e3) < .001 for k in range(12)), f"rows {i0} to {i0 + 12}")
Q = [l.split("|") for l in (ROOT / "data/raw/auckland2026_2501_tests.psv").read_text(encoding="utf8").rstrip("\n").split("\n")][1:]
A_, B_ = Q[:59], Q[1737:1796]
check("AKL25: rows 1738 to 1796 repeat rows 1 to 59 with the FRP width growing 1 mm per row", all(a[0] == b[0] and a[15] == b[15] and abs(float(b[2]) - 152.4 - k) < 1e-6 for k, (a, b) in enumerate(zip(A_, B_))), f"width {A_[0][2]} to {B_[-1][2]} mm")
m = J.set_index("record_id")
z = D[D.evidence.str.contains("half of the total load")]
check("joints: 36 specimens of Nakaba et al. and Kanakubo et al. 2001 are the same tests", len(z) == 36 and set(m.study_id[z.record_a]) == {"nakaba2001"} and set(m.study_id[z.record_b]) == {"kanakubo2001"}, f"{len(z)} pairs")
means = J[(J.source_id == "AKL23") & J["flags"].fillna("").str.contains("MEAN_OF_LISTED_TESTS")]
w = means[means.study_id == "kanakubo2001"]
k = J[(J.source_id == "AKL23") & (J.study_id == "kanakubo2001") & (J.value_type == "single") & (J.failure_class != "FRP rupture")].groupby("specimen").P_reported_kN.mean()
check("joints: the 12 means listed under another author equal the means of the single tests", len(w) == 12 and all((k - p).abs().min() <= .06 for p in w.P_reported_kN), f"{len(w)} rows")
z = means[means.study_id == "ren2003"]
P = J.set_index("record_id").P_reported_kN
dev = [abs(P[re.findall(r"J-AKL23-\d+", n.split("mean of")[1])].mean() - p) for n, p in zip(z.notes, z.P_reported_kN)]
check("joints: 30 rows of Ren 2003 equal the means of 90 tests of the same study", len(z) == 30 and max(dev) <= .0051, f"max deviation {max(dev):.4f} kN")
n = J[J.duplicate_group.notna()].groupby(["duplicate_group", "source_id", "study_id"]).size()
twice = set(n[n > 1].reset_index().study_id)
check("joints: no group joins two tests of one study, except in the studies that a source lists twice", twice <= {"hosseini2014", "toutanji2007", "adhikary2001", "maeda1997", "taljsten1994", "ren2003"}, ", ".join(sorted(twice)))
print(f"\n{'ALL CHECKS PASSED' if not fails else str(len(fails)) + ' CHECK(S) FAILED'}")
sys.exit(bool(fails))
