#!/usr/bin/env python3
"""Build the harmonised FRP-DebondDB tables from the verbatim transcriptions.

    python scripts/build_database.py

Rules
-----
* Published numbers are never overwritten. They stay in ``*_reported`` columns.
* Harmonised columns are filled only when their meaning is known or can be
  demonstrated; otherwise they are left empty and a quality flag explains why.
* Every record keeps source, table, row, primary study and licence.
"""
from __future__ import annotations

import itertools
import math
import re
from collections import OrderedDict, defaultdict

import numpy as np
import pandas as pd

from common import CUR, OUT, RAW, bars_area, label_key, num, read_psv, sha256_text, slug, specimen_key
from models import chen_teng_2001, frp_strain_at_moment

ACCESSED = "2026-12-29"
NAN = None

# --------------------------------------------------------------------------- catalogue
SOURCES = pd.read_csv(CUR / "sources.psv", sep="|", dtype=str, keep_default_na=False)
LICENCE = dict(zip(SOURCES.source_id, SOURCES.licence))
STUDIES = pd.read_csv(CUR / "primary_studies_curated.psv", sep="|", dtype=str, keep_default_na=False)
ALIAS: dict[tuple[str, str], str] = {}
for _, s in STUDIES.iterrows():
    for a in filter(None, s.aliases.split(";")):
        # aliases may contain ';' only as separator; prefix is the source table code
        code, lab = a.split(":", 1)
        ALIAS[(code, label_key(lab))] = s.study_id
AUTO: OrderedDict[str, dict] = OrderedDict()


def study(code: str, label: str) -> str:
    """Resolve a study label printed in a source table to a study_id."""
    k = (code, label_key(label))
    if k in ALIAS:
        return ALIAS[k]
    sid = slug(label)
    y = re.search(r"(19|20)\d\d", label)
    AUTO.setdefault(sid, dict(study_id=sid, first_author=re.sub(r"\s*\(?\d{4}\)?.*$", "", label.replace("\uff08", "(").replace("\uff09", ")")).strip(),
                              year=y.group(0) if y else "", title="", container="", volume="", page="", doi="",
                              doi_basis="", cluster=sid, aliases=""))
    return sid


# --------------------------------------------------------------------------- record factories
J_COLS = ["record_id", "source_id", "source_table", "source_row", "specimen", "study_id", "test_setup", "technique", "loading_type", "fibre", "frp_form",
          "n_layers", "anchorage", "surface_prep", "bc_mm", "fc_reported_MPa", "fc_type", "fc_cyl_MPa", "Ef_GPa", "tf_mm", "ffu_MPa",
          "bf_mm", "Lb_mm", "Ea_GPa", "fa_MPa", "exposure", "exposure_level", "exposure_unit", "test_temperature_C",
          "P_reported_kN", "P_basis", "P_u_kN", "value_type", "n_replicates", "cov_percent", "tau_max_MPa", "s_peak_mm",
          "s_ult_mm", "Gf_N_mm", "eps_f_max_microstrain", "fatigue_Pmin_kN", "fatigue_Pmax_kN", "fatigue_cycles",
          "failure_class", "failure_reported", "flags", "duplicate_group", "is_canonical", "licence", "notes"]
B_COLS = ["record_id", "source_id", "source_table", "source_row", "specimen", "study_id", "technique", "fibre", "frp_form",
          "anchorage", "is_control", "failure_class", "failure_reported", "loading", "b_mm", "h_mm", "d_mm", "L_mm",
          "shear_span_mm", "shear_span_basis", "cutoff_mm", "As_mm2", "Asc_mm2", "fy_MPa", "fyc_MPa", "Es_GPa", "Esc_GPa",
          "fc_reported_MPa", "fc_type", "fc_cyl_MPa", "ft_MPa", "tf_mm", "bf_mm", "Af_mm2", "Ef_GPa", "ffu_MPa",
          "test_temperature_C", "condition", "load_reported_kN", "load_basis", "load_basis_grade", "load_basis_evidence", "P_total_kN",
          "M_reported_kNm", "M_u_kNm", "M_basis", "gain_percent", "flags", "duplicate_group", "is_canonical", "licence", "notes"]
JOINTS: list[dict] = []
BEAMS: list[dict] = []
CUBE150, CUBE100 = 0.80, 0.80 * 0.95  # f_cyl/f_cube150 and f_cyl/f_cube100 used for harmonisation


def cyl(fc, kind):
    if fc is None:
        return None
    if kind == "cube150":
        return round(CUBE150 * fc, 2)
    if kind == "cube100":
        return round(CUBE100 * fc, 2)
    return fc


def rec(cols, store, prefix, source, table, row, **kw):
    r = {c: None for c in cols}
    r.update(record_id=f"{prefix}-{row:03d}", source_id=source, source_table=table, source_row=row, licence=LICENCE[source])
    r["_flags"] = set(kw.pop("flags", ()))
    r["notes"] = kw.pop("notes", "")
    for k, v in kw.items():
        if k not in r:
            raise KeyError(k)
        r[k] = v
    if r.get("fc_reported_MPa") is not None:
        r["fc_type"] = r["fc_type"] or "not stated"
        r["fc_cyl_MPa"] = cyl(r["fc_reported_MPa"], r["fc_type"])
        if r["fc_type"].startswith("cube"):
            r["_flags"].add("FC_CONVERTED")
        if r["fc_type"] == "not stated":
            r["_flags"].add("FC_TYPE_NOT_STATED")
    store.append(r)
    return r


def joint(source, table, row, **kw):
    kw.setdefault("value_type", "single")
    kw.setdefault("exposure", "none")
    kw.setdefault("anchorage", "none")
    kw.setdefault("technique", "EBR")
    kw.setdefault("loading_type", "fatigue" if kw["exposure"] == "fatigue" else "monotonic")
    return rec(J_COLS, JOINTS, f"J-{source}", source, table, row, **kw)


def beam(source, table, row, suffix="", **kw):
    kw.setdefault("is_control", False)
    kw.setdefault("technique", "EBR")
    return rec(B_COLS, BEAMS, f"B-{source}{suffix}", source, table, row, **kw)


# =========================================================================== JOINTS
def build_hua20():
    lab = ""
    for i, r in enumerate(read_psv(RAW / "zhou2020_appendixA_joints.psv"), 1):
        lab = r[7] or lab
        p = num(r[6])
        joint("HUA20", "Appendix A", i, specimen=f"row {i}", study_id=study("J", lab), test_setup="not stated", bc_mm=num(r[0]),
              fc_reported_MPa=num(r[1]), Ef_GPa=num(r[2]), tf_mm=num(r[3]), bf_mm=num(r[4]), Lb_mm=num(r[5]),
              P_reported_kN=p, P_u_kN=p, P_basis="per bonded face (assumed; not stated in source)", value_type="not stated",
              flags={"P_BASIS_ASSUMED"}, notes=f"study label in source: {lab}")


def build_liu25():
    for i, r in enumerate(read_psv(RAW / "liu2025_table1_freeze_thaw.psv")[1:], 1):
        N, Ea, fa, Ef, ff, tf, bf, Lf, fc, bc, _v, P, tm, Sf, Su, Gf = map(num, r)
        fl = {"P_BASIS_ASSUMED", "NO_PRIMARY_REFERENCE", "UNITS_INFERRED"}
        if Gf and tm and Su and not 0.8 <= Gf / (tm * Su / 2) <= 1.2:
            fl.add("GF_AREA_MISMATCH")
        if Gf and not 0.7 <= P * 1e3 / (bf * math.sqrt(2 * Ef * 1e3 * tf * Gf)) <= 1.3:
            fl.add("P_GF_MISMATCH")
        if not Gf or not Su or not Sf:
            fl.add("ZERO_IN_SOURCE")
        joint("LIU25", "Table 1", i, specimen=f"row {i}", study_id="unreferenced_liu25", test_setup="not stated", bc_mm=bc,
              fc_reported_MPa=fc, Ef_GPa=Ef, tf_mm=tf, ffu_MPa=ff, bf_mm=bf, Lb_mm=Lf, Ea_GPa=Ea, fa_MPa=fa,
              exposure="freeze-thaw" if N else "none", exposure_level=N or None, exposure_unit="cycles" if N else None,
              P_reported_kN=P, P_u_kN=P, P_basis="per bonded face (assumed; not stated in source)", value_type="not stated",
              tau_max_MPa=tm, s_peak_mm=Sf, s_ult_mm=Su, Gf_N_mm=Gf, flags=fl)


def build_wan26():
    FC = {("20", "None", "-"): 46.16, ("200", "1", "air"): 43.21, ("200", "1", "water"): 38.92, ("200", "2", "air"): 41.02,
          ("200", "2", "water"): 36.51, ("400", "1", "air"): 40.14, ("400", "1", "water"): 34.96, ("400", "2", "air"): 37.51,
          ("400", "2", "water"): 32.51, ("600", "1", "air"): 38.11, ("600", "1", "water"): 33.22, ("600", "2", "air"): 35.21,
          ("600", "2", "water"): 31.12}
    for i, r in enumerate(read_psv(RAW / "PMC13120074_table7.psv")[1:], 1):
        ctrl = r[1] == "Control"
        fl = {"MEAN_VALUE", "P_BASIS_NOT_STATED"}
        nt = "concrete heated before bonding (fire-damaged concrete strengthened afterwards); residual strength from article text"
        if r[1] == "C2a":
            fl.add("SOURCE_INTERNAL_CONFLICT")
            nt += "; the article prints 37.91 kN here (Table 7) and 46.24 kN in Table 8"
        joint("WAN26", "Table 7", i, specimen=r[1], study_id="wang2026", test_setup="double-lap shear", fibre="carbon", frp_form="sheet",
              bc_mm=150, fc_reported_MPa=FC[(r[2], r[3], r[4])], fc_type="cube100", Ef_GPa=250, tf_mm=0.167, ffu_MPa=3500, bf_mm=100, Lb_mm=150,
              exposure="none" if ctrl else "fire-damaged concrete", exposure_level=None if ctrl else num(r[2]), exposure_unit=None if ctrl else "degC peak",
              P_reported_kN=num(r[5]), P_basis="double-lap, basis not stated", value_type="mean", n_replicates=3, flags=fl,
              notes=nt + ("" if ctrl else f"; {r[3]} h, cooled in {r[4]}"))


def build_guo20():
    PAR = {"CFRP": dict(Ef_GPa=231, tf_mm=0.167, ffu_MPa=4132), "BFRP": dict(Ef_GPa=91, tf_mm=0.111, ffu_MPa=2100)}
    BOND = {("CFRP", 0): (4.26, .047, .212), ("CFRP", 180): (3.11, .042, .216), ("CFRP", 360): (2.80, .045, .239),
            ("BFRP", 0): (1.94, .052, .526), ("BFRP", 180): (1.32, .056, .545), ("BFRP", 360): (1.20, .065, .610)}
    for i, r in enumerate(read_psv(RAW / "PMC7240463_table2.psv")[1:], 1):
        fr = "CFRP" if "CFRP" in r[0] else "BFRP"
        d = int(num(r[3]))
        tm, s1, su = BOND[(fr, d)]
        joint("GUO20", "Table 2", i, specimen=r[0].replace("- ", "-"), study_id="guo2020", test_setup="beam-type bond test",
              fibre="carbon" if fr == "CFRP" else "basalt", frp_form="sheet", n_layers=1, bc_mm=100, fc_reported_MPa=30.5, fc_type="cylinder",
              bf_mm=50, Lb_mm=150, Ea_GPa=2.378, fa_MPa=48.0, exposure="none" if d == 0 else "natural outdoor (subtropical)",
              exposure_level=d or None, exposure_unit="days" if d else None, P_reported_kN=num(r[4]), P_basis="applied beam load, not the FRP force",
              tau_max_MPa=tm, s_peak_mm=s1, s_ult_mm=su, flags={"LOAD_NOT_INTERFACE_FORCE", "PARAM_FROM_TEXT"},
              notes="bond-slip parameters read from the article, not hash-verified", **PAR[fr])


def build_men20():
    TF = {("BFRP", 1): .42, ("GFRP", 1): .41, ("BFRP", 2): .81, ("GFRP", 2): .83}
    MAT = {"BFRP": ("basalt", 16.13, 681.5), "GFRP": ("glass", 24.80, 373.48)}
    FM = {"DC": "cohesive in concrete", "AD": "adhesive/interface", "AC": "adhesive/interface", "FR": "FRP rupture", "FR+DC": "mixed"}
    for i, r in enumerate(read_psv(RAW / "PMC7690919_table1.psv")[1:], 1):
        n = int(r[2][0])
        fib, E, fu = MAT[r[1]]
        p = num(r[5])
        joint("MEN20", "Table 1", i, specimen=r[0], study_id="mensah2020", test_setup="double-lap shear", fibre=fib, frp_form="sheet", n_layers=n,
              bc_mm=100, fc_reported_MPa=46.09, fc_type="cube150", Ef_GPa=E, tf_mm=TF[(r[1], n)], ffu_MPa=fu, bf_mm=num(r[4]), Lb_mm=num(r[3]),
              P_reported_kN=p, P_basis="total of two bonded faces", P_u_kN=round(p / 2, 3), failure_class=FM[r[7]], failure_reported=r[7],
              flags={"P_HALVED_TWO_FACES", "PARAM_INFERRED"},
              notes="two-face basis shown by the GFRP ruptures: 384-395 MPa if the load is shared by two faces, against a coupon strength of 373 MPa; "
                    "the article lists material properties without naming the fibre, mapping inferred")


def build_liu22():
    FC = {0: 32.8, 10: 33.1, 15: 30.9, 20: 31.3, 25: 30.1}
    for i, r in enumerate(read_psv(RAW / "PMC9581983_table5.psv")[1:], 1):
        d = num(r[2])
        joint("LIU22", "Table 5", i, specimen=r[0], study_id="liu2022", test_setup="double-lap shear", fibre="carbon", frp_form="sheet", bc_mm=100,
              fc_reported_MPa=FC[int(num(r[1]))], fc_type="cube150", bf_mm=50, Lb_mm=180, exposure="sulfate wet-dry" if d else "none",
              exposure_level=d or None, exposure_unit="days" if d else None, P_reported_kN=num(r[4]), P_basis="double-lap, basis not stated",
              tau_max_MPa=num(r[3]), failure_reported=r[5], flags={"P_BASIS_NOT_STATED", "FRP_PROPERTIES_MISSING"},
              notes=f"fly ash {r[1]} % of binder; cube size assumed 150 mm")


def build_gon21():
    for i, r in enumerate(read_psv(RAW / "PMC8470516_table3.psv")[1:], 1):
        eta = num(r[1])
        p, g = num(r[3]), num(r[7])
        c30 = r[0].startswith("C30")
        joint("GON21", "Table 3", i, specimen=r[0], study_id="gong2021", test_setup="double-lap shear", fibre="carbon", frp_form="sheet", bc_mm=150,
              fc_reported_MPa=40.88 if c30 else 53.21, fc_type="cube150", Ef_GPa=239, tf_mm=0.167, ffu_MPa=3723, bf_mm=150, Lb_mm=250, Ea_GPa=3.01,
              fa_MPa=44.6, exposure="corroded reinforcement" if eta else "none", exposure_level=eta or None, exposure_unit="% mass loss" if eta else None,
              P_reported_kN=p, P_u_kN=p, P_basis="per bonded face", Gf_N_mm=g, failure_reported=r[9], flags={"P_BASIS_DEMONSTRATED"},
              notes=f"P/(b*sqrt(2*Ef*tf*Gf)) = {p * 1e3 / (150 * math.sqrt(2 * 239e3 * .167 * g)):.2f}, so the load is per face; cover {r[0].split('-')[1]} mm; cube size assumed 150 mm")


def build_soa19():
    for i, r in enumerate(read_psv(RAW / "PMC6384808_table4.psv")[1:], 1):
        m = re.match(r"([\d.]+)\(([\d.]+)%\)", r[1])
        s = re.match(r"([\d.]+)", r[2])
        joint("SOA19", "Table 4", i, specimen=r[0], study_id="soares2019", test_setup="single-lap shear", fibre="carbon", frp_form="plate",
              surface_prep="grinding" if r[0].startswith("GR") else "sandblasting", bc_mm=200, fc_reported_MPa=33.4, fc_type="cylinder", Ef_GPa=176.4,
              tf_mm=1.2, ffu_MPa=2222.4, bf_mm=50, Lb_mm=num(r[0][-3:]), Ea_GPa=7.2, fa_MPa=22.0, P_reported_kN=float(m.group(1)), P_u_kN=float(m.group(1)),
              P_basis="per bonded face", value_type="mean", n_replicates=4, cov_percent=float(m.group(2)), eps_f_max_microstrain=num(r[4]) * 1e4,
              failure_class="debonding (unspecified)", failure_reported=r[5], flags={"MEAN_VALUE"},
              notes=f"slip at peak load {s.group(1)} mm; the column headed Gf is printed in kN mm and was not used as a fracture energy")


def build_liu19():
    for i, r in enumerate(read_psv(RAW / "PMC6384741_table5.psv")[1:], 1):
        sheet = r[0].startswith("CS")
        E, t, b, L = (241.2, 0.167, 50, 150) if sheet else (176.5, 1.4, 25, 300)
        p, A, g = num(r[6]), num(r[5]), num(r[7])
        implied = p * 1e3 / (A * 1e-6 * E * 1e3 * t)
        swapped = r[0].startswith(("CSCA", "CSCW"))
        fl = {"PARAM_INFERRED"} if sheet else set()
        nt = "sheet width not found in the text; 50 mm follows from P = A*Ef*tf*bf in the control rows. " if sheet else ""
        if swapped:
            fl.add("SOURCE_ROWS_SWAPPED")
            nt += (f"Pu contradicts the strain and Gf printed in the same row (implied width {implied:.0f} mm instead of 50 mm). Exchanging the Pu values of the "
                   "air (CSCA) and water (CSCW) rows restores 50-51 mm in all four; harmonised load left empty")
        joint("LIU19", "Table 5", i, specimen=r[0], study_id="liu2019", test_setup="single-lap shear", fibre="carbon", frp_form="sheet" if sheet else "plate",
              bc_mm=100, fc_reported_MPa=42.1, fc_type="cylinder", Ef_GPa=E, tf_mm=t, bf_mm=b, Lb_mm=L,
              exposure={"-": "none", "Air": "thermal cycles (air)", "Water": "thermal cycles (water)"}[r[2]], exposure_level=num(r[1]) or None,
              exposure_unit="cycles" if num(r[1]) else None, P_reported_kN=p, P_u_kN=None if swapped else p, P_basis="per bonded face",
              Gf_N_mm=g, eps_f_max_microstrain=A, failure_class={"Concrete": "cohesive in concrete", "Interface": "adhesive/interface"}[r[3]],
              failure_reported=r[3], flags=fl, notes=nt.strip())


def build_yin18():
    FC = {"C30": 35.0, "C40": 46.0, "C50": 57.5}
    for i, r in enumerate(read_psv(RAW / "PMC6213399_table4.psv")[1:], 1):
        grade = ("C30", "C40", "C50")[(i - 1) // 6]
        p = num(r[3])
        joint("YIN18", "Table 4", i, specimen=f"{grade}-{r[1]}", study_id="yin2018", test_setup="single-lap shear", fibre="carbon", frp_form="sheet",
              surface_prep=f"roughness class {r[1]}", bc_mm=80, fc_reported_MPa=FC[grade], Ef_GPa=230, tf_mm=0.167, ffu_MPa=3400, bf_mm=60, Lb_mm=140, Ea_GPa=2.4,
              fa_MPa=38.0, P_reported_kN=p, P_u_kN=p, P_basis="per bonded face", tau_max_MPa=num(r[4]), s_peak_mm=num(r[5]), s_ult_mm=num(r[6]),
              failure_reported=r[2], notes="bond area 60 x 140 mm from article text; concrete grade assigned by row position (merged cells in the source table)")


def build_hej20():
    for i, r in enumerate(read_psv(RAW / "PMC7177933_table1.psv")[1:], 1):
        p, T = num(r[7]), num(r[2])
        joint("HEJ20", "Table 1", i, specimen=r[0], study_id="he2020", test_setup="single-lap shear", fibre="basalt", frp_form="plate", bc_mm=150,
              fc_reported_MPa=32.8, fc_type="cylinder", Ef_GPa=80.45, tf_mm=1.41, ffu_MPa=2440, bf_mm=50, Lb_mm=300, Ea_GPa=3.1, fa_MPa=56.74,
              exposure="service temperature" if T > 15 else "none", exposure_level=T if T > 15 else None, exposure_unit="degC" if T > 15 else None, test_temperature_C=T, P_reported_kN=p, P_u_kN=p,
              P_basis="per bonded face", tau_max_MPa=num(r[5]), s_peak_mm=num(r[6]), Gf_N_mm=num(r[8]), eps_f_max_microstrain=num(r[3]),
              failure_class="cohesive in concrete" if r[10] == "C1" else "adhesive/interface", failure_reported=r[10],
              flags=set() if p else {"NO_RESULT"}, notes="pre-sustained load 0.35 fu" if r[1] == "Yes" else "")


def build_min20():
    for i, r in enumerate(read_psv(RAW / "PMC7142860_table3.psv")[1:], 1):
        st = r[0].startswith("MT")
        p = num(r[1]) if st else None
        joint("MIN20", "Table 3", i, specimen=r[0], study_id="min2020", test_setup="single-lap shear", fibre="carbon", frp_form="plate", bc_mm=150,
              Ef_GPa=170, tf_mm=1.4, ffu_MPa=2450, bf_mm=100, Lb_mm=500, exposure="none" if st else "fatigue", P_reported_kN=p, P_u_kN=p,
              P_basis="per bonded face", fatigue_Pmin_kN=None if st else num(r[3]), fatigue_Pmax_kN=None if st else num(r[5]),
              fatigue_cycles=None if st else num(r[8]), flags={"FC_MISSING"} | (set() if st else {"FATIGUE_TEST"}),
              notes="E and strength printed with exchanged units in the article (170 GPa and 2.45 GPa used)")


def build_don21():
    for i, r in enumerate(read_psv(RAW / "PMC8587106_table2.psv")[1:], 1):
        p, ea = num(r[1]), r[0].startswith("EA")
        joint("DON21", "Table 2", i, specimen=r[0], study_id="dong2021", test_setup="single-lap shear", fibre="carbon", frp_form="sheet",
              anchorage="end anchored" if ea else "none", bc_mm=200, fc_reported_MPa=37, fc_type="cylinder", Ef_GPa=220, tf_mm=0.167, ffu_MPa=2870, bf_mm=50,
              Lb_mm=num(r[0].split("-")[1]), P_reported_kN=p, P_u_kN=p, P_basis="per bonded face", value_type="mean", n_replicates=2,
              failure_class="FRP rupture" if ea else "debonding (unspecified)", failure_reported=r[3], flags={"MEAN_VALUE"} | ({"ANCHORED"} if ea else set()),
              notes=f"ultimate slip {r[2]} mm")


def build_lik18():
    for i, r in enumerate(read_psv(RAW / "PMC5872915_table1.psv")[1:], 1):
        st = r[2] == "Static"
        n = num(r[9])
        joint("LIK18", "Table 1", i, specimen=r[1], study_id="li2018", test_setup="beam-type bond test", fibre="carbon", frp_form="sheet",
              fc_reported_MPa=num(r[6]), fc_type="cube150", Ef_GPa=225, tf_mm=0.111, ffu_MPa=4148, Lb_mm=num(r[8]), Ea_GPa=2.858, fa_MPa=47.2,
              exposure="none" if st else "fatigue", P_reported_kN=num(r[4]) if st else None, P_basis="applied beam load, not the FRP force",
              fatigue_Pmax_kN=None if st else num(r[4]), fatigue_Pmin_kN=None if st else round(num(r[4]) - num(r[5]), 2), fatigue_cycles=None if st else n,
              flags={"LOAD_NOT_INTERFACE_FORCE"} | (set() if st else {"FATIGUE_TEST"}),
              notes=f"bf/bc = {r[7]}; widths not found in the text; cube size assumed 150 mm")


# =========================================================================== BEAMS
FAIL_AKL = {"debonding": "debonding (unspecified)", "ic debonding": "debonding (unspecified)", "end peeling debonding": "debonding (unspecified)",
            "dc": "cohesive in concrete", "debonding in concrete": "cohesive in concrete", "concrete substrate debonding": "cohesive in concrete", "debonding + deep failure in groove": "cohesive in concrete",
            "concrete failure": "concrete failure", "concrete failure + debonding": "concrete failure", "concrete failure (splitting)": "concrete failure", "concrete cone failure": "concrete failure",
            "rupture of cfrp sheet": "FRP rupture", "fracture": "FRP rupture", "rupture": "FRP rupture", "frp rupture": "FRP rupture", "frp fracture": "FRP rupture", "rupture of frp": "FRP rupture", "fracture (manipulation)": "FRP rupture",
            "rupture of frp sheet followed by debonding in concrete": "mixed", "rf-dc": "mixed", "frp rupture-dig": "mixed", "frp rupture-dig-csf": "mixed", "debonding and rupture": "mixed", "dc-frp rupture": "mixed",
            "adhesive delamination": "adhesive/interface", "debonding (interface)": "adhesive/interface", "dig": "adhesive/interface", "debonding at frp-adhesive interface over the grooves": "adhesive/interface",
            "dc-faif": "adhesive/interface", "dc-faif (frp adhesive interface fracture)": "adhesive/interface", "dig (debonding at frp-adhesive interface over the grooves)": "adhesive/interface", "debonding (within adhesive)": "adhesive/interface"}
FIBRE_AKL = {"carbon": "carbon", "cfrp": "carbon", "graphite": "carbon", "glass": "glass", "aramid": "aramid", "basalt": "basalt", "bfrp": "basalt", "polyacetal": "polyacetal",
             "carbon and basalt": "carbon/basalt hybrid", "1c1b": "carbon/basalt hybrid", "1b1c": "carbon/basalt hybrid"}
SETUP_AKL = {"Single-lap shear tests": "single-lap shear", "Double-lap shear tests": "double-lap shear", "Direct tension tests": "direct tension member", "Single pull-push tests": "single-lap shear"}


def build_akl23():
    """University of Auckland compilation, sheet All_dataset. Rows without a load are not ingested."""
    raw = read_psv(RAW / "auckland2026_all_dataset.psv")
    H = {h: k for k, h in enumerate(raw[0])}
    lab = {}
    for r in read_psv(CUR / "auckland_labels.psv")[1:]:
        for i in range(int(r[1]), int(r[2]) + 1):
            lab[i] = (r[0], r[3], r[4])
    for i, r in enumerate(raw[1:], 1):
        g = lambda h: r[H[h]].strip()
        P = num(g("Nd_exp_N"))
        if P is None:
            continue
        label, sid, why = lab[i]
        assert label == g("author")
        if sid == "savoia2006" and not g("test_type"):
            sid = "savoia_rr"  # the 20 round-robin rows are the ones without a test type
        spec, note, rate = g("specimen"), g("notes"), g("loading_rate")
        fl, nt = {"FC_CONVERTED_BY_SOURCE"}, [f"study label in source: {label}"]
        if why:
            nt.append(why)
            fl.add("SOURCE_ATTRIBUTION_CONFLICT")
        P /= 1e3
        kn = num(g("Nd_exp_kN"))
        if kn and abs(P / kn - 1) > .01:
            fl.add("LOAD_COLUMNS_DISAGREE")
            nt.append(f"the source prints {kn} kN in one column and {P * 1e3:.0f} N in the next; the kN column is displaced by one row, the N column agrees with the total loads and with the means published by the same authors")
        setup = SETUP_AKL.get(g("test_type"), "not stated")
        kw = dict(technique="EBR", loading_type="monotonic", exposure="none")
        if re.search(r"EBROG|EBRIG|\bGM\b|roove", f"{g('surface_prep')} {spec} {note}"):
            kw["technique"] = "EBROG"
        if sid == "ohu2013":
            kw["technique"] = "embedded plate"
        m = re.search(r"\u03b1\s*=\s*(-?[\d.]+)", note)
        if sid == "alam2012" or (m and float(m.group(1))):
            kw["loading_type"] = "shear and peeling"
            nt.append(f"peeling angle: tan = {g('tan_theta')}" if sid == "alam2012" else f"angle {m.group(1)} degrees")
        elif rate.startswith("Cyclic"):
            kw["loading_type"] = "cyclic"
        elif "atigue" in note:
            kw.update(loading_type="fatigue", exposure="fatigue")
            fl.add("FATIGUE_TEST")
        elif "Dynamic" in note or (sid == "salimian2019" and rate in ("40", "60")) or (sid == "zhangzh2019" and rate != "200N/s"):
            kw["loading_type"] = "high rate"
        if sid == "carlos2018":
            T = float(re.search(r"is (\d+)", note).group(1))
            kw.update(test_temperature_C=T, **(dict(exposure="service temperature", exposure_level=T, exposure_unit="degC") if T > 15 else {}))
        if sid == "tajmir2019heat":
            T = float(re.search(r"=(\d+)", note).group(1))
            if T > 25:
                kw.update(exposure="fire-damaged concrete", exposure_level=T, exposure_unit="degC peak")
        if sid == "altamimi2015":
            kw["exposure"] = "sustained load, " + {"Lab": "laboratory", "sun": "outdoor", "saline": "saline"}[re.search(r"in (Lab|sun|saline)", note).group(1)]
        if rate and kw["loading_type"] in ("high rate", "cyclic") or sid in ("zhangzh2019", "salimian2019", "yuan2020dyn"):
            nt.append(f"loading rate in source: {rate}")
        Pu, basis = P, "per bonded face"
        if setup == "direct tension member" and sid != "ohu2013":
            Pu, basis = None, "load of the tension member, not the FRP force"
            fl.add("LOAD_NOT_INTERFACE_FORCE")
        elif sid == "ohu2013":
            basis = "half of the member load (the source notes give the total)"
        elif sid == "kanakubo2001" and setup == "double-lap shear":
            basis = "load of the instrumented face of a double-lap joint"
            fl.add("GAUGED_FACE_LOAD")
            nt.append(f"total load of the two faces {note} kN")
        elif sid == "nakaba2001" and setup == "double-lap shear":
            basis = "half of the total load of a double-lap joint"
            fl.add("P_BASIS_DEMONSTRATED")
        elif setup != "single-lap shear":
            basis = "per bonded face (assumed; not stated in source)"
            fl.add("P_BASIS_ASSUMED")
        val = {}
        if "are the means" in why:
            val = dict(value_type="mean", n_replicates=None)
            fl |= {"MEAN_VALUE", "MEAN_OF_LISTED_TESTS"}
        elif sid == "fu2001":
            val = dict(value_type="mean", n_replicates=3)
            fl.add("MEAN_VALUE")
        elif sid == "soares2019":
            val = dict(value_type="mean", n_replicates=4)
            fl.add("MEAN_VALUE")
        Ea = num(g("Ea_MPa"))
        Ef, tf, bf, tm, su, Gf = num(g("Ef_MPa")), num(g("tf_mm")), num(g("bf_mm")), num(g("tau_f_MPa")), num(g("sf_mm")), num(g("Gf_N_mm"))
        nl = num(g("n_layers"))
        if sid == "toutanji2012":  # A-2L-F3-Ep1: two layers; kf = layers x one-ply stiffness, but the thickness printed is that of one ply
            nl, kf = float(re.search(r"(\d)L", spec).group(1)), num(g("kf_GPa_mm"))
            nt.append(f"the source prints {tf} mm; total fibre thickness obtained from its own stiffness column ({kf:g} kN/mm, {nl:.0f} layers)")
            fl.add("PARAM_INFERRED")
            tf = round(kf * 1e3 / Ef, 4)
        if Gf and tm and su and not .8 <= Gf / (tm * su / 2) <= 1.2:
            fl.add("GF_AREA_MISMATCH")
        if Gf and Pu and not .7 <= Pu * 1e3 / (bf * math.sqrt(2 * Ef * tf * Gf)) <= 1.3:
            fl.add("P_GF_MISMATCH")
        f = g("failure_mode").lower()
        if f == "fracture (manipulation)":
            fl.add("INSTALLATION_FAILURE")
        extra = "" if re.fullmatch(r"[\d.]+", note) else note
        rr = joint("AKL23", "All_dataset", i, specimen=spec or f"row {i}", study_id=sid, test_setup=setup, fibre=FIBRE_AKL.get(g("fibre").lower()), n_layers=nl,
              surface_prep=g("surface_prep")[:160] or None, bc_mm=num(g("bc_mm")), fc_reported_MPa=num(g("fc_MPa")), fc_type="cylinder (converted by the source)", Ef_GPa=round(Ef / 1e3, 3), tf_mm=tf,
              ffu_MPa=num(g("ft_FRP_MPa")), bf_mm=bf, Lb_mm=num(g("lf_mm")), Ea_GPa=None if Ea is None else round(Ea / 1e3, 3) if Ea > 50 else Ea, fa_MPa=num(g("ft_a_MPa")), P_reported_kN=round(P, 4), P_basis=basis,
              P_u_kN=None if Pu is None else round(Pu, 4), tau_max_MPa=tm, s_peak_mm=num(g("s1_mm")), s_ult_mm=su, Gf_N_mm=Gf, failure_class=FAIL_AKL[f] if f else None, failure_reported=g("failure_mode") or None,
              flags=fl, notes="; ".join(nt + ([extra] if extra else [])), **kw, **val)
        rr["_label"], rr["_total"] = label, num(note)


def build_akl25():
    """Tests made by the Auckland group itself: first 59 rows of 2501_tests, joints without anchors."""
    for i, r in enumerate(read_psv(RAW / "auckland2026_2501_tests.psv")[1:60], 1):
        assert num(r[8]) == 0
        ok = r[16] == "DB"
        nominal = r[3] in ("20.7", "27.6", "41.4")
        joint("AKL25", "2501_tests", i, specimen=r[0], study_id="auckland2023", test_setup="single-lap shear", fibre="carbon", frp_form="sheet", n_layers=num(r[4]), surface_prep="as specified by the supplier", bc_mm=457.2,
              fc_reported_MPa=num(r[3]), fc_type="cylinder", Ef_GPa=num(r[1]), tf_mm=num(r[6]), ffu_MPa=1363.5, bf_mm=num(r[2]), Lb_mm=num(r[7]), P_reported_kN=num(r[15]), P_u_kN=num(r[15]), P_basis="per bonded face",
              failure_class="debonding (unspecified)" if ok else None, failure_reported=r[16], flags={"PARAM_FROM_TEXT"} | (set() if ok else {"INSTALLATION_FAILURE"}),
              notes="block width and coupon strength from the manuscript FRPRCS-418 distributed with 10.17608/k6.auckland.24190647, which also gives a measured modulus of 105.4 GPa" + ("; concrete strength is the nominal class" if nominal else ""))


def build_zho18():
    spec = (("zhou2018_table1_flexural_failure.psv", "A", "Table 1", "T1"), ("zhou2018_table2_ic_debonding.psv", "B", "Table 2", "T2"),
            ("zhou2018_table3_end_debonding.psv", "C", "Table 3", "T3"))
    for fn, suf, tab, code in spec:
        for i, r in enumerate(read_psv(RAW / fn)[2:], 1):
            if code != "T3":
                k = dict(b=2, h=3, L=4, a=5, d=6, As=7, Asc=8, fy=9, fyc=10, Es=11, Esc=12, fc=13, tf=14, bf=15, Af=16, Ef=17, fu=18, P=21, g=22)
                fc = {"T1": {"a": "CC", "b": "FR"}.get(r[23] if len(r) > 23 else "", None), "T2": "IC"}[code]
                frep = r[23] if code == "T1" else "IC debonding (table title)"
                anc, ld = {"Y": "anchored", "N": "none"}[r[19]], f"{r[20]}-point"
            else:
                k = dict(b=2, h=3, d=4, L=5, a=6, As=8, Asc=9, fy=10, fyc=11, Es=12, Esc=13, fc=14, tf=15, bf=16, Af=17, Ef=18, fu=19, P=26, g=27)
                fc, frep, anc, ld = "PE", "end debonding (table title)", None, None
            v = {a: num(r[c]) for a, c in k.items()}
            fl, nt = set(), f"study label in source: {r[0].strip()}"
            sb = "reported"
            if code == "T1" and v["a"] and abs(v["a"] - v["L"] / 2) <= 3:
                sb = "placeholder L/2"
                fl.add("SHEAR_SPAN_PLACEHOLDER")
            for z in ("tf", "Af"):
                if v[z] == 0:
                    v[z] = None
                    fl.add("ZERO_IN_SOURCE")
            sid = study(code, r[0].strip())
            tech = "EBR"
            if sid == "martin2008":
                tech = "mechanically fastened"
                fl.add("MECHANICALLY_FASTENED")
            beam("ZHO18", tab, i, suffix=suf, specimen=r[1].strip(), study_id=sid, technique=tech, fibre="not stated", anchorage=anc, failure_class=fc,
                 failure_reported=frep, loading=ld, b_mm=v["b"], h_mm=v["h"], d_mm=v["d"], L_mm=v["L"], shear_span_mm=v["a"], shear_span_basis=sb,
                 cutoff_mm=num(r[7]) if code == "T3" else None, As_mm2=v["As"], Asc_mm2=v["Asc"], fy_MPa=v["fy"], fyc_MPa=v["fyc"], Es_GPa=v["Es"],
                 Esc_GPa=v["Esc"], fc_reported_MPa=v["fc"], tf_mm=v["tf"], bf_mm=v["bf"], Af_mm2=v["Af"], Ef_GPa=v["Ef"], ffu_MPa=v["fu"],
                 load_reported_kN=v["P"], gain_percent=v["g"], flags=fl, notes=nt)


def build_cod23():
    lab, i = "", 0
    shifted = {"A6", "B3", "B4", "B5", "B6", "C3", "C4", "C5"}
    for r in read_psv(RAW / "codina2023_table6_beams.psv")[2:]:
        if r[0].startswith("#") or r[0] == "Present study":
            lab = r[0].lstrip("#")
            continue
        i += 1
        bf, tf = [float(x) for x in re.split(r"\s*\u00d7\s*", r[8])]
        P, M, a = num(r[19]), num(r[20]), num(r[2])
        sid = study("CO", lab)
        fl, nt = set(), f"study label in source: {lab}"
        Pt, Mu, mb = P, M, "reported"
        if sid == "maalej2005" and r[0] in shifted:
            fl.add("SOURCE_ROW_SHIFT")
            nt += ("; load and moment are displaced three rows down in the published table (values of A3-A5 are repeated from A6 on); two independent "
                   "compilations agree on the unshifted values, see the canonical record; harmonised load and moment left empty")
            Pt = Mu = mb = None
        elif abs(P / 2 * a / 1e3 / M - 1) > .02:
            fl.add("SOURCE_INTERNAL_CONFLICT")
            nt += f"; printed moment {M} kNm does not match P/2 x shear span = {P / 2 * a / 1e3:.1f} kNm"
        if any(re.search(r"\s2$", r[c]) for c in (12, 13, 14, 15)):
            fl.add("STEEL_PROPERTY_ASSUMED_IN_SOURCE")
        beam("COD23", "Table 6", i, specimen=r[0], study_id=sid, fibre="carbon", frp_form={"P": "pre-cured plate", "W": "wet lay-up sheet"}[r[9]], anchorage="none",
             failure_class="IC", failure_reported="IC debonding (table title)", loading="3-point" if abs(a - num(r[1]) / 2) < 1 else "4-point", b_mm=num(r[3]), h_mm=num(r[4]), d_mm=num(r[5]),
             L_mm=num(r[1]), shear_span_mm=a, shear_span_basis="reported", As_mm2=bars_area(r[6]), Asc_mm2=bars_area(r[7]), fy_MPa=num(r[12]), fyc_MPa=num(r[13]),
             Es_GPa=num(r[14]), Esc_GPa=num(r[15]), fc_reported_MPa=num(r[10]), fc_type="cylinder", ft_MPa=num(r[11]), tf_mm=tf, bf_mm=bf, Af_mm2=round(tf * bf, 2),
             Ef_GPa=num(r[18]), ffu_MPa=num(r[16]), load_reported_kN=P, load_basis="total load", load_basis_evidence="source prints P and M; M = P/2 x shear span",
             P_total_kN=Pt, M_reported_kNm=M, M_u_kNm=Mu, M_basis=mb, flags=fl, notes=nt)


def build_tha21():
    lab, i = "", 0
    for r in read_psv(RAW / "PMC8398469_table2.psv")[2:]:
        if r[0] == r[1]:
            lab = r[0]
            continue
        i += 1
        beam("THA21", "Table 2", i, specimen=r[0], study_id=study("TH", lab), fibre="carbon", frp_form="plate", failure_class="D", failure_reported="debonding (table title)",
             fc_reported_MPa=num(r[1]), fc_type="cylinder", ft_MPa=num(r[2]), b_mm=num(r[4]), h_mm=num(r[5]), shear_span_mm=num(r[6]), shear_span_basis="reported",
             tf_mm=num(r[8]), Ef_GPa=num(r[9]), load_reported_kN=num(r[10]), flags={"INCOMPLETE_SECTION_DATA"},
             notes=f"study label in source: {lab}; tension steel ratio {r[7]}")


def build_two22():
    for i, r in enumerate(read_psv(RAW / "PMC9606864_table2.psv")[3:], 1):
        beam("TWO22", "Table 2", i, specimen=r[1], study_id=study("TW", r[0]), failure_class="IC", failure_reported="IC debonding (article title)", M_reported_kNm=num(r[2]),
             M_u_kNm=num(r[2]), M_basis="reported", flags={"MOMENT_ONLY"}, notes=f"study label in source: {r[0]}; FRP moment contribution {r[3]} kNm")


def build_zhb22():
    t1 = read_psv(RAW / "PMC8912529_table1.psv")[2:]
    t2 = read_psv(RAW / "PMC8912529_table2.psv")[2:]
    t3 = read_psv(RAW / "PMC8912529_table3.psv")[1:]
    for i, (a, b, c) in enumerate(zip(t1, t2, t3), 1):
        V = num(c[1])
        n, dia = num(b[1]), num(b[2])
        beam("ZHB22", "Tables 1-3", i, specimen=a[1], study_id=study("ZB", a[0]), anchorage="none", failure_class="CCS", failure_reported="concrete cover separation (article title)",
             loading="4-point", h_mm=num(a[4]), d_mm=num(a[5]), shear_span_mm=num(a[3]), shear_span_basis="reported", cutoff_mm=num(a[2]), As_mm2=round(n * math.pi * dia ** 2 / 4, 1),
             Asc_mm2=num(b[5]), fy_MPa=num(b[4]), fyc_MPa=num(b[7]), Es_GPa=num(b[3]), Esc_GPa=num(b[6]), fc_reported_MPa=num(a[8]), fc_type="cylinder", ft_MPa=num(a[9]),
             bf_mm=num(b[12]), tf_mm=num(b[13]), Af_mm2=round(num(b[12]) * num(b[13]), 2), Ef_GPa=num(b[14]), ffu_MPa=num(b[15]), load_reported_kN=V,
             load_basis="shear force" if V else None, load_basis_evidence="stated by source (V)" if V else None, P_total_kN=2 * V if V else None, M_u_kNm=round(V * num(a[3]) / 1e3, 2) if V else None,
             M_basis="derived V x shear span" if V else None, flags={"SOURCE_COLUMN_MISLABELLED", "INCOMPLETE_SECTION_DATA"} | (set() if V else {"NO_RESULT"}),
             notes=f"study label in source: {a[0]}; the column headed b_w equals h - c_b, i.e. the effective depth; section width not tabulated")


def build_aln21():
    lup = {r[1]: num(r[5]) for r in read_psv(RAW / "PMC8512576_table1.psv")[1:]}
    st = {r[1]: (r[2], r[3]) for r in read_psv(RAW / "PMC8512576_table1.psv")[1:]}
    for i, r in enumerate(read_psv(RAW / "PMC8512576_table3.psv")[2:], 1):
        P = num(r[2])
        beam("ALN21", "Table 3", i, specimen=r[1], study_id="alnegheimish2021", fibre="carbon", frp_form="wet lay-up sheet", anchorage="none", failure_class={"PEI": "PEI", "CCS": "CCS", "CDC": "CDC"}[r[8]],
             failure_reported=r[8], loading="4-point", b_mm=200, h_mm=400, cutoff_mm=lup[r[1]], As_mm2=402.1, Asc_mm2=157.1, fy_MPa=560, fyc_MPa=500, Es_GPa=205, fc_reported_MPa=35,
             fc_type="cylinder", tf_mm=0.41, bf_mm=150, Af_mm2=61.5, Ef_GPa=230, ffu_MPa=3790, load_reported_kN=P, load_basis="total load", load_basis_evidence="stated by source (failure load; V = P/2)",
             P_total_kN=P, flags={"SHEAR_SPAN_MISSING"}, notes=f"stirrups d{st[r[1]][0]}@{st[r[1]][1]} mm; shear span/depth 2.6 (depth not tabulated)")


def build_bae23():
    G = {"Group 1": (573.2, 200.8, 4.2, (2, 12, 2, 8)), "Group 2": (573.2, 200.8, 5.2, (2, 12, 2, 8)), "Group 3": (586.4, 205.1, 3.7, (2, 10, 2, 6)), "Group 4": (586.4, 205.1, 3.7, (2, 12, 2, 8))}
    t1 = {r[1]: r for r in read_psv(RAW / "PMC9964974_table1.psv")[1:]}
    for i, r in enumerate(read_psv(RAW / "PMC9964974_table5.psv")[1:], 1):
        g = t1[r[1]]
        fy, Es, ft, (n1, d1, n2, d2) = G[r[0]]
        P, T, ns = num(r[4]), num(g[2]), num(g[5])
        ctrl = r[1].startswith("CB")
        beam("BAE23", "Tables 1 and 5", i, specimen=r[1], study_id="baena2023", technique="none (control)" if ctrl else "NSM", fibre=None if ctrl else "carbon", frp_form=None if ctrl else "NSM strip",
             anchorage="none", is_control=ctrl, failure_class={"CC": "CC", "FR": "FR", "ED": "PE"}[r[8]], failure_reported=r[8], loading="4-point", b_mm=140, h_mm=180, L_mm=2200, shear_span_mm=750,
             shear_span_basis="reported", As_mm2=round(n1 * math.pi * d1 ** 2 / 4, 1), Asc_mm2=round(n2 * math.pi * d2 ** 2 / 4, 1), fy_MPa=fy, Es_GPa=Es, fc_reported_MPa=num(g[4]), fc_type="cylinder",
             ft_MPa=ft, tf_mm=None if ctrl else 1.4, bf_mm=None if ctrl else 10 * ns, Af_mm2=None if ctrl else 14 * ns, test_temperature_C=T, condition=f"{T:.0f} degC", load_reported_kN=P, load_basis="total load",
             load_basis_evidence="stated by source", P_total_kN=P, M_u_kNm=round(P / 2 * .75, 2), M_basis="derived P/2 x shear span", gain_percent=None if ctrl else round((num(r[7]) - 1) * 100, 1),
             notes="NSM strips 1.4 x 10 mm; bf_mm is the summed strip depth")


def build_small_beams():
    # Abdalla et al. 2023
    FC = {"SY, CC": "CC", "PD + C, CC": "CCS", "PD": "D", "LPD, RU": "D", "PD + C, AP": "CCS", "PD + C, AP, CC": "CCS"}
    for i, r in enumerate(read_psv(RAW / "PMC10097102_table4.psv")[2:], 1):
        ctrl = r[0] == "CB"
        beam("ABD23", "Table 4", i, specimen=r[0], study_id="abdalla2023", technique="none (control)" if ctrl else "EBR", fibre=None if ctrl else "carbon", frp_form=None if ctrl else "pre-cured plate",
             anchorage="none" if r[0] in ("CB", "S", "F") else ("U-wrap" if r[0] == "S-U" else "spike anchors"), is_control=ctrl, failure_class=FC[r[5]], failure_reported=r[5], loading="4-point", b_mm=120, h_mm=240, d_mm=202,
             As_mm2=157.1, Asc_mm2=100.5, fy_MPa=621, fyc_MPa=618, Es_GPa=182, Esc_GPa=193, tf_mm=None if ctrl else 1.2, bf_mm=None if ctrl else 100, Af_mm2=None if ctrl else 120, Ef_GPa=None if ctrl else 170,
             ffu_MPa=None if ctrl else 3100, load_reported_kN=num(r[2]), load_basis="total load", load_basis_evidence="stated by source", P_total_kN=num(r[2]),
             gain_percent=None if ctrl else round((num(r[2]) / 63.4 - 1) * 100, 1), flags={"SHEAR_SPAN_MISSING", "FC_MISSING"},
             notes="" if ctrl else ("plate length 1690 mm" if r[0] == "F" else "plate length 1000 mm"))
    # Samarakoon et al. 2022
    lab = ""
    for i, r in enumerate(read_psv(RAW / "PMC9821051_table5.psv")[1:], 1):
        lab = r[0].replace(" *", "") or lab
        P = num(r[2])
        ctrl = lab.endswith("_U")
        beam("SAM22", "Table 5", i, specimen=r[1], study_id="samarakoon2022", technique="none (control)" if ctrl else "EBR", fibre=None if ctrl else "carbon", frp_form=None if ctrl else "pre-cured plate", anchorage="none",
             is_control=ctrl, loading="4-point", b_mm=250, h_mm=300, L_mm=2000, shear_span_mm=750, shear_span_basis="reported", As_mm2=339.3, Asc_mm2=157.1, fc_reported_MPa=49, fc_type="cylinder",
             tf_mm=None if ctrl else 1.2, bf_mm=None if ctrl else 50, Af_mm2=None if ctrl else 60, Ef_GPa=None if ctrl else 170, ffu_MPa=None if ctrl else 3100, condition=f"preload {lab.split('_')[0]}",
             load_reported_kN=P, load_basis="total load" if P else None, load_basis_evidence="M printed by source = P/2 x shear span" if P else None, P_total_kN=P, M_u_kNm=round(P / 2 * .75, 2) if P else None,
             M_basis="derived P/2 x shear span" if P else None, flags=set() if P else {"NO_RESULT"}, notes="" if P else f"only the yield load is reported ({r[3]} kN)")
    # Shi et al. 2024
    for i, r in enumerate(read_psv(RAW / "PMC11242579_table3.psv")[1:], 1):
        ctrl = r[0] == "CB"
        n = 0 if ctrl else int(r[0][-1])
        P = num(r[3])
        beam("SHI24", "Table 3", i, specimen=r[0], study_id="shi2024", technique="none (control)" if ctrl else "EBR", fibre=None if ctrl else "basalt", frp_form=None if ctrl else "wet lay-up sheet", anchorage="none", is_control=ctrl,
             loading="4-point", b_mm=150, h_mm=200, L_mm=1400, shear_span_mm=500, shear_span_basis="reported", As_mm2=226.2, Asc_mm2=100.5, fy_MPa=400, fyc_MPa=300, Es_GPa=200, Esc_GPa=210,
             tf_mm=None if ctrl else round(.12 * n, 2), bf_mm=None if ctrl else 100, Af_mm2=None if ctrl else round(12. * n, 1), condition="" if ctrl else ("nanotube-modified epoxy" if "CNT" in r[0] else "neat epoxy"),
             load_reported_kN=P, load_basis="total load", load_basis_evidence="stated by source", P_total_kN=P, M_u_kNm=round(P / 2 * .5, 2), M_basis="derived P/2 x shear span",
             gain_percent=None if ctrl else round((P / 64.65 - 1) * 100, 1), flags={"FC_MISSING"})
    # Hamah-Ali & Qadir 2021
    STR = ["control", "0", "1800", "2400 (yield)", "3000", "4000"]
    for i, r in enumerate(read_psv(RAW / "PMC8717972_table6.psv")[2:], 1):
        ctrl = i == 1
        P = num(r[2])
        beam("HAM21", "Table 6", i, specimen=r[0], study_id="hamahali2021", technique="none (control)" if ctrl else "EBR", fibre=None if ctrl else "carbon", frp_form=None if ctrl else "wet lay-up sheet", anchorage="none", is_control=ctrl,
             failure_class="CC" if ctrl else "D", failure_reported=r[4], b_mm=150, h_mm=250, L_mm=1800, fy_MPa=573, Es_GPa=164, fc_reported_MPa=43, fc_type="cylinder", ft_MPa=3.9, tf_mm=None if ctrl else .166,
             bf_mm=None if ctrl else 150, Af_mm2=None if ctrl else 24.9, Ef_GPa=None if ctrl else 230, ffu_MPa=None if ctrl else 4900, condition="" if ctrl else f"pre-damage {STR[i - 1]} microstrain in steel", load_reported_kN=P,
             load_basis="total load", load_basis_evidence="stated by source", P_total_kN=P, gain_percent=None if ctrl else round((P / 61.6 - 1) * 100, 1), flags={"SHEAR_SPAN_MISSING"})
    # Aziz et al. 2026
    for i, r in enumerate([x for x in read_psv(RAW / "PMC13213025_table5.psv")[2:] if x[0]], 1):
        ctrl = r[0] == "B1-C"
        n = 0 if ctrl else (4 if "4L" in r[0] else 2)
        M = num(r[3])
        beam("AZI26", "Table 5", i, specimen=r[0], study_id="aziz2026", technique="none (control)" if ctrl else "EBR", fibre=None if ctrl else "basalt", frp_form=None if ctrl else "wet lay-up sheet",
             anchorage={"B3-S-2L": "U-wrap", "B6-0.54S-2L-U": "U-wrap", "B7-0.54S-2L-SP75": "spike anchors", "B8-0.54S-2L-SP150": "spike anchors"}.get(r[0], "none"), is_control=ctrl,
             failure_class={"SY + SU": "steel rupture", "D": "D", "SY + R": "FR", "SY + D": "D"}[r[4]], failure_reported=r[4], loading="4-point", b_mm=150, h_mm=350, L_mm=2800, shear_span_mm=1000,
             shear_span_basis="derived from text", tf_mm=None if ctrl else round(.17 * n, 2), Ef_GPa=None if ctrl else 40, ffu_MPa=None if ctrl else 930, M_reported_kNm=M, M_u_kNm=M, M_basis="reported",
             P_total_kN=round(2 * M / 1.0, 1), load_basis="moment reported", load_basis_evidence="P = 2M / shear span", gain_percent=None if ctrl else round((M / 64.1 - 1) * 100, 1), flags={"FC_MISSING"})
    # Darain et al. 2016
    FM = {"FFC": "CC", "FFF": "FR", "CFD": "D"}
    for i, r in enumerate(read_psv(RAW / "PMC6432438_table3.psv")[1:], 1):
        ctrl = r[0] == "CB"
        n = 0 if ctrl else (2 if "P2" in r[0] else 1)
        P = num(r[3])
        beam("DAR16", "Table 3", i, specimen=r[0], study_id="darain2016", technique="none (control)" if ctrl else "EBR + NSM", fibre=None if ctrl else "carbon", frp_form=None if ctrl else "sheet + NSM bar",
             anchorage="U-wrap" if r[0].endswith("A") else "none", is_control=ctrl, failure_class=FM[r[4]], failure_reported=r[4], loading="4-point", b_mm=125, h_mm=250, L_mm=3000, As_mm2=226.2, Asc_mm2=157.1, fy_MPa=529,
             fyc_MPa=521, Es_GPa=200, Esc_GPa=200, fc_reported_MPa=50.1, fc_type="cube100", tf_mm=None if ctrl else round(.17 * n, 2), bf_mm=None if ctrl else 125, Af_mm2=None if ctrl else round(21.25 * n, 2),
             Ef_GPa=None if ctrl else 230, ffu_MPa=None if ctrl else 4900, load_reported_kN=P, load_basis="total load", load_basis_evidence="stated by source", P_total_kN=P,
             gain_percent=None if ctrl else round((P / 39 - 1) * 100, 1), flags={"SHEAR_SPAN_MISSING"},
             notes="" if ctrl else f"sheet properties listed; plus one NSM CFRP bar of {'8' if 'C8' in r[0] else '10'} mm (Ef 165 GPa)")


# =========================================================================== CROSS-SOURCE AUDIT
def near(a, b, tol):
    return a is not None and b is not None and abs(a - b) <= tol * max(abs(a), abs(b), 1e-9)


# studies that report the same experimental series under different references
CLUSTER = {"wang2006": "wang_ww", "wang_ww_2003": "wang_ww", "gao_t_2009": "gao_zhu", "zhu_yp_2010": "gao_zhu", "wen_mc_2008": "wen_wang", "wang_rj_2004": "wen_wang"}


def cluster_of(sid):
    if sid in CLUSTER:
        return CLUSTER[sid]
    row = STUDIES[STUDIES.study_id == sid]
    return row.cluster.iloc[0] if len(row) else AUTO.get(sid, {}).get("cluster", sid)


class Groups:
    """Union-find for duplicate groups."""

    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def join(self, a, b):
        self.p[self.find(b)] = self.find(a)

    def groups(self):
        g = defaultdict(list)
        for x in list(self.p):
            g[self.find(x)].append(x)
        return [sorted(v) for v in g.values() if len(v) > 1]


DUP_LOG: list[dict] = []


PJ = (("bc_mm", .02), ("fc_reported_MPa", .06), ("Ef_GPa", .06), ("tf_mm", .06), ("bf_mm", .02), ("Lb_mm", .02))
# pairs of papers of the same group, or a model paper that reuses tests of others, that list the same specimens
SHARED = [("moghaddas2019a", "moghaddas2019b"), ("mostofinejad2019", "sanginabadi2021"), ("dai2002", "dai2005"), ("ueda1999", "sato2000"), ("tan2002", "lu2004"), ("tan2002", "lu2005"), ("lu2004", "lu2005"),
          ("hosseini2014", "hosseini2013"), ("kamiharako1999", "kamiharako2003"), ("taljsten1994", "taljsten1997"), ("maeda1997", "ueda1999"), ("maeda1997", "sato2000"),
          ("aliahmad2006", "subramaniam2007"), ("tajmir2019groove", "tajmir2019heat"), ("ueda1999", "lu2005"), ("sato2000", "lu2005"), ("yuan2001", "lu2005")]


def agree(x, y):
    return sum(near(x[c], y[c], t) for c, t in PJ)


def joint_key(r):
    return re.sub(r"[^a-z0-9.]", "", str(r["specimen"]).lower())


def explained(x, y):
    """One mismatch is accepted when it is a one-ply thickness printed for n plies, or a modulus within 15 %."""
    return any(near(x["tf_mm"] * n, y["tf_mm"], .02) for n in (2, 3)) or (near(x["tf_mm"], y["tf_mm"], .06) and near(x["Ef_GPa"], y["Ef_GPa"], .15) and not near(x["Ef_GPa"], y["Ef_GPa"], .06))


def pair_up(X, Y, kmin, tol, abs_tol=0., rule=None, shift=0., typical=None):
    """One-to-one pairs of records with the same load; same specimen name first, then the best agreement.

    ``shift`` displaces the loads of X and is used only to estimate how many pairs appear by chance.
    ``typical`` is the usual ratio between the concrete strengths of the two lists, which often differ by a conversion factor:
    among tests with equal loads, the pair closest to that ratio is taken, and then the one that keeps the order of the rows."""
    c = []
    for i, x in enumerate(X):
        for j, y in enumerate(Y):
            d = abs(x["P_reported_kN"] + shift - y["P_reported_kN"])
            if d <= max(tol * x["P_reported_kN"], abs_tol) and x["technique"] == y["technique"]:
                k = agree(x, y)
                if k >= kmin and (rule is None or rule(k, x, y)):
                    f = near(x["fc_reported_MPa"], y["fc_reported_MPa"], .06) if typical else 0
                    far = round(abs(np.log(x["fc_reported_MPa"] / y["fc_reported_MPa"] / typical)) / .05) if typical else 0
                    c.append((joint_key(x) != joint_key(y), f - k, far, round(d / x["P_reported_kN"], 5), abs(i - j), i, j, k))
    a, b, out = set(), set(), []
    for *_, i, j, k in sorted(c):
        if i not in a and j not in b:
            a.add(i)
            b.add(j)
            out.append((X[i], Y[j], k))
    return out


def liu_rule(k, x, y):
    return k == 6 or explained(x, y)


def match_auckland(g):
    A = [r for r in JOINTS if r["source_id"] == "AKL23"]
    single = [r for r in A if "MEAN_OF_LISTED_TESTS" not in r["_flags"]]
    by = defaultdict(list)
    for r in single:
        by[r["study_id"]].append(r)
    H = [r for r in JOINTS if r["source_id"] == "HUA20"]

    def log(x, y, conf, why):
        g.join(x["record_id"], y["record_id"])
        DUP_LOG.append(dict(level="joint", record_a=x["record_id"], record_b=y["record_id"], confidence=conf, evidence=why))

    # (a) one paper listed under two labels
    for sid, L in by.items():
        labels = sorted({r["_label"] for r in L})
        for p, q in itertools.combinations(labels, 2):
            for x, y, k in pair_up([r for r in L if r["_label"] == p], [r for r in L if r["_label"] == q], 5, .0015, .006):
                log(x, y, "certain", f"the source lists the same tests under two labels, {p} and {q}; same load and {k} of 6 parameters")
    # (b) papers that share specimens
    for p, q in SHARED:
        for x, y, k in pair_up(by[p], by[q], 4 if p == "taljsten1994" else 5, .0015, .006):
            log(x, y, "certain" if k == 6 or joint_key(x) == joint_key(y) else "probable", f"two papers with the same authors, or one that reuses the tests of the other; same load and {k} of 6 parameters")
    # (c) Nakaba et al. and Kanakubo et al. 2001: same specimen names, half of the total load
    used = set()
    for x in by["kanakubo2001"]:
        for y in by["nakaba2001"]:
            if y["record_id"] not in used and y["specimen"].rsplit("-", 1)[0] == x["specimen"] and x["_total"] and abs(x["_total"] / 2 - y["P_reported_kN"]) <= .0051:
                used.add(y["record_id"])
                log(y, x, "certain", f"same specimen name; {y['P_reported_kN']} kN is half of the total load of {x['_total']} kN that the source gives for {x['record_id']}")
                break
    assert len(used) == 36
    # ... and the 15 double-lap tests of Wu et al. 2001 are the C5 series of Nakaba et al., rounded to 0.05 kN and with other width and concrete
    W, N, used = [r for r in by["wu2001"] if r["test_setup"] == "double-lap shear"], [r for r in by["nakaba2001"] if r["specimen"].startswith("C5-")], set()
    for x in W:
        y = min((r for r in N if r["record_id"] not in used), key=lambda r: abs(r["P_reported_kN"] - x["P_reported_kN"]))
        assert abs(y["P_reported_kN"] - x["P_reported_kN"]) <= .03
        used.add(y["record_id"])
        x["_flags"].add("PARAMETER_CONFLICT")
        log(y, x, "certain", f"papers with common authors; the 15 loads of the series are equal after rounding to 0.05 kN, but this paper is listed with an FRP {x['bf_mm']:.0f} mm wide instead of {y['bf_mm']:.0f} mm")
    assert len(used) == 15
    for x, y, k in pair_up([r for r in by["wu2001"] if r["test_setup"] == "single-lap shear"], [r for r in by["nakaba2001"] if r["test_setup"] == "not stated"], 5, .0015, .006):
        log(x, y, "certain", f"plate tests listed again under a second paper; same load and {k} of 6 parameters")
    # ... and the 30 DLUT rows of Ren 2003 are the means of 90 tests listed one by one, with three times the FRP thickness
    one = defaultdict(list)
    for r in by["ren2003"]:
        one[r["specimen"].rsplit("-", 1)[0]].append(r)
    means = [r for r in by["ren2003"] if r["specimen"].startswith("DLUT")]
    for x in means:
        t = one["-".join(re.fullmatch(r"DLUT(\d\d)-(\d)([CG])", x["specimen"]).groups())]
        assert len(t) == 3 and abs(np.mean([r["P_reported_kN"] for r in t]) - x["P_reported_kN"]) <= .0051
        x["_flags"] |= {"MEAN_OF_LISTED_TESTS", "MEAN_VALUE", "FRP_THICKNESS_CONFLICT"}
        x.update(value_type="mean", n_replicates=3)
        x["notes"] += f"; mean of {', '.join(r['record_id'] for r in t)}, listed with an FRP {t[0]['tf_mm']} mm thick instead of {x['tf_mm']} mm"
    assert len(means) == 30
    for r in by["ren2003"]:
        if r not in means:
            r["_flags"].add("FRP_THICKNESS_CONFLICT")
            r["notes"] += f"; the source lists this sheet as {r['tf_mm']} mm thick here and as {r['tf_mm'] * 3:.3f} mm in the rows that give the means of its tests (one or three plies)"
    for p, q in (("24s1", "30-4-G-1"), ("24s2", "30-4-G-3"), ("24s3", "30-4-G-2")):
        x, y = (next(r for r in by["ren2003"] if r["specimen"] == k) for k in (q, p))
        assert x["P_reported_kN"] == y["P_reported_kN"]
        log(x, y, "certain", "reference specimens of one series listed again in another series of the same study; same load, geometry and materials")
    # (d) the compilation of Huang et al. against the one of Auckland
    left = []
    for sid in sorted({r["study_id"] for r in H}):
        X = [r for r in H if r["study_id"] == sid]
        Y = [r for r in A if r["study_id"] == sid and (sid not in ("kanakubo2001", "ren2003") or "MEAN_OF_LISTED_TESTS" in r["_flags"])]
        P = pair_up(X, Y, 3, 0., .0051)  # equal loads first, rounded ones afterwards
        q = float(np.median([x["fc_reported_MPa"] / y["fc_reported_MPa"] for x, y, _ in P])) if P else None
        P = pair_up(X, Y, 3, 0., .0051, typical=q)
        a, b = {x["record_id"] for x, *_ in P}, {y["record_id"] for _, y, _ in P}
        P += pair_up([r for r in X if r["record_id"] not in a], [r for r in Y if r["record_id"] not in b], 3, .006, .051, typical=q)
        for x, y, k in P:
            log(y, x, "certain" if k >= 5 else "probable", f"same study in both compilations; same load and {k} of 6 parameters")
            if sid in ("kanakubo2001", "ren2003"):
                x["_flags"] |= {"MEAN_OF_LISTED_TESTS", "MEAN_VALUE"}
                x["notes"] += "; mean of specimens of the same study, which AKL23 lists one by one"
        done = {x["record_id"] for x, *_ in P}
        left += [r for r in X if r["record_id"] not in done]
    near_ = ("kamiharako1999", "lu2005", "sato2000", "taljsten1997", "adhikary2001")
    for x, y, k in pair_up(left, [r for s in near_ for r in by[s]], 5, .003):
        log(y, x, "certain" if k == 6 else "probable", f"same tests listed under a related paper; same load and {k} of 6 parameters")
    # (e) unreferenced records of Liu and Liang traced to a referenced test
    L = [r for r in JOINTS if r["source_id"] == "LIU25"]
    P = pair_up(L, A, 5, 0., .0051, liu_rule)
    done = {x["record_id"] for x, *_ in P}
    P += pair_up([r for r in L if r["record_id"] not in done], H, 5, .004, 0., liu_rule)
    for x, y, k in P:
        x["study_id"] = y["study_id"]
        x["_flags"].discard("NO_PRIMARY_REFERENCE")
        x["_flags"].add("REFERENCE_RECOVERED")
        if not near(x["tf_mm"], y["tf_mm"], .06):
            x["_flags"].add("FRP_THICKNESS_CONFLICT")
            x["notes"] = f"thickness {x['tf_mm']} mm here, {y['tf_mm']} mm in {y['record_id']}: one-ply thickness probably printed for a multi-ply joint"
        log(y, x, "certain" if k == 6 else "probable", f"load and {k} of 6 parameters coincide; primary reference recovered")
    # (f) the articles that are also in the compilation
    for x, y, k in pair_up([r for r in JOINTS if r["source_id"] == "SOA19"], by["soares2019"], 4, .01):
        log(x, y, "certain", f"same article; same load and {k} of 6 parameters")


def joint_conflicts(groups):
    """Differences between compilations for the same test. Stiffness Ef*tf is compared, not thickness alone."""
    byid = {r["record_id"]: r for r in JOINTS}
    out = []
    for grp in groups.groups():
        R = [byid[i] for i in grp]
        for x, y in itertools.product([r for r in R if r["source_id"] == "HUA20"], [r for r in R if r["source_id"] == "AKL23"]):
            if x["study_id"] != y["study_id"] or ("MEAN_VALUE" in x["_flags"]) != ("MEAN_VALUE" in y["_flags"]):
                continue
            kx, ky = x["Ef_GPa"] * x["tf_mm"], y["Ef_GPa"] * y["tf_mm"]
            # the thickness of these two studies is settled: a second paper of the same tests, and the number of plies in the source notes
            settled = x["study_id"] in ("nakaba2001", "pham2007")
            for name, a, b, t, flag in (("fc_reported_MPa", x["fc_reported_MPa"], y["fc_reported_MPa"], .06, "FC_CONFLICT"), ("Ef_tf_kN_mm", kx, ky, .06, "FRP_THICKNESS_CONFLICT"),
                                        ("bc_mm", x["bc_mm"], y["bc_mm"], .02, "PARAMETER_CONFLICT"), ("bf_mm", x["bf_mm"], y["bf_mm"], .02, "PARAMETER_CONFLICT"), ("Lb_mm", x["Lb_mm"], y["Lb_mm"], .02, "PARAMETER_CONFLICT")):
                if not near(a, b, t):
                    x["_flags"].add(flag)
                    if not (settled and flag == "FRP_THICKNESS_CONFLICT"):
                        y["_flags"].add(flag)
                    out.append(dict(level="joint", study_id=y["study_id"], specimen=y["specimen"], variable=name, record_a=y["record_id"], value_a=round(b, 3), record_b=x["record_id"], value_b=round(a, 3), ratio_b_a=round(a / b, 3)))
    return out


def far_from_model():
    """Studies whose median load is more than 2.5 times away from Chen & Teng (2001): some dimension or load is probably mis-entered."""
    by = defaultdict(list)
    for r in JOINTS:
        if r["source_id"] == "AKL23" and r["technique"] == "EBR" and r["loading_type"] == "monotonic" and r["exposure"] == "none" and r["P_u_kN"]:
            p = float(chen_teng_2001(r["fc_cyl_MPa"], r["Ef_GPa"], r["tf_mm"], r["bf_mm"], r["bc_mm"], r["Lb_mm"])[0])
            by[r["study_id"]].append((r["P_u_kN"] / p, r))
    for v in by.values():
        if len(v) >= 5 and not .4 <= np.median([a for a, _ in v]) <= 2.5:
            for a, r in v:
                r["_flags"].add("FAR_FROM_MODEL")
                r["notes"] += f"; load {a:.2f} times the Chen and Teng (2001) mean prediction"


def identical_rows():
    seen = defaultdict(list)
    for r in JOINTS:
        if r["source_id"] in ("AKL23", "AKL25") and "MEAN_OF_LISTED_TESTS" not in r["_flags"]:
            seen[(r["_label"] if "_label" in r else "", r["study_id"], *(r[c] for c, _ in PJ), r["P_reported_kN"], r["technique"], r["loading_type"], r["exposure"], r["exposure_level"])].append(r)
    for v in seen.values():
        if len(v) > 1:
            for r in v:
                r["_flags"].add("IDENTICAL_ROW_IN_STUDY")


def match_joints():
    g = Groups()
    by = defaultdict(list)
    for r in JOINTS:
        if r["source_id"] == "HUA20":
            by[r["study_id"]].append(r)
    # (1) the same paper cited twice under given and family name
    a = [r for r in by["adhikary2001"] if "Adhikary" in r["notes"]]
    b = [r for r in by["adhikary2001"] if "Bimal" in r["notes"]]
    for x, y in zip(a, b):
        assert near(x["P_reported_kN"], y["P_reported_kN"], .005)
        g.join(x["record_id"], y["record_id"])
        DUP_LOG.append(dict(level="joint", record_a=x["record_id"], record_b=y["record_id"], confidence="certain", evidence="same paper entered under the author's family name and given name; same geometry and loads"))
    # (2) sequences of >=3 consecutive equal loads in papers that share authors
    A, B = by["nakaba2001"], by["wu2001"]
    used = set()
    for i, j in itertools.product(range(len(A)), range(len(B))):
        if (i, j) in used:
            continue
        k = 0
        while i + k < len(A) and j + k < len(B) and abs(A[i + k]["P_reported_kN"] - B[j + k]["P_reported_kN"]) <= .051:
            used.add((i + k, j + k))
            k += 1
        if k >= 3:
            for m in range(k):
                g.join(A[i + m]["record_id"], B[j + m]["record_id"])
                DUP_LOG.append(dict(level="joint", record_a=A[i + m]["record_id"], record_b=B[j + m]["record_id"], confidence="probable",
                                    evidence=f"sequence of {k} consecutive identical loads in two papers with common authors; width, thickness and modulus entered differently"))
    # (3) same group, same geometry and same load
    for s1, s2 in (("maeda1997", "ueda1999"), ("ueda1999", "lu2004")):
        for x, y in itertools.product(by[s1], by[s2]):
            if near(x["P_reported_kN"], y["P_reported_kN"], .002) and all(near(x[c], y[c], t) for c, t in (("bf_mm", .01), ("Lb_mm", .02), ("tf_mm", .05), ("Ef_GPa", .05), ("bc_mm", .01))):
                g.join(x["record_id"], y["record_id"])
                DUP_LOG.append(dict(level="joint", record_a=x["record_id"], record_b=y["record_id"], confidence="probable", evidence="same geometry, FRP and load; only the concrete strength differs"))
    t = [r for r in by["taljsten1994"]]
    for x, y in itertools.combinations(t, 2):
        if x["notes"] != y["notes"] and near(x["P_reported_kN"], y["P_reported_kN"], .002) and near(x["Lb_mm"], y["Lb_mm"], .05):
            g.join(x["record_id"], y["record_id"])
            DUP_LOG.append(dict(level="joint", record_a=x["record_id"], record_b=y["record_id"], confidence="probable", evidence="same thesis entered under two spellings; same load and bond length"))
    match_auckland(g)
    return g


def match_beams():
    g = Groups()
    cl = defaultdict(list)
    for r in BEAMS:
        cl[cluster_of(r["study_id"])].append(r)
    prefix = {("esfahani2007", "b3"): "b312d2l15"}
    for c, rows in cl.items():
        for x, y in itertools.combinations(rows, 2):
            same_table = x["source_id"] == y["source_id"] and x["source_table"] == y["source_table"]
            if same_table and x["study_id"] == y["study_id"]:
                continue
            kx, ky = (prefix.get((c, specimen_key(r["specimen"])), specimen_key(r["specimen"])) for r in (x, y))
            if c == "fanning2001":
                kx, ky = kx.lstrip("bf"), ky.lstrip("bf")
            if c == "kotynia":  # 'B-08S' and 'B-08/s' are different beams: keep the slash
                kot = {"b08/m": "b08m", "b08/s2": "b08s"}
                kx, ky = (kot.get(k, k) for k in (re.sub(r"[\s-]", "", r["specimen"].lower()) for r in (x, y)))
            if kx != ky:
                continue
            geo = [near(x[p], y[p], .06) for p in ("b_mm", "h_mm") if x[p] and y[p]]
            if geo and not all(geo):
                continue
            q = x["load_reported_kN"] / y["load_reported_kN"] if x["load_reported_kN"] and y["load_reported_kN"] else None
            if x["study_id"] != y["study_id"] and q and min(abs(q - f) / f for f in (.25, .5, 1, 2, 4)) > .04:
                continue  # same naming scheme in two papers of one group, but another test
            g.join(x["record_id"], y["record_id"])
            who = "same study and specimen name" if x["study_id"] == y["study_id"] else f"same specimen name in {x['study_id']} and {y['study_id']}"
            alias = c == "kotynia" and "B-08/S2" in (x["specimen"], y["specimen"])  # name differs; same section, strip and span, half load within 2-4 %
            if alias:
                who = f"equivalent specimen in {x['study_id']} and {y['study_id']} (name differs)"
            DUP_LOG.append(dict(level="beam", record_a=x["record_id"], record_b=y["record_id"], confidence="certain" if geo and not alias else "probable",
                                evidence=who + (", same section" if geo else "") + (f"; reported loads in ratio {q:.2f}" if q else "")))
    # one beam entered under two different studies: same name, section, steel, concrete and FRP, loads in ratio 1, 2 or 4
    Z = [r for r in BEAMS if r["source_id"] == "ZHO18"]
    for x, y in itertools.combinations(Z, 2):
        if x["study_id"] == y["study_id"] or g.find(x["record_id"]) == g.find(y["record_id"]) or specimen_key(x["specimen"]) != specimen_key(y["specimen"]):
            continue
        q = x["load_reported_kN"] / y["load_reported_kN"]
        if min(abs(q - f) / f for f in (.25, .5, 1, 2, 4)) <= .005 and all(near(x[c], y[c], t) for c, t in (("b_mm", .01), ("h_mm", .01), ("L_mm", .01), ("As_mm2", .01), ("fc_reported_MPa", .03), ("tf_mm", .01), ("bf_mm", .01))):
            g.join(x["record_id"], y["record_id"])
            DUP_LOG.append(dict(level="beam", record_a=x["record_id"], record_b=y["record_id"], confidence="certain" if len(specimen_key(x["specimen"])) >= 3 else "probable",
                                evidence=f"same specimen name, section, steel, concrete and FRP entered under two studies; reported loads in ratio {q:.2f}"))
    return g


# --------------------------------------------------------------------------- load convention
def m_steel(r):
    if None in (r["As_mm2"], r["fy_MPa"], r["d_mm"], r["b_mm"], r["fc_cyl_MPa"]):
        return None
    T = r["As_mm2"] * r["fy_MPa"]
    return T * (r["d_mm"] - T / (.85 * r["fc_cyl_MPa"] * r["b_mm"]) / 2) / 1e6


def m_frp(r):
    if None in (r["As_mm2"], r["fy_MPa"], r["d_mm"], r["b_mm"], r["h_mm"], r["fc_cyl_MPa"], r["Ef_GPa"], r["tf_mm"], r["Af_mm2"], r["ffu_MPa"]):
        return None
    lim = .9 * r["ffu_MPa"] / (r["Ef_GPa"] * 1e3)
    eps = lim if r["failure_class"] == "FR" else min(.41 * math.sqrt(r["fc_cyl_MPa"] / (r["Ef_GPa"] * 1e3 * r["tf_mm"])), lim)
    T, F = r["As_mm2"] * r["fy_MPa"], r["Af_mm2"] * r["Ef_GPa"] * 1e3 * eps
    x = (T + F) / (.85 * r["fc_cyl_MPa"] * r["b_mm"]) / 2
    return (T * (r["d_mm"] - x) + F * (r["h_mm"] - x)) / 1e6


HALF, TOTAL = "half of total load (shear force)", "total load"


def strain_use(r, M):
    """Back-calculated FRP strain at moment M divided by the FRP rupture strain (inf if not reachable)."""
    if None in (r["b_mm"], r["h_mm"], r["d_mm"], r["As_mm2"], r["fy_MPa"], r["fc_cyl_MPa"], r["Af_mm2"], r["Ef_GPa"], r["ffu_MPa"]) or r["_flags"] & {"GEOMETRY_IMPOSSIBLE"}:
        return None
    Es = r["Es_GPa"] if r["Es_GPa"] and 150 <= r["Es_GPa"] <= 235 else 200.0
    e = frp_strain_at_moment(M, r["b_mm"], r["h_mm"], r["d_mm"], r["As_mm2"], r["fy_MPa"], Es, r["fc_cyl_MPa"], r["Af_mm2"], r["Ef_GPa"])[0]
    return e / (r["ffu_MPa"] / r["Ef_GPa"] / 1e3) if e == e else math.inf


def two_bounds(rows, ratio):
    """Load meaning when no control beam is available.

    Upper bound: the FRP cannot exceed its rupture strain. Lower bound (IC debonding only): the
    strengthened beam does not fail below 0.9 x the capacity of the unstrengthened section.
    """
    ok, txt = {}, []
    rows = [r for r in rows if "GEOMETRY_IMPOSSIBLE" not in r["_flags"]]
    if not rows:
        return None, "section data not usable"
    for name, f in ((TOTAL, 1.), (HALF, 2.)):
        M = [f * r["load_reported_kN"] / 2 * r["shear_span_mm"] / 1e3 for r in rows]
        u = [x for x in (strain_use(r, m) for r, m in zip(rows, M)) if x is not None]
        q = [m / m_steel(r) for r, m in zip(rows, M) if m_steel(r)]
        u, q = (float(np.median(v)) if v else None for v in (u, q))
        ok[name] = (u is None or u <= 1.1) and (name != TOTAL or rows[0]["failure_class"] != "IC" or q is None or q >= .9)
        txt.append(f"if {name.split(' (')[0]}: FRP at {'>3' if u is None or u > 3 else f'{u:.2f}'} of rupture strain, {q:.2f} of unstrengthened capacity" if q else "")
    name = None
    if ok[TOTAL] and not ok[HALF]:
        name = TOTAL
    elif ok[HALF] and not ok[TOTAL]:
        name = HALF
    elif ok[TOTAL] and ok[HALF]:
        name = TOTAL if .85 <= ratio <= 1.5 else HALF if .42 <= ratio <= .60 else None
    return name, "; ".join(t for t in txt if t)


FACTOR = {"total load": 1., "half of total load (shear force)": 2., "quarter of total load": 4.}
LOAD_LOG: list[dict] = []


def recover_shear_spans():
    """Table 1 of ZHO18 prints L/2-2 mm as shear span; recover it from the same study elsewhere."""
    ref = defaultdict(set)
    for r in BEAMS:
        if r["shear_span_basis"] == "reported" and r["L_mm"]:
            ref[(cluster_of(r["study_id"]), round(r["L_mm"], -1))].add(round(r["shear_span_mm"] / 5) * 5)
    for r in BEAMS:
        if r["shear_span_basis"] != "placeholder L/2":
            continue
        a = ref.get((cluster_of(r["study_id"]), round(r["L_mm"], -1)), set())
        if len(a) == 1:
            r["shear_span_mm"], r["shear_span_basis"] = float(next(iter(a))), "recovered from same study"
        else:
            r["shear_span_mm"], r["shear_span_basis"] = None, "not usable (source prints L/2)"


def infer_load_basis(groups):
    byid = {r["record_id"]: r for r in BEAMS}
    known_total, known_M = {}, {}
    for r in BEAMS:
        if r["source_id"] in ("COD23", "ZHB22") and r["P_total_kN"]:
            known_total[r["record_id"]] = r["P_total_kN"]
        if r["source_id"] == "TWO22":
            known_M[r["record_id"]] = r["M_u_kNm"]
    indep = {}
    for grp in groups.groups():
        for i in grp:
            r = byid[i]
            if r["source_id"] not in ("ZHO18", "THA21") or not r["load_reported_kN"]:
                continue
            for j in grp:
                if j in known_total:
                    q = known_total[j] / r["load_reported_kN"]
                    for name, f in FACTOR.items():
                        if near(q, f, .03):
                            indep.setdefault(i, (name, f"independent source {j}: P = {known_total[j]:.1f} kN"))
                if j in known_M and r["shear_span_mm"]:
                    q = 2 * known_M[j] / (r["load_reported_kN"] * r["shear_span_mm"] / 1e3)
                    for name, f in FACTOR.items():
                        if near(q, f, .03):
                            indep.setdefault(i, (name, f"independent source {j}: M = {known_M[j]:.1f} kNm"))
    # equilibrium, by study and shear span
    grp = OrderedDict()
    for r in BEAMS:
        if r["source_id"] == "ZHO18" and r["load_reported_kN"]:
            grp.setdefault((r["source_table"], r["study_id"], round(r["shear_span_mm"] or 0, -1)), []).append(r)
    for (tab, sid, a), rows in grp.items():
        q_ctrl, q_str = [], []
        for r in rows:
            if not r["shear_span_mm"]:
                continue
            m1, m0 = m_frp(r), m_steel(r)
            Mtot = r["load_reported_kN"] / 2 * r["shear_span_mm"] / 1e3
            if m1:
                q_str.append(Mtot / m1)
            if m0 and r["gain_percent"] is not None and r["gain_percent"] > -50:
                q_ctrl.append(Mtot / (1 + r["gain_percent"] / 100) / m0)
        c = float(np.median(q_ctrl)) if q_ctrl else None
        s = float(np.median(q_str)) if q_str else None
        name = None
        ev = ""
        if c is not None:
            name = "total load" if .85 <= c <= 1.6 else "half of total load (shear force)" if .42 <= c <= .70 else "quarter of total load" if .20 <= c <= .30 else None
            ev = f"equilibrium of the control beam: ratio {c:.2f}"
        elif s is not None:
            name, ev = two_bounds([r for r in rows if r["shear_span_mm"]], s)
            ev = f"bounds on the strengthened beam: {ev}; ratio {s:.2f}"
        rule2 = two_bounds([r for r in rows if r["shear_span_mm"]], s)[0] if s is not None else None
        ind = [indep[r["record_id"]] for r in rows if r["record_id"] in indep]
        names = {x[0] for x in ind}
        if len(names) == 1:
            iname = names.pop()
            conf = "independent source" + ("" if name is None else (" + equilibrium" if iname == name else " (equilibrium disagrees)"))
            basis, evid = iname, conf + (f"; {ev}" if ev else "") + f"; {ind[0][1]}"
        elif name:
            basis, evid = name, "inferred, " + ev
        else:
            basis, evid = "unresolved", ev or "no usable shear span"
        LOAD_LOG.append(dict(source_table=f"ZHO18 {tab}", study_id=sid, shear_span_mm=a or None, n=len(rows), ratio_control=c, ratio_strengthened=s, load_basis=basis, evidence=evid,
                             rule_control_beam=(TOTAL if .85 <= c <= 1.6 else HALF if .42 <= c <= .70 else "quarter of total load" if .20 <= c <= .30 else "unresolved") if c is not None else None,
                             rule_two_bounds=rule2 or "unresolved", independent=";".join(sorted({x[0] for x in ind})) or None))
        for r in rows:
            b_, e_ = (indep[r["record_id"]] if r["record_id"] in indep else (basis, evid))
            r["load_basis"], r["load_basis_evidence"] = b_, e_
            r["load_basis_grade"] = None if b_ == "unresolved" else "A" if r["record_id"] in indep else "B" if e_.startswith("independent") or c is not None else "C"
            if b_ == "unresolved":
                r["_flags"].add("LOAD_BASIS_UNRESOLVED")
                continue
            if r["record_id"] not in indep and not evid.startswith("independent"):
                r["_flags"].add("LOAD_BASIS_INFERRED")
            r["P_total_kN"] = round(r["load_reported_kN"] * FACTOR[b_], 2)
            if r["shear_span_mm"]:
                r["M_u_kNm"] = round(r["P_total_kN"] / 2 * r["shear_span_mm"] / 1e3, 2)
                r["M_basis"] = "derived P/2 x shear span"
    # THA21: compare with resolved duplicates, study by study
    st = defaultdict(list)
    for grp_ in groups.groups():
        for i in grp_:
            if byid[i]["source_id"] != "THA21":
                continue
            for j in grp_:
                o = byid[j]
                if o["source_id"] != "THA21" and o["P_total_kN"]:
                    st[byid[i]["study_id"]].append((o["P_total_kN"] / byid[i]["load_reported_kN"], j))
    for r in BEAMS:
        if r["source_id"] != "THA21":
            continue
        q = st.get(r["study_id"])
        if q:
            m = float(np.median([x[0] for x in q]))
            nm = next((n for n, f in FACTOR.items() if near(m, f, .06)), None)
            if nm:
                r["load_basis_grade"] = "A"
                r["load_basis"], r["load_basis_evidence"] = nm, f"compared with {q[0][1]} (ratio {m:.2f})"
                r["P_total_kN"] = round(r["load_reported_kN"] * FACTOR[nm], 2)
                r["M_u_kNm"], r["M_basis"] = round(r["P_total_kN"] / 2 * r["shear_span_mm"] / 1e3, 2), "derived P/2 x shear span"
                continue
        r["load_basis"], r["load_basis_evidence"] = "unresolved", "no counterpart in another source"
        r["_flags"].add("LOAD_BASIS_UNRESOLVED")
    for sid in sorted({r["study_id"] for r in BEAMS if r["source_id"] == "THA21"}):
        rr = [r for r in BEAMS if r["source_id"] == "THA21" and r["study_id"] == sid]
        LOAD_LOG.append(dict(source_table="THA21 Table 2", study_id=sid, shear_span_mm=None, n=len(rr), ratio_control=None, ratio_strengthened=None, load_basis=rr[0]["load_basis"], evidence=rr[0]["load_basis_evidence"]))


def open_subset(df):
    """Records under CC BY 4.0 only, with one canonical record per group chosen again inside the subset."""
    d = df[df.licence == "CC-BY-4.0"].copy()
    for _, x in d[d.duplicate_group.notna()].groupby("duplicate_group"):
        if not x.is_canonical.any() and not x["flags"].str.contains("MEAN_OF_LISTED_TESTS").all():
            bad = x["flags"].map(lambda f: bool(set(f.split(";")) & ERR))
            best = x.assign(_e=bad, _p=x.source_id.map(PRIORITY).fillna(1), _n=-x.notna().sum(axis=1)).sort_values(["_e", "_p", "_n", "record_id"]).index[0]
            d.loc[best, "is_canonical"] = True
    return d


PRIORITY = {"COD23": 1, "BAE23": 1, "AKL23": 2, "ZHO18": 2, "HUA20": 3, "THA21": 3, "ZHB22": 4, "TWO22": 5, "LIU25": 6}
ERR = {"SOURCE_ROW_SHIFT", "SOURCE_ROWS_SWAPPED", "GEOMETRY_IMPOSSIBLE"}


def assign_groups(groups, store, prefix):
    byid = {r["record_id"]: r for r in store}
    for r in store:
        r["is_canonical"] = "MEAN_OF_LISTED_TESTS" not in r["_flags"]
    order = sorted(groups.groups(), key=lambda g: g[0])
    for n, grp in enumerate(order, 1):
        def rank(i):
            r = byid[i]
            return ("MEAN_OF_LISTED_TESTS" in r["_flags"], bool(r["_flags"] & ERR), "STRESS_ABOVE_STRENGTH" in r["_flags"] and r["source_id"] == "AKL23", "GAUGED_FACE_LOAD" in r["_flags"], "PARAMETER_CONFLICT" in r["_flags"] and r["study_id"] == "wu2001", PRIORITY.get(r["source_id"], 1), "LOAD_BASIS_UNRESOLVED" in r["_flags"], -sum(v is not None for v in r.values()), i)
        best = min(grp, key=rank)
        for i in grp:
            byid[i]["duplicate_group"] = f"{prefix}{n:03d}"
            byid[i]["is_canonical"] = i == best and "MEAN_OF_LISTED_TESTS" not in byid[i]["_flags"]
            byid[i]["_flags"].add("DUPLICATE")


def beam_conflicts(groups):
    byid = {r["record_id"]: r for r in BEAMS}
    out = []
    for r in BEAMS:
        if r["load_basis"] in ("total load", "shear force", "moment reported") and not r["load_basis_grade"]:
            r["load_basis_grade"] = "A"  # stated by the source
    for grp in groups.groups():  # one beam listed in two tables with different failure modes
        z = [byid[i] for i in grp if byid[i]["source_id"] == "ZHO18"]
        if len({r["failure_class"] for r in z}) > 1:
            for r in z:
                r["_flags"].add("FAILURE_MODE_CONFLICT")
    for grp in groups.groups():
        v = [(i, byid[i]["M_u_kNm"]) for i in grp if byid[i]["M_u_kNm"]]
        for (i, a), (j, b) in itertools.combinations(v, 2):
            if not near(a, b, .05):
                byid[i]["_flags"].add("VALUE_CONFLICT")
                byid[j]["_flags"].add("VALUE_CONFLICT")
                out.append(dict(study_id=byid[i]["study_id"], specimen=byid[i]["specimen"], variable="M_u_kNm", record_a=i, value_a=a, record_b=j, value_b=b, ratio_b_a=round(b / a, 3)))
    return out


def frp_stress_check():
    for r in JOINTS:
        if None in (r["P_u_kN"], r["bf_mm"], r["tf_mm"]):
            continue
        s = r["P_u_kN"] * 1e3 / (r["bf_mm"] * r["tf_mm"])
        if r["ffu_MPa"] and s > 1.10 * r["ffu_MPa"]:
            r["_flags"].add("STRESS_ABOVE_STRENGTH")
        if r["Ef_GPa"] and s / (r["Ef_GPa"] * 1e3) > .02:
            r["_flags"].add("STRAIN_ABOVE_2_PERCENT")


def strain_check():
    """Flag beams whose failure moment would need the FRP strained beyond rupture."""
    for r in BEAMS:
        if r["M_u_kNm"] and r["technique"] == "EBR":
            u = strain_use(r, r["M_u_kNm"])
            if u is not None and u > 1.1:
                r["_flags"].add("FRP_BEYOND_RUPTURE")


def beam_plausibility():
    """Physical checks on the published section data; values are kept, the record is flagged."""
    for r in BEAMS:
        f = r["_flags"]
        if r["d_mm"] and r["h_mm"] and r["d_mm"] >= r["h_mm"]:
            f.add("GEOMETRY_IMPOSSIBLE")
        if r["technique"] != "NSM" and r["bf_mm"] and r["b_mm"] and r["bf_mm"] > 1.001 * r["b_mm"]:
            f.add("FRP_WIDER_THAN_BEAM")
        if r["technique"] != "NSM" and r["Af_mm2"] and r["bf_mm"] and r["tf_mm"] and not near(r["Af_mm2"], r["bf_mm"] * r["tf_mm"], .05):
            f.add("FRP_AREA_MISMATCH")
        if r["Es_GPa"] and not 150 <= r["Es_GPa"] <= 235:
            f.add("STEEL_MODULUS_OUT_OF_RANGE")
        if r["ffu_MPa"] and r["Ef_GPa"] and not .003 <= r["ffu_MPa"] / (r["Ef_GPa"] * 1e3) <= .035:
            f.add("FRP_STRAIN_OUT_OF_RANGE")


# =========================================================================== MAIN
def main():
    for f in (build_hua20, build_liu25, build_wan26, build_guo20, build_men20, build_liu22, build_gon21, build_soa19, build_liu19, build_yin18, build_hej20, build_min20, build_don21, build_lik18, build_akl23, build_akl25):
        f()
    for f in (build_cod23, build_zho18, build_tha21, build_two22, build_zhb22, build_aln21, build_bae23, build_small_beams):
        f()
    beam_plausibility()
    recover_shear_spans()
    gj, gb = match_joints(), match_beams()
    infer_load_basis(gb)
    strain_check()
    frp_stress_check()
    assign_groups(gj, JOINTS, "DJ")
    assign_groups(gb, BEAMS, "DB")
    far_from_model()
    conflicts = [dict(level="beam", **c) for c in beam_conflicts(gb)] + joint_conflicts(gj)
    identical_rows()
    OUT.mkdir(parents=True, exist_ok=True)

    def table(store, cols):
        for r in store:
            r["flags"] = ";".join(sorted(r.pop("_flags")))
        df = pd.DataFrame(store)[cols]
        for c in df.columns:
            if df[c].dtype == object and df[c].map(lambda v: v is None or isinstance(v, (int, float))).all():
                df[c] = pd.to_numeric(df[c])
        return df

    J, B = table(JOINTS, J_COLS), table(BEAMS, B_COLS)
    J.to_csv(OUT / "joints.csv", index=False)
    B.to_csv(OUT / "beams.csv", index=False)
    (OUT / "open").mkdir(exist_ok=True)
    for name, X in (("joints", J), ("beams", B)):
        open_subset(X).to_csv(OUT / "open" / f"{name}.csv", index=False)

    # studies table: curated + automatic + own programmes of the article sources
    own = {"wang2026": "WAN26", "guo2020": "GUO20", "mensah2020": "MEN20", "liu2022": "LIU22", "gong2021": "GON21", "soares2019": "SOA19", "liu2019": "LIU19", "yin2018": "YIN18", "he2020": "HEJ20",
           "min2020": "MIN20", "dong2021": "DON21", "li2018": "LIK18", "alnegheimish2021": "ALN21", "baena2023": "BAE23", "abdalla2023": "ABD23", "samarakoon2022": "SAM22", "shi2024": "SHI24", "hamahali2021": "HAM21",
           "aziz2026": "AZI26", "darain2016": "DAR16"}
    rows = [dict(s) for _, s in STUDIES.iterrows()] + list(AUTO.values())
    for sid, src in own.items():
        s = SOURCES[SOURCES.source_id == src].iloc[0]
        rows.append(dict(study_id=sid, first_author=s.authors.split(",")[0].rsplit(" ", 1)[0], year=s.year, title=s.title, container=s.container, volume=s.volume, page=s.page, doi=s.doi, doi_basis="source article", cluster=sid, aliases=""))
    rows.append(dict(study_id="unreferenced_liu25", first_author="(not given)", year="", title="Tests listed without reference in 10.5281/zenodo.17524080", container="", volume="", page="", doi="", doi_basis="", cluster="unreferenced_liu25", aliases=""))
    S = pd.DataFrame(rows)
    nj, nb = J.groupby("study_id").size(), B.groupby("study_id").size()
    S["n_joint_records"] = S.study_id.map(nj).fillna(0).astype(int)
    S["n_beam_records"] = S.study_id.map(nb).fillna(0).astype(int)
    S = S[(S.n_joint_records + S.n_beam_records) > 0].drop(columns=["aliases"]).sort_values("study_id")
    S["cluster"] = S.study_id.map(cluster_of).where(S.study_id.isin(CLUSTER), S.cluster)
    # studies that share at least one test share the cluster used for grouped validation
    cl = dict(zip(S.study_id, S.cluster))
    byid, U = {r["record_id"]: r for r in JOINTS}, Groups()
    for grp in gj.groups():
        c = sorted({cl[byid[i]["study_id"]] for i in grp if byid[i]["study_id"] != "unreferenced_liu25"})
        for a in c[1:]:
            U.join(c[0], a)
    S["cluster"] = [min(x for x in list(U.p) if U.find(x) == U.find(c)) if c in U.p else c for c in S.cluster]
    S["reference_status"] = np.where(S.doi != "", "DOI resolved", np.where(S.title != "", "bibliographic reference, no DOI found", "author-year only"))
    S.to_csv(OUT / "studies.csv", index=False)
    assert set(J.study_id) | set(B.study_id) <= set(S.study_id)

    src = SOURCES.copy()
    n = pd.concat([J.source_id, B.source_id]).value_counts()
    src["n_records"] = src.source_id.map(n).astype(int)
    src["accessed"] = ACCESSED
    src["doi_url"] = "https://doi.org/" + src.doi
    src.to_csv(OUT / "sources.csv", index=False)
    pd.read_csv(CUR / "inventory.psv", sep="|", dtype=str, keep_default_na=False).to_csv(OUT / "dataset_inventory.csv", index=False)
    pd.DataFrame(DUP_LOG).to_csv(OUT / "duplicates.csv", index=False)
    pd.DataFrame(LOAD_LOG).round(3).to_csv(OUT / "load_basis_audit.csv", index=False)
    pd.DataFrame(conflicts).to_csv(OUT / "value_conflicts.csv", index=False)
    man = []
    for _, s in SOURCES.iterrows():
        for f in s.raw_files.split(";"):
            man.append(dict(file=f"data/raw/{f}", source_id=s.source_id, licence=s.licence, rows=len(read_psv(RAW / f)), sha256_text=sha256_text(RAW / f), accessed=ACCESSED))
    pd.DataFrame(man).to_csv(OUT / "raw_manifest.csv", index=False)
    print(f"joints {len(J)}  beams {len(B)}  studies {len(S)}  sources {len(src)}  duplicates {len(DUP_LOG)}  conflicts {len(conflicts)}")


if __name__ == "__main__":
    main()
