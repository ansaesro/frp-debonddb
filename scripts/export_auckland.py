#!/usr/bin/env python3
"""Export the two University of Auckland workbooks used here to plain text tables.

    python scripts/export_auckland.py 3162_EBFRP_test_dataset_up_to_20240101.xlsx 2501_tests.xlsx

The workbooks are not redistributed here. Get them from (both CC BY 4.0)
    https://doi.org/10.17608/k6.auckland.24190647.v6
    https://doi.org/10.17608/k6.auckland.30944225.v5
Their MD5 is checked against the one published by the repository. Cells are copied as stored; only line
breaks, tabs and the separator '|' inside a text cell are replaced by a space.
"""
import hashlib
import re
import sys
from pathlib import Path

import openpyxl

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
H1 = ["author", "no", "test_type", "daq", "fibre", "processing", "surface_prep", "loading_rate", "specimen", "failure_mode", "lc_mm", "bc_mm", "tc_mm",
      "tan_theta", "groove_GM_mm", "fc_MPa", "ft_MPa", "ft_star_MPa", "Ec_MPa", "w_c", "aggregate_percent", "poisson_c", "epoxy", "fc_a_MPa", "ff_a_MPa",
      "ft_a_MPa", "Ea_MPa", "ta_mm", "ka_GPa_mm", "eps_u_a_percent", "alpha_a", "fabric", "ft_FRP_MPa", "fb_f_MPa", "tau_f_ac_MPa", "Ef_MPa", "kf_GPa_mm",
      "eps_fe_percent", "eps_u_percent", "rho_f", "poisson_f", "df_g_m2", "n_layers", "tf_mm", "t_one_layer_mm", "bf_mm", "lf_mm", "Nf_kN", "n_specimens",
      "Gf_N_mm", "l_eff_mm", "bs_mm", "bd_mm", "tau_f_MPa", "s1_mm", "sf_mm", "eps_f_percent", "P_cr", "beta", "delta_max_mm", "Nd_exp_kN", "Nd_exp_N", "notes"]
H2 = ["sps", "Ef", "bf", "fc", "N", "tf", "Tf", "lb", "n", "d1", "d2", "hef", "beta", "la", "lf", "pu", "fm"]
FILES = {"5e453f24c030678841f5214483198544": ("All_dataset", 3, H1, "auckland2026_all_dataset.psv"),
         "380e1a8e0af24c5afb8711098a543e78": ("2501_tests", 2, H2, "auckland2026_2501_tests.psv")}


def cell(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(int(v)) if v == int(v) else repr(v)
    return re.sub(r"[\s|]+", " ", str(v).replace("_x0002_", " ")).strip()


def main(paths):
    for path in paths:
        b = Path(path).read_bytes()
        md5 = hashlib.md5(b).hexdigest()
        if md5 not in FILES:
            sys.exit(f"{path}: the MD5 is not one of those published by the repository")
        sheet, first, head, out = FILES[md5]
        ws = openpyxl.load_workbook(path, read_only=True, data_only=True)[sheet]
        lines = ["|".join(head)] + ["|".join(cell(v) for v in r) for r in ws.iter_rows(min_row=first, max_col=len(head), values_only=True) if r[0] is not None]
        (RAW / out).write_text("\n".join(lines) + "\n", encoding="utf8")
        print(out, len(lines) - 1, "rows; sha256 of the workbook", hashlib.sha256(b).hexdigest(), "; of the text", hashlib.sha256("\n".join(lines).encode("utf8")).hexdigest())


if __name__ == "__main__":
    main(sys.argv[1:])
