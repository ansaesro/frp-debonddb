#!/usr/bin/env python3
"""Fill README.md and paper/data_paper.md with the numbers of the current build."""
import json
from pathlib import Path

import pandas as pd

from common import OUT, ROOT

T = Path(__file__).parent / "templates"
OJ, OB = (len(pd.read_csv(OUT / "open" / f"{n}.csv", low_memory=False)) for n in ("joints", "beams"))
K = json.loads((ROOT / "tables" / "key_results.json").read_text(encoding="utf8"))
J, B = pd.read_csv(OUT / "joints.csv", low_memory=False), pd.read_csv(OUT / "beams.csv", low_memory=False)
ST, D = pd.read_csv(OUT / "studies.csv", dtype=str, keep_default_na=False), pd.read_csv(OUT / "duplicates.csv")
R = pd.read_csv(ROOT / "tables" / "table3_parameter_ranges.csv").query("level == 'joint'").set_index("variable")
SC = {"a": "As published, random split", "b": "Duplicates removed, random split", "c": "Replicates kept together", "d": "Whole studies held out"}
MD = {"gb": "Gradient boosting", "rf": "Random forest", "pl": "Power law", "ct": "Chen & Teng 2001 (rescaled)"}
F, S = K["flags"], K["beam_strain"]
m = B.set_index("record_id")
pairs = [(a, b) for a, b in D[D.level == "beam"][["record_a", "record_b"]].itertuples(index=False) if {m.source_id[a], m.source_id[b]} == {"ZHO18", "TWO22"} and m.study_id[a] == m.study_id[b]]
L = {}
for t in K["load_meaning"].values():
    for k, v in t.items():
        L[k] = L.get(k, 0) + v
rng = lambda e: f"{K['env_last'][e][0]:.0f} %" if K["env_last"][e][0] == K["env_last"][e][1] else f"{K['env_last'][e][0]:.0f} to {K['env_last'][e][1]:.0f} %"
V = dict(K, open_j=OJ, open_b=OB, unique=K["joints_unique"] + K["beams_unique"], flag_n=len(F), fc_ns=F["FC_TYPE_NOT_STATED"], author_year=int((ST.reference_status == "author-year only").sum()), inv_n=len(pd.read_csv(OUT / "dataset_inventory.csv")),
         raw_n=len(pd.read_csv(OUT / "raw_manifest.csv")), jcols=J.shape[1], bcols=B.shape[1], fc5=R.p5["fc_cyl_MPa"], fc95=R.p95["fc_cyl_MPa"], lb5=R.p5["Lb_mm"], lb95=R.p95["Lb_mm"], tf5=R.p5["tf_mm"], tf95=R.p95["tf_mm"],
         share_fc=K["share_fc_gt_50"], share_low=K["share_low_modulus"], n_ind=len(pairs), rule_ind=K["rule_control_vs_independent"].replace("/", " of "), l_tot=L["total load"], l_half=L["half of total load (shear force)"], l_quart=L["quarter of total load"],
         l_unr=L["unresolved"], t1=K["t1_testable"], dj=K["dup_groups_joint"], db=K["dup_groups_beam"], f_geo=F["GEOMETRY_IMPOSSIBLE"], f_es=F["STEEL_MODULUS_OUT_OF_RANGE"], liu_pgf=K["liu25_pgf"], liu_area=K["liu25_area"], liu_stress=K["liu25_stress"], liu_tr=K["liu25_traced"],
         ct_min=K["ct_study_min"], ct_max=K["ct_study_max"], n_ic=S["n_ic"], n_pe=S["n_pe"], ic=S["ic_vs_aci"], pe=S["pe_vs_aci"], c1=S["cutoff"]["0-5 %"], c4=S["cutoff"]["> 20 %"], uniq=K["hua20_unique"], combos=K["hua20_unique_inputs"], oor=K["cv_out_of_range_percent"],
         records_by=K["records"] - K["records_nc"], p_as=F["P_BASIS_ASSUMED"] + F["P_BASIS_NOT_STATED"], inferred=F["LOAD_BASIS_INFERRED"],
         env_s=rng("Sulfate wet-dry (days)"), env_f=rng("Freeze-thaw (cycles)"), env_o=rng("Outdoor, subtropical (days)"), env_t=rng("Service temperature (°C)"), env_c=rng("Steel corrosion (% mass loss)"), env_h=rng("Fire-damaged concrete (peak °C)"),
         **{f"{a}_{s}": K["cv"][MD[a]][SC[s]] for a in MD for s in SC})
Q = json.loads((ROOT / "tables" / "joints_key.json").read_text(encoding="utf8"))
cv = {(a, b): m for a, b, _, _, m, _ in Q["cv"]}
ag = {a: p for a, p, _ in Q["overlap"]["agreement"]}
V.update(ref_n=Q["n"]["ref"], ref_s=Q["n"]["ref_studies"], hua_in=Q["overlap"]["hua"], var_b=Q["variance"]["share_between"], liu_exact=Q["overlap"]["liu_exact"], decoy=Q["overlap"]["decoy_mean"], dis_K=100 - ag["FRP stiffness"], dis_fc=100 - ag["Concrete strength"],
         **{f"r_{k}_{s}": cv[v, m] for k, m in (("gb", "Gradient boosting"), ("pl", "Power law"), ("ct", "Chen & Teng, one factor")) for s, v in (("a", "Random split"), ("d", "Whole studies held out"))})
rb = pd.read_csv(ROOT / "tables" / "table12_model_robustness.csv").iloc[:-1][["studies_held_out", "on_mechanical_residual_studies_held_out"]]
V.update(rb_min=rb.min().min(), rb_max=rb.max().max())
assert rb.max().max() <= K["cv"][MD["ct"]][SC["d"]] + .001  # the sentence in the paper relies on this
assert K["t1_testable"] == K["t1_half"]
for src, dst in (("README.md", ROOT / "README.md"), ("data_paper.md", ROOT / "paper" / "data_paper.md")):
    dst.parent.mkdir(exist_ok=True)
    dst.write_text((T / src).read_text(encoding="utf8").format(**V).replace(" %", "%"), encoding="utf8")
print("README.md and paper/data_paper.md written")
