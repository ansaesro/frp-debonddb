#!/usr/bin/env python3
"""Machine-readable metadata: Frictionless data package, table schemas, dictionaries and the Excel copy.

    python scripts/build_metadata.py
"""
import hashlib
import json
import re
import zipfile

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from common import CUR, OUT, ROOT

VERSION = "0.2.0"
AI = "The literature search, the transcription scripts, the code, the analysis, the web page and the first drafts were prepared with Claude, an AI model by Anthropic, under the direction of the author, who is responsible for the content."
TITLE = "FRP-DebondDB: a provenance-tracked database of FRP-to-concrete debonding tests"
KEYWORDS = ["fibre-reinforced polymer", "FRP", "CFRP", "concrete", "debonding", "bond strength", "externally bonded reinforcement", "near-surface mounted", "strengthening", "experimental database", "FAIR data", "machine learning"]

DD = pd.read_csv(CUR / "data_dictionary.psv", sep="|", keep_default_na=False)
FL = pd.read_csv(CUR / "flags.psv", sep="|", keep_default_na=False)
SRC = pd.read_csv(OUT / "sources.csv", dtype=str, keep_default_na=False)
DD.to_csv(OUT / "data_dictionary.csv", index=False)
FL.to_csv(OUT / "flags.csv", index=False)
KIND = {"category": "string"}
DESC = {
    "joints": "Joint-level bond tests, one row per record", "beams": "Strengthened and control beams, one row per record", "sources": "Datasets and articles from which records were taken",
    "open_joints": "Joint tests under CC BY 4.0 only, usable without the non-commercial condition", "open_beams": "Beams under CC BY 4.0 only, usable without the non-commercial condition",
    "studies": "Original studies in which the tests were performed", "duplicates": "Pairs of records identified as the same physical test, with the evidence",
    "load_basis_audit": "Meaning assigned to the load printed in ZHO18 and THA21, by study, with the equilibrium ratios", "value_conflicts": "Repeated tests for which two sources give different values",
    "dataset_inventory": "Open datasets located in the search, ingested or not", "raw_manifest": "Verbatim transcriptions and their SHA-256", "data_dictionary": "Definition, type and unit of every column", "flags": "Definition and effect of every quality flag"}


def fields(name, df):
    if name.removeprefix("open_") in ("joints", "beams"):
        d = DD[DD.table.isin(["both", name.removeprefix("open_")])].set_index("column")
        out = []
        for c in df.columns:
            f = {"name": c, "type": KIND.get(d.type[c], d.type[c]), "description": d.description[c]}
            if d.unit[c]:
                f["unit"] = d.unit[c]
            if c == "record_id":
                f["constraints"] = {"required": True, "unique": True}
            if f["type"] == "boolean":
                f.update(trueValues=["True"], falseValues=["False"])
            out.append(f)
        return out
    return [{"name": c, "type": "integer" if pd.api.types.is_integer_dtype(df[c]) else "number" if pd.api.types.is_float_dtype(df[c]) else "string"} for c in df.columns]


res = []
(ROOT / "schema").mkdir(exist_ok=True)
for name, desc in DESC.items():
    p = OUT / f"{name.replace('open_', 'open/')}.csv"
    df = pd.read_csv(p, low_memory=False)
    sch = {"fields": fields(name, df), "missingValues": [""]}
    if name in ("joints", "beams"):
        sch.update(primaryKey="record_id", foreignKeys=[{"fields": "source_id", "reference": {"resource": "sources", "fields": "source_id"}}, {"fields": "study_id", "reference": {"resource": "studies", "fields": "study_id"}}])
        (ROOT / "schema" / f"{name}.schema.json").write_text(json.dumps(sch, indent=1, ensure_ascii=False), encoding="utf8")
    b = p.read_bytes()
    res.append({"name": name, "path": f"data/processed/{name.replace('open_', 'open/')}.csv", "profile": "tabular-data-resource", "title": desc, "licenses": [{"name": "CC-BY-4.0" if name.startswith("open_") else "CC-BY-NC-4.0"}] if name.removeprefix("open_") in ("joints", "beams") else [{"name": "CC-BY-4.0"}], "format": "csv", "mediatype": "text/csv", "encoding": "utf-8", "bytes": len(b), "hash": "sha256:" + hashlib.sha256(b).hexdigest(), "rows": len(df), "schema": sch})
pkg = {"profile": "tabular-data-package", "name": "frp-debonddb", "version": VERSION, "title": TITLE,
       "description": "Joint-level bond tests and flexurally strengthened beams compiled from open datasets and open-access articles. Every record keeps its source, table, row, original study, licence and quality flags.",
       "keywords": KEYWORDS, "created": "2026-12-29",
       "licenses": [{"name": "CC-BY-NC-4.0", "path": "https://creativecommons.org/licenses/by-nc/4.0/", "title": "Compilation as a whole; the licence column gives the licence of each record"}],
       "notes": AI,
       "sources": [{"title": f"{r.authors} ({r.year}) {r.title}", "path": "https://doi.org/" + r.doi} for r in SRC.itertuples()], "resources": res}
(ROOT / "datapackage.json").write_text(json.dumps(pkg, indent=1, ensure_ascii=False), encoding="utf8")

# Excel copy: same values as the CSV files, for users whose spreadsheet splits columns by semicolon
wb = Workbook()
ws = wb.active
ws.title = "Read me"
J, B = pd.read_csv(OUT / "joints.csv", low_memory=False), pd.read_csv(OUT / "beams.csv", low_memory=False)
for row in [[TITLE], [f"Version {VERSION}, 29 December 2026. Convenience copy of data/processed/*.csv; the CSV files are the reference."], [],
            ["Sheet", "Content", "Rows"], ["joints", DESC["joints"], len(J)], ["beams", DESC["beams"], len(B)], ["sources", DESC["sources"], len(SRC)], ["studies", DESC["studies"], None], ["data_dictionary", DESC["data_dictionary"], len(DD)], ["flags", DESC["flags"], len(FL)], [],
            ["Count each test once", "Filter is_canonical = TRUE"], ["Reported and harmonised values", "Columns ending in _reported hold the figure exactly as printed. P_u_kN, P_total_kN and M_u_kNm are harmonised and empty when their meaning could not be established."],
            ["Licence", "Non-commercial use (CC BY-NC 4.0) for the whole set. The licence column gives the terms of each record: HUA20 and ZHO18 are CC BY-NC 3.0; the rest are CC BY 4.0."],
            ["Use of AI", AI]]:
    ws.append(row)
F, H = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True, color="FFFFFF")
for r in ws.iter_rows():
    for c in r:
        c.font, c.alignment = F, Alignment(wrap_text=True, vertical="top")
ws["A1"].font = Font(name="Arial", size=14, bold=True)
ws["A1"].alignment = ws["A2"].alignment = Alignment(wrap_text=False)
for c in ws[4]:
    c.font, c.fill = H, PatternFill("solid", fgColor="2B2D30")
ws.column_dimensions["A"].width, ws.column_dimensions["B"].width, ws.column_dimensions["C"].width = 32, 90, 10
for name in ("joints", "beams", "sources", "studies", "data_dictionary", "flags"):
    df = pd.read_csv(OUT / f"{name}.csv", low_memory=False)
    ws = wb.create_sheet(name)
    ws.append(list(df.columns))
    for t in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and v != v) else (v.item() if hasattr(v, "item") else v) for v in t])
    for c in ws[1]:
        c.font, c.fill, c.alignment = H, PatternFill("solid", fgColor="2B2D30"), Alignment(vertical="center")
    for r in ws.iter_rows(min_row=2):
        for c in r:
            c.font = F
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    for i, c in enumerate(df.columns, 1):
        w = max(len(str(c)) + 4, int(df[c].dropna().astype(str).str.len().quantile(.9)) + 2 if df[c].notna().any() else 0)
        ws.column_dimensions[get_column_letter(i)].width = min(w, 60)


def fixed_dates(path, day=(2026, 12, 29)):
    """Rewrite an .xlsx with fixed dates inside, so that the same data always give the same file."""
    with zipfile.ZipFile(path) as z:
        parts = [(i.filename, z.read(i)) for i in z.infolist()]
    with zipfile.ZipFile(path, "w") as z:
        for name, data in parts:
            if name == "docProps/core.xml":
                data = re.sub(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", b"%d-%02d-%02dT00:00:00Z" % day, data)
            z.writestr(zipfile.ZipInfo(name, (*day, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)


wb.save(OUT / "FRP-DebondDB.xlsx")
fixed_dates(OUT / "FRP-DebondDB.xlsx")
print(f"datapackage.json with {len(res)} resources; FRP-DebondDB.xlsx")
