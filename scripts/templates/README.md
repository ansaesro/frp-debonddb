# FRP-DebondDB

A database of tests on the debonding of fibre-reinforced polymer (FRP) from concrete: joint-level bond tests and flexurally strengthened beams. **{records:,} records, {unique:,} unique tests, {sources} sources, {studies} original studies.** Every value can be traced to a table and a row.

The results are told in an interactive paper: open `docs/index.html`, or https://ansaesro.github.io/frp-debonddb/ once GitHub Pages is switched on.

## What is different here

The largest compilation of joint tests ([Auckland, 3,162 rows](https://doi.org/10.17608/k6.auckland.24190647.v6)) is included here, traced and cleaned. A provenance-traced database of FRP retrofitting systems appeared in October 2026 ([10.17632/t4v2rhm5jx.1](https://doi.org/10.17632/t4v2rhm5jx.1)). This one works at the level of the individual test, is limited to debonding, and brings together:

- **Provenance per record**: source, table, row, original study, DOI when it exists, licence.
- **A cross-source audit**: {dup_pairs:,} pairs of repeated tests identified, the meaning of each printed load established or marked as unresolved, {flag_n} documented quality flags.
- **Joints, beams and environmental exposure in one schema**, with the scripts that rebuild everything from verbatim transcriptions.

## Files

| Path | Content |
|---|---|
| `data/processed/joints.csv` | {joints:,} joint tests ({joints_unique:,} unique) |
| `data/processed/beams.csv` | {beams:,} beams ({beams_unique:,} unique) |
| `data/processed/open/` | Only the CC BY 4.0 records: {open_j} joints and {open_b} beams |
| `data/processed/sources.csv`, `studies.csv` | Sources and original studies |
| `data/processed/data_dictionary.csv`, `flags.csv` | Every column and every flag explained |
| `data/processed/FRP-DebondDB.xlsx` | The same tables in one workbook |
| `data/processed/duplicates.csv`, `load_basis_audit.csv`, `value_conflicts.csv` | Evidence behind the audit |
| `data/processed/dataset_inventory.csv` | Open datasets located, ingested or not |
| `data/raw/` | Verbatim transcriptions with SHA-256 |
| `datapackage.json`, `schema/` | Frictionless metadata |
| `docs/` | Interactive explorer (GitHub Pages) |
| `figures/`, `tables/`, `paper/` | Analysis results and data-paper draft |
| `model/` | Numerical model, 10,240 simulated beams, neural networks, notebooks and input files for finite elements |

## Use it

```python
import pandas as pd
j = pd.read_csv("data/processed/joints.csv")
j = j[j.is_canonical & (j.exposure == "none") & j.P_u_kN.notna()]
```

Three things to know before fitting anything:

1. **Filter `is_canonical`**, or repeated tests are counted twice.
2. **Validate by study.** On the {ref_n:,} reference joints (`scripts/subsets.py`), the error of gradient boosting goes from {r_gb_a:.0f} % with a random split to {r_gb_d:.0f} % when whole studies are held out, more than the {r_ct_d:.0f} % of a one-parameter mechanical model. Use `study_id`, or `cluster` in `studies.csv`, as the group.
3. **Read the flags.** `P_u_kN`, `P_total_kN` and `M_u_kNm` are harmonised; they are empty when the meaning of the printed value could not be established.

![Error on new laboratories](figures/fig9_new_laboratories.png)

## Rebuild and check

```bash
pip install -r requirements.txt     # Python 3.13 and the exact versions used here
python scripts/run_all.py           # database, checks, analysis and page, about 15 min
python model/run_all.py             # numerical model and machine learning, about 3 h
python -m pytest model/tests        # published values, and saved results against new calculations
```

The database, the model and the notebooks are checked on GitHub after every change.

## Numerical model

`model/` uses the database to build and check a model of FRP debonding in beams, simulates 10,240 beams with it and trains three neural networks that repeat the model in microseconds. Five notebooks explain it step by step. See [`model/README.md`](model/README.md).

## Licence

**Data: non-commercial use (CC BY-NC 4.0)**, because {records_nc:,} records come from two CC BY-NC 3.0 datasets. The other {records_by:,} are CC BY 4.0 and are also given apart in `data/processed/open/`. Code: MIT. See `LICENSE-DATA.md`.

## Use of AI

The literature search, the transcription scripts, the code, the analysis, the web page and the first drafts were prepared with Claude, an AI model by Anthropic, under the direction of the author, who is responsible for the content. Values typed from the text of articles and every flagged record should be checked against the original paper before being used in a design model.

## Limits

- The 741 joints with fibre anchors of 10.17608/k6.auckland.30944225.v5 and the database 10.17632/t4v2rhm5jx.1 are not included.
- Most joints come from one compilation whose original papers were not read again; a quarter of the tests that two compilations share have different concrete strengths.
- {fc_ns:,} records do not say whether concrete strength is cube or cylinder.
- {author_year} of the {studies} original studies are known only by author and year.
- Data typed in article text (widths, thicknesses, material properties) were read once and are not hash-verified.
