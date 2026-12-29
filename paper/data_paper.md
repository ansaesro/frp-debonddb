# FRP-DebondDB: a provenance-tracked database of FRP-to-concrete debonding tests

*Draft data descriptor, version 0.1.0. Author to be completed, Universitat de Girona.*

## Abstract

The debonding of fibre-reinforced polymer (FRP) from concrete limits the strength of most flexural strengthening systems, and the models that predict it are fitted to compilations of published tests. Those compilations rarely state where each value comes from. We present FRP-DebondDB, which gathers 2,229 records (1,328 joint tests and 901 beams) from three open datasets and 24 open-access articles, equivalent to 2,080 unique tests from 200 original studies. Each record keeps its source table and row, original study, licence and quality flags. A cross-source audit identified 172 pairs of repeated tests, showed that one widely available beam compilation prints total, half and quarter loads under the same heading, and located displaced or exchanged rows in published tables. As an example of use, gradient boosting trained on the best-known set of 855 joints drops from R² = 0.94 with random validation to 0.67 when whole studies are held out, below a one-parameter mechanical model (0.75). Data, code and an interactive explorer are openly available.

## Background and summary

Externally bonded FRP is an established way to strengthen reinforced concrete, but the strip usually separates from the concrete before the fibres reach their strength. Design rules for this failure, and the machine-learning models proposed to replace them, depend on collections of small laboratory tests: shear tests on bonded joints and bending tests on strengthened beams.

Several collections are public. Huang et al. shared 855 joint tests [1], Zhou et al. 624 beams [2], Liu and Liang 299 joints that include freeze-thaw exposure [3], and Zhang et al. 3,162 tests on unanchored strips [4]. A provenance-traced database of FRP retrofitting systems, organised by strengthening configuration, was released in October 2026 [10]. These collections have made comparative studies possible. The test compilations also circulate from paper to paper, and errors travel with them: in the 855-joint set one paper is entered twice, once under the author's family name and once under the given name.

FRP-DebondDB does not aim to be the largest collection. It works at the level of the individual test and combines provenance for every record, an audit that compares sources with one another and with basic mechanics, and a common schema for joints, beams and environmental exposure. The database is meant for calibrating design models, training and validating predictive models, and finding gaps that justify new tests.

## Methods

### Search

Two registries were queried on 29 December 2026. In DataCite, dataset titles combining FRP terms with "concrete" or "beam", or bond and debonding terms with FRP, returned 299 distinct DOIs. `dataset_inventory.csv` lists 24 datasets relevant to debonding or to its neighbouring topics, with the reason why each was ingested or not; one of them [10] was missed by the registry query and found by a later web search. In Europe PMC, a query on bond or debonding, FRP and concrete limited to open access returned 164 articles; the full text of 150 was screened by script and 14 could not be retrieved in the first pass. Tables were kept when they gave individual results, or means of replicates, with a load or a moment.

### Extraction

The 33 tables were read from the source pages by script, written to plain text without changes and compared with the page by SHA-256. All 33 match. Specimen dimensions or material properties that articles give only in the text were typed by hand and carry a note. No value was digitised from a figure.

### Harmonisation

Units are kN, mm, MPa and GPa. Cube strengths were multiplied by 0.80 (150 mm) or 0.76 (100 mm) to obtain a cylinder strength; when the source does not name the specimen the value is unchanged and flagged. Published figures are never overwritten: `P_reported_kN`, `load_reported_kN` and `M_reported_kNm` hold them as printed, and separate harmonised columns hold the load per bonded face, the total load and the failure moment. A harmonised column is empty when the meaning of the printed value could not be shown.

### Meaning of the printed load

The beam compilation of Zhou et al. [2] prints one load per beam under the heading "KN". The load of a four-point test can be given as the total or per jack, so the meaning was tested study by study. When the strength gain over the control beam is printed, the control moment that follows from reading the figure as a total load is divided by the capacity of the unstrengthened section. A ratio near 1 confirms a total load; ratios near 0.5 and 0.25 indicate half and a quarter. Without a control beam two bounds were used: the FRP cannot exceed 1.1 times its rupture strain, and a beam that fails by intermediate crack debonding should reach 0.9 times its unstrengthened capacity. The evidence and a grade (A independent source, B control beam, C bounds) are stored with each record.

Table 1 of that compilation also prints half the span as shear span. The true value was recovered from the same study in another table when possible.

### Repeated tests

Joints were matched by study, geometry and load; sequences of three or more equal loads in papers with common authors were also accepted. Beams were matched by study and specimen name, and across studies by name, section, reinforcement, concrete and FRP with loads in a ratio of 1, 2 or 4. Each group keeps one canonical record.

## Data records

| File | Content |
|---|---|
| `joints.csv` | 1,328 joint tests, 1,282 unique, 48 columns |
| `beams.csv` | 901 beams, 798 unique, 52 columns |
| `sources.csv` | 27 sources with licence and DOI |
| `studies.csv` | 200 original studies, 104 with DOI |
| `duplicates.csv` | 172 pairs with evidence and confidence |
| `load_basis_audit.csv` | Load meaning by study, with equilibrium ratios |
| `flags.csv`, `data_dictionary.csv` | Definitions |

Unique joint tests cover concrete strengths from 21 to 66 MPa (5th to 95th percentile), bond lengths from 50 to 330 mm and FRP thicknesses from 0.11 to 1.60 mm. Coverage is uneven: 17% of the joints exceed 50 MPa and 22% use FRP with a modulus below 120 GPa. Most values of fracture energy and bond stress come from a single source.

![Records by source](../figures/fig1_coverage.png)

*Figure 1. Records by source. Grey: tests already present in another row or source.*

## Technical validation

### Agreement between independent sources

For the 18 beams of the same studies present in both Zhou et al. [2] and Tworzewski et al. [5], failure moments derived here from the printed load and shear span agree with the independently published moments within 1% once the meaning of the load is assigned. The control-beam rule matched the independent evidence in 7 of 7 groups, and the two-bound rule agreed with the control-beam rule in 58 of 65.

### What the audit found

- **Three loads in one column.** In the beam compilation, the printed figure is the total load for 162 beams, half of it for 256 and a quarter for 8; 198 remain unresolved (Figure 2). In the flexural-failure table every study that could be tested (22 of 22) reports half the load.
- **Displaced and exchanged rows.** One table of beams repeats three values and pushes the rest of the series down, which leaves eight wrong rows; two other compilations agree on the original order. In one article on thermal cycles, the loads of the specimens cycled in air and in water contradict the strain and fracture energy of their own rows, and exchanging them restores consistency.
- **Repeated tests.** 46 groups of joints and 86 groups of beams. Four beams appear under two different authors, and three are listed with two failure modes.
- **Impossible values.** Effective depths larger than the beam (6 records), steel moduli of 2 or 500 GPa (11), FRP thickness printed as zero.
- **Internal inconsistency.** Of the 299 records of reference [3], 199 have a load that differs by more than 30% from the value implied by their own fracture energy, 120 a fracture energy that differs by more than 20% from the area under the reported bond-slip law, and 58 an FRP stress above 1.1 times its strength. None cites the original test; 20 were traced here.

![Meaning of the printed load](../figures/fig4_load_meaning.png)

*Figure 2. Moment of the control beam if the printed figure were the total load, divided by its calculated capacity. Each dot is one study and shear span.*

### Consistency with a mechanical model

The bond-strength model of Chen and Teng [6], in its mean form, was applied to 936 reference joints. The measured-to-predicted ratio has a mean of 1.23 and a coefficient of variation of 28%. Study averages range from 0.86 to 1.77, and 55% of the variance of the logarithm of the ratio lies between studies, not within them (Figure 3). Part of the scatter usually attributed to the material therefore comes from differences between laboratories and from what each source calls load, width or strength.

![Design model by study](../figures/fig5_design_model.png)

*Figure 3. Chen and Teng (2001) against the reference joints, and mean ratio per study.*

### Strengthened beams

The FRP strain at failure was obtained from the failure moment by strain compatibility for 210 beams with intermediate crack debonding and 134 with plate-end debonding. The median ratio to the debonding limit of ACI 440.2R [9] is 0.93 in the first group and 0.79 in the second. In plate-end debonding the strain falls with the distance between the FRP end and the support, from 57% of the rupture strain when the gap is under 5% of the shear span to 20% when it exceeds 20%. The analysis ignores compression steel and strain hardening, so individual values are approximate.

### Environmental exposure

Exposed series can be compared with their own reference specimens (Table 1). Apart from freeze-thaw, each exposure comes from a single article, which is the main gap found.

| Exposure | Series | Load retained at the last level |
|---|---|---|
| Sulfate wet-dry, 150 days | 5 | 48 to 59% |
| Freeze-thaw, 75 to 200 cycles | 6 | 47 to 87% |
| Subtropical outdoor, 360 days | 2 | 74 to 90% |
| Service temperature, 60 °C | 1 | 40% |
| Steel corrosion, 13 to 16% mass loss | 2 | 86 to 88% |
| Concrete heated to 600 °C before bonding | 2 | 140 to 146% |

*Table 1. Load retained with respect to the reference specimens of the same series.*

### An example: validation of machine-learning models

Models trained on the 855-joint set are normally validated by random splitting; a tuned XGBoost model reaches R² = 0.97 on its test fraction [7]. Table 2 repeats the exercise with untuned models, ten folds and ten repetitions. Removing duplicates changes little. Keeping replicates together, since the 829 unique tests have only 542 distinct combinations of inputs, lowers the score. Holding out whole studies brings tree ensembles below a power law with six exponents and below the mechanical model with a single fitted factor. The result does not depend on the learner: seven model families, with regularisation, monotonic constraints or fitted to the residual of the mechanical model, stay between 0.39 and 0.75 (`table12_model_robustness.csv`). The same effect was reported in October 2026 for the shear capacity of FRP-strengthened beams [8]; our searches found no earlier report for debonding.

| Validation | Gradient boosting | Random forest | Power law | Chen and Teng, one factor |
|---|---|---|---|---|
| As published, random split | 0.94 | 0.94 | 0.79 | 0.76 |
| Duplicates removed, random split | 0.94 | 0.94 | 0.79 | 0.76 |
| Replicates kept together | 0.90 | 0.89 | 0.79 | 0.76 |
| Whole studies held out | 0.67 | 0.65 | 0.74 | 0.75 |

*Table 2. R² on unseen tests. With whole studies held out, 9% of the tests fall outside the training range in at least one variable.*

## Usage notes

- Filter `is_canonical` to count each test once.
- Group by `study_id`, or by `cluster` when papers share tests, in any validation.
- Check `flags`. Those marked major or critical in `flags.csv` call for the original paper.
- The full compilation is for non-commercial use, because 1,479 records come from two CC BY-NC 3.0 datasets. The other 750 are CC BY 4.0 and are provided apart in `data/processed/open/`.

Limitations. The datasets of the University of Auckland [4] and the retrofitting database [10] are not yet included. 1,796 records do not state the type of concrete specimen and 1,197 joint records do not state whether the load is per bonded face. 72 studies are known only by author and year. The meaning of 374 beam loads was inferred, not read. Search was limited to open-access sources in two registries.

## Code availability

Scripts to rebuild, validate and analyse the database (Python 3.13) are in the repository under the MIT licence. Repository address and DOI to be added at release.

## Declaration of generative AI use

The literature search, transcription scripts, database code, analysis, web page and first draft of this text were prepared with Claude, an AI model by Anthropic, under the direction of the author, who reviews the content and is responsible for it.

## References

1. Huang Z, Cheng Y, Zheng S, Sui L, Zhou Y. Data for: Explicit neural network model for FRP-to-concrete interfacial bond strength based on a large database. Mendeley Data, 2020. https://doi.org/10.17632/hfk9syw9v5.1
2. Zhou Y, Wu Y, Huang X, Sui L, Xing F. Data for: Reliability assessment for flexural FRP-strengthened reinforced concrete beams based on importance sampling. Mendeley Data, 2018. https://doi.org/10.17632/3cfx4vnbym.1
3. Liu S, Liang W. FRP-Concrete Interface Bond Performance Dataset. Zenodo, 2025. https://doi.org/10.5281/zenodo.17524080
4. Zhang J, Del Rey Castillo E, Rajendran R, Borwankar A. Experimental Database of 3162 Unanchored FRP Bonded Strips/Ties Tests (1994-2024). The University of Auckland, 2026. https://doi.org/10.17608/k6.auckland.24190647.v6
5. Tworzewski P, Alexy JK, Barnes RW. Intermediate crack debonding of externally bonded FRP reinforcement: comparison of methods. Materials 2022;15(20):7390. https://doi.org/10.3390/ma15207390
6. Chen JF, Teng JG. Anchorage strength models for FRP and steel plates bonded to concrete. Journal of Structural Engineering 2001;127(7):784-791. https://doi.org/10.1061/(ASCE)0733-9445(2001)127:7(784)
7. Chen Y, Zhang Y, Li C, Zhou J. Application of XGBoost model optimized by multi-algorithm ensemble in predicting FRP-concrete interfacial bond strength. Materials 2025;18(12):2868. https://doi.org/10.3390/ma18122868
8. Rasheed SE, Zainy HA. Cross-database validation and calibrated uncertainty for machine learning models of the shear capacity of FRP-strengthened RC beams. Civil and Environmental Engineering, October 2026 (ahead of print). https://doi.org/10.2478/cee-2027-0026

9. ACI Committee 440. Guide for the design and construction of externally bonded FRP systems for strengthening concrete structures (ACI 440.2R-17). American Concrete Institute, 2017.
10. Vincent Sam Jebadurai S, Godson Caleb J, Hemalatha G. A provenance-traced database of fibre-reinforced polymer retrofitting systems for civil engineering structures, extracted from open-access literature. Mendeley Data, 2026. https://doi.org/10.17632/t4v2rhm5jx.1

The 27 sources and 200 original studies are listed with their DOIs in `sources.csv` and `studies.csv`.
