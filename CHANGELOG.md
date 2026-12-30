# Changelog

## Unreleased

- `model/`: numerical model of the joint and of the beam, 10,240 simulations, three neural networks, comparison with the beams of the database, tests and five notebooks. The database does not change.
- The study uses a model of the whole beam (`model/frpmodel/whole_beam.py`), with all the cracks at once and slip of the steel and of the laminate. The first version looked at one strip between two cracks at a time; it stays in `beam.py` for comparison.
- `model/frpmodel/shear.py`: says whether a beam needs stirrups to reach the load.
- `model/fem/`: Abaqus input files of the beams, checked in the elastic range, and nine beams calculated with a finite element program of our own. It shows that the beam model lacks the inclined cracks.
- `requirements.txt` gives exact versions, and the scripts of the database now write the same files byte by byte every time. For this the rows of `load_basis_audit.csv` are sorted; their content is the same.

## 0.2.0 (2026-12-29)

- Two University of Auckland datasets added (CC BY 4.0): 2,407 joints of 10.17608/k6.auckland.24190647.v6 and 59 own tests of 10.17608/k6.auckland.30944225.v5.
- Repeats between compilations identified, 126 joints of 10.5281/zenodo.17524080 traced to their original study, and 41 original studies added.
- Rows of the Auckland compilation that repeat other rows of the same file identified: 36 tests under two papers, 15 under a third, and 42 rows that are averages of tests listed one by one. 30 of those averages have an FRP three times thicker than their tests; the thickness is flagged as unresolved and those rows are left out of the reference joints.
- New columns `technique` and `loading_type`, new flags, and `scripts/subsets.py` with the definition of the reference joints.
- New analysis (`scripts/analyse_joints.py`): refitted law with a separate level for laminates of 1 mm or more and growth beyond the effective length, six published models, prediction on new laboratories, grooves, loading rate and temperature.
- The page is now an interactive paper, in English.

## 0.1.0 (2026-12-29)

First compilation: 27 sources (3 open datasets, 24 open-access articles), joint and beam tests, duplicate groups, load-meaning audit, quality flags, analysis scripts and interactive explorer.

Full set for non-commercial use (CC BY-NC 4.0); the CC BY 4.0 records are also in `data/processed/open/`. Use of AI declared in the README, the metadata, the page and the paper.
