# Results of the numerical study

Written by the programs in `model/`. Moments are in kN m, strains in per mille, errors and shares in %. An empty cell means that the value does not exist.

## `simulations.csv` — 18,432 simulated beams

| Column | Meaning |
|---|---|
| `id`, `set` | Number of the beam, and `train` (16,384 to learn from) or `test` (2,048 only to measure the error) |
| `uniform` … `tau` | The 13 parameters, described in [`../README.md`](../README.md#the-parametric-study) |
| `strain`, `M` | Laminate strain at the section of maximum moment, and moment, when debonding starts. Computed as if the concrete could not crush. 25 per mille is the largest strain that is tried |
| `strip` | Strip between cracks that lets go first, counted from the section of maximum moment (0) |
| `strain_crushing`, `M_crushing` | The same when the concrete reaches 3.5 per mille |
| `M_yield` | Moment at which the tension steel yields |

Moments are for a beam 200 mm wide and are proportional to the width. What happens first is the smallest of `strain`, `strain_crushing` and the rupture strain of the laminate, 16 per mille (`frpmodel.study.failure_mode`).

## `algorithms.csv` and `learning_curve.csv` — machine learning against simulations it has not seen

| Column | Meaning |
|---|---|
| `inputs` | `none` (no learning), the 13 parameters or the ten dimensionless groups |
| `algorithm`, `simulations` | Algorithm, and number of simulations that it learns from |
| `strain_median`, `strain_p95` | Median and 95th percentile of the error in the debonding strain, beams that debond |
| `moment_median`, `moment_p95`, `moment_max` | The same for the moment at failure, all the beams |
| `same_mode` | Beams for which the predicted failure mode is right |

## `network.json` — the trained network

Weights as plain numbers. Input: the ten groups of `frpmodel.surrogate.mechanical_features`, minus `mean`, divided by `scale`. Hidden layers of 128, 128 and 64 neurons with ReLU, linear output. Output: natural logarithm of the debonding strain in per mille.

## `sensitivity.csv` and `effects.csv` — what governs

| Column | Meaning |
|---|---|
| `result` | `strain`: logarithm of the debonding strain. `gain`: increase of the capacity over the beam without laminate |
| `first`, `total` | First-order and total Sobol index |
| `total_low`, `total_high` | 95 % interval of the total index, from 400 repetitions with the samples drawn again |
| `parameter`, `value`, `strain`, `gain` | In `effects.csv`: geometric mean of the strain and median of the gain in 2,000 beams when the parameter takes that value |

## `beams.csv` and `other_beams.csv` — real beams

177 beams of the database, identified by `record_id`, and nine beams of the AMADE group and of Fu (2016).

| Column | Meaning |
|---|---|
| `confirmed` | The source says whether the printed load is the total or half of it |
| `a_d`, `h_mm`, `K`, `bf_b`, `fc_cyl_MPa`, `rho` | Shear span / effective depth, depth, laminate stiffness (kN/mm), laminate width / beam width, concrete strength, tension steel (%) |
| `M_u_kNm` or `M_test` | Moment of the test |
| `strain_test` | In `beams.csv`, laminate strain computed from the moment of the test with the equilibrium of the section. In `other_beams.csv`, measured |
| `M_plain`, `M_yield` | Moment capacity without laminate, and moment at yielding of the steel with it |
| `M_`, `strain_`, `mode_` + `fib` | Method of fib Bulletin 90 (notebook 3) |
| `M_`, `strain_`, `mode_` + `study` | Model of the study: crack spacing as measured, no curvature term |
| `M_`, `strain_`, `mode_` + `network` | Neural network |
| `outside` | Parameters of the beam outside the ranges of the study |

## `whole_beam.csv` — prototype of the next beam model

189 beams: 177 of the database (`beam` is the `record_id`) and 12 of three other sources.

| Column | Meaning |
|---|---|
| `M_test`, `strain_test` | Moment of the test and, when it was measured, laminate strain |
| `M_`, `strain_`, `mode_` + `strip` | Model of the study, one strip between two cracks at a time |
| `M_`, `strain_`, `mode_` + `whole` | Whole beam with all its cracks, `frpmodel/whole_beam.py` |

## `validation.csv`, `response.csv`, `new_laboratory.csv` and `calibration.json` — comparison with tests

| Column | Meaning |
|---|---|
| `test_model`, `cov`, `within_20` | Mean of test/prediction, its coefficient of variation, and beams predicted within ±20 % |
| `slope`, `low`, `high` | Slope of ln(test/model) against ln(parameter) inside each study, with its 95 % interval. 0: the model responds as the tests do |
| `strain_error`, `strain_low`, `strain_high` | Median error of the laminate strain in laboratories that were left out, with its 95 % interval (bootstrap over laboratories) |
| `load_error`, `load_p95`, `load_within_20` | Median and 95th percentile of the error of the load, and beams within ±20 % |

`calibration.json` has the bond energy of the joints and the measured crack spacing, both divided by the calculated value.
