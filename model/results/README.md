# Results of the numerical study

Written by the programs in `model/`. Moments are in kN m, strains in per mille, errors and shares in %. An empty cell means that the value does not exist.

## `simulations.csv` — 10,240 simulated beams

| Column | Meaning |
|---|---|
| `id`, `set` | Number of the beam, and `train` (8,192 to learn from) or `test` (2,048 only to measure the error) |
| `uniform` … `tau` | The 14 parameters, described in [`../README.md`](../README.md#the-parametric-study) |
| `strain`, `M`, `concrete` | Laminate strain at the section of maximum moment, moment and strain at the top of the concrete when the laminate comes off. Computed as if the concrete could not crush. 20 per mille is the largest laminate strain that is tried |
| `sudden` | 1 if the load falls 5 % or more at that moment, 0 if the first strip comes off while the load still grows |
| `strain_crushing`, `M_crushing` | Laminate strain and moment when the concrete reaches 3.5 per mille. Empty if the laminate comes off before |
| `M_rupture` | Moment when the laminate strain is 16 per mille. Empty if the laminate comes off before |

Moments are for a beam 200 mm wide and are proportional to the width. `frpmodel.study.failure` says what happens first in every beam, with a rupture strain of 16 per mille.

The program decides the length of every step along the way, and the last decimals can change that decision. So the load of some beams changes a little from one computer to another: on a computer of GitHub, 77 % of 128 beams differ by less than 0.01 %, 95 % by less than 0.4 %, and the worst by 2.6 %. `python model/simulate.py --check 64` measures it.

## `algorithms.csv`, `learning_curve.csv` and `surrogate.csv` — machine learning against simulations it has not seen

| Column | Meaning |
|---|---|
| `inputs` | `none` (no learning), the 14 parameters or the 13 quantities of `frpmodel.surrogate.mechanical_features` |
| `algorithm`, `simulations` | Algorithm, and number of simulations that it learns from |
| `median`, `p95` | Median and 95th percentile of the error. In the first two files, error of the strain at debonding in the beams that debond |
| `beams`, `tests`, `quantity` | In `surrogate.csv`: which beams, how many, and what is compared, with the three final networks |
| `same_mode` | Beams for which the networks are right about what happens first |

## `networks.json` — the three trained networks

Weights as plain numbers. Every network is the mean of three equal ones that start from different weights. Input: the 13 quantities, minus `mean`, divided by `scale`. Hidden layers of 128, 128 and 64 neurons with ReLU, linear output, multiplied by `out_scale`, plus `out_mean`.

| Network | Outputs |
|---|---|
| `strain` | Logarithm of the laminate strain when it comes off (per mille) |
| `section` | At that moment: moment / moment of a plane section with the same laminate strain, and logarithm of the concrete strain (per mille) |
| `crushing` | When the concrete crushes: logarithm of (laminate strain / the one of a plane section), and moment / moment of a plane section with that strain |

## `sensitivity.csv` and `effects.csv` — what governs

| Column | Meaning |
|---|---|
| `result` | `strain`: logarithm of the debonding strain. `gain`: increase of the capacity over the beam without laminate |
| `first`, `total` | First-order and total Sobol index |
| `total_low`, `total_high` | 95 % interval of the total index, from 400 repetitions with the samples drawn again |
| `parameter`, `value`, `strain`, `gain` | In `effects.csv`: geometric mean of the strain and median of the gain in 2,000 beams when the parameter takes that value |

## `beams.csv` and `other_beams.csv` — real beams

177 beams of the database, identified by `record_id`, and 12 beams of the AMADE group, of Matthys (2000) and of Fu (2016).

| Column | Meaning |
|---|---|
| `confirmed` | The source says whether the printed load is the total or half of it |
| `a_d`, `h_mm`, `K`, `bf_b`, `fc_cyl_MPa`, `rho` | Shear span / effective depth, depth, laminate stiffness (kN/mm), laminate width / beam width, concrete strength, tension steel (%) |
| `M_u_kNm` or `M_test` | Moment of the test |
| `strain_test` | Measured laminate strain |
| `strain_section` | Laminate strain that a plane section needs for the moment of the test |
| `shear` | 1: concrete alone holds the shear of the test, 2: the beam needs stirrups, 3: it could not reach the load |
| `M_plain`, `M_yield` | Moment capacity without laminate, and moment at yielding of the steel with it, both with plane sections |
| `M_`, `strain_`, `mode_` + `fib` | Method of fib Bulletin 90 (notebook 3) |
| `M_`, `strain_`, `mode_` + `strip` | One strip between two cracks at a time, crack spacing as measured, no curvature term |
| `M_`, `strain_`, `mode_` + `whole` | Whole beam (notebook 4). It is the model of the study |
| `M_`, `strain_`, `mode_` + `network` | Neural networks (notebook 5) |
| `outside` | Parameters of the beam outside the ranges of the study |

## `validation.csv`, `response.csv`, `new_laboratory.csv`, `shear.csv` and `calibration.json` — comparison with tests

| Column | Meaning |
|---|---|
| `test_model`, `cov`, `within_20` | Mean of test/prediction, its coefficient of variation, and beams predicted within ±20 % |
| `slope`, `low`, `high` | Slope of ln(test/model) against ln(parameter) inside each study, with its 95 % interval. 0: the model responds as the tests do |
| `strain_error`, `strain_low`, `strain_high` | Median error of the laminate strain in laboratories that were left out, with its 95 % interval (bootstrap over laboratories). The strain of the test is `strain_section` |
| `load_error`, `load_p95`, `load_within_20` | Median and 95th percentile of the error of the load, and beams within ±20 % |
| `simulated_two_loads`, `simulated_uniform_load` | In `shear.csv`: share of the simulated beams in each case |

`calibration.json` has the bond energy of the joints and the measured crack spacing, both divided by the calculated value.

## `finite_elements.csv` — beams with finite elements

Written by `model/fem/explicit.py`, a program of our own and simpler than Abaqus. See [`../fem/README.md`](../fem/README.md).

| Column | Meaning |
|---|---|
| `beam`, `element_mm` | Beam and size of the elements of concrete |
| `vertical_only` | 1: only vertical cracks are allowed, to see what the inclined ones do |
| `seed` | 0: the same concrete everywhere. 1 and 2: its tensile strength changes at random from one element to another, with a standard deviation of 5 % |
| `P_kN`, `M_kNm`, `deflection_mm`, `strain` | Total load, moment, deflection at midspan and largest laminate strain (per mille) when the load is largest |
| `laminate_off` | Share of the bonded length that has come off at that moment, % |
| `M_published` | Moment that others got with finite elements: Chen, Teng and Chen (2011) for the beams of Matthys (BF), and Fu (2016) for his own (LP) |

For the first calculation of every beam there are three more files: `finite_elements_curves.csv` (moment, deflection and laminate strain while the beam is pushed), `finite_elements_laminate.csv` (laminate strain along the beam, from midspan, just before the whole beam model says that it comes off) and `finite_elements_cracks.csv` (position and width of the cracks at the largest load).
