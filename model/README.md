# Numerical model and machine learning

A model of FRP debonding built on the database, 18,432 simulated beams and a neural network that repeats the model in microseconds. The database says how the bond behaves and whether the model is right; the model fills the gaps that the tests leave; the network makes it fast enough to study thousands of beams.

The four notebooks explain every step, why it is done and where it comes from:

| Notebook | Content |
|---|---|
| [`01_joint.ipynb`](notebooks/01_joint.ipynb) | The joint: a laminate pulled from a concrete block, checked with its exact solution |
| [`02_bond_law.ipynb`](notebooks/02_bond_law.ipynb) | The bond law against 1,259 joints of the database |
| [`03_beam.ipynb`](notebooks/03_beam.ipynb) | The beam: equilibrium of the section and strip between two cracks |
| [`04_surrogate.ipynb`](notebooks/04_surrogate.ipynb) | Thousands of beams, machine learning, what governs debonding, and real tests |

## Reproduce it

```bash
git clone https://github.com/ansaesro/frp-debonddb
cd frp-debonddb
pip install -r requirements.txt          # Python 3.13 and the exact versions used here
python -m pytest model/tests             # 1 min: published values, and saved results against new calculations
python model/run_all.py                  # about 25 min with two cores: everything again from the database
```

| Step | Program | Writes in `results/` | Time |
|---|---|---|---|
| 1 | `check_model.py` | `calibration.json`, `response.csv` | 0.5 min |
| 2 | `simulate.py` | `simulations.csv` | 15 min |
| 3 | `train.py` | `algorithms.csv`, `learning_curve.csv`, `network.json` | 5 min |
| 4 | `analyse.py` | `sensitivity.csv`, `effects.csv`, `beams.csv`, `other_beams.csv`, `validation.csv`, `new_laboratory.csv`, `key_results.json` | 1.5 min |
| 5 | `compare_beam_models.py` | `whole_beam.csv` | 1.5 min |

[`results/README.md`](results/README.md) explains every column. Everything that is random has a fixed seed. The whole study has been repeated from scratch three times. On the computer used here all the files came out identical, the trained network included. On two GitHub runners the 18,432 simulations and the comparison with the tests were identical too, the weights of the network changed in the ninth decimal, and the largest difference in any table was 0.7 %. At the end `run_all.py` says how much every result differs from the saved one.

The tests and the four notebooks run again on GitHub after every change (`.github/workflows/model.yml`).

## Use the network

```python
import sys
import pandas as pd
sys.path.insert(0, "model")
from frpmodel.surrogate import Network, failure

net = Network.load("model/results/network.json")
beam = pd.DataFrame([dict(uniform=0, a_d=6.1, h=180, d_h=0.82, rho=0.76, rho_c=0.36, fy=570, fc=46, K=238, bf_b=0.36, spacing=66, Gf=0.70, tau=6.0)])
print(failure(beam, net.strain(beam)))    # moment in kN m for a beam 200 mm wide, laminate strain per mille, and what happens first
```

`frpmodel.real_beams.parameters` gives these 13 numbers for a real beam. The moment is proportional to the width of the beam.

## The model

| Part | What is used | Source |
|---|---|---|
| Bond | Bilinear law, general form, without adjustment | Lu et al. 2005 [1]. The energy of 1,049 long joints from 53 laboratories is 1.12 times the one of this law (95 % interval 0.97–1.30), so no factor is applied |
| Strip between two cracks | Equilibrium of the laminate solved by finite differences | Teng, Yuan and Chen 2006 [2]; Gómez et al. 2020 [3] |
| Friction once the bond is broken | 17.5 *f*cm^−0.89 | fib Bulletin 90, as in Codina et al. 2023 [4] |
| Section | Plane sections, parabola-rectangle concrete, elastic-plastic steel | Eurocode 2 |
| Crack spacing | 0.55 times the one of fib Bulletin 90 | Measured in four beams of two laboratories [5, 6] |
| Curvature term of fib Bulletin 90 | Left out | With it the model exaggerates the effect of the shear span in 15 studies of the database (`results/response.csv`) |

Leaving out the curvature was decided with the same beams that are used in the comparison below. The crack spacing was not.

## The parametric study

16,384 beams to learn from and 2,048 to test, spread over the ranges with a Sobol sequence. The ranges follow the 177 beams of the database that failed by intermediate crack debonding.

| Column | Parameter | Range | Database, 2.5–97.5 % |
|---|---|---|---|
| `uniform` | Two point loads (0) or uniform load (1) | 0, 1 | 0 |
| `a_d` | Distance from the support to the maximum moment / effective depth | 3–12.5 | 2.5–12.1 |
| `h` | Beam depth, mm | 100–600 | 102–600 |
| `d_h` | Effective depth / depth | 0.75–0.95 | 0.76–0.93 |
| `rho` | Tension steel, % | 0.3–2.0 | 0.44–1.7 |
| `rho_c` | Compression steel / tension steel | 0–1.5 | 0–1.4 |
| `fy` | Yield strength of the steel, MPa | 250–650 | 298–631 |
| `fc` | Mean cylinder strength of the concrete, MPa | 14–56 | 15.5–53 |
| `K` | Laminate stiffness *E*f *t*f, kN/mm | 20–600 | 26–560 |
| `bf_b` | Laminate width / beam width | 0.15–1 | 0.17–1 |
| `spacing` | Mean crack spacing, mm | 25–200 | 31–144 |
| `Gf` | Bond energy, N/mm | 0.1–2.5 | 0.28–0.82 with the general law. Wider here because laboratories depart from it by 0.4 to 2.7 times |
| `tau` | Peak bond stress, MPa | 2–14 | 2.7–6.7 with the general law |

The network learns the laminate strain at debonding from ten dimensionless groups of these parameters. The load is then computed from the equilibrium of the section.

## Prototype of the next beam model

`frpmodel/whole_beam.py` solves half a beam with all its cracks at once and lets the steel and the laminate slip, so sections need not stay plane. **It is not used in the study yet.** `compare_beam_models.py` compares it with the strip model and writes `results/whole_beam.csv`. Test/prediction, mean and scatter:

| Beams | Strip model | Whole beam |
|---|---|---|
| 4 of the AMADE group | 1.11, 3 % | 1.00, 2 % |
| 3 of Matthys (2000), not used before | 1.13 | 1.03, 1 % |
| 5 of Fu (2016) | 1.21, 10 % | 1.12, 8 % |
| 74 of the database, load confirmed | 1.10, 12 % | 1.01, 12 % |
| All 177 of the database | 1.03, 16 % | 0.96, 15 % |

No parameter was fitted, but the options (friction, bond after yielding, definition of failure) were chosen after looking at these results. Changing them moves the mean of the 74 beams between 0.95 and 1.06. The two beams of Fu with the shortest shear spans (a/d of 2.5 and 3.2) are still 21 and 13 % short, and inclined cracks and shear failure are not included.

## Results

- **Network against model**, 2,048 beams that it has not seen: median error of 1.8 % in the debonding strain and 0.2 % in the load; the failure mode is the same in 99 %.
- **What governs the debonding strain**: laminate stiffness (total Sobol index 0.53), bond energy (0.15), shear span (0.14), beam depth (0.12).
- **What governs the gain in capacity**: steel ratio (0.41), laminate stiffness (0.31), laminate width (0.24), yield strength of the steel (0.14).
- **Against tests**, test/prediction, mean and scatter:

| Beams | Notebook 3 (fib Bulletin 90) | Model of the study | Network |
|---|---|---|---|
| 74 with the load confirmed in the source, 19 studies | 1.03, 15 % | 1.10, 12 % | 1.10, 12 % |
| All 177, 45 studies | 0.94, 20 % | 1.03, 16 % | 1.03, 16 % |

- **In a laboratory left out**, the median error in the laminate strain is 19 % for the network corrected with tests [95 % interval 14–30], 22 % for the form of Teng et al. 2003 [18–28], 25 % for the model [19–31] and 29 % for ACI 440.2R-17 [22–37]. The intervals overlap: with the tests available no method can be said to be better than another.

## Limits

- The model exaggerates the effect of the shear span and of the distribution of the load. In the five full-scale beams of Fu [6] the measured strain is almost the same (6.0–6.8 per mille) and the calculated one goes from 3.4 to 6.8. Results about `a_d` and `uniform` have to be taken with caution, and beams with a/d below 3 are left out of the study.
- The network cannot be better than the model that it learns from.
- 39 of the 177 beams have some parameter outside the ranges. They are marked in `results/beams.csv`.
- Only externally bonded laminates without anchorage, short-term loading and room temperature. Shear cracks and end debonding are not included.
- This is research material, not a design tool.

## Licence

Code: MIT. The simulations, the network and the other results are CC BY-NC 4.0, like the database that they use.

## References

1. Lu XZ, Teng JG, Ye LP, Jiang JJ. Bond–slip models for FRP sheets/plates bonded to concrete. *Eng Struct* 2005;27:920–937. [10.1016/j.engstruct.2005.01.014](https://doi.org/10.1016/j.engstruct.2005.01.014)
2. Teng JG, Yuan H, Chen JF. FRP-to-concrete interfaces between two adjacent cracks: theoretical model for debonding failure. *Int J Solids Struct* 2006;43:5750–5778. [10.1016/j.ijsolstr.2005.07.023](https://doi.org/10.1016/j.ijsolstr.2005.07.023)
3. Gómez J, Torres L, Barris C. Characterization and simulation of the bond response of NSM FRP reinforcement in concrete. *Materials* 2020;13:1770. [10.3390/ma13071770](https://doi.org/10.3390/ma13071770)
4. Codina A, Barris C, Jahani Y, Baena M, Torres L. Assessment of fib Bulletin 90 design provisions for intermediate crack debonding in flexural concrete elements strengthened with externally bonded FRP. *Polymers* 2023;15:769. [10.3390/polym15030769](https://doi.org/10.3390/polym15030769)
5. Codina A, Torres L, D'Antino T, Baena M, Barris C. Flexural performance of RC beams strengthened with HB CFRP plates: experimental study and theoretical model based on the intermediate crack debonding. *Constr Build Mater* 2025;458:139444. [10.1016/j.conbuildmat.2024.139444](https://doi.org/10.1016/j.conbuildmat.2024.139444)
6. Fu B. Debonding failure in FRP-strengthened RC beams: prediction and suppression. PhD thesis, The Hong Kong Polytechnic University, 2016. [theses.lib.polyu.edu.hk/handle/200/8497](https://theses.lib.polyu.edu.hk/handle/200/8497)
