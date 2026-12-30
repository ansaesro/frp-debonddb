# Numerical model and machine learning

A model of FRP debonding built on the database, 10,240 simulated beams and three neural networks that repeat the model in microseconds. The database says how the bond behaves and whether the model is right; the model fills the gaps that the tests leave; the networks make it fast enough to study thousands of beams.

The five notebooks explain every step, why it is done and where it comes from:

| Notebook | Content |
|---|---|
| [`01_joint.ipynb`](notebooks/01_joint.ipynb) | The joint: a laminate pulled from a concrete block, checked with its exact solution |
| [`02_bond_law.ipynb`](notebooks/02_bond_law.ipynb) | The bond law against 1,259 joints of the database |
| [`03_beam.ipynb`](notebooks/03_beam.ipynb) | The beam, one strip between two cracks at a time: method of fib Bulletin 90 |
| [`04_whole_beam.ipynb`](notebooks/04_whole_beam.ipynb) | The beam with all its cracks at once and slip of the steel. It is the model of the study |
| [`05_surrogate.ipynb`](notebooks/05_surrogate.ipynb) | Thousands of beams, machine learning, what governs debonding, and real tests |

## Reproduce it

```bash
git clone https://github.com/ansaesro/frp-debonddb
cd frp-debonddb
pip install -r requirements.txt          # Python 3.13 and the exact versions used here
python -m pytest model/tests             # 3 min: published values, and saved results against new calculations
python model/run_all.py                  # about 3 h with two cores: everything again from the database
```

| Step | Program | Writes in `results/` | Time |
|---|---|---|---|
| 1 | `check_model.py` | `calibration.json`, `response.csv` | 1 min |
| 2 | `simulate.py` | `simulations.csv` | 1 h 45 min |
| 3 | `train.py` | `algorithms.csv`, `learning_curve.csv`, `surrogate.csv`, `networks.json` | 10 min |
| 4 | `analyse.py` | `sensitivity.csv`, `effects.csv`, `beams.csv`, `other_beams.csv`, `validation.csv`, `new_laboratory.csv`, `shear.csv`, `key_results.json` | 4 min |
| 5 | `fem/explicit.py` | `finite_elements.csv`, `finite_elements_curves.csv`, `finite_elements_laminate.csv`, `finite_elements_cracks.csv` | 1 h |

**Without a computer of your own:** make a fork of the repository, open *Actions*, choose *Repeat the whole study* and press *Run workflow*. The simulations are shared among 10 computers of GitHub and the results can be downloaded at the end.

[`results/README.md`](results/README.md) explains every column. Everything that is random has a fixed seed. On the same computer, 128 beams calculated again differ by 0.0005 % at most. On a computer of GitHub, 95 % of them differ by less than 0.4 %, and the worst by 2.6 %. The whole study has also been repeated there: the comparison with the tests changes by less than 3 %, and the conclusions are the same. At the end `run_all.py` says how much every result differs from the saved one.

The tests and the five notebooks run again on GitHub after every change (`.github/workflows/model.yml`).

## Use the networks

```python
import sys
import pandas as pd
sys.path.insert(0, "model")
from frpmodel.surrogate import Surrogate

net = Surrogate.load("model/results/networks.json")
beam = pd.DataFrame([dict(uniform=0, a_d=6.1, h=180, d_h=0.82, rho=0.76, rho_c=0.36, fy=570, phi=10, fc=46, K=238, bf_b=0.36, spacing=66, Gf=0.70, tau=6.0)])
print(net.failure(beam))    # moment in kN m for a beam 200 mm wide, laminate strain per mille, and what happens first
```

`frpmodel.real_beams.parameters` gives these 14 numbers for a real beam. The moment is proportional to the width of the beam. **It only holds if the beam has the stirrups that the load asks for** (`frpmodel/shear.py`).

## The model

`frpmodel/whole_beam.py` solves half a beam with all its cracks. The concrete between two cracks is a rigid block. At a crack only the compression zone, the bars and the laminate connect two blocks, and the bars and the laminate can slip, so sections need not stay plane.

| Part | What is used | Source |
|---|---|---|
| Bond of the laminate | Bilinear law, general form, without adjustment | Lu et al. 2005 [1]. The energy of 1,049 long joints from 53 laboratories is 1.12 times the one of this law (95 % interval 0.97–1.30), so no factor is applied |
| Friction once the laminate is off | 17.5 *f*cm^−0.89 | fib Bulletin 90, as in Codina et al. 2023 [2] |
| Bond of the bars | Good bond, weaker once the bar yields | fib Model Code 2010, table 6.1-1 and section 6.1 |
| Bars | Class B steel, with hardening | Eurocode 2 |
| Compression zone | Parabola–rectangle | Eurocode 2 |
| Crack spacing | 0.55 times the one of fib Bulletin 90 | Measured in four beams of two laboratories [3, 4] |
| Cracks | All at once, with slip of the bars and of the laminate | Liu 2005 [5]. Without the slip of the bars the loads come out too high: Chen, Teng and Chen 2011 [6] |
| Sudden debonding | Dashpots lead to the next point of equilibrium | As the dynamic solution of Chen et al. 2015 [7] |

The beam fails when the laminate has come off along a whole strip between two cracks, when the load falls 5 %, or when the concrete reaches 3.5 per mille or the laminate its rupture strain, whichever comes first.

`frpmodel/beam.py` keeps the simpler models, one strip at a time, for comparison. Test/model, mean and scatter:

| Beams | fib Bulletin 90 | One strip | Whole beam |
|---|---|---|---|
| AMADE group [3], 4 | 1.06 (4 %) | 1.11 (3 %) | 0.99 (2 %) |
| Matthys, data from [6], 3 | 1.09 (1 %) | 1.13 (0 %) | 1.02 (1 %) |
| Fu [4], 5 | 1.19 (11 %) | 1.21 (10 %) | 1.10 (8 %) |
| Database, meaning of the load confirmed, 74 | 1.03 (15 %) | 1.10 (12 %) | 1.00 (12 %) |
| Database, all, 177 | 0.94 (20 %) | 1.03 (16 %) | 0.95 (15 %) |

No parameter was fitted to these beams, but some options (friction, bond of the bars after yielding, definition of failure) were chosen after looking at them. Changing them moves the mean of the 74 beams between 0.95 and 1.06.

## The parametric study

8,192 beams to learn from and 2,048 to test, spread over the ranges with a Sobol sequence. The ranges follow the 177 beams of the database that failed by intermediate crack debonding.

| Column | Parameter | Range | Database, 2.5–97.5 % |
|---|---|---|---|
| `uniform` | Two point loads (0) or uniform load (1) | 0, 1 | 0 |
| `a_d` | Distance from the support to the maximum moment / effective depth | 3–12.5 | 2.5–12.1 |
| `h` | Beam depth, mm | 100–600 | 102–600 |
| `d_h` | Effective depth / depth | 0.75–0.95 | 0.76–0.93 |
| `rho` | Tension steel, % | 0.3–2.0 | 0.44–1.7 |
| `rho_c` | Compression steel / tension steel | 0–1.5 | 0–1.4 |
| `fy` | Yield strength of the steel, MPa | 250–650 | 298–631 |
| `phi` | Diameter of the tension bars, mm | 8–28 | 10–28, with 2 to 4 equal bars |
| `fc` | Mean cylinder strength of the concrete, MPa | 14–56 | 15.5–53 |
| `K` | Laminate stiffness *E*f *t*f, kN/mm | 20–600 | 26–560 |
| `bf_b` | Laminate width / beam width | 0.15–1 | 0.17–1 |
| `spacing` | Mean crack spacing, mm | 25–200 | 31–144 |
| `Gf` | Bond energy, N/mm | 0.1–2.5 | 0.28–0.82 with the general law. Wider here because laboratories depart from it by 0.4 to 2.7 times |
| `tau` | Peak bond stress, MPa | 2–14 | 2.7–6.7 with the general law |

The first network learns the laminate strain at debonding, the second one the moment and the strain of the concrete at that point, and the third one when the concrete crushes. They work with 13 quantities that appear in the equations. The load is then computed from the equilibrium of the section.

## Results

- **What happens first.** The laminate comes off in 50 % of the simulated beams, the concrete crushes in 36 % and the laminate breaks in 14 %. Of those that debond, 37 % do it suddenly.
- **Networks against the model,** in the 2,048 beams that they have not seen: median error of 2.1 % in the laminate strain and 0.5 % in the load (95 % of the beams below 10 and 4 %). They say what happens first in 97 % of the beams. One beam takes 40 microseconds instead of one second.
- **Algorithms,** by the median error of the strain: neural network 2.1 %, Gaussian process 2.8 %, gradient boosting 5.4 %, random forest 8.4 %, second-degree polynomial 8.7 %, power law 11.6 %.
- **What governs the debonding strain** (total Sobol index): laminate stiffness 0.55, bond energy 0.23, beam depth 0.11, a/d 0.10. For the gain in capacity: tension steel 0.39, laminate stiffness 0.31, laminate width 0.22, yield strength 0.13.
- **Real beams.** Test/networks is 1.00 on average in the 74 beams with the load confirmed, with a scatter of 12 %, the same as the model.
- **New laboratories.** Median error of the laminate strain when whole laboratories are left out, with its 95 % interval: networks 18 % (14–26), whole beam 19 % (15–26), formula of Teng et al. (2003) 22 % (18–27), learning only from the tests 23 % (18–31), fib Bulletin 90 27 % (24–35), ACI 440.2R-17 30 % (24–38). The intervals overlap, so the ranking is not certain.
- **Shear.** 126 of the 177 tested beams needed stirrups to reach their load. In the simulations, 49 % of the beams with two loads and 86 % of those with a uniform load do.

## Limits

- The model falls short when the loads are near the supports: 20 and 13 % in the two beams of Fu [4] with the shortest shear spans. Finite elements point to the cause: this model has vertical cracks only, without the inclined ones of the shear span ([`fem/`](fem/README.md)). Beams with a/d below 3 are left out of the study.
- There are few tests with a distributed load, so results about `uniform` have to be taken with caution.
- Shear failure and inclined cracks are not in the model. `results/shear.csv` says how many beams need stirrups to reach the load.
- The networks cannot be better than the model that they learn from.
- 40 of the 177 beams have some parameter outside the ranges. They are marked in `results/beams.csv`.
- Only externally bonded laminates without anchorage, short-term loading and room temperature. End debonding is not included.
- This is research material, not a design tool.

## Licence

Code: MIT. The simulations, the networks and the other results are CC BY-NC 4.0, like the database that they use.

## References

1. Lu XZ, Teng JG, Ye LP, Jiang JJ. Bond–slip models for FRP sheets/plates bonded to concrete. *Eng Struct* 2005;27:920–937. [10.1016/j.engstruct.2005.01.014](https://doi.org/10.1016/j.engstruct.2005.01.014)
2. Codina A, Barris C, Jahani Y, Baena M, Torres L. Assessment of fib Bulletin 90 design provisions for intermediate crack debonding in flexural concrete elements strengthened with externally bonded FRP. *Polymers* 2023;15:769. [10.3390/polym15030769](https://doi.org/10.3390/polym15030769)
3. Codina A, Torres L, D'Antino T, Baena M, Barris C. Flexural performance of RC beams strengthened with HB CFRP plates: experimental study and theoretical model based on the intermediate crack debonding. *Constr Build Mater* 2025;458:139444. [10.1016/j.conbuildmat.2024.139444](https://doi.org/10.1016/j.conbuildmat.2024.139444)
4. Fu B. Debonding failure in FRP-strengthened RC beams: prediction and suppression. PhD thesis, The Hong Kong Polytechnic University, 2016. [theses.lib.polyu.edu.hk/handle/200/8497](https://theses.lib.polyu.edu.hk/handle/200/8497)
5. Liu IST. Intermediate crack debonding of plated reinforced concrete beams. PhD thesis, The University of Adelaide, 2005. [Text](https://digital.library.adelaide.edu.au/dspace/bitstream/2440/37764/9/01front.pdf)
6. Chen GM, Teng JG, Chen JF. Finite-element modeling of intermediate crack debonding in FRP-plated RC beams. *J Compos Constr* 2011;15(3):339–353. [Text](https://core.ac.uk/download/61025762.pdf)
7. Chen GM, Teng JG, Chen JF, Xiao QG. Finite element modeling of debonding failures in FRP-strengthened RC beams: a dynamic approach. *Comput Struct* 2015;158:167–183.
