# Beams with finite elements

The beam model of this repository falls short when the loads are near the supports. Finite elements point to the cause: the model has vertical cracks only, and in the shear span the cracks are inclined.

| Program | What it does |
|---|---|
| `abaqus_beam.py` | Writes the Abaqus input file of a beam |
| `check_input.py` | Reads those files as Abaqus would do and solves them in the elastic range: equilibrium, and stiffness against beam theory |
| `explicit.py` | Solves the same files in the non-linear range with a program of our own, simpler than Abaqus |
| `read_odb.py` | Takes the load, the deflection and the laminate strain out of the results of Abaqus |

## Results of our own program

Moments in kN m. [`results/finite_elements.csv`](../results/README.md) has all the numbers.

| Beam | a/d | Test | Whole beam model | Our finite elements | Published finite elements |
|---|---|---|---|---|---|
| EB | 6.1 | 24 | 23 | 23 | – |
| BF2 | 3.0 | 231 | 227 | 228 | 233 |
| BF8 | 3.0 | 139 | 137 | 154 | 143 |
| BF9 | 3.0 | 119 | 115 | 118 | 118 |
| LP2SP1750 | 4.4 | 132 | 134 | 130 (120–136) | 144 |
| LP2SP1250 | 3.2 | 138 | 121 | 132 (128–137) | 143 |
| LP2SP1000 | 2.5 | 144 | 115 | 126 (123–130) | 142 |
| LP4SP1000 | 3.8 | 151 | 140 | 151 | 156 |
| LP8SP1000 | 4.4 | 157 | 150 | 159 | 160 |

`EB` is a beam of the AMADE group [1], `BF` are beams of Matthys (data and published results from [3]) and `LP` of Fu [2]. `LP2SP1750`, `LP2SP1250` and `LP2SP1000` differ almost only in the shear span. They were calculated three times, the second and the third with a tensile strength of the concrete that changes at random from one element to another (5 %). In brackets, the smallest and the largest load.

Test/calculation is 1.02 on average with a scatter of 6 %. For the whole beam model it is 1.07 and 7 % in the same nine beams.

**What the inclined cracks do.** The longest and the shortest of those beams were calculated again with vertical cracks only, also three times:

| | Long beam, LP2SP1750 | Short beam, LP2SP1000 |
|---|---|---|
| Test | 132 | 144 |
| Finite elements | 130 (120–136) | 126 (123–130) |
| Finite elements, vertical cracks only | 152 (150–154) | 121 (120–122) |
| Whole beam model, vertical cracks only | 134 | 115 |

With vertical cracks only, finite elements make the same mistake as the beam model: the long beam holds much more than the short one. When the cracks can be inclined the difference nearly disappears. The short beam is still 12 % below the test, so something else is missing.

**The files have not been run in Abaqus yet.** The program of our own is a first answer, because its concrete is simplified.

## Use

```bash
python model/fem/explicit.py                     # everything in the tables above, about 1 h with two cores
python model/fem/abaqus_beam.py                  # writes EB.inp, LP2SP1000.inp, LP2SP1750.inp and BF8.inp
python model/fem/check_input.py                  # checks them, without Abaqus
abaqus job=EB input=EB.inp cpus=4 interactive    # needs the full version of Abaqus: 2,400 to 10,600 nodes
abaqus python read_odb.py EB.odb                 # load, deflection and laminate strain in two tables
```

`explicit.py` gives exactly the same results every time on the same computer. On another one the last decimals can change, and with them the place where every crack opens: expect differences like those between the three calculations of a beam.

For the same reason one calculation in Abaqus is not enough. Repeat each beam with another mesh: `python model/fem/abaqus_beam.py EB 12` writes it with elements of 12 mm.

In Abaqus, start with `EB`, the beam of the AMADE group, or with `BF8`, which Chen, Teng and Chen calculated with the same recipe. In the results, look first at the energies: the kinetic one (`ALLKE`) has to be small next to the internal one (`ALLIE`), below 5 %. If it is not, the beam is being pushed too fast: make the step longer.

## The model

It follows Chen, Teng and Chen [3]. Half a beam in plane stress, with symmetry at midspan.

| Part | Elements | Behaviour in Abaqus |
|---|---|---|
| Concrete | CPS4, 10 mm | Damaged plasticity. Compression of Saenz with the peak at 0.002, softening in tension of Hordijk, crack band √2 times the element, damage that unloads towards the origin, dilation angle 35° |
| Bars and laminate | T2D2 | Elastic–plastic, and elastic |
| Bond of the bars | COH2D4 | CEB-FIP Model Code 1990, unconfined concrete |
| Bond of the laminate | COH2D4 | Bilinear law of Lu et al. [4], the same as in the beam model. Friction once it has come off is an option (`write(name, friction=True)`) |
| Stirrups and top bars | T2D2 | Joined to the concrete, without slip |
| Loads and support | Even pressure under the width of the plate | Movement of a reference node that gives the same force to every load. Solved as a slow movement with inertia, because debonding is sudden |

What `explicit.py` does in another way is explained at the beginning of the file. The first lines of every `.inp` file say which data the source does not give and had to be assumed.

## References

1. Codina A, Torres L, D'Antino T, Baena M, Barris C. *Constr Build Mater* 2025;458:139444. [10.1016/j.conbuildmat.2024.139444](https://doi.org/10.1016/j.conbuildmat.2024.139444)
2. Fu B. Debonding failure in FRP-strengthened RC beams: prediction and suppression. PhD thesis, The Hong Kong Polytechnic University, 2016. [Text](https://theses.lib.polyu.edu.hk/handle/200/8497)
3. Chen GM, Teng JG, Chen JF. Finite-element modeling of intermediate crack debonding in FRP-plated RC beams. *J Compos Constr* 2011;15(3):339–353. [Text](https://core.ac.uk/download/61025762.pdf)
4. Lu XZ, Teng JG, Ye LP, Jiang JJ. Bond–slip models for FRP sheets/plates bonded to concrete. *Eng Struct* 2005;27(6):920–937. [10.1016/j.engstruct.2005.01.014](https://doi.org/10.1016/j.engstruct.2005.01.014)
