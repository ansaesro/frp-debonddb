"""Writes the Abaqus input file of a strengthened beam.

    python model/fem/abaqus_beam.py            # EB, LP2SP1000, LP2SP1750 and BF8
    python model/fem/abaqus_beam.py EB 12      # only EB, with elements of 12 mm instead of 10

Half a beam in plane stress, after Chen, Teng and Chen (2011), J Compos Constr 15(3):339-353, core.ac.uk/download/61025762.pdf:
elements of 10 mm, damaged plasticity for the concrete, bars and laminate as trusses, and interface elements for their bond.
The laminate has the same bond law as the beam model of this repository, so that only the beam is compared.

Units: mm, N, MPa, t, s. The files have been checked with check_input.py. They have not been run in Abaqus yet.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from frpmodel.bond import friction_stress, lu_law
from frpmodel.database import amade_beams, load_distribution_beams, matthys_beams

# What the beam tables do not have. "assumed" lists the data that the source does not give: they must be checked
MORE = {
    "EB": dict(span=2200, overhang=100, laminate_end=50, plate=50, stirrups=(8, 100, 570.0), deflection=40.0, aggregate=20.0,
               assumed="effective depth, distance from the laminate end to the support, width of the plates, overhang, yield strength of the stirrups, aggregate size",
               test="53.23 kN in total, 24.36 mm at midspan, 6.30 per mille in the laminate"),
    **{name: dict(span=4000, overhang=150, laminate_end=100, plate=100, stirrups=(8, 100, 374.0), deflection=45.0, aggregate=20.0,
                  assumed="width of the plates, overhang, aggregate size" + (", position of the loads" if name[2] != "2" else ""), test=test)
       for name, test in {"LP2SP1000": "143.6 kN m, 30.0 mm at midspan, 6.675 per mille in the laminate", "LP8SP1000": "156.7 kN m, 6.839 per mille in the laminate",
                          "LP2SP1250": "138.1 kN m, 6.810 per mille in the laminate", "LP2SP1750": "132.2 kN m, 5.970 per mille in the laminate",
                          "LP4SP1000": "151.1 kN m, 6.773 per mille in the laminate"}.items()},
    # calculated by Chen, Teng and Chen (2011) with the same recipe: to check the model against another one
    "BF2": dict(span=3800, overhang=100, laminate_end=70, plate=100, stirrups=(8, 100, 560.0), deflection=50.0, aggregate=20.0, assumed="width of the plates, overhang",
                test="185.0 kN each load, 6.7 per mille. Chen et al.: 186.7 kN, 7.0 per mille"),
    "BF8": dict(span=3800, overhang=100, laminate_end=70, plate=100, stirrups=(8, 100, 560.0), deflection=45.0, aggregate=20.0, assumed="width of the plates, overhang",
                test="111.3 kN each load, 25 mm, 5.8 per mille. Chen et al.: 114.6 kN, 26.4 mm, 6.7 per mille"),
    "BF9": dict(span=3800, overhang=100, laminate_end=70, plate=100, stirrups=(8, 100, 560.0), deflection=55.0, aggregate=20.0, assumed="width of the plates, overhang",
                test="95.1 kN each load, 10.0 per mille. Chen et al.: 94.1 kN, 10.4 per mille"),
}
BARS, TOP, LINKS, FRP, REF = 100000, 120000, 130000, 200000, 999999                      # first number of every group


def beam(name):
    v = {**amade_beams()[1], **load_distribution_beams()[1], **matthys_beams()[1]}[name]
    loads = v["load"] if isinstance(v.get("load"), list) else [v["a"]]
    return {**v, **MORE[name], "loads": [float(x) for x in loads]}


def lines(points, size):
    """Lines of the mesh: they go through the given points and are about `size` apart."""
    p = sorted(set(points))
    return np.concatenate([[p[0]], *[np.linspace(a, b, max(round((b - a) / size), 1) + 1)[1:] for a, b in zip(p[:-1], p[1:])]])


def concrete(v, size, largest_damage=0.99):
    """Stiffness and tables of the damaged plasticity model."""
    fc, ft = v["fcm"], v["fctm"]
    E, Gf = 4730 * np.sqrt(fc), (0.0469 * v["aggregate"] ** 2 - 0.5 * v["aggregate"] + 26) * (fc / 10) ** 0.7 / 1000       # ACI 318, CEB-FIP 1990
    start = max(0.4 * fc / E, 0.002 * (2 - E * 0.002 / fc))                                                                 # below it the curve is not softer than E
    e = np.concatenate([np.linspace(start, 2e-3, 8), [2.5e-3, 3e-3, 4e-3, 6e-3, 1e-2]])                                     # Saenz (1964), peak at 0.002
    s = E * e / (1 + (E * 0.002 / fc - 2) * e / 0.002 + (e / 0.002) ** 2)
    crush = e - s / E
    x = np.array([0, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0])                                     # crack opening / last one
    pull = np.maximum(ft * ((1 + 27 * x**3) * np.exp(-6.93 * x) - 28 * x * np.exp(-6.93)), 0.011 * ft)                      # Hordijk (1991)
    crack = x * 5.14 * Gf / ft / (np.sqrt(2) * size)                                                                        # crack band of Rots (1988)
    damage = np.minimum(crack * E / (pull + crack * E), largest_damage)                                                     # unloads towards the origin
    return dict(E=E, Gf=Gf, compression=np.column_stack([s, crush - crush[0]]), tension=np.column_stack([pull, crack]), damage=np.column_stack([damage, crack]))


def interface(slip, stress):
    """Elastic stiffness, stress at the first point, and table of damage against the slip beyond it, for a bond law given by points."""
    K = stress[0] / slip[0]
    D = np.concatenate([[0], 1 - stress[1:] / (K * slip[1:])])
    return K, stress[0], np.column_stack([np.maximum.accumulate(D), slip - slip[0]])


def bond_laws(v, friction=False):
    """Laminate: bilinear law of Lu et al. (2005). Bars: CEB-FIP Model Code 1990, unconfined concrete and good bond."""
    peak, s0, sf = lu_law(v["fcm"], v["bf"], v["b"])
    s = np.concatenate([[s0], np.linspace(s0, sf, 12)[1:], [2 * sf, 5 * sf, 10 * sf]])
    laminate = interface(s, np.maximum(np.where(s < sf, peak * (sf - s) / (sf - s0), 0), friction_stress(v["fcm"]) if friction else 1e-3 * peak))
    top = 2 * np.sqrt(v["fcm"])
    s = np.concatenate([np.geomspace(0.01, 0.6, 14), np.linspace(0.6, 1, 6)[1:], [2, 5, 20]])
    bars = interface(s, np.where(s <= 0.6, top * (s / 0.6) ** 0.4, np.maximum(top * (1 - 0.85 * (s - 0.6) / 0.4), 0.15 * top)))
    return laminate, bars


def mesh(v, size):
    """Nodes, elements and constraints. Symmetry at x = 0, bottom of the beam at y = 0."""
    support, w = v["span"] / 2, v["plate"]
    at = [support - a for a in v["loads"]]
    x = lines([0, support + v["overhang"], support - v["laminate_end"], support - w / 2, support, support + w / 2, *[p for a in at for p in (max(a - w / 2, 0), a, a + w / 2)]], size)
    y = lines([0, v["h"] - v["d"], v["h"] - v["dc"], v["h"]], size)
    js, jc = np.abs(y - (v["h"] - v["d"])).argmin(), np.abs(y - (v["h"] - v["dc"])).argmin()
    nodes, elements, sets = {}, {}, {}
    c = lambda i, j: 1000 * j + i + 1
    nodes |= {c(i, j): (x[i], y[j]) for j in range(len(y)) for i in range(len(x))}
    elements["CONCRETE", "CPS4"] = {c(i, j): (c(i, j), c(i + 1, j), c(i + 1, j + 1), c(i, j + 1)) for j in range(len(y) - 1) for i in range(len(x) - 1)}
    last = np.abs(x - (support - v["laminate_end"])).argmin()                    # end of the laminate
    nodes |= {BARS + i + 1: (x[i], y[js]) for i in range(len(x))} | {FRP + i + 1: (x[i], 0.0) for i in range(last + 1)}
    elements["BARS", "T2D2"] = {BARS + i + 1: (BARS + i + 1, BARS + i + 2) for i in range(len(x) - 1)}
    elements["FRP", "T2D2"] = {FRP + i + 1: (FRP + i + 1, FRP + i + 2) for i in range(last)}
    elements["TOPBARS", "T2D2"] = {TOP + i + 1: (c(i, jc), c(i + 1, jc)) for i in range(len(x) - 1)}
    elements["BARBOND", "COH2D4"] = {BARS + 10000 + i + 1: (c(i, js), c(i + 1, js), BARS + i + 2, BARS + i + 1) for i in range(len(x) - 1)}
    elements["FRPBOND", "COH2D4"] = {FRP + 10000 + i + 1: (FRP + i + 1, FRP + i + 2, c(i + 1, 0), c(i, 0)) for i in range(last)}
    places = sorted({int(np.abs(x - (support - k * v["stirrups"][1])).argmin()) for k in range(int(support / v["stirrups"][1]) + 1)})
    elements["STIRRUPS", "T2D2"] = {LINKS + 100 * k + j + 1: (c(i, j), c(i, j + 1)) for k, i in enumerate(places) for j in range(js, jc)}

    equations = [((BARS + i + 1, 1.0), (c(i, js), -1.0)) for i in range(len(x))] + [((FRP + i + 1, 1.0), (c(i, 0), -1.0)) for i in range(last + 1)]
    nodes[REF] = (at[0], v["h"] + 100)

    def pressed(centre, j):
        """Nodes under a plate and their share of the force: even pressure, without holding the concrete sideways."""
        i = [k for k in range(len(x)) if max(centre - w / 2, 0) - 1e-6 <= x[k] <= centre + w / 2 + 1e-6]
        width = np.array([(x[min(k + 1, i[-1])] - x[max(k - 1, i[0])]) / 2 for k in i])
        return [(c(k, j), float(q)) for k, q in zip(i, width / width.sum())]

    # equal loads: the movement of the reference node is the mean of those of the loads, and its force is their sum
    loads = [q for a in at for q in pressed(a, len(y) - 1)]
    equations.append(tuple(loads) + ((REF, -float(len(at))),))
    below = pressed(support, 0)
    equations.append(tuple(below))                                               # the mean movement of the support is zero
    sets |= {"SUPPORT": [n for n, _ in below], "LOADS": [n for n, _ in loads]}
    sets |= {"SYMMETRY": [n for n, (p, _) in nodes.items() if abs(p) < 1e-6 and n != REF], "MIDSPAN": [1], "REFERENCE": [REF]}
    return nodes, elements, equations, sets


def first_period(v):
    """Period of the uncracked beam, s."""
    E, I, m = 4730 * np.sqrt(v["fcm"]), v["b"] * v["h"] ** 3 / 12, 2.4e-9 * v["b"] * v["h"]
    return 2 * np.pi / ((np.pi / v["span"]) ** 2 * np.sqrt(E * I / m))


def write(name, size=10.0, friction=False, folder=None):
    v = beam(name)
    nodes, elements, equations, sets = mesh(v, size)
    con, (laminate, bars) = concrete(v, size), bond_laws(v, friction)
    time = float(f"{100 * first_period(v):.1g}")
    table = lambda a: [", ".join(f"{x:.6g}" for x in row) for row in a]
    few = lambda numbers, n: [", ".join(str(q) for q in numbers[i:i + n]) for i in range(0, len(numbers), n)]
    out = ["*HEADING", f"Beam {name}: half a beam with symmetry. Units: mm, N, MPa, t, s",
           f"** Test: {v['test']}", f"** ASSUMED, to be checked: {v['assumed']}", "** Written by model/fem/abaqus_beam.py of github.com/ansaesro/frp-debonddb",
           "*PREPRINT, ECHO=NO, MODEL=NO, HISTORY=NO", "*NODE, NSET=NALL", *[f"{n}, {x:.6g}, {y:.6g}" for n, (x, y) in nodes.items()]]
    for (group, kind), e in elements.items():
        out += [f"*ELEMENT, TYPE={kind}, ELSET={group}", *[", ".join(str(q) for q in (k, *n)) for k, n in e.items()]]
    for group, n in sets.items():
        out += [f"*NSET, NSET={group}", *few(n, 12)]
    d, s, fyw = v["stirrups"]
    areas = {"BARS": v["As"], "TOPBARS": v["Asc"], "STIRRUPS": np.pi * d**2 / 2, "FRP": v["bf"] * v["tf"], "CONCRETE": v["b"]}
    material = {"BARS": "STEEL", "TOPBARS": "STEEL", "STIRRUPS": "LINKSTEEL", "FRP": "LAMINATE", "CONCRETE": "CONCRETE"}
    for group, a in areas.items():
        out += [f"*SOLID SECTION, ELSET={group}, MATERIAL={material[group]}", f"{a:.6g}"]
    for group, m, width in (("BARBOND", "BARLAW", v["nb"] * np.pi * v["phi"]), ("FRPBOND", "FRPLAW", v["bf"])):
        out += [f"*COHESIVE SECTION, ELSET={group}, MATERIAL={m}, RESPONSE=TRACTION SEPARATION, THICKNESS=SPECIFIED", f"1.0, {width:.6g}"]
    out += ["*MATERIAL, NAME=CONCRETE", "*DENSITY", "2.4e-9", "*ELASTIC", f"{con['E']:.6g}, 0.2",
            "*CONCRETE DAMAGED PLASTICITY", "35.0, 0.1, 1.16, 0.6667, 0.0",
            "*CONCRETE COMPRESSION HARDENING", *table(con["compression"]), "*CONCRETE TENSION STIFFENING, TYPE=STRAIN", *table(con["tension"]),
            "*CONCRETE TENSION DAMAGE, TYPE=STRAIN", *table(con["damage"])]
    for m, E, fy in (("STEEL", v["Es"], v["fy"]), ("LINKSTEEL", 200e3, fyw), ("LAMINATE", v["Ef"], None)):
        out += [f"*MATERIAL, NAME={m}", "*DENSITY", "1.6e-9" if m == "LAMINATE" else "7.85e-9", "*ELASTIC", f"{E:.6g}, 0.3"] + (["*PLASTIC", f"{fy:.6g}, 0.0"] if fy else [])
    for m, (K, first, damage) in (("BARLAW", bars), ("FRPLAW", laminate)):
        out += [f"*MATERIAL, NAME={m}", "*ELASTIC, TYPE=TRACTION", f"{K:.6g}, {K:.6g}, {K:.6g}", "*DAMAGE INITIATION, CRITERION=MAXS", f"1.0e6, {first:.6g}, {first:.6g}",
                "*DAMAGE EVOLUTION, TYPE=DISPLACEMENT, SOFTENING=TABULAR", *table(damage)]
    for eq in equations:
        terms = [f"{n}, 2, {k:.6g}" for n, k in eq]
        out += ["*EQUATION", str(len(eq)), *few(terms, 4)]
    out += ["*AMPLITUDE, NAME=PUSH, TIME=STEP TIME", ", ".join(f"{q:.6g}" for q in (0, 0, 0.05 * time, 0.01, 0.1 * time, 0.04, time, 1)),     # soft start
            "*BOUNDARY", "SYMMETRY, 1, 1", "REFERENCE, 1, 1",
            "*STEP, NAME=PUSH, NLGEOM=NO, INC=100000", "Displacement control, solved as a slow movement with inertia", "*DYNAMIC, APPLICATION=QUASI-STATIC",
            f"{time / 1000:.6g}, {time:.6g}, {time * 1e-9:.6g}, {time / 400:.6g}", "*CONTROLS, ANALYSIS=DISCONTINUOUS",
            "*BOUNDARY, AMPLITUDE=PUSH", f"REFERENCE, 2, 2, {-v['deflection']:.6g}",
            f"*OUTPUT, FIELD, TIME INTERVAL={time / 200:.6g}", "*NODE OUTPUT", "U, RF", "*ELEMENT OUTPUT, ELSET=CONCRETE", "S, E, PE, DAMAGET", "*ELEMENT OUTPUT, ELSET=FRP", "S, E",
            "*ELEMENT OUTPUT, ELSET=BARS", "S, E, PEEQ", "*ELEMENT OUTPUT, ELSET=STIRRUPS", "S, E", "*ELEMENT OUTPUT, ELSET=FRPBOND", "S, E, SDEG", "*ELEMENT OUTPUT, ELSET=BARBOND", "S, E, SDEG",
            "*OUTPUT, HISTORY, FREQUENCY=1", "*NODE OUTPUT, NSET=REFERENCE", "U2, RF2", "*NODE OUTPUT, NSET=MIDSPAN", "U2", "*ENERGY OUTPUT", "ALLKE, ALLIE, ALLWK", "*END STEP"]
    f = Path(folder or HERE) / (f"{name}.inp" if size == 10 else f"{name}_{size:g}mm.inp")
    f.write_text("\n".join(out) + "\n", encoding="ascii")
    n = sum(len(e) for e in elements.values())
    if folder is None:
        print(f"{f.name}: {len(nodes)} nodes, {n} elements, {time:g} s of step time")
    return f


if __name__ == "__main__":
    asked, size = [a for a in sys.argv[1:] if a in MORE], [float(a) for a in sys.argv[1:] if a not in MORE]
    for name in asked or ("EB", "LP2SP1000", "LP2SP1750", "BF8"):
        write(name, *size)
