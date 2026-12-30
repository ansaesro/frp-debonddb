"""Reads the Abaqus input files, checks them and solves them in the elastic range, without Abaqus.

    python model/fem/check_input.py      # all the .inp files of this folder

It says whether the geometry, the connections, the supports and the units are right: equilibrium, and stiffness against
the one of beam theory with the transformed section. It says nothing about the non-linear part.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent


def read(path):
    """Keywords of the file: a list of (keyword, options, rows)."""
    blocks = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("**") or not line.strip():
            continue
        if line.startswith("*"):
            word, *options = [q.strip() for q in line[1:].split(",")]
            blocks.append((word.upper(), dict((q.split("=") + [""])[:2] for q in options), []))
        else:
            blocks[-1][2].append([q.strip() for q in line.split(",")])
    return blocks


def model(blocks):
    numbers = lambda rows, kind=float: np.array([[kind(q) for q in r] for r in rows])
    m = dict(elements={}, sections={}, materials={}, sets={}, equations=[], fixed=[])
    for word, o, rows in blocks:
        if word == "NODE":
            a = numbers(rows)
            m["nodes"] = {int(r[0]): r[1:3] for r in a}
        elif word == "ELEMENT":
            m["elements"][o["ELSET"]] = (o["TYPE"], numbers(rows, int)[:, 1:])
        elif word == "NSET":
            m["sets"][o["NSET"]] = [int(q) for r in rows for q in r]
        elif word in ("SOLID SECTION", "COHESIVE SECTION"):
            m["sections"][o["ELSET"]] = (o["MATERIAL"], float(rows[0][-1]))
        elif word == "MATERIAL":
            last = m["materials"].setdefault(o["NAME"], {})
        elif word == "EQUATION":
            q = [x for r in rows[1:] for x in r]
            m["equations"].append([(int(q[i]), int(q[i + 1]), float(q[i + 2])) for i in range(0, len(q), 3)])
            assert len(m["equations"][-1]) == int(rows[0][0])
        elif word == "BOUNDARY":
            m["push" if "AMPLITUDE" in o else "fixed"] = m.get("push", []) + rows if "AMPLITUDE" in o else m["fixed"] + rows
        elif word.startswith(("ELASTIC", "CONCRETE", "DAMAGE EVOLUTION", "DENSITY", "PLASTIC")):
            last[word] = numbers(rows)
    return m


def check_tables(m):
    """Tables that Abaqus would refuse, or that would create energy."""
    for name, q in m["materials"].items():
        for word, a in q.items():
            assert np.isfinite(a).all(), (name, word)
            if word in ("CONCRETE COMPRESSION HARDENING", "CONCRETE TENSION STIFFENING", "CONCRETE TENSION DAMAGE", "DAMAGE EVOLUTION"):
                assert a[0, 1] == 0 and (np.diff(a[:, 1]) > 0).all(), (name, word, "the second column has to grow from 0")
            if "DAMAGE" in word and word != "CONCRETE DAMAGED PLASTICITY":
                assert a[0, 0] == 0 and (np.diff(a[:, 0]) >= 0).all() and a[-1, 0] <= 1, (name, word, "damage has to grow from 0 to 1")
    c = m["materials"]["CONCRETE"]
    E, pull, d = c["ELASTIC"][0, 0], c["CONCRETE TENSION STIFFENING"], c["CONCRETE TENSION DAMAGE"][:, 0]
    plastic = pull[:, 1] - d / (1 - d) * pull[:, 0] / E
    assert plastic.min() > -1e-7 and (np.diff(plastic) > -1e-7).all(), "the plastic strain of the concrete cannot go down"
    s, e = c["CONCRETE COMPRESSION HARDENING"].T
    return dict(ft=pull[0, 0], fracture_energy=np.trapezoid(pull[:, 0], pull[:, 1]), fc=s.max(), strain_at_peak=e[s.argmax()] + s.max() / E)


def stiffness(m):
    """Stiffness matrix of the elastic model. Two unknowns per node."""
    ids = sorted(m["nodes"])
    place, xy = {n: k for k, n in enumerate(ids)}, np.array([m["nodes"][n] for n in ids])
    I, J, V, used = [], [], [], set()
    for group, (kind, nodes) in m["elements"].items():
        material, size = m["sections"][group]
        q = m["materials"][material]
        for row in nodes:
            k = [place[n] for n in row]
            used |= set(k)
            p = xy[k]
            if kind == "CPS4":
                E, nu = q["ELASTIC"][0]
                D = E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
                K = np.zeros((8, 8))
                for a in (-1, 1):
                    for b in (-1, 1):
                        r, s = a / np.sqrt(3), b / np.sqrt(3)
                        d = 0.25 * np.array([[-(1 - s), 1 - s, 1 + s, -(1 + s)], [-(1 - r), -(1 + r), 1 + r, 1 - r]])
                        jac = d @ p
                        assert np.linalg.det(jac) > 0, (group, row, "wrong order of the nodes")
                        g = np.linalg.solve(jac, d)
                        B = np.zeros((3, 8))
                        B[0, ::2], B[1, 1::2], B[2, ::2], B[2, 1::2] = g[0], g[1], g[1], g[0]
                        K += B.T @ D @ B * np.linalg.det(jac) * size
            elif kind == "T2D2":
                t = p[1] - p[0]
                L = np.hypot(*t)
                b = np.concatenate([-t, t]) / L
                K = q["ELASTIC"][0, 0] * size / L * np.outer(b, b)
            else:                                                                 # COH2D4: nodes 1-2 on one face, 4-3 on the other
                assert np.allclose(p[0], p[3]) and np.allclose(p[1], p[2]), (group, row, "faces that do not touch")
                t = (p[1] - p[0]) / np.hypot(*(p[1] - p[0]))
                K, L = np.zeros((8, 8)), np.hypot(*(p[1] - p[0]))
                for lower, upper in ((0, 3), (1, 2)):
                    for along, k0 in ((t, q["ELASTIC"][0, 1]), (np.array([-t[1], t[0]]), q["ELASTIC"][0, 0])):
                        b = np.zeros(8)
                        b[2 * upper:2 * upper + 2], b[2 * lower:2 * lower + 2] = along, -along
                        K += k0 * size * L / 2 * np.outer(b, b)
            dof = np.array([[2 * n, 2 * n + 1] for n in k]).ravel()
            I.append(np.repeat(dof, len(dof))), J.append(np.tile(dof, len(dof))), V.append(K.ravel())
    N = 2 * len(ids)
    alone = [ids[k] for k in range(len(ids)) if k not in used]
    return coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(N, N)).tocsr(), place, alone


def elastic(m):
    """Moves the reference node 1 mm down. Returns its force, the reaction of the support, and the deflections."""
    K, place, alone = stiffness(m)
    assert alone == m["sets"]["REFERENCE"], ("nodes without elements", alone[:5])
    N, dof = K.shape[0], lambda n, d: 2 * place[n] + d - 1
    known = {dof(n, d): 0.0 for group, a, b in m["fixed"] for n in m["sets"][group] for d in range(int(a), int(b) + 1)}
    known[dof(m["sets"]["REFERENCE"][0], 2)] = -1.0
    slaves = {dof(e[0][0], e[0][1]): [(dof(n, d), -k / e[0][2]) for n, d, k in e[1:]] for e in m["equations"]}
    assert not set(slaves) & set(known) and not {q for v in slaves.values() for q, _ in v} & set(slaves), "an equation uses a movement that is already known"
    free = [k for k in range(N) if k not in known and k not in slaves]
    column = {k: j for j, k in enumerate(free)}
    I, J, V, u0 = [], [], [], np.zeros(N)
    for k in range(N):
        for q, w in slaves.get(k, [(k, 1.0)]):
            if q in known:
                u0[k] += w * known[q]
            else:
                I.append(k), J.append(column[q]), V.append(w)
    T = coo_matrix((V, (I, J)), shape=(N, len(free))).tocsr()
    u = T @ spsolve((T.T @ K @ T).tocsc(), -(T.T @ (K @ u0))) + u0
    f = K @ u
    force = lambda group: sum(f[dof(n, 2)] for n in m["sets"][group])
    return dict(load=-force("LOADS"), support=force("SUPPORT"), midspan=-u[dof(1, 2)])


def theory(m):
    """The same with beam theory: uncracked transformed section, bending and shear."""
    nodes, size = m["nodes"], {g: s[1] for g, s in m["sections"].items()}
    E = {g: m["materials"][s[0]]["ELASTIC"][0, 0] for g, s in m["sections"].items()}
    h = max(nodes[n][1] for n in m["elements"]["CONCRETE"][1].ravel())
    b, y = size["CONCRETE"], {g: nodes[m["elements"][g][1][0, 0]][1] for g in ("BARS", "TOPBARS", "FRP")}
    A = {"C": b * h, **{g: size[g] * (E[g] / E["CONCRETE"] - (g != "FRP")) for g in y}}
    y["C"] = h / 2
    centre = sum(A[g] * y[g] for g in A) / sum(A.values())
    EI = E["CONCRETE"] * (b * h**3 / 12 + sum(A[g] * (y[g] - centre) ** 2 for g in A))
    GA = E["CONCRETE"] / 2.4 * b * h * 5 / 6
    middle = lambda e: [nodes[n][0] * k for n, _, k in e if n not in m["sets"]["REFERENCE"]]
    pushed, held = m["equations"][-2:]
    support, count = sum(middle(held)), -pushed[-1][2]
    at = [sum(q) for q in np.array_split(middle(pushed), round(count))]
    x = np.linspace(0, support, 4001)
    M = sum(np.minimum(support - x, support - a) for a in at) / len(at)            # total load of 1 N in half a beam
    V = sum((x > a).astype(float) for a in at) / len(at)
    step = x[1] - x[0]
    curve = np.concatenate([[0], np.cumsum((M[1:] + M[:-1]) / 2)]) * step / EI
    w = np.concatenate([[0], np.cumsum((curve[1:] + curve[:-1]) / 2 + V[1:] / GA)]) * step
    w = w[-1] - w                                                                  # deflection with respect to the support
    return dict(midspan=w[0], loads=float(np.mean([np.interp(a, x, w) for a in at])))


def check(path):
    m = model(read(path))
    t, r, q = check_tables(m), elastic(m), theory(m)
    kinds = {}
    for kind, n in m["elements"].values():
        kinds[kind] = kinds.get(kind, 0) + len(n)
    print(f"{Path(path).name}: {len(m['nodes'])} nodes, " + ", ".join(f"{n} {k}" for k, n in kinds.items()))
    print(f"  concrete: fc {t['fc']:.1f} MPa at {1000 * t['strain_at_peak']:.2f} per mille, ft {t['ft']:.2f} MPa")
    print(f"  equilibrium: load {r['load'] / 1000:.3f} kN, support {r['support'] / 1000:.3f} kN, for 1 mm")
    print(f"  stiffness / beam theory: {r['load'] * q['loads']:.3f}   deflection at midspan / at the loads, against theory: {r['midspan'] / (q['midspan'] / q['loads']):.3f}")
    return dict(balance=r["support"] / r["load"] - 1, stiffness=r["load"] * q["loads"], shape=r["midspan"] / (q["midspan"] / q["loads"]), **t)


if __name__ == "__main__":
    for f in sys.argv[1:] or sorted(HERE.glob("*.inp")):
        check(f)
