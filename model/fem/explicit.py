"""Non-linear calculation of the finite element beams with a program of our own, to have an answer without Abaqus.

    python model/fem/explicit.py                 # everything: about 1 h with two cores
    python model/fem/explicit.py EB BF8          # only some beams, without saving

Finished calculations are kept in model/.cache, so an interrupted run goes on where it stopped.

It reads the same input file as Abaqus: mesh, sections, bond laws and tables of the concrete. The beam is pushed slowly and
its movement is integrated with very short steps (central differences). No system of equations is solved, so a sudden
debonding is not a problem; Chen, Teng, Chen and Xiao (Comput Struct 2015;158:167-183) also treat debonding as a movement.

The concrete is simpler than the damaged plasticity of Abaqus:
- cracks turn with the principal strains and unload towards the origin;
- once compressed beyond its strength it keeps it. In plane stress nothing confines the concrete under the loads, and with a
  falling curve it crushes there too soon;
- in the cover, up to two elements above the bars, only vertical cracks are allowed. The shear failure of the concrete next to
  the laminate is already in the bond law, and counting it twice brings the laminate off too soon.

One calculation is not exact: where the cracks open depends on very small differences, and the load with it. The three beams
that only differ in the shear span are therefore calculated three times, the second and the third with a concrete whose tensile
strength changes at random from one element to another (standard deviation of 5 %). The mean of the three is used.

To see what the inclined cracks do, the longest and the shortest of those beams are calculated again with vertical cracks only,
also three times.

Writes results/finite_elements.csv, and results/finite_elements_curves.csv, _laminate.csv and _cracks.csv for the figures.
"""
import hashlib
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import abaqus_beam
from check_input import model, read
from frpmodel.whole_beam import WholeBeam

RESULTS = HERE.parent / "results"
BEAMS = {"EB": 10.0, **dict.fromkeys(("BF2", "BF8", "BF9", "LP2SP1750", "LP2SP1250", "LP2SP1000", "LP4SP1000", "LP8SP1000"), 15.0)}      # size of the elements, mm
PUBLISHED = {"BF2": 233.4, "BF8": 143.2, "BF9": 117.6, "LP2SP1000": 142.2, "LP2SP1250": 143.2, "LP2SP1750": 143.6, "LP4SP1000": 156.3, "LP8SP1000": 160.0}
# finite elements of Chen, Teng and Chen (2011) for the beams of Matthys (BF) and of Fu (2016) for his own (LP): moment, kN m
REPEATED, SCATTER = ("LP2SP1750", "LP2SP1250", "LP2SP1000"), 0.05
LIGHT = 12.0                                                    # the laminate is made heavier, so that longer steps can be used


def pairs(rows, columns, values, shape):
    a = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=shape).tocsr()
    return a, a.T.tocsr()


class Explicit:
    """Half a beam: two movements per node, four strain points per element of concrete."""

    def __init__(self, path, cover, seed=0, vertical=False):
        self.vertical = vertical                                                                                  # vertical cracks only, in the whole beam
        blocks = read(path)
        m = model(blocks)
        place = {n: k for k, n in enumerate(sorted(m["nodes"]))}
        self.xy = xy = np.array([m["nodes"][n] for n in sorted(m["nodes"])])
        self.N, self.mass = 2 * len(xy), np.zeros(2 * len(xy))
        nodes = {g: np.array([[place[n] for n in r] for r in e[1]]) for g, e in m["elements"].items()}
        size, material = {g: s[1] for g, s in m["sections"].items()}, {g: m["materials"][s[0]] for g, s in m["sections"].items()}
        self._concrete(nodes["CONCRETE"], size["CONCRETE"], material["CONCRETE"], cover)
        self.strength = np.repeat(1 + SCATTER * np.random.default_rng(seed).standard_normal(len(self.centre)) * (seed > 0), 4)       # of every element / mean
        self.trusses = {g: self._truss(nodes[g], size[g], material[g], LIGHT if g == "FRP" else 1.0) for g in ("BARS", "TOPBARS", "STIRRUPS", "FRP")}
        first = [float(r[0][1]) for word, _, r in blocks if word == "DAMAGE INITIATION"]
        self.bonds = {g: self._bond(nodes[g], size[g], material[g], s) for g, s in zip(("BARBOND", "FRPBOND"), first)}
        reference = place[m["sets"]["REFERENCE"][0]]
        *ties, loads, support = [[(2 * place[n] + d - 1, k) for n, d, k in e] for e in m["equations"]]
        self.slave, self.master = np.array([e[0][0] for e in ties]), np.array([e[1][0] for e in ties])           # bars and laminate follow the concrete
        np.add.at(self.mass, self.master, self.mass[self.slave])
        self.mass[self.slave] = self.mass[self.master]
        self.loads, w = (np.array(q) for q in zip(*loads[:-1]))
        self.share = w / -loads[-1][1]                                                                            # share of the load of every node
        self.support, self.support_share = (np.array(q) for q in zip(*support))
        self.fixed = np.array([2 * place[n] for n in m["sets"]["SYMMETRY"]] + [2 * reference, 2 * reference + 1])
        self.middle = 2 * place[m["sets"]["MIDSPAN"][0]] + 1
        self.mass[self.mass == 0] = 1.0

    def _concrete(self, nodes, width, q, cover):
        p, n, a = self.xy[nodes], len(nodes), 1 / np.sqrt(3)
        rows, columns, values, self.volume = [], [], [], np.zeros(4 * n)
        for k, (r, s) in enumerate(((-a, -a), (a, -a), (a, a), (-a, a))):
            d = 0.25 * np.array([[-(1 - s), 1 - s, 1 + s, -(1 + s)], [-(1 - r), -(1 + r), 1 + r, 1 - r]])
            jac = np.einsum("ij,ejk->eik", d, p)
            g, at = np.linalg.solve(jac, np.broadcast_to(d, (n, 2, 4))), 4 * np.arange(n) + k
            self.volume[at] = np.linalg.det(jac) * width
            for i in range(4):
                for row, direction, value in ((0, 0, g[:, 0, i]), (1, 1, g[:, 1, i]), (2, 0, g[:, 1, i]), (2, 1, g[:, 0, i])):
                    rows.append(3 * at + row), columns.append(2 * nodes[:, i] + direction), values.append(value)
        self.B, self.Bt = pairs(rows, columns, values, (12 * n, self.N))
        for i in range(4):
            for direction in (0, 1):
                np.add.at(self.mass, 2 * nodes[:, i] + direction, q["DENSITY"][0, 0] * self.volume.reshape(-1, 4).sum(1) / 4)
        self.centre, self.E, self.density = p.mean(1), q["ELASTIC"][0, 0], q["DENSITY"][0, 0]
        self.side = np.ptp(p[:, :, 0], 1).min(), np.ptp(p[:, :, 1], 1).min()
        pull, crush = q["CONCRETE TENSION STIFFENING"], q["CONCRETE COMPRESSION HARDENING"]
        self.pull = np.append(0, pull[:, 1] + pull[:, 0] / self.E), np.append(0, pull[:, 0])                      # strain and stress
        self.crush = np.append(0, crush[:, 1] + crush[:, 0] / self.E), np.maximum.accumulate(np.append(0, crush[:, 0]))
        self.opened, self.pressed = np.zeros(4 * n), np.zeros(4 * n)                                              # largest strains so far
        self.cover = np.flatnonzero(np.repeat((self.centre[:, 1] < cover) | self.vertical, 4))

    def _truss(self, nodes, area, q, heavier):
        d, n = self.xy[nodes[:, 1]] - self.xy[nodes[:, 0]], len(nodes)
        L, e = np.hypot(*d.T), np.arange(n)
        t = d / L[:, None] / L[:, None]
        B, Bt = pairs([e] * 4, [2 * nodes[:, 0], 2 * nodes[:, 0] + 1, 2 * nodes[:, 1], 2 * nodes[:, 1] + 1], [-t[:, 0], -t[:, 1], t[:, 0], t[:, 1]], (n, self.N))
        for i in (0, 1):
            for direction in (0, 1):
                np.add.at(self.mass, 2 * nodes[:, i] + direction, heavier * q["DENSITY"][0, 0] * area * L / 2)
        return dict(B=B, Bt=Bt, volume=area * L, E=q["ELASTIC"][0, 0], fy=q["PLASTIC"][0, 0] if "PLASTIC" in q else np.inf, plastic=np.zeros(n), x=self.xy[nodes].mean(1)[:, 0])

    def _bond(self, nodes, width, q, first):
        L = np.abs(np.diff(self.xy[nodes[:, :2], 0], axis=1))[:, 0]
        both, where = np.unique(np.concatenate([nodes[:, [0, 3]], nodes[:, [1, 2]]]), axis=0, return_inverse=True)
        n, K, table = len(both), q["ELASTIC"][0, 1], q["DAMAGE EVOLUTION"]
        B, Bt = pairs([np.arange(n)] * 2, [2 * both[:, 0], 2 * both[:, 1]], [-np.ones(n), np.ones(n)], (n, self.N))
        return dict(B=B, Bt=Bt, area=np.bincount(where.ravel(), np.tile(L / 2, 2)) * width, K=K, largest=np.zeros(n), slip=np.append(0, first / K + table[:, 1]), damage=np.append(0, table[:, 0]))

    def forces(self, u):
        """Internal forces for the movements u."""
        e = self.B @ u
        x, y, g = e[0::3], e[1::3], e[2::3]
        half, r = (x + y) / 2, np.hypot((x - y) / 2, g / 2) + 1e-18
        before = self.opened[self.cover]
        np.maximum(self.opened, half + r, out=self.opened)
        np.maximum(self.pressed, r - half, out=self.pressed)
        soft = lambda a: np.where(a > 1e-9, np.interp(a, *self.pull) / np.maximum(a, 1e-9), self.E)                # stiffness left after cracking
        k, c = soft(self.opened / self.strength), np.where(self.pressed > 1e-9, np.interp(self.pressed, *self.crush) / np.maximum(self.pressed, 1e-9), self.E)
        s1, s2 = np.where(half + r > 0, k, c) * (half + r), np.where(half - r > 0, k, c) * (half - r)              # principal stresses
        mean, turn, stress = (s1 + s2) / 2, (s1 - s2) / 2 / r, np.empty(len(e))
        stress[0::3], stress[1::3], stress[2::3] = mean + turn * (x - y) / 2, mean - turn * (x - y) / 2, turn * g / 2
        i = self.cover                                                                                             # vertical cracks only
        self.opened[i] = np.maximum(before, x[i])
        k = soft(self.opened[i] / self.strength[i])
        stress[3 * i], stress[3 * i + 1], stress[3 * i + 2] = np.where(x[i] > 0, k, c[i] if self.vertical else self.E) * x[i], self.E * y[i], k / 2.4 * g[i]
        f = self.Bt @ (stress * np.repeat(self.volume, 3))
        for t in self.trusses.values():
            t["strain"] = t["B"] @ u
            s = t["E"] * (t["strain"] - t["plastic"])
            held = np.clip(s, -t["fy"], t["fy"])
            t["plastic"] += (s - held) / t["E"]
            f += t["Bt"] @ (held * t["volume"])
        for t in self.bonds.values():
            s = t["B"] @ u
            np.maximum(t["largest"], np.abs(s), out=t["largest"])
            f += t["Bt"] @ ((1 - np.interp(t["largest"], t["slip"], t["damage"])) * t["K"] * s * t["area"])
        return f

    def push(self, deflection, duration, damping, moments=400, spring=4e5):
        """Pushes the loads down to a deflection (mm) in a time (s). Returns what is saved along the way."""
        dt = 0.6 / np.sqrt(self.E / self.density * (1 / self.side[0] ** 2 + 1 / self.side[1] ** 2))
        steps = int(duration / dt)
        u, v, out, laminate, cracks, best = np.zeros(self.N), np.zeros(self.N), [], [], [], 0.0
        for step in range(1, steps + 1):
            z = step * dt / duration
            down = deflection * (5 * z**2 if z < 0.1 else z - 0.05) / 0.95                                         # soft start
            f = -self.forces(u)
            load, held = spring * (down + self.share @ u[self.loads]), -4 * spring * (self.support_share @ u[self.support])
            f[self.loads] -= load * self.share
            f[self.support] += held * self.support_share
            np.add.at(f, self.master, f[self.slave])
            v += dt * (f / self.mass - damping * v)
            v[self.fixed] = 0
            v[self.slave] = v[self.master]
            u += dt * v
            if step % max(steps // moments, 1) == 0:
                strain = self.trusses["FRP"]["strain"]
                if not np.isfinite(load) or strain.max() > 0.04:
                    raise RuntimeError("the calculation is not stable")
                off = self.bonds["FRPBOND"]
                out.append((step * dt, -u[self.middle], 2 * held / 1000, 1000 * strain.max(), 100 * (off["largest"] > off["slip"][np.argmax(off["damage"] > 0.999)]).mean()))
                laminate.append(1000 * strain)
                cracks.append(self.opened.reshape(-1, 4).max(1).astype(np.float32))
                best = max(best, out[-1][2])
                if out[-1][2] < 0.7 * best and down > 0.3 * deflection:
                    break
        return np.array(out), np.array(laminate), np.array(cracks)


def smooth(x, n):
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), np.ones(n) / n, "valid")


def calculate(name, size=15.0, seed=0, vertical=False, duration=0.4):
    """One beam: a row for the table of results, the curve, the laminate strain along the beam and the cracks."""
    v, start = abaqus_beam.beam(name), time.time()
    b = Explicit(abaqus_beam.write(name, size, folder=tempfile.mkdtemp()), v["h"] - v["d"] + 2 * size, seed, vertical)
    period = 1.7 * abaqus_beam.first_period(v)                                                                     # of the cracked beam, more or less
    out, laminate, cracks = b.push(v["deflection"], duration, damping=0.1 * 2 * 2 * np.pi / period)
    n = max(round(period / (out[1, 0] - out[0, 0])), 1)                                                           # the vibration is averaged out
    arm = np.mean(v["loads"]) / 2000
    M, strain = smooth(out[:, 2], n) * arm, smooth(out[:, 3], n)
    i, beam_model = M.argmax(), WholeBeam(v).run()["M"]
    row = dict(beam=name, vertical_only=int(vertical), seed=seed, element_mm=size, P_kN=M[i] / arm, M_kNm=M[i], deflection_mm=out[i, 1], strain=strain[i], laminate_off=out[i, 4], M_published=PUBLISHED.get(name, np.nan))
    curve = pd.DataFrame(dict(beam=name, deflection_mm=out[:, 1], M_kNm=M, strain=strain))[:: max(len(out) // 80, 1)]
    k = min(np.argmax(M >= 0.97 * beam_model) or i, i)                                                             # just before the beam model says that it comes off
    along = pd.DataFrame(dict(beam=name, M_kNm=M[k], x_mm=b.trusses["FRP"]["x"], strain=laminate[max(k - n // 2, 0):k + n // 2 + 1].mean(0)))
    opening = cracks[i] * np.sqrt(2) * size
    k = opening > 0.02
    crack = pd.DataFrame(dict(beam=name, x_mm=b.centre[k, 0], y_mm=b.centre[k, 1], opening_mm=opening[k]))
    print(f"{name}{f' ({seed + 1})' if seed else ''}{', vertical cracks only' if vertical else ''}: {row['P_kN']:.1f} kN, {row['M_kNm']:.1f} kN m, {row['deflection_mm']:.1f} mm at midspan, {row['strain']:.2f} per mille in the laminate ({time.time() - start:.0f} s)", flush=True)
    return row, curve, along, crack


def saved(name, size, seed, vertical):
    """The same, but it is read from model/.cache if it was already calculated with this code."""
    code = b"".join((folder / f).read_bytes().replace(b"\r\n", b"\n") for folder, f in ((HERE, "explicit.py"), (HERE, "abaqus_beam.py"), (HERE, "check_input.py"), (HERE.parent / "frpmodel", "bond.py")))
    f = HERE.parent / ".cache" / ("fem_" + hashlib.sha256(code).hexdigest()[:12]) / f"{name}_{seed}{'v' * vertical}.pkl"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(calculate(name, size, seed, vertical), f)
    return pd.read_pickle(f)


def main(jobs=-1):
    from joblib import Parallel, delayed
    cases = [(n, BEAMS[n], 0, False) for n in BEAMS] + [(n, BEAMS[n], seed, False) for seed in (1, 2) for n in REPEATED]
    cases += [(n, BEAMS[n], seed, True) for seed in (0, 1, 2) for n in (REPEATED[-1], REPEATED[0])]
    rows, *tables = zip(*Parallel(jobs, batch_size=1)(delayed(saved)(*c) for c in cases))
    pd.DataFrame(rows).to_csv(RESULTS / "finite_elements.csv", index=False, float_format="%.4g")
    for name, t in zip(("curves", "laminate", "cracks"), tables):
        pd.concat(t[:len(BEAMS)]).to_csv(RESULTS / f"finite_elements_{name}.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    if sys.argv[1:]:
        for name in sys.argv[1:]:
            calculate(name, BEAMS.get(name, 15.0))
    else:
        main()
