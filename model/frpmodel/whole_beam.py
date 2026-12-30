"""Half a beam with all its cracks at once. The steel and the laminate can slip, so sections need not stay plane.

beam.py checks one strip between two cracks at a time, with the strains of a plane section at every crack. Once the
steel yields, the laminate alone then has to take all the change of tension along the strip. Here the concrete between
two cracks is a rigid block; at a crack only the compression zone, the bars and the laminate connect two blocks. The
bars and the laminate are bonded to the blocks and share the tension according to their slips.

Discrete cracks with slip of the bars and of the plate were used before by Liu (PhD thesis, University of Adelaide,
digital.library.adelaide.edu.au/dspace/bitstream/2440/37764/9/01front.pdf). Leaving out the slip of the bars gives loads
that are too high (Chen, Teng and Chen, J Compos Constr 2011;15(3):339-353, core.ac.uk/download/61025762.pdf).
Bond of the bars: fib Model Code 2010, table 6.1-1, with the reduction after yielding. Bond of the laminate: general
law of Lu et al. (2005) with friction as in beam.py, and unloading towards the origin.
"""
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from .beam import crack_spacing, moment_shape, section
from .bond import friction_stress, lu_law
from .calibration import K_SPACING

PEAK, CRUSHING = 0.002, 0.0035          # concrete strain at the peak stress and at crushing
STEEL, LAMINATE = 0, 1


def compression_zone(et, k, fc, b):
    """Force, moment about the top fibre and derivatives, for a strain et at the top and a curvature k (parabola-rectangle)."""
    r = et / PEAK
    stress = np.where(r < 1, fc * (2 * r - r**2), fc)
    S1 = fc * PEAK * np.where(r < 1, r**2 - r**3 / 3, 2 / 3 + (r - 1))
    S2 = fc * PEAK**2 * np.where(r < 1, r**3 / 3 - r**4 / 12, 0.25 + 2 / 3 * (r - 1) + (r - 1) ** 2 / 2)
    C, M = b * S1 / k, b * S2 / k**2
    return C, M, b * stress / k, -C / k, C / k, -2 * M / k


def laminate_bond(s, largest, law, friction):
    """Bond stress and stiffness. Below the largest slip reached so far it unloads towards the origin."""
    peak, s0, sf = law
    curve = lambda a: np.where(a <= s0, peak * a / s0, np.maximum(np.where(a < sf, peak * (sf - a) / (sf - s0), 0.0), friction))
    a = np.abs(s)
    secant = np.where(largest > 0, curve(largest) / np.maximum(largest, 1e-12), peak / s0)
    softening = (a < sf) & (peak * (sf - a) / (sf - s0) > friction)
    slope = np.where(a <= s0, peak / s0, np.where(softening, -peak / (sf - s0), 0.0))
    back = a < largest
    return np.sign(s) * np.where(back, secant * a, curve(a)), np.where(back, secant, slope)


def steel_bond(s, fc, reduction=1.0, s1=1.0, s2=2.0, s3=8.0, start=0.01):
    """Ribbed bars, good bond conditions (Model Code 2010). The first 0.01 mm are a straight line."""
    peak, a = 2.5 * np.sqrt(fc) * reduction, np.abs(s)
    k0, x = peak * (start / s1) ** 0.4 / start, np.maximum(a, start)
    stress = np.select([a < start, a < s1, a < s2, a < s3], [k0 * a, peak * (x / s1) ** 0.4, peak + 0 * a, peak * (1 - 0.6 * (a - s2) / (s3 - s2))], 0.4 * peak)
    slope = np.select([a < start, a < s1, a < s2, a < s3], [k0 + 0 * a, 0.4 * peak / s1 * (x / s1) ** -0.6, 0 * a, -0.6 * peak / (s3 - s2) + 0 * a], 0.0)
    return np.sign(s) * stress, slope


class WholeBeam:
    """Unknowns: displacement of the bars and of the laminate at every node, and translation and rotation of every block.

    The left end is the middle of a block of the zone of constant moment, which does not move. hardening is the slope of
    the steel after yielding divided by its modulus.
    """

    def __init__(self, v, spacing=None, law=None, friction=True, hardening=0.002, dx=6.0):
        self.v, self.law = v, law or lu_law(v["fcm"], v["bf"], v["b"])
        self.friction, self.H = friction_stress(v["fcm"]) if friction else 0.0, hardening * v["Es"]
        a = v["a"]
        self.spacing = sr = min(max(spacing or K_SPACING * crack_spacing(v), 25), a / 2)
        x = np.arange(0, a, sr)                                                  # cracks, from the maximum moment to the support
        cracked = moment_shape(v, x) * 0.9 * section(v)["M"][-1] > v["fctm"] * v["b"] * v["h"] ** 2 / 6e6
        self.x = x = x[cracked & (a - x > 0.35 * sr)]
        self.shape, self.N = moment_shape(v, x), len(x)
        edges = np.concatenate([[-sr / 2], x, [a]])
        n = [max(int(round(L / dx)), 3) for L in np.diff(edges)]
        self.nodes = np.concatenate([np.linspace(p, q, k + 1)[:-1] for p, q, k in zip(edges[:-1], edges[1:], n)] + [[a]])
        self.block, self.crack_node = np.repeat(np.arange(-1, self.N), n), np.cumsum([0, *n])[1:-1]
        self.L, self.n = np.diff(self.nodes), len(self.nodes)
        self.U, self.R = 2 * self.n + 2 * np.arange(self.N), 2 * self.n + 2 * np.arange(self.N) + 1
        self.size = 2 * self.n + 2 * self.N
        self.arm, self.load = np.zeros(self.size), np.zeros(self.size)           # deflection under the load, and load for 1 kN m
        self.arm[self.R] += a - x
        self.arm[self.R[:-1]] -= (a - x)[1:]
        self.load[self.R] += 1e6 * self.shape
        self.load[self.R[:-1]] -= 1e6 * self.shape[1:]
        self.plastic, self.largest = np.zeros(self.n - 1), np.zeros((self.n - 1, 2))
        self.secant = False
        self._indices()

    def _indices(self):
        """Rows and columns of the stiffness matrix, in the order in which _internal() writes the values."""
        e, free, i, j = np.arange(self.n - 1), np.maximum(self.block, 0), [], []
        for bar in (STEEL, LAMINATE):
            p, q = 2 * e + bar, 2 * e + 2 + bar
            i, j = i + [p, p, q, q], j + [p, q, p, q]
        for bar in (STEEL, LAMINATE):
            for end in (0, 1):
                k, U, R = 2 * (e + end) + bar, self.U[free], self.R[free]
                i, j = i + [k, k, U, k, R, U, U, R, R], j + [k, U, k, R, k, U, R, U, R]
        for I in (self.U, self.R):
            for J in (self.U, self.R):
                i, j = i + [I, I[1:], I[:-1], I[:-1]], j + [J, J[:-1], J[1:], J[:-1]]
        self.i, self.j = np.concatenate(i), np.concatenate(j)

    def _internal(self, q):
        """Internal forces and stiffness for the displacements q."""
        v, e, g, K = self.v, np.arange(self.n - 1), np.zeros(self.size), []
        u = (q[0:2 * self.n:2], q[1:2 * self.n:2])
        strain = [np.diff(x) / self.L for x in u]
        E, H, fy = v["Es"], self.H, v["fy"]
        trial, h = E * (strain[STEEL] - self.plastic), H * E / (E - H)
        over = np.abs(trial) - fy - h * np.abs(self.plastic)
        flow = np.where(over > 0, over / (E + h), 0) * np.sign(trial)
        self.strain, self.stress, self._plastic = strain, trial - E * flow, self.plastic + flow
        for bar, N, EA in ((STEEL, self.stress * v["As"], np.where(over > 0, H, E) * v["As"]),
                           (LAMINATE, v["Ef"] * strain[LAMINATE] * v["bf"] * v["tf"], np.full(self.n - 1, v["Ef"] * v["bf"] * v["tf"]))):
            np.add.at(g, 2 * e + bar, -N)
            np.add.at(g, 2 * e + 2 + bar, N)
            K += [EA / self.L, -EA / self.L, -EA / self.L, EA / self.L]
        free, b = self.block >= 0, np.maximum(self.block, 0)
        U, R = np.where(free, q[self.U][b], 0), np.where(free, q[self.R][b], 0)
        lost = 1 - 0.85 * (1 - np.exp(-5 * np.clip((np.abs(strain[STEEL]) - fy / E) / 0.05, 0, None)))      # bond after yielding
        self._largest = self.largest.copy()
        for bar, y, width in ((STEEL, v["d"], v["nb"] * np.pi * v["phi"]), (LAMINATE, v["h"], v["bf"])):
            for end in (0, 1):
                s = u[bar][e + end] - U - R * y
                if bar == STEEL:
                    t, d = steel_bond(s, v["fcm"], lost)
                else:
                    t, d = laminate_bond(s, self.largest[:, end], self.law, self.friction)
                    self._largest[:, end] = np.maximum(self.largest[:, end], np.abs(s))
                if self.secant:
                    d = np.where(np.abs(s) > 1e-9, t / np.where(np.abs(s) > 1e-9, s, 1), d)
                T, k = t * width * self.L / 2, d * width * self.L / 2
                np.add.at(g, 2 * (e + end) + bar, T)
                np.add.at(g, self.U[b], -T * free)
                np.add.at(g, self.R[b], -T * y * free)
                kf = k * free
                K += [k, -kf, -kf, -kf * y, -kf * y, kf, kf * y, kf * y, kf * y * y]
        dU, dR, sr = np.diff(q[self.U], prepend=0.0), np.diff(q[self.R], prepend=0.0), self.spacing
        self.top, self.curvature = np.maximum(-dU / sr, 1e-9), np.maximum(dR / sr, 1e-9)
        C, M, Ce, Ck, Me, Mk = compression_zone(self.top, self.curvature, v["fcm"], v["b"])
        e2 = -(dU + dR * v["dc"]) / sr                                           # compression bars
        F2, k2 = v["Asc"] * np.clip(E * e2, -fy, fy), np.where(np.abs(E * e2) < fy, E, 0) * v["Asc"] / sr
        for at, f in ((self.U, -(C + F2)), (self.R, -(M + F2 * v["dc"]))):
            g[at] += f
            g[at[:-1]] -= f[1:]
        for k in (Ce / sr + k2, -Ck / sr + k2 * v["dc"], Me / sr + k2 * v["dc"], -Mk / sr + k2 * v["dc"] ** 2):
            K += [k, -k[1:], -k[1:], k[1:]]
        return g, np.concatenate(K)

    def _newton(self, target, q, M, tolerance, most):
        free, scale = np.arange(2, self.size), np.ones(self.size)                # the first node of both bars is fixed by symmetry
        scale[self.R] = 1 / self.v["h"]
        for _ in range(most):
            g, K = self._internal(q)
            r, gap = g - M * self.load, target - self.arm @ q
            if np.abs(r * scale)[free].max() < tolerance and abs(gap) < 1e-6 * max(target, 1e-3):
                return q, M, _
            try:
                lu = splu(csc_matrix((K, (self.i, self.j)), shape=(self.size, self.size))[2:, 2:])
            except RuntimeError:
                return None
            A, B = lu.solve(-r[free]), lu.solve(self.load[free])
            if not (np.isfinite(A).all() and np.isfinite(B).all()) or self.arm[free] @ B == 0:
                return None
            dM = (gap - self.arm[free] @ A) / (self.arm[free] @ B)
            dq = np.concatenate([[0, 0], A + dM * B])
            step = min(1, 0.3 / max(np.abs(dq[self.R]).max() * self.v["h"], np.abs(dq[:2 * self.n]).max(), 1e-12))
            q, M = q + step * dq, M + step * dM
        return None

    def solve(self, target, q, M, tolerance=1.0, most=25):
        """Equilibrium for a given deflection. If Newton's method fails, the secant stiffness of the bond is used."""
        self.secant = False
        out = self._newton(target, q, M, tolerance, most)
        if out is None:
            self.secant = True
            out = self._newton(target, q, M, tolerance, 150)
            self.secant = False
        return out

    def _start(self):
        """Plane sections with a small load, to begin with."""
        v, s = self.v, section(self.v)
        M = 0.15 * s["M"][-1]
        e = np.interp(M * self.shape, s["M"], s["ef"])
        ec = np.interp(e, s["ef"], s["ec"])
        q = np.zeros(self.size)
        q[self.U], q[self.R] = np.cumsum(-ec * self.spacing), np.cumsum((e + ec) / v["h"] * self.spacing)
        at = np.concatenate([[self.nodes[0]], self.x, [self.nodes[-1]]])
        for bar, y in ((STEEL, v["d"]), (LAMINATE, v["h"])):
            w = np.concatenate([[0], q[self.U] + q[self.R] * y])
            q[bar:2 * self.n:2] = np.interp(self.nodes, at, np.concatenate([[0], (w[:-1] + w[1:]) / 2, [w[-1]]]))
        return q, M

    def loose(self):
        """Share of every strip between two cracks along which the laminate has come off."""
        off = self.largest.max(axis=1) > self.law[2]
        return np.array([self.L[(self.block == j) & off].sum() / self.L[self.block == j].sum() for j in range(self.N - 1)])

    def run(self, ef_max=0.017, steps=160):
        """Increases the deflection until the laminate has come off along a whole strip, the concrete crushes or the
        laminate breaks. Returns the largest moment (kN m), the laminate and concrete strains then (per mille) and the mode."""
        q, M = self._start()
        d = self.arm @ q
        q, M, _ = self.solve(d, q, M, most=60)
        self.plastic, self.largest = self._plastic, self._largest
        s = section(self.v, ef_max=ef_max)
        e = np.interp(s["M"][-1] * self.shape, s["M"], s["ef"])
        end = 1.6 * np.sum((e + np.interp(e, s["ef"], s["ec"])) / self.v["h"] * self.spacing * (self.v["a"] - self.x))
        full = step = (end - d) / steps
        best, mode, self.path = dict(M=M, strain=0.0, ec=0.0), "not finished", []
        while d < end and step > full / 256:
            out = self.solve(d + step, q, M)
            if out is None:
                step /= 2
                continue
            q, M, n = out
            d += step
            step = min(step * 1.5, full) if n < 6 else step
            self.plastic, self.largest = self._plastic, self._largest
            ef, ec = self.strain[LAMINATE].max(), self.top.max()
            self.path.append((d, M, 1000 * ef, 1000 * ec))
            if M > best["M"]:
                best = dict(M=M, strain=1000 * ef, ec=1000 * ec)
            if self.loose().max() > 0.999 or M < 0.95 * best["M"]:
                mode = "debonding"
            elif ec > CRUSHING:
                mode = "concrete crushing"
            elif ef > ef_max:
                mode = "laminate rupture"
            if mode != "not finished":
                break
        self.q, self.M = q, M
        return dict(**best, mode=mode)

    def imbalance(self):
        """Largest relative error of the equilibrium of forces and moments at the cracks, computed apart from the solver."""
        v, q, worst = self.v, self.q, 0.0
        self._internal(q)
        for j, k in enumerate(self.crack_node):
            N = []
            for bar, y in ((STEEL, v["d"]), (LAMINATE, v["h"])):
                s = np.array([q[2 * k + bar] - q[self.U[j]] - q[self.R[j]] * y])
                if bar == STEEL:
                    lost = 1 - 0.85 * (1 - np.exp(-5 * max((abs(self.strain[STEEL][k]) - v["fy"] / v["Es"]) / 0.05, 0)))
                    force, t = self.stress[k] * v["As"], steel_bond(s, v["fcm"], lost)[0][0] * v["nb"] * np.pi * v["phi"]
                else:
                    force, t = v["Ef"] * self.strain[LAMINATE][k] * v["bf"] * v["tf"], laminate_bond(s, self.largest[k, :1], self.law, self.friction)[0][0] * v["bf"]
                N.append(force - t * self.L[k] / 2)
            y = np.linspace(0, v["h"], 20001)
            r = np.clip((self.top[j] - self.curvature[j] * y) / PEAK, 0, 1)
            c = v["b"] * v["fcm"] * (2 * r - r**2)
            F2 = v["Asc"] * np.clip(v["Es"] * (self.top[j] - self.curvature[j] * v["dc"]), -v["fy"], v["fy"])
            force = sum(N) - np.trapezoid(c, y) - F2
            moment = (N[0] * v["d"] + N[1] * v["h"] - np.trapezoid(c * y, y) - F2 * v["dc"]) / 1e6
            worst = max(worst, abs(force) / sum(N), abs(moment / (self.M * self.shape[j]) - 1))
        return worst


def predict_whole(v, ef_max=0.017, **kwargs):
    """Failure of a beam with all its cracks at once."""
    return WholeBeam(v, **kwargs).run(ef_max)
