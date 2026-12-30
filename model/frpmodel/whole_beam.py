"""Half a beam with all its cracks at once. The steel and the laminate can slip, so sections need not stay plane.

beam.py checks one strip between two cracks at a time, with the strains of a plane section at every crack. Once the
steel yields, the laminate alone then has to take all the change of tension along the strip. Here the concrete between
two cracks is a rigid block; at a crack only the compression zone, the bars and the laminate connect two blocks. The
bars and the laminate are bonded to the blocks and share the tension according to their slips.

Discrete cracks with slip of the bars and of the plate were used before by Liu (PhD thesis, University of Adelaide, 2005,
digital.library.adelaide.edu.au/dspace/bitstream/2440/37764/9/01front.pdf). Leaving out the slip of the bars gives loads
that are too high (Chen, Teng and Chen, J Compos Constr 2011;15(3):339-353, core.ac.uk/download/61025762.pdf).
Bars: hardening of a class B steel of Eurocode 2. Bond of the bars: fib Model Code 2010, table 6.1-1, with the reduction
after yielding. Bond of the laminate: general law of Lu et al. (2005) with friction as in beam.py, and unloading
towards the origin. No parameter is fitted to tests of beams.

The laminate can come off suddenly: with a little more deflection there is no equilibrium near the last one. Dashpots in
the bond then lead to the next equilibrium, as the dynamic solution of Chen, Teng, Chen and Xiao (Comput Struct 2015;158).
"""
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from .beam import STRENGTH_RATIO, UNIFORM, crack_spacing, hardening_modulus, moment_shape, section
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
    a = np.abs(s)
    back, x = a < largest, np.maximum(a, largest)
    fall = peak * (sf - x) / (sf - s0)
    stress = np.where(x <= s0, peak * x / s0, np.maximum(fall, friction))
    slope = np.where(x <= s0, peak / s0, np.where(fall > friction, -peak / (sf - s0), 0.0))
    secant = stress / np.maximum(x, 1e-12)
    return s * secant, np.where(back, secant, slope)


def steel_bond(s, fc, s1=1.0, s2=2.0, s3=8.0, start=0.01):
    """Ribbed bars, good bond conditions (Model Code 2010). The first 0.01 mm are a straight line."""
    peak, a = 2.5 * np.sqrt(fc), np.abs(s)
    x, low = np.clip(a, start, s1), a < start
    rise, fall = (x / s1) ** 0.4, 1 - 0.6 * np.clip((a - s2) / (s3 - s2), 0, 1)
    stress = peak * rise * np.where(low, a / start, fall)
    slope = peak * np.where(low, rise / start, np.where(a < s1, 0.4 * rise / x, np.where((a > s2) & (a < s3), -0.6 / (s3 - s2), 0.0)))
    return np.sign(s) * stress, slope


class WholeBeam:
    """Unknowns: displacement of the bars and of the laminate at every node, and translation and rotation of every block.

    The left end is the middle of a block of the zone of constant moment, which does not move. hardening is the slope of
    the steel after yielding divided by its modulus; by default, the one of class B bars.
    """

    def __init__(self, v, spacing=None, law=None, friction=True, hardening=None, dx=None):
        self.v, self.law = v, law or lu_law(v["fcm"], v["bf"], v["b"])
        self.friction, self.plateau = friction_stress(v["fcm"]) if friction else 0.0, UNIFORM - v["fy"] / v["Es"]
        self.H = hardening_modulus(v["fy"], v["Es"]) if hardening is None else hardening * v["Es"]
        peak, _, sf = self.law
        dx = dx or np.clip(np.sqrt(v["Ef"] * v["tf"] * sf / peak) / 8, 2.5, 8)     # a tenth or less of the length that softens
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
        self.plastic, self.largest = np.zeros(self.n - 1), np.zeros((2, self.n - 1))
        self.dashpot, self.before, self.jumps = 0.0, None, 0
        self._indices()

    def _indices(self):
        """Place of every value of _internal() in the forces and in the stiffness matrix, and an order that keeps it sparse."""
        e, free = np.arange(self.n - 1), np.maximum(self.block, 0)
        U, R, g, i, j = self.U[free], self.R[free], [], [], []
        for bar in (STEEL, LAMINATE):
            p, q = 2 * e + bar, 2 * e + 2 + bar
            g += [p, q]
            i, j = i + [p, p, q, q], j + [p, q, p, q]
        for bar in (STEEL, LAMINATE):
            p, q = 2 * e + bar, 2 * e + 2 + bar
            for k in (p, q):
                g += [k, U, R]
                i, j = i + [k, k, U, k, R, U, U, R, R], j + [k, U, k, R, k, U, R, U, R]
        p, q = 2 * e + STEEL, 2 * e + 2 + STEEL                                   # the bond of the bars changes with their strain
        i, j = i + [p, p, q, q, U, U, R, R], j + [p, q, p, q, p, q, p, q]
        for I in (self.U, self.R):
            g += [I, I[:-1]]
            for J in (self.U, self.R):
                i, j = i + [I, I[1:], I[:-1], I[:-1]], j + [J, J[:-1], J[1:], J[:-1]]
        self.force = np.concatenate(g)
        i, j, n = np.concatenate(i) - 2, np.concatenate(j) - 2, self.size - 2     # the first node of both bars is fixed by symmetry
        self.used = np.flatnonzero((i >= 0) & (j >= 0))
        i, j = i[self.used], j[self.used]
        pattern = csc_matrix((np.where(i == j, 1e3, 1.0), (i, j)), shape=(n, n))
        place = splu(pattern, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).perm_c
        self.order = np.argsort(place) + 2
        cells, self.cell = np.unique(place[j] * n + place[i], return_inverse=True)
        self.rows, self.columns = (cells % n).astype(np.int32), np.searchsorted(cells, np.arange(n + 1) * n).astype(np.int32)

    def _factor(self, K):
        """Factors of the stiffness matrix."""
        n = self.size - 2
        A = csc_matrix((np.bincount(self.cell, K[self.used], len(self.rows)), self.rows, self.columns), shape=(n, n))
        return splu(A, permc_spec="NATURAL", diag_pivot_thresh=0.01, relax=1, panel_size=1, options=dict(SymmetricMode=True))

    def _after_yielding(self, strain):
        """Share of the bond that is left when the bar has yielded (Model Code 2010, section 6.1), and its slope."""
        b, a = (2 - STRENGTH_RATIO) ** 2, np.maximum(np.abs(strain) - self.v["fy"] / self.v["Es"], 0) / self.plateau
        x = np.exp(-5 * a**b)
        return 1 - 0.85 * (1 - x), np.where(a > 0, -0.85 * x * 5 * b * np.maximum(a, 1e-3) ** (b - 1) / self.plateau, 0) * np.sign(strain)

    def _slip(self, q):
        """Slip of the bars and of the laminate at both ends of every piece."""
        u, free, b = q[:2 * self.n].reshape(self.n, 2).T, self.block >= 0, np.maximum(self.block, 0)
        U, R = q[self.U][b] * free, q[self.R][b] * free
        return np.stack([u[:, :-1], u[:, 1:]], axis=1) - U - R * np.array([self.v["d"], self.v["h"]])[:, None, None]

    def _internal(self, q, stiffness="complete"):
        """Internal forces and stiffness for the displacements q."""
        v, n, L, g, K = self.v, self.n, self.L, [], []
        u = q[:2 * n].reshape(n, 2).T
        strain = (u[:, 1:] - u[:, :-1]) / L
        E, H, fy, EA = v["Es"], self.H, v["fy"], v["Ef"] * v["bf"] * v["tf"]
        trial, h = E * (strain[STEEL] - self.plastic), H * E / (E - H)
        over = np.abs(trial) - fy - h * np.abs(self.plastic)
        flow = np.where(over > 0, over / (E + h), 0) * np.sign(trial)
        self.strain, self.stress, self._plastic = strain, trial - E * flow, self.plastic + flow
        for N, k in ((self.stress * v["As"], np.where(over > 0, H, E) * v["As"] / L), (EA * strain[LAMINATE], EA / L)):
            g += [-N, N]
            K += [k, -k, -k, k]
        free, slip = self.block >= 0, self._slip(q)
        lost, change = self._after_yielding(strain[STEEL])
        self._largest = np.maximum(self.largest, np.abs(slip[LAMINATE]))
        full, slope = steel_bond(slip[STEEL], v["fcm"])
        bond, stiff = laminate_bond(slip[LAMINATE], self.largest, self.law, self.friction)
        for t, d, s, y, width in ((full * lost, slope * lost, slip[STEEL], v["d"], v["nb"] * np.pi * v["phi"]), (bond, stiff, slip[LAMINATE], v["h"], v["bf"])):
            if self.dashpot:
                t, d = t + self.dashpot * (s - self.before[0 if y == v["d"] else 1]), d + self.dashpot
            for T, k in zip(t * width * L / 2, d * width * L / 2):
                Tf, kf = T * free, k * free
                g += [T, -Tf, -Tf * y]
                K += [k, -kf, -kf, -kf * y, -kf * y, kf, kf * y, kf * y, kf * y * y]
        k = [full[end] * change * v["nb"] * np.pi * v["phi"] / 2 * (stiffness == "complete") for end in (0, 1)]
        kf = (k[0] + k[1]) * free
        K += [-k[0], k[0], -k[1], k[1], kf, -kf, kf * v["d"], -kf * v["d"]]
        dU, dR, sr = np.diff(q[self.U], prepend=0.0), np.diff(q[self.R], prepend=0.0), self.spacing
        self.top, self.curvature = np.maximum(-dU / sr, 1e-9), np.maximum(dR / sr, 1e-9)
        C, M, Ce, Ck, Me, Mk = compression_zone(self.top, self.curvature, v["fcm"], v["b"])
        e2 = -(dU + dR * v["dc"]) / sr                                           # compression bars
        F2, k2 = v["Asc"] * np.clip(E * e2, -fy, fy), np.where(np.abs(E * e2) < fy, E, 0) * v["Asc"] / sr
        for f in (C + F2, M + F2 * v["dc"]):
            g += [-f, f[1:]]
        for k in (Ce / sr + k2, -Ck / sr + k2 * v["dc"], Me / sr + k2 * v["dc"], -Mk / sr + k2 * v["dc"] ** 2):
            K += [k, -k[1:], -k[1:], k[1:]]
        return np.bincount(self.force, np.concatenate(g), self.size), np.concatenate(K)

    def _newton(self, target, q, M, stiffness, most, tolerance):
        scale, order = np.ones(self.size), self.order
        scale[self.R] = 1 / self.v["h"]
        load, arm, dq = self.load[order], self.arm[order], np.zeros(self.size)
        for _ in range(most):
            g, K = self._internal(q, stiffness)
            r, gap = g - M * self.load, target - self.arm @ q
            if np.abs(r * scale)[2:].max() < tolerance and abs(gap) < 1e-6 * max(target, 1e-3):
                return q, M, _
            try:
                A, B = self._factor(K).solve(np.column_stack([-r[order], load])).T
            except RuntimeError:                                                  # singular matrix
                return None
            if not (np.isfinite(A).all() and np.isfinite(B).all()) or arm @ B == 0:
                return None
            dM = (gap - arm @ A) / (arm @ B)
            dq[order] = A + dM * B
            step = min(1, 0.3 / max(np.abs(dq[self.R]).max() * self.v["h"], np.abs(dq[:2 * self.n]).max(), 1e-12))
            q, M = q + step * dq, M + step * dM
        return None

    def solve(self, target, q, M, guess=None, floor=0.0, tolerance=1.0):
        """Equilibrium for a given deflection, from the last point (q, M) and, if there is one, from a guess.

        Newton's method is tried first, and then again without the change of the bond with the strain of the bars. If
        both fail the laminate is coming off suddenly, and the jump is followed until the moment falls below the floor.
        """
        for start, stiffness, most in ((guess or (q, M), "complete", 10), ((q, M), "partial", 25)):
            out = self._newton(target, *start, stiffness, most, tolerance)
            if out is not None:
                return out
        return self._jump(target, q, M, floor, tolerance)

    def _jump(self, target, q, M, floor, tolerance):
        """Dashpots in the bond lead from a point without equilibrium to the next one with the same deflection."""
        k, saved, out = self.law[0] / self.law[1], (self.plastic, self.largest), None
        c, self.before, count = 5 * k, self._slip(q), 0
        while out is None and c < 1e6 * k and count < 400:
            self.dashpot, count = c, count + 1
            z = self._newton(target, q, M, "partial", 25, tolerance)
            if z is None:
                c *= 4
                continue
            q, M, n = z
            self.plastic, self.largest, self.before = self._plastic, self._largest, self._slip(q)
            if M < floor:
                out = z
            c = c / 2 if n < 8 else c
            if out is None and c < 1e-3 * k:
                self.dashpot = 0.0
                out = self._newton(target, q, M, "partial", 25, tolerance)
                c *= 8
        self.dashpot = 0.0
        if out is None:
            self.plastic, self.largest = saved
            return None
        self.jumps += 1
        return out[0], out[1], 25

    def _start(self, share):
        """Plane sections with a small share of the largest load, to begin with."""
        v, s = self.v, section(self.v)
        M = share * s["M"][-1]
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
        """Share of every strip between two cracks along which the laminate has come off. With one crack, from it to the support."""
        off = self.largest.max(axis=0) > self.law[2]
        return np.array([self.L[(self.block == j) & off].sum() / self.L[self.block == j].sum() for j in range(max(self.N - 1, 1))])

    def run(self, ef_max=0.017, steps=160, stop_at_crushing=True):
        """Increases the deflection until the laminate has come off along a whole strip between two cracks or the load
        has fallen 5 %. The step in which this happens is repeated with shorter steps.

        Returns what happens first (mode) and, for the largest moment reached until then, the moment (kN m) and the
        strains of the laminate and of the concrete (per mille). With stop_at_crushing=False the concrete is not allowed
        to end the calculation; in both cases M_crushing and strain_crushing say when it reaches 3.5 per mille.
        """
        for share in (0.15, 0.05, 0.02, 0.005):
            q, M = self._start(share)
            d = self.arm @ q
            out = self.solve(d, q, M)
            if out is not None:
                break
        q, M, _ = out
        self.plastic, self.largest = self._plastic, self._largest
        s = section(self.v, ef_max=ef_max, crushing=False)
        e = np.interp(s["M"][-1] * self.shape, s["M"], s["ef"])
        end = 2.5 * np.sum((e + np.interp(e, s["ef"], s["ec"])) / self.v["h"] * self.spacing * (self.v["a"] - self.x))
        full = step = (end - d) / (1.5 * steps)
        shortest, last = full / 16, None
        best, mode, self.sudden, self.path = dict(M=M, strain=0.0, ec=0.0), "debonding", False, [(d, M, 0.0, 0.0)]
        crushed = dict(M_crushing=np.nan, strain_crushing=np.nan)
        while d < end and step > shortest / 16:
            saved = self.plastic, self.largest
            f = min(step / last[2], 1.5) if last else 0                          # the guess goes on in the direction of the last step
            out = self.solve(d + step, q, M, (q + f * (q - last[0]), M + f * (M - last[1])) if last else None, 0.95 * best["M"])
            if out is None:
                step /= 2
                continue
            self.plastic, self.largest = self._plastic, self._largest
            fall = out[1] < 0.95 * best["M"]
            over = fall or self.loose().max() > 0.999
            if over and step > shortest:
                full = step = step / 4
                self.plastic, self.largest = saved
                continue
            if fall:                                                             # it comes off suddenly: the last point is the one before
                self.sudden = True
                self.plastic, self.largest = saved
                break
            last = q, M, step
            q, M, n = out
            d += step
            step = min(step * 1.5, full) if n < 6 else step
            before, now = self.path[-1], (d, M, 1000 * self.strain[LAMINATE].max(), 1000 * self.top.max())
            self.path.append(now)
            between = lambda limit, k: [x + np.clip((limit - before[k]) / (now[k] - before[k]), 0, 1) * (y - x) for x, y in zip(before, now)]
            if now[3] > 1000 * CRUSHING and np.isnan(crushed["M_crushing"]):
                at = between(1000 * CRUSHING, 3)
                crushed = dict(M_crushing=max(at[1], best["M"]), strain_crushing=at[2])
                if stop_at_crushing:
                    if at[1] > best["M"]:
                        best = dict(M=at[1], strain=at[2], ec=at[3])
                    mode = "concrete crushing"
                    break
            if now[2] > 1000 * ef_max:
                at = between(1000 * ef_max, 2)
                if at[1] > best["M"]:
                    best = dict(M=at[1], strain=at[2], ec=at[3])
                mode = "laminate rupture"
                break
            if M > best["M"]:
                best = dict(M=M, strain=now[2], ec=now[3])
            if over:
                break
        else:
            mode = "not finished"
        self.q, self.M = q, M
        return dict(**{k: float(x) for k, x in best.items()}, mode=mode, **{k: float(x) for k, x in crushed.items()})

    def take_to(self, M, steps=40):
        """Loads the beam up to the moment M (kN m), lower than the one at which it fails, to look at it."""
        q, m = self._start(0.02)
        d = self.arm @ q
        q, m, _ = self.solve(d, q, m)
        step = d * M / m / steps
        while m < M * (1 - 1e-6):
            q1, m1, _ = self.solve(d + step, q, m)
            if m1 > M * (1 + 1e-6):
                step *= (M - m) / (m1 - m)
                continue
            d, q, m = d + step, q1, m1
            self.plastic, self.largest = self._plastic, self._largest
        self.q, self.M = q, m
        return self

    def imbalance(self):
        """Largest relative error of the equilibrium of forces and moments at the cracks, computed apart from the solver."""
        v, q, worst = self.v, self.q, 0.0
        self._internal(q)
        for j, k in enumerate(self.crack_node):
            N = []
            for bar, y in ((STEEL, v["d"]), (LAMINATE, v["h"])):
                s = np.array([q[2 * k + bar] - q[self.U[j]] - q[self.R[j]] * y])
                if bar == STEEL:
                    lost = self._after_yielding(self.strain[STEEL][k])[0]
                    force, t = self.stress[k] * v["As"], steel_bond(s, v["fcm"])[0][0] * lost * v["nb"] * np.pi * v["phi"]
                else:
                    force, t = v["Ef"] * self.strain[LAMINATE][k] * v["bf"] * v["tf"], laminate_bond(s, self.largest[:1, k], self.law, self.friction)[0][0] * v["bf"]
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
