"""Independent point reference for the hyperbolic Mohr envelope (issue 022, formulation B).

Strength (compression positive): tau^2 = (c + sigma_n tan phi)^2 - b^2, b = c - sigma_t tan phi.
For a principal pair (i, j) with Mohr circle centre m and radius R (tension positive), the
circle is admissible when R <= d(-m), d the distance from the centre to the envelope:
  hyperbola side (mc = -m >= m0 = c tan phi - sigma_t / cos^2 phi): d = sqrt((c cos phi + mc sin phi)^2 - b^2)
  tip side (mc < m0):                                               d = mc + sigma_t   (cap sigma_i <= sigma_t)
Plastic potential: hyperbola side G = sqrt(R^2 + b^2) + m sin psi, tip side G = sigma_i (associated cap).

For psi /= phi the flow jumps at the junction mc = m0, so a return can end on the junction line
with the cap flow and the hyperbola flow both active (a vertex in the flow rule).

This reference does not share the Fortran algorithm: without assuming a principal ordering it
enumerates active sets of one-sided pieces -- cap sigma_i <= st, hyperbola on an unordered pair
(valid on its side only), junction of a pair (m = -m0, hyperbola flow, only together with the cap
of that pair) -- solves each with scipy's general nonlinear solver using finite-difference
gradients, and requires all valid solutions of the smallest successful size to agree. Cohesion tables use a bracketed scalar root (brentq) on c = c(p_n + dp(c)),
with the cut-off following the cohesion as in the Fortran law (ratio mode or absolute/c(0)).
Plastic history is the tensor norm sqrt(2/3 deps.deps) of the cut-off law.
"""
import itertools
import math

import numpy as np
from scipy.optimize import brentq, fsolve

PAIRS = [(i, j) for i in range(3) for j in range(3) if i != j]     # for the exact yield function F


class HyperbolicReference:
    def __init__(self, E, nu, phi, psi, c, ratio=None, absolute=None, table=None):
        if (ratio is None) == (absolute is None):
            raise ValueError("give exactly one of ratio or absolute tensile strength")
        self.E, self.nu = E, nu
        self.G2 = E / (1 + nu)
        self.lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        self.D = self.lam * np.ones((3, 3)) + self.G2 * np.eye(3)
        self.Dinv = np.linalg.inv(self.D)
        self.sp, self.cp = math.sin(math.radians(phi)), math.cos(math.radians(phi))
        self.spsi = math.sin(math.radians(psi))
        self.table = np.array(table if table is not None else [(0.0, c)], float)
        self.softening = bool((np.diff(self.table[:, 1]) != 0).any())
        if absolute is not None and self.softening:          # cap follows c(p)/c(0), as in the Fortran law
            ratio, absolute = absolute / self.cohesion(0.0), None
        self.ratio, self.absolute = ratio, absolute

    # ---- material functions -------------------------------------------------------------
    def cohesion(self, p):
        x, y = self.table[:, 0], self.table[:, 1]
        return float(np.interp(p, x, y))

    def strength(self, c):
        st = self.ratio * c if self.absolute is None else self.absolute
        if not 0 < st < c * self.cp / self.sp:
            raise ValueError("tensile strength must lie in (0, c cot phi)")
        b = c - st * self.sp / self.cp
        m0 = c * self.sp / self.cp - st / self.cp ** 2
        return st, b, m0

    def phi_pair(self, s, i, j, c):
        st, b, m0 = self.strength(c)
        m, R = (s[i] + s[j]) / 2, (s[i] - s[j]) / 2
        mc = -m
        if mc >= m0:
            return R - math.sqrt(max((c * self.cp + mc * self.sp) ** 2 - b * b, 0.0))
        return R - (mc + st)

    def g_pair(self, s, i, j, c):
        st, b, m0 = self.strength(c)
        m, R = (s[i] + s[j]) / 2, (s[i] - s[j]) / 2
        if -m >= m0:
            return math.sqrt(R * R + b * b) + m * self.spsi
        return s[i]

    def F(self, s, c):
        """Exact yield function: the largest-circle composite (any principal order)."""
        return max(self.phi_pair(s, i, j, c) for i, j in PAIRS)

    # ---- principal return ---------------------------------------------------------------
    @staticmethod
    def _grad(fun, s, h):
        g = np.zeros(3)
        for k in range(3):
            e = np.zeros(3); e[k] = h
            g[k] = (fun(s + e) - fun(s - e)) / (2 * h)
        return g

    def _pieces(self):
        caps = [("cap", i, None) for i in range(3)]
        hyps = [("hyp", i, j) for i in range(3) for j in range(i + 1, 3)]
        juncs = [("junc", i, j) for i in range(3) for j in range(i + 1, 3)]
        return caps + hyps + juncs

    def _piece_f(self, p, s, c):
        kind, i, j = p
        st, b, m0 = self.strength(c)
        if kind == "cap":
            return s[i] - st
        m, R = (s[i] + s[j]) / 2, abs(s[i] - s[j]) / 2
        if kind == "junc":
            return m + m0
        return R - math.sqrt(max((c * self.cp - m * self.sp) ** 2 - b * b, 1e-300))

    def _piece_g(self, p, s, c):
        kind, i, j = p
        if kind == "cap":
            return s[i]
        st, b, m0 = self.strength(c)
        m, R = (s[i] + s[j]) / 2, (s[i] - s[j]) / 2
        return math.sqrt(R * R + b * b) + m * self.spsi

    def _admissible_set(self, active):
        kinds = {}
        for kind, i, j in active:
            kinds.setdefault((i, j), set()).add(kind)
        caps = {i for kind, i, j in active if kind == "cap"}
        for kind, i, j in active:
            if kind == "junc" and not ({i, j} & caps):
                return False
            if kind != "cap" and {"hyp", "junc"} <= kinds[(i, j)]:
                return False
        return True

    def principal(self, trial, c):
        """Return (stress, multipliers, active set) for a principal trial stress."""
        trial = np.asarray(trial, float)
        scale = max(np.abs(trial).max(), c, 1.0)
        tol = 1e-9 * scale
        if self.F(trial, c) <= tol:
            return trial.copy(), [], ()
        st, b, m0 = self.strength(c)
        h = 1e-7 * scale
        pieces = self._pieces()
        # starting stresses: the trial, and a point on the junction line in the trial's order
        # (the hyperbola piece is only meaningful on its own side; from far-tensile trials its
        # square-root form would otherwise drift to the mirror branch)
        order = np.argsort(trial)
        junction = trial.copy()
        junction[order[2]], junction[order[0]] = st, -2 * m0 - st
        junction[order[1]] = min(max(trial[order[1]], junction[order[0]]), st)
        starts = (trial, junction)
        for n in (1, 2, 3, 4):
            found = []
            for active in itertools.combinations(pieces, n):
                if not self._admissible_set(active):
                    continue
                def residual(x):
                    s, dl = x[:3], x[3:]
                    flow = np.zeros(3)
                    for k, p in enumerate(active):
                        flow += dl[k] * self._grad(lambda v: self._piece_g(p, v, c), s, h)
                    r = list((s - trial + self.D @ flow) / scale)
                    r += [self._piece_f(p, s, c) / scale for p in active]
                    return r
                for s0, g0 in itertools.product(starts, (1e-6, 1e-4, 1e-2, 1.0, 1e2)):
                    guess = np.r_[s0, np.full(n, g0 * scale / self.E)]
                    x, info, ier, _ = fsolve(residual, guess, full_output=True, xtol=1e-13)
                    if np.max(np.abs(residual(x))) <= 1e-10 and (x[3:] >= -1e-12 * scale / self.E).all():
                        break
                else:
                    continue
                s, dl = x[:3], x[3:]
                if (dl < -1e-12 * max(1.0, np.abs(dl).max())).any():
                    continue
                if self.F(s, c) > tol:
                    continue
                if any(kind == "hyp" and -(s[i] + s[j]) / 2 < m0 * (1 - 1e-9) for kind, i, j in active):
                    continue
                if any(kind == "hyp" and abs(s[i] - s[j]) / 2 < 1e-9 * scale for kind, i, j in active):
                    continue
                found.append((s, dl, active))
            if found:
                s0 = found[0][0]
                for s, _, a in found[1:]:
                    if np.abs(s - s0).max() > 1e-7 * scale:
                        raise RuntimeError(f"non-unique return: {s0} ({found[0][2]}) vs {s} ({a})")
                return found[0]
        raise RuntimeError("no admissible return")

    def _return_at(self, trial, c):
        s, dl, active = self.principal(trial, c)
        deps = self.Dinv @ (trial - s)
        dp = math.sqrt(2.0 / 3.0 * deps @ deps)
        return s, dp, active

    # ---- full update (tensor strains, tension positive) ----------------------------------
    def update(self, strain, state=None):
        """strain: 6 tensor components (xx yy zz xy xz yz); state: [peeq, eps_p(6)]."""
        state = np.zeros(7) if state is None else np.array(state, float)
        p0, epl = state[0], state[1:].copy()
        el = np.asarray(strain, float) - epl
        tr = el[:3].sum()
        sig = self.G2 * el
        sig[:3] += self.lam * tr
        tensor = np.array([[sig[0], sig[3], sig[4]], [sig[3], sig[1], sig[5]], [sig[4], sig[5], sig[2]]])
        w, z = np.linalg.eigh(tensor)
        cn = self.cohesion(p0)
        if self.F(w, cn) <= 1e-9 * max(np.abs(w).max(), cn, 1.0):
            return sig, np.r_[p0, epl], ()
        if not self.softening:
            s, dp, active = self._return_at(w, cn)
        else:
            def g(c):
                return c - self.cohesion(p0 + self._return_at(w, c)[1])
            lo, hi = self.table[:, 1].min(), self.table[:, 1].max()
            c = cn if abs(g(cn)) < 1e-12 * hi else brentq(g, lo, hi, xtol=1e-13 * hi)
            s, dp, active = self._return_at(w, c)
        deps = self.Dinv @ (w - s)
        out = z @ np.diag(s) @ z.T
        de = z @ np.diag(deps) @ z.T
        stress = np.array([out[0, 0], out[1, 1], out[2, 2], out[0, 1], out[0, 2], out[1, 2]])
        epl = epl + np.array([de[0, 0], de[1, 1], de[2, 2], de[0, 1], de[0, 2], de[1, 2]])
        return stress, np.r_[p0 + dp, epl], active
